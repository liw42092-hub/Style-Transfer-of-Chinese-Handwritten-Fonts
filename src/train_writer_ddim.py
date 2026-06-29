import argparse
import copy
import itertools
import random
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from common import config
from datasets import WriterDataset
from models.losses import (
    background_noise_loss,
    binary_confidence_loss,
    calligraphy_style_stats_loss,
    calligraphy_style_triplet_loss,
    content_edge_condition,
    ink_amount_loss,
    ink_bce_loss,
    ink_dice_loss,
    sobel_edge_loss,
    ssim_loss,
    weighted_l1_loss,
)
from models.local_style import LocalStyleEncoder
from models.style_encoder import StyleEncoder
from models.unet_ddim import WriterUNet
from models.unet_local_ddim import WriterLocalUNet


def ema_update(ema, model, decay):
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(msd[k].detach(), alpha=1 - decay)
            else:
                v.copy_(msd[k])


def save_ckpt(path, ck):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def make_noisy_pair(x, y, t, eps, abar, c):
    if c.get("train_t_max_strength", 1.0) < 1.0:
        max_t = max(1, int((len(abar) - 1) * c.get("train_t_max_strength", 1.0)))
        t = torch.randint(1, max_t + 1, t.shape, device=t.device)
    at = abar[t, None, None, None]
    src = y
    prob = c.get("content_init_prob", 0.0)
    if prob > 0:
        mask = torch.rand(len(y), device=y.device) < prob
        if mask.any():
            min_t = max(1, int((len(abar) - 1) * c.get("content_init_min_strength", 0.25)))
            max_t = max(min_t + 1, int((len(abar) - 1) * c.get("content_init_strength", 0.55)))
            t2 = torch.randint(min_t, max_t + 1, (int(mask.sum()),), device=y.device)
            t = t.clone()
            t[mask] = t2
            at = abar[t, None, None, None]
            src = src.clone()
            src[mask] = x[mask]
    xt = at.sqrt() * src + (1 - at).sqrt() * eps
    eps_target = (xt - at.sqrt() * y) / (1 - at).sqrt().clamp_min(1e-6)
    return xt, eps_target, at, t


def make_x0_pair(x, y, t, eps, abar, c):
    if c.get("train_t_max_strength", 1.0) < 1.0:
        max_t = max(1, int((len(abar) - 1) * c.get("train_t_max_strength", 1.0)))
        t = torch.randint(1, max_t + 1, t.shape, device=t.device)
    at = abar[t, None, None, None]
    src = x if c.get("x0_train_source", "content") == "content" else y
    xt = at.sqrt() * src + (1 - at).sqrt() * eps
    return xt, y, at, t


def model_output_to_x0(raw, content, c):
    pt = c.get("prediction_type", "eps")
    if pt == "x0_residual":
        scale = float(c.get("x0_residual_scale", 1.0))
        if c.get("x0_residual_activation", "tanh") == "linear":
            delta = raw
        else:
            delta = torch.tanh(raw)
        content_w = float(c.get("x0_residual_content_weight", 1.0))
        base = content_w * content + (1.0 - content_w) * torch.ones_like(content)
        return (base + scale * delta).clamp(-1, 1)
    return raw.clamp(-1, 1)


def binarize_tensor(x, threshold=0.35):
    # x in [-1, 1], ink=(1-x)/2.  Return hard black/white in [-1, 1].
    ink = (1 - x) / 2
    return torch.where(ink > threshold, torch.full_like(x, -1.0), torch.full_like(x, 1.0))


def postprocess_glyph_tensor(x, mode="none", threshold=0.35, sharpness=18.0):
    """Clean gray DDIM shadows for evaluation/visualization.

    The model is trained on anti-aliased calligraphy, so we keep raw outputs for
    optimization.  For qualitative testing and sampled-best selection, however,
    a soft ink-threshold is often a fairer proxy for the final glyph someone
    would actually use: it removes low-confidence gray halos while preserving
    confident black strokes.
    """
    if mode in (None, "", "none", False):
        return x
    ink = ((1 - x) / 2).clamp(0, 1)
    threshold = float(threshold)
    if mode == "binary":
        ink = (ink > threshold).to(x.dtype)
    elif mode == "clean":
        ink = torch.sigmoid((ink - threshold) * float(sharpness))
    else:
        raise ValueError(f"Unknown postprocess mode: {mode}")
    return (1 - 2 * ink).clamp(-1, 1)


def maybe_drop_content(x, prob=0.0):
    if prob <= 0:
        return x
    mask = torch.rand(len(x), device=x.device) < prob
    if not mask.any():
        return x
    out = x.clone()
    out[mask] = 1.0
    return out


def drop_style_condition(s, local=None, prob=0.0):
    if prob <= 0:
        return s, local
    mask = torch.rand(len(s), device=s.device) < prob
    if not mask.any():
        return s, local
    s_out = s.clone()
    s_out[mask] = 0
    local_out = None
    if local is not None:
        local_out = {}
        for k, v in local.items():
            vv = v.clone()
            vv[mask] = 0
            local_out[k] = vv
    return s_out, local_out


def zero_local(local):
    if local is None:
        return None
    return {k: torch.zeros_like(v) for k, v in local.items()}


def condition_content(x, c):
    mode = c.get("content_condition_mode", "image")
    if mode in ("image", "raw", None):
        return x
    if mode in ("edge", "edges", "structure"):
        return content_edge_condition(x)
    if mode == "mix_edge":
        prob = c.get("content_edge_prob", 0.5)
        edge = content_edge_condition(x)
        mask = (torch.rand(len(x), device=x.device) < prob).view(-1, 1, 1, 1)
        return torch.where(mask, edge, x)
    raise ValueError(f"Unknown content_condition_mode={mode}")


def _set_gate_min(module, target):
    if target is None or not hasattr(module, "gate"):
        return
    target = max(min(float(target), 0.95), -0.95)
    with torch.no_grad():
        cur = float(module.gate.tanh().detach().cpu())
        if abs(cur) < abs(target):
            module.gate.copy_(torch.atanh(module.gate.new_tensor(target)))


def configure_condition_strengths(net, c):
    """Tune content/style route strengths without changing checkpoint format."""
    if net is None:
        return
    content_scale = c.get("content_fuse_scale")
    style_scale = c.get("style_fuse_scale")
    ada_scale = c.get("style_ada_scale")
    attn_scale = c.get("style_attn_scale")
    style_gate_min = c.get("style_gate_min")
    ada_gate_min = c.get("style_ada_gate_min")
    attn_gate_min = c.get("style_attn_gate_min")
    for name, m in net.named_modules():
        if name.startswith("fuse_c") and content_scale is not None and hasattr(m, "scale"):
            m.scale = float(content_scale)
        elif name.startswith("fuse_s") and style_scale is not None and hasattr(m, "scale"):
            m.scale = float(style_scale)
            _set_gate_min(m, style_gate_min)
        elif name.startswith("ada_s") and ada_scale is not None and hasattr(m, "scale"):
            m.scale = float(ada_scale)
            _set_gate_min(m, ada_gate_min)
        elif name.startswith("attn_s") and attn_scale is not None and hasattr(m, "scale"):
            m.scale = float(attn_scale)
            _set_gate_min(m, attn_gate_min)


def reset_output_head_for_x0(net, bias=1.0):
    if net is None or not hasattr(net, "out"):
        return
    last = None
    for m in net.out.modules():
        if isinstance(m, torch.nn.Conv2d):
            last = m
    if last is not None:
        torch.nn.init.zeros_(last.weight)
        if last.bias is not None:
            torch.nn.init.constant_(last.bias, float(bias))
        print(f"reset output head for x0/residual: bias={bias}", flush=True)


def rebuild_optimizer_with_new_lr(se, local_se, net, cls, c, missing_keys):
    base_lr = c["lr"]
    new_lr = c.get("new_module_lr")
    se_lr = base_lr * float(c.get("style_encoder_lr_mult", 1.0))
    lse_lr = base_lr * float(c.get("local_style_encoder_lr_mult", c.get("style_encoder_lr_mult", 1.0)))
    cls_lr = base_lr * float(c.get("classifier_lr_mult", 1.0))

    def trainable(module):
        return [p0 for p0 in module.parameters() if p0.requires_grad] if module is not None else []

    def add_group(groups, params, lr):
        params = list(params)
        if params:
            groups.append({"params": params, "lr": float(lr)})

    if not new_lr or not missing_keys:
        groups = []
        add_group(groups, trainable(net), base_lr)
        add_group(groups, trainable(se), se_lr)
        add_group(groups, trainable(local_se), lse_lr)
        add_group(groups, trainable(cls), cls_lr)
        if len(groups) > 1:
            print(
                f"optimizer param groups: net_lr={base_lr} style_lr={se_lr} "
                f"local_style_lr={lse_lr} cls_lr={cls_lr}",
                flush=True,
            )
        return torch.optim.AdamW(groups, base_lr)
    missing = set(missing_keys)
    new_params, old_params = [], []
    for n, p0 in net.named_parameters():
        if not p0.requires_grad:
            continue
        if n in missing or any(n.startswith(k.rsplit(".", 1)[0] + ".") for k in missing if "." in k):
            new_params.append(p0)
        else:
            old_params.append(p0)
    groups = []
    add_group(groups, old_params, base_lr)
    add_group(groups, trainable(se), se_lr)
    add_group(groups, trainable(local_se), lse_lr)
    add_group(groups, trainable(cls), cls_lr)
    if new_params:
        add_group(groups, new_params, float(new_lr))
        print(f"optimizer param groups: old_lr={base_lr} new_module_lr={new_lr} new_params={len(new_params)}", flush=True)
    return torch.optim.AdamW(groups, base_lr)


@torch.no_grad()
def validate(se, local_se, net, dl, dev, c, abar, max_batches=32):
    if dl is None:
        return None
    se.eval()
    net.eval()
    if local_se is not None:
        local_se.eval()
    meter = {"eps": 0.0, "l1": 0.0, "wl1": 0.0, "ssim": 0.0, "dice": 0.0, "ink": 0.0, "bg": 0.0, "style": 0.0}
    n = 0
    T = c["timesteps"]
    for z in itertools.islice(dl, max_batches):
        x, y, refs = [z[k].to(dev, non_blocking=True) for k in ["content", "target", "refs"]]
        cond_x = condition_content(x, c)
        if c.get("binary_target", False):
            y = binarize_tensor(y, c.get("binary_threshold", 0.35))
            refs = binarize_tensor(refs, c.get("binary_threshold", 0.35))
        t = torch.randint(0, T, (len(y),), device=dev)
        eps = torch.randn_like(y)
        if c.get("prediction_type", "eps") in ("x0", "x0_residual"):
            xt, x0_target, at, t = make_x0_pair(x, y, t, eps, abar, c)
        else:
            xt, eps_target, at, t = make_noisy_pair(x, y, t, eps, abar, c)
        s = se(refs)
        local = local_se(refs) if local_se is not None else None
        if local is not None and c.get("local_global_weight", 0.0):
            s = s + c.get("local_global_weight", 0.0) * local["global"]
        pred = forward_model(net, xt, t, cond_x, s, local, z.get("structure_id", None))
        if c.get("prediction_type", "eps") in ("x0", "x0_residual"):
            x0 = model_output_to_x0(pred, x, c)
            eps_metric = ((xt - at.sqrt() * x0) / (1 - at).sqrt().clamp_min(1e-6) - eps).square().mean()
        else:
            x0 = ((xt - (1 - at).sqrt() * pred) / at.sqrt()).clamp(-1, 1)
            eps_metric = (pred - eps_target).square().mean()
        bs = x.size(0)
        n += bs
        meter["eps"] += eps_metric.item() * bs
        meter["l1"] += (x0 - y).abs().mean().item() * bs
        meter["wl1"] += weighted_l1_loss(x0, y, x, c.get("ink_weight", 8.0), c.get("content_weight_in_wl1", 0.5)).item() * bs
        meter["ssim"] += ssim_loss(x0, y).item() * bs
        meter["dice"] += ink_dice_loss(x0, y).mean().item() * bs
        meter["ink"] += ink_amount_loss(x0, y).item() * bs
        meter["bg"] += background_noise_loss(x0, y, c.get("bg_noise_threshold", 0.08)).item() * bs
        sx = se(x0.unsqueeze(1))
        embed_style = torch.nn.functional.mse_loss(
            torch.nn.functional.normalize(sx, dim=1),
            torch.nn.functional.normalize(s.detach(), dim=1),
        )
        stat_style = calligraphy_style_stats_loss(x0, refs)
        meter["style"] += (embed_style + stat_style).item() * bs
    se.train()
    net.train()
    if local_se is not None:
        local_se.train()
    return {k: v / max(n, 1) for k, v in meter.items()}


def forward_model(net, xt, t, content, s, local=None, structure_id=None):
    if local is None:
        return net(xt, t, content, s)
    if structure_id is not None:
        structure_id = structure_id.to(xt.device, non_blocking=True)
    return net(xt, t, content, s, local, structure_id)


def style_contrastive_loss(se, generated, positive, negative, temperature=0.1):
    z = torch.nn.functional.normalize(se(generated.unsqueeze(1)), dim=1)
    zp = torch.nn.functional.normalize(se(positive.unsqueeze(1)).detach(), dim=1)
    zn = torch.nn.functional.normalize(se(negative.unsqueeze(1)).detach(), dim=1)
    logits = torch.stack([(z * zp).sum(1), (z * zn).sum(1)], 1) / temperature
    labels = torch.zeros(len(z), dtype=torch.long, device=z.device)
    return torch.nn.functional.cross_entropy(logits, labels)


def val_score(v, c=None):
    c = c or {}
    return (
        v["wl1"]
        + v["dice"]
        + v["ssim"]
        + c.get("score_ink_weight", 0.0) * v.get("ink", 0.0)
        + c.get("score_bg_weight", 0.0) * v.get("bg", 0.0)
        + c.get("score_style_weight", 0.0) * v.get("style", 0.0)
    )


def combined_score(seen, unseen, c=None):
    if seen is not None and unseen is not None:
        return 0.5 * val_score(seen, c) + 0.5 * val_score(unseen, c)
    return val_score(seen or unseen, c)


def row_structure_id(row, default=0):
    try:
        return int(row.get("structure_id", default))
    except Exception:
        return int(default)


def to_image(x):
    a = ((x.detach().cpu().clamp(-1, 1)[0] + 1) * 127.5).byte().numpy()
    return Image.fromarray(a, "L").convert("RGB")


@torch.no_grad()
def ddim_sample(model, x, s, c, steps=30, strength=0.35, local=None, structure_id=None, guidance_scale=None):
    dev = x.device
    T = c["timesteps"]
    betas = torch.linspace(1e-4, 0.02, T, device=dev)
    abar = torch.cumprod(1 - betas, 0)
    start_t = max(1, min(T - 1, int((T - 1) * strength)))
    noise = torch.randn_like(x)
    pred = abar[start_t].sqrt() * x + (1 - abar[start_t]).sqrt() * noise
    cond = condition_content(x, c)
    ids = torch.linspace(start_t, 0, steps, device=dev).long()
    x0 = pred
    guidance_scale = c.get("sample_guidance_scale", 1.0) if guidance_scale is None else guidance_scale
    for i, t in enumerate(ids):
        at = abar[t]
        model_out = forward_model(model, pred, t.view(1), cond, s, local, structure_id)
        if guidance_scale and guidance_scale != 1.0:
            uncond = forward_model(model, pred, t.view(1), cond, torch.zeros_like(s), zero_local(local), structure_id)
            model_out = uncond + guidance_scale * (model_out - uncond)
        if c.get("prediction_type", "eps") in ("x0", "x0_residual"):
            x0 = model_output_to_x0(model_out, x, c)
            eps = (pred - at.sqrt() * x0) / (1 - at).sqrt().clamp_min(1e-6)
        else:
            eps = model_out
            x0 = ((pred - (1 - at).sqrt() * eps) / at.sqrt()).clamp(-1, 1)
        if i == len(ids) - 1:
            pred = x0
        else:
            prev = abar[ids[i + 1]]
            pred = prev.sqrt() * x0 + (1 - prev).sqrt() * eps
    return x0


@torch.no_grad()
def direct_x0_predict(model, x, s, c, strength=0.15, local=None, structure_id=None):
    dev = x.device
    T = c["timesteps"]
    betas = torch.linspace(1e-4, 0.02, T, device=dev)
    abar = torch.cumprod(1 - betas, 0)
    t = torch.full((len(x),), max(1, min(T - 1, int((T - 1) * strength))), device=dev, dtype=torch.long)
    at = abar[t, None, None, None]
    xt = at.sqrt() * x + (1 - at).sqrt() * torch.randn_like(x)
    pred = forward_model(model, xt, t, condition_content(x, c), s, local, structure_id)
    if c.get("prediction_type", "eps") in ("x0", "x0_residual"):
        return model_output_to_x0(pred, x, c)
    return ((xt - (1 - at).sqrt() * pred) / at.sqrt()).clamp(-1, 1)


@torch.no_grad()
def validate_sampled(se, local_se, net, dl, dev, c, max_batches=4):
    """Validate the actual final path: content-init -> multi-step DDIM sample.

    The old validate() measures one-step denoising from a noisy target; that is
    useful for debugging training but it does not predict final img2img quality.
    This sampled validation is slower, so it runs on a small fixed subset and
    should be used for best checkpoint selection.
    """
    if dl is None:
        return None
    se.eval()
    net.eval()
    if local_se is not None:
        local_se.eval()
    meter = {"l1": 0.0, "wl1": 0.0, "ssim": 0.0, "dice": 0.0, "ink": 0.0, "bg": 0.0, "style": 0.0}
    n = 0
    strengths = c.get("sample_val_strengths") or c.get("sample_grid_strengths") or [c.get("sample_grid_strength", 0.20)]
    strengths = [float(sv) for sv in strengths]
    steps = int(c.get("sample_val_steps", c.get("sample_grid_steps", 50)))
    guide = float(c.get("sample_guidance_scale", 1.0))
    eval_post = c.get("sample_eval_postprocess", "none")
    eval_th = c.get("postprocess_threshold", c.get("binary_threshold", 0.35))
    eval_sharp = c.get("postprocess_sharpness", 18.0)
    for z in itertools.islice(dl, max_batches):
        x, y, refs = [z[k].to(dev, non_blocking=True) for k in ["content", "target", "refs"]]
        if c.get("binary_target", False):
            y = binarize_tensor(y, c.get("binary_threshold", 0.35))
            refs = binarize_tensor(refs, c.get("binary_threshold", 0.35))
        s = se(refs)
        local = local_se(refs) if local_se is not None else None
        if local is not None and c.get("local_global_weight", 0.0):
            s = s + c.get("local_global_weight", 0.0) * local["global"]
        structure_id = z.get("structure_id", None)
        if structure_id is not None:
            structure_id = structure_id.to(dev, non_blocking=True)
        best_preds = []
        # Pick the best strength per sample by a generation score, not by one-step denoising.
        best_scores = None
        for strength in strengths:
            pred = ddim_sample(net, x, s, c, steps, strength, local, structure_id, guide)
            pred_eval = postprocess_glyph_tensor(pred, eval_post, eval_th, eval_sharp)
            score = (
                weighted_l1_loss(pred_eval, y, x, c.get("ink_weight", 8.0), c.get("content_weight_in_wl1", 0.0)).detach()
                + ink_dice_loss(pred_eval, y).mean().detach()
                + ssim_loss(pred_eval, y).detach()
                + c.get("sample_score_bg_weight", 0.2) * background_noise_loss(pred_eval, y, c.get("bg_noise_threshold", 0.08)).detach()
            )
            if best_scores is None or score.item() < best_scores:
                best_scores = score.item()
                best_preds = pred
        pred = postprocess_glyph_tensor(best_preds, eval_post, eval_th, eval_sharp)
        bs = x.size(0)
        n += bs
        meter["l1"] += (pred - y).abs().mean().item() * bs
        meter["wl1"] += weighted_l1_loss(pred, y, x, c.get("ink_weight", 8.0), c.get("content_weight_in_wl1", 0.0)).item() * bs
        meter["ssim"] += ssim_loss(pred, y).item() * bs
        meter["dice"] += ink_dice_loss(pred, y).mean().item() * bs
        meter["ink"] += ink_amount_loss(pred, y).item() * bs
        meter["bg"] += background_noise_loss(pred, y, c.get("bg_noise_threshold", 0.08)).item() * bs
        sx = se(pred.unsqueeze(1))
        embed_style = torch.nn.functional.mse_loss(
            torch.nn.functional.normalize(sx, dim=1),
            torch.nn.functional.normalize(s.detach(), dim=1),
        )
        stat_style = calligraphy_style_stats_loss(pred, refs)
        meter["style"] += (embed_style + stat_style).item() * bs
    se.train()
    net.train()
    if local_se is not None:
        local_se.train()
    return {k: v / max(n, 1) for k, v in meter.items()}


@torch.no_grad()
def save_sample_grid(path, se, local_se, net, ds, dev, c, title, num_samples=4):
    if ds is None or not ds.by_style:
        return
    se.eval()
    if local_se is not None:
        local_se.eval()
    net.eval()
    rng = random.Random(c.get("seed", 2026))
    styles = sorted([s for s, rows in ds.by_style.items() if len(rows) >= 2])
    if not styles:
        return
    sid = styles[0]
    rows = list(ds.by_style[sid])
    rng.shuffle(rows)
    samples = rows[:num_samples]
    ref_pool = ds.ref_pool(samples[0]) if getattr(ds, "ref_sampling", "random") != "random" else (rows[num_samples:] or rows)
    refs_rows = (ref_pool * ((c["num_refs"] // max(1, len(ref_pool))) + 1))[: c["num_refs"]]
    refs = torch.stack([ds.img(r["target_path"]) for r in refs_rows]).unsqueeze(0).to(dev)
    if c.get("binary_target", False):
        refs = binarize_tensor(refs, c.get("binary_threshold", 0.35))
    s = se(refs)
    local = local_se(refs) if local_se is not None else None
    if local is not None and c.get("local_global_weight", 0.0):
        s = s + c.get("local_global_weight", 0.0) * local["global"]
    steps = c.get("sample_grid_steps", c.get("sample_steps", 30))
    strength = c.get("sample_grid_strength", 0.35)
    strengths = c.get("sample_grid_strengths") or [strength]
    strengths = [float(sv) for sv in strengths]

    cell, gap, left = 128, 12, 92
    show_direct = bool(c.get("sample_grid_direct_x0", False))
    show_clean = bool(c.get("sample_grid_show_clean", False))
    clean_mode = c.get("sample_grid_postprocess", c.get("sample_eval_postprocess", "none"))
    if show_clean and clean_mode in (None, "", "none", False):
        clean_mode = "clean"
    clean_th = c.get("postprocess_threshold", c.get("binary_threshold", 0.35))
    clean_sharp = c.get("postprocess_sharpness", 18.0)
    ncols = (
        2
        + len(strengths) * (2 if show_clean else 1)
        + ((2 if show_clean else 1) if show_direct else 0)
        + (1 if c.get("binary_target", False) else 0)
    )
    width = max(left + c["num_refs"] * (cell + gap) + 20, left + ncols * (cell + 72) + 20)
    height = 42 + cell + 44 + len(samples) * (cell + 32)
    canvas = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(canvas)
    guide = c.get("sample_guidance_scale", 1.0)
    d.text((8, 8), f"{title} | style_id={sid} | strengths={','.join(f'{sv:.2f}' for sv in strengths)} steps={steps} guide={guide}", fill="black")
    d.text((8, 32), "reference style images", fill="black")
    for i in range(c["num_refs"]):
        x0 = left + i * (cell + gap)
        canvas.paste(to_image(refs[0, i]), (x0, 42))
        d.text((x0 + 2, 42 + cell + 2), f"ref{i+1}", fill="black")
    y0 = 42 + cell + 44
    heads = ["content"]
    if show_direct:
        heads.append(f"direct s={strengths[0]:.2f}")
        if show_clean:
            heads.append(f"direct {clean_mode}")
    for sv in strengths:
        heads.append(f"gen s={sv:.2f}")
        if show_clean:
            heads.append(f"{clean_mode} s={sv:.2f}")
    if c.get("binary_target", False):
        heads.append("best bin")
    heads.append("GT target")
    for j, h in enumerate(heads):
        d.text((left + j * (cell + 72) + 2, y0 - 20), h, fill="black")
    for i, row in enumerate(samples):
        yt = y0 + i * (cell + 32)
        x = ds.img(row["content_path"]).unsqueeze(0).to(dev)
        y = ds.img(row["target_path"]).unsqueeze(0).to(dev)
        if c.get("binary_target", False):
            y = binarize_tensor(y, c.get("binary_threshold", 0.35))
        sid_t = torch.tensor([row_structure_id(row, 0)], device=dev)
        preds = [ddim_sample(net, x, s, c, steps, sv, local, sid_t, guide) for sv in strengths]
        direct = direct_x0_predict(net, x, s, c, strengths[0], local, sid_t) if show_direct else None
        d.text((8, yt + 4), f"U+{ord(row['char']):04X}", fill="black")
        ims = [to_image(x[0])]
        if show_direct:
            ims.append(to_image(direct[0]))
            if show_clean:
                ims.append(to_image(postprocess_glyph_tensor(direct, clean_mode, clean_th, clean_sharp)[0]))
        for pred in preds:
            ims.append(to_image(pred[0]))
            if show_clean:
                ims.append(to_image(postprocess_glyph_tensor(pred, clean_mode, clean_th, clean_sharp)[0]))
        if c.get("binary_target", False):
            best_idx = min(range(len(preds)), key=lambda k: ink_dice_loss(preds[k], y).mean().item())
            ims.append(to_image(binarize_tensor(preds[best_idx], c.get("binary_threshold", 0.35))[0]))
        ims.append(to_image(y[0]))
        for j, im in enumerate(ims):
            canvas.paste(im, (left + j * (cell + 72), yt))
        scores = []
        for sv, pred in zip(strengths, preds):
            pred_eval = postprocess_glyph_tensor(pred, clean_mode, clean_th, clean_sharp) if show_clean else pred
            l1 = (pred_eval - y).abs().mean().item()
            dice = ink_dice_loss(pred_eval, y).mean().item()
            scores.append(f"s={sv:.2f} L1={l1:.3f} D={dice:.3f}")
        d.text((left, yt + cell + 2), f"char={row['char']} " + " | ".join(scores)[:160], fill="black")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    se.train()
    if local_se is not None:
        local_se.train()
    net.train()


def make_loader(ds, c, shuffle=False):
    return DataLoader(
        ds,
        batch_size=c["batch_size"],
        shuffle=shuffle,
        num_workers=c.get("num_workers", 2),
        pin_memory=True,
        persistent_workers=c.get("num_workers", 2) > 0,
    )


def train_batches(dl, steps_per_epoch=None):
    if not steps_per_epoch:
        yield from enumerate(dl, 1)
        return
    it = iter(dl)
    for step in range(1, int(steps_per_epoch) + 1):
        try:
            z = next(it)
        except StopIteration:
            it = iter(dl)
            z = next(it)
        yield step, z


def restrict_dataset_for_debug(ds, c, name="train"):
    if not c.get("debug_overfit", False):
        return ds
    rng = random.Random(c.get("seed", 2026))
    styles = sorted(ds.by_style)
    rng.shuffle(styles)
    styles = styles[: int(c.get("debug_num_styles", 1))]
    chars = []
    rows = []
    for sid in styles:
        by_char = {}
        for r in ds.by_style[sid]:
            by_char.setdefault(r["char"], r)
        cs = sorted(by_char)
        rng.shuffle(cs)
        for ch in cs[: int(c.get("debug_num_chars", 16))]:
            chars.append(ch)
            rows.append(by_char[ch])
    if not rows:
        return ds
    ds.rows = rows
    ds.by_style = {}
    ds.by_char = {}
    for r in ds.rows:
        ds.by_style.setdefault(r["style_id"], []).append(r)
        ds.by_char.setdefault(r["char"], []).append(r)
    print(f"debug_overfit {name}: rows={len(ds.rows)} styles={styles} chars={''.join(chars[:32])}", flush=True)
    return ds


def clone_dataset_subset(ds, template):
    new = template
    new.rows = list(ds.rows)
    new.by_style = {}
    new.by_char = {}
    for r in new.rows:
        new.by_style.setdefault(r["style_id"], []).append(r)
        new.by_char.setdefault(r["char"], []).append(r)
    return new


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/writer_ddim.yaml")
    p.add_argument("--resume")
    a = p.parse_args()
    c = config(a.config)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True

    r = c["project_root"]
    Path(r, "checkpoints").mkdir(parents=True, exist_ok=True)
    Path(r, "outputs", "samples").mkdir(parents=True, exist_ok=True)
    train_manifest = c.get("train_manifest", f"{r}/data/processed/manifests/font_pretrain_train.jsonl")
    val_manifest = c.get("val_manifest", f"{r}/data/processed/manifests/font_pretrain_val.jsonl")
    train_filter = c.get("style_filter")
    val_filter = c.get("val_style_filter", train_filter)

    all_labeled = WriterDataset(train_manifest, r, c["num_refs"], False, "calligraphy_labeled")
    labeled_styles = sorted(all_labeled.by_style)
    rng = random.Random(c.get("seed", 2026))
    rng.shuffle(labeled_styles)
    holdout_styles = c.get("holdout_styles") or labeled_styles[: int(c.get("holdout_unseen_styles", 0))]
    holdout_styles = sorted(set(holdout_styles))
    seen_styles = sorted(set(labeled_styles) - set(holdout_styles))

    train_ds = WriterDataset(train_manifest, r, c["num_refs"], True, train_filter, exclude_styles=holdout_styles)
    val_seen_ds = WriterDataset(val_manifest, r, c["num_refs"], False, val_filter, include_styles=seen_styles) if seen_styles else None
    val_unseen_ds = WriterDataset(val_manifest, r, c["num_refs"], False, val_filter, include_styles=holdout_styles) if holdout_styles else None
    train_ds.allow_self_refs = bool(c.get("allow_self_refs", False))
    train_ds.target_ref_prob = float(c.get("target_ref_prob", 0.0))
    train_ds.target_ref_count = int(c.get("target_ref_count", 1))
    for _ds in [train_ds, val_seen_ds, val_unseen_ds]:
        if _ds is not None:
            _ds.ref_sampling = c.get("ref_sampling", "random")
            _ds.similar_ref_topk = int(c.get("similar_ref_topk", 64))
            _ds.similar_ref_candidates = int(c.get("similar_ref_candidates", 256))
    train_ds = restrict_dataset_for_debug(train_ds, c, "train")
    if c.get("debug_overfit", False):
        # Real overfit sanity check: validation must be exactly the same tiny set.
        # If train/val use different chars, failure may simply be generalization.
        val_seen_ds = clone_dataset_subset(train_ds, WriterDataset(train_manifest, r, c["num_refs"], False, train_filter))
        val_seen_ds.allow_self_refs = bool(c.get("allow_self_refs", False))
        val_seen_ds.ref_sampling = c.get("ref_sampling", "random")
        val_seen_ds.similar_ref_topk = int(c.get("similar_ref_topk", 64))
        val_seen_ds.similar_ref_candidates = int(c.get("similar_ref_candidates", 256))
        print(f"debug_overfit val_seen: reusing exact train rows={len(val_seen_ds)}", flush=True)
        val_unseen_ds = None
    dl = make_loader(train_ds, c, True)
    vdl_seen = make_loader(val_seen_ds, c, False) if val_seen_ds is not None else None
    vdl_unseen = make_loader(val_unseen_ds, c, False) if val_unseen_ds is not None else None

    print(
        f'device={dev} gpu={torch.cuda.get_device_name(0) if dev=="cuda" else "CPU"} '
        f"train={len(train_ds)} val_seen={len(val_seen_ds) if val_seen_ds else 0} "
        f"val_unseen={len(val_unseen_ds) if val_unseen_ds else 0} "
        f"train_styles={len(train_ds.by_style)} seen_styles={len(seen_styles)} unseen_styles={len(holdout_styles)} "
        f"filter={train_filter or 'any'} ref_sampling={c.get('ref_sampling','random')} "
        f"x0_content_w={c.get('x0_residual_content_weight',1.0)} batch={c['batch_size']} refs={c['num_refs']}",
        flush=True,
    )
    if holdout_styles:
        print("unseen_style_ids=" + ",".join(holdout_styles), flush=True)

    se = StyleEncoder(c["style_dim"]).to(dev)
    model_type = c.get("model_type", "ddim")
    local_se = LocalStyleEncoder(c.get("local_base", 32), c["style_dim"]).to(dev) if model_type == "local_ddim" else None
    if model_type == "local_ddim":
        net = WriterLocalUNet(c["base_channels"], c["style_dim"], c.get("local_base", 32), c.get("num_structures", 12)).to(dev)
    else:
        net = WriterUNet(c["base_channels"], c["style_dim"]).to(dev)
    configure_condition_strengths(net, c)
    if c.get("freeze_style_encoder", False):
        for p0 in se.parameters():
            p0.requires_grad_(False)
    if local_se is not None and c.get("freeze_local_style_encoder", False):
        for p0 in local_se.parameters():
            p0.requires_grad_(False)
    cls_w = c.get("lambda_cls", c.get("lambda_style_cls", 0.0))
    style_to_idx = {s: i for i, s in enumerate(sorted(s for s in train_ds.by_style if not s.startswith("calligraphy_unlabeled")))}
    cls = torch.nn.Linear(c["style_dim"], len(style_to_idx)).to(dev) if cls_w > 0 and len(style_to_idx) > 1 else None
    opt = rebuild_optimizer_with_new_lr(se, local_se, net, cls, c, [])
    params = [p0 for group in opt.param_groups for p0 in group["params"]]
    T = c["timesteps"]
    betas = torch.linspace(1e-4, 0.02, T, device=dev)
    abar = torch.cumprod(1 - betas, 0)
    ema = copy.deepcopy(net).eval() if c.get("ema", True) else None
    sc = torch.amp.GradScaler("cuda", enabled=dev == "cuda" and c.get("amp", True))
    start, best, bad_epochs = 0, 1e9, 0

    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        se.load_state_dict(ck["style"])
        missing_keys = []
        if c.get("allow_partial_resume", model_type == "local_ddim"):
            msg = net.load_state_dict(ck["model"], strict=False)
            missing_keys = list(msg.missing_keys)
            print(f"partial model resume: missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}", flush=True)
            if c.get("print_missing_keys", True) and msg.missing_keys:
                print("missing keys:", flush=True)
                for k in msg.missing_keys:
                    print(f"  {k}", flush=True)
            if c.get("print_missing_keys", True) and msg.unexpected_keys:
                print("unexpected keys:", flush=True)
                for k in msg.unexpected_keys:
                    print(f"  {k}", flush=True)
        else:
            net.load_state_dict(ck["model"])
        if local_se is not None and ck.get("local_style") is not None:
            local_se.load_state_dict(ck["local_style"], strict=False)
        if cls is not None and ck.get("style_classifier") is not None:
            try:
                cls.load_state_dict(ck["style_classifier"])
            except Exception:
                pass
        if ema is not None and ck.get("ema_model") is not None:
            if c.get("allow_partial_resume", model_type == "local_ddim"):
                ema.load_state_dict(ck["ema_model"], strict=False)
            else:
                ema.load_state_dict(ck["ema_model"])
        configure_condition_strengths(net, c)
        configure_condition_strengths(ema, c)
        if c.get("reset_output_head", False):
            reset_output_head_for_x0(net, c.get("x0_output_bias", 0.0))
            reset_output_head_for_x0(ema, c.get("x0_output_bias", 0.0))
        if c.get("reset_optimizer", False):
            opt = rebuild_optimizer_with_new_lr(se, local_se, net, cls, c, missing_keys)
            params = [p0 for group in opt.param_groups for p0 in group["params"]]
        if not c.get("reset_optimizer", False) and ck.get("optimizer") is not None:
            opt.load_state_dict(ck["optimizer"])
        for group in opt.param_groups:
            group["lr"] = c["lr"]
        if not c.get("reset_optimizer", False) and ck.get("scaler") is not None and sc.is_enabled():
            sc.load_state_dict(ck["scaler"])
        start = ck.get("epoch", 0)
        best = 1e9 if c.get("reset_best", False) else ck.get("best_score", best)
        print(f"resumed from {a.resume} at epoch {start}", flush=True)

    print(f'training plan: run {c["epochs"]} epochs, target epoch {start+c["epochs"]}, lr={c["lr"]}, cls_w={cls_w}', flush=True)
    prefix = c.get("ckpt_prefix", "writer_ddim")
    patience = int(c.get("early_stop_patience", 0))

    for ep in range(c["epochs"]):
        epno = ep + 1 + start
        meter = {k: 0.0 for k in ["loss", "eps", "l1", "wl1", "ssim", "dice", "edge", "bce", "ink", "bg", "style", "cls"]}
        n = 0
        skipped = 0
        t0 = time.time()
        steps_this_epoch = c.get("steps_per_epoch")
        total_steps = int(steps_this_epoch) if steps_this_epoch else len(dl)
        for step, z in train_batches(dl, steps_this_epoch):
            x, y, refs = [z[k].to(dev, non_blocking=True) for k in ["content", "target", "refs"]]
            neg = z["neg"].to(dev, non_blocking=True)
            structure_id = z["structure_id"].to(dev, non_blocking=True)
            cond_x = condition_content(x, c)
            cond_x = maybe_drop_content(cond_x, c.get("content_dropout_prob", 0.0))
            if c.get("binary_target", False):
                y = binarize_tensor(y, c.get("binary_threshold", 0.35))
                refs = binarize_tensor(refs, c.get("binary_threshold", 0.35))
                neg = binarize_tensor(neg, c.get("binary_threshold", 0.35))
            t = torch.randint(0, T, (len(y),), device=dev)
            eps = torch.randn_like(y)
            if c.get("prediction_type", "eps") in ("x0", "x0_residual"):
                xt, x0_target, at, t = make_x0_pair(x, y, t, eps, abar, c)
            else:
                xt, eps_target, at, t = make_noisy_pair(x, y, t, eps, abar, c)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=sc.is_enabled()):
                s = se(refs)
                local = local_se(refs) if local_se is not None else None
                if local is not None and c.get("local_global_weight", 0.0):
                    s = s + c.get("local_global_weight", 0.0) * local["global"]
                s_model, local_model = drop_style_condition(s, local, c.get("style_dropout_prob", 0.0))
                pred = forward_model(net, xt, t, cond_x, s_model, local_model, structure_id)
                if c.get("prediction_type", "eps") in ("x0", "x0_residual"):
                    x0 = model_output_to_x0(pred, x, c)
                    le = (x0 - x0_target).square().mean()
                else:
                    x0 = ((xt - (1 - at).sqrt() * pred) / at.sqrt()).clamp(-1, 1)
                    le = (pred - eps_target).square().mean()
                l1 = (x0 - y).abs().mean()
                wl1 = weighted_l1_loss(x0, y, x, c.get("ink_weight", 8.0), c.get("content_weight_in_wl1", 0.5))
                sl = ssim_loss(x0, y)
                dloss = ink_dice_loss(x0, y).mean()
                el = sobel_edge_loss(x0, y)
                bce = ink_bce_loss(x0, y)
                ial = ink_amount_loss(x0, y)
                bgl = background_noise_loss(x0, y, c.get("bg_noise_threshold", 0.08))
                statsl = calligraphy_style_stats_loss(x0, refs)
                tripl = calligraphy_style_triplet_loss(x0, refs, x, c.get("style_triplet_margin", 0.05))
                binconf = binary_confidence_loss(x0)
                sx = se(x0.unsqueeze(1))
                st = torch.nn.functional.mse_loss(torch.nn.functional.normalize(sx, dim=1), torch.nn.functional.normalize(s.detach(), dim=1))
                scl = style_contrastive_loss(se, x0, y, neg, c.get("style_contrast_temp", 0.1)) if c.get("lambda_style_contrast", 0.0) > 0 else x0.new_tensor(0.0)
                closs = x0.new_tensor(0.0)
                if cls is not None:
                    ids = torch.tensor([style_to_idx.get(sid, -1) for sid in z["style_id"]], device=dev)
                    keep = ids.ge(0)
                    if keep.any():
                        closs = torch.nn.functional.cross_entropy(cls(s[keep]), ids[keep])
                loss = (
                    c.get("lambda_eps", 1.0) * le
                    + c.get("lambda_l1", 0.0) * l1
                    + c.get("lambda_wl1", 0.0) * wl1
                    + c.get("lambda_ssim", 0.0) * sl
                    + c.get("lambda_dice", 0.0) * dloss
                    + c.get("lambda_style", 0.0) * st
                    + c.get("lambda_style_contrast", 0.0) * scl
                    + c.get("lambda_edge", 0.0) * el
                    + c.get("lambda_ink_bce", 0.0) * bce
                    + c.get("lambda_ink_amount", 0.0) * ial
                    + c.get("lambda_bg_noise", 0.0) * bgl
                    + c.get("lambda_style_stats", 0.0) * statsl
                    + c.get("lambda_style_triplet", 0.0) * tripl
                    + c.get("lambda_binary_confidence", 0.0) * binconf
                    + cls_w * closs
                )
            if not torch.isfinite(loss):
                skipped += x.size(0)
                opt.zero_grad(set_to_none=True)
                print(
                    f"warning: skipped non-finite batch at epoch {epno} step {step}; "
                    f"loss={float(loss.detach().cpu()) if loss.numel() == 1 else 'non-scalar'}",
                    flush=True,
                )
                continue
            sc.scale(loss).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1)
            sc.step(opt)
            sc.update()
            if ema is not None:
                ema_update(ema, net, c.get("ema_decay", 0.999))
            bs = x.size(0)
            n += bs
            vals = {"loss": loss, "eps": le, "l1": l1, "wl1": wl1, "ssim": sl, "dice": dloss, "edge": el, "bce": bce, "ink": ial, "bg": bgl, "style": st + scl + statsl + tripl + binconf, "cls": closs}
            for k, v in vals.items():
                meter[k] += v.item() * bs
            if c.get("log_every") and step % c["log_every"] == 0:
                print(
                    f'epoch {epno} step {step}/{total_steps} loss={meter["loss"]/n:.4f} eps={meter["eps"]/n:.4f} '
                    f'wL1={meter["wl1"]/n:.4f} dice={meter["dice"]/n:.4f} edge={meter["edge"]/n:.4f} '
                    f'ssim={meter["ssim"]/n:.4f} ink={meter["ink"]/n:.4f} bg={meter["bg"]/n:.4f} '
                    f'cls={meter["cls"]/n:.4f} elapsed={time.time()-t0:.0f}s',
                    flush=True,
                )
            if not steps_this_epoch and c.get("max_train_batches") and n >= c["max_train_batches"] * c["batch_size"]:
                break

        if n == 0:
            raise RuntimeError(f"epoch {epno} had no finite training batches; check data/loss configuration")
        eval_net = ema if ema is not None else net
        val_seen = validate(se, local_se, eval_net, vdl_seen, dev, c, abar, c.get("max_val_batches", 32))
        val_unseen = validate(se, local_se, eval_net, vdl_unseen, dev, c, abar, c.get("max_val_batches", 32))
        sample_seen = None
        sample_unseen = None
        if c.get("use_sampled_val", True):
            sample_seen = validate_sampled(se, local_se, eval_net, vdl_seen, dev, c, c.get("sample_val_batches", 4))
            sample_unseen = validate_sampled(se, local_se, eval_net, vdl_unseen, dev, c, c.get("sample_val_batches", 4))
            score = combined_score(sample_seen, sample_unseen, c)
        else:
            score = combined_score(val_seen, val_unseen, c)
        improved = score < best

        def fmt(prefix_name, v):
            if v is None:
                return f"{prefix_name}=none"
            eps_part = f' {prefix_name}_eps={v["eps"]:.4f}' if "eps" in v else ""
            return (
                f'{prefix_name}_score={val_score(v, c):.4f}{eps_part} '
                f'{prefix_name}_L1={v["l1"]:.4f} {prefix_name}_wL1={v["wl1"]:.4f} '
                f'{prefix_name}_Dice={v["dice"]:.4f} {prefix_name}_SSIMloss={v["ssim"]:.4f} '
                f'{prefix_name}_Ink={v.get("ink", 0.0):.4f} {prefix_name}_BG={v.get("bg", 0.0):.4f} '
                f'{prefix_name}_Style={v.get("style", 0.0):.4f}'
            )

        print(
            f'epoch {epno}: loss={meter["loss"]/n:.4f} eps={meter["eps"]/n:.4f} L1={meter["l1"]/n:.4f} '
            f'wL1={meter["wl1"]/n:.4f} dice={meter["dice"]/n:.4f} edge={meter["edge"]/n:.4f} '
            f'bce={meter["bce"]/n:.4f} ink={meter["ink"]/n:.4f} bg={meter["bg"]/n:.4f} '
            f'style={meter["style"]/n:.4f} cls={meter["cls"]/n:.4f} '
            f'SSIMloss={meter["ssim"]/n:.4f} {fmt("val_seen", val_seen)} {fmt("val_unseen", val_unseen)} '
            f'{fmt("sample_seen", sample_seen)} {fmt("sample_unseen", sample_unseen)} '
            f'best_score={min(best, score):.4f} improved={improved} skipped={skipped} time={time.time()-t0:.0f}s',
            flush=True,
        )

        ck = {
            "model": net.state_dict(),
            "ema_model": ema.state_dict() if ema is not None else None,
            "style": se.state_dict(),
            "local_style": local_se.state_dict() if local_se is not None else None,
            "style_classifier": cls.state_dict() if cls is not None else None,
            "style_to_idx": style_to_idx,
            "optimizer": opt.state_dict(),
            "scaler": sc.state_dict() if sc.is_enabled() else None,
            "config": c,
            "epoch": epno,
            "best_score": min(best, score),
            "val_seen": val_seen,
            "val_unseen": val_unseen,
            "sample_seen": sample_seen,
            "sample_unseen": sample_unseen,
            "unseen_styles": holdout_styles,
        }
        save_ckpt(f"{r}/checkpoints/{prefix}_last.pt", ck)
        if improved:
            best = score
            bad_epochs = 0
            save_ckpt(f"{r}/checkpoints/{prefix}_best.pt", ck)
        else:
            bad_epochs += 1
        if epno % c["save_every"] == 0 or ep + 1 == c["epochs"]:
            save_ckpt(f"{r}/checkpoints/{prefix}_epoch{epno}.pt", ck)

        if c.get("sample_every", 1) and (epno % c.get("sample_every", 1) == 0 or improved):
            save_sample_grid(f"{r}/outputs/samples/{prefix}_epoch{epno}_seen.png", se, local_se, eval_net, val_seen_ds, dev, c, f"epoch {epno} seen")
            if val_unseen_ds is not None:
                save_sample_grid(f"{r}/outputs/samples/{prefix}_epoch{epno}_unseen.png", se, local_se, eval_net, val_unseen_ds, dev, c, f"epoch {epno} unseen")

        if patience > 0 and bad_epochs >= patience:
            print(f"early stop: no val_score improvement for {bad_epochs} epochs (patience={patience})", flush=True)
            break


if __name__ == "__main__":
    main()
