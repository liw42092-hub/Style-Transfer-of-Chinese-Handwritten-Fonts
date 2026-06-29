"""Unified qualitative test for pix2pix GAN and writer-conditioned DDIM.

The grid fixes one writer/style and renders several target characters.  This
is easier to judge than mixing many random styles in one figure.
"""
import argparse
import random
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from datasets import WriterDataset
from models.losses import content_edge_condition, ink_dice_loss
from models.local_style import LocalStyleEncoder
from models.pix2pix import Generator
from models.style_encoder import StyleEncoder
from models.unet_ddim import WriterUNet
from models.unet_local_ddim import WriterLocalUNet

# Common Chinese chars written with unicode escapes to avoid Windows mojibake.
COMMON = (
    "\u7684\u4e00\u662f\u5728\u4e0d\u4e86\u6709\u548c\u4eba\u4e2d"
    "\u5927\u4e3a\u4e0a\u4e2a\u56fd\u6211\u4ee5\u8981\u4ed6\u65f6"
    "\u6765\u7528\u4eec\u751f\u5230\u4f5c\u5730\u4e8e\u51fa\u5c31"
    "\u5206\u5bf9\u6210\u4f1a\u53ef\u4e3b\u53d1\u5e74\u52a8\u540c"
    "\u5de5\u4e5f\u80fd\u4e0b\u8fc7\u5b50\u8bf4"
)


def to_image(x):
    a = ((x.detach().cpu().clamp(-1, 1)[0] + 1) * 127.5).byte().numpy()
    return Image.fromarray(a, "L").convert("RGB")


def binarize_tensor(x, threshold=0.35):
    ink = (1 - x) / 2
    return torch.where(ink > threshold, torch.full_like(x, -1.0), torch.full_like(x, 1.0))


def postprocess_glyph_tensor(x, mode="none", threshold=0.35, sharpness=18.0):
    if mode in (None, "", "none", False):
        return x
    ink = ((1 - x) / 2).clamp(0, 1)
    if mode == "binary":
        ink = (ink > float(threshold)).to(x.dtype)
    elif mode == "clean":
        ink = torch.sigmoid((ink - float(threshold)) * float(sharpness))
    else:
        raise ValueError(f"Unknown postprocess mode: {mode}")
    return (1 - 2 * ink).clamp(-1, 1)


def ref_style_map(refs, mode="min"):
    if mode in ("none", None, False):
        return None
    if mode == "mean":
        return refs.mean(1)
    return refs.min(1).values


def gan_output(raw, content, c):
    if not c.get("gan_residual_output", False):
        return raw
    content_w = float(c.get("gan_content_weight", 1.0))
    base = content_w * content + (1.0 - content_w) * torch.ones_like(content)
    return (base + float(c.get("gan_residual_scale", 0.35)) * raw).clamp(-1, 1)


def choose_style(ds, style_id=None, prefer="calligraphy"):
    if style_id:
        if style_id not in ds.by_style:
            raise ValueError(f"style_id not found: {style_id}")
        return style_id
    candidates = []
    for sid, rows in ds.by_style.items():
        if prefer in {"calligraphy", "calligraphy_labeled"} and sid.startswith("calligraphy_unlabeled"):
            continue
        if prefer == "calligraphy_unlabeled" and not sid.startswith("calligraphy_unlabeled"):
            continue
        if prefer in {"handwriting", "casia_correct"} and not sid.startswith("casia_correct_"):
            continue
        if prefer == "casia" and not sid.startswith("casia_"):
            continue
        if prefer in {"calligraphy", "calligraphy_labeled", "calligraphy_all"} and (sid.startswith("casia_") or sid.startswith("casia_correct_")):
            continue
        candidates.append((len({r["char"] for r in rows}), len(rows), sid))
    if not candidates and prefer != "any":
        return choose_style(ds, None, "any")
    return sorted(candidates, reverse=True)[0][2]


def select_rows(rows, n, chars=None, seed=2026):
    by_char = {}
    for r in rows:
        by_char.setdefault(r["char"], r)
    wanted = list(chars) if chars else [c for c in COMMON if c in by_char]
    picked = [by_char[c] for c in wanted if c in by_char]
    if len(picked) < n:
        rest = [r for ch, r in by_char.items() if r not in picked]
        random.Random(seed).shuffle(rest)
        picked += rest
    return picked[:n]


def forward_model(model, xt, t, x, s, local=None, structure_id=None):
    if local is None:
        return model(xt, t, x, s)
    return model(xt, t, x, s, local, structure_id)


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
        return content_edge_condition(x)
    raise ValueError(f"Unknown content_condition_mode={mode}")


def row_structure_id(row, default=0):
    try:
        return int(row.get("structure_id", default))
    except Exception:
        return int(default)


def _set_gate_min(module, target):
    if target is None or not hasattr(module, "gate"):
        return
    target = max(min(float(target), 0.95), -0.95)
    with torch.no_grad():
        cur = float(module.gate.tanh().detach().cpu())
        if abs(cur) < abs(target):
            module.gate.copy_(torch.atanh(module.gate.new_tensor(target)))


def configure_condition_strengths(net, c):
    if net is None:
        return
    for name, m in net.named_modules():
        if name.startswith("fuse_c") and c.get("content_fuse_scale") is not None and hasattr(m, "scale"):
            m.scale = float(c["content_fuse_scale"])
        elif name.startswith("fuse_s") and c.get("style_fuse_scale") is not None and hasattr(m, "scale"):
            m.scale = float(c["style_fuse_scale"])
            _set_gate_min(m, c.get("style_gate_min"))
        elif name.startswith("ada_s") and c.get("style_ada_scale") is not None and hasattr(m, "scale"):
            m.scale = float(c["style_ada_scale"])
            _set_gate_min(m, c.get("style_ada_gate_min"))
        elif name.startswith("attn_s") and c.get("style_attn_scale") is not None and hasattr(m, "scale"):
            m.scale = float(c["style_attn_scale"])
            _set_gate_min(m, c.get("style_attn_gate_min"))


def model_output_to_x0(raw, content, c):
    if c.get("prediction_type", "eps") == "x0_residual":
        delta = raw if c.get("x0_residual_activation", "tanh") == "linear" else torch.tanh(raw)
        content_w = float(c.get("x0_residual_content_weight", 1.0))
        base = content_w * content + (1.0 - content_w) * torch.ones_like(content)
        return (base + float(c.get("x0_residual_scale", 1.0)) * delta).clamp(-1, 1)
    return raw.clamp(-1, 1)


@torch.no_grad()
def ddim_sample(model, x, s, c, steps, init_mode="content", strength=0.65, local=None, structure_id=None, guidance_scale=1.0):
    dev = x.device
    T = c["timesteps"]
    betas = torch.linspace(1e-4, 0.02, T, device=dev)
    abar = torch.cumprod(1 - betas, 0)
    start_t = T - 1 if init_mode == "noise" else max(1, min(T - 1, int((T - 1) * strength)))
    noise = torch.randn_like(x)
    if init_mode == "noise":
        pred = noise
    else:
        at = abar[start_t]
        pred = at.sqrt() * x + (1 - at).sqrt() * noise
    cond = condition_content(x, c)
    x0 = pred
    ids = torch.linspace(start_t, 0, steps, device=dev).long()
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
def direct_x0_predict(model, x, s, c, strength=0.10, local=None, structure_id=None, guidance_scale=1.0):
    dev = x.device
    T = c["timesteps"]
    betas = torch.linspace(1e-4, 0.02, T, device=dev)
    abar = torch.cumprod(1 - betas, 0)
    t = torch.full((len(x),), max(1, min(T - 1, int((T - 1) * strength))), device=dev, dtype=torch.long)
    at = abar[t, None, None, None]
    xt = at.sqrt() * x + (1 - at).sqrt() * torch.randn_like(x)
    cond = condition_content(x, c)
    model_out = forward_model(model, xt, t, cond, s, local, structure_id)
    if guidance_scale and guidance_scale != 1.0:
        uncond = forward_model(model, xt, t, cond, torch.zeros_like(s), zero_local(local), structure_id)
        model_out = uncond + guidance_scale * (model_out - uncond)
    if c.get("prediction_type", "eps") in ("x0", "x0_residual"):
        return model_output_to_x0(model_out, x, c)
    return ((xt - (1 - at).sqrt() * model_out) / at.sqrt()).clamp(-1, 1)


def main():
    p = argparse.ArgumentParser(description="Visual test for GAN or DDIM style transfer checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", default="data/processed/manifests/font_pretrain_test.jsonl")
    p.add_argument("--out", default="outputs/test_style_transfer.png")
    p.add_argument("--num_refs", type=int, default=8)
    p.add_argument("--num_samples", type=int, default=6)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--style_id")
    p.add_argument("--style_kind", choices=["handwriting", "casia_correct", "casia", "calligraphy", "calligraphy_labeled", "calligraphy_all", "calligraphy_unlabeled", "any"], default="calligraphy")
    p.add_argument("--chars", help="Optional exact Chinese characters to visualize.")
    p.add_argument("--ref_sampling", choices=["auto", "random", "similar_content"], default="auto", help="How to choose reference chars inside the selected style.")
    p.add_argument("--similar_ref_topk", type=int, default=64)
    p.add_argument("--similar_ref_candidates", type=int, default=256)
    p.add_argument("--adaptive_refs", action="store_true", help="Choose structure-similar refs separately for each target row.")
    p.add_argument("--init_mode", choices=["content", "noise"], default="content", help="DDIM only: content init is recommended for style transfer.")
    p.add_argument("--strength", type=float, default=0.65, help="DDIM content-init noise strength, 0..1.")
    p.add_argument("--strengths", help="DDIM only: comma-separated strengths to compare in one grid, e.g. 0.25,0.35,0.50,0.65.")
    p.add_argument("--guidance_scale", type=float, help="DDIM only: style classifier-free guidance scale. Values 1.2-2.0 can strengthen style.")
    p.add_argument("--include_direct", action="store_true", help="DDIM only: also show one-step direct x0 output for diagnosing sampler blur.")
    p.add_argument("--postprocess", choices=["none", "clean", "binary"], default="none", help="Clean gray halos in displayed/scored generated glyphs.")
    p.add_argument("--show_clean", action="store_true", help="Show raw and postprocessed outputs side by side. Requires --postprocess clean/binary.")
    p.add_argument("--post_threshold", type=float, default=0.35, help="Ink threshold for --postprocess.")
    p.add_argument("--post_sharpness", type=float, default=18.0, help="Soft-threshold sharpness for --postprocess clean.")
    p.add_argument("--raw_model", action="store_true", help="DDIM only: use raw model instead of EMA for diagnosis.")
    a = p.parse_args()

    random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = Path(a.checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}. Train first, then test pix2pix_last.pt or writer_ddim_last.pt.")
    ck = torch.load(ckpt, map_location=dev)
    c = ck["config"]
    root = Path(c["project_root"])
    manifest = Path(a.manifest)
    manifest = manifest if manifest.is_absolute() else root / manifest
    ds = WriterDataset(manifest, root, a.num_refs, False)
    ref_sampling = c.get("ref_sampling", "random") if a.ref_sampling == "auto" else a.ref_sampling
    ds.ref_sampling = ref_sampling
    ds.similar_ref_topk = a.similar_ref_topk
    ds.similar_ref_candidates = a.similar_ref_candidates

    sid = choose_style(ds, a.style_id, a.style_kind)
    pool = ds.by_style[sid]
    rows = select_rows(pool, a.num_samples, a.chars, a.seed)
    ref_pool = ds.ref_pool(rows[0]) if ref_sampling != "random" else ([r for r in pool if r not in rows] or pool)
    refs_rows = (ref_pool * ((a.num_refs // max(1, len(ref_pool))) + 1))[: a.num_refs]
    refs = torch.stack([ds.img(r["target_path"]) for r in refs_rows]).unsqueeze(0).to(dev)
    if ck["config"].get("binary_target", False):
        refs = binarize_tensor(refs, ck["config"].get("binary_threshold", 0.35))

    se = StyleEncoder(c.get("style_dim", 256)).to(dev)
    se.load_state_dict(ck["style"])
    se.eval()
    local_se = None
    if "generator" in ck:
        model_name = "GAN"
        model = Generator(c.get("style_dim", 256), c.get("gan_in_channels", 1)).to(dev)
        model.load_state_dict(ck["generator"])
        model.eval()
    else:
        if c.get("model_type") == "local_ddim":
            model_name = "LocalDDIM"
            local_se = LocalStyleEncoder(c.get("local_base", 32), c.get("style_dim", 256)).to(dev)
            if ck.get("local_style") is not None:
                local_se.load_state_dict(ck["local_style"])
            local_se.eval()
            model = WriterLocalUNet(c["base_channels"], c["style_dim"], c.get("local_base", 32), c.get("num_structures", 12)).to(dev)
        else:
            model_name = "DDIM"
            model = WriterUNet(c["base_channels"], c["style_dim"]).to(dev)
        model.load_state_dict(ck["model"] if a.raw_model else (ck.get("ema_model") or ck["model"]), strict=False)
        configure_condition_strengths(model, c)
        model.eval()

    s = se(refs)
    local = local_se(refs) if local_se is not None else None
    if local is not None and c.get("local_global_weight", 0.0):
        s = s + c.get("local_global_weight", 0.0) * local["global"]
    strengths = [float(x) for x in a.strengths.split(",")] if a.strengths else [a.strength]
    if model_name == "GAN":
        strengths = [a.strength]

    cell, gap, left = 128, 14, 96
    show_clean = a.show_clean and a.postprocess != "none"
    include_direct = bool(a.include_direct and model_name != "GAN")
    pred_cols = len(strengths) * (2 if show_clean else 1)
    direct_cols = (2 if show_clean else 1) if include_direct else 0
    bin_col = 1 if c.get("binary_target", False) else 0
    cols = 2 + pred_cols + direct_cols + bin_col
    width = max(left + a.num_refs * (cell + gap) + 20, left + cols * (cell + 80) + 20)
    height = 44 + cell + 44 + len(rows) * (cell + 34)
    canvas = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(canvas)
    guide = a.guidance_scale if a.guidance_scale is not None else c.get("sample_guidance_scale", 1.0)
    d.text((8, 8), f"{model_name} ckpt={ckpt.name} | style={sid} | refs={a.num_refs} | ref={ref_sampling}{'/adaptive' if a.adaptive_refs else ''} | init={a.init_mode} | guide={guide} | post={a.postprocess}", fill="black")
    d.text((8, 34), "reference style images" + (" (row-adaptive; shown for first row)" if a.adaptive_refs else ""), fill="black")
    for i in range(a.num_refs):
        x0 = left + i * (cell + gap)
        canvas.paste(to_image(refs[0, i]), (x0, 44))
        d.text((x0 + 2, 44 + cell + 2), f"ref{i+1}", fill="black")

    y0 = 44 + cell + 44
    heads = ["content"]
    if include_direct:
        heads.append(f"direct s={strengths[0]:.2f}" if not show_clean else f"direct raw s={strengths[0]:.2f}")
        if show_clean:
            heads.append(f"direct {a.postprocess}")
    if model_name == "GAN":
        heads.append(f"{model_name} generated" if a.postprocess == "none" or show_clean else f"{model_name} {a.postprocess}")
        if show_clean:
            heads.append(f"{model_name} {a.postprocess}")
    else:
        for sval in strengths:
            heads.append(f"{model_name} s={sval:.2f}" if a.postprocess == "none" or show_clean else f"{model_name} {a.postprocess} s={sval:.2f}")
            if show_clean:
                heads.append(f"{a.postprocess} s={sval:.2f}")
    if c.get("binary_target", False):
        heads += ["best bin"]
    heads += ["GT target"]
    for j, h in enumerate(heads):
        d.text((left + j * (cell + 80) + 2, y0 - 20), h, fill="black")

    scores = []
    for row_i, row in enumerate(rows):
        y_top = y0 + row_i * (cell + 34)
        x = ds.img(row["content_path"]).unsqueeze(0).to(dev)
        y = ds.img(row["target_path"]).unsqueeze(0).to(dev)
        if c.get("binary_target", False):
            y = binarize_tensor(y, c.get("binary_threshold", 0.35))
        if a.adaptive_refs:
            row_ref_pool = ds.ref_pool(row) if ref_sampling != "random" else ([r for r in pool if r is not row] or pool)
            row_refs_rows = (row_ref_pool * ((a.num_refs // max(1, len(row_ref_pool))) + 1))[: a.num_refs]
            row_refs = torch.stack([ds.img(r["target_path"]) for r in row_refs_rows]).unsqueeze(0).to(dev)
            if ck["config"].get("binary_target", False):
                row_refs = binarize_tensor(row_refs, ck["config"].get("binary_threshold", 0.35))
            s_row = se(row_refs)
            local_row = local_se(row_refs) if local_se is not None else None
            if local_row is not None and c.get("local_global_weight", 0.0):
                s_row = s_row + c.get("local_global_weight", 0.0) * local_row["global"]
        else:
            s_row, local_row = s, local
        sid_t = torch.tensor([row_structure_id(row, 0)], device=dev)
        if model_name == "GAN":
            if a.adaptive_refs:
                gan_rmap = ref_style_map(row_refs, c.get("gan_ref_map", "min"))
            else:
                gan_rmap = ref_style_map(refs, c.get("gan_ref_map", "min"))
            preds = [gan_output(model(x, s_row, gan_rmap), x, c)]
        else:
            preds = [ddim_sample(model, x, s_row, c, a.steps, a.init_mode, sval, local_row, sid_t, guide) for sval in strengths]
        eval_preds = [postprocess_glyph_tensor(pred, a.postprocess, a.post_threshold, a.post_sharpness) for pred in preds]
        direct = direct_x0_predict(model, x, s_row, c, strengths[0], local_row, sid_t, guide) if include_direct else None
        direct_eval = postprocess_glyph_tensor(direct, a.postprocess, a.post_threshold, a.post_sharpness) if direct is not None else None
        d.text((8, y_top + 4), f"U+{ord(row['char']):04X}", fill="black")
        ims = [to_image(x[0])]
        if include_direct:
            ims.append(to_image((direct_eval if a.postprocess != "none" and not show_clean else direct)[0]))
            if show_clean:
                ims.append(to_image(direct_eval[0]))
        for pred, pred_eval in zip(preds, eval_preds):
            ims.append(to_image((pred_eval if a.postprocess != "none" and not show_clean else pred)[0]))
            if show_clean:
                ims.append(to_image(pred_eval[0]))
        if c.get("binary_target", False):
            best_idx = min(range(len(eval_preds)), key=lambda i: ink_dice_loss(eval_preds[i], y).mean().item())
            ims.append(to_image(binarize_tensor(eval_preds[best_idx], c.get("binary_threshold", 0.35))[0]))
        ims += [to_image(y[0])]
        row_scores = []
        for pred in eval_preds:
            l1 = (pred - y).abs().mean().item()
            dice = ink_dice_loss(pred, y).mean().item()
            row_scores.append((l1, dice))
            scores.append((l1, dice))
        for j, im in enumerate(ims):
            canvas.paste(im, (left + j * (cell + 80), y_top))
        score_txt = " | ".join([f"s={strengths[i]:.2f} L1={l1:.3f} D={dice:.3f}" for i, (l1, dice) in enumerate(row_scores)])
        d.text((left, y_top + cell + 3), score_txt[:120], fill="black")

    out = Path(a.out)
    out = out if out.is_absolute() else root / out
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    ml1 = sum(x for x, _ in scores) / len(scores)
    mdice = sum(x for _, x in scores) / len(scores)
    print(f"model={model_name}; style={sid}; samples={len(scores)}; mean_L1={ml1:.4f}; mean_dice={mdice:.4f}; saved={out}")


if __name__ == "__main__":
    main()
