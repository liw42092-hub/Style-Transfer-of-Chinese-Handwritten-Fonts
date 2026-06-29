import argparse
import itertools
import random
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
    ink_bce_loss,
    ink_dice_loss,
    ssim_loss,
    weighted_l1_loss,
    sobel_edge_loss,
)
from models.pix2pix import Generator, PatchDiscriminator
from models.style_encoder import StyleEncoder


def params_are_finite(module):
    return all(torch.isfinite(p).all().item() for p in module.parameters())


def gan_output(raw, content, c):
    if not c.get("gan_residual_output", False):
        return raw
    content_w = float(c.get("gan_content_weight", 1.0))
    base = content_w * content + (1.0 - content_w) * torch.ones_like(content)
    return (base + float(c.get("gan_residual_scale", 0.35)) * raw).clamp(-1, 1)


def reset_generator_output_head(g, bias=0.0):
    last = None
    for m in g.out.modules():
        if isinstance(m, torch.nn.Conv2d):
            last = m
    if last is not None:
        torch.nn.init.zeros_(last.weight)
        if last.bias is not None:
            torch.nn.init.constant_(last.bias, float(bias))
        print(f"reset GAN output head for residual: bias={bias}", flush=True)


def ref_style_map(refs, mode="min"):
    """Aggregate K reference glyphs into one style texture channel.

    Tensors are in [-1, 1], black ink is smaller.  min() gives a union-like
    calligraphy texture map; mean() is smoother but weaker.
    """
    if mode in ("none", None, False):
        return None
    if mode == "mean":
        return refs.mean(1)
    return refs.min(1).values


def gan_condition(x, refs, c):
    rmap = ref_style_map(refs, c.get("gan_ref_map", "min"))
    if c.get("gan_in_channels", 1) > 1:
        return torch.cat([x, rmap if rmap is not None else torch.ones_like(x)], 1), rmap
    return x, rmap


def to_image(x):
    a = ((x.detach().cpu().clamp(-1, 1)[0] + 1) * 127.5).byte().numpy()
    return Image.fromarray(a, "L").convert("RGB")


def clean_glyph_tensor(x, threshold=0.50):
    """Hard preview for glyph readability.

    This is only used for sample grids.  Training and checkpoint metrics still
    use the raw model output, but the extra preview makes it easier to judge
    whether a blurry result already contains the correct character skeleton.
    """
    m = ((1 - x) / 2).clamp(0, 1)
    return torch.where(m > threshold, torch.full_like(x, -1), torch.ones_like(x))


@torch.no_grad()
def validate(se, g, dl, dev, c, max_batches=32):
    se.eval()
    g.eval()
    meter = {k: 0.0 for k in ["l1", "wl1", "ssim", "dice", "edge", "content_l1", "content_dice", "content_edge", "bg", "style"]}
    n = 0
    for z in itertools.islice(dl, max_batches):
        x, y, refs = [z[k].to(dev, non_blocking=True) for k in ["content", "target", "refs"]]
        s = se(refs)
        _, rmap = gan_condition(x, refs, c)
        fake = gan_output(g(x, s, rmap), x, c)
        bs = x.size(0)
        n += bs
        meter["l1"] += (fake - y).abs().mean().item() * bs
        meter["wl1"] += weighted_l1_loss(fake, y, x, c.get("ink_weight", 8.0), c.get("content_weight_in_wl1", 0.0)).item() * bs
        meter["ssim"] += ssim_loss(fake, y).item() * bs
        meter["dice"] += ink_dice_loss(fake, y).mean().item() * bs
        meter["edge"] += sobel_edge_loss(fake, y).item() * bs
        meter["content_l1"] += torch.nn.functional.l1_loss(fake, x).item() * bs
        meter["content_dice"] += ink_dice_loss(fake, x).mean().item() * bs
        meter["content_edge"] += sobel_edge_loss(fake, x).item() * bs
        meter["bg"] += background_noise_loss(fake, y, c.get("bg_noise_threshold", 0.08)).item() * bs
        meter["style"] += calligraphy_style_stats_loss(fake, refs).item() * bs
    se.train()
    g.train()
    return {k: v / max(n, 1) for k, v in meter.items()}


def score(v, c):
    return (
        v["wl1"]
        + v["dice"]
        + v["ssim"]
        + c.get("score_edge_weight", 0.5) * v["edge"]
        + c.get("score_content_l1_weight", 0.0) * v.get("content_l1", 0.0)
        + c.get("score_content_dice_weight", 0.0) * v.get("content_dice", 0.0)
        + c.get("score_content_edge_weight", 0.0) * v.get("content_edge", 0.0)
        + c.get("score_bg_weight", 0.25) * v["bg"]
        + c.get("score_style_weight", 0.5) * v["style"]
    )


@torch.no_grad()
def save_sample_grid(path, se, g, ds, dev, c, title, num_samples=4):
    if ds is None or not ds.by_style:
        return
    se.eval()
    g.eval()
    rng = random.Random(c.get("seed", 2026))
    styles = sorted([sid for sid, rows in ds.by_style.items() if len(rows) >= c.get("num_refs", 8) + 1 and not sid.startswith("calligraphy_unlabeled")])
    if not styles:
        styles = sorted([sid for sid, rows in ds.by_style.items() if len(rows) >= 2])
    if not styles:
        return
    sid = styles[0]
    rows = list(ds.by_style[sid])
    rng.shuffle(rows)
    samples = rows[:num_samples]
    ref_pool = ds.ref_pool(samples[0]) if getattr(ds, "ref_sampling", "random") != "random" else (rows[num_samples:] or rows)
    refs_rows = (ref_pool * ((c["num_refs"] // max(1, len(ref_pool))) + 1))[: c["num_refs"]]
    refs = torch.stack([ds.img(r["target_path"]) for r in refs_rows]).unsqueeze(0).to(dev)
    s = se(refs)
    _, rmap = gan_condition(ds.img(samples[0]["content_path"]).unsqueeze(0).to(dev), refs, c)
    cell, gap, left = 128, 12, 92
    show_refmap = c.get("gan_in_channels", 1) > 1
    show_clean = bool(c.get("sample_show_clean", False))
    heads = ["content"] + (["ref-map"] if show_refmap else []) + ["GAN generated"] + (["GAN clean"] if show_clean else []) + ["GT target"]
    cols = len(heads)
    width = max(left + c["num_refs"] * (cell + gap) + 20, left + cols * (cell + 78) + 20)
    height = 42 + cell + 44 + len(samples) * (cell + 32)
    canvas = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(canvas)
    d.text((8, 8), f"{title} | style_id={sid} | ref_sampling={getattr(ds, 'ref_sampling', 'random')}", fill="black")
    d.text((8, 32), "reference style images", fill="black")
    for i in range(c["num_refs"]):
        x0 = left + i * (cell + gap)
        canvas.paste(to_image(refs[0, i]), (x0, 42))
        d.text((x0 + 2, 42 + cell + 2), f"ref{i+1}", fill="black")
    y0 = 42 + cell + 44
    for j, h in enumerate(heads):
        d.text((left + j * (cell + 78) + 2, y0 - 20), h, fill="black")
    for i, row in enumerate(samples):
        yt = y0 + i * (cell + 32)
        x = ds.img(row["content_path"]).unsqueeze(0).to(dev)
        y = ds.img(row["target_path"]).unsqueeze(0).to(dev)
        if c.get("sample_adaptive_refs", True):
            rp = ds.ref_pool(row) if getattr(ds, "ref_sampling", "random") != "random" else ([r for r in rows if r["target_path"] != row["target_path"]] or rows)
            rr = (rp * ((c["num_refs"] // max(1, len(rp))) + 1))[: c["num_refs"]]
            refs_i = torch.stack([ds.img(r["target_path"]) for r in rr]).unsqueeze(0).to(dev)
            s_i = se(refs_i)
            _, rmap_i = gan_condition(x, refs_i, c)
        else:
            s_i, rmap_i = s, rmap
        fake = gan_output(g(x, s_i, rmap_i), x, c)
        d.text((8, yt + 4), f"U+{ord(row['char']):04X}", fill="black")
        ims = [to_image(x[0])]
        if show_refmap:
            ims.append(to_image((rmap_i if rmap_i is not None else torch.ones_like(x))[0]))
        ims += [to_image(fake[0])]
        if show_clean:
            ims += [to_image(clean_glyph_tensor(fake, c.get("sample_clean_threshold", 0.50))[0])]
        ims += [to_image(y[0])]
        for j, im in enumerate(ims):
            canvas.paste(im, (left + j * (cell + 78), yt))
        l1 = (fake - y).abs().mean().item()
        dice = ink_dice_loss(fake, y).mean().item()
        d.text((left, yt + cell + 2), f"char={row['char']} L1={l1:.3f} Dice={dice:.3f}", fill="black")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    se.train()
    g.train()


def make_loader(ds, c, shuffle):
    return DataLoader(
        ds,
        batch_size=c["batch_size"],
        shuffle=shuffle,
        num_workers=c.get("num_workers", 2),
        pin_memory=True,
        persistent_workers=c.get("num_workers", 2) > 0,
    )


def apply_dataset_options(ds, c, train=False):
    ds.ref_sampling = c.get("ref_sampling", "random")
    ds.similar_ref_topk = int(c.get("similar_ref_topk", 64))
    ds.similar_ref_candidates = int(c.get("similar_ref_candidates", 256))
    if train:
        ds.allow_self_refs = bool(c.get("allow_self_refs", False))
        ds.target_ref_prob = float(c.get("target_ref_prob", 0.0))
        ds.target_ref_count = int(c.get("target_ref_count", 1))
    return ds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/pix2pix.yaml")
    p.add_argument("--resume")
    a = p.parse_args()
    c = config(a.config)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
    r = Path(c["project_root"])
    (r / "checkpoints").mkdir(parents=True, exist_ok=True)
    (r / "outputs/samples").mkdir(parents=True, exist_ok=True)

    train_manifest = c.get("train_manifest", str(r / "data/processed/manifests/font_pretrain_train.jsonl"))
    val_manifest = c.get("val_manifest", str(r / "data/processed/manifests/font_pretrain_val.jsonl"))
    train_filter = c.get("style_filter", "calligraphy_all")
    val_filter = c.get("val_style_filter", "calligraphy_labeled")
    ds = apply_dataset_options(WriterDataset(train_manifest, r, c.get("num_refs", 8), True, train_filter), c, True)
    vds = apply_dataset_options(WriterDataset(val_manifest, r, c.get("num_refs", 8), False, val_filter), c, False)
    dl = make_loader(ds, c, True)
    vdl = make_loader(vds, c, False)
    print(
        f'device={dev} gpu={torch.cuda.get_device_name(0) if dev=="cuda" else "CPU"} '
        f"train={len(ds)} val={len(vds)} train_styles={len(ds.by_style)} val_styles={len(vds.by_style)} "
        f"filter={train_filter} ref_sampling={ds.ref_sampling} batch={c['batch_size']} refs={c.get('num_refs', 8)} "
        f"gan_in={c.get('gan_in_channels', 1)}",
        flush=True,
    )

    se = StyleEncoder(c.get("style_dim", 256)).to(dev)
    g = Generator(c.get("style_dim", 256), c.get("gan_in_channels", 1)).to(dev)
    d = PatchDiscriminator(c.get("gan_in_channels", 1)).to(dev)
    opt = torch.optim.AdamW(
        [
            {"params": g.parameters(), "lr": c["lr"]},
            {"params": se.parameters(), "lr": c["lr"] * c.get("style_encoder_lr_mult", 0.5)},
        ],
        betas=(0.5, 0.999),
        weight_decay=c.get("weight_decay", 0.0),
    )
    od = torch.optim.AdamW(d.parameters(), c.get("d_lr", c["lr"] * 0.5), betas=(0.0, 0.99), weight_decay=c.get("d_weight_decay", 0.0))
    amp_enabled = dev == "cuda" and c.get("amp", True)
    sc_g = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    sc_d = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start, best, bad_epochs = 0, 1e9, 0
    prefix = c.get("ckpt_prefix", "pix2pix")
    if c.get("gan_residual_output", False) and c.get("reset_output_head", True) and not a.resume:
        reset_generator_output_head(g, c.get("gan_output_bias", 0.0))

    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        se.load_state_dict(ck["style"])
        g.load_state_dict(ck["generator"], strict=False)
        start = ck.get("epoch", 0)
        best = 1e9 if c.get("reset_best", False) else ck.get("best_score", best)
        print(f"resumed from {a.resume} at epoch {start}", flush=True)

    for ep in range(c["epochs"]):
        epno = ep + 1 + start
        meter = {k: 0.0 for k in ["g", "d", "adv", "l1", "wl1", "ssim", "dice", "edge", "content_l1", "content_dice", "content_edge", "bce", "ink", "bg", "style", "real", "fake"]}
        n = 0
        skipped = 0
        use_gan = epno >= c.get("gan_start_epoch", 0)
        ramp = 0.0 if not use_gan else min(1.0, (epno - c.get("gan_start_epoch", 0) + 1) / max(1, c.get("gan_ramp_epochs", 1)))
        adv_w = c.get("adv_weight", 1.0) * ramp
        for step, z in enumerate(dl, 1):
            x, y, refs = [z[k].to(dev, non_blocking=True) for k in ["content", "target", "refs"]]
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                s = se(refs)
                cond, rmap = gan_condition(x, refs, c)
                fake = gan_output(g(x, s, rmap), x, c)
            ld = torch.tensor(0.0, device=dev)
            real_mean = fake_mean = torch.tensor(0.0, device=dev)
            if use_gan and step % max(1, c.get("d_every", 1)) == 0:
                od.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    real_logit = d(cond, y)
                    fake_logit = d(cond, fake.detach())
                    ld = torch.relu(1 - real_logit).mean() + torch.relu(1 + fake_logit).mean()
                    real_mean, fake_mean = real_logit.mean(), fake_logit.mean()
                if torch.isfinite(ld):
                    sc_d.scale(ld).backward()
                    sc_d.unscale_(od)
                    torch.nn.utils.clip_grad_norm_(d.parameters(), c.get("d_grad_clip", c.get("grad_clip", 1.0)))
                    sc_d.step(od)
                    sc_d.update()
                else:
                    skipped += x.size(0)
                    print(f"warning: skip non-finite D batch epoch={epno} step={step}", flush=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                adv = -d(cond, fake).mean() if use_gan else torch.zeros((), device=dev)
                l1 = (fake - y).abs().mean()
                wl1 = weighted_l1_loss(fake, y, x, c.get("ink_weight", 8.0), c.get("content_weight_in_wl1", 0.0))
                sl = ssim_loss(fake, y)
                dloss = ink_dice_loss(fake, y).mean()
                edge = sobel_edge_loss(fake, y)
                cl1 = torch.nn.functional.l1_loss(fake, x)
                cdice = ink_dice_loss(fake, x).mean()
                cedge = sobel_edge_loss(fake, x)
                bce = ink_bce_loss(fake, y)
                bg = background_noise_loss(fake, y, c.get("bg_noise_threshold", 0.08))
                binconf = binary_confidence_loss(fake)
                st_embed = torch.nn.functional.mse_loss(
                    torch.nn.functional.normalize(se(fake.unsqueeze(1)), dim=1),
                    torch.nn.functional.normalize(s.detach(), dim=1),
                )
                st_stats = calligraphy_style_stats_loss(fake, refs)
                st_trip = calligraphy_style_triplet_loss(fake, refs, x, c.get("style_triplet_margin", 0.05))
                lg = (
                    adv_w * adv
                    + c.get("lambda_l1", 0.0) * wl1
                    + c.get("lambda_plain_l1", 0.0) * l1
                    + c.get("lambda_ssim", 0.0) * sl
                    + c.get("lambda_dice", 0.0) * dloss
                    + c.get("lambda_edge", 0.0) * edge
                    + c.get("lambda_content_l1", 0.0) * cl1
                    + c.get("lambda_content_dice", 0.0) * cdice
                    + c.get("lambda_content_edge", 0.0) * cedge
                    + c.get("lambda_ink_bce", 0.0) * bce
                    + c.get("lambda_bg_noise", 0.0) * bg
                    + c.get("lambda_binary_confidence", 0.0) * binconf
                    + c.get("lambda_style", 0.0) * st_embed
                    + c.get("lambda_style_stats", 0.0) * st_stats
                    + c.get("lambda_style_triplet", 0.0) * st_trip
                )
            if not torch.isfinite(lg):
                skipped += x.size(0)
                comp = {
                    "adv": adv,
                    "l1": l1,
                    "wl1": wl1,
                    "ssim": sl,
                    "dice": dloss,
                    "edge": edge,
                    "content_l1": cl1,
                    "cdice": cdice,
                    "cedge": cedge,
                    "bce": bce,
                    "bg": bg,
                    "binconf": binconf,
                    "style_embed": st_embed,
                    "style_stats": st_stats,
                    "style_triplet": st_trip,
                }
                msg = " ".join(f"{k}={float(v.detach().cpu()) if v.numel()==1 and torch.isfinite(v).all() else 'BAD'}" for k, v in comp.items())
                print(f"warning: skip non-finite batch epoch={epno} step={step} {msg}", flush=True)
                if c.get("stop_on_nonfinite", True):
                    raise RuntimeError("Non-finite GAN loss; stop to avoid wasting training time. Lower lr/loss weights or disable AMP.")
                continue
            sc_g.scale(lg).backward()
            sc_g.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(g.parameters()) + list(se.parameters()), c.get("grad_clip", 1.0))
            sc_g.step(opt)
            sc_g.update()
            if c.get("stop_on_nonfinite", True) and (not params_are_finite(g) or not params_are_finite(se)):
                raise RuntimeError(f"Non-finite model parameters after epoch={epno} step={step}; restart from scratch with safer config.")

            bs = x.size(0)
            n += bs
            vals = {
                "g": lg,
                "d": ld,
                "adv": adv,
                "l1": l1,
                "wl1": wl1,
                "ssim": sl,
                "dice": dloss,
                "edge": edge,
                "content_l1": cl1,
                "content_dice": cdice,
                "content_edge": cedge,
                "bce": bce,
                "ink": ((1 - fake) / 2).mean(),
                "bg": bg,
                "style": st_embed + st_stats + st_trip,
                "real": real_mean,
                "fake": fake_mean,
            }
            for k, v in vals.items():
                meter[k] += v.item() * bs
            if c.get("log_every") and step % c["log_every"] == 0:
                print(
                    f'epoch {epno} step {step}/{len(dl)} G={meter["g"]/max(n,1):.3f} D={meter["d"]/max(n,1):.3f} '
                    f'wL1={meter["wl1"]/max(n,1):.3f} dice={meter["dice"]/max(n,1):.3f} '
                    f'cL1={meter["content_l1"]/max(n,1):.3f} cDice={meter["content_dice"]/max(n,1):.3f} style={meter["style"]/max(n,1):.3f}',
                    flush=True,
                )
            if c.get("max_train_batches") and step >= c["max_train_batches"]:
                break
        if n == 0:
            raise RuntimeError("No finite GAN training batches")

        val = validate(se, g, vdl, dev, c, c.get("max_val_batches", 32))
        val_score = score(val, c)
        improved = val_score < best
        print(
            f'epoch {epno}: G={meter["g"]/n:.3f} D={meter["d"]/n:.3f} adv={meter["adv"]/n:.3f} adv_w={adv_w:.3f} '
            f'L1={meter["l1"]/n:.3f} wL1={meter["wl1"]/n:.3f} dice={meter["dice"]/n:.3f} edge={meter["edge"]/n:.3f} '
            f'cL1={meter["content_l1"]/n:.3f} cDice={meter["content_dice"]/n:.3f} cEdge={meter["content_edge"]/n:.3f} '
            f'style={meter["style"]/n:.3f} val_score={val_score:.3f} valL1={val["l1"]:.3f} valwL1={val["wl1"]:.3f} '
            f'valDice={val["dice"]:.3f} valSSIMloss={val["ssim"]:.3f} valCL1={val.get("content_l1", 0.0):.3f} valStyle={val["style"]:.3f} '
            f'real={meter["real"]/n:.3f} fake={meter["fake"]/n:.3f} gan={use_gan} improved={improved} skipped={skipped}',
            flush=True,
        )
        ck = {
            "generator": g.state_dict(),
            "style": se.state_dict(),
            "config": c,
            "epoch": epno,
            "best_score": min(best, val_score),
            "val": val,
        }
        torch.save(ck, r / "checkpoints" / f"{prefix}_last.pt")
        # Backward-compatible name used by your older commands.
        if prefix != "pix2pix":
            torch.save(ck, r / "checkpoints" / "pix2pix_last.pt")
        if improved:
            best = val_score
            bad_epochs = 0
            torch.save(ck, r / "checkpoints" / f"{prefix}_best.pt")
        else:
            bad_epochs += 1
        if epno % c.get("save_every", 1) == 0 or ep + 1 == c["epochs"]:
            torch.save(ck, r / "checkpoints" / f"{prefix}_epoch{epno}.pt")
        if c.get("sample_every", 1) and (epno % c.get("sample_every", 1) == 0 or improved):
            save_sample_grid(r / "outputs/samples" / f"{prefix}_epoch{epno}.png", se, g, vds, dev, c, f"GAN epoch {epno}", c.get("num_sample_rows", 4))
        if c.get("early_stop_patience", 0) and bad_epochs >= c["early_stop_patience"]:
            print(f"early stop: no val_score improvement for {bad_epochs} epochs", flush=True)
            break


if __name__ == "__main__":
    main()
