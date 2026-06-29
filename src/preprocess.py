"""Data preparation for Chinese calligraphy style-transfer experiments."""

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from fontTools.ttLib import TTFont

from common import chars, ensure_layout, json_dump, root, splits


FONT_EXT = {".ttf", ".otf", ".ttc"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp"}
PROBE = "中国人的一是在有和智永欧阳询颜真卿柳公权赵孟頫"


def norm(im, size=128, pad=12):
    im = ImageOps.grayscale(im)
    a = np.asarray(im, np.uint8)
    m = a < min(245, int(np.percentile(a, 92)))
    y, x = np.where(m)
    if len(x):
        d = max(2, int(max(x.max() - x.min() + 1, y.max() - y.min() + 1) * 0.06))
        a = a[
            max(0, y.min() - d) : min(a.shape[0], y.max() + d + 1),
            max(0, x.min() - d) : min(a.shape[1], x.max() + d + 1),
        ]
        im = Image.fromarray(a)
    w, h = im.size
    scale = (size - 2 * pad) / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("L", (size, size), 255)
    out.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return out


def safe(s):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(s))


def chinese_font(p):
    try:
        f = TTFont(str(p), fontNumber=0, lazy=True)
        cmap = {c for t in f["cmap"].tables for c in t.cmap}
        return sum(ord(x) in cmap for x in PROBE)
    except Exception:
        return 0


def organize(r):
    rows = []
    seen = set()
    for base in [r / "data/fonts_inbox", r / "data/NotoSerifCJKsc"]:
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.suffix.lower() not in FONT_EXT or str(p) in seen:
                continue
            seen.add(str(p))
            n = chinese_font(p)
            content = any(x in p.name.lower() for x in ["noto", "sourcehan", "sanscjk", "serifcjk"])
            dst = r / "data/fonts" / ("content_fonts" if content else "style_fonts") / p.name
            if n >= 3 and not dst.exists():
                shutil.copy2(p, dst)
            rows.append(
                {
                    "font_path": str(p),
                    "font_name": p.name,
                    "font_type_guess": "content" if content else "style",
                    "supports_chinese": n >= 3,
                    "num_supported_probe_chars": n,
                    "copied_to": str(dst.relative_to(r)) if n >= 3 else "",
                }
            )
    with (r / "logs/font_scan_report.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "font_path",
                "font_name",
                "font_type_guess",
                "supports_chinese",
                "num_supported_probe_chars",
                "copied_to",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    json_dump(r / "logs/font_scan_report.json", rows)
    return rows


def render_one(font, ch, size):
    try:
        f = ImageFont.truetype(str(font), 420, index=0)
    except OSError:
        return None
    im = Image.new("L", (768, 768), 255)
    d = ImageDraw.Draw(im)
    b = d.textbbox((0, 0), ch, font=f)
    # Correct bbox-aware centering:
    # textbbox may have non-zero/positive top offset for CJK fonts.  Without
    # subtracting b[0]/b[1], glyphs are drawn too low/right and descenders or
    # bottom strokes can be clipped before normalization.
    tw, th = b[2] - b[0], b[3] - b[1]
    x = (768 - tw) / 2 - b[0]
    y = (768 - th) / 2 - b[1]
    d.text((x, y), ch, font=f, fill=0)
    return norm(im, size)


def render(r, size=128, force=False):
    ss = {x.stem: chars(x) for x in (r / "data/splits").glob("*chars.txt")}
    miss = []
    count = 0
    for font in list((r / "data/fonts/content_fonts").glob("*")) + list((r / "data/fonts/style_fonts").glob("*")):
        if font.suffix.lower() not in FONT_EXT:
            continue
        for sp, cs in ss.items():
            for ch in cs:
                out = r / "data/processed/font_images" / safe(font.stem) / sp / f"{ch}.png"
                if out.exists() and not force:
                    continue
                im = render_one(font, ch, size)
                if im:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    im.save(out)
                    count += 1
                else:
                    miss.append({"font": font.name, "char": ch})
    with (r / "logs/missing_glyphs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["font", "char"])
        w.writeheader()
        w.writerows(miss)
    return count


def public_manifest(r):
    """Build manifests from the two calligraphy datasets only.

    ``with-calligrapher`` supplies reliable style IDs and is the main
    style-transfer supervision.  The plain calligraphy dataset is unlabeled, so
    it is capped and treated as a generic auxiliary calligraphy pool.
    """
    out = r / "data/processed/manifests"
    out.mkdir(parents=True, exist_ok=True)
    content = next((x for x in (r / "data/fonts/content_fonts").iterdir() if x.is_file()), None)
    if not content:
        return 0

    cname = safe(content.stem)
    rows = []
    rng = random.Random(2026)
    split_chars = {k: set(chars(r / "data/splits" / f"{k}_chars.txt")) for k in ["train", "val", "test"]}

    def split_of(ch):
        if ch in split_chars["train"]:
            return "train"
        if ch in split_chars["val"]:
            return "val"
        if ch in split_chars["test"]:
            return "test"
        return None

    def content_path(ch, sp):
        p = r / "data/processed/font_images" / cname / f"{sp}_chars" / f"{ch}.png"
        return p if p.exists() else None

    def valid_img(f):
        return f.suffix.lower() in IMG_EXT and not f.name.startswith("._") and "__MACOSX" not in f.parts

    labeled_roots = [
        r / "data/chinese-calligraphy-dataset-with-calligrapher-221030/chinese-calligraphy-dataset-with-calligrapher",
        r / "data/chinese-calligraphy-dataset-with-calligrapher-221030",
    ]
    labeled = next((p for p in labeled_roots if p.exists() and any(x.is_dir() for x in p.iterdir())), None)
    if labeled:
        files = [x for x in labeled.rglob("*") if x.is_file() and x.suffix.lower() in IMG_EXT]
        rng.shuffle(files)
        for f in files:
            if not valid_img(f):
                continue
            parts = f.relative_to(labeled).parts
            if len(parts) < 3:
                continue
            style, ch = parts[0], parts[-2]
            if len(ch) != 1 or not ("\u4e00" <= ch <= "\u9fff"):
                continue
            sp = split_of(ch)
            if not sp:
                continue
            cpath = content_path(ch, sp)
            if cpath:
                rows.append(
                    {
                        "char": ch,
                        "content_path": str(cpath.relative_to(r)),
                        "target_path": str(f.relative_to(r)),
                        "style_id": safe(style),
                        "split": sp,
                        "source_dataset": "calligraphy_with_calligrapher",
                        "style_known": True,
                    }
                )

    plain_roots = [
        r / "data/chinese-calligraphy-dataset-221030/chinese-calligraphy-dataset/chinese-calligraphy-dataset",
        r / "data/chinese-calligraphy-dataset-221030/chinese-calligraphy-dataset",
        r / "data/chinese-calligraphy-dataset-221030",
    ]
    plain = next((p for p in plain_roots if p.exists() and any(x.is_dir() and len(x.name) == 1 for x in p.iterdir())), None)
    caps = {"train": 4, "val": 2, "test": 2}
    if plain:
        for char_dir in plain.iterdir():
            if not char_dir.is_dir():
                continue
            ch = char_dir.name
            if len(ch) != 1 or not ("\u4e00" <= ch <= "\u9fff"):
                continue
            sp = split_of(ch)
            if not sp:
                continue
            cpath = content_path(ch, sp)
            if not cpath:
                continue
            fs = [f for f in char_dir.iterdir() if f.is_file() and valid_img(f)]
            rng.shuffle(fs)
            for f in fs[: caps[sp]]:
                rows.append(
                    {
                        "char": ch,
                        "content_path": str(cpath.relative_to(r)),
                        "target_path": str(f.relative_to(r)),
                        "style_id": "calligraphy_unlabeled",
                        "split": sp,
                        "source_dataset": "calligraphy_unlabeled",
                        "style_known": False,
                    }
                )

    for sp in ["train", "val", "test"]:
        with (out / f"font_pretrain_{sp}.jsonl").open("w", encoding="utf8") as f:
            for x in rows:
                if x["split"] == sp:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")

    json_dump(
        r / "logs/calligraphy_manifest_report.json",
        {
            "total": len(rows),
            "by_split": {sp: sum(x["split"] == sp for x in rows) for sp in ["train", "val", "test"]},
            "by_source": {
                src: sum(x.get("source_dataset") == src for x in rows)
                for src in sorted({x.get("source_dataset") for x in rows})
            },
            "styles": len({x["style_id"] for x in rows}),
        },
    )
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project_root", default=".")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--force_render", action="store_true", help="Overwrite rendered content/style font glyphs.")
    a = p.parse_args()
    r = root(a.project_root)
    ensure_layout(r)
    print("fonts", len(organize(r)))
    print("splits", splits(r))
    print("rendered", render(r, a.size, a.force_render))
    print("manifest", public_manifest(r))


if __name__ == "__main__":
    main()
