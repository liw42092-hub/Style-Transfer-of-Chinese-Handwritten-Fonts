import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Common Chinese chars written with unicode escapes to avoid Windows mojibake.
COMMON_CHARS = (
    "\u7684\u4e00\u662f\u5728\u4e0d\u4e86\u6709\u548c\u4eba\u8fd9"
    "\u4e2d\u5927\u4e3a\u4e0a\u4e2a\u56fd\u6211\u4ee5\u8981\u4ed6"
    "\u65f6\u6765\u7528\u4eec\u751f\u5230\u4f5c\u5730\u4e8e\u51fa"
    "\u5c31\u5206\u5bf9\u6210\u4f1a\u53ef\u4e3b\u53d1\u5e74\u52a8"
    "\u540c\u5de5\u4e5f\u80fd\u4e0b\u8fc7\u5b50\u8bf4\u4ea7\u79cd"
    "\u9762\u800c\u65b9\u540e\u591a\u5b9a\u884c\u5b66\u6cd5\u6240"
    "\u6c11\u5f97\u7ecf\u5341\u4e09\u4e4b\u8fdb\u7740\u7b49\u90e8"
    "\u5ea6\u5bb6\u7535\u529b\u91cc\u5982\u6c34\u5316\u9ad8\u81ea"
    "\u4e8c\u7406\u8d77\u5c0f\u7269\u73b0\u5b9e\u52a0\u91cf\u90fd"
)


def root(p="."):
    return Path(p).resolve()


def ensure_layout(r):
    for p in [
        "data/fonts_inbox",
        "data/fonts/content_fonts",
        "data/fonts/style_fonts",
        "data/personal_inbox",
        "data/personal",
        "data/splits",
        "data/processed/font_images",
        "data/processed/manifests",
        "outputs/templates",
        "outputs/eval",
        "checkpoints",
        "logs",
    ]:
        (r / p).mkdir(parents=True, exist_ok=True)


def json_dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def chars(path):
    return [x.strip() for x in Path(path).read_text(encoding="utf8").splitlines() if x.strip()]


def splits(r, seed=2026):
    # Prefer labels actually present in local calligraphy data. This guarantees
    # held-out character splits have real targets for evaluation.
    observed = []
    labeled_roots = [
        r / "data/chinese-calligraphy-dataset-with-calligrapher-221030/chinese-calligraphy-dataset-with-calligrapher",
        r / "data/chinese-calligraphy-dataset-with-calligrapher-221030",
    ]
    labeled = next((p for p in labeled_roots if p.exists() and any(x.is_dir() for x in p.iterdir())), None)
    if labeled:
        for style_dir in labeled.iterdir():
            if not style_dir.is_dir() or style_dir.name == "__MACOSX":
                continue
            for char_dir in style_dir.iterdir():
                if char_dir.is_dir() and len(char_dir.name) == 1 and "\u4e00" <= char_dir.name <= "\u9fff":
                    observed.append(char_dir.name)
    plain_roots = [
        r / "data/chinese-calligraphy-dataset-221030/chinese-calligraphy-dataset/chinese-calligraphy-dataset",
        r / "data/chinese-calligraphy-dataset-221030/chinese-calligraphy-dataset",
        r / "data/chinese-calligraphy-dataset-221030",
    ]
    plain = next((p for p in plain_roots if p.exists() and any(x.is_dir() and len(x.name) == 1 for x in p.iterdir())), None)
    if plain:
        for char_dir in plain.iterdir():
            if char_dir.is_dir() and len(char_dir.name) == 1 and "\u4e00" <= char_dir.name <= "\u9fff":
                observed.append(char_dir.name)
    observed = list(dict.fromkeys(observed))
    supplement = COMMON_CHARS + "".join(chr(0x4E00 + i) for i in range(1600))
    rng = random.Random(seed)
    rng.shuffle(observed)
    supplement = [c for c in dict.fromkeys(supplement) if c not in set(observed)]
    rng.shuffle(supplement)
    pool = observed + supplement
    used = set()

    def fill(n):
        out = []
        for ch in pool:
            if len(out) >= n:
                break
            if ch not in used:
                out.append(ch)
                used.add(ch)
        return out

    out = {
        "train_chars": fill(1000),
        "val_chars": fill(100),
        "test_chars": fill(100),
    }
    out["ref_chars"] = out["train_chars"][:64]
    out["personal_test_chars"] = out["train_chars"][64:128]
    for k, v in out.items():
        (r / "data/splits" / f"{k}.txt").write_text("\n".join(v) + "\n", encoding="utf8")
    return {k: len(v) for k, v in out.items()}


def config(path):
    p = Path(path)
    x = yaml.safe_load(p.read_text(encoding="utf8")) or {}
    if x.get("extends"):
        b = config(p.parents[1] / x.pop("extends"))
        b.update(x)
        x = b
    x["project_root"] = str((p.parents[1] / x.get("project_root", ".")).resolve())
    return x
