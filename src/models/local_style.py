import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGNAct(nn.Module):
    def __init__(self, a, b, k=3, s=1, p=1):
        super().__init__()
        self.m = nn.Sequential(
            nn.Conv2d(a, b, k, s, p),
            nn.GroupNorm(min(8, b), b),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.m(x)


class LocalStyleEncoder(nn.Module):
    """Multi-scale local style encoder for K reference glyphs.

    Inspired by LF-Font/MX-Font/FontDiffuser: keep spatial style maps instead
    of collapsing all references into one vector.  The K reference features are
    mean-pooled per scale, which is cheap and stable for 8-shot training.
    """

    def __init__(self, base=32, style_dim=256):
        super().__init__()
        self.stem = ConvGNAct(1, base)
        self.d1 = ConvGNAct(base, base, 4, 2, 1)       # 64
        self.d2 = ConvGNAct(base, base * 2, 4, 2, 1)   # 32
        self.d3 = ConvGNAct(base * 2, base * 4, 4, 2, 1)  # 16
        self.d4 = ConvGNAct(base * 4, base * 4, 4, 2, 1)  # 8
        self.g = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(base * 4, style_dim), nn.SiLU())
        self.p64 = nn.Conv2d(base, base, 1)
        self.p32 = nn.Conv2d(base * 2, base * 2, 1)
        self.p16 = nn.Conv2d(base * 4, base * 4, 1)

    def forward(self, refs):
        # refs: [B, K, 1, H, W]
        b, k = refs.shape[:2]
        x = refs.flatten(0, 1)
        h0 = self.stem(x)
        h1 = self.d1(h0)
        h2 = self.d2(h1)
        h3 = self.d3(h2)
        h4 = self.d4(h3)
        g = self.g(h4).view(b, k, -1).mean(1)

        def pool(feat, proj):
            feat = proj(feat)
            return feat.view(b, k, feat.size(1), feat.size(2), feat.size(3)).mean(1)

        return {
            "global": g,
            "s64": pool(h1, self.p64),
            "s32": pool(h2, self.p32),
            "s16": pool(h3, self.p16),
        }


class ContentPyramid(nn.Module):
    """Multi-scale content encoder / lightweight MCA block."""

    def __init__(self, base=64):
        super().__init__()
        self.c0 = ConvGNAct(1, base)
        self.c1 = ConvGNAct(base, base, 4, 2, 1)        # 64
        self.c2 = ConvGNAct(base, base * 2, 4, 2, 1)    # 32
        self.c3 = ConvGNAct(base * 2, base * 4, 4, 2, 1)  # 16
        self.mca = nn.Sequential(
            nn.Conv2d(base * 4 + base * 2 + base, base * 4, 1),
            nn.GELU(),
            nn.Conv2d(base * 4, base * 4, 3, 1, 1, groups=base * 4),
            nn.Conv2d(base * 4, base * 4, 1),
        )

    def forward(self, x):
        c0 = self.c0(x)
        c64 = self.c1(c0)
        c32 = self.c2(c64)
        c16 = self.c3(c32)
        c32d = F.interpolate(c32, size=c16.shape[-2:], mode="bilinear", align_corners=False)
        c64d = F.interpolate(c64, size=c16.shape[-2:], mode="bilinear", align_corners=False)
        agg16 = self.mca(torch.cat([c16, c32d, c64d], 1))
        return {"c64": c64, "c32": c32, "c16": c16 + agg16}

