import math

import torch
import torch.nn as nn


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    return emb


class ResBlock(nn.Module):
    def __init__(self, a, b, emb_dim):
        super().__init__()
        self.n1 = nn.GroupNorm(8, a)
        self.c1 = nn.Conv2d(a, b, 3, 1, 1)
        self.e = nn.Linear(emb_dim, b)
        self.n2 = nn.GroupNorm(8, b)
        self.c2 = nn.Conv2d(b, b, 3, 1, 1)
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x, e):
        h = self.c1(torch.nn.functional.silu(self.n1(x)))
        h = h + self.e(e)[:, :, None, None]
        h = self.c2(torch.nn.functional.silu(self.n2(h)))
        return h + self.skip(x)


class WriterUNet(nn.Module):
    """Fast writer-conditioned DDIM U-Net for 128px glyphs.

    Input is noisy target x_t plus clean content glyph.  Style is injected into
    every residual block through the shared embedding, while skip connections
    keep the Chinese character structure intact.
    """

    def __init__(self, base=64, style_dim=256):
        super().__init__()
        self.style_dim = style_dim
        self.time = nn.Sequential(nn.Linear(style_dim, style_dim), nn.SiLU(), nn.Linear(style_dim, style_dim))
        self.style = nn.Sequential(nn.Linear(style_dim, style_dim), nn.SiLU(), nn.Linear(style_dim, style_dim))

        self.inp = nn.Conv2d(2, base, 3, 1, 1)
        self.r1 = ResBlock(base, base, style_dim)
        self.down1 = nn.Conv2d(base, base * 2, 4, 2, 1)
        self.r2 = ResBlock(base * 2, base * 2, style_dim)
        self.down2 = nn.Conv2d(base * 2, base * 4, 4, 2, 1)
        self.r3 = ResBlock(base * 4, base * 4, style_dim)
        self.mid = ResBlock(base * 4, base * 4, style_dim)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.r4 = ResBlock(base * 4, base * 2, style_dim)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.r5 = ResBlock(base * 2, base, style_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, base), nn.SiLU(), nn.Conv2d(base, 1, 3, 1, 1))

    def forward(self, x, t, content, s):
        e = self.time(timestep_embedding(t, self.style_dim)) + self.style(s)
        h0 = self.inp(torch.cat([x, content], 1))
        h1 = self.r1(h0, e)
        h2 = self.r2(self.down1(h1), e)
        h3 = self.r3(self.down2(h2), e)
        h = self.mid(h3, e)
        h = self.r4(torch.cat([self.up2(h), h2], 1), e)
        h = self.r5(torch.cat([self.up1(h), h1], 1), e)
        return self.out(h)
