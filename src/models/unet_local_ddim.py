import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .local_style import ContentPyramid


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
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.e(e)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class LocalFuse(nn.Module):
    """Cheap local style/content fusion with learned residual gate."""

    def __init__(self, h_ch, ctx_ch):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(h_ch + ctx_ch, h_ch, 1),
            nn.GroupNorm(8, h_ch),
            nn.SiLU(),
            nn.Conv2d(h_ch, h_ch, 3, 1, 1),
        )
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.scale = 1.0

    def forward(self, h, ctx):
        if ctx is None:
            return h
        ctx = F.interpolate(ctx, size=h.shape[-2:], mode="bilinear", align_corners=False)
        return h + self.scale * self.gate.tanh() * self.proj(torch.cat([h, ctx], 1))


class StyleAdaFuse(nn.Module):
    """Strong local style modulation.

    LF-Font/MX-Font-style idea: do not only add style features as a weak
    residual.  Use reference-local features to modulate hidden activations
    through spatial gamma/beta.  This makes brush thickness/edge roughness able
    to override the printed content font while keeping the U-Net backbone.
    """

    def __init__(self, h_ch, ctx_ch):
        super().__init__()
        self.norm = nn.GroupNorm(8, h_ch)
        self.proj = nn.Sequential(
            nn.Conv2d(ctx_ch, h_ch, 1),
            nn.GroupNorm(8, h_ch),
            nn.SiLU(),
            nn.Conv2d(h_ch, h_ch * 2, 3, 1, 1),
        )
        # Disabled by default for checkpoint compatibility.  New configs can
        # enable this path with style_ada_scale/style_ada_gate_min.
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.scale = 0.0

    def forward(self, h, ctx):
        if ctx is None:
            return h
        ctx = F.interpolate(ctx, size=h.shape[-2:], mode="bilinear", align_corners=False)
        gamma, beta = self.proj(ctx).chunk(2, 1)
        g = self.scale * self.gate.tanh()
        return h + g * (self.norm(h) * torch.tanh(gamma) + beta)


class CrossAttn2d(nn.Module):
    """Bottleneck cross-attention: hidden queries local style tokens."""

    def __init__(self, ch, ctx_ch, heads=4, ctx_size=8):
        super().__init__()
        self.ctx_size = ctx_size
        self.q = nn.Linear(ch, ch)
        self.k = nn.Linear(ctx_ch, ch)
        self.v = nn.Linear(ctx_ch, ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)
        self.out = nn.Linear(ch, ch)
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.scale = 1.0

    def forward(self, h, ctx):
        if ctx is None:
            return h
        b, c, hh, ww = h.shape
        ctx = F.adaptive_avg_pool2d(ctx, (self.ctx_size, self.ctx_size))
        q = h.flatten(2).transpose(1, 2)
        kv = ctx.flatten(2).transpose(1, 2)
        out, _ = self.attn(self.q(q), self.k(kv), self.v(kv), need_weights=False)
        out = self.out(out).transpose(1, 2).view(b, c, hh, ww)
        return h + self.scale * self.gate.tanh() * out


class WriterLocalUNet(nn.Module):
    """Writer-conditioned DDIM U-Net with local style and MCA content fusion."""

    def __init__(self, base=64, style_dim=256, local_base=32, num_structures=12):
        super().__init__()
        self.style_dim = style_dim
        self.time = nn.Sequential(nn.Linear(style_dim, style_dim), nn.SiLU(), nn.Linear(style_dim, style_dim))
        self.style = nn.Sequential(nn.Linear(style_dim, style_dim), nn.SiLU(), nn.Linear(style_dim, style_dim))
        self.structure = nn.Embedding(num_structures, style_dim)
        self.structure_gate = nn.Parameter(torch.tensor(0.0))

        self.content = ContentPyramid(base)
        self.inp = nn.Conv2d(2, base, 3, 1, 1)
        self.r1 = ResBlock(base, base, style_dim)
        self.down1 = nn.Conv2d(base, base * 2, 4, 2, 1)
        self.r2 = ResBlock(base * 2, base * 2, style_dim)
        self.down2 = nn.Conv2d(base * 2, base * 4, 4, 2, 1)
        self.r3 = ResBlock(base * 4, base * 4, style_dim)
        self.mid = ResBlock(base * 4, base * 4, style_dim)

        self.fuse_c64 = LocalFuse(base, base)
        self.fuse_c32 = LocalFuse(base * 2, base * 2)
        self.fuse_c16 = LocalFuse(base * 4, base * 4)
        self.fuse_s64 = LocalFuse(base, local_base)
        self.fuse_s32 = LocalFuse(base * 2, local_base * 2)
        self.fuse_s16 = LocalFuse(base * 4, local_base * 4)
        self.ada_s64 = StyleAdaFuse(base, local_base)
        self.ada_s32 = StyleAdaFuse(base * 2, local_base * 2)
        self.ada_s16 = StyleAdaFuse(base * 4, local_base * 4)
        self.attn_s16 = CrossAttn2d(base * 4, local_base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.r4 = ResBlock(base * 4, base * 2, style_dim)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.r5 = ResBlock(base * 2, base, style_dim)
        self.out = nn.Sequential(nn.GroupNorm(8, base), nn.SiLU(), nn.Conv2d(base, 1, 3, 1, 1))

    def forward(self, x, t, content, s, local=None, structure_id=None):
        e = self.time(timestep_embedding(t, self.style_dim)) + self.style(s)
        if structure_id is not None:
            e = e + self.structure_gate.tanh() * self.structure(structure_id.clamp(0, self.structure.num_embeddings - 1))
        cp = self.content(content)
        h0 = self.inp(torch.cat([x, content], 1))
        h1 = self.r1(h0, e)
        h1 = self.fuse_c64(h1, cp["c64"])
        h1 = self.fuse_s64(h1, None if local is None else local.get("s64"))
        h1 = self.ada_s64(h1, None if local is None else local.get("s64"))

        h2 = self.r2(self.down1(h1), e)
        h2 = self.fuse_c32(h2, cp["c32"])
        h2 = self.fuse_s32(h2, None if local is None else local.get("s32"))
        h2 = self.ada_s32(h2, None if local is None else local.get("s32"))

        h3 = self.r3(self.down2(h2), e)
        h3 = self.fuse_c16(h3, cp["c16"])
        h3 = self.fuse_s16(h3, None if local is None else local.get("s16"))
        h3 = self.ada_s16(h3, None if local is None else local.get("s16"))
        h = self.mid(h3, e)
        h = self.attn_s16(h, None if local is None else local.get("s16"))

        u2 = self.up2(h)
        u2 = self.fuse_c32(u2, cp["c32"])
        u2 = self.fuse_s32(u2, None if local is None else local.get("s32"))
        u2 = self.ada_s32(u2, None if local is None else local.get("s32"))
        h = self.r4(torch.cat([u2, h2], 1), e)

        u1 = self.up1(h)
        u1 = self.fuse_c64(u1, cp["c64"])
        u1 = self.fuse_s64(u1, None if local is None else local.get("s64"))
        u1 = self.ada_s64(u1, None if local is None else local.get("s64"))
        h = self.r5(torch.cat([u1, h1], 1), e)
        return self.out(h)
