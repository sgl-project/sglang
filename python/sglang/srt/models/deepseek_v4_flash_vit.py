# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0
"""Vision tower and aligner for DeepSeek-V4-Flash-Vision-Exp.

Replicates ``inference/vision.py`` of deepseek-ai/DeepSeek-V4-Flash-Vision-Exp:
a 32-layer ViT with bias-carrying attention projections, fp32 RMSNorm and
chunk-half 2D RoPE, followed by a 3x3 pixel-unshuffle aligner.

The module attribute names are chosen so the generic DeepSeek-V4 checkpoint
remapper (``vision.*`` -> ``attn.qkv_proj`` / ``attn.proj``) maps the
checkpoint tensors without extra handling.
"""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig


@lru_cache(maxsize=64)
def get_vision_cos_sin(
    n_h: int, n_w: int, dim: int, theta: float, device: torch.device
):
    """2D RoPE cos/sin tables for an ``n_h x n_w`` patch grid (fp32)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return (
        freqs.cos().unsqueeze(1).to(device=device),
        freqs.sin().unsqueeze(1).to(device=device),
    )


def apply_vision_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class DeepseekV4FlashVisionRMSNorm(nn.Module):
    """RMSNorm computed in fp32 with an fp32 weight (reference semantics)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_float = x.float()
        x_float = x_float * torch.rsqrt(
            x_float.square().mean(-1, keepdim=True) + self.eps
        )
        return (self.weight * x_float).to(dtype)


class DeepseekV4FlashVisionPatchEmbed(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.patch_size = config.vision_patch_size
        self.proj = nn.Linear(
            3 * self.patch_size**2, config.vision_dim, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [n_patches, 3, p, p] -> [n_patches, vision_dim]
        return self.proj(x.flatten(1))


class DeepseekV4FlashVisionAttention(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        dim = config.vision_dim
        self.n_heads = config.vision_n_heads
        self.head_dim = dim // self.n_heads
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        n = x.size(0)
        qkv = self.qkv_proj(x)
        q, k, v = (
            t.view(n, self.n_heads, self.head_dim) for t in qkv.chunk(3, dim=-1)
        )
        q = apply_vision_rotary(q, cos, sin)
        k = apply_vision_rotary(k, cos, sin)
        # [1, heads, n, head_dim]; full bidirectional attention per image.
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        o = F.scaled_dot_product_attention(q, k, v)
        o = o.squeeze(0).transpose(0, 1).reshape(n, -1)
        return self.proj(o)


class DeepseekV4FlashVisionMLP(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.w1 = nn.Linear(config.vision_dim, 2 * config.vision_inter_dim, bias=False)
        self.w2 = nn.Linear(config.vision_inter_dim, config.vision_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class DeepseekV4FlashVisionBlock(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        dim = config.vision_dim
        self.norm1 = DeepseekV4FlashVisionRMSNorm(dim)
        self.attn = DeepseekV4FlashVisionAttention(config)
        self.norm2 = DeepseekV4FlashVisionRMSNorm(dim)
        self.mlp = DeepseekV4FlashVisionMLP(config)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class DeepseekV4FlashVisionTower(nn.Module):
    """ViT over one image's patch grid; maps to ``vision.*`` checkpoint names."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.n_heads = config.vision_n_heads
        self.rope_dim = config.vision_dim // config.vision_n_heads // 2
        self.rope_theta = config.vision_rope_theta
        self.patch_embed = DeepseekV4FlashVisionPatchEmbed(config)
        self.blocks = nn.ModuleList(
            DeepseekV4FlashVisionBlock(config)
            for _ in range(config.vision_n_layers)
        )
        self.norm = DeepseekV4FlashVisionRMSNorm(config.vision_dim)

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        x = self.patch_embed(patches)
        cos, sin = get_vision_cos_sin(
            n_h, n_w, self.rope_dim, self.rope_theta, x.device
        )
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class DeepseekV4FlashVisionAligner(nn.Module):
    """Pixel-unshuffle (3x3) + 2-layer GELU projector to the LLM hidden size."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.downsample_ratio = config.vision_downsample_ratio
        in_dim = config.vision_dim * self.downsample_ratio**2
        self.w1 = nn.Linear(in_dim, config.hidden_size, bias=True)
        self.w2 = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.downsample_ratio
        x = x.view(n_h, n_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_w % r, 0, -n_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))
