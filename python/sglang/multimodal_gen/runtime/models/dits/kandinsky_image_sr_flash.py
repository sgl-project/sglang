"""Single-device ImageSR Flash blocks with sliding 2D neighborhood attention.

Adapted from kandinskylab/kandinsky-image-sr, MIT License.
Copyright (c) 2026 kandinskylab
Copyright (c) 2026 gen-ai-team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sglang.multimodal_gen.configs.models.dits.kandinsky_image_sr import (
    KandinskyImageSRArchConfig,
)
from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
from sglang.multimodal_gen.runtime.layers.quantization import QuantizationConfig
from sglang.multimodal_gen.runtime.models.dits.kandinsky6 import _apply_rotary

try:
    from natten.functional import na2d
except (ImportError, OSError):
    na2d = None


def flash_rope(
    height: int, width: int, axes: tuple[int, int, int], device: torch.device
) -> Tensor:
    """Build rotary matrices for the full image, including grids beyond 128 tokens."""
    angles = torch.zeros(
        height, width, sum(axes) // 2, device=device, dtype=torch.float32
    )
    offset = axes[0] // 2
    for axis, length in enumerate((height, width)):
        dim = axes[axis + 1] // 2
        freq = torch.exp(
            (-math.log(10000) / dim)
            * torch.arange(dim, device=device, dtype=torch.float32)
        )
        pos = torch.arange(length, device=device).view(
            (-1, 1, 1) if axis == 0 else (1, -1, 1)
        )
        angles[..., offset : offset + dim] = pos * freq
        offset += dim
    c, s = angles.cos(), angles.sin()
    return torch.stack((c, -s, s, c), -1).reshape(1, height * width, 1, -1, 2, 2)


def _spans(
    length: int, window: int, device: torch.device
) -> Iterator[tuple[slice, slice, Tensor]]:
    """Group nearby queries while shifting each edge window fully inside the image."""
    radius = window // 2
    for start in range(0, length, 16):
        end = min(start + 16, length)
        left = min(max(start - radius, 0), length - window)
        right = max(window, min(end + radius, length))
        origins = (torch.arange(start, end, device=device) - radius).clamp(
            0, length - window
        )
        delta = torch.arange(left, right, device=device) - origins[:, None]
        yield slice(start, end), slice(left, right), (delta >= 0) & (delta < window)


def neighborhood_sdpa(q: Tensor, k: Tensor, v: Tensor, window: int) -> Tensor:
    """Compute exact neighborhood attention with bounded SDPA score matrices."""
    batch, height, width, heads, dim = q.shape
    result = torch.empty_like(q)
    columns = list(_spans(width, window, q.device))
    for rows, kr, mr in _spans(height, window, q.device):
        for cols, kc, mc in columns:
            mask = (mr[:, None, :, None] & mc[None, :, None, :]).reshape(
                mr.size(0) * mc.size(0), -1
            )
            output = F.scaled_dot_product_attention(
                q[:, rows, cols].flatten(1, 2).transpose(1, 2),
                k[:, kr, kc].flatten(1, 2).transpose(1, 2),
                v[:, kr, kc].flatten(1, 2).transpose(1, 2),
                attn_mask=mask,
            )
            result[:, rows, cols] = output.transpose(1, 2).reshape(
                batch, mr.size(0), mc.size(0), heads, dim
            )
    return result


def _neighborhood(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    if na2d is not None and q.is_cuda:
        try:
            return na2d(q, k, v.contiguous(), kernel_size=(31, 31), dilation=1)
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, ValueError, TypeError, NotImplementedError):
            pass
    return neighborhood_sdpa(q, k, v, 31)


class FlashAttention2D(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        head_dim: int,
        prefix: str,
        quant: QuantizationConfig | None,
    ) -> None:
        super().__init__()
        inner = heads * head_dim
        self.head_dim = head_dim
        self.qkv = ReplicatedLinear(
            dim,
            3 * inner,
            params_dtype=torch.bfloat16,
            quant_config=quant,
            prefix=f"{prefix}.qkv",
        )
        self.out_layer = ReplicatedLinear(
            inner,
            dim,
            params_dtype=torch.bfloat16,
            quant_config=quant,
            prefix=f"{prefix}.out_layer",
        )
        self.query_norm = nn.RMSNorm(head_dim, dtype=torch.float32)
        self.key_norm = nn.RMSNorm(head_dim, dtype=torch.float32)

    def forward(self, x: Tensor, rope: Tensor, grid: tuple[int, int]) -> Tensor:
        projections, _ = self.qkv(x)
        q, k, v = (
            p.unflatten(-1, (-1, self.head_dim)) for p in projections.chunk(3, -1)
        )
        q = _apply_rotary(self.query_norm(q.float()).bfloat16(), rope)
        k = _apply_rotary(self.key_norm(k.float()).bfloat16(), rope)
        output = _neighborhood(*(t.unflatten(1, grid) for t in (q, k, v)))
        return self.out_layer(output.reshape(*x.shape[:2], -1))[0]


class FlashFeedForward(nn.Module):
    def __init__(
        self, dim: int, width: int, prefix: str, quant: QuantizationConfig | None
    ) -> None:
        super().__init__()
        self.in_layer = ReplicatedLinear(
            dim,
            width,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant,
            prefix=f"{prefix}.in_layer",
        )
        self.out_layer = ReplicatedLinear(
            width,
            dim,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=quant,
            prefix=f"{prefix}.out_layer",
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(F.gelu(self.in_layer(x)[0]))[0]


def _normalize(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return (
        F.layer_norm(x, (x.size(-1),)) * (1 + scale.float()) + shift.float()
    ).bfloat16()


class ImageSRFlashBlock(nn.Module):
    """Keep the residual stream in FP32 across attention, bias and FFN updates."""

    def __init__(
        self,
        arch: KandinskyImageSRArchConfig,
        index: int,
        quant: QuantizationConfig | None,
    ) -> None:
        super().__init__()
        heads, width = arch.flash_layout[index]
        dim = arch.model_dim
        prefix = f"visual_transformer_blocks.{index}"
        self.self_attention = FlashAttention2D(
            dim, heads, sum(arch.axes_dims), f"{prefix}.self_attention", quant
        )
        self.feed_forward = FlashFeedForward(
            dim, width, f"{prefix}.feed_forward", quant
        )
        rows = len(arch.baked_timesteps)
        self.register_buffer(
            "visual_modulation_table", torch.empty(rows, 6 * dim, dtype=torch.bfloat16)
        )
        self.register_buffer(
            "xattn_bias_table", torch.empty(rows, dim, dtype=torch.float32)
        )

    def forward(
        self, x: Tensor, rope: Tensor, indices: Tensor, grid: tuple[int, int]
    ) -> Tensor:
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            self.visual_modulation_table.index_select(0, indices)
            .unsqueeze(1)
            .chunk(6, -1)
        )
        output = self.self_attention(_normalize(x, shift, scale), rope, grid)
        x.addcmul_(output.float(), gate.float())
        x.add_(self.xattn_bias_table.index_select(0, indices).unsqueeze(1))
        for chunk in x.split(32768, dim=1):
            hidden = self.feed_forward(_normalize(chunk, ff_shift, ff_scale))
            chunk.addcmul_(hidden.float(), ff_gate.float())
        return x
