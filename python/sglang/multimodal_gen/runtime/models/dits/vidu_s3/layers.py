# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/modules/layers.py).
"""PyTorch layers and tensor operations shared by the transformer models."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .quantized import Int8Linear


class ViduS3BackboneBlock(nn.Module):
    def forward(self, operation, *args, **kwargs):
        # Condition prefill and denoising share weights. Both must enter
        # Module.__call__ so the layerwise residency hooks surround either pass.
        return operation(*args, **kwargs)


class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: torch.dtype | None = None,
        fp32_silu: bool = False,
    ):
        super().__init__()
        self.linear1 = nn.Linear(256, hidden_size, dtype=dtype)
        self.linear2 = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> Tensor:
        index = torch.arange(128, device=time.device, dtype=torch.float32)
        frequency = torch.exp(-math.log(10000) * index / 128)
        phase = (time * 1000).float()[:, None] * frequency
        features = torch.cat((phase.cos(), phase.sin()), dim=-1).to(self.linear1.weight)
        hidden = self.linear1(features)
        hidden = (
            F.silu(hidden.float()).to(hidden.dtype)
            if self.fp32_silu
            else F.silu(hidden)
        )
        return self.linear2(hidden)


class AdaLN(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        *,
        dtype: torch.dtype | None = None,
        fp32_silu: bool = False,
    ):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden_size, 4 * hidden_size, dtype=dtype)
        self.fp32_silu = fp32_silu

    def forward(self, time: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        time = F.silu(time.float()).to(time.dtype) if self.fp32_silu else F.silu(time)
        attn_scale, attn_gate, mlp_scale, mlp_gate = self.modulate_proj(time).chunk(
            4, dim=-1
        )
        return 1 + attn_scale, attn_gate.tanh(), 1 + mlp_scale, mlp_gate.tanh()


class GatedMLP(nn.Module):
    """Two-layer MLP with a SwiGLU gate."""

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        *,
        quantized: bool = False,
        tp_group=None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.tp_group = tp_group
        if tp_group is not None:
            full_width = ffn_hidden_size
            alignment = 64 if quantized else 1
            groups, tail = divmod(full_width, alignment)
            if tail or groups < tp_group.world_size:
                raise ValueError(
                    "Cannot split the Vidu FFN into whole quantization groups"
                )
            base, extra = divmod(groups, tp_group.world_size)
            rank = tp_group.rank_in_group
            start = (base * rank + min(rank, extra)) * alignment
            ffn_hidden_size = (base + int(rank < extra)) * alignment
        if quantized:
            self.linear_fc1 = Int8Linear(
                hidden_size, 2 * ffn_hidden_size, group_size=128
            )
            self.linear_fc2 = Int8Linear(ffn_hidden_size, hidden_size, group_size=64)
        else:
            self.linear_fc1 = nn.Linear(
                hidden_size, 2 * ffn_hidden_size, bias=False, dtype=dtype
            )
            self.linear_fc2 = nn.Linear(
                ffn_hidden_size, hidden_size, bias=False, dtype=dtype
            )

        if tp_group is not None:
            # FC1 stores the complete gate followed by the complete up projection.
            self.linear_fc1.checkpoint_slices = {"weight": (0, 2, full_width, start)}
            self.linear_fc2.checkpoint_slices = {"weight": (1, 1, full_width, start)}
            if quantized:
                self.linear_fc1.checkpoint_slices["weight_scale"] = (
                    0,
                    2,
                    full_width,
                    start,
                )
                self.linear_fc2.checkpoint_slices["weight_scale"] = (
                    1,
                    1,
                    full_width // alignment,
                    start // alignment,
                )

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.linear_fc1(x).chunk(2, dim=-1)
        hidden = (F.silu(gate.float()) * up.float()).to(x.dtype)
        if self.tp_group is None:
            return self.linear_fc2(hidden)
        # Round only after combining the partial products of the INT8 K groups.
        if isinstance(self.linear_fc2, Int8Linear):
            hidden = hidden.float()
        return self.tp_group.all_reduce(self.linear_fc2(hidden)).to(x.dtype)


class CaptionEmbedding(nn.Module):
    def __init__(
        self,
        text_dim: int,
        hidden_size: int,
        caption_length: int,
        *,
        dtype: torch.dtype | None = None,
        buffer_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.register_buffer(
            "y_embedding", torch.empty(caption_length, text_dim, dtype=buffer_dtype)
        )
        self.y_proj = nn.Linear(text_dim, hidden_size, dtype=dtype)

    def forward(self, prompt: Tensor) -> Tensor:
        return self.y_proj(prompt)
