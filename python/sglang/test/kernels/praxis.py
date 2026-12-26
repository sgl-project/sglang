# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 rotary tables and eager RoPE + RMSNorm references for kernel tests and benchmarks."""

from contextlib import nullcontext

import torch

from sglang.multimodal_gen.runtime.models.dits.praxis_layers import (
    Fp32RMSNorm,
    RotaryEmbedding,
    apply_rope,
    rms_norm,
)


def praxis_rope_table(
    batch: int, seq_len: int, head_dim: int, device: torch.device
) -> torch.Tensor:
    """Float32 ``(batch, seq_len, head_dim // 2, 2)`` table with the checkpoint's rotary settings."""
    rope = RotaryEmbedding(
        dim=head_dim,
        effective_dim=min(64, head_dim),
        base=26_000_000,
        table_size=1_000_000,
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.int64)[None]
    positions = positions.expand(batch, -1)
    if batch > 1:
        # Distinct positions per batch row; the offset is arbitrary.
        positions = positions + torch.arange(batch, device=device)[:, None] * 129_600
    return rope(positions)


def aten_rms_norm():
    """Context that keeps ``F.rms_norm`` on ATen's kernel, as a serving worker does."""
    try:
        from torch.backends import python_native
    except ImportError:
        return nullcontext()
    return python_native.operations_disabled("_fused_rms_norm")


def eager_gated_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    rope: torch.Tensor,
    q_norm: Fp32RMSNorm,
    k_norm: Fp32RMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``GatedAttention``'s eager q/k chain: head split, ``apply_rope``, ``Fp32RMSNorm``."""
    b, s, _ = q.shape
    qh = q.reshape(b, s, -1, 128).permute(0, 2, 1, 3)
    kh = k.reshape(b, s, -1, 128).permute(0, 2, 1, 3)
    return q_norm(apply_rope(qh, rope)), k_norm(apply_rope(kh, rope))


def eager_expert_qk(
    x: torch.Tensor, rope: torch.Tensor, num_heads: int
) -> torch.Tensor:
    """``ActionExpertBlock``'s eager q/k chain: head split, ``apply_rope``, ``rms_norm``."""
    b, s, _ = x.shape
    xh = x.view(b, s, num_heads, 64).transpose(1, 2)
    return rms_norm(apply_rope(xh, rope))
