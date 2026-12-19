"""sgl-kernel-xpu fused Q/K RMSNorm + RoPE, with the op's own capability check."""

import torch

try:
    from sgl_kernel import (
        can_use_fused_inplace_qknorm_rope as _can_use_fused_inplace_qknorm_rope,
    )
    from sgl_kernel import fused_inplace_qknorm_rope as _fused_inplace_qknorm_rope
except ImportError:  # sgl-kernel-xpu builds before sgl-project/sgl-kernel-xpu#582
    _can_use_fused_inplace_qknorm_rope = None


def can_use_fused_inplace_qknorm_rope_sycl(
    head_dim: int,
    rope_dim: int,
    is_neox: bool,
    dtype: torch.dtype,
    cache_dtype: torch.dtype = torch.float32,
    round_norm_before_rope: bool = False,
) -> bool:
    if _can_use_fused_inplace_qknorm_rope is None:
        return False
    return _can_use_fused_inplace_qknorm_rope(
        head_dim, rope_dim, is_neox, dtype, cache_dtype, round_norm_before_rope
    )


def fused_inplace_qknorm_rope_sycl(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    is_neox: bool,
    eps: float,
    head_dim: int = 0,
    rope_dim: int = 0,
    round_norm_before_rope: bool = False,
) -> None:
    _fused_inplace_qknorm_rope(
        q,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        is_neox,
        eps=eps,
        head_dim=head_dim,
        rope_dim=rope_dim,
        round_norm_before_rope=round_norm_before_rope,
    )
