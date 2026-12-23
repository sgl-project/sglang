"""Few-row BF16 batched GEMM with PDL support for MLA W_UK / W_UV projections (SM90+).

Computes ``out[m, h, n] = sum_k x[m, h, k] * w[h, k, n]`` where ``w.transpose(1, 2)``
is contiguous ``[H, N, K]`` (MLA's ``w_kc`` and ``w_vc`` layout).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm_at_least

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_ROWS = 16
MAX_MXFP8_ROWS = 8
_TILE_N = 16
_CHUNK_K = 32

# (num_warps, chunks_per_warp, tiles_per_cta) keyed by (H, N, K), tuned on SM103.
_SHAPE_CONFIGS = {
    (8, 512, 192): (6, 1, 1),  # W_UK: 8 * (512 / 16) = 256 CTAs
    (8, 256, 512): (8, 2, 1),  # W_UV: 8 * (256 / 16) = 128 CTAs
    (16, 512, 192): (6, 1, 4),  # H=16 W_UK: 128 CTAs
    (16, 256, 512): (8, 2, 2),  # H=16 W_UV: 128 CTAs
}


def bmm_small_m_config(
    m: int, h: int, n: int, k: int
) -> Optional[Tuple[int, int, int]]:
    if not 1 <= m <= MAX_ROWS or k % _CHUNK_K or n % _TILE_N:
        return None
    return _SHAPE_CONFIGS.get((h, n, k))


@cache_once
def _jit_bmm_module(
    m: int,
    k: int,
    num_warps: int,
    chunks_per_warp: int,
    tiles_per_cta: int,
) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("bf16_bmm_small_m requires SM90+")
    params = (m, k, num_warps, chunks_per_warp, tiles_per_cta, is_arch_support_pdl())
    args = make_cpp_args(*params)
    return load_jit(
        "bf16_bmm_small_m",
        *args,
        cuda_files=["gemm/bf16_bmm_small_m.cuh"],
        cuda_wrappers=[("run", f"Bf16BmmSmallM<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def can_use_bf16_bmm_small_m(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether ``x[M, H, K]`` and ``w[H, K, N]`` qualify for ``bf16_bmm_small_m``."""
    if (
        not x.is_cuda
        or not w.is_cuda
        or x.device != w.device
        or not is_cuda_sm_at_least(9, x.device)
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.ndim != 3
        or w.ndim != 3
    ):
        return False
    m, h, k = x.shape
    if w.shape[0] != h or w.shape[1] != k:
        return False
    n = w.shape[2]
    if bmm_small_m_config(m, h, n, k) is None:
        return False
    if x.stride(2) != 1 or (x.stride(0) * 2) % 16 != 0 or (x.stride(1) * 2) % 16 != 0:
        return False
    if x.data_ptr() % 16 != 0 or w.data_ptr() % 16 != 0:
        return False
    # w.transpose(1, 2) must be contiguous along K with 16-byte aligned head stride (w_s0, K, 1)
    return w.stride(1) == 1 and w.stride(2) == k and (w.stride(0) * 2) % 16 == 0


def bf16_bmm_small_m(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    config: Optional[Tuple[int, int, int]] = None,
) -> torch.Tensor:
    """Compute ``out[M, H, N] = einsum('mhk,hkn->mhn', x, w)`` using SM90+ PDL BF16 MMA."""
    m, h, k = x.shape
    n = w.shape[2]
    cfg = bmm_small_m_config(m, h, n, k) if config is None else config
    if cfg is None:
        raise ValueError(
            f"Unsupported bf16_bmm_small_m shape: M={m}, H={h}, N={n}, K={k}"
        )
    if out is None:
        out = torch.empty((m, h, n), dtype=torch.bfloat16, device=x.device)
    w_t = w.transpose(1, 2)
    _jit_bmm_module(m, k, *cfg).run(x, w_t, out)
    return out


@cache_once
def _jit_bmm_with_decode_prep_module(
    m: int,
    k: int,
    num_warps: int,
    chunks_per_warp: int,
    tiles_per_cta: int,
) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("bf16_bmm_small_m_with_decode_prep requires SM90+")
    params = (m, k, num_warps, chunks_per_warp, tiles_per_cta, is_arch_support_pdl())
    args = make_cpp_args(*params)
    return load_jit(
        "bf16_bmm_small_m_with_decode_prep",
        *args,
        cuda_files=["gemm/bf16_bmm_small_m.cuh"],
        cuda_wrappers=[("run", f"Bf16BmmSmallMWithDecodePrep<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def bf16_bmm_small_m_with_decode_prep(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    q_rope: torch.Tensor,
    q_out: torch.Tensor,
    rotary_emb,
    positions: torch.Tensor,
    skip_loc: int = -1,
    out: Optional[torch.Tensor] = None,
    config: Optional[Tuple[int, int, int]] = None,
) -> torch.Tensor:
    """Compute W_UK BF16 BMM and GLM LoopLM decode prep (MRoPE + FP8 KV store) in one launch."""
    from sglang.kernels.ops.attention.set_mla_kv_concat_q import _mrope_axis_bits

    m, h, k = x.shape
    n = w.shape[2]
    cfg = bmm_small_m_config(m, h, n, k) if config is None else config
    if cfg is None:
        raise ValueError(
            f"Unsupported bf16_bmm_small_m shape: M={m}, H={h}, N={n}, K={k}"
        )
    if out is None:
        out = torch.empty((m, h, n), dtype=torch.bfloat16, device=x.device)
    rotary_emb._match_cos_sin_cache_dtype(q_rope)
    buf = kv_buffer.view(kv_buffer.shape[0], -1)
    w_t = w.transpose(1, 2)
    _jit_bmm_with_decode_prep_module(m, k, *cfg).run(
        x,
        w_t,
        out,
        buf if buf.dtype == torch.uint8 else buf.view(torch.uint8),
        loc,
        k_nope.reshape(k_nope.shape[0], -1),
        k_rope.reshape(k_rope.shape[0], -1),
        q_rope,
        q_out,
        rotary_emb.cos_sin_cache,
        positions,
        _mrope_axis_bits(rotary_emb),
        skip_loc,
    )
    return out


_MXFP8_SHAPE_CONFIGS = {
    (8, 256, 512): (8, 2, True),
    (16, 256, 512): (8, 2, False),
    (32, 256, 512): (8, 2, False),
    (64, 256, 512): (8, 2, False),
}


@cache_once
def _jit_bmm_mxfp8_module(
    m: int,
    k: int,
    num_warps: int,
    chunks_per_warp: int,
    cluster2: bool = False,
) -> Module:
    if not is_cuda_sm_at_least(9):
        raise RuntimeError("bf16_bmm_small_m_mxfp8 requires SM90+")
    params = (m, k, num_warps, chunks_per_warp, is_arch_support_pdl(), cluster2)
    args = make_cpp_args(*params)
    return load_jit(
        "bf16_bmm_small_m_mxfp8",
        *args,
        cuda_files=["gemm/bf16_bmm_small_m.cuh"],
        cuda_wrappers=[("run", f"Bf16BmmSmallMMxfp8<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def can_use_bf16_bmm_small_m_mxfp8(x: torch.Tensor, w: torch.Tensor) -> bool:
    if (
        not x.is_cuda
        or not w.is_cuda
        or x.device != w.device
        or not is_cuda_sm_at_least(9, x.device)
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or x.ndim != 3
        or w.ndim != 3
    ):
        return False
    m, h, k = x.shape
    if not 1 <= m <= MAX_MXFP8_ROWS or w.shape[0] != h or w.shape[1] != k:
        return False
    n = w.shape[2]
    cfg = _MXFP8_SHAPE_CONFIGS.get((h, n, k))
    if cfg is None or cfg[0] < m or n % 32 != 0:
        return False
    if x.stride(2) != 1 or (x.stride(0) * 2) % 16 != 0 or (x.stride(1) * 2) % 16 != 0:
        return False
    if x.data_ptr() % 16 != 0 or w.data_ptr() % 16 != 0:
        return False
    return w.stride(1) == 1 and w.stride(2) == k and (w.stride(0) * 2) % 16 == 0


def bf16_bmm_small_m_mxfp8(
    x: torch.Tensor,
    w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    m, h, k = x.shape
    n = w.shape[2]
    cfg = _MXFP8_SHAPE_CONFIGS.get((h, n, k))
    if cfg is None:
        raise ValueError(
            f"Unsupported bf16_bmm_small_m_mxfp8 shape: M={m}, H={h}, N={n}, K={k}"
        )
    total_cols = h * n
    n_col_blocks = ((total_cols // 32) + 3) // 4
    q_out = torch.empty((m, total_cols), dtype=torch.float8_e4m3fn, device=x.device)
    scales_out = torch.empty(128 * n_col_blocks * 4, dtype=torch.uint8, device=x.device)
    w_t = w.transpose(1, 2)
    _jit_bmm_mxfp8_module(m, k, *cfg).run(x, w_t, q_out, scales_out)
    return q_out, scales_out
