"""SM103a mHC projection (BF16 compensated TMA/UMMA GEMM) and Sinkhorn reduction."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

_HIDDEN_TMA = 20480
_SLICES_TMA = 128
_K_PER_SLICE_TMA = _HIDDEN_TMA // _SLICES_TMA
_WEIGHT_STRIDE_TMA = _K_PER_SLICE_TMA + 8
_SINGLE_TILE_MAX_ROWS = 256
_UMMA_MIN_ROWS = 193
_MAX_ROWS = 2048


def _num_tiled_splits_for_m(m: int) -> int:
    if m <= _SINGLE_TILE_MAX_ROWS:
        return _SLICES_TMA
    return 32


def _num_umma_splits_for_m(m: int) -> int:
    if m <= 512:
        return 32
    if m <= 1024:
        return 20
    return 16


@cache_once
def _module():
    return load_jit(
        "mhc_mix_sinkhorn_sm103",
        cuda_files=["deepseek_v4/mhc_mix_sinkhorn_sm103.cuh"],
        cuda_wrappers=[
            ("run_gemm_tma_and_reduce", "MhcMixSinkhornSm103::run_gemm_tma_and_reduce"),
            (
                "run_gemm_umma_and_reduce",
                "MhcMixSinkhornSm103::run_gemm_umma_and_reduce",
            ),
        ],
        extra_cuda_cflags=["--use_fast_math"],
        cuda_arch_policy="specific",
    )


def pack_hc_weight_sm103(w_hi: torch.Tensor, w_mid: torch.Tensor) -> torch.Tensor:
    """Pack BF16x2 mHC projection weights into the SM103a 128-slice TMA layout."""
    with torch.no_grad():
        packed = torch.zeros(
            (_SLICES_TMA, 48, _WEIGHT_STRIDE_TMA),
            dtype=torch.bfloat16,
            device=w_hi.device,
        )
        packed[:, :24, :_K_PER_SLICE_TMA] = w_hi.view(
            24, _SLICES_TMA, _K_PER_SLICE_TMA
        ).permute(1, 0, 2)
        packed[:, 24:48, :_K_PER_SLICE_TMA] = w_mid.view(
            24, _SLICES_TMA, _K_PER_SLICE_TMA
        ).permute(1, 0, 2)
    return packed


@register_custom_op(mutates_args=["part_buf", "pre", "post", "comb"])
def _hc_mix_stats_sinkhorn_sm103(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    part_buf: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    inv_k: float,
    rms_eps: float,
    hc_eps: float,
) -> None:
    _module().run_gemm_tma_and_reduce(
        x,
        w_packed,
        part_buf,
        scale,
        base,
        pre,
        post,
        comb,
        inv_k,
        rms_eps,
        hc_eps,
    )


@register_custom_op(mutates_args=["part_buf", "pre", "post", "comb"])
def _hc_mix_stats_sinkhorn_sm103_umma(
    x: torch.Tensor,
    w_hi: torch.Tensor,
    w_mid: torch.Tensor,
    w_lo: torch.Tensor,
    part_buf: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    inv_k: float,
    rms_eps: float,
    hc_eps: float,
) -> None:
    _module().run_gemm_umma_and_reduce(
        x,
        w_hi,
        w_mid,
        w_lo,
        part_buf,
        scale,
        base,
        pre,
        post,
        comb,
        inv_k,
        rms_eps,
        hc_eps,
    )


def hc_mix_stats_sinkhorn_sm103(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    weight_parts: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute mHC (pre, post, comb) coefficients via SM103a TMA/UMMA GEMM."""
    m, k = x.shape
    pre = torch.empty((m, 4), device=x.device, dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((m, 4, 4), device=x.device, dtype=torch.float32)
    if m == 0:
        return pre, post, comb

    if m >= _UMMA_MIN_ROWS and weight_parts is not None:
        k_splits = _num_umma_splits_for_m(m)
        part_buf = torch.empty((m, k_splits, 32), device=x.device, dtype=torch.float32)
        _hc_mix_stats_sinkhorn_sm103_umma(
            x,
            weight_parts[0],
            weight_parts[1],
            weight_parts[2],
            part_buf,
            scale,
            base,
            pre,
            post,
            comb,
            1.0 / k,
            rms_eps,
            hc_eps,
        )
        return pre, post, comb

    k_splits = _num_tiled_splits_for_m(m)
    part_buf = torch.empty((m, k_splits, 32), device=x.device, dtype=torch.float32)
    _hc_mix_stats_sinkhorn_sm103(
        x,
        w_packed,
        part_buf,
        scale,
        base,
        pre,
        post,
        comb,
        1.0 / k,
        rms_eps,
        hc_eps,
    )
    return pre, post, comb
