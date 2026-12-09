"""SM103a mHC projection (BF16x2 compensated TMA GEMM) and Sinkhorn reduction."""

from __future__ import annotations

import weakref
from typing import Dict, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

_HIDDEN_TMA = 20480
_SLICES_TMA = 128
_K_PER_SLICE_TMA = _HIDDEN_TMA // _SLICES_TMA
_WEIGHT_STRIDE_TMA = _K_PER_SLICE_TMA + 8

_PACKED_WEIGHT_CACHE: Dict[
    Tuple[int, int, int, int, int, int],
    Tuple[weakref.ref[torch.Tensor], weakref.ref[torch.Tensor], torch.Tensor],
] = {}


@cache_once
def _module():
    return load_jit(
        "mhc_mix_sinkhorn_sm103",
        cuda_files=["deepseek_v4/mhc_mix_sinkhorn_sm103.cuh"],
        cuda_wrappers=[
            ("run_gemm_tma_and_reduce", "MhcMixSinkhornSm103::run_gemm_tma_and_reduce"),
        ],
        extra_cuda_cflags=["--use_fast_math"],
        cuda_arch_policy="specific",
    )


def _pack_hc_weight_sl128(
    w_hi: torch.Tensor,
    w_mid: torch.Tensor,
) -> Tuple[torch.Tensor, bool]:
    key = (
        w_hi.data_ptr(),
        w_mid.data_ptr(),
        w_hi.device.index,
        w_hi.shape[1],
        w_hi._version,
        w_mid._version,
    )
    cached = _PACKED_WEIGHT_CACHE.get(key)
    if cached is not None:
        hi_ref, mid_ref, packed = cached
        if hi_ref() is w_hi and mid_ref() is w_mid:
            return packed, True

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

    # Never publish graph-pool tensors into the global cache during CUDA graph capture.
    if not torch.cuda.is_current_stream_capturing():

        def _evict(_ref: weakref.ref[torch.Tensor]) -> None:
            entry = _PACKED_WEIGHT_CACHE.get(key)
            if entry is not None and entry[2] is packed:
                _PACKED_WEIGHT_CACHE.pop(key, None)

        _PACKED_WEIGHT_CACHE[key] = (
            weakref.ref(w_hi, _evict),
            weakref.ref(w_mid, _evict),
            packed,
        )
    return packed, False


def prepack_hc_weight_sm103(w_hi: torch.Tensor, w_mid: torch.Tensor) -> None:
    """Eagerly pack BF16x2 weights into TMA layout outside CUDA graph capture."""
    _pack_hc_weight_sl128(w_hi, w_mid)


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
    enable_gemm_pdl: bool,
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
        enable_gemm_pdl,
    )


def hc_mix_stats_sinkhorn_sm103(
    x: torch.Tensor,
    weight_parts: Sequence[torch.Tensor],
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute mHC (pre, post, comb) coefficients via SM103a 128-slice TMA GEMM."""
    m, k = x.shape
    pre = torch.empty((m, 4), device=x.device, dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = torch.empty((m, 4, 4), device=x.device, dtype=torch.float32)
    if m == 0:
        return pre, post, comb

    w_packed, cache_hit = _pack_hc_weight_sl128(weight_parts[0], weight_parts[1])
    part_buf = torch.empty((m, _SLICES_TMA, 32), device=x.device, dtype=torch.float32)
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
        cache_hit,
    )
    return pre, post, comb
