"""PDL-chained exact fallback for FP8/FP4 prefill DSA indexer top-k (SM100).

Very rare slow path (slab/bank overflow or under-selection; 0% on typical serving traffic).
Intentionally kept simple -- do not over-optimize at the cost of complexity or fast-path overhead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

from .fp4_indexer import FP4_INDEXER_NUM_HEADS
from .fp8_indexer import FP8_INDEXER_NUM_HEADS
from .topk_candidates import SUPPORTED_TOPK

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Mirrors kDefaultClusterSize / kChunkKeys / kScratchWordsPerCta in fallback_common.cuh.
_CLUSTER_SIZE = 8
_CHUNK_KEYS = 32768
_SCRATCH_WORDS_PER_CTA = 4 * 2048 + 32 + _CHUNK_KEYS


def _alloc_fallback_scratch(device: torch.device) -> torch.Tensor:
    sm_count = max(current_arch().num_sms, _CLUSTER_SIZE)
    return torch.empty(
        sm_count * _SCRATCH_WORDS_PER_CTA, dtype=torch.int32, device=device
    )


@cache_once
def _jit_fp8_fallback_module(
    num_heads: int,
    topk: int,
    cluster_size: int,
    deterministic: bool,
) -> Module:
    if num_heads not in FP8_INDEXER_NUM_HEADS:
        raise RuntimeError(
            f"num_heads must be one of {FP8_INDEXER_NUM_HEADS}, got {num_heads}"
        )
    if topk not in SUPPORTED_TOPK:
        raise RuntimeError(f"topk must be one of {SUPPORTED_TOPK}, got {topk}")
    args = make_cpp_args(num_heads, topk, cluster_size, deterministic)
    return load_jit(
        "dsa_prefill_fp8_fallback",
        *args,
        cuda_files=["dsa/litetopk_prefill/fp8_fallback.cuh"],
        cuda_wrappers=[("run", f"Fp8FallbackKernel<{args}>::run")],
    )


@cache_once
def _jit_fp4_fallback_module(
    num_heads: int,
    topk: int,
    cluster_size: int,
    deterministic: bool,
) -> Module:
    if num_heads not in FP4_INDEXER_NUM_HEADS:
        raise RuntimeError(
            f"num_heads must be one of {FP4_INDEXER_NUM_HEADS}, got {num_heads}"
        )
    if topk not in SUPPORTED_TOPK:
        raise RuntimeError(f"topk must be one of {SUPPORTED_TOPK}, got {topk}")
    args = make_cpp_args(num_heads, topk, cluster_size, deterministic)
    return load_jit(
        "dsa_prefill_fp4_fallback",
        *args,
        cuda_files=["dsa/litetopk_prefill/fp4_fallback.cuh"],
        cuda_wrappers=[("run", f"Fp4FallbackKernel<{args}>::run")],
    )


def fp8_indexer_fallback(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    out: torch.Tensor,
    fallback_rows: torch.Tensor,
    fallback_state: torch.Tensor,
    scratch: Optional[torch.Tensor] = None,
    *,
    out_offsets: Optional[torch.Tensor] = None,
    deterministic: bool = False,
) -> None:
    if scratch is None:
        scratch = _alloc_fallback_scratch(q_fp8.device)
    _jit_fp8_fallback_module(
        q_fp8.shape[1], out.shape[1], _CLUSTER_SIZE, deterministic
    ).run(
        q_fp8,
        weights,
        kv_fp8,
        kv_scale,
        ks,
        ke,
        out_offsets,
        fallback_rows,
        fallback_state,
        scratch,
        out,
    )


def fp4_indexer_fallback(
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    weights: torch.Tensor,
    kv_fp4: torch.Tensor,
    kv_sf: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    out: torch.Tensor,
    fallback_rows: torch.Tensor,
    fallback_state: torch.Tensor,
    scratch: Optional[torch.Tensor] = None,
    *,
    out_offsets: Optional[torch.Tensor] = None,
    deterministic: bool = False,
) -> None:
    if scratch is None:
        scratch = _alloc_fallback_scratch(q_fp4.device)
    _jit_fp4_fallback_module(
        q_sf.shape[1], out.shape[1], _CLUSTER_SIZE, deterministic
    ).run(
        q_fp4,
        q_sf,
        kv_fp4,
        kv_sf,
        weights,
        ks,
        ke,
        out_offsets,
        fallback_rows,
        fallback_state,
        scratch,
        out,
    )
