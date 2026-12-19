"""Graph-safe on-GPU exact FP8 indexer top-k fallback for flagged rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

from .fp8_indexer import FP8_INDEXER_NUM_HEADS
from .topk_candidates import SUPPORTED_TOPK

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_exact_fallback_fp8_module(num_heads: int, topk: int) -> Module:
    if num_heads not in FP8_INDEXER_NUM_HEADS:
        raise RuntimeError(
            f"num_heads must be one of {FP8_INDEXER_NUM_HEADS}, got {num_heads}"
        )
    if topk not in SUPPORTED_TOPK:
        raise RuntimeError(f"topk must be one of {SUPPORTED_TOPK}, got {topk}")
    args = make_cpp_args(num_heads, topk)
    return load_jit(
        "dsa_prefill_exact_fallback_fp8",
        *args,
        cuda_files=["dsa/litetopk_prefill/exact_fallback_fp8.cuh"],
        cuda_wrappers=[("run", f"ExactFallbackFP8Kernel<{args}>::run")],
    )


def exact_fallback_fp8_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    bad_rows: torch.Tensor,
    out: torch.Tensor,
    *,
    any_bad: Optional[torch.Tensor] = None,
    out_offsets: Optional[torch.Tensor] = None,
) -> None:
    """Recompute exact top-k on GPU only for rows where ``bad_rows[r] != 0``."""
    num_heads = q_fp8.shape[1]
    topk = out.shape[1]
    module = _jit_exact_fallback_fp8_module(num_heads, topk)
    module.run(
        q_fp8,
        weights,
        kv_fp8,
        kv_scale,
        ks,
        ke,
        bad_rows,
        any_bad,
        out_offsets,
        out,
    )
