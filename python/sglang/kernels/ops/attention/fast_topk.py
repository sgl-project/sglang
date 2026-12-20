from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_FAST_TOPK_SUPPORTED_K = (512, 2048)
_MULTI_CTA_MAX_BATCH = 16
_MULTI_CTA_MIN_COLS = 8192
_MULTI_CTA_CHUNKS = 16
_MULTI_CTA_MAX_CAND = 4096


@cache_once
def _jit_fast_topk_module(topk: int) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    # Checks on the compile key live here, not in `fast_topk`: `cache_once`
    # keys on `topk`, so this runs once per specialisation.
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl())
    return load_jit(
        "fast_topk",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[
            ("fast_topk", f"FastTopKKernel<{args}>::run"),
            ("fast_topk_multi", f"FastTopKKernel<{args}>::run_multi"),
        ],
    )


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Per-row top-k selection over a fp32 score matrix.

    Row b selects the `topk` largest values in
    ``score[b, row_starts[b] : row_starts[b] + lengths[b]]`` and returns their
    indices relative to ``row_starts[b]``. Slots beyond ``lengths[b]`` are -1.
    Output order within a row is unspecified (atomic collection order).

    Parameters
    ----------
    score      : CUDA fp32 tensor [B, L]
    lengths    : CUDA int32 tensor [B]
    topk       : number of indices per row; 512 or 2048
    row_starts : optional CUDA int32 tensor [B]; if omitted, every row starts at 0
                 and no tensor is allocated

    Returns
    -------
    CUDA int32 tensor [B, topk]
    """
    batch, cols = score.shape
    indices = score.new_empty((batch, topk), dtype=torch.int32)

    module = _jit_fast_topk_module(topk)
    if 1 <= batch <= _MULTI_CTA_MAX_BATCH and cols >= _MULTI_CTA_MIN_COLS:
        partial_hist = score.new_empty(
            (batch, _MULTI_CTA_CHUNKS, 256), dtype=torch.int32
        )
        cand_idx = score.new_empty((batch, _MULTI_CTA_MAX_CAND), dtype=torch.int32)
        cand_hist = score.new_empty((batch, _MULTI_CTA_CHUNKS, 256), dtype=torch.int32)
        row_meta = score.new_empty((batch, 2), dtype=torch.int32)
        module.fast_topk_multi(
            score,
            row_starts,
            indices,
            lengths,
            partial_hist,
            cand_idx,
            cand_hist,
            row_meta,
        )
    else:
        module.fast_topk(score, row_starts, indices, lengths)
    return indices
