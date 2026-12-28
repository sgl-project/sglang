"""Sampled-threshold DSA prefill top-k for gfx950 (CDNA4): ragged rows of FP32 scores.

Estimates each row's threshold from a 13,312-key sample (head + tail + strided middle),
streams the row once into a 4,096-entry LDS candidate list and runs an exact radix
selection over it. A misjudged row falls back in the kernel to the exact whole-row
selection. The selected scores equal topk_transform_ragged_v2's; which of several equal
scores at the threshold is kept can differ.

Faster than topk_transform_ragged_v2 only when the rows are many and all long (see
SAMPLED_TOPK_MIN_*); v2 is up to 2.6x faster on short rows, so callers gate on every
request's length, not on the width of the score matrix.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# MI355X crossover against topk_transform_ragged_v2
SAMPLED_TOPK_MIN_KEYS = 98304
SAMPLED_TOPK_MIN_ROWS = 384
SAMPLED_TOPK_K = 2048


@cache_once
def _is_gfx950() -> bool:
    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx950"


@cache_once
def _module() -> Module:
    if not _is_gfx950():
        raise RuntimeError("DSA sampled top-k requires gfx950")
    return load_jit(
        "dsa_sampled_topk_gfx950",
        cuda_files=["elementwise/dsa_sampled_topk_gfx950.cuh"],
        cuda_wrappers=[("run_ragged", "sglang::DSASampledTopK::run_ragged")],
        extra_cuda_cflags=["-O3"],
    )


def can_use_sampled_topk(score: torch.Tensor, topk: int, min_keys: int) -> bool:
    """``min_keys``: the fewest keys a request of the batch gives its rows."""
    return (
        score.is_cuda
        and _is_gfx950()
        and topk == SAMPLED_TOPK_K
        and score.ndim == 2
        and score.dtype == torch.float32
        and score.stride(1) == 1
        and score.shape[0] >= SAMPLED_TOPK_MIN_ROWS
        and min_keys >= SAMPLED_TOPK_MIN_KEYS
    )


def dsa_sampled_topk_transform_ragged_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk_indices_offset: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert topk == SAMPLED_TOPK_K
    out = torch.empty((score.shape[0], topk), dtype=torch.int32, device=score.device)
    _module().run_ragged(score, lengths, out, topk_indices_offset, row_starts)
    return out
