"""Sampled-threshold one-read-per-row DSA prefill top-k for gfx950 (CDNA4).

For rows with at least 65,536 columns and enough rows to fill the device, estimates
a threshold from a 13,312-key sample (head + tail + strided middle), streams each
row once into a 4,096-entry LDS candidate list, and runs exact
radix selection over that list. Misjudged or short rows fall back in-kernel to the
exact whole-row histogram/scatter selection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils import is_gfx95_supported

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_IS_GFX95 = is_gfx95_supported()
SAMPLED_TOPK_MIN_COLS = 65536
SAMPLED_TOPK_MIN_ROWS = 64
SAMPLED_TOPK_K = 2048


@cache_once
def _module() -> Module:
    return load_jit(
        "dsa_sampled_topk_gfx950",
        cuda_files=["elementwise/dsa_sampled_topk_gfx950.cuh"],
        cuda_wrappers=[
            ("run_v2", "sglang::DSASampledTopK::run_v2"),
            ("run_paged", "sglang::DSASampledTopK::run_paged"),
            ("run_ragged", "sglang::DSASampledTopK::run_ragged"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def can_use_sampled_topk(score: torch.Tensor, topk: int) -> bool:
    return (
        _IS_GFX95
        and topk == SAMPLED_TOPK_K
        and score.is_cuda
        and score.ndim == 2
        and score.dtype == torch.float32
        and score.stride(1) == 1
        and score.shape[0] >= SAMPLED_TOPK_MIN_ROWS
        and score.shape[1] >= SAMPLED_TOPK_MIN_COLS
    )


def dsa_sampled_topk_v2(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert topk == SAMPLED_TOPK_K
    out = torch.empty((score.shape[0], topk), dtype=torch.int32, device=score.device)
    _module().run_v2(score, lengths, out, row_starts)
    return out


def dsa_sampled_topk_transform_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    page_table_size_1: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
    row_to_batch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert topk == SAMPLED_TOPK_K
    out = torch.empty((score.shape[0], topk), dtype=torch.int32, device=score.device)
    _module().run_paged(
        score, lengths, out, page_table_size_1, cu_seqlens_q, row_to_batch, row_starts
    )
    return out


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


def try_dsa_sampled_topk_v2(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if not can_use_sampled_topk(score, topk):
        return None
    return dsa_sampled_topk_v2(score, lengths, topk, row_starts=row_starts)


def try_dsa_sampled_topk_transform(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    is_paged: bool,
    page_table_1: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    topk_indices_offset: Optional[torch.Tensor] = None,
    row_starts: Optional[torch.Tensor] = None,
    batch_idx_list: Optional[List[int]] = None,
) -> Optional[torch.Tensor]:
    if not can_use_sampled_topk(logits, topk):
        return None
    if is_paged:
        row_to_batch = None
        if batch_idx_list is not None:
            # Zero-copy row_to_batch only applies when batch_idx_list is already a
            # per-row int32 device map; request-level selectors (with cu_seqlens_q or
            # Python lists) fall back to the legacy page_table_1[batch_idx_list] path.
            if (
                cu_seqlens_q is None
                and isinstance(batch_idx_list, torch.Tensor)
                and batch_idx_list.device == logits.device
                and batch_idx_list.dtype == torch.int32
                and batch_idx_list.ndim == 1
                and batch_idx_list.shape[0] == logits.shape[0]
                and batch_idx_list.is_contiguous()
            ):
                row_to_batch = batch_idx_list
            else:
                return None
        return dsa_sampled_topk_transform_fused(
            score=logits,
            lengths=lengths,
            page_table_size_1=page_table_1,
            cu_seqlens_q=cu_seqlens_q,
            topk=topk,
            row_starts=row_starts,
            row_to_batch=row_to_batch,
        )
    if topk_indices_offset is None:
        raise RuntimeError(
            "RAGGED topk_transform requires topk_indices_offset; "
            "expected extend-without-speculative metadata."
        )
    return dsa_sampled_topk_transform_ragged_fused(
        score=logits,
        lengths=lengths,
        topk_indices_offset=topk_indices_offset,
        topk=topk,
        row_starts=row_starts,
    )
