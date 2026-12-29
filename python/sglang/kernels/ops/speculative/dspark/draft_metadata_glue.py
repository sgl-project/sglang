"""Fused, graph-capturable DSpark SWA-ring draft metadata build."""

from __future__ import annotations

from typing import Optional

import msgspec
import torch


class DraftMetadataPlan(msgspec.Struct, frozen=True):
    """Per-bucket static config and persistent output buffers for draft glue."""

    start_pos: torch.Tensor
    seqused: torch.Tensor
    actual_kv: torch.Tensor
    sparse_indices: torch.Tensor
    sparse_lengths: torch.Tensor
    swa_loc: torch.Tensor
    page_table: torch.Tensor
    window: int
    draft_width: int
    ring: int
    page_size: int


def _import_npu_build_dspark_draft_metadata():
    try:
        from sgl_kernel_npu.operators.speculative import (
            build_dspark_draft_metadata as npu_build_dspark_draft_metadata,
        )
    except ImportError as exc:
        raise ImportError(
            "SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED=1 requires "
            "sgl_kernel_npu.operators.speculative.build_dspark_draft_metadata. "
            "Upgrade sgl-kernel-npu or set "
            "SGLANG_NPU_DSV41_DRAFT_META_GLUE_FUSED=0 to fall back to the "
            "unfused PyTorch metadata chain."
        ) from exc
    return npu_build_dspark_draft_metadata


def build_draft_metadata(
    *,
    plan: DraftMetadataPlan,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    final_lens: torch.Tensor,
    req_pool: torch.Tensor,
    num_reqs: int,
    valid_from: Optional[torch.Tensor] = None,
) -> None:
    """Fill every draft-glue buffer bound in ``plan`` in place via sgl-kernel-npu."""
    if positions.numel() == 0:
        return
    npu_build_dspark_draft_metadata = _import_npu_build_dspark_draft_metadata()
    npu_build_dspark_draft_metadata(
        positions=positions,
        seq_lens=seq_lens,
        final_lens=final_lens,
        req_pool=req_pool,
        start_pos=plan.start_pos,
        seqused=plan.seqused,
        actual_kv=plan.actual_kv,
        sparse_indices=plan.sparse_indices,
        sparse_lengths=plan.sparse_lengths,
        swa_loc=plan.swa_loc,
        page_table=plan.page_table,
        num_reqs=int(num_reqs),
        window=int(plan.window),
        draft_width=int(plan.draft_width),
        ring=int(plan.ring),
        page_size=int(plan.page_size),
        valid_from=valid_from,
    )
