import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def load_overflow_prefix_op() -> None:
    import sgl_kernel  # noqa: F401  registers the sgl_kernel ops

    if hasattr(torch.ops.sgl_kernel, "fast_topk_transform_fused_overflow_prefix"):
        return
    path = os.environ.get("TOPK_OVERFLOW_NATIVE_SO")
    if path is None:
        raise RuntimeError(
            "SGLANG_DSA_TOPK_OVERFLOW_PREFIX needs TOPK_OVERFLOW_NATIVE_SO: "
            "sgl_kernel has no fast_topk_transform_fused_overflow_prefix"
        )
    torch.ops.load_library(path)
    logger.info("DSA overflow-prefix top-k loaded from %s", path)


def fast_topk_transform_fused_overflow_prefix(
    score: torch.Tensor,
    lengths: torch.Tensor,
    page_table_size_1: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert topk == 2048
    assert score.dim() == 2
    assert cu_seqlens_q is not None
    assert row_starts is not None or cu_seqlens_q.shape[0] - 1 != score.shape[0], (
        "overflow-prefix is restricted to the original legacy prefill entry"
    )
    dst_page_table = score.new_empty((score.shape[0], topk), dtype=torch.int32)
    torch.ops.sgl_kernel.fast_topk_transform_fused_overflow_prefix(
        score, lengths, dst_page_table, page_table_size_1, cu_seqlens_q, row_starts
    )
    return dst_page_table
