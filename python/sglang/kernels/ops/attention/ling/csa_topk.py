"""Exact block selection and page-table expansion for compressed Ling attention."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "ling_csa_topk",
        cuda_files=["attention/ling_csa_topk.cuh"],
        cuda_wrappers=[("select", "ling_csa::select")],
        extra_cuda_cflags=["-DSGL_TOPK_MODE=1"],
    )


def select_blocks_into(
    logits: torch.Tensor,
    counts: torch.Tensor,
    visible: torch.Tensor,
    out: torch.Tensor,
    ratio: int,
    table: torch.Tensor,
    rows: torch.Tensor | None = None,
) -> None:
    """Rank complete blocks by FP32 key then smaller ID, emit in logical ID order.

    Counts are the number of complete blocks (visible // ratio).
    Each output row holds K * ratio tokens plus room for a partial block.
    The table maps 64-token logical pages to physical pages. Prefill may
    share a table row across queries. Unused output slots receive -1.
    """
    # The vectorized scan requires each row to start on a float4 boundary.
    if logits.data_ptr() % 16 or logits.stride(1) != 1 or logits.stride(0) % 4:
        aligned = logits.new_empty((len(logits), max(4, (logits.size(1) + 3) & -4)))
        aligned[:, : logits.size(1)] = logits
        logits = aligned
    _module().select(
        logits,
        counts.contiguous(),
        visible.contiguous(),
        table,
        rows.contiguous() if rows is not None else None,
        out,
        ratio,
    )
