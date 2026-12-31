from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

SUPPORTED_GROUP_TOPK = (128, 160, 192, 224, 256, 512)


@cache_once
def _jit_kpool_topk_transform_module(group_topk: int) -> Module:
    if group_topk not in SUPPORTED_GROUP_TOPK:
        raise ValueError(
            "fast_kpool_topk_transform_fused supports pool-level topk "
            f"{SUPPORTED_GROUP_TOPK}, got {group_topk}"
        )
    return load_jit(
        f"kpool_topk_transform_{group_topk}",
        cuda_files=["dsa/kpool_topk_transform.cuh"],
        cuda_wrappers=[("kpool_topk_transform", "KpoolTopKTransformKernel::transform")],
        extra_cuda_cflags=[f"-DSGL_GROUP_TOPK={group_topk}"],
    )


def fast_kpool_topk_transform_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    kpool: int,
    topk: int,
    page_table: Optional[torch.Tensor] = None,
    topk_indices_offset: Optional[torch.Tensor] = None,
    row_starts: Optional[torch.Tensor] = None,
    seq_lens: Optional[torch.Tensor] = None,
    page_table_row_index: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if kpool <= 1 or topk <= 0 or topk % kpool != 0:
        raise ValueError(
            f"topk ({topk}) must be a positive multiple of kpool ({kpool} > 1)"
        )
    group_topk = topk // kpool
    module = _jit_kpool_topk_transform_module(group_topk)

    out_cols = topk + (kpool - 1 if seq_lens is not None else 0)
    dst_token_indices = score.new_empty((score.shape[0], out_cols), dtype=torch.int32)

    module.kpool_topk_transform(
        score,
        lengths,
        dst_token_indices,
        kpool,
        page_table,
        topk_indices_offset,
        row_starts,
        seq_lens,
        page_table_row_index,
    )
    return dst_token_indices
