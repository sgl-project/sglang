"""Write-back encoder of the compressed HiCache host tier
(``kvcacheio/hicache_compress_encode.cuh``; used by ``srt/mem_cache/pool_host/compressed.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "hicache_compress_encode",
        cuda_files=["kvcacheio/hicache_compress_encode.cuh"],
        cuda_wrappers=[
            ("encode_kv", "&HiCacheCompressEncode::encode_kv"),
            ("encode_idx", "&HiCacheCompressEncode::encode_idx"),
        ],
    )


def encode_kv(
    *,
    k_ptrs: torch.Tensor,
    v_ptrs: torch.Tensor,
    dev_tok: torch.Tensor,
    host_page: torch.Tensor,
    tail_id: torch.Tensor,
    enc: torch.Tensor,
    grp: torch.Tensor,
    stats: torch.Tensor,
    slots: torch.Tensor,
    slot_bytes: int,
    tails: torch.Tensor,
    tail_stride: int,
    src_stride: int,
    table_tag: int,
    block_quota: int,
) -> None:
    """Encode KV pages into their host slots on the current stream. ``dev_tok``: int64 first device token
    row of each page; ``host_page``: int64 host page ids; ``tail_id``: int32 reserved tails (CUDA)."""
    _jit_module().encode_kv(
        k_ptrs, v_ptrs, dev_tok, host_page, tail_id, enc, grp, stats,
        slots.data_ptr(), slot_bytes, tails.data_ptr(), tail_stride, src_stride, table_tag, block_quota,
        torch.cuda.current_stream(dev_tok.device).cuda_stream,
    )


def encode_idx(
    *,
    layer_ptrs: torch.Tensor,
    dev_page: torch.Tensor,
    host_page: torch.Tensor,
    tail_id: torch.Tensor,
    enc: torch.Tensor,
    grp: torch.Tensor,
    stats: torch.Tensor,
    slots: torch.Tensor,
    slot_bytes: int,
    tails: torch.Tensor,
    tail_stride: int,
    item_bytes: int,
    table_tag: int,
    block_quota: int,
) -> None:
    """Encode indexer pages ([13 layers][2048 B] device page rows) into their host slots."""
    _jit_module().encode_idx(
        layer_ptrs, dev_page, host_page, tail_id, enc, grp, stats,
        slots.data_ptr(), slot_bytes, tails.data_ptr(), tail_stride, item_bytes, table_tag, block_quota,
        torch.cuda.current_stream(dev_page.device).cuda_stream,
    )
