"""Gather/scatter NHD KV pages in head-major, then buffer-major order."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "kv_head_outer",
        cuda_files=["kvcacheio/head_outer.cuh"],
        cuda_wrappers=[
            ("pack", "HeadOuterCopy<true>::run"),
            ("unpack", "HeadOuterCopy<false>::run"),
        ],
    )


def copy_kv_head_outer(
    ptrs: torch.Tensor,
    pages: torch.Tensor,
    packed: torch.Tensor,
    *,
    page_size: int,
    heads: int,
    head_bytes: int,
    first: int,
    count: int,
    pack: bool,
) -> None:
    """Copy a local head interval to/from a flat CUDA byte buffer.

    The caller owns the uint64 pointer table, validates the int32 page IDs
    against the pools and provides 16-byte-aligned rows of equal geometry.
    Scatter requires distinct destination pages. Empty page lists are valid.
    """
    module = _module()
    op = module.pack if pack else module.unpack
    op(ptrs, pages, packed, page_size, heads, head_bytes, first, count)
