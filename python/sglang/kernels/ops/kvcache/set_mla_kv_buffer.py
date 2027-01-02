"""JIT warp-vectorized scatter path for ``set_mla_kv_buffer``.

Each warp cooperatively loads one token's ``(nope, rope)`` row and scatters it
to ``kv_buffer`` at ``loc[i]`` (skipping ``reserved_skip_index``) using
``warp::load_bytes`` / ``warp::store_bytes``. Supports CUDA and HIP, with PDL
enabled on CUDA SM90+ (Hopper and later).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.kvcache.paged_rows import paged_layout

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def set_mla_kv_buffer_module(nope_bytes: int, rope_bytes: int, use_pdl: bool) -> Module:
    args = make_cpp_args(nope_bytes, rope_bytes, use_pdl)
    return load_jit(
        f"set_mla_kv_buffer_{nope_bytes}_{rope_bytes}",
        *args,
        cuda_files=["elementwise/set_mla_kv_buffer.cuh"],
        cuda_wrappers=[
            ("set_mla_kv_buffer", f"SetMlaKVBufferKernel<{args}>::run"),
        ],
    )


@cache_once
def can_use_set_mla_kv_buffer(nope_bytes: int, rope_bytes: int) -> bool:
    if nope_bytes <= 0 or rope_bytes <= 0 or (rope_bytes + nope_bytes) % 16 != 0:
        return False
    # Prebuild here so callers do not defer JIT compilation into CUDA-graph capture.
    set_mla_kv_buffer_module(nope_bytes, rope_bytes, is_arch_support_pdl())
    return True


def set_mla_kv_buffer(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
    *,
    reserved_skip_index: int = 0,
) -> None:
    """Write packed [k_nope | k_rope] rows into ``kv_buffer`` at ``loc`` indices.

    Shapes (any middle dims on the source tensors or flat buffer are flattened
    into the row payload):
        kv_buffer:    [num_slots, total_dim] or [num_slots, 1, total_dim], or a
                      paged [num_pages, page_size, 1, total_dim] whose pages are
                      not packed (``paged_layout``)
        cache_k_nope: [n_loc, nope_dim] or [n_loc, 1, nope_dim]
        cache_k_rope: [n_loc, rope_dim] or [n_loc, 1, rope_dim]
        loc:          [n_loc], contiguous int32 or int64

    Writes targeting ``reserved_skip_index`` are skipped. Slot 0 is reserved
    for CUDA-graph padding by default; pass -1 to disable skipping.
    """
    n_loc = loc.shape[0]
    if n_loc == 0:
        return

    src_nope = cache_k_nope.view(n_loc, -1) if cache_k_nope.dim() != 2 else cache_k_nope
    src_rope = cache_k_rope.view(n_loc, -1) if cache_k_rope.dim() != 2 else cache_k_rope
    paged = paged_layout(kv_buffer)
    if paged is not None:
        # The kernel takes each page's first row, a page stride apart, and
        # steps a row stride within the page.
        page_size, _, row_stride = paged
        buf = kv_buffer[:, 0, 0, :]
    elif kv_buffer.dim() == 4:
        page_size, row_stride = 1, 0
        if kv_buffer.shape[1] == 1:
            buf = kv_buffer[:, 0, 0, :]
        else:
            buf = kv_buffer.as_strided(
                (kv_buffer.shape[0] * kv_buffer.shape[1], kv_buffer.shape[-1]),
                (kv_buffer.stride(1), kv_buffer.stride(-1)),
                kv_buffer.storage_offset(),
            )
    else:
        page_size, row_stride = 1, 0
        buf = (
            kv_buffer.view(kv_buffer.shape[0], -1)
            if kv_buffer.dim() != 2
            else kv_buffer
        )

    nope_bytes = src_nope.shape[-1] * src_nope.element_size()
    rope_bytes = src_rope.shape[-1] * src_rope.element_size()
    module = set_mla_kv_buffer_module(nope_bytes, rope_bytes, is_arch_support_pdl())
    module.set_mla_kv_buffer(
        buf,
        loc,
        src_nope,
        src_rope,
        reserved_skip_index,
        page_size,
        row_stride,
    )
