"""MLU MLA cache gather with a bounded persistent grid."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 1}, num_stages=3, num_warps=1),
        triton.Config({"BLOCK_M": 1}, num_stages=5, num_warps=1),
        triton.Config({"BLOCK_M": 16}, num_stages=3, num_warps=1),
        triton.Config({"BLOCK_M": 64}, num_stages=5, num_warps=1),
    ],
    key=[
        "n_loc_bucket",
        "nope_dim",
        "rope_dim",
        "buffer_stride",
        "nope_stride",
        "rope_stride",
    ],
)
@triton.heuristics(
    {
        "BLOCK_N": lambda a: triton.next_power_of_2(a["nope_dim"] + a["rope_dim"]),
        "PAGE_SHIFT": lambda a: a["page_size"].bit_length() - 1,
        "SINGLE_TILE": lambda a: a["n_loc"] <= a["BLOCK_M"] * a["core_count"],
    }
)
@triton.jit(do_not_specialize=["n_loc", "n_loc_bucket"])
def _get_mla_kv_buffer_kernel(
    kv_buffer_ptr,
    cache_k_nope_ptr,
    cache_k_rope_ptr,
    loc_ptr,
    scale_ptr,
    buffer_stride: tl.constexpr,
    page_size: tl.constexpr,
    scale_page_stride: tl.constexpr,
    nope_stride: tl.constexpr,
    rope_stride: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    n_loc,
    n_loc_bucket,
    core_count: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    cols = tl.arange(0, BLOCK_N)
    nope_offsets = tl.arange(0, nope_dim)
    if SINGLE_TILE:
        iterations = 1
    else:
        iterations = tl.cdiv(tl.cdiv(n_loc, BLOCK_M), tl.num_programs(0))
    for i in range(iterations):
        block = tl.program_id(0) + i * tl.num_programs(0)
        block_offset = block.to(tl.int64) * BLOCK_M
        rows = block_offset + tl.arange(0, BLOCK_M)
        valid = rows < n_loc
        # Use int64 to avoid overflow when computing cache offsets.
        loc = tl.load(loc_ptr + rows, mask=valid, other=0).to(tl.int64)
        if scale_ptr is not None:
            # Avoid signed int64 division and remainder for power-of-two pages.
            if (1 << PAGE_SHIFT) == page_size:
                page = loc >> PAGE_SHIFT
                slot = loc & (page_size - 1)
            else:
                page = loc // page_size
                slot = loc % page_size
            # INT8 pages end with FP32 scales. Each pointer uses its own element size.
            data_offset = page * buffer_stride + slot * (nope_dim + rope_dim)
            scale_offset = page * scale_page_stride + slot
        else:
            data_offset = loc * buffer_stride
        # Invalid rows read slot zero; only valid rows are written below.
        val = tl.load(
            kv_buffer_ptr + data_offset[:, None] + cols[None, :],
            mask=(cols < nope_dim + rope_dim)[None, :],
        )
        if scale_ptr is not None:
            val = val.to(tl.float32) * tl.load(scale_ptr + scale_offset)[:, None]
        tl.store(
            cache_k_nope_ptr + rows[:, None] * nope_stride + nope_offsets[None, :],
            val[:, 0:nope_dim],
            mask=valid[:, None],
        )
        if rope_dim > 0:
            rope_offsets = tl.arange(0, rope_dim)
            tl.store(
                cache_k_rope_ptr + rows[:, None] * rope_stride + rope_offsets[None, :],
                val[:, nope_dim : nope_dim + rope_dim],
                mask=valid[:, None],
            )


def get_mla_kv_buffer_mlu(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: Optional[torch.Tensor] = None,
    *,
    core_count: int,
    scale: Optional[torch.Tensor] = None,
) -> None:
    """Gather MLA cache rows with a bounded persistent grid on MLU."""
    n_loc = loc.numel()
    if n_loc == 0:
        return
    nope_dim = cache_k_nope.shape[-1]
    rope_dim = cache_k_rope.shape[-1] if cache_k_rope is not None else 0
    if scale is not None and (
        kv_buffer.ndim != 4
        or kv_buffer.stride()[-2:] != (nope_dim + rope_dim, 1)
        or scale.stride(-1) != 1
    ):
        raise ValueError(
            "MLU INT8 MLA gather requires a 4D KV buffer with trailing strides "
            f"({nope_dim + rope_dim}, 1) and unit stride along the scale slot axis."
        )

    # Split each power-of-two interval in two to bound tuning without
    # sharing one configuration across a full 2x change in row count.
    bucket_size = max(1, triton.next_power_of_2(n_loc) // 4)
    n_loc_bucket = triton.cdiv(n_loc, bucket_size) * bucket_size
    # Each program loops over row tiles, avoiding a token-count-sized grid.
    grid = lambda meta: (min(triton.cdiv(n_loc, meta["BLOCK_M"]), core_count),)
    _get_mla_kv_buffer_kernel[grid](
        kv_buffer,
        cache_k_nope,
        cache_k_rope,
        loc,
        scale,
        kv_buffer.stride(0),
        kv_buffer.shape[-2] if scale is not None else 1,
        scale.stride(0) if scale is not None else 0,
        cache_k_nope.stride(0),
        cache_k_rope.stride(0) if cache_k_rope is not None else 0,
        nope_dim,
        rope_dim,
        n_loc,
        n_loc_bucket,
        core_count,
    )
