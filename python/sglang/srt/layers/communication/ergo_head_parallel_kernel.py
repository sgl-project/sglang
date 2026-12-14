# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Triton peer-store kernel of the "peer" head-parallel all-to-all
(SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN=peer): program (step, row block, column
block) copies a [BLOCK_R, BLOCK_C] tile of block p = (rank + step) % world of
the source straight into rank p's symmetric buffer, in its final layout, with
NVLink stores. A plain copy: no arithmetic on the values."""

import torch
import triton
import triton.language as tl


@triton.jit
def _peer_store_2d_kernel(
    src,
    src_p_stride,
    src_row_stride,
    peers,
    rank,
    dst_offset,
    dst_row_stride,
    rows,
    cols,
    world,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    p = (rank + tl.program_id(0)) % world
    r = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)[:, None]
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    mask = (r < rows) & (c < cols)
    r64 = r.to(tl.int64)
    v = tl.load(
        src + p.to(tl.int64) * src_p_stride + r64 * src_row_stride + c, mask=mask
    )
    dst = tl.load(peers + p).to(tl.pointer_type(tl.bfloat16))
    tl.store(dst + dst_offset + r64 * dst_row_stride + c, v, mask=mask)


def peer_store_2d(
    src,
    src_p_stride,
    src_row_stride,
    peers,
    rank,
    dst_offset,
    dst_row_stride,
    rows,
    cols,
    world,
    block_r=16,
    block_c=256,
):
    assert src.dtype == torch.bfloat16 and src.is_contiguous()
    grid = (world, triton.cdiv(rows, block_r), triton.cdiv(cols, block_c))
    _peer_store_2d_kernel[grid](
        src,
        src_p_stride,
        src_row_stride,
        peers,
        rank,
        dst_offset,
        dst_row_stride,
        rows,
        cols,
        world,
        BLOCK_R=block_r,
        BLOCK_C=block_c,
        num_warps=4,
    )
