# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Exchange interleaved BF16 queries and head shards over symmetric memory."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    _blockwise_barrier,
    _get_flat_tid,
    _sync_threads,
)

_P2P_BLOCK_SIZE = 1024
_P2P_UNROLL = 4
_P2P_MIN_BLOCKS = 4
_P2P_MAX_BLOCKS = 128


@triton.jit
def _local_st_128(out_ptr, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            st.relaxed.sys.global.v4.b32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[out_ptr, x, y, z, w, mask.to(tl.int32)],
        dtype=(tl.uint32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _local_cached_ld_128(in_ptr, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $5, 1;
            @!%p0 bra zero;
            ld.global.v4.b32 {$0, $1, $2, $3}, [$4];
            bra end;
            zero:
            mov.b32 $0, 0;
            mov.b32 $1, 0;
            mov.b32 $2, 0;
            mov.b32 $3, 0;
            end:
        }
        """,
        "=r,=r,=r,=r,l,r",
        args=[in_ptr, mask.to(tl.int32)],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _local_cached_st_128(out_ptr, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            st.global.v4.b32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[out_ptr, x, y, z, w, mask.to(tl.int32)],
        dtype=(tl.uint32),
        is_pure=False,
        pack=1,
    )


def _is_chunk16_aligned_bf16(tensor: torch.Tensor) -> bool:
    """True when contiguous 8-element BF16 chunks align to 16-byte vector ops."""
    return (
        tensor.dtype == torch.bfloat16
        and tensor.ndim >= 2
        and tensor.shape[-1] % 8 == 0
        and tensor.stride(-1) == 1
        and all(s % 8 == 0 for s in tensor.stride()[:-1])
        and tensor.storage_offset() % 8 == 0
        and tensor.data_ptr() % 16 == 0
    )


def _num_p2p_blocks(chunks: int, max_blocks: int = _P2P_MAX_BLOCKS) -> int:
    return max(
        min(_P2P_MIN_BLOCKS, max_blocks),
        min(max_blocks, triton.cdiv(chunks, _P2P_BLOCK_SIZE * _P2P_UNROLL)),
    )


@triton.jit(do_not_specialize=["local_rows", "num_rows", "SRC_ROW_CHUNKS"])
def _p2p_push_interleaved_q_to_cohort_kernel(
    src_ptr,
    buffer_ptrs,
    signal_pad_ptr,
    local_rows,
    num_rows,
    SRC_ROW_CHUNKS,
    SRC_HEAD_CHUNKS: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    REAL_HEADS: tl.constexpr,
    HEADS_PER_RANK: tl.constexpr,
    CHUNKS_PER_HEAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Directly pack interleaved Q rows and zero-pad warp cohorts into peer P2P buffers."""
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="relaxed")
    _sync_threads()

    pid = tl.program_id(axis=0).to(tl.int32)
    tid = _get_flat_tid().to(tl.int32)
    stride = tl.num_programs(axis=0) * (BLOCK_SIZE * 4)
    chunks_per_row = HEADS_PER_RANK * CHUNKS_PER_HEAD
    per_rank_chunks = local_rows * chunks_per_row
    src_u64 = src_ptr.to(tl.pointer_type(tl.uint64))
    buf_ptrs = buffer_ptrs.to(tl.pointer_type(tl.uint64))
    src_row_chunks_i64 = SRC_ROW_CHUNKS.to(tl.int64)

    for r_idx in range(WORLD_SIZE):
        dst_rank = (r_idx + RANK) % WORLD_SIZE
        peer_u64 = tl.load(buf_ptrs + dst_rank).to(tl.pointer_type(tl.uint64))
        is_self = dst_rank == RANK
        block_start = pid * (BLOCK_SIZE * 4)
        while block_start < per_rank_chunks:
            c0 = block_start + tid
            c1 = c0 + BLOCK_SIZE
            c2 = c0 + 2 * BLOCK_SIZE
            c3 = c0 + 3 * BLOCK_SIZE

            m0 = c0 < per_rank_chunks
            m1 = c1 < per_rank_chunks
            m2 = c2 < per_rank_chunks
            m3 = c3 < per_rank_chunks

            lr0 = c0 // chunks_per_row
            rem0 = c0 % chunks_per_row
            h0 = rem0 // CHUNKS_PER_HEAD
            k0 = rem0 % CHUNKS_PER_HEAD
            gr0 = lr0 * WORLD_SIZE + dst_rank

            lr1 = c1 // chunks_per_row
            rem1 = c1 % chunks_per_row
            h1 = rem1 // CHUNKS_PER_HEAD
            k1 = rem1 % CHUNKS_PER_HEAD
            gr1 = lr1 * WORLD_SIZE + dst_rank

            lr2 = c2 // chunks_per_row
            rem2 = c2 % chunks_per_row
            h2 = rem2 // CHUNKS_PER_HEAD
            k2 = rem2 % CHUNKS_PER_HEAD
            gr2 = lr2 * WORLD_SIZE + dst_rank

            lr3 = c3 // chunks_per_row
            rem3 = c3 % chunks_per_row
            h3 = rem3 // CHUNKS_PER_HEAD
            k3 = rem3 % CHUNKS_PER_HEAD
            gr3 = lr3 * WORLD_SIZE + dst_rank

            b0 = m0 & (gr0 < num_rows) & (h0 < REAL_HEADS)
            b1 = m1 & (gr1 < num_rows) & (h1 < REAL_HEADS)
            b2 = m2 & (gr2 < num_rows) & (h2 < REAL_HEADS)
            b3 = m3 & (gr3 < num_rows) & (h3 < REAL_HEADS)

            s0 = gr0.to(tl.int64) * src_row_chunks_i64 + h0 * SRC_HEAD_CHUNKS + k0
            s1 = gr1.to(tl.int64) * src_row_chunks_i64 + h1 * SRC_HEAD_CHUNKS + k1
            s2 = gr2.to(tl.int64) * src_row_chunks_i64 + h2 * SRC_HEAD_CHUNKS + k2
            s3 = gr3.to(tl.int64) * src_row_chunks_i64 + h3 * SRC_HEAD_CHUNKS + k3

            x0, y0, z0, w0 = _local_cached_ld_128(src_u64 + s0 * 2, b0)
            x1, y1, z1, w1 = _local_cached_ld_128(src_u64 + s1 * 2, b1)
            x2, y2, z2, w2 = _local_cached_ld_128(src_u64 + s2 * 2, b2)
            x3, y3, z3, w3 = _local_cached_ld_128(src_u64 + s3 * 2, b3)

            d0 = ((lr0 * WORLD_SIZE + RANK).to(tl.int64) * chunks_per_row) + rem0
            d1 = ((lr1 * WORLD_SIZE + RANK).to(tl.int64) * chunks_per_row) + rem1
            d2 = ((lr2 * WORLD_SIZE + RANK).to(tl.int64) * chunks_per_row) + rem2
            d3 = ((lr3 * WORLD_SIZE + RANK).to(tl.int64) * chunks_per_row) + rem3

            if is_self:
                _local_cached_st_128(peer_u64 + d0 * 2, x0, y0, z0, w0, m0)
                _local_cached_st_128(peer_u64 + d1 * 2, x1, y1, z1, w1, m1)
                _local_cached_st_128(peer_u64 + d2 * 2, x2, y2, z2, w2, m2)
                _local_cached_st_128(peer_u64 + d3 * 2, x3, y3, z3, w3, m3)
            else:
                _local_st_128(peer_u64 + d0 * 2, x0, y0, z0, w0, m0)
                _local_st_128(peer_u64 + d1 * 2, x1, y1, z1, w1, m1)
                _local_st_128(peer_u64 + d2 * 2, x2, y2, z2, w2, m2)
                _local_st_128(peer_u64 + d3 * 2, x3, y3, z3, w3, m3)
            block_start += stride

    _sync_threads()
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="acq_rel")


@triton.jit(do_not_specialize=["local_rows", "num_rows", "SRC_ROW_CHUNKS"])
def _p2p_push_cohort_out_to_interleaved_kernel(
    src_ptr,
    buffer_ptrs,
    signal_pad_ptr,
    local_rows,
    num_rows,
    SRC_ROW_CHUNKS,
    SRC_HEAD_CHUNKS: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    REAL_HEADS: tl.constexpr,
    HEADS_PER_RANK: tl.constexpr,
    CHUNKS_PER_HEAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Crop warp-padded local attention outputs and write directly to head owners."""
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="relaxed")
    _sync_threads()

    pid = tl.program_id(axis=0).to(tl.int32)
    tid = _get_flat_tid().to(tl.int32)
    stride = tl.num_programs(axis=0) * (BLOCK_SIZE * 4)
    real_row_chunks = REAL_HEADS * CHUNKS_PER_HEAD
    per_rank_chunks = local_rows * real_row_chunks
    src_u64 = src_ptr.to(tl.pointer_type(tl.uint64))
    buf_ptrs = buffer_ptrs.to(tl.pointer_type(tl.uint64))
    src_row_chunks_i64 = SRC_ROW_CHUNKS.to(tl.int64)

    for r_idx in range(WORLD_SIZE):
        dst_rank = (r_idx + RANK) % WORLD_SIZE
        peer_u64 = tl.load(buf_ptrs + dst_rank).to(tl.pointer_type(tl.uint64))
        is_self = dst_rank == RANK
        head_base = dst_rank * HEADS_PER_RANK
        block_start = pid * (BLOCK_SIZE * 4)
        while block_start < per_rank_chunks:
            c0 = block_start + tid
            c1 = c0 + BLOCK_SIZE
            c2 = c0 + 2 * BLOCK_SIZE
            c3 = c0 + 3 * BLOCK_SIZE

            lr0 = c0 // real_row_chunks
            rem0 = c0 % real_row_chunks
            h0 = rem0 // CHUNKS_PER_HEAD
            k0 = rem0 % CHUNKS_PER_HEAD
            gr0 = lr0 * WORLD_SIZE + RANK

            lr1 = c1 // real_row_chunks
            rem1 = c1 % real_row_chunks
            h1 = rem1 // CHUNKS_PER_HEAD
            k1 = rem1 % CHUNKS_PER_HEAD
            gr1 = lr1 * WORLD_SIZE + RANK

            lr2 = c2 // real_row_chunks
            rem2 = c2 % real_row_chunks
            h2 = rem2 // CHUNKS_PER_HEAD
            k2 = rem2 % CHUNKS_PER_HEAD
            gr2 = lr2 * WORLD_SIZE + RANK

            lr3 = c3 // real_row_chunks
            rem3 = c3 % real_row_chunks
            h3 = rem3 // CHUNKS_PER_HEAD
            k3 = rem3 % CHUNKS_PER_HEAD
            gr3 = lr3 * WORLD_SIZE + RANK

            m0 = (c0 < per_rank_chunks) & (gr0 < num_rows)
            m1 = (c1 < per_rank_chunks) & (gr1 < num_rows)
            m2 = (c2 < per_rank_chunks) & (gr2 < num_rows)
            m3 = (c3 < per_rank_chunks) & (gr3 < num_rows)

            s0 = (
                lr0.to(tl.int64) * src_row_chunks_i64
                + (head_base + h0) * SRC_HEAD_CHUNKS
                + k0
            )
            s1 = (
                lr1.to(tl.int64) * src_row_chunks_i64
                + (head_base + h1) * SRC_HEAD_CHUNKS
                + k1
            )
            s2 = (
                lr2.to(tl.int64) * src_row_chunks_i64
                + (head_base + h2) * SRC_HEAD_CHUNKS
                + k2
            )
            s3 = (
                lr3.to(tl.int64) * src_row_chunks_i64
                + (head_base + h3) * SRC_HEAD_CHUNKS
                + k3
            )

            x0, y0, z0, w0 = _local_cached_ld_128(src_u64 + s0 * 2, m0)
            x1, y1, z1, w1 = _local_cached_ld_128(src_u64 + s1 * 2, m1)
            x2, y2, z2, w2 = _local_cached_ld_128(src_u64 + s2 * 2, m2)
            x3, y3, z3, w3 = _local_cached_ld_128(src_u64 + s3 * 2, m3)

            d0 = gr0.to(tl.int64) * real_row_chunks + rem0
            d1 = gr1.to(tl.int64) * real_row_chunks + rem1
            d2 = gr2.to(tl.int64) * real_row_chunks + rem2
            d3 = gr3.to(tl.int64) * real_row_chunks + rem3

            if is_self:
                _local_cached_st_128(peer_u64 + d0 * 2, x0, y0, z0, w0, m0)
                _local_cached_st_128(peer_u64 + d1 * 2, x1, y1, z1, w1, m1)
                _local_cached_st_128(peer_u64 + d2 * 2, x2, y2, z2, w2, m2)
                _local_cached_st_128(peer_u64 + d3 * 2, x3, y3, z3, w3, m3)
            else:
                _local_st_128(peer_u64 + d0 * 2, x0, y0, z0, w0, m0)
                _local_st_128(peer_u64 + d1 * 2, x1, y1, z1, w1, m1)
                _local_st_128(peer_u64 + d2 * 2, x2, y2, z2, w2, m2)
                _local_st_128(peer_u64 + d3 * 2, x3, y3, z3, w3, m3)
            block_start += stride

    _sync_threads()
    _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="acq_rel")


def p2p_push_interleaved_q_to_cohort(
    q: torch.Tensor,
    buffer_ptrs_dev: int,
    signal_pad_ptrs_dev: int,
    rank: int,
    world_size: int,
    local_rows: int,
    real_heads: int,
    heads_per_rank: int,
    max_blocks: int = _P2P_MAX_BLOCKS,
) -> None:
    """Push interleaved query rows directly into peers' warp-cohort P2P buffers."""
    assert _is_chunk16_aligned_bf16(q)
    num_rows, q_heads, dim = q.shape
    assert q_heads == real_heads and dim % 8 == 0
    chunks_per_head = dim // 8
    per_rank_chunks = local_rows * heads_per_rank * chunks_per_head
    grid = (_num_p2p_blocks(per_rank_chunks, max_blocks),)
    _p2p_push_interleaved_q_to_cohort_kernel[grid](
        src_ptr=q,
        buffer_ptrs=buffer_ptrs_dev,
        signal_pad_ptr=signal_pad_ptrs_dev,
        local_rows=local_rows,
        num_rows=num_rows,
        SRC_ROW_CHUNKS=q.stride(0) // 8,
        SRC_HEAD_CHUNKS=q.stride(1) // 8,
        RANK=rank,
        WORLD_SIZE=world_size,
        REAL_HEADS=real_heads,
        HEADS_PER_RANK=heads_per_rank,
        CHUNKS_PER_HEAD=chunks_per_head,
        BLOCK_SIZE=_P2P_BLOCK_SIZE,
        num_warps=_P2P_BLOCK_SIZE // 32,
    )


def p2p_push_cohort_out_to_interleaved(
    local_out: torch.Tensor,
    buffer_ptrs_dev: int,
    signal_pad_ptrs_dev: int,
    rank: int,
    world_size: int,
    local_rows: int,
    num_rows: int,
    real_heads: int,
    heads_per_rank: int,
    max_blocks: int = _P2P_MAX_BLOCKS,
) -> None:
    """Crop padded cohort attention outputs and write directly to head owners."""
    if not _is_chunk16_aligned_bf16(local_out):
        local_out = local_out.contiguous()
    assert _is_chunk16_aligned_bf16(local_out)
    value_dim = local_out.shape[-1]
    assert local_out.shape == (local_rows, world_size * heads_per_rank, value_dim)
    chunks_per_head = value_dim // 8
    per_rank_chunks = local_rows * real_heads * chunks_per_head
    grid = (_num_p2p_blocks(per_rank_chunks, max_blocks),)
    _p2p_push_cohort_out_to_interleaved_kernel[grid](
        src_ptr=local_out,
        buffer_ptrs=buffer_ptrs_dev,
        signal_pad_ptr=signal_pad_ptrs_dev,
        local_rows=local_rows,
        num_rows=num_rows,
        SRC_ROW_CHUNKS=local_out.stride(0) // 8,
        SRC_HEAD_CHUNKS=local_out.stride(1) // 8,
        RANK=rank,
        WORLD_SIZE=world_size,
        REAL_HEADS=real_heads,
        HEADS_PER_RANK=heads_per_rank,
        CHUNKS_PER_HEAD=chunks_per_head,
        BLOCK_SIZE=_P2P_BLOCK_SIZE,
        num_warps=_P2P_BLOCK_SIZE // 32,
    )
