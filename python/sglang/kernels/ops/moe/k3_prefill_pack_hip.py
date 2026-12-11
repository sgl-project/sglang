"""Fused Triton pack / unpack kernels for Kimi-K3 gfx950 row-sharded MoE prefill.

Replaces the per-layer chain of PyTorch casts, cats, splits, and .contiguous()
copies around the routed-input all-gather in ``KimiK3MoEHip.shard_front`` with
one pack launch before the all-gather and one unpack launch (1-chunk or
2-chunk rank-major split for pipelined A8W4 + latent reduce-scatter overlap)
after it.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_mxfp8_topk_kernel(
    a_ptr,
    s_ptr,
    ids_ptr,
    w_ptr,
    out_u8_ptr,
    out_i32_ptr,
    out_f32_ptr,
    a_stride,
    s_stride,
    ids_stride,
    w_stride,
    out_u8_stride,
    out_i32_stride,
    out_f32_stride,
    H_LAT: tl.constexpr,
    H_SCALE: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    r = tl.program_id(0)
    out_row_u8 = out_u8_ptr + r * out_u8_stride
    a_row = a_ptr + r * a_stride
    for off in tl.static_range(0, H_LAT, BLOCK_A):
        cols = off + tl.arange(0, BLOCK_A)
        mask = cols < H_LAT
        val = tl.load(a_row + cols, mask=mask)
        tl.store(out_row_u8 + cols, val, mask=mask)

    s_cols = tl.arange(0, BLOCK_S)
    s_mask = s_cols < H_SCALE
    s_val = tl.load(s_ptr + r * s_stride + s_cols, mask=s_mask)
    tl.store(out_row_u8 + H_LAT + s_cols, s_val, mask=s_mask)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOP_K
    ids_off = (H_LAT + H_SCALE) // 4
    w_off = ids_off + TOP_K
    ids_val = tl.load(ids_ptr + r * ids_stride + k_cols, mask=k_mask).to(tl.int32)
    w_val = tl.load(w_ptr + r * w_stride + k_cols, mask=k_mask).to(tl.float32)
    tl.store(out_i32_ptr + r * out_i32_stride + ids_off + k_cols, ids_val, mask=k_mask)
    tl.store(out_f32_ptr + r * out_f32_stride + w_off + k_cols, w_val, mask=k_mask)


@triton.jit
def _unpack_mxfp8_topk_1chunk_kernel(
    in_u8_ptr,
    in_i32_ptr,
    in_f32_ptr,
    a_ptr,
    s_ptr,
    ids_ptr,
    w_ptr,
    in_u8_stride,
    in_i32_stride,
    in_f32_stride,
    H_LAT: tl.constexpr,
    H_SCALE: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    r = tl.program_id(0)
    in_row_u8 = in_u8_ptr + r * in_u8_stride
    a_row = a_ptr + r * H_LAT
    for off in tl.static_range(0, H_LAT, BLOCK_A):
        cols = off + tl.arange(0, BLOCK_A)
        mask = cols < H_LAT
        val = tl.load(in_row_u8 + cols, mask=mask)
        tl.store(a_row + cols, val, mask=mask)

    s_cols = tl.arange(0, BLOCK_S)
    s_mask = s_cols < H_SCALE
    s_val = tl.load(in_row_u8 + H_LAT + s_cols, mask=s_mask)
    tl.store(s_ptr + r * H_SCALE + s_cols, s_val, mask=s_mask)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOP_K
    ids_off = (H_LAT + H_SCALE) // 4
    w_off = ids_off + TOP_K
    ids_val = tl.load(in_i32_ptr + r * in_i32_stride + ids_off + k_cols, mask=k_mask)
    w_val = tl.load(in_f32_ptr + r * in_f32_stride + w_off + k_cols, mask=k_mask)
    tl.store(ids_ptr + r * TOP_K + k_cols, ids_val, mask=k_mask)
    tl.store(w_ptr + r * TOP_K + k_cols, w_val, mask=k_mask)


@triton.jit
def _unpack_mxfp8_topk_2chunk_kernel(
    in_u8_ptr,
    in_i32_ptr,
    in_f32_ptr,
    a_a_ptr,
    s_a_ptr,
    ids_a_ptr,
    w_a_ptr,
    a_b_ptr,
    s_b_ptr,
    ids_b_ptr,
    w_b_ptr,
    in_u8_stride,
    in_i32_stride,
    in_f32_stride,
    num_tokens,
    rows,
    rows_a,
    rows_b,
    H_LAT: tl.constexpr,
    H_SCALE: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    g = tl.program_id(0)
    rank = g // rows
    j = g % rows
    is_valid = g < num_tokens
    in_row_u8 = in_u8_ptr + g * in_u8_stride

    if j < rows_a:
        dst = rank * rows_a + j
        a_dst = a_a_ptr + dst * H_LAT
        s_dst = s_a_ptr + dst * H_SCALE
        ids_dst = ids_a_ptr + dst * TOP_K
        w_dst = w_a_ptr + dst * TOP_K
    else:
        dst = rank * rows_b + (j - rows_a)
        a_dst = a_b_ptr + dst * H_LAT
        s_dst = s_b_ptr + dst * H_SCALE
        ids_dst = ids_b_ptr + dst * TOP_K
        w_dst = w_b_ptr + dst * TOP_K

    for off in tl.static_range(0, H_LAT, BLOCK_A):
        cols = off + tl.arange(0, BLOCK_A)
        mask = cols < H_LAT
        val = tl.load(in_row_u8 + cols, mask=mask & is_valid, other=0)
        tl.store(a_dst + cols, val, mask=mask)

    s_cols = tl.arange(0, BLOCK_S)
    s_mask = s_cols < H_SCALE
    s_val = tl.load(in_row_u8 + H_LAT + s_cols, mask=s_mask & is_valid, other=0)
    tl.store(s_dst + s_cols, s_val, mask=s_mask)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOP_K
    ids_off = (H_LAT + H_SCALE) // 4
    w_off = ids_off + TOP_K
    ids_val = tl.load(
        in_i32_ptr + g * in_i32_stride + ids_off + k_cols,
        mask=k_mask & is_valid,
        other=0,
    )
    w_val = tl.load(
        in_f32_ptr + g * in_f32_stride + w_off + k_cols,
        mask=k_mask & is_valid,
        other=0.0,
    )
    tl.store(ids_dst + k_cols, ids_val, mask=k_mask)
    tl.store(w_dst + k_cols, w_val, mask=k_mask)


def pack_mxfp8_topk(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Pack [rows, H_lat] uint8, [rows, H_scale] uint8, [rows, K] int32/int64,
    and [rows, K] fp32/bf16 into one 16-byte-aligned uint8 buffer for all-gather."""
    rows, h_lat = a.shape
    h_scale = a_scale.shape[1]
    top_k = topk_ids.shape[1]
    assert (h_lat + h_scale) % 4 == 0
    raw_bytes = h_lat + h_scale + 8 * top_k
    width = ((raw_bytes + 15) // 16) * 16
    packed = torch.empty((rows, width), dtype=torch.uint8, device=a.device)
    packed_i32 = packed.view(torch.int32)
    packed_f32 = packed.view(torch.float32)
    _pack_mxfp8_topk_kernel[(rows,)](
        a,
        a_scale,
        topk_ids,
        topk_weights,
        packed,
        packed_i32,
        packed_f32,
        a.stride(0),
        a_scale.stride(0),
        topk_ids.stride(0),
        topk_weights.stride(0),
        packed.stride(0),
        packed_i32.stride(0),
        packed_f32.stride(0),
        H_LAT=h_lat,
        H_SCALE=h_scale,
        TOP_K=top_k,
        BLOCK_A=1024,
        BLOCK_S=triton.next_power_of_2(h_scale),
        BLOCK_K=triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return packed


def unpack_mxfp8_topk_1chunk(
    packed_all: torch.Tensor,
    num_tokens: int,
    h_lat: int,
    h_scale: int,
    top_k: int,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Unpack the first ``num_tokens`` rows of ``packed_all`` into contiguous
    ((a, a_scale), topk_ids, topk_weights) in one launch."""
    dev = packed_all.device
    a_out = torch.empty((num_tokens, h_lat), dtype=torch.uint8, device=dev)
    s_out = torch.empty((num_tokens, h_scale), dtype=torch.uint8, device=dev)
    ids_out = torch.empty((num_tokens, top_k), dtype=torch.int32, device=dev)
    w_out = torch.empty((num_tokens, top_k), dtype=torch.float32, device=dev)
    in_i32 = packed_all.view(torch.int32)
    in_f32 = packed_all.view(torch.float32)
    _unpack_mxfp8_topk_1chunk_kernel[(num_tokens,)](
        packed_all,
        in_i32,
        in_f32,
        a_out,
        s_out,
        ids_out,
        w_out,
        packed_all.stride(0),
        in_i32.stride(0),
        in_f32.stride(0),
        H_LAT=h_lat,
        H_SCALE=h_scale,
        TOP_K=top_k,
        BLOCK_A=1024,
        BLOCK_S=triton.next_power_of_2(h_scale),
        BLOCK_K=triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return (a_out, s_out), ids_out, w_out


def unpack_mxfp8_topk_2chunk(
    packed_all: torch.Tensor,
    num_tokens: int,
    tp_size: int,
    rows: int,
    h_lat: int,
    h_scale: int,
    top_k: int,
) -> tuple[
    tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor],
    tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor],
    int,
    int,
]:
    """Unpack ``packed_all`` ([tp_size * rows, W]) into two rank-major chunks A
    (first ``rows_a`` rows of every rank) and B (last ``rows_b`` rows of every
    rank) in one launch, zeroing weights on pad rows >= ``num_tokens``."""
    dev = packed_all.device
    rows_a = rows // 2
    rows_b = rows - rows_a
    n_a = tp_size * rows_a
    n_b = tp_size * rows_b
    a_a = torch.empty((n_a, h_lat), dtype=torch.uint8, device=dev)
    s_a = torch.empty((n_a, h_scale), dtype=torch.uint8, device=dev)
    ids_a = torch.empty((n_a, top_k), dtype=torch.int32, device=dev)
    w_a = torch.empty((n_a, top_k), dtype=torch.float32, device=dev)
    a_b = torch.empty((n_b, h_lat), dtype=torch.uint8, device=dev)
    s_b = torch.empty((n_b, h_scale), dtype=torch.uint8, device=dev)
    ids_b = torch.empty((n_b, top_k), dtype=torch.int32, device=dev)
    w_b = torch.empty((n_b, top_k), dtype=torch.float32, device=dev)
    in_i32 = packed_all.view(torch.int32)
    in_f32 = packed_all.view(torch.float32)
    _unpack_mxfp8_topk_2chunk_kernel[(tp_size * rows,)](
        packed_all,
        in_i32,
        in_f32,
        a_a,
        s_a,
        ids_a,
        w_a,
        a_b,
        s_b,
        ids_b,
        w_b,
        packed_all.stride(0),
        in_i32.stride(0),
        in_f32.stride(0),
        num_tokens,
        rows,
        rows_a,
        rows_b,
        H_LAT=h_lat,
        H_SCALE=h_scale,
        TOP_K=top_k,
        BLOCK_A=1024,
        BLOCK_S=triton.next_power_of_2(h_scale),
        BLOCK_K=triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return ((a_a, s_a), ids_a, w_a), ((a_b, s_b), ids_b, w_b), rows_a, rows_b
