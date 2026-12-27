"""Padding-preserving logical-to-physical HiSparse slot translation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _translate_padded_hisparse_locations(
    mapping,
    locations,
    output,
    count,
    stride,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    loc = tl.load(locations + offset * stride, offset < count, other=-1)
    physical = tl.load(
        mapping + tl.maximum(loc, 0), (offset < count) & (loc >= 0), other=0
    )
    tl.store(output + offset, tl.where(loc >= 0, physical, loc), offset < count)


def translate_padded_hisparse_locations(
    mapping: torch.Tensor, locations: torch.Tensor
) -> torch.Tensor:
    """Translate logical token locations into physical GPU cache rows.

    Tensor layout (all tensors are 1D):
      mapping: contiguous [num_mapping_entries].
        mapping[logical_slot] = physical GPU cache row for that logical slot.
      locations: possibly strided [num_tokens].
        locations[i] = logical slot for token i; negative values mean padding.
      output: contiguous [num_tokens].
        output[i] = mapping[locations[i]] for a nonnegative location;
        otherwise output[i] = locations[i], preserving the padding value.

    There is no layer axis: each layer uses the row numbers in its own KV buffer.
    For example, mapping[17] = 3 and mapping[18] = 5 translate locations
    [17, 18, -1] into [3, 5, -1]. Nonnegative locations must index within mapping.

    Inputs are int32/int64 tensors on the same device and remain unchanged.
    Output uses that device and the promoted integer dtype of both inputs.
    """
    assert mapping.ndim == locations.ndim == 1 and mapping.is_contiguous()
    assert mapping.device == locations.device
    assert mapping.dtype in (torch.int32, torch.int64)
    assert locations.dtype in (torch.int32, torch.int64)
    output = torch.empty(
        locations.shape,
        device=locations.device,
        dtype=torch.promote_types(mapping.dtype, locations.dtype),
    )
    if locations.numel():
        _translate_padded_hisparse_locations[(triton.cdiv(locations.numel(), 128),)](
            mapping, locations, output, locations.numel(), locations.stride(0), 128
        )
    return output


@triton.jit
def _gather_stridekv_reuse_locs_kernel(
    cached_ptr,
    req_pool_indices_ptr,
    out_ptr,
    num_real_reqs_ptr,
    cached_stride_0,
    out_stride_0,
    width,
    BLOCK_W: tl.constexpr,
):
    bid = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < width
    out_ptrs = out_ptr + bid * out_stride_0 + cols
    real = tl.load(num_real_reqs_ptr)
    if bid >= real:
        tl.store(out_ptrs, -1, mask=col_mask)
        return
    rid = tl.load(req_pool_indices_ptr + bid).to(tl.int64)
    vals = tl.load(cached_ptr + rid * cached_stride_0 + cols, mask=col_mask, other=-1)
    tl.store(out_ptrs, vals, mask=col_mask)


def gather_stridekv_reuse_locs(
    cached_table: torch.Tensor,
    req_pool_indices: torch.Tensor,
    out_table: torch.Tensor,
    num_real_reqs: torch.Tensor,
) -> torch.Tensor:
    """Gather rid-indexed StrideKV cached device slots or block IDs into batch rows.

    Padded rows (`bid >= num_real_reqs[0]`) are filled with `-1`, making this
    kernel safe inside CUDA graphs.
    """
    assert cached_table.ndim == 2 and out_table.ndim == 2
    assert req_pool_indices.ndim == 1
    assert cached_table.dtype == torch.int32 and out_table.dtype == torch.int32
    assert cached_table.stride(1) == 1 and out_table.stride(1) == 1
    bs = req_pool_indices.shape[0]
    width = out_table.shape[1]
    assert out_table.shape[0] == bs and cached_table.shape[1] >= width
    if bs > 0 and width > 0:
        block_w = 256
        grid = (bs, triton.cdiv(width, block_w))
        _gather_stridekv_reuse_locs_kernel[grid](
            cached_table,
            req_pool_indices,
            out_table,
            num_real_reqs,
            cached_table.stride(0),
            out_table.stride(0),
            width,
            BLOCK_W=block_w,
        )
    return out_table


@triton.jit
def _update_stridekv_mla_tail_slots_kernel(
    cached_locs_ptr,
    req_pool_indices_ptr,
    retrieve_row_mask_ptr,
    stride_window_offset_ptr,
    write_phys_locs_ptr,
    loc_stride_l,
    loc_stride_r,
    loc_width,
    base_top_k,
):
    layer_idx = tl.program_id(0)
    bid = tl.program_id(1)
    if tl.load(retrieve_row_mask_ptr + bid) != 0:
        return
    w = tl.load(stride_window_offset_ptr + bid).to(tl.int32)
    if w <= 0:
        return
    col = base_top_k + w - 1
    if col >= loc_width:
        return
    rid = tl.load(req_pool_indices_ptr + bid).to(tl.int64)
    phys_loc = tl.load(write_phys_locs_ptr + bid).to(tl.int32)
    tl.store(
        cached_locs_ptr + layer_idx * loc_stride_l + rid * loc_stride_r + col,
        phys_loc,
    )


@triton.jit
def _update_stridekv_mha_tail_slots_kernel(
    cached_locs_ptr,
    cached_blks_ptr,
    req_pool_indices_ptr,
    retrieve_row_mask_ptr,
    seq_lens_ptr,
    write_phys_locs_ptr,
    loc_stride_l,
    loc_stride_r,
    loc_width,
    blk_stride_l,
    blk_stride_r,
    num_topk_blocks,
    sparse_block_size,
    BLOCK_T: tl.constexpr,
):
    layer_idx = tl.program_id(0)
    bid = tl.program_id(1)
    if tl.load(retrieve_row_mask_ptr + bid) != 0:
        return
    seq_len = tl.load(seq_lens_ptr + bid).to(tl.int32)
    if seq_len <= 0:
        return
    rid = tl.load(req_pool_indices_ptr + bid).to(tl.int64)
    last_tok = seq_len - 1
    last_blk = last_tok // sparse_block_size
    intra_off = last_tok % sparse_block_size
    phys_loc = tl.load(write_phys_locs_ptr + bid).to(tl.int32)
    off_t = tl.arange(0, BLOCK_T)
    t_mask = off_t < num_topk_blocks
    blks = tl.load(
        cached_blks_ptr + layer_idx * blk_stride_l + rid * blk_stride_r + off_t,
        mask=t_mask,
        other=-1,
    )
    match = t_mask & (blks == last_blk)
    dst_cols = off_t * sparse_block_size + intra_off
    tl.store(
        cached_locs_ptr + layer_idx * loc_stride_l + rid * loc_stride_r + dst_cols,
        phys_loc,
        mask=match & (dst_cols < loc_width),
    )


def update_stridekv_reuse_tail_slots(
    req_cached_device_locs: torch.Tensor,
    req_pool_indices: torch.Tensor,
    retrieve_row_mask: torch.Tensor,
    write_phys_locs: torch.Tensor,
    *,
    stride_window_offset: torch.Tensor | None = None,
    base_top_k: int = 0,
    seq_lens: torch.Tensor | None = None,
    req_cached_topk_blocks: torch.Tensor | None = None,
    sparse_block_size: int = 0,
) -> None:
    """Append newly generated physical KV slots for warm StrideKV reuse rows.

    Updates all sparse layers in a single launch on the current (forward) stream:
    - Token-granular MLA mode: writes `write_phys_locs[b]` into tail column
      `base_top_k + stride_window_offset[b] - 1`.
    - Block-granular MHA mode (MiniMax-M3): locates the cached block matching
      `(seq_lens[b] - 1) // sparse_block_size` and writes `write_phys_locs[b]`
      at its intra-block offset `(seq_lens[b] - 1) % sparse_block_size`.
    """
    num_layers = req_cached_device_locs.shape[0]
    raw_bs = req_pool_indices.shape[0]
    if num_layers == 0 or raw_bs == 0:
        return
    if req_cached_topk_blocks is not None:
        assert seq_lens is not None and sparse_block_size > 0
        num_topk_blocks = req_cached_topk_blocks.shape[2]
        if num_topk_blocks == 0:
            return
        block_t = max(1, triton.next_power_of_2(num_topk_blocks))
        _update_stridekv_mha_tail_slots_kernel[(num_layers, raw_bs)](
            req_cached_device_locs,
            req_cached_topk_blocks,
            req_pool_indices,
            retrieve_row_mask,
            seq_lens,
            write_phys_locs,
            req_cached_device_locs.stride(0),
            req_cached_device_locs.stride(1),
            req_cached_device_locs.shape[2],
            req_cached_topk_blocks.stride(0),
            req_cached_topk_blocks.stride(1),
            num_topk_blocks,
            sparse_block_size,
            BLOCK_T=block_t,
        )
    else:
        assert stride_window_offset is not None
        _update_stridekv_mla_tail_slots_kernel[(num_layers, raw_bs)](
            req_cached_device_locs,
            req_pool_indices,
            retrieve_row_mask,
            stride_window_offset,
            write_phys_locs,
            req_cached_device_locs.stride(0),
            req_cached_device_locs.stride(1),
            req_cached_device_locs.shape[2],
            base_top_k,
        )
