"""
Fused Triton kernel for Mamba state scatter operations.

This kernel replaces the expensive advanced indexing operations in
`update_mamba_state_after_mtp_verify` with a single fused gather-scatter kernel,
avoiding multiple `index_elementwise_kernel` launches.
"""

import functools

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.memory.ptr_table import make_ptr_table
from sglang.srt.utils import is_gfx1250_supported
from sglang.srt.utils.device import get_device_core_count


def _require_entry_contiguous(
    tensor: torch.Tensor, entry_start_dim: int, fn_name: str, name: str = "dst"
) -> None:
    """Layout contract: the kernels index through the real outer strides
    (int64) plus a FLAT element offset within one entry — outer strides may be
    arbitrary (envelope-strided unified pool views), but the trailing entry
    dims must be contiguous.
    """
    expected = 1
    for i in range(tensor.ndim - 1, entry_start_dim - 1, -1):
        if tensor.shape[i] != 1 and tensor.stride(i) != expected:
            raise ValueError(
                f"{fn_name}: {name} entry dims (dims {entry_start_dim}.."
                f"{tensor.ndim - 1}) must be contiguous; got "
                f"shape={tuple(tensor.shape)} strides={tuple(tensor.stride())}"
            )
        expected *= tensor.shape[i]


@triton.jit
def _copy_track_chunk(
    ptr,
    src_off,
    dst_off,
    start,
    numel: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for off in tl.static_range(0, CHUNK, BLOCK):
        offsets = start + off + tl.arange(0, BLOCK)
        mask = offsets < numel
        data = tl.load(ptr + src_off + offsets, mask=mask)
        tl.store(ptr + dst_off + offsets, data, mask=mask)


@triton.jit(do_not_specialize=["batch_size", "num_layers"])
def track_mamba_state_if_needed_kernel(
    conv_states_ptr,
    ssm_states_ptr,
    cache_indices_ptr,
    mamba_track_mask_ptr,
    mamba_track_indices_ptr,
    conv_layer_stride,
    conv_row_stride,
    ssm_layer_stride,
    ssm_row_stride,
    batch_size,
    num_layers,
    conv_state_numel_per_row: tl.constexpr,
    ssm_state_numel_per_row: tl.constexpr,
    CONV_CHUNK: tl.constexpr,
    SSM_CHUNK: tl.constexpr,
    NUM_CONV_CHUNKS: tl.constexpr,
    NUM_SSM_CHUNKS: tl.constexpr,
    BS_POW2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    check_freed_slots: tl.constexpr,  # only the shared/unified KV pool emits -1
):
    """
    For each batch row with mamba_track_mask set, copy its conv and ssm state
    rows from cache_indices[i] to mamba_track_indices[i], in every layer.

    Persistent grid: every program reads the whole mask, so the tracked rows
    are compacted in-kernel and only their (row, layer, chunk) work items are
    spread over the grid. A step with no tracked row reads one mask vector per
    program and exits; one tracked row runs at HBM bandwidth on all SMs.
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    rows = tl.arange(0, BS_POW2)
    track = tl.load(mamba_track_mask_ptr + rows, mask=rows < batch_size, other=0).to(
        tl.int32
    )
    num_tracked = tl.sum(track, axis=0)
    track_rank = tl.cumsum(track, axis=0)

    CHUNKS: tl.constexpr = NUM_CONV_CHUNKS + NUM_SSM_CHUNKS
    items_per_row = CHUNKS * num_layers
    for item in range(pid, num_tracked * items_per_row, num_programs):
        rank = item // items_per_row
        rem = item - rank * items_per_row
        layer_idx = (rem // CHUNKS).to(tl.int64)
        chunk = rem % CHUNKS
        batch_idx = tl.sum(
            tl.where((track_rank == rank + 1) & (track != 0), rows, 0), axis=0
        )
        # int64 before the row stride multiply: the page-granularity envelope
        # layout makes the row stride large enough for int32 to overflow.
        src_idx = tl.load(cache_indices_ptr + batch_idx).to(tl.int64)
        dst_idx = tl.load(mamba_track_indices_ptr + batch_idx).to(tl.int64)
        # Skip freed slots (-1): `state_ptr + (-1)*stride` would fault.
        if (not check_freed_slots) or ((src_idx >= 0) & (dst_idx >= 0)):
            if chunk < NUM_CONV_CHUNKS:
                _copy_track_chunk(
                    conv_states_ptr + layer_idx * conv_layer_stride,
                    src_idx * conv_row_stride,
                    dst_idx * conv_row_stride,
                    chunk * CONV_CHUNK,
                    conv_state_numel_per_row,
                    CONV_CHUNK,
                    BLOCK_SIZE,
                )
            else:
                _copy_track_chunk(
                    ssm_states_ptr + layer_idx * ssm_layer_stride,
                    src_idx * ssm_row_stride,
                    dst_idx * ssm_row_stride,
                    (chunk - NUM_CONV_CHUNKS) * SSM_CHUNK,
                    ssm_state_numel_per_row,
                    SSM_CHUNK,
                    BLOCK_SIZE,
                )


_TRACK_BLOCK_SIZE = 8192
_TRACK_CHUNK_BYTES = 32768
_TRACK_PROGRAMS_PER_SM = 4


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return get_device_core_count(device_index) or 132


def _launch_track_mamba_states(
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    mamba_track_mask: torch.Tensor,
    mamba_track_indices: torch.Tensor,
    batch_size: int,
    num_layers: int,
    conv_strides: tuple,
    ssm_strides: tuple,
    conv_state_numel_per_row: int,
    ssm_state_numel_per_row: int,
    check_freed_slots: bool,
):
    if batch_size == 0:
        return
    conv_chunk = max(
        _TRACK_BLOCK_SIZE, _TRACK_CHUNK_BYTES // conv_states.element_size()
    )
    ssm_chunk = max(_TRACK_BLOCK_SIZE, _TRACK_CHUNK_BYTES // ssm_states.element_size())
    num_conv_chunks = triton.cdiv(conv_state_numel_per_row, conv_chunk)
    num_ssm_chunks = triton.cdiv(ssm_state_numel_per_row, ssm_chunk)
    max_items = batch_size * num_layers * (num_conv_chunks + num_ssm_chunks)
    device_index = conv_states.device.index or 0
    grid = (min(max_items, _TRACK_PROGRAMS_PER_SM * _num_sms(device_index)),)
    track_mamba_state_if_needed_kernel[grid](
        conv_states,
        ssm_states,
        cache_indices,
        mamba_track_mask,
        mamba_track_indices,
        *conv_strides,
        *ssm_strides,
        batch_size,
        num_layers,
        conv_state_numel_per_row,
        ssm_state_numel_per_row,
        conv_chunk,
        ssm_chunk,
        num_conv_chunks,
        num_ssm_chunks,
        max(16, triton.next_power_of_2(batch_size)),
        _TRACK_BLOCK_SIZE,
        check_freed_slots,
        num_warps=8,
    )


def track_mamba_states_if_needed(
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    mamba_track_mask: torch.Tensor,
    mamba_track_indices: torch.Tensor,
    batch_size: int,
    check_freed_slots: bool = False,
):
    """
    Track mamba states using Triton kernel for better performance.

    Args:
        conv_states: Convolution states tensor [pool_size, ...]
        ssm_states: SSM states tensor [pool_size, ...]
        cache_indices: Source indices for each batch element [batch_size]
        mamba_track_mask: Boolean mask indicating which elements to track [batch_size]
        mamba_track_indices: Indices to track for each batch element [batch_size]
        batch_size: Number of batch elements
    """
    _launch_track_mamba_states(
        conv_states,
        ssm_states,
        cache_indices,
        mamba_track_mask,
        mamba_track_indices,
        batch_size,
        1,
        (0, conv_states.stride(0)),
        (0, ssm_states.stride(0)),
        conv_states[0].numel(),
        ssm_states[0].numel(),
        check_freed_slots,
    )


def track_ssm_states_all_layers(
    ssm_states_pool: torch.Tensor,
    cache_indices: torch.Tensor,
    mamba_track_mask: torch.Tensor,
    mamba_track_indices: torch.Tensor,
    batch_size: int,
    check_freed_slots: bool = False,
):
    """`track_mamba_states_all_layers` for the SSM pool only.

    Zero conv numel per row gives the kernel no conv chunks, so only SSM work
    items run. `ssm_states_pool` also stands in for the unused conv pointer.
    """
    _launch_track_mamba_states(
        ssm_states_pool,
        ssm_states_pool,
        cache_indices,
        mamba_track_mask,
        mamba_track_indices,
        batch_size,
        ssm_states_pool.shape[0],
        (0, 0),
        (ssm_states_pool.stride(0), ssm_states_pool.stride(1)),
        0,
        ssm_states_pool[0, 0].numel(),
        check_freed_slots,
    )


@triton.jit
def _fused_mamba_state_scatter_with_mask_kernel(
    src_ptr,
    dst_ptr,
    # Raw index arrays (before index_select)
    dst_indices_raw_ptr,  # [total_requests] - state_indices_tensor
    step_indices_raw_ptr,  # [total_requests] - last_correct_step_indices or mamba_steps_to_track
    src_indices_raw_ptr,  # [total_requests] - verify scratch row for each request
    elem_per_entry: tl.constexpr,
    src_layer_stride,
    src_req_stride,
    src_step_stride,
    dst_layer_stride,
    dst_req_stride,
    src_req_size,
    src_step_size,
    dst_req_size,
    BLOCK_SIZE: tl.constexpr,
    SRC_IS_ROW: tl.constexpr = False,
):
    """
    Fused gather-scatter kernel with built-in masking.

    This kernel fuses the index_select operations by:
    1. Iterating over all requests (pid_req from 0 to total_requests-1)
    2. Checking if step_indices_raw[pid_req] >= 0 (valid mask)
    3. If valid, performing the scatter:
       dst[l, dst_indices_raw[pid_req], :] = src[l, pid_req, step_indices_raw[pid_req], :]

    Grid: (total_requests, num_layers, ceil(elem_per_entry / BLOCK_SIZE))
    """
    pid_req = tl.program_id(0)
    pid_layer = tl.program_id(1).to(tl.int64)
    pid_block = tl.program_id(2).to(tl.int64)

    # Load step index to check validity (step >= 0 means valid)
    step_idx = tl.load(step_indices_raw_ptr + pid_req).to(tl.int64)

    # Early exit if this request is not valid (step < 0)
    if step_idx < 0:
        return

    # Load destination index
    dst_idx = tl.load(dst_indices_raw_ptr + pid_req).to(tl.int64)

    if SRC_IS_ROW:
        src_idx = pid_req.to(tl.int64)
    else:
        src_idx = tl.load(src_indices_raw_ptr + pid_req).to(tl.int64)

    # Separate bounds checks also lower safely on the HGGC Triton backend.
    if dst_idx < 0 or dst_idx >= dst_req_size:
        return
    if src_idx < 0 or src_idx >= src_req_size:
        return
    if step_idx >= src_step_size:
        return

    # Compute base offsets
    src_offset = (
        pid_layer * src_layer_stride
        + src_idx * src_req_stride
        + step_idx * src_step_stride
    )
    dst_offset = pid_layer * dst_layer_stride + dst_idx * dst_req_stride

    # Compute element range for this block
    start = pid_block * BLOCK_SIZE
    offsets = start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < elem_per_entry

    # Load from source and store to destination
    data = tl.load(src_ptr + src_offset + offsets, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_offset + offsets, data, mask=mask)


def _state_copy_tile(elem_per_entry: int) -> tuple[int, dict]:
    """Elements a program copies, and its launch options."""
    if not is_gfx1250_supported():
        return 1024, {}
    # Millions of elements an entry: small tiles are bound by the rate at which programs
    # start, those of the skipped rows included.
    return min(16384, triton.next_power_of_2(elem_per_entry)), {"num_warps": 2}


def _is_raw_index(indices: torch.Tensor | None) -> bool:
    return indices is None or (
        indices.ndim == 1
        and indices.is_contiguous()
        and indices.dtype in (torch.int32, torch.int64)
    )


def _prepare_src_rows(src: torch.Tensor | None, steps: torch.Tensor) -> torch.Tensor:
    if src is None:
        src = torch.arange(steps.shape[0], dtype=torch.int32, device=steps.device)
    if src.ndim != 1 or src.shape != steps.shape:
        raise ValueError(
            f"source indices length mismatch: {src.shape=} vs {steps.shape=}"
        )
    return src.to(torch.int32).contiguous()


def _conv_dst_entry_contiguous(dst: torch.Tensor) -> bool:
    expected = 1
    for axis in range(dst.ndim - 1, 1, -1):
        if dst.shape[axis] != 1 and dst.stride(axis) != expected:
            return False
        expected *= dst.shape[axis]
    return True


def _scatter_indices(dst, steps, src, raw: bool):
    """The scatters' index operands, and whether each request is its own source row.

    The kernels widen whatever integer type they load, so ``raw`` hands them 1-D
    contiguous int32 / int64 indices as they are; else they are cast to int32 first."""
    if not (raw and all(_is_raw_index(t) for t in (dst, steps, src))):
        dst = dst.to(torch.int32).contiguous()
        steps = steps.to(torch.int32).contiguous()
        return dst, steps, _prepare_src_rows(src, steps), False
    if src is None:
        # unread with SRC_IS_ROW; the kernel only needs a valid pointer
        return dst, steps, steps, True
    if src.shape != steps.shape:
        raise ValueError(
            f"source indices length mismatch: {src.shape=} vs {steps.shape=}"
        )
    return dst, steps, src, False


def fused_mamba_state_scatter_with_mask(
    dst: torch.Tensor,  # [num_layers, cache_size, *state_shape]
    src: torch.Tensor,  # [num_layers, spec_size, draft_tokens, *state_shape]
    dst_indices_raw: torch.Tensor,  # [total_requests] - raw indices (e.g., state_indices_tensor)
    step_indices_raw: torch.Tensor,  # [total_requests] - raw step indices (step >= 0 means valid)
    src_indices_raw: torch.Tensor | None = None,  # [total_requests] - scratch rows
    raw_indices: bool = False,
):
    """
    Fully fused gather-scatter with built-in masking for mamba state updates.

    This function fuses the following operations into a single kernel:
    1. valid_mask = step_indices_raw >= 0
    2. valid_indices = valid_mask.nonzero()
    3. dst_indices = dst_indices_raw[valid_indices]  (index_select)
    4. step_indices = step_indices_raw[valid_indices]  (index_select)
    5. for each valid i: dst[:, dst_indices[i], :] = src[:, i, step_indices[i], :]

    Args:
        dst: Destination tensor [num_layers, cache_size, *state_shape]
        src: Source tensor [num_layers, spec_size, draft_tokens, *state_shape]
        dst_indices_raw: Raw destination indices for all requests [total_requests]
        step_indices_raw: Raw step indices; entry >= 0 means valid [total_requests]
        raw_indices: Read 1-D contiguous int32 / int64 indices without the int32 copies
            and the scratch-row ``arange``; verified on ROCm only, so callers set it there
    """
    total_requests = step_indices_raw.shape[0]
    if total_requests == 0:
        return

    if dst.device != src.device:
        raise ValueError(
            f"dst and src must be on the same device. {dst.device=} {src.device=}"
        )
    if not (dst.is_cuda or dst.is_xpu) or dst.device != src.device:
        raise ValueError(
            "fused_mamba_state_scatter_with_mask only supports CUDA/XPU tensors."
        )
    if dst.ndim < 2 or src.ndim < 3:
        raise ValueError(f"Unexpected tensor ranks: {dst.ndim=} {src.ndim=}")
    if dst.shape[0] != src.shape[0]:
        raise ValueError(
            f"Layer dimension mismatch: {dst.shape[0]=} vs {src.shape[0]=}"
        )
    if dst.shape[2:] != src.shape[3:]:
        raise ValueError(
            f"Trailing dims mismatch: {dst.shape[2:]=} vs {src.shape[3:]=}"
        )
    if dst_indices_raw.ndim != 1 or step_indices_raw.ndim != 1:
        raise ValueError(
            f"indices must be 1D: {dst_indices_raw.shape=} {step_indices_raw.shape=}"
        )
    if dst_indices_raw.shape[0] != step_indices_raw.shape[0]:
        raise ValueError(
            f"indices length mismatch: {dst_indices_raw.shape[0]=} vs {step_indices_raw.shape[0]=}"
        )

    num_layers = dst.shape[0]
    src_req_size = src.shape[1]
    src_step_size = src.shape[2]
    dst_req_size = dst.shape[1]

    # Flatten trailing dimensions: number of elements per (layer, cache_line) entry.
    elem_per_entry = dst.numel() // (dst.shape[0] * dst.shape[1])

    # Get strides (in elements, not bytes)
    src_layer_stride = src.stride(0)
    src_req_stride = src.stride(1)
    src_step_stride = src.stride(2)
    dst_layer_stride = dst.stride(0)
    dst_req_stride = dst.stride(1)

    dst_indices_raw, step_indices_raw, src_indices_raw, src_is_row = _scatter_indices(
        dst_indices_raw, step_indices_raw, src_indices_raw, raw_indices
    )

    _require_entry_contiguous(dst, 2, "fused_mamba_state_scatter_with_mask")
    _require_entry_contiguous(src, 3, "fused_mamba_state_scatter_with_mask", "src")

    BLOCK_SIZE, launch_options = _state_copy_tile(elem_per_entry)

    # Grid over all requests - invalid ones will early-exit in the kernel
    grid = (total_requests, num_layers, triton.cdiv(elem_per_entry, BLOCK_SIZE))

    _fused_mamba_state_scatter_with_mask_kernel[grid](
        src,
        dst,
        dst_indices_raw,
        step_indices_raw,
        src_indices_raw,
        elem_per_entry,
        src_layer_stride,
        src_req_stride,
        src_step_stride,
        dst_layer_stride,
        dst_req_stride,
        src_req_size,
        src_step_size,
        dst_req_size,
        BLOCK_SIZE=BLOCK_SIZE,
        SRC_IS_ROW=src_is_row,
        **launch_options,
    )


@triton.jit
def _scatter_pair_block(
    dst_ptr,
    src_ptr,
    layer,
    block,
    dst_idx,
    src_idx,
    step_idx,
    num_layers,
    dst_layer_stride,
    dst_req_stride,
    src_layer_stride,
    src_req_stride,
    src_step_stride,
    dst_req_size,
    src_req_size,
    src_step_size,
    ELEM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    if (
        (layer < num_layers)
        & (dst_idx >= 0)
        & (dst_idx < dst_req_size)
        & (src_idx >= 0)
        & (src_idx < src_req_size)
        & (step_idx < src_step_size)
    ):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < ELEM
        src_offset = (
            layer * src_layer_stride
            + src_idx * src_req_stride
            + step_idx * src_step_stride
        )
        dst_offset = layer * dst_layer_stride + dst_idx * dst_req_stride
        data = tl.load(src_ptr + src_offset + offsets, mask=mask)
        tl.store(dst_ptr + dst_offset + offsets, data, mask=mask)


@triton.jit(do_not_specialize=["num_commit", "num_layers0", "num_layers1"])
def _fused_state_pairs_scatter_kernel(
    dst0_ptr,
    src0_ptr,
    dst1_ptr,
    src1_ptr,
    dst_indices_ptr,  # [num_commit]
    step_indices_ptr,  # [num_commit], entry >= 0 means valid
    track_dst_indices_ptr,  # [num_track]
    track_step_indices_ptr,  # [num_track], entry >= 0 means valid
    src_indices_ptr,  # [num_commit] verify scratch row of each request
    num_commit,
    num_layers0,
    dst0_layer_stride,
    dst0_req_stride,
    src0_layer_stride,
    src0_req_stride,
    src0_step_stride,
    dst0_req_size,
    src0_req_size,
    src0_step_size,
    num_layers1,
    dst1_layer_stride,
    dst1_req_stride,
    src1_layer_stride,
    src1_req_stride,
    src1_step_stride,
    dst1_req_size,
    src1_req_size,
    src1_step_size,
    ELEM0: tl.constexpr,
    ELEM1: tl.constexpr,
    BLOCKS0: tl.constexpr,
    NUM_PAIRS: tl.constexpr,
    SRC_IS_ROW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """``_fused_mamba_state_scatter_with_mask_kernel`` over one or two (dst, src) pairs
    and both request-index sets.

    Grid: (num_commit + num_track, max layers, blocks of pair 0 + blocks of pair 1)
    """
    pid_req = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    block = tl.program_id(2)

    is_commit = pid_req < num_commit
    is_track = pid_req >= num_commit
    req = tl.where(is_track, pid_req - num_commit, pid_req)
    commit_step = tl.load(step_indices_ptr + req, mask=is_commit, other=-1)
    track_step = tl.load(track_step_indices_ptr + req, mask=is_track, other=-1)
    step_idx = tl.where(is_track, track_step.to(tl.int64), commit_step.to(tl.int64))
    if step_idx < 0:
        return

    commit_dst = tl.load(dst_indices_ptr + req, mask=is_commit, other=-1)
    track_dst = tl.load(track_dst_indices_ptr + req, mask=is_track, other=-1)
    dst_idx = tl.where(is_track, track_dst.to(tl.int64), commit_dst.to(tl.int64))
    if SRC_IS_ROW:
        src_idx = req.to(tl.int64)
    else:
        src_idx = tl.load(src_indices_ptr + req).to(tl.int64)

    if block < BLOCKS0:
        _scatter_pair_block(
            dst0_ptr,
            src0_ptr,
            layer,
            block,
            dst_idx,
            src_idx,
            step_idx,
            num_layers0,
            dst0_layer_stride,
            dst0_req_stride,
            src0_layer_stride,
            src0_req_stride,
            src0_step_stride,
            dst0_req_size,
            src0_req_size,
            src0_step_size,
            ELEM0,
            BLOCK_SIZE,
        )
    elif NUM_PAIRS == 2:
        _scatter_pair_block(
            dst1_ptr,
            src1_ptr,
            layer,
            block - BLOCKS0,
            dst_idx,
            src_idx,
            step_idx,
            num_layers1,
            dst1_layer_stride,
            dst1_req_stride,
            src1_layer_stride,
            src1_req_stride,
            src1_step_stride,
            dst1_req_size,
            src1_req_size,
            src1_step_size,
            ELEM1,
            BLOCK_SIZE,
        )


def _entry_contiguous(tensor: torch.Tensor, entry_start_dim: int) -> bool:
    try:
        _require_entry_contiguous(tensor, entry_start_dim, "")
    except ValueError:
        return False
    return True


def _index_sets_fit(dst1, steps1, dst2, steps2, src, device) -> bool:
    """The commit and optional track index sets (and source rows) can be read in place by a
    single launch: matching lengths, 1-D contiguous int32 / int64, on ``device``."""
    if (dst2 is None) != (steps2 is None):
        return False
    indices = [t for t in (dst1, steps1, dst2, steps2, src) if t is not None]
    return (
        all(_is_raw_index(t) and t.device == device for t in indices)
        and dst1.shape == steps1.shape
        and (dst2 is None or dst2.shape == steps2.shape)
        # both sets read the source rows at their request's index
        and (
            src is None
            or (
                src.shape == steps1.shape
                and (steps2 is None or steps2.shape[0] <= steps1.shape[0])
            )
        )
    )


def _state_pair_eligible(dst: torch.Tensor, src: torch.Tensor, device) -> bool:
    if not (
        dst.is_cuda
        and dst.device == src.device == device
        and dst.dtype == src.dtype
        and dst.ndim >= 2
        and src.ndim == dst.ndim + 1
        and dst.shape[0] == src.shape[0]
        and dst.shape[2:] == src.shape[3:]
        and dst.numel() > 0
    ):
        return False
    return _entry_contiguous(dst, 2) and _entry_contiguous(src, 3)


def fused_state_pairs_scatter_with_mask(
    pairs,
    dst_indices_raw: torch.Tensor,
    step_indices_raw: torch.Tensor,
    dst_indices2_raw: torch.Tensor | None = None,
    step_indices2_raw: torch.Tensor | None = None,
    src_indices_raw: torch.Tensor | None = None,
) -> bool:
    """``fused_mamba_state_scatter_with_mask`` of one or two (dst, src) pairs of any
    dtypes, for the accept commit and the optional interval-crossing track set, in one
    launch that reads int32 / int64 indices uncast.

    The two index sets are written in no order, so they must not share a destination
    slot; working and track slots never do. Returns False without launching when the
    inputs do not fit, and the caller scatters each pair and set by itself."""
    if not 0 < len(pairs) <= 2:
        return False
    device = pairs[0][0].device
    if not (
        _index_sets_fit(
            dst_indices_raw,
            step_indices_raw,
            dst_indices2_raw,
            step_indices2_raw,
            src_indices_raw,
            device,
        )
        and all(_state_pair_eligible(*pair, device) for pair in pairs)
    ):
        return False
    n1 = step_indices_raw.shape[0]
    n2 = 0 if step_indices2_raw is None else step_indices2_raw.shape[0]
    if n1 + n2 == 0:
        return True

    BLOCK_SIZE = 1024
    # with one pair the second pair's operands are unread
    both = (*pairs, *pairs)[:2]
    elems = [dst.shape[2:].numel() for dst, _ in both]
    blocks0 = triton.cdiv(elems[0], BLOCK_SIZE)
    blocks1 = triton.cdiv(elems[1], BLOCK_SIZE) if len(pairs) == 2 else 0
    layouts = [
        (
            dst.shape[0],
            dst.stride(0),
            dst.stride(1),
            src.stride(0),
            src.stride(1),
            src.stride(2),
            dst.shape[1],
            src.shape[1],
            src.shape[2],
        )
        for dst, src in both
    ]
    grid = (n1 + n2, max(dst.shape[0] for dst, _ in pairs), blocks0 + blocks1)
    _fused_state_pairs_scatter_kernel[grid](
        *both[0],
        *both[1],
        dst_indices_raw,
        step_indices_raw,
        dst_indices_raw if dst_indices2_raw is None else dst_indices2_raw,
        step_indices_raw if step_indices2_raw is None else step_indices2_raw,
        step_indices_raw if src_indices_raw is None else src_indices_raw,
        n1,
        *layouts[0],
        *layouts[1],
        ELEM0=elems[0],
        ELEM1=elems[1],
        BLOCKS0=blocks0,
        NUM_PAIRS=len(pairs),
        SRC_IS_ROW=src_indices_raw is None,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return True


@triton.jit
def _fused_conv_window_scatter_with_mask_kernel(
    src_ptr,
    dst_ptr,
    dst_indices_raw_ptr,  # [total_requests]
    step_indices_raw_ptr,  # [total_requests], entry >= 0 means valid
    src_indices_raw_ptr,  # [total_requests]
    elem_per_entry: tl.constexpr,  # dim * (K-1)
    KM1: tl.constexpr,  # K-1 (conv window width)
    src_layer_stride,
    src_req_stride,
    src_step_stride,
    src_dim_stride,
    src_win_stride,
    dst_layer_stride,
    dst_req_stride,
    dst_dim_stride,
    dst_win_stride,
    src_req_size,
    src_step_size,
    dst_req_size,
    DST_ENTRY_CONTIGUOUS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SRC_IS_ROW: tl.constexpr = False,
):
    """Scatter accepted conv windows from the deduplicated sliding-window source.

    Unlike ``_fused_mamba_state_scatter_with_mask_kernel`` (which flat-copies a
    contiguous per-step state row), the source here is an *overlapping* view: the
    deduplicated layout keeps one shared ``[dim, D+K-2]`` buffer per (layer, slot)
    and step ``t``'s window is the slice ``shared[:, t:t+K-1]``. That window is
    non-contiguous, so we index every ``(dim, win)`` element through the view's
    strides (``src_step_stride`` / ``src_dim_stride`` / ``src_win_stride``). The
    destination is indexed through its ``(dim, K-1)`` strides as well.
    """
    pid_req = tl.program_id(0)
    pid_layer = tl.program_id(1).to(tl.int64)
    pid_block = tl.program_id(2).to(tl.int64)

    step_idx = tl.load(step_indices_raw_ptr + pid_req).to(tl.int64)
    if step_idx < 0:
        return

    dst_idx = tl.load(dst_indices_raw_ptr + pid_req).to(tl.int64)
    # SRC_IS_ROW: request i reads scratch row i, and src_indices_raw_ptr is unused.
    if SRC_IS_ROW:
        src_idx = pid_req.to(tl.int64)
    else:
        src_idx = tl.load(src_indices_raw_ptr + pid_req).to(tl.int64)

    if dst_idx < 0 or dst_idx >= dst_req_size:
        return
    if src_idx < 0 or src_idx >= src_req_size:
        return
    if step_idx >= src_step_size:
        return

    start = pid_block * BLOCK_SIZE
    e = start + tl.arange(0, BLOCK_SIZE)
    mask = e < elem_per_entry

    # Decode the flat (dim, K-1)-row element index into (dim, win) coordinates.
    d = e // KM1
    w = e % KM1

    src_off = (
        pid_layer * src_layer_stride
        + src_idx * src_req_stride
        + step_idx * src_step_stride
        + d * src_dim_stride
        + w * src_win_stride
    )
    dst_base = pid_layer * dst_layer_stride + dst_idx * dst_req_stride
    if DST_ENTRY_CONTIGUOUS:
        dst_off = dst_base + e
    else:
        dst_off = dst_base + d * dst_dim_stride + w * dst_win_stride

    data = tl.load(src_ptr + src_off, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_off, data, mask=mask)


def fused_conv_window_scatter_with_mask(
    dst: torch.Tensor,  # conv_states [num_layers, cache_size, dim, K-1]
    src: torch.Tensor,  # deduped conv-window view [num_layers, spec_size, draft_tokens, dim, K-1]
    dst_indices_raw: torch.Tensor,  # [total_requests]
    step_indices_raw: torch.Tensor,  # [total_requests], entry >= 0 means valid
    src_indices_raw: torch.Tensor | None = None,  # [total_requests]
    raw_indices: bool = False,
):
    """Conv-window variant of :func:`fused_mamba_state_scatter_with_mask`.

    ``src`` is the deduplicated sliding-window conv-intermediate cache: an
    overlapping ``as_strided`` view over a shared ``[..., dim, D+K-2]`` buffer,
    so its per-step windows are intentionally non-contiguous. This kernel indexes
    ``(dim, win)`` elements through the view's strides instead of flat-copying.
    ``dst`` (the real conv-state pool) is ``[layers, cache, dim, K-1]``, indexed
    through its strides (XPU stores it channel-contiguous).

    ``raw_indices`` lets the kernel read 1-D contiguous int32 / int64 indices
    without the int32 copies and the scratch-row ``arange``; it is verified on
    ROCm only, so callers set it there.
    """
    total_requests = step_indices_raw.shape[0]
    if total_requests == 0 or dst.numel() == 0:
        return

    if not (dst.is_cuda or dst.is_xpu) or dst.device != src.device:
        raise ValueError(
            "fused_conv_window_scatter_with_mask requires dst and src to be "
            f"CUDA/XPU tensors on the same device ({dst.device=}, {src.device=})."
        )
    if dst.ndim != 4 or src.ndim != 5:
        raise ValueError(f"Unexpected ranks: {dst.ndim=} (want 4) {src.ndim=} (want 5)")
    if dst.shape[0] != src.shape[0]:
        raise ValueError(f"Layer dim mismatch: {dst.shape[0]=} vs {src.shape[0]=}")
    if dst.shape[2:] != src.shape[3:]:
        raise ValueError(f"Window dims mismatch: {dst.shape[2:]=} vs {src.shape[3:]=}")
    if dst_indices_raw.ndim != 1 or step_indices_raw.ndim != 1:
        raise ValueError(
            f"indices must be 1D: {dst_indices_raw.shape=} {step_indices_raw.shape=}"
        )
    if dst_indices_raw.shape[0] != step_indices_raw.shape[0]:
        raise ValueError(
            f"indices length mismatch: {dst_indices_raw.shape[0]=} vs {step_indices_raw.shape[0]=}"
        )

    num_layers = dst.shape[0]
    dim = dst.shape[2]
    km1 = dst.shape[3]
    elem_per_entry = dim * km1

    src_req_size = src.shape[1]
    src_step_size = src.shape[2]
    dst_req_size = dst.shape[1]

    # `src` is an intentionally non-contiguous (overlapping) view indexed per
    # dim through its real strides, so we do NOT assert src contiguity here
    # (unlike the dense scatter).

    dst_indices_raw, step_indices_raw, src_indices_raw, src_is_row = _scatter_indices(
        dst_indices_raw, step_indices_raw, src_indices_raw, raw_indices
    )

    BLOCK_SIZE = 1024
    grid = (total_requests, num_layers, triton.cdiv(elem_per_entry, BLOCK_SIZE))

    _fused_conv_window_scatter_with_mask_kernel[grid](
        src,
        dst,
        dst_indices_raw,
        step_indices_raw,
        src_indices_raw,
        elem_per_entry,
        km1,
        src.stride(0),
        src.stride(1),
        src.stride(2),
        src.stride(3),
        src.stride(4),
        dst.stride(0),
        dst.stride(1),
        dst.stride(2),
        dst.stride(3),
        src_req_size,
        src_step_size,
        dst_req_size,
        DST_ENTRY_CONTIGUOUS=_conv_dst_entry_contiguous(dst),
        BLOCK_SIZE=BLOCK_SIZE,
        SRC_IS_ROW=src_is_row,
    )


@triton.jit(do_not_specialize=["num_commit"])
def _fused_conv_window_sets_kernel(
    src_ptr,
    dst_ptr,
    dst_indices_ptr,  # [num_commit]
    step_indices_ptr,  # [num_commit], entry >= 0 means valid
    track_dst_indices_ptr,  # [num_track]
    track_step_indices_ptr,  # [num_track], entry >= 0 means valid
    src_indices_ptr,  # [num_commit] verify scratch row of each request
    num_commit,
    src_layer_stride,
    src_req_stride,
    src_step_stride,
    src_dim_stride,
    src_win_stride,
    dst_layer_stride,
    dst_req_stride,
    src_req_size,
    src_step_size,
    dst_req_size,
    ELEM: tl.constexpr,  # dim * (K-1)
    KM1: tl.constexpr,  # K-1 (conv window width)
    SRC_IS_ROW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """``_fused_conv_window_scatter_with_mask_kernel`` over both request-index sets.

    Grid: (num_commit + num_track, layers, ceil(ELEM / BLOCK_SIZE))
    """
    pid_req = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    block = tl.program_id(2).to(tl.int64)

    is_commit = pid_req < num_commit
    is_track = pid_req >= num_commit
    req = tl.where(is_track, pid_req - num_commit, pid_req)
    commit_step = tl.load(step_indices_ptr + req, mask=is_commit, other=-1)
    track_step = tl.load(track_step_indices_ptr + req, mask=is_track, other=-1)
    step_idx = tl.where(is_track, track_step.to(tl.int64), commit_step.to(tl.int64))
    if step_idx < 0:
        return

    commit_dst = tl.load(dst_indices_ptr + req, mask=is_commit, other=-1)
    track_dst = tl.load(track_dst_indices_ptr + req, mask=is_track, other=-1)
    dst_idx = tl.where(is_track, track_dst.to(tl.int64), commit_dst.to(tl.int64))
    if SRC_IS_ROW:
        src_idx = req.to(tl.int64)
    else:
        src_idx = tl.load(src_indices_ptr + req).to(tl.int64)
    if not (
        (dst_idx >= 0)
        & (dst_idx < dst_req_size)
        & (src_idx >= 0)
        & (src_idx < src_req_size)
        & (step_idx < src_step_size)
    ):
        return

    e = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = e < ELEM
    src_off = (
        layer * src_layer_stride
        + src_idx * src_req_stride
        + step_idx * src_step_stride
        + (e // KM1) * src_dim_stride
        + (e % KM1) * src_win_stride
    )
    dst_off = layer * dst_layer_stride + dst_idx * dst_req_stride + e
    data = tl.load(src_ptr + src_off, mask=mask)
    tl.store(dst_ptr + dst_off, data, mask=mask)


def fused_conv_window_sets_scatter(
    dst: torch.Tensor,
    src: torch.Tensor,
    dst_indices_raw: torch.Tensor,
    step_indices_raw: torch.Tensor,
    dst_indices2_raw: torch.Tensor | None = None,
    step_indices2_raw: torch.Tensor | None = None,
    src_indices_raw: torch.Tensor | None = None,
) -> bool:
    """:func:`fused_conv_window_scatter_with_mask` for the accept commit and the optional
    interval-crossing track set in one launch that reads int32 / int64 indices uncast.
    Ordering and the False return are those of :func:`fused_state_pairs_scatter_with_mask`."""
    if not (
        dst.is_cuda
        and src.device == dst.device
        and dst.dtype == src.dtype
        and dst.ndim == 4
        and src.ndim == 5
        and dst.shape[0] == src.shape[0]
        and dst.shape[2:] == src.shape[3:]
        and dst.numel() > 0
        and _entry_contiguous(dst, 2)
        and _index_sets_fit(
            dst_indices_raw,
            step_indices_raw,
            dst_indices2_raw,
            step_indices2_raw,
            src_indices_raw,
            dst.device,
        )
    ):
        return False
    n1 = step_indices_raw.shape[0]
    n2 = 0 if step_indices2_raw is None else step_indices2_raw.shape[0]
    if n1 + n2 == 0:
        return True

    BLOCK_SIZE = 2048
    elem = dst.shape[2] * dst.shape[3]
    grid = (n1 + n2, dst.shape[0], triton.cdiv(elem, BLOCK_SIZE))
    _fused_conv_window_sets_kernel[grid](
        src,
        dst,
        dst_indices_raw,
        step_indices_raw,
        dst_indices_raw if dst_indices2_raw is None else dst_indices2_raw,
        step_indices_raw if step_indices2_raw is None else step_indices2_raw,
        step_indices_raw if src_indices_raw is None else src_indices_raw,
        n1,
        src.stride(0),
        src.stride(1),
        src.stride(2),
        src.stride(3),
        src.stride(4),
        dst.stride(0),
        dst.stride(1),
        src.shape[1],
        src.shape[2],
        dst.shape[1],
        ELEM=elem,
        KM1=dst.shape[3],
        SRC_IS_ROW=src_indices_raw is None,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )
    return True


_CONV_MULTI_MAX_TYPES = 8
_CONV_MULTI_META_COLS = 14
_conv_multi_meta_cache: dict = {}


@triton.jit(do_not_specialize=["idx1_ptr", "step1_ptr", "idx2_ptr", "step2_ptr", "n1"])
def _fused_conv_window_scatter_multi_kernel(
    meta_ptr,  # int64 [num_types, 14]: src_ptr, dst_ptr, elem, s_l, s_r, s_s, s_d, s_w, d_l, d_r, block_start, last_axis, d_d, d_w
    idx1_ptr,
    step1_ptr,
    idx2_ptr,
    step2_ptr,
    n1,
    src_req_size,
    src_step_size,
    dst_req_size,
    NUM_TYPES: tl.constexpr,
    META_COLS: tl.constexpr,
    DST_ENTRY_CONTIGUOUS_MASK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CONTIGUOUS: tl.constexpr = False,
):
    pid_req = tl.program_id(0)
    pid_layer = tl.program_id(1).to(tl.int64)
    pid_block = tl.program_id(2).to(tl.int64)

    is1 = pid_req < n1
    is2 = pid_req >= n1
    off1 = pid_req
    off2 = pid_req - n1
    s1 = tl.load(step1_ptr + off1, mask=is1, other=-1).to(tl.int64)
    s2 = tl.load(step2_ptr + off2, mask=is2, other=-1).to(tl.int64)
    step_idx = tl.where(is2, s2, s1)
    if step_idx < 0:
        return
    d1 = tl.load(idx1_ptr + off1, mask=is1, other=-1).to(tl.int64)
    d2 = tl.load(idx2_ptr + off2, mask=is2, other=-1).to(tl.int64)
    dst_idx = tl.where(is2, d2, d1)
    src_idx = tl.where(is2, off2, off1).to(tl.int64)

    if not (
        (dst_idx >= 0)
        & (dst_idx < dst_req_size)
        & (src_idx < src_req_size)
        & (step_idx < src_step_size)
    ):
        return

    # One bit per type lets the static loop fold each destination-layout branch.
    for t in tl.static_range(NUM_TYPES):
        block_start = tl.load(meta_ptr + t * META_COLS + 10)
        block_end = tl.load(
            meta_ptr + (t + 1) * META_COLS + 10,
            mask=t + 1 < NUM_TYPES,
            other=2147483647,
        )
        if (pid_block >= block_start) & (pid_block < block_end):
            src_ptr = tl.load(meta_ptr + t * META_COLS + 0).to(
                tl.pointer_type(tl.bfloat16)
            )
            dst_ptr = tl.load(meta_ptr + t * META_COLS + 1).to(
                tl.pointer_type(tl.bfloat16)
            )
            elem_per_entry = tl.load(meta_ptr + t * META_COLS + 2)
            src_layer_stride = tl.load(meta_ptr + t * META_COLS + 3)
            src_req_stride = tl.load(meta_ptr + t * META_COLS + 4)
            src_step_stride = tl.load(meta_ptr + t * META_COLS + 5)
            src_dim_stride = tl.load(meta_ptr + t * META_COLS + 6)
            src_win_stride = tl.load(meta_ptr + t * META_COLS + 7)
            dst_layer_stride = tl.load(meta_ptr + t * META_COLS + 8)
            dst_req_stride = tl.load(meta_ptr + t * META_COLS + 9)
            last_axis = tl.load(meta_ptr + t * META_COLS + 11)

            start = (pid_block - block_start) * BLOCK_SIZE
            e = start + tl.arange(0, BLOCK_SIZE)
            mask = e < elem_per_entry
            src_off = (
                pid_layer * src_layer_stride
                + src_idx * src_req_stride
                + step_idx * src_step_stride
            )
            if CONTIGUOUS:
                src_off += e
            else:
                src_off += (e // last_axis) * src_dim_stride + (
                    e % last_axis
                ) * src_win_stride
            dst_base = pid_layer * dst_layer_stride + dst_idx * dst_req_stride
            if ((DST_ENTRY_CONTIGUOUS_MASK >> t) & 1) != 0:
                dst_off = dst_base + e
            else:
                dst_dim_stride = tl.load(meta_ptr + t * META_COLS + 12)
                dst_win_stride = tl.load(meta_ptr + t * META_COLS + 13)
                dst_off = (
                    dst_base
                    + (e // last_axis) * dst_dim_stride
                    + (e % last_axis) * dst_win_stride
                )
            data = tl.load(src_ptr + src_off, mask=mask, other=0.0)
            tl.store(dst_ptr + dst_off, data, mask=mask)


def _conv_multi_build_meta(pairs, block_size: int):
    rows = []
    block_start = 0
    for dst, src in pairs:
        elem = dst.shape[2] * dst.shape[3]
        rows.append(
            [
                src.data_ptr(),
                dst.data_ptr(),
                elem,
                src.stride(0),
                src.stride(1),
                src.stride(2),
                src.stride(3),
                src.stride(4),
                dst.stride(0),
                dst.stride(1),
                block_start,
                dst.shape[3],
                dst.stride(2),
                dst.stride(3),
            ]
        )
        block_start += triton.cdiv(elem, block_size)
    meta = make_ptr_table(rows, device=pairs[0][0].device)
    return meta, block_start


def _conv_multi_eligible(pairs) -> bool:
    if not (0 < len(pairs) <= _CONV_MULTI_MAX_TYPES):
        return False
    layers = pairs[0][0].shape[0]
    for dst, src in pairs:
        if dst.dtype != torch.bfloat16 or src.dtype != torch.bfloat16:
            return False
        if dst.ndim != 4 or src.ndim != 5:
            return False
        if dst.shape[0] != layers:
            return False
        if src.shape[0] != layers or src.shape[3:] != dst.shape[2:]:
            return False
        if src.shape[1:3] != pairs[0][1].shape[1:3]:
            return False
        if dst.shape[1] != pairs[0][0].shape[1]:
            return False
    return True


def fused_conv_window_scatter_multi(
    pairs,
    dst_indices_raw: torch.Tensor,
    step_indices_raw: torch.Tensor,
    dst_indices2_raw: torch.Tensor | None = None,
    step_indices2_raw: torch.Tensor | None = None,
) -> None:
    """Single-launch variant of ``fused_conv_window_scatter_with_mask`` over
    multiple (dst, src) conv-type pairs and up to two request-index sets (the
    accept commit plus the optional interval-crossing track set)."""
    n1 = step_indices_raw.shape[0]
    n2 = 0 if step_indices2_raw is None else step_indices2_raw.shape[0]
    if n1 + n2 == 0:
        return

    BLOCK_SIZE = 1024
    key = tuple(
        (dst.data_ptr(), src.data_ptr())
        + tuple(src.stride())
        + tuple(dst.stride())
        + tuple(dst.shape)
        for dst, src in pairs
    )
    cached = _conv_multi_meta_cache.get(key)
    if cached is None:
        cached = (
            *_conv_multi_build_meta(pairs, BLOCK_SIZE),
            all(
                src.stride(4) == 1 and src.stride(3) == dst.shape[3]
                for dst, src in pairs
            ),
        )
        _conv_multi_meta_cache.clear()
        _conv_multi_meta_cache[key] = cached
    meta, total_blocks, contiguous = cached

    idx1 = (
        dst_indices_raw
        if dst_indices_raw.is_contiguous()
        else dst_indices_raw.contiguous()
    )
    st1 = (
        step_indices_raw
        if step_indices_raw.is_contiguous()
        else step_indices_raw.contiguous()
    )
    if n2 > 0:
        idx2 = (
            dst_indices2_raw
            if dst_indices2_raw.is_contiguous()
            else dst_indices2_raw.contiguous()
        )
        st2 = (
            step_indices2_raw
            if step_indices2_raw.is_contiguous()
            else step_indices2_raw.contiguous()
        )
    else:
        idx2, st2 = idx1, st1

    dst0, src0 = pairs[0]
    grid = (n1 + n2, dst0.shape[0], total_blocks)
    dst_entry_contiguous_mask = sum(
        int(_conv_dst_entry_contiguous(dst)) << i for i, (dst, _) in enumerate(pairs)
    )
    _fused_conv_window_scatter_multi_kernel[grid](
        meta,
        idx1,
        st1,
        idx2,
        st2,
        n1,
        src0.shape[1],
        src0.shape[2],
        dst0.shape[1],
        NUM_TYPES=len(pairs),
        META_COLS=_CONV_MULTI_META_COLS,
        DST_ENTRY_CONTIGUOUS_MASK=dst_entry_contiguous_mask,
        BLOCK_SIZE=BLOCK_SIZE,
        CONTIGUOUS=contiguous,
    )


def scatter_mamba_states_after_mtp_verify(
    mamba_caches,
    state_indices_tensor: torch.Tensor,
    last_correct_step_indices: torch.Tensor,
    mamba_track_indices: torch.Tensor | None,
    mamba_steps_to_track: torch.Tensor | None,
    src_indices_raw: torch.Tensor | None = None,
    skip_ssm: bool = False,
    conv_raw_indices: bool = False,
) -> None:
    """Scatter per-step verify states (ssm + all conv types) into the
    persistent caches, plus the interval-crossing track slots.

    ``skip_ssm`` leaves the SSM state to the caller: the lossless GDN tuple
    verify keeps no per-draft SSM snapshot and replays the accepted state."""
    ssm_states = mamba_caches.temporal
    intermediate_state_cache = mamba_caches.intermediate_ssm

    if ssm_states.numel() > 0 and not skip_ssm:
        fused_mamba_state_scatter_with_mask(
            ssm_states,
            intermediate_state_cache,
            state_indices_tensor,
            last_correct_step_indices,
            src_indices_raw,
            raw_indices=conv_raw_indices,
        )
        if mamba_track_indices is not None:
            assert mamba_steps_to_track is not None
            fused_mamba_state_scatter_with_mask(
                ssm_states,
                intermediate_state_cache,
                mamba_track_indices,
                mamba_steps_to_track,
                src_indices_raw,
                raw_indices=conv_raw_indices,
            )

    scatter_conv_windows_after_mtp_verify(
        mamba_caches,
        state_indices_tensor,
        last_correct_step_indices,
        mamba_track_indices,
        mamba_steps_to_track,
        src_indices_raw,
        raw_indices=conv_raw_indices,
    )


def scatter_conv_windows_after_mtp_verify(
    mamba_caches,
    state_indices_tensor: torch.Tensor,
    last_correct_step_indices: torch.Tensor,
    mamba_track_indices: torch.Tensor | None,
    mamba_steps_to_track: torch.Tensor | None,
    src_indices_raw: torch.Tensor | None = None,
    raw_indices: bool = False,
) -> None:
    pairs = [
        (conv, window)
        for conv, window in zip(
            mamba_caches.conv, mamba_caches.intermediate_conv_window
        )
        if conv.numel() > 0
    ]
    if not pairs:
        return
    if mamba_track_indices is not None:
        assert mamba_steps_to_track is not None
    # verified on gfx1250 only
    if (
        len(pairs) == 1
        and is_gfx1250_supported()
        and fused_conv_window_sets_scatter(
            *pairs[0],
            state_indices_tensor,
            last_correct_step_indices,
            mamba_track_indices,
            mamba_steps_to_track,
            src_indices_raw,
        )
    ):
        return
    if src_indices_raw is None and _conv_multi_eligible(pairs):
        fused_conv_window_scatter_multi(
            pairs,
            state_indices_tensor,
            last_correct_step_indices,
            mamba_track_indices,
            mamba_steps_to_track,
        )
        return
    for conv_states, intermediate_conv_window_cache in pairs:
        fused_conv_window_scatter_with_mask(
            conv_states,
            intermediate_conv_window_cache,
            state_indices_tensor,
            last_correct_step_indices,
            src_indices_raw,
            raw_indices=raw_indices,
        )
    if mamba_track_indices is not None:
        for conv_states, intermediate_conv_window_cache in pairs:
            fused_conv_window_scatter_with_mask(
                conv_states,
                intermediate_conv_window_cache,
                mamba_track_indices,
                mamba_steps_to_track,
                src_indices_raw,
                raw_indices=raw_indices,
            )


@triton.jit
def _fused_commit_track_indices_kernel(
    accept_index_ptr,
    accept_lens_ptr,
    seq_lens_ptr,
    last_correct_out_ptr,
    track_steps_out_ptr,
    dtn,
    accept_stride,
    interval,
    HAS_TRACK: tl.constexpr,
    HAS_ACCEPT_INDEX: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    al = tl.load(accept_lens_ptr + b).to(tl.int64)
    row = b * accept_stride
    base = b * dtn
    if HAS_ACCEPT_INDEX:
        last = tl.load(accept_index_ptr + row + al - 1).to(tl.int64) - base
    else:
        last = al - 1
    tl.store(last_correct_out_ptr + b, last)
    if HAS_TRACK:
        pre = tl.load(seq_lens_ptr + b).to(tl.int64)
        post = pre + al
        cross = (pre // interval) != (post // interval)
        tp = (post // interval) * interval
        ti = tp - pre - 1
        ti = tl.where(ti < 0, 0, ti)
        if HAS_ACCEPT_INDEX:
            cand = tl.load(accept_index_ptr + row + ti).to(tl.int64) - base
        else:
            cand = ti
        tl.store(track_steps_out_ptr + b, tl.where(cross, cand, -1))


def fused_commit_track_indices(
    accept_index: torch.Tensor | None,
    accept_lens: torch.Tensor,
    seq_lens: torch.Tensor | None,
    draft_token_num: int,
    mamba_track_interval: int,
):
    """Single-launch replacement for the eager verify-commit index math;
    accept_index is [bs, tree_depth] but its values index bs * draft_token_num rows."""
    has_accept_index = accept_index is not None
    if has_accept_index:
        accept_index = accept_index.contiguous()
    accept_lens = accept_lens.contiguous()
    bs = accept_lens.shape[0]
    last_correct_step_indices = torch.empty(
        bs, dtype=torch.int64, device=accept_lens.device
    )
    has_track = seq_lens is not None
    mamba_steps_to_track = (
        torch.empty(bs, dtype=torch.int64, device=accept_lens.device)
        if has_track
        else last_correct_step_indices
    )
    _fused_commit_track_indices_kernel[(bs,)](
        accept_index if has_accept_index else accept_lens,
        accept_lens,
        seq_lens.contiguous() if has_track else accept_lens,
        last_correct_step_indices,
        mamba_steps_to_track,
        draft_token_num,
        accept_index.shape[1] if has_accept_index else 0,
        mamba_track_interval,
        HAS_TRACK=has_track,
        HAS_ACCEPT_INDEX=has_accept_index,
    )
    return last_correct_step_indices, (mamba_steps_to_track if has_track else None)


def track_mamba_states_all_layers(
    conv_states_pool: torch.Tensor,
    ssm_states_pool: torch.Tensor,
    cache_indices: torch.Tensor,
    mamba_track_mask: torch.Tensor,
    mamba_track_indices: torch.Tensor,
    batch_size: int,
    check_freed_slots: bool = False,
):
    """Track conv/ssm states for ALL mamba layers in one launch.

    conv_states_pool / ssm_states_pool are the full [num_layers, pool_size,
    ...] pools; per-row copy semantics are identical to
    track_mamba_states_if_needed applied per layer. The track mask / source /
    destination indices are shared across layers, so a single launch once
    every layer's state is final is equivalent to the per-layer launches.
    """
    _launch_track_mamba_states(
        conv_states_pool,
        ssm_states_pool,
        cache_indices,
        mamba_track_mask,
        mamba_track_indices,
        batch_size,
        conv_states_pool.shape[0],
        (conv_states_pool.stride(0), conv_states_pool.stride(1)),
        (ssm_states_pool.stride(0), ssm_states_pool.stride(1)),
        conv_states_pool[0, 0].numel(),
        ssm_states_pool[0, 0].numel(),
        check_freed_slots,
    )
