"""Fused Triton kernels that clear / copy conv-state pool slots across all
conv-state tensors of a hybrid (mamba-style) pool in a single launch.

``MambaPool.clear_slots`` / ``copy_from`` otherwise loop over every conv-state
tensor (models with several short-conv streams have a handful, each a distinct
scattered-index kernel), and the speculative-decode draft worker replays that
loop across every draft head's pool — so one fresh-request / radix-COW event
fans out into many tiny launch-bound kernels on the forward stream. These
kernels fold the whole conv list into one launch.

The conv tensors are heterogeneous only in their trailing feature size and share
the leading ``[num_layers, pool_size]`` dims + dtype, so they are addressed via a
per-tensor pointer / stride / feature-length array. The kernel reads each
tensor's real ``layer_stride`` / ``slot_stride``, so it is layout-general; it
only requires the per-slot feature block to be contiguous. Temporal state
(different dtype/shape) is handled by the caller with a plain indexed op.
"""

from __future__ import annotations

from typing import List, NamedTuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.memory.ptr_table import make_ptr_table

_BLOCK = 1024


class ConvSlotDescriptor(NamedTuple):
    ptr: torch.Tensor  # [T] int64-viewed base byte-addresses (make_ptr_table)
    feat: torch.Tensor  # [T] int64 per-slot feature length (elements)
    layer_stride: torch.Tensor  # [T] int64 element stride between layers
    slot_stride: torch.Tensor  # [T] int64 element stride between slots
    num_layers: int
    max_feat_blocks: int


@triton.jit
def _fused_slot_clear_kernel(
    ptr_arr,
    feat_arr,
    layer_stride_arr,
    slot_stride_arr,
    index_arr,
    MAX_FEAT_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    iid = tl.program_id(0)
    tid = tl.program_id(1)
    lid = tl.program_id(2)
    base_addr = tl.load(ptr_arr + tid)
    feat = tl.load(feat_arr + tid)
    slot = tl.load(index_arr + iid)
    base = base_addr.to(tl.pointer_type(tl.bfloat16))
    row = (
        base
        + lid * tl.load(layer_stride_arr + tid)
        + slot * tl.load(slot_stride_arr + tid)
    )
    zeros = tl.zeros((BLOCK,), dtype=tl.bfloat16)
    for fb in tl.static_range(MAX_FEAT_BLOCKS):
        cols = fb * BLOCK + tl.arange(0, BLOCK)
        tl.store(row + cols, zeros, mask=cols < feat)


@triton.jit
def _fused_slot_copy_kernel(
    ptr_arr,
    feat_arr,
    layer_stride_arr,
    slot_stride_arr,
    src_arr,
    dst_arr,
    MAX_FEAT_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    iid = tl.program_id(0)
    tid = tl.program_id(1)
    lid = tl.program_id(2)
    base_addr = tl.load(ptr_arr + tid)
    feat = tl.load(feat_arr + tid)
    layer_off = lid * tl.load(layer_stride_arr + tid)
    slot_stride = tl.load(slot_stride_arr + tid)
    base = base_addr.to(tl.pointer_type(tl.bfloat16))
    src_row = base + layer_off + tl.load(src_arr + iid) * slot_stride
    dst_row = base + layer_off + tl.load(dst_arr + iid) * slot_stride
    for fb in tl.static_range(MAX_FEAT_BLOCKS):
        cols = fb * BLOCK + tl.arange(0, BLOCK)
        mask = cols < feat
        tl.store(dst_row + cols, tl.load(src_row + cols, mask=mask), mask=mask)


def build_conv_slot_descriptor(tensors: List[torch.Tensor]) -> ConvSlotDescriptor:
    """Build the pool-stable addressing descriptor for a conv-tensor list.

    Requires bf16 tensors sharing the leading (num_layers, pool_size) dims with a
    contiguous per-slot feature block (the kernel reads each tensor's real
    strides, so the block may sit inside a larger strided envelope). Cache the
    result and reuse it — conv tensors don't move after allocation.
    """
    t0 = tensors[0]
    num_layers = t0.shape[0]
    device = t0.device
    ptr, feat, layer_stride, slot_stride = [], [], [], []
    max_feat = 0
    for t in tensors:
        assert t.dtype == torch.bfloat16, "fused slot ops assume bf16 conv state"
        assert t.shape[0] == num_layers, "conv tensors must share num_layers"
        assert t.device == device
        assert t[0, 0].is_contiguous(), "per-slot feature block must be contiguous"
        ptr.append(t.data_ptr())
        feat.append(t[0, 0].numel())
        layer_stride.append(t.stride(0))
        slot_stride.append(t.stride(1))
        max_feat = max(max_feat, t[0, 0].numel())
    to_i64 = lambda xs: torch.tensor(xs, dtype=torch.int64, device=device)
    return ConvSlotDescriptor(
        ptr=make_ptr_table(ptr, device=device),
        feat=to_i64(feat),
        layer_stride=to_i64(layer_stride),
        slot_stride=to_i64(slot_stride),
        num_layers=num_layers,
        max_feat_blocks=triton.cdiv(max_feat, _BLOCK),
    )


def fused_clear_conv_slots(desc: ConvSlotDescriptor, indices: torch.Tensor):
    """Zero ``indices`` slots (dim 1) across every conv tensor in one launch."""
    if desc.ptr.numel() == 0 or indices.numel() == 0:
        return
    index_arr = indices.to(torch.int64)
    # Slot count on the unbounded grid axis (gridDim.y/z cap at 65535).
    grid = (index_arr.numel(), desc.ptr.numel(), desc.num_layers)
    _fused_slot_clear_kernel[grid](
        desc.ptr,
        desc.feat,
        desc.layer_stride,
        desc.slot_stride,
        index_arr,
        MAX_FEAT_BLOCKS=desc.max_feat_blocks,
        BLOCK=_BLOCK,
    )


def fused_copy_conv_slots(
    desc: ConvSlotDescriptor, src_indices: torch.Tensor, dst_indices: torch.Tensor
):
    """Copy conv state from ``src`` slots to ``dst`` slots across every conv
    tensor in one launch.

    ``src`` and ``dst`` must be disjoint (the COW invariant: radix-checkpoint
    slots copied into freshly-allocated slots). Unlike the gather-then-scatter
    reference, this kernel reads and writes in one pass, so overlapping ranges
    would race.
    """
    if desc.ptr.numel() == 0 or src_indices.numel() == 0:
        return
    src_arr = src_indices.to(torch.int64)
    dst_arr = dst_indices.to(torch.int64)
    grid = (src_arr.numel(), desc.ptr.numel(), desc.num_layers)
    _fused_slot_copy_kernel[grid](
        desc.ptr,
        desc.feat,
        desc.layer_stride,
        desc.slot_stride,
        src_arr,
        dst_arr,
        MAX_FEAT_BLOCKS=desc.max_feat_blocks,
        BLOCK=_BLOCK,
    )


_TEMPORAL_BLOCK = 4096
_TEMPORAL_MAX_GRID_Z = 65535


@triton.jit
def _fused_temporal_copy_kernel(
    temporal_ptr,
    src_arr,
    dst_arr,
    feat,
    layer_stride,
    slot_stride,
    tiles_per_grid_z,
    BLOCK: tl.constexpr,
):
    iid = tl.program_id(0).to(tl.int64)
    lid = tl.program_id(1).to(tl.int64)
    tid = tl.program_id(2).to(tl.int64)
    src_slot = tl.load(src_arr + iid).to(tl.int64)
    dst_slot = tl.load(dst_arr + iid).to(tl.int64)
    layer_off = lid * tl.cast(layer_stride, tl.int64)
    slot_s = tl.cast(slot_stride, tl.int64)
    feat64 = tl.cast(feat, tl.int64)
    src_base = temporal_ptr + layer_off + src_slot * slot_s
    dst_base = temporal_ptr + layer_off + dst_slot * slot_s
    start_tile = tid * tl.cast(tiles_per_grid_z, tl.int64)
    for step in range(tiles_per_grid_z):
        cols = (start_tile + step) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < feat64
        tl.store(dst_base + cols, tl.load(src_base + cols, mask=mask), mask=mask)


def can_fuse_temporal_slot_copy(temporal: torch.Tensor) -> bool:
    return (
        temporal.device.type in ("cuda", "xpu")
        and temporal.ndim >= 2
        and temporal.numel() > 0
        and temporal[0, 0].is_contiguous()
    )


def fused_copy_temporal_slots(
    temporal: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
) -> None:
    """Copy temporal (SSM) state from ``src`` slots to ``dst`` slots across all
    layers in one launch without allocating a temporary gather buffer.

    ``src`` and ``dst`` must be disjoint; duplicate entries in ``src`` (e.g.
    multiple requests copying from one cached prefix slot) are safe.
    """
    if temporal.numel() == 0 or src_indices.numel() == 0:
        return
    num_layers = temporal.shape[0]
    feat = temporal[0, 0].numel()
    total_tiles = triton.cdiv(feat, _TEMPORAL_BLOCK)
    # Keep gridDim.z within CUDA's 65535 limit while tiling across SMs for peak bandwidth.
    # Four 4096-element iterations per CTA give 16k elements (64 KB FP32) per block.
    tiles_per_grid_z = max(4, triton.cdiv(total_tiles, _TEMPORAL_MAX_GRID_Z))
    grid_z = triton.cdiv(total_tiles, tiles_per_grid_z)
    src_arr = src_indices.to(torch.int64)
    dst_arr = dst_indices.to(torch.int64)
    grid = (src_arr.numel(), num_layers, grid_z)
    _fused_temporal_copy_kernel[grid](
        temporal,
        src_arr,
        dst_arr,
        feat,
        temporal.stride(0),
        temporal.stride(1),
        tiles_per_grid_z,
        BLOCK=_TEMPORAL_BLOCK,
    )


def warmup_fused_copy_conv_slots(desc: ConvSlotDescriptor) -> None:
    """Warm the cache-hit COW specialization with two free pool slots."""
    indices = torch.tensor([0, 1], dtype=torch.int32, device=desc.ptr.device)
    fused_copy_conv_slots(desc, indices[:1], indices[1:])


def warmup_fused_copy_temporal_slots(temporal: torch.Tensor) -> None:
    """Warm the temporal slot COW kernel with two free pool slots."""
    if not can_fuse_temporal_slot_copy(temporal) or temporal.shape[1] < 2:
        return
    indices = torch.tensor([0, 1], dtype=torch.int32, device=temporal.device)
    fused_copy_temporal_slots(temporal, indices[:1], indices[1:])
