# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches

_MAX_INT32 = 2**31 - 1

# Devices with a Triton backend for this kernel. "cuda" also covers ROCm.
_SUPPORTED_DEVICE_TYPES = ("cuda", "xpu", "npu")


@triton.jit(do_not_specialize=["rows"])
def _pack_qkv_destination_major_kernel(
    output_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    total_elements,
    rows,
    local_heads,
    head_size,
    stride_q_row,
    stride_q_head,
    stride_k_row,
    stride_k_head,
    stride_v_row,
    stride_v_head,
    IDX64: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    if IDX64:
        offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(
            0, BLOCK_SIZE
        ).to(tl.int64)
    else:
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    dim = offsets % head_size
    head_slot = offsets // head_size
    local_head = head_slot % local_heads
    row_slot = head_slot // local_heads
    row = row_slot % rows
    destination = row_slot // rows
    global_head = destination * local_heads + local_head

    q = tl.load(
        q_ptr + row * stride_q_row + global_head * stride_q_head + dim,
        mask=mask,
    )
    k = tl.load(
        k_ptr + row * stride_k_row + global_head * stride_k_head + dim,
        mask=mask,
    )
    v = tl.load(
        v_ptr + row * stride_v_row + global_head * stride_v_head + dim,
        mask=mask,
    )
    output_base = head_slot * (3 * head_size) + dim
    tl.store(output_ptr + output_base, q, mask=mask)
    tl.store(output_ptr + output_base + head_size, k, mask=mask)
    tl.store(output_ptr + output_base + 2 * head_size, v, mask=mask)


@replay_launches
def _pack_qkv_destination_major_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    world_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack matching ``[rows, global_heads, head_size]`` Q/K/V tensors on CUDA/XPU."""
    rows, global_heads, head_size = q.shape
    local_heads = global_heads // world_size
    expected_shape = (world_size, rows, local_heads, 3 * head_size)
    if out is not None:
        output = out
    else:
        output = torch.empty(
            expected_shape,
            dtype=q.dtype,
            device=q.device,
        )
    total_elements = rows * global_heads * head_size
    if total_elements == 0:
        return output

    # Input views may be strided (e.g. slices of a fused qkv projection), so
    # bound each tensor by one past the largest element offset it is addressed at.
    max_offset = max(
        output.numel(),
        *(
            (rows - 1) * t.stride(0) + (global_heads - 1) * t.stride(1) + head_size
            for t in (q, k, v)
        ),
    )
    block_size = 1024
    with torch.get_device_module().device(q.device):
        _pack_qkv_destination_major_kernel[(triton.cdiv(total_elements, block_size),)](
            output,
            q,
            k,
            v,
            total_elements,
            rows,
            local_heads,
            head_size,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            IDX64=max_offset > _MAX_INT32,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
    return output


def pack_qkv_destination_major(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    world_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack matching ``[rows, global_heads, head_size]`` Q/K/V tensors."""
    if q.dim() != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must have the same 3D shape")
    if not all(t.device.type in _SUPPORTED_DEVICE_TYPES for t in (q, k, v)):
        raise ValueError(
            f"q, k, and v must be on one of {_SUPPORTED_DEVICE_TYPES}, "
            f"got {q.device.type}"
        )
    if not (q.device == k.device == v.device and q.dtype == k.dtype == v.dtype):
        raise ValueError("q, k, and v must have the same device and dtype")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("q, k, and v must be contiguous in head_size")
    if world_size < 1 or q.shape[1] % world_size != 0:
        raise ValueError("world_size must be positive and divide global_heads")

    rows, global_heads, head_size = q.shape
    local_heads = global_heads // world_size
    expected_shape = (world_size, rows, local_heads, 3 * head_size)
    if out is not None and not (
        out.shape == expected_shape
        and out.is_contiguous()
        and out.dtype == q.dtype
        and out.device == q.device
    ):
        raise ValueError(
            "out must be a contiguous tensor with the expected shape, device, and dtype"
        )

    if q.device.type == "npu":
        from sglang.kernels.ops.diffusion.layout.ulysses_qkv_npu_triton import (
            can_use_pack_qkv_destination_major_npu,
            pack_qkv_destination_major_npu,
        )

        if out is not None:
            output = out
        else:
            dev_idx = (
                q.device.index
                if q.device.index is not None
                else torch.npu.current_device()
            )
            with torch.npu.device(dev_idx):
                output = torch.empty(expected_shape, dtype=q.dtype, device=q.device)
        if rows == 0 or global_heads == 0:
            return output
        if can_use_pack_qkv_destination_major_npu(q, k, v, world_size, out=output):
            return pack_qkv_destination_major_npu(q, k, v, world_size, out=output)
        for index, tensor in enumerate((q, k, v)):
            head_shards = tensor.reshape(
                rows, world_size, local_heads, head_size
            ).permute(1, 0, 2, 3)
            output[..., index * head_size : (index + 1) * head_size].copy_(head_shards)
        return output

    return _pack_qkv_destination_major_triton(q, k, v, world_size, out=out)


__all__ = ["pack_qkv_destination_major"]
