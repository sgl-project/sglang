# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/awq_triton.py

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import triton
import triton.language as tl

AWQ_TRITON_SUPPORTED_GROUP_SIZES = [-1, 32, 64, 128]


@triton.jit
def awq_dequantize_kernel(
    qweight_ptr,  # quantized matrix
    scales_ptr,  # scales, per group
    zeros_ptr,  # zeros, per group
    group_size,  # Should always be one of the supported group sizes
    result_ptr,  # Output matrix
    num_cols,  # input num cols in qweight
    num_rows,  # input num rows in qweight
    stride_qw_row,
    stride_qw_col,
    stride_s_row,
    stride_s_col,
    stride_z_row,
    stride_z_col,
    BLOCK_SIZE_X: tl.constexpr,
    BLOCK_SIZE_Y: tl.constexpr,
    SINGLE_GROUP_PER_TILE: tl.constexpr,
    GRID_STRIDE_Y: tl.constexpr,
):
    # Setup the pids.
    pid_x = tl.program_id(axis=0)
    pid_y = tl.program_id(axis=1)
    num_y_tiles = tl.cdiv(num_rows, BLOCK_SIZE_Y)
    grid_y = tl.num_programs(axis=1)
    num_groups = num_rows // group_size
    num_cols_i64 = tl.full((), num_cols, dtype=tl.int64)

    offsets_x = pid_x * BLOCK_SIZE_X + tl.arange(0, BLOCK_SIZE_X)
    masks_x = offsets_x < num_cols
    offsets_x_i64 = offsets_x.to(tl.int64)

    result_offsets_x = pid_x * (BLOCK_SIZE_X * 8) + tl.arange(0, BLOCK_SIZE_X * 8)
    result_masks_x = result_offsets_x < num_cols * 8
    result_offsets_x_i64 = result_offsets_x.to(tl.int64)

    # Create reverse AWQ order as tensor: [0, 4, 1, 5, 2, 6, 3, 7]
    # that will map given indices to the correct order.
    reverse_awq_order_tensor = (
        (tl.arange(0, 2) * 4)[None, :] + tl.arange(0, 4)[:, None]
    ).reshape(8)

    # Use this to compute a set of shifts that can be used to unpack and
    # reorder the values in iweights and zeros.
    shifts = reverse_awq_order_tensor * 4
    shifts = tl.broadcast_to(shifts[None, :], (BLOCK_SIZE_Y * BLOCK_SIZE_X, 8))
    shifts = tl.reshape(shifts, (BLOCK_SIZE_Y, BLOCK_SIZE_X * 8))

    # Grid-stride loop over Y tiles only when gridDim.y would exceed 65535.
    iters = tl.cdiv(num_y_tiles - pid_y, grid_y) if GRID_STRIDE_Y else 1
    for step in range(iters):
        cur_pid_y = pid_y + step * grid_y if GRID_STRIDE_Y else pid_y
        offsets_y = cur_pid_y * BLOCK_SIZE_Y + tl.arange(0, BLOCK_SIZE_Y)
        masks_y = offsets_y < num_rows
        masks = masks_y[:, None] & masks_x[None, :]
        offsets_y_i64 = offsets_y.to(tl.int64)

        offsets = (
            offsets_y_i64[:, None] * stride_qw_row
            + offsets_x_i64[None, :] * stride_qw_col
        )
        result_offsets = (
            8 * num_cols_i64 * offsets_y_i64[:, None] + result_offsets_x_i64[None, :]
        )
        result_masks = masks_y[:, None] & result_masks_x[None, :]

        # Load the weights.
        iweights = tl.load(qweight_ptr + offsets, masks, 0)
        iweights = tl.interleave(iweights, iweights)
        iweights = tl.interleave(iweights, iweights)
        iweights = tl.interleave(iweights, iweights)

        # Unpack and reorder: shift out the correct 4-bit value and mask.
        iweights = (iweights >> shifts) & 0xF

        if SINGLE_GROUP_PER_TILE:
            # Fast path: every row in this Y tile belongs to the same group.
            group_y = (cur_pid_y * BLOCK_SIZE_Y) // group_size + tl.arange(0, 1)
            group_masks_y = group_y < num_groups
            group_y_i64 = group_y.to(tl.int64)

            zero_offsets = (
                group_y_i64[:, None] * stride_z_row
                + offsets_x_i64[None, :] * stride_z_col
            )
            zero_masks = group_masks_y[:, None] & masks_x[None, :]
            zeros = tl.load(zeros_ptr + zero_offsets, zero_masks, 0)
            zeros = tl.interleave(zeros, zeros)
            zeros = tl.interleave(zeros, zeros)
            zeros = tl.interleave(zeros, zeros)
            zeros = tl.broadcast_to(zeros, (BLOCK_SIZE_Y, BLOCK_SIZE_X * 8))
            zeros = (zeros >> shifts) & 0xF

            scale_offsets = (
                group_y_i64[:, None] * stride_s_row
                + result_offsets_x_i64[None, :] * stride_s_col
            )
            scale_masks = group_masks_y[:, None] & result_masks_x[None, :]
            scales = tl.load(scales_ptr + scale_offsets, scale_masks, 0.0)
            scales = tl.broadcast_to(scales, (BLOCK_SIZE_Y, BLOCK_SIZE_X * 8))
        else:
            # General path: BLOCK_SIZE_Y > group_size or unaligned group boundaries.
            group_offsets_y = offsets_y // group_size
            group_masks_y = masks_y & (group_offsets_y < num_groups)
            group_offsets_y_i64 = group_offsets_y.to(tl.int64)

            zero_offsets = (
                group_offsets_y_i64[:, None] * stride_z_row
                + offsets_x_i64[None, :] * stride_z_col
            )
            zero_masks = group_masks_y[:, None] & masks_x[None, :]
            zeros = tl.load(zeros_ptr + zero_offsets, zero_masks, 0)
            zeros = tl.interleave(zeros, zeros)
            zeros = tl.interleave(zeros, zeros)
            zeros = tl.interleave(zeros, zeros)
            zeros = (zeros >> shifts) & 0xF

            scale_offsets = (
                group_offsets_y_i64[:, None] * stride_s_row
                + result_offsets_x_i64[None, :] * stride_s_col
            )
            scale_masks = group_masks_y[:, None] & result_masks_x[None, :]
            scales = tl.load(scales_ptr + scale_offsets, scale_masks, 0.0)

        # Dequantize.
        iweights = (iweights - zeros) * scales
        iweights = iweights.to(result_ptr.type.element_ty)

        # Finally, store.
        tl.store(result_ptr + result_offsets, iweights, result_masks)


# qweights - [K     , M // 8], int32
# scales   - [K // G, M     ], float16
# zeros    - [K // G, M // 8], int32
def awq_dequantize_triton(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    block_size_x: int = 32,
    block_size_y: int = 32,
) -> torch.Tensor:
    assert qweight.ndim == 2 and scales.ndim == 2 and zeros.ndim == 2
    K = qweight.shape[0]
    X = qweight.shape[1]
    M = scales.shape[1]

    assert K > 0 and M > 0 and X > 0 and scales.shape[0] > 0
    assert M == X * 8, (
        f"scales.shape[1] ({M}) must equal qweight.shape[1] * 8 ({X * 8})"
    )
    assert K % scales.shape[0] == 0, (
        f"qweight.shape[0] ({K}) must be divisible by scales.shape[0] ({scales.shape[0]})"
    )
    group_size = K // scales.shape[0]
    assert scales.shape[0] == K // group_size and scales.shape[1] == M
    assert zeros.shape[0] == K // group_size and zeros.shape[1] == M // 8
    assert group_size <= K
    assert group_size in AWQ_TRITON_SUPPORTED_GROUP_SIZES or group_size == K
    assert block_size_x > 0 and (block_size_x & (block_size_x - 1)) == 0
    assert block_size_y > 0 and (block_size_y & (block_size_y - 1)) == 0

    # Result tensor:
    # number of rows = same as input tensor
    # number of cols = 8 x input tensor num cols
    result = torch.empty(
        K,
        X * 8,
        device=qweight.device,
        dtype=scales.dtype,
    )

    Y = K  # num rows
    single_group_per_tile = (group_size >= block_size_y) and (
        group_size % block_size_y == 0
    )
    num_y_tiles = triton.cdiv(Y, block_size_y)
    grid_stride_y = num_y_tiles > 65535

    grid = lambda META: (
        triton.cdiv(X, META["BLOCK_SIZE_X"]),
        min(triton.cdiv(Y, META["BLOCK_SIZE_Y"]), 65535),
    )
    awq_dequantize_kernel[grid](
        qweight,
        scales,
        zeros,
        group_size,
        result,
        X,
        Y,
        qweight.stride(0),
        qweight.stride(1),
        scales.stride(0),
        scales.stride(1),
        zeros.stride(0),
        zeros.stride(1),
        BLOCK_SIZE_X=block_size_x,
        BLOCK_SIZE_Y=block_size_y,
        SINGLE_GROUP_PER_TILE=single_group_per_tile,
        GRID_STRIDE_Y=grid_stride_y,
    )

    return result


def awq_dequantize_decomposition(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
) -> torch.Tensor:
    qweight_tmp = qweight
    qzeros_tmp = zeros
    qweight_list = []
    qzeros_list = []
    shifts = [0, 4, 1, 5, 2, 6, 3, 7]
    for i in range(0, 8):
        shift_num = shifts[i] * 4
        qzeros_list.append((qzeros_tmp.reshape(-1, 1) >> shift_num) & 0xF)
        qweight_list.append((qweight_tmp.reshape(-1, 1) >> shift_num) & 0xF)
    qzeros_tmp = (
        torch.cat(qzeros_list, dim=-1).reshape(qzeros_tmp.shape[0], -1).to(scales.dtype)
    )
    qweight_tmp = (
        torch.cat(qweight_list, dim=-1)
        .reshape(qweight_tmp.shape[0], -1)
        .to(scales.dtype)
    )
    res = (
        qweight_tmp.reshape(qzeros_tmp.shape[0], -1, qzeros_tmp.shape[1])
        - qzeros_tmp.unsqueeze(1)
    ) * scales.unsqueeze(1)
    return res.reshape(qweight_tmp.shape[0], -1)
