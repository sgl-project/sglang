# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""General NPU DCP output/LSE pack and combine kernels (BF16, FP16, FP32).

Ported from vllm-ascend's ``dcp_a2a`` / ``dcp_a2a_batched`` kernels for shapes
and dtypes outside the bit-preserving INT32 fast path (FP16, FP32, or
non-power-of-two DCP sizes, head counts, or head dimensions). Encodes FP32 LSE
exact IEEE-754 fields across 4 BF16/FP16 lanes so all-to-all stays in the
native activation dtype.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.attention.npu_dcp.triton_utils import (
    get_element,
    get_npu_vectorcore_num,
    is_triton_ascend_available,
    tl,
    triton,
)


def _lse_pack_dim(output_dtype: torch.dtype) -> int:
    if output_dtype in (torch.bfloat16, torch.float16):
        return 4
    if output_dtype == torch.float32:
        return 1
    raise TypeError(
        "NPU DCP output/LSE pack supports bfloat16, float16, or float32, "
        f"got {output_dtype}."
    )


if triton is not None:

    @triton.jit
    def _encode_lse_fields(lse):
        # Every integer in [-255, 255] is exact in both BF16 and FP16.
        bits = lse.to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 255
        fraction = bits & 0x7FFFFF
        finite = exponent.to(tl.float32) < 255.0
        significand = fraction | tl.where(exponent == 0, 0, 0x800000)
        significand = tl.where(finite, significand, 0)
        code = tl.maximum(exponent.to(tl.float32), 1.0) + 1.0
        code = tl.where((bits >> 31) == 0, code, -code)
        code = tl.where((bits & 0x7FFFFFFF) == 0, 128.0, code)
        code = tl.where(finite, code, 0.0)
        return (
            code,
            ((significand >> 16) & 255).to(tl.float32),
            ((significand >> 8) & 255).to(tl.float32),
            (significand & 255).to(tl.float32),
        )

    @triton.jit
    def _decode_lse_fields(code, hi, mid, lo):
        significand = hi * 65536.0 + mid * 256.0 + lo
        abs_code = tl.where(code < 0.0, -code, code)
        bits = (tl.maximum(abs_code.to(tl.int32) - 2, 0) << 23) + significand.to(
            tl.int32
        )
        magnitude = tl.where(significand != 0.0, bits, 0).to(tl.float32, bitcast=True)
        lse = tl.where(code < 0.0, -magnitude, magnitude)
        valid = (
            (code != 0.0)
            & (lse == lse)
            & (lse != float("inf"))
            & (lse != -float("inf"))
        )
        return lse, valid

    @triton.jit
    def _pack_dcp_output_lse_kernel(
        output_ptr,
        lse_ptr,
        sum_ptr,
        send_ptr,
        output_stride_t,
        output_stride_h,
        output_stride_d,
        lse_stride_t,
        lse_stride_h,
        sum_stride_t,
        sum_stride_h,
        send_stride_rank,
        send_stride_h,
        send_stride_t,
        send_stride_d,
        local_heads,
        head_dim,
        num_heads,
        total_rows,
        LSE_PACK_DIM: tl.constexpr,
        FROM_STATS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        program_idx = tl.program_id(0)
        num_programs = tl.num_programs(0)
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim

        for linear_idx in range(program_idx, total_rows, num_programs):
            token_idx = (linear_idx // num_heads).to(tl.int64)
            head_idx = (linear_idx % num_heads).to(tl.int64)
            rank_idx = head_idx // local_heads
            local_head_idx = head_idx % local_heads

            send_base = (
                rank_idx * send_stride_rank
                + local_head_idx * send_stride_h
                + token_idx * send_stride_t
            )
            output_offsets = (
                token_idx * output_stride_t
                + head_idx * output_stride_h
                + d_offsets * output_stride_d
            )
            output = tl.load(output_ptr + output_offsets, mask=d_mask, other=0.0)
            tl.store(
                send_ptr + send_base + d_offsets * send_stride_d, output, mask=d_mask
            )

            lse = tl.load(
                lse_ptr + token_idx * lse_stride_t + head_idx * lse_stride_h
            ).to(tl.float32)
            if FROM_STATS:
                total = tl.load(
                    sum_ptr + token_idx * sum_stride_t + head_idx * sum_stride_h
                ).to(tl.float32)
                lse = lse + tl.log(total)

            if LSE_PACK_DIM == 1:
                tl.store(
                    send_ptr + send_base + head_dim * send_stride_d,
                    lse.to(send_ptr.dtype.element_ty),
                )
            else:
                code, hi, mid, lo = _encode_lse_fields(lse)
                out_ty = send_ptr.dtype.element_ty
                tl.store(
                    send_ptr + send_base + head_dim * send_stride_d, code.to(out_ty)
                )
                tl.store(
                    send_ptr + send_base + (head_dim + 1) * send_stride_d, hi.to(out_ty)
                )
                tl.store(
                    send_ptr + send_base + (head_dim + 2) * send_stride_d,
                    mid.to(out_ty),
                )
                tl.store(
                    send_ptr + send_base + (head_dim + 3) * send_stride_d, lo.to(out_ty)
                )

    @triton.jit
    def _pack_dcp_output_lse_batched_kernel(
        output_ptr,
        lse_ptr,
        sum_ptr,
        send_ptr,
        output_stride_t,
        output_stride_h,
        output_stride_d,
        lse_stride_t,
        lse_stride_h,
        sum_stride_t,
        sum_stride_h,
        send_stride_rank,
        send_stride_h,
        send_stride_t,
        send_stride_d,
        local_heads,
        head_dim,
        num_heads,
        total_rows,
        LSE_PACK_DIM: tl.constexpr,
        FROM_STATS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        OUTPUT_HEAD_MAJOR: tl.constexpr,
    ):
        program_idx = tl.program_id(0)
        num_programs = tl.num_programs(0)
        d_offsets = tl.arange(0, BLOCK_D)[None, :]

        if OUTPUT_HEAD_MAJOR:
            num_tokens = total_rows // num_heads
            token_tiles = tl.cdiv(num_tokens, BLOCK_ROWS)
            tiles = token_tiles * num_heads
        else:
            tiles = tl.cdiv(total_rows, BLOCK_ROWS)

        for tile in range(program_idx, tiles, num_programs):
            if OUTPUT_HEAD_MAJOR:
                # Keep each tile inside one head so source and dest strides stay affine.
                head_idx = (tile // token_tiles).to(tl.int64)
                token_idx = (tile % token_tiles) * BLOCK_ROWS + tl.arange(
                    0, BLOCK_ROWS
                )[:, None]
                row_mask = token_idx < num_tokens
                token_idx = token_idx.to(tl.int64)
                send_base = (head_idx * num_tokens + token_idx) * send_stride_t
            else:
                linear_idx = tile * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
                row_mask = linear_idx < total_rows
                token_idx = (linear_idx // num_heads).to(tl.int64)
                head_idx = (linear_idx % num_heads).to(tl.int64)
                rank_idx = head_idx // local_heads
                local_head_idx = head_idx % local_heads
                send_base = (
                    rank_idx * send_stride_rank
                    + local_head_idx * send_stride_h
                    + token_idx * send_stride_t
                )

            output_offsets = (
                token_idx * output_stride_t
                + head_idx * output_stride_h
                + d_offsets * output_stride_d
            )
            d_mask = (d_offsets < head_dim) & row_mask
            output = tl.load(output_ptr + output_offsets, mask=d_mask, other=0.0)
            tl.store(
                send_ptr + send_base + d_offsets * send_stride_d, output, mask=d_mask
            )

            lse = tl.load(
                lse_ptr + token_idx * lse_stride_t + head_idx * lse_stride_h,
                mask=row_mask,
                other=0.0,
            ).to(tl.float32)
            if FROM_STATS:
                total = tl.load(
                    sum_ptr + token_idx * sum_stride_t + head_idx * sum_stride_h,
                    mask=row_mask,
                    other=1.0,
                ).to(tl.float32)
                lse = lse + tl.log(total)

            if LSE_PACK_DIM == 1:
                tl.store(
                    send_ptr + send_base + head_dim * send_stride_d,
                    lse.to(send_ptr.dtype.element_ty),
                    mask=row_mask,
                )
            else:
                code, hi, mid, lo = _encode_lse_fields(lse)
                out_ty = send_ptr.dtype.element_ty
                tl.store(
                    send_ptr + send_base + head_dim * send_stride_d,
                    code.to(out_ty),
                    mask=row_mask,
                )
                tl.store(
                    send_ptr + send_base + (head_dim + 1) * send_stride_d,
                    hi.to(out_ty),
                    mask=row_mask,
                )
                tl.store(
                    send_ptr + send_base + (head_dim + 2) * send_stride_d,
                    mid.to(out_ty),
                    mask=row_mask,
                )
                tl.store(
                    send_ptr + send_base + (head_dim + 3) * send_stride_d,
                    lo.to(out_ty),
                    mask=row_mask,
                )

    @triton.jit
    def _fused_dcp_lse_combine_head_scatter_kernel(
        recv_ptr,
        output_ptr,
        recv_stride_rank,
        recv_stride_h,
        recv_stride_t,
        recv_stride_d,
        output_stride_t,
        output_stride_h,
        output_stride_d,
        head_dim,
        num_heads,
        total_rows,
        DCP_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        # Single-row tile matches Ascend A2/A3 vector-core gather lowering.
        BLOCK_RANKS: tl.constexpr = triton.next_power_of_2(DCP_SIZE)
        ranks = tl.arange(0, BLOCK_RANKS)
        rank_offsets = tl.minimum(ranks, DCP_SIZE - 1) * recv_stride_rank
        features = tl.arange(0, BLOCK_D)
        feature_mask = features < head_dim

        program = tl.program_id(0)
        programs = tl.num_programs(0)
        quotient = total_rows // programs
        remainder = total_rows % programs
        first = program * quotient + tl.minimum(program, remainder)
        stop = first + quotient + (program < remainder).to(tl.int32)

        for row in range(first, stop):
            token = (row // num_heads).to(tl.int64)
            head = (row % num_heads).to(tl.int64)
            base = head * recv_stride_h + token * recv_stride_t
            addresses = rank_offsets + base
            packed = tl.load(
                recv_ptr
                + addresses[:, None]
                + (head_dim + tl.arange(0, 4)[None, :]) * recv_stride_d,
                mask=(ranks < DCP_SIZE)[:, None],
                other=0.0,
            ).to(tl.float32)
            even, odd = tl.split(tl.reshape(packed, (BLOCK_RANKS, 2, 2)))
            code, mid = tl.split(even)
            hi, lo = tl.split(odd)

            lses, decoded_valid = _decode_lse_fields(code, hi, mid, lo)
            valid = (ranks < DCP_SIZE) & decoded_valid
            maximum = tl.max(tl.where(valid, lses, -float("inf")), axis=0)
            maximum = tl.where(maximum != -float("inf"), maximum, 0.0)
            weights = tl.where(valid, tl.exp(lses - maximum), 0.0)
            denominator = tl.sum(weights, axis=0)

            numerator = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for rank in tl.static_range(DCP_SIZE):
                weight = get_element(weights, (rank,))
                finite = get_element(valid, (rank,))
                offsets = rank * recv_stride_rank + base + features * recv_stride_d
                values = tl.load(
                    recv_ptr + offsets, mask=feature_mask, other=0.0
                ).to(tl.float32)
                numerator += tl.where(finite, values, 0.0) * weight

            scale = tl.where(denominator > 0.0, denominator, 1.0)
            output_base = token * output_stride_t + head * output_stride_h
            tl.store(
                output_ptr + output_base + features * output_stride_d,
                (numerator / scale).to(output_ptr.dtype.element_ty),
                mask=feature_mask,
            )

    @triton.jit
    def _fused_dcp_lse_combine_kernel(
        recv_ptr,
        output_ptr,
        recv_stride_rank,
        recv_stride_h,
        recv_stride_t,
        recv_stride_d,
        output_stride_t,
        output_stride_h,
        output_stride_d,
        head_dim,
        num_heads,
        total_rows,
        DCP_SIZE: tl.constexpr,
        LSE_PACK_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        program_idx = tl.program_id(0)
        num_programs = tl.num_programs(0)
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim

        for linear_idx in range(program_idx, total_rows, num_programs):
            token_idx = (linear_idx // num_heads).to(tl.int64)
            head_idx = (linear_idx % num_heads).to(tl.int64)

            lse_max = -float("inf")
            for rank_idx in tl.static_range(DCP_SIZE):
                recv_base = (
                    rank_idx * recv_stride_rank
                    + head_idx * recv_stride_h
                    + token_idx * recv_stride_t
                )
                if LSE_PACK_DIM == 1:
                    lse = tl.load(recv_ptr + recv_base + head_dim * recv_stride_d).to(
                        tl.float32
                    )
                    valid_lse = (
                        (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
                    )
                else:
                    code = tl.load(recv_ptr + recv_base + head_dim * recv_stride_d).to(
                        tl.float32
                    )
                    hi = tl.load(
                        recv_ptr + recv_base + (head_dim + 1) * recv_stride_d
                    ).to(tl.float32)
                    mid = tl.load(
                        recv_ptr + recv_base + (head_dim + 2) * recv_stride_d
                    ).to(tl.float32)
                    lo = tl.load(
                        recv_ptr + recv_base + (head_dim + 3) * recv_stride_d
                    ).to(tl.float32)
                    lse, valid_lse = _decode_lse_fields(code, hi, mid, lo)
                lse_max = tl.maximum(lse_max, tl.where(valid_lse, lse, -float("inf")))

            safe_lse_max = tl.where(lse_max != -float("inf"), lse_max, 0.0)
            weight_sum = 0.0
            merged = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for rank_idx in tl.static_range(DCP_SIZE):
                recv_base = (
                    rank_idx * recv_stride_rank
                    + head_idx * recv_stride_h
                    + token_idx * recv_stride_t
                )
                if LSE_PACK_DIM == 1:
                    lse = tl.load(recv_ptr + recv_base + head_dim * recv_stride_d).to(
                        tl.float32
                    )
                    valid_lse = (
                        (lse == lse) & (lse != float("inf")) & (lse != -float("inf"))
                    )
                else:
                    code = tl.load(recv_ptr + recv_base + head_dim * recv_stride_d).to(
                        tl.float32
                    )
                    hi = tl.load(
                        recv_ptr + recv_base + (head_dim + 1) * recv_stride_d
                    ).to(tl.float32)
                    mid = tl.load(
                        recv_ptr + recv_base + (head_dim + 2) * recv_stride_d
                    ).to(tl.float32)
                    lo = tl.load(
                        recv_ptr + recv_base + (head_dim + 3) * recv_stride_d
                    ).to(tl.float32)
                    lse, valid_lse = _decode_lse_fields(code, hi, mid, lo)
                weight = tl.where(valid_lse, tl.exp(lse - safe_lse_max), 0.0)
                partial = tl.load(
                    recv_ptr + recv_base + d_offsets * recv_stride_d,
                    mask=d_mask,
                    other=0.0,
                ).to(tl.float32)
                partial = tl.where(valid_lse, partial, 0.0)
                merged += partial * weight
                weight_sum += weight

            denominator = tl.where(weight_sum > 0.0, weight_sum, 1.0)
            output_offsets = (
                token_idx * output_stride_t
                + head_idx * output_stride_h
                + d_offsets * output_stride_d
            )
            tl.store(
                output_ptr + output_offsets,
                (merged / denominator).to(output_ptr.dtype.element_ty),
                mask=d_mask,
            )


def pack_npu_dcp_output_lse(
    partial_output: torch.Tensor,
    softmax_lse: torch.Tensor,
    dcp_size: int,
    *,
    softmax_sum: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pack ``[T, H, D]`` partials and FP32 ``[T, H, 1]`` LSE for head-scatter A2A.

    Returns ``[dcp_size, H // dcp_size, T, D + lse_pack_dim]`` in
    ``partial_output.dtype``. Supports BF16, FP16, and FP32 outputs.
    """
    if not is_triton_ascend_available():
        raise RuntimeError(
            "pack_npu_dcp_output_lse requires Triton-Ascend with get_element support."
        )
    if partial_output.ndim != 3:
        raise ValueError(
            f"Expected 3D partial_output [T, H, D], got {tuple(partial_output.shape)}."
        )
    if softmax_lse.shape != (*partial_output.shape[:2], 1):
        raise ValueError(
            f"Expected softmax_lse {(*partial_output.shape[:2], 1)}, "
            f"got {tuple(softmax_lse.shape)}."
        )
    if softmax_lse.dtype != torch.float32:
        raise TypeError(f"Expected float32 softmax_lse, got {softmax_lse.dtype}.")
    if softmax_sum is not None and (
        softmax_sum.shape != softmax_lse.shape
        or softmax_sum.dtype != torch.float32
        or softmax_sum.device != partial_output.device
    ):
        raise ValueError("softmax_sum must match the FP32 softmax_max shape and device.")

    num_tokens, num_heads, head_dim = partial_output.shape
    if num_tokens <= 0 or num_heads <= 0 or head_dim <= 0:
        raise ValueError(
            f"Expected non-empty partial_output dimensions, got {tuple(partial_output.shape)}."
        )
    if dcp_size <= 0 or num_heads % dcp_size != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by dcp_size ({dcp_size})."
        )
    local_heads = num_heads // dcp_size
    lse_pack_dim = _lse_pack_dim(partial_output.dtype)
    send = torch.empty(
        (dcp_size, local_heads, num_tokens, head_dim + lse_pack_dim),
        dtype=partial_output.dtype,
        device=partial_output.device,
    )

    vector_cores = get_npu_vectorcore_num()
    total_rows = num_tokens * num_heads
    grid_size = min(total_rows, vector_cores)
    sum_input = softmax_lse if softmax_sum is None else softmax_sum
    from_stats = softmax_sum is not None
    block_d = triton.next_power_of_2(head_dim)

    # Batch rows once enough tiles exist to saturate all vector cores.
    batched = (
        partial_output.dtype == torch.bfloat16
        and head_dim <= 2048
        and total_rows >= 8 * vector_cores
        and (
            partial_output.stride(-1) == 1
            or (head_dim == 512 and num_tokens >= 128)
        )
    )
    if batched:
        block_rows = (
            32
            if head_dim == 512 and num_tokens >= 128 and partial_output.stride(-1) == 1
            else 8
        )
        _pack_dcp_output_lse_batched_kernel[(grid_size,)](
            partial_output,
            softmax_lse,
            sum_input,
            send,
            *partial_output.stride(),
            softmax_lse.stride(0),
            softmax_lse.stride(1),
            sum_input.stride(0),
            sum_input.stride(1),
            *send.stride(),
            local_heads,
            head_dim,
            num_heads,
            total_rows,
            LSE_PACK_DIM=lse_pack_dim,
            FROM_STATS=from_stats,
            BLOCK_D=block_d,
            BLOCK_ROWS=block_rows,
            OUTPUT_HEAD_MAJOR=head_dim == 512,
        )
    else:
        _pack_dcp_output_lse_kernel[(grid_size,)](
            partial_output,
            softmax_lse,
            sum_input,
            send,
            *partial_output.stride(),
            softmax_lse.stride(0),
            softmax_lse.stride(1),
            sum_input.stride(0),
            sum_input.stride(1),
            *send.stride(),
            local_heads,
            head_dim,
            num_heads,
            total_rows,
            LSE_PACK_DIM=lse_pack_dim,
            FROM_STATS=from_stats,
            BLOCK_D=block_d,
        )
    return send


def combine_npu_dcp_lse(
    recv: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """Combine head-scattered ``[dcp_size, local_heads, T, D + lse_pack_dim]`` partials."""
    if not is_triton_ascend_available():
        raise RuntimeError(
            "combine_npu_dcp_lse requires Triton-Ascend with get_element support."
        )
    if recv.ndim != 4 or not recv.is_contiguous():
        raise ValueError(
            f"combine_npu_dcp_lse expects a contiguous 4D tensor, got {tuple(recv.shape)}."
        )
    dcp_size, local_heads, num_tokens, packed_dim = recv.shape
    if dcp_size <= 0 or local_heads <= 0 or num_tokens <= 0 or head_dim <= 0:
        raise ValueError(
            f"Expected non-empty dimensions, got recv={tuple(recv.shape)}, head_dim={head_dim}."
        )
    lse_pack_dim = _lse_pack_dim(recv.dtype)
    if packed_dim != head_dim + lse_pack_dim:
        raise ValueError(
            f"Expected packed_dim={head_dim + lse_pack_dim}, got {packed_dim}."
        )

    output = torch.empty(
        (num_tokens, local_heads, head_dim),
        dtype=recv.dtype,
        device=recv.device,
    )
    vector_cores = get_npu_vectorcore_num()
    total_rows = num_tokens * local_heads
    grid_size = min(total_rows, vector_cores)
    block_d = triton.next_power_of_2(head_dim)

    if dcp_size >= 2 and recv.dtype == torch.bfloat16 and head_dim <= 512:
        _fused_dcp_lse_combine_head_scatter_kernel[(grid_size,)](
            recv,
            output,
            *recv.stride(),
            *output.stride(),
            head_dim,
            local_heads,
            total_rows,
            DCP_SIZE=dcp_size,
            BLOCK_D=block_d,
            multibuffer=False,
        )
    else:
        _fused_dcp_lse_combine_kernel[(grid_size,)](
            recv,
            output,
            *recv.stride(),
            *output.stride(),
            head_dim,
            local_heads,
            total_rows,
            DCP_SIZE=dcp_size,
            LSE_PACK_DIM=lse_pack_dim,
            BLOCK_D=block_d,
        )
    return output
