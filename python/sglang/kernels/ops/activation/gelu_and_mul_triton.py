import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_hip

_is_hip = is_hip()


# gelu on first half of vector
@triton.jit
def gelu_and_mul_kernel(
    out_hidden_states_ptr,  # (bs, hidden_dim)
    hidden_states_ptr,  # (bs, hidden_dim * 2)
    stride_out_row,
    stride_out_col,
    stride_in_row,
    stride_in_col,
    hidden_dim: tl.constexpr,  # the output hidden_dim
    BLOCK_SIZE: tl.constexpr,
    UNIT_COL_STRIDE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)

    input_row_ptr = hidden_states_ptr + pid * stride_in_row
    output_row_ptr = out_hidden_states_ptr + pid * stride_out_row

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < hidden_dim  # shared for input1, input3, output

    if UNIT_COL_STRIDE:
        x1 = tl.load(input_row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(input_row_ptr + hidden_dim + offs, mask=mask, other=0.0).to(
            tl.float32
        )
    else:
        offs_i64 = offs.to(tl.int64)
        x1 = tl.load(input_row_ptr + offs_i64 * stride_in_col, mask=mask, other=0.0).to(
            tl.float32
        )
        x3 = tl.load(
            input_row_ptr + (hidden_dim + offs_i64) * stride_in_col,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

    # gelu
    # cast down before mul to better match training?
    gelu_x1 = 0.5 * (1.0 + tl.erf(x1 * 0.7071067811865475)) * x1
    out = x3 * gelu_x1.to(hidden_states_ptr.dtype.element_ty)

    if UNIT_COL_STRIDE:
        tl.store(output_row_ptr + offs, out, mask=mask)
    else:
        tl.store(output_row_ptr + offs_i64 * stride_out_col, out, mask=mask)


def gelu_and_mul_triton(hidden_states):
    assert hidden_states.ndim == 2, f"Expected 2D input, got {hidden_states.shape=}"
    bs, in_hidden_dim = hidden_states.shape
    assert in_hidden_dim % 2 == 0, f"Expected even last dimension, got {in_hidden_dim}"
    hidden_dim = in_hidden_dim // 2
    out_hidden_states = torch.empty(
        (bs, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
    )
    if bs == 0 or hidden_dim == 0:
        return out_hidden_states

    max_warps = 16 if _is_hip else 32
    config = {
        # 8 ele per thread (not tuned)
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(hidden_dim, 8 * 32)), max_warps), 4
        ),
    }
    so0, so1 = out_hidden_states.stride()
    si0, si1 = hidden_states.stride()
    unit_col_stride = so1 == 1 and si1 == 1

    gelu_and_mul_kernel[(bs,)](
        out_hidden_states,
        hidden_states,
        so0,
        so1,
        si0,
        si1,
        hidden_dim=hidden_dim,
        BLOCK_SIZE=triton.next_power_of_2(hidden_dim),
        UNIT_COL_STRIDE=unit_col_stride,
        **config,
    )
    return out_hidden_states
