"""Dynamic per-row FP8 (e4m3) quantization with one float32 scale per row.

The SM90 humming MoE input format. humming's CUDA process_input takes longer on the serving
shapes and rounds the scale differently, so its bytes are not these.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_row_quant_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    rows,
    stride_x,
    stride_q,
    N: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    ROWS: tl.constexpr,
):
    """ROWS rows per program, each as two column tiles, [0, BLOCK_A) and [BLOCK_A, N) padded to
    BLOCK_B, so a row of 5120 runs 4096 + 1024 lanes instead of 8192."""
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_ok = row < rows
    cols_a = tl.arange(0, BLOCK_A)
    mask_a = row_ok[:, None] & (cols_a < N)[None, :]
    a = tl.load(
        x_ptr + row[:, None] * stride_x + cols_a[None, :], mask=mask_a, other=0.0
    ).to(tl.float32)
    absmax = tl.max(tl.abs(a), axis=1)
    if BLOCK_B > 0:
        cols_b = BLOCK_A + tl.arange(0, BLOCK_B)
        mask_b = row_ok[:, None] & (cols_b < N)[None, :]
        b = tl.load(
            x_ptr + row[:, None] * stride_x + cols_b[None, :], mask=mask_b, other=0.0
        ).to(tl.float32)
        absmax = tl.maximum(absmax, tl.max(tl.abs(b), axis=1))
    absmax = tl.maximum(absmax, 1e-30)
    scale = absmax / 448
    inv_scale = 1 / scale
    q_row = q_ptr + row[:, None] * stride_q
    tl.store(
        q_row + cols_a[None, :], (a * inv_scale[:, None]).to(tl.float8e4nv), mask=mask_a
    )
    if BLOCK_B > 0:
        tl.store(
            q_row + cols_b[None, :],
            (b * inv_scale[:, None]).to(tl.float8e4nv),
            mask=mask_b,
        )
    tl.store(scale_ptr + row, scale, mask=row_ok)


def fp8_row_quant(
    x: torch.Tensor, *, out: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """x [M, N] bf16 / fp16 / fp32 -> (q [M, N] float8_e4m3fn, scale [M, 1] float32)."""
    assert x.dim() == 2 and x.stride(-1) == 1
    assert x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    rows, n = x.shape
    if out is None:
        out = torch.empty((rows, n), dtype=torch.float8_e4m3fn, device=x.device)
    assert out.shape == (rows, n) and out.dtype == torch.float8_e4m3fn
    assert out.stride(-1) == 1
    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows == 0:
        return out, scale
    block_a = 1 << (n.bit_length() - 1)
    block_b = triton.next_power_of_2(n - block_a) if n > block_a else 0
    # Rows of at least 2048 lanes take a program each; shorter rows are packed to at most 4096 lanes.
    # Arbitrary; checked on H20 only at 5120 / 576 / 288 columns.
    rows_per_program = 1 << max(0, (4096 // (block_a + block_b)).bit_length() - 1)
    _fp8_row_quant_kernel[(triton.cdiv(rows, rows_per_program),)](
        x,
        out,
        scale,
        rows,
        x.stride(0),
        out.stride(0),
        N=n,
        BLOCK_A=block_a,
        BLOCK_B=block_b,
        ROWS=rows_per_program,
        num_warps=8 if block_a + block_b >= 2048 else 4,
    )
    return out, scale
