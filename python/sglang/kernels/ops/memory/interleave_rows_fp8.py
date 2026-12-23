"""Restore CP token order for FP8 rows and their per-token scales."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["local_rows"])
def _cp_reorder_fp8_kernel(
    src_q,
    src_scale,
    dst_q,
    dst_scale,
    local_rows,
    WIDTH: tl.constexpr,
    CP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    src_row = (row % CP_SIZE) * local_rows + row // CP_SIZE
    value = tl.load(src_q + src_row * WIDTH + cols, cols < WIDTH, 0)
    tl.store(dst_q + row * WIDTH + cols, value, cols < WIDTH)
    if tl.program_id(1) == 0:
        tl.store(dst_scale + row, tl.load(src_scale + src_row))


def interleave_rows_fp8(
    q: torch.Tensor,
    scale: torch.Tensor,
    cp_size: int,
    output_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Restore token order for FP8 bytes and their per-token FP32 scales.

    Match the forward CP reorder: trim to live rows in eager execution or keep
    physical padding for Graphs. Padding values are copied, never cleared.
    """
    assert q.is_cuda and q.ndim == 2 and q.dtype == torch.float8_e4m3fn
    assert scale.device == q.device and scale.dtype == torch.float32
    assert q.is_contiguous() and scale.is_contiguous()
    assert scale.shape == (q.shape[0], 1)
    assert cp_size > 0 and q.shape[0] % cp_size == 0
    assert 0 <= output_rows <= q.shape[0]
    output_q = q.new_empty((output_rows, q.shape[1]))
    output_scale = scale.new_empty((output_rows, 1))
    if output_rows and q.shape[1]:
        _cp_reorder_fp8_kernel[(output_rows, triton.cdiv(q.shape[1], 1024))](
            q.view(torch.uint8),
            scale,
            output_q.view(torch.uint8),
            output_scale,
            q.shape[0] // cp_size,
            q.shape[1],
            cp_size,
            1024,
            num_warps=4,
        )
    return output_q, output_scale
