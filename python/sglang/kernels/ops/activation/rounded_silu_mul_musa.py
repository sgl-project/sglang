"""MUSA rounded SwiGLU for a packed gate/up tensor."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rounded_silu_mul(
    x,
    out,
    hidden,
    xs0,
    xs1,
    ys0,
    ys1,
    limit,
    CLAMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * xs0 + col * xs1
    gate = tl.load(x + offset, col < hidden, other=0).to(tl.float32)
    up = tl.load(x + offset + hidden * xs1, col < hidden, other=0).to(tl.float32)
    dtype: tl.constexpr = x.dtype.element_ty
    if CLAMP:
        bound = limit.to(dtype).to(tl.float32)
        gate = tl.where(gate > bound, bound, gate)
        up = tl.where(up < -bound, -bound, tl.where(up > bound, bound, up))
    # muDNN rounds the sigmoid before the gate multiply, and SiLU before up.
    sigmoid = tl.sigmoid(gate).to(dtype).to(tl.float32)
    silu = (gate * sigmoid).to(dtype).to(tl.float32)
    tl.store(out + row * ys0 + col * ys1, silu * up, col < hidden)


def rounded_silu_mul(
    input: torch.Tensor, out: torch.Tensor, clamp_limit: float
) -> None:
    if out.device != input.device or out.dtype != input.dtype:
        raise ValueError("rounded SiLU output must match the input device and dtype")
    rows, hidden = out.shape
    if input.shape != (rows, 2 * hidden):
        raise ValueError("expected packed gate/up input with twice the output width")
    if not out.numel():
        return
    block = min(triton.next_power_of_2(hidden), 1024)
    with torch.musa.device(input.device):
        _rounded_silu_mul[(rows, triton.cdiv(hidden, block))](
            input,
            out,
            hidden,
            *input.stride(),
            *out.stride(),
            float(clamp_limit),
            CLAMP=clamp_limit > 0,
            BLOCK=block,
        )
