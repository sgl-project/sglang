"""``out = silu(input[..., :d]) * input[..., d:]`` in Triton, any leading dims. Rounds where ``forward_native`` and
sgl-kernel do: ``silu(gate)`` to the input dtype, then the product in FP32 to the input dtype."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _silu_and_mul_kernel(X, OUT, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < D
    gate = tl.load(X + row * 2 * D + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(X + row * 2 * D + D + cols, mask=mask, other=0.0).to(tl.float32)
    silu = (gate / (1.0 + tl.exp(-gate))).to(OUT.dtype.element_ty).to(tl.float32)
    out = silu * up
    tl.store(OUT + row * D + cols, out.to(OUT.dtype.element_ty), mask=mask)


def silu_and_mul_triton(
    input: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    d = input.shape[-1] // 2
    x = input.contiguous()
    if out is None:
        out = torch.empty(
            (*input.shape[:-1], d), dtype=input.dtype, device=input.device
        )
    rows = x.numel() // (2 * d) if d else 0
    if rows == 0:
        return out
    block = min(triton.next_power_of_2(d), 2048)
    _silu_and_mul_kernel[(rows, triton.cdiv(d, block))](
        x, out, D=d, BLOCK=block, num_warps=4
    )
    return out
