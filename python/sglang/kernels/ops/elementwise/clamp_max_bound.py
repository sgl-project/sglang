"""``min(a.float(), bound).to(a.dtype)`` in one launch for BF16 ``a``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_max_bound_kernel(A, BOUND, OUT, N, stride_a, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(A + row * stride_a + offs, mask=mask, other=0.0).to(tl.float32)
    bound = tl.load(BOUND + offs, mask=mask, other=0.0)
    tl.store(OUT + row * N + offs, tl.minimum(a, bound).to(tl.bfloat16), mask=mask)


def clamp_max_bound_reference(a: torch.Tensor, bound: torch.Tensor) -> torch.Tensor:
    return torch.minimum(a.float(), bound).to(a.dtype)


def clamp_max_bound(a: torch.Tensor, bound: torch.Tensor) -> torch.Tensor:
    """Clamp each row of ``a`` [M, N] by the FP32 ``bound`` [N], reading ``a`` in
    place (row stride allowed). Other layouts and dtypes use the eager ops."""
    if (
        a.dtype != torch.bfloat16
        or not a.is_cuda
        or a.dim() != 2
        or a.stride(-1) != 1
        or bound.dtype != torch.float32
        or bound.shape != a.shape[-1:]
        or not bound.is_contiguous()
    ):
        return clamp_max_bound_reference(a, bound)
    m, n = a.shape
    out = torch.empty(m, n, dtype=torch.bfloat16, device=a.device)
    if m:
        _clamp_max_bound_kernel[(m,)](
            a, bound, out, n, a.stride(0), BLOCK=triton.next_power_of_2(n), num_warps=1
        )
    return out
