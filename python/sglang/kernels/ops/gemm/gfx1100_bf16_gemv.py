"""BF16 projections for small decode batches on Radeon gfx1100."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# Measured Qwen4 projection weights (out_features, in_features).
_SHAPES = {
    (64, 2048),
    (260, 8192),
    (512, 2048),
    (1024, 2048),
    (2048, 512),
    (2048, 4096),
    (8192, 256),
    (8192, 2048),
    (9344, 2048),
    (12288, 2048),
    (248320, 2048),
}


@triton.jit
def _gemv(
    X,
    W,
    Y,
    N,
    K: tl.constexpr,
    M: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Share a tile of weight rows across the batch and reduce K in registers.
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    batch = tl.arange(0, BM)
    acc = tl.full((BM, BN, BK), 0.0, tl.float32)
    for block in tl.static_range(K // BK):
        cols = block * BK + tl.arange(0, BK)
        w = tl.load(W + rows[:, None] * K + cols[None, :])
        x = tl.load(X + batch[:, None] * K + cols[None, :], batch[:, None] < M, 0.0)
        acc += x[:, None, :].to(tl.float32) * w[None, :, :].to(tl.float32)
    tl.store(Y + batch[:, None] * N + rows[None, :], tl.sum(acc, 2), batch[:, None] < M)


def gfx1100_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if not (
        x.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.ndim == 2
        and 1 <= x.shape[0] <= 4
        and weight.shape in _SHAPES
        and x.shape[1] == weight.shape[1]
        and x.is_contiguous()
        and weight.is_contiguous()
        and not (x.requires_grad or weight.requires_grad)
    ):
        return F.linear(x, weight)
    m, k = x.shape
    n = weight.shape[0]
    y = x.new_empty((m, n))
    # Small N needs more workgroups. Limit registers for large K or four rows.
    bn = 1 if n < 1024 else 4
    warps = 4 if k >= 4096 or m > 2 else 2
    _gemv[(n // bn,)](
        x,
        weight,
        y,
        n,
        k,
        m,
        triton.next_power_of_2(m),
        bn,
        min(k, 1024),
        num_warps=warps,
    )
    return y
