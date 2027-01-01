"""Ampere SM80 single-row BF16 GEMV.

Decode at M=1 is a weight-streaming workload. Each Triton program computes
``BLOCK_N`` output rows and reduces K in FP32. The activation vector is small
enough to stay in cache, while the weight rows are read contiguously.

The dispatch table is based on A100 80GB PCIe measurements against cuBLAS.
Other Ampere SKUs and shapes not explicitly covered by the table keep cuBLAS.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch

# Conservative A100 80GB PCIe envelope. N below 1536 and N around 6K were
# neutral or slower with the wrong tile, while very wide lm-head shapes were
# not measured. Other K values also stay on cuBLAS until tuned.
_MIN_N = 1536
_MAX_N = 16384


def _config(n: int, k: int) -> tuple[int, int, int, int] | None:
    """Return (BLOCK_N, BLOCK_K, num_warps, num_stages) from A100 sweeps."""
    if k not in (2048, 4096) or not (_MIN_N <= n <= _MAX_N):
        return None
    if k == 2048:
        if n < 5120 or n >= 12288:
            return (4, 512, 4, 2)
        return (8, 256, 4, 2)
    if n < 4096 or n >= 12288:
        return (4, 512, 4, 2)
    return (8, 256, 4, 2)


def use_sm80_bf16_gemv(m: int, n: int, k: int) -> bool:
    """Whether this shape is in the measured A100 dispatch envelope.

    The backend is installed only for SM80 8.0 during BF16 GEMM initialization.
    The dispatcher checks full eligibility; the launcher validates direct calls.
    """
    return m == 1 and current_arch().is_sm(8, 0) and _config(n, k) is not None


@triton.jit
def _sm80_bf16_gemv_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NEEDS_N_MASK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k0 in tl.static_range(0, K, BLOCK_K):
        k = k0 + offs_k
        if NEEDS_N_MASK:
            x = tl.load(x_ptr + k).to(tl.float32)
            w = tl.load(
                w_ptr + offs_n[:, None] * K + k[None, :],
                mask=offs_n[:, None] < N,
                other=0.0,
            ).to(tl.float32)
        else:
            x = tl.load(x_ptr + k).to(tl.float32)
            w = tl.load(w_ptr + offs_n[:, None] * K + k[None, :]).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)

    if NEEDS_N_MASK:
        tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=offs_n < N)
    else:
        tl.store(y_ptr + offs_n, acc.to(tl.bfloat16))


def sm80_bf16_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``y[1, N] = x[1, K] @ weight[N, K].T`` in BF16/FP32.

    Unlike cuBLAS GEMV, the reduction order differs, so this is not bit-exact.
    Callers that can fall back to another GEMM should check eligibility before
    calling; this launcher rejects an invalid direct call instead of relying on
    unchecked Triton memory accesses.
    """
    if x.ndim != 2 or x.shape[0] != 1 or weight.ndim != 2:
        raise ValueError(
            "SM80 BF16 GEMV expects x shape (1, K) and weight shape (N, K), "
            f"got {tuple(x.shape)} and {tuple(weight.shape)}"
        )
    if x.shape[1] != weight.shape[1]:
        raise ValueError(
            "SM80 BF16 GEMV requires matching x/weight K dimensions, "
            f"got x.shape={tuple(x.shape)}, weight.shape={tuple(weight.shape)}"
        )
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("SM80 BF16 GEMV requires BF16 x and weight")
    if not x.is_cuda or x.device != weight.device:
        raise ValueError("SM80 BF16 GEMV requires x and weight on the same CUDA device")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("SM80 BF16 GEMV requires contiguous x and weight")
    if x.data_ptr() % 16 != 0 or weight.data_ptr() % 16 != 0:
        raise ValueError("SM80 BF16 GEMV requires 16-byte-aligned x and weight")

    n, k = weight.shape
    config = _config(n, k)
    if config is None:
        raise ValueError(f"unsupported SM80 GEMV shape: N={n}, K={k}")
    block_n, block_k, num_warps, num_stages = config
    out = torch.empty((1, n), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(n, block_n),)
    _sm80_bf16_gemv_kernel[grid](
        x,
        weight,
        out,
        N=n,
        K=k,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NEEDS_N_MASK=n % block_n != 0,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
