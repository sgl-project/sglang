import torch
import triton
import triton.language as tl


@triton.jit
def _gate_up_swiglu(a, w, out, m, K: tl.constexpr, N: tl.constexpr):
    BM: tl.constexpr = 128
    BN: tl.constexpr = 256
    BK: tl.constexpr = 64
    GROUP: tl.constexpr = 8
    pid = tl.program_id(0)
    col_tiles: tl.constexpr = N // (BN // 2)
    first_m = pid // (GROUP * col_tiles) * GROUP
    group = tl.minimum(tl.cdiv(m, BM) - first_m, GROUP)
    within_group = pid % (GROUP * col_tiles)
    row = (first_m + within_group % group) * BM + tl.arange(0, BM)
    col_start = within_group // group * (BN // 2)
    col = col_start + tl.arange(0, BN // 2)
    lane = tl.arange(0, BN)
    weight_row = col_start + lane % (BN // 2) + lane // (BN // 2) * N
    acc = tl.full((BM, BN), 0, tl.float32)
    for block in range(K // BK):
        k = block * BK + tl.arange(0, BK)
        av = tl.load(a + row[:, None] * K + k[None, :], row[:, None] < m, 0)
        wv = tl.load(w + weight_row[None, :] * K + k[:, None])
        acc = tl.dot(av, wv, acc)

    gate, up = tl.split(tl.reshape(acc, (BM, 2, BN // 2)).permute(0, 2, 1))
    # Keep the standalone FP16 projection's rounding boundary.
    gate = gate.to(tl.float16).to(tl.float32)
    up = up.to(tl.float16).to(tl.float32)
    value = gate / (1 + tl.exp(-gate)) * up
    tl.store(out + row[:, None] * N + col[None, :], value, row[:, None] < m)


def dual_gemm_swiglu(x: torch.Tensor, gate_up_weight: torch.Tensor) -> torch.Tensor:
    """Hopper FP16 prefill, with contiguous [gate; up] weights of shape [7168, 1024]."""
    if (
        x.ndim != 2
        or x.shape[1] != 1024
        or gate_up_weight.shape != (7168, 1024)
        or x.dtype != torch.float16
        or gate_up_weight.dtype != x.dtype
        or not x.is_cuda
        or gate_up_weight.device != x.device
        or not x.is_contiguous()
        or not gate_up_weight.is_contiguous()
    ):
        raise ValueError("Triton dual GEMM needs dense CUDA FP16 Qwen3.5-0.8B tensors")
    m, k = x.shape
    n = gate_up_weight.shape[0] // 2
    out = x.new_empty((m, n))
    if m:
        _gate_up_swiglu[(triton.cdiv(m, 128) * (n // 128),)](
            x, gate_up_weight, out, m, k, n, num_warps=8, num_stages=3
        )
    return out
