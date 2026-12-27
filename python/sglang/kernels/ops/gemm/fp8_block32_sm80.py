"""FP8 [32, 32] block-scaled linear for GPUs without FP8 tensor cores (SM80-SM89).

The weight is e4m3 with power-of-two (UE8M0) scales per 32 x 32 block, as in the
DeepSeek-V4.1 checkpoints. It is decoded from bytes with integer ops (fp8_bytes) and
multiplied in BF16 with float32 accumulation. The activation is quantized and
dequantized per 32 values (e4m3, power-of-two scale; fp8_act_quant), the same values
the reference's FP8 activation quant gives, so this is W8A8 arithmetic on BF16 tensor
cores.

Two kernels, chosen by the number of rows M:
- M <= 2 (K >= 1024): a GEMV on CUDA cores, split over K;
- otherwise: a tiled GEMM that decodes the weight in the K loop, split over K for
  long K.

No kernel uses a float atomic add, so the output is the same from run to run, and a
row's output does not depend on the other rows of the batch. The GEMV (M <= 2) and the
split-K GEMM (M <= 48 for K >= 4096) sum in other orders than the GEMM, so a row's bits
can change where M crosses those bounds.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_act_quant import (
    fake_quant,
    quantize_activation,
)
from sglang.kernels.ops.quantization.fp8_bytes import load_fp8_block32

GEMV_M = 2  # from M = 3 on the tensor cores win
SMALL_M = 16
SPLIT_M = 48


@triton.jit
def _gemm_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    c_ptr,
    a_stride_m,
    a_stride_g,
    rows,
    n_size,
    k_size,
    groups,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QUANT: tl.constexpr,
    SPLIT: tl.constexpr,
):
    # The weight is [groups * n_size, k_size]; group g reads a[:, g] and writes
    # columns g * n_size onward.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    column = tl.program_id(1)
    per_group = (n_size + BN - 1) // BN
    group = column // per_group
    n = (column % per_group) * BN + tl.arange(0, BN)
    m_ok, n_ok = m < rows, n < n_size
    n_all = group * n_size + n
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in range(tl.program_id(2), k_size // BK, SPLIT):
        k = tile * BK + tl.arange(0, BK)
        a = tl.load(
            a_ptr + m[:, None] * a_stride_m + group * a_stride_g + k[None, :],
            mask=m_ok[:, None],
            other=0.0,
        )
        if QUANT:
            a = fake_quant(a, BM, BK)
        w = load_fp8_block32(w_ptr, s_ptr, n_all, n_ok, tile * BK, k_size, BN, BK)
        acc += tl.dot(a.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
    out = c_ptr + m[:, None] * (groups * n_size) + n_all[None, :]
    mask = m_ok[:, None] & n_ok[None, :]
    if SPLIT == 1:
        tl.store(out, acc.to(c_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(out + tl.program_id(2) * rows * (groups * n_size), acc, mask=mask)


@triton.jit
def _gemv_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    c_ptr,
    a_stride_m,
    a_stride_g,
    rows,
    total,
    n_size,
    k_size,
    groups,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QUANT: tl.constexpr,
    SPLIT: tl.constexpr,
):
    # No tl.dot, hence no shared memory: many programs run on each SM at once.
    m = tl.program_id(0)
    column = tl.program_id(1)
    per_group = (n_size + BN - 1) // BN
    group = column // per_group
    n = (column % per_group) * BN + tl.arange(0, BN)
    n_ok = n < n_size
    acc = tl.zeros((BN,), tl.float32)
    for tile in range(tl.program_id(2), k_size // BK, SPLIT):
        k = tile * BK + tl.arange(0, BK)
        a = tl.load(a_ptr + m * a_stride_m + group * a_stride_g + k[None, :])
        if QUANT:
            a = fake_quant(a, 1, BK)
        w = load_fp8_block32(
            w_ptr, s_ptr, group * n_size + n, n_ok, tile * BK, k_size, BN, BK
        )
        acc += tl.sum(w * a.to(tl.float32), axis=1)
    out = c_ptr + m * total + group * n_size + n
    if SPLIT == 1:
        tl.store(out, acc.to(c_ptr.dtype.element_ty), mask=n_ok)
    else:
        tl.store(out + tl.program_id(2) * rows * total, acc, mask=n_ok)


@triton.jit
def _reduce_kernel(part_ptr, out_ptr, size, SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    # The K-split partial sums, added in a fixed order.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < size
    acc = tl.zeros((BLOCK,), tl.float32)
    for part in range(0, SPLIT):
        acc += tl.load(part_ptr + part * size + i, mask=ok, other=0.0)
    tl.store(out_ptr + i, acc.to(tl.bfloat16), mask=ok)


def _reduce_partials(parts: torch.Tensor) -> torch.Tensor:
    split, rows, columns = parts.shape
    out = torch.empty(rows, columns, dtype=torch.bfloat16, device=parts.device)
    size = rows * columns
    _reduce_kernel[(triton.cdiv(size, 512),)](
        parts, out, size, SPLIT=split, BLOCK=512, num_warps=4
    )
    return out


def fp8_block32_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    groups: int = 1,
    quant: bool = True,
) -> torch.Tensor:
    """``x`` [M, K] (or [M, G, K]) times the e4m3 ``weight`` [G * N, K] -> [M, G * N] BF16.

    scale: float32 [cdiv(G * N, 32), K // 32], powers of two (UE8M0 values).
    groups: G weights side by side, group g reading ``x[:, g]`` (DeepSeek-V4 wo_a).
    quant: quantize the activation per 32 values first (FP8 activation quant).
    """
    total = weight.shape[0]
    if x.shape[0] == 0:
        return x.new_empty(0, total, dtype=torch.bfloat16)
    grouped = x.reshape(x.shape[0], groups, -1)
    if grouped.stride(-1) != 1:
        grouped = grouped.contiguous()
    rows, _, k_size = grouped.shape
    total, w_k = weight.shape
    n_size = total // groups
    assert w_k == k_size and k_size % 32 == 0 and total % groups == 0, (
        x.shape,
        weight.shape,
    )
    assert not quant or groups == 1
    assert weight.is_contiguous()
    # Callers that stack scales for DeepGEMM keep them column-major (DSpark's fused
    # commit kv projection); the kernels index them row-major.
    scale = scale.contiguous()
    assert scale.dtype == torch.float32, scale.dtype
    assert scale.shape == ((total + 31) // 32, k_size // 32), scale.shape

    weight_u8, scale_bits = weight.view(torch.uint8), scale.view(torch.int32)
    bk = 128 if k_size % 128 == 0 else 64 if k_size % 64 == 0 else 32
    if rows <= GEMV_M and k_size >= 1024:
        bn = 32
        split = max(1, k_size // bk // 4)
        if split == 1:
            out = torch.empty(rows, total, dtype=torch.bfloat16, device=x.device)
        else:
            out = torch.empty(split, rows, total, dtype=torch.float32, device=x.device)
        _gemv_kernel[(rows, groups * triton.cdiv(n_size, bn), split)](
            grouped,
            weight_u8,
            scale_bits,
            out,
            grouped.stride(0),
            grouped.stride(1),
            rows,
            total,
            n_size,
            k_size,
            groups,
            BN=bn,
            BK=bk,
            QUANT=quant,
            SPLIT=split,
            num_warps=4,
        )
        return out if split == 1 else _reduce_partials(out)

    bm, bn = (16 if rows <= SMALL_M else 32), 64
    if quant and rows > SMALL_M:
        # Large M: quantize once instead of once per N tile.
        grouped, quant = quantize_activation(grouped[:, 0]).unsqueeze(1), False
    # A long K is one serial loop per program: split it while there are programs to spare.
    split = 4 if rows <= SPLIT_M and k_size >= 4096 else 1
    if split == 1:
        out = torch.empty(rows, total, dtype=torch.bfloat16, device=x.device)
    else:
        out = torch.empty(split, rows, total, dtype=torch.float32, device=x.device)
    _gemm_kernel[(triton.cdiv(rows, bm), groups * triton.cdiv(n_size, bn), split)](
        grouped,
        weight_u8,
        scale_bits,
        out,
        grouped.stride(0),
        grouped.stride(1),
        rows,
        n_size,
        k_size,
        groups,
        BM=bm,
        BN=bn,
        BK=bk,
        QUANT=quant,
        SPLIT=split,
        num_warps=4,
    )
    return out if split == 1 else _reduce_partials(out)
