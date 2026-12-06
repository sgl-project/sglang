"""FP8 [32, 32] block-scaled linear for GPUs without FP8 tensor cores (SM80-SM89).

The weight is e4m3 with power-of-two (UE8M0) scales per 32 x 32 block, as in the
DeepSeek-V4.1 checkpoints. It is decoded from bytes with integer ops (fp8_bytes) and
multiplied in BF16 with float32 accumulation. The activation is quantized and
dequantized per 32 values (e4m3, power-of-two scale), the same values the reference's
FP8 activation quant gives, so this is W8A8 arithmetic on BF16 tensor cores.

Three kernels, chosen by the number of rows M:
- M <= 2 (K >= 1024): a GEMV on CUDA cores, split over K;
- small M: a tiled GEMM that decodes the weight in the K loop, split over K for long K;
- prefill (a few hundred rows on, per shape): the weight is decoded once per call to
  BF16 and a plain tiled GEMM reads it. From 64 rows on it gives the same bits as the
  GEMM above, so the switch does not make a row's result depend on the batch.

No kernel uses a float atomic add, so the output is the same from run to run, and a
row's output does not depend on the other rows of the batch. The GEMV (M <= 2) and the
split-K GEMM (M <= 48 for K >= 4096) sum in other orders than the GEMM, so a row's bits
can change where M crosses those bounds.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_bytes import (
    load_fp8_block32,
    load_fp8_block32_bf16,
)

GEMV_M = 2  # from M = 3 on the tensor cores win
SMALL_M = 16
SPLIT_M = 48
# Decode-size launch settings per weight shape (N, K) and row tile BM:
# (BN, num_warps, num_stages); others get (64, 4, Triton's default). These are the
# DeepSeek-V4.1 TP4 shapes, from a sweep at M = 6 and 24 on A100, restricted to settings
# that keep every output's summation order, hence bit-identical results.
_TUNED = {
    (1792, 5120): {16: (64, 8, 3), 32: (64, 4, 2)},  # wqkv_a
    (8192, 1280): {16: (64, 8, 1), 32: (64, 4, 2)},  # wq_b
    (2048, 4096): {16: (32, 4, 3), 32: (64, 4, 2)},  # wo_a: 2 groups x o_lora 1024
    (5120, 2048): {16: (64, 8, 3)},  # wo_b
    (1152, 5120): {16: (64, 8, 3), 32: (16, 4, 3)},  # shared expert gate_up
    (5120, 576): {16: (32, 4, 3)},  # shared expert down
}
# The same for the packed decode: (BN, num_warps, num_stages, quantize first).
# "Quantize first" runs _quant_kernel once instead of quantizing in every program
# (same values); for BM = 32 that is always done.
_TUNED_PACKED = {
    (1792, 5120): {16: (32, 4, 3, True), 32: (16, 4, 4)},
    (8192, 1280): {16: (32, 4, 3, True), 32: (64, 4, 2)},
    (2048, 4096): {16: (32, 4, 3, False), 32: (64, 4, 2)},
    (5120, 2048): {16: (32, 4, 3, True), 32: (64, 8, 3)},
    (1152, 5120): {16: (64, 8, 3, False), 32: (16, 4, 3)},
    (5120, 576): {16: (32, 4, 4, True), 32: (64, 4, 4)},
}
# Prefill settings per weight shape (N, K): the row count from which the decode-once
# path is faster, then (BM, BN, BK, num_warps, num_stages) for M >= 2048 and below.
# Any tile setting gives the same bits (the K order is fixed by the MMA operand
# layout); these are the fastest at M = 4096 / 1024 on A100.
_PREFILL_TILES = {
    (1792, 5120): (256, (64, 128, 64, 4, 2), (64, 64, 64, 4, 3)),
    (8192, 1280): (288, (128, 64, 64, 8, 3), (64, 128, 64, 4, 2)),
    (2048, 4096): (256, (128, 64, 64, 8, 3), (64, 64, 64, 4, 2)),
    (5120, 2048): (288, (128, 64, 64, 8, 3), (64, 128, 64, 4, 2)),
    (1152, 5120): (512, (64, 128, 64, 4, 2), (64, 64, 64, 4, 2)),
    (5120, 576): (1024, (64, 128, 64, 4, 2), (64, 128, 64, 8, 2)),
}
_DEFAULT_PREFILL = (512, (64, 128, 64, 4, 2), (64, 64, 64, 4, 2))
# Up to this many rows the activation quant runs on 4 x 128 tiles: twice the programs
# of 16 x 256. Each 32-value group is quantized on its own, so the tile can't change
# the bits.
QUANT_SMALL_ROWS = 64


def packed_decode_fits(scale: torch.Tensor) -> bool:
    """Whether the packed BF16 weight decode applies: every scale at most 2**7.
    Syncs, so call it once at load time."""
    return bool((scale <= 2.0**7).all())


@triton.jit
def fake_quant(x, ROWS: tl.constexpr, COLS: tl.constexpr):
    """Quantize and dequantize per 32 values: e4m3 with a power-of-two scale.

    amax floors at 1e-4, the scale is the power of two at or above amax / 448, and
    rounding is to nearest even. Returns the exact BF16 value.
    """
    v = x.to(tl.float32)
    magnitude = tl.abs(v)
    grouped = tl.reshape(magnitude, (ROWS, COLS // 32, 32))
    amax = tl.maximum(tl.max(grouped, axis=2), 1e-4)
    ratio = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = (ratio >> 23) + ((ratio & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    a = tl.reshape(tl.minimum(grouped * inverse[:, :, None], 448.0), (ROWS, COLS))

    # Normal e4m3 values keep 3 mantissa bits: round the float32 at bit 20.
    bits = a.to(tl.int32, bitcast=True)
    normal = ((bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20) << 20

    # Below 2**-6 the e4m3 values are multiples of 2**-9.
    units = a * 512.0
    whole = units.to(tl.int32)
    rest = units - whole.to(tl.float32)
    whole += ((rest > 0.5) | ((rest == 0.5) & ((whole & 1) == 1))).to(tl.int32)
    subnormal = whole.to(tl.float32) * (1.0 / 512.0)

    q = tl.where(a < 1.0 / 64.0, subnormal, normal.to(tl.float32, bitcast=True))
    q = tl.reshape(
        tl.reshape(q, (ROWS, COLS // 32, 32)) * scale[:, :, None], (ROWS, COLS)
    )
    # The input's sign bit, so that -0.0 stays -0.0, as in a cast to float8_e4m3fn.
    sign = (v.to(tl.int32, bitcast=True) >> 31) << 31
    q = (q.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    return q.to(tl.bfloat16)


@triton.jit
def _quant_kernel(
    x_ptr, y_ptr, x_stride, rows, cols, BM: tl.constexpr, BK: tl.constexpr
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    mask = (m < rows)[:, None] & (k < cols)[None, :]
    x = tl.load(x_ptr + m[:, None] * x_stride + k[None, :], mask=mask, other=0.0)
    tl.store(y_ptr + m[:, None] * cols + k[None, :], fake_quant(x, BM, BK), mask=mask)


def quantize_activation(x: torch.Tensor) -> torch.Tensor:
    """``fake_quant`` of a [M, K] activation, as BF16."""
    rows, cols = x.shape
    assert cols % 32 == 0 and x.stride(1) == 1, (x.shape, x.stride())
    y = x.new_empty(rows, cols, dtype=torch.bfloat16)
    if rows:
        if rows <= QUANT_SMALL_ROWS:
            bm = 4
            bk = 128 if cols % 128 == 0 else 64 if cols % 64 == 0 else 32
        else:
            bm, bk = 16, 256 if cols % 256 == 0 else 32
        _quant_kernel[(triton.cdiv(rows, bm), cols // bk)](
            x, y, x.stride(0), rows, cols, BM=bm, BK=bk, num_warps=4
        )
    return y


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
    PACKED: tl.constexpr,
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
        if PACKED:
            w = load_fp8_block32_bf16(
                w_ptr, s_ptr, n_all, n_ok, tile * BK, k_size, BN, BK
            )
        else:
            w = load_fp8_block32(
                w_ptr, s_ptr, n_all, n_ok, tile * BK, k_size, BN, BK
            ).to(tl.bfloat16)
        acc += tl.dot(a.to(tl.bfloat16), tl.trans(w))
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


@triton.jit
def _decode_kernel(
    w_ptr, s_ptr, out_ptr, n_size, k_size, BN: tl.constexpr, BK: tl.constexpr
):
    # Rows past n_size (the buffer is padded to BN) are written as 0.
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k0 = tl.program_id(1) * BK
    w = load_fp8_block32(w_ptr, s_ptr, n, n < n_size, k0, k_size, BN, BK)
    tl.store(
        out_ptr + n[:, None].to(tl.int64) * k_size + (k0 + tl.arange(0, BK))[None, :],
        w.to(tl.bfloat16),
    )


@triton.jit
def _gemm_bf16_kernel(
    a_ptr,
    w_ptr,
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
):
    # _gemm_kernel's loop over a weight already decoded to BF16. The weight is read as
    # bytes: with an 8-bit load in the operand's history Triton picks kWidth = 4 for
    # the MMA operands, as it does for _gemm_kernel's decode. A plain BF16 load gives
    # kWidth = 2, which groups K differently inside the MMAs: different bits.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    column = tl.program_id(1)
    per_group = (n_size + BN - 1) // BN
    group = column // per_group
    n = (column % per_group) * BN + tl.arange(0, BN)
    m_ok, n_ok = m < rows, n < n_size
    n_all = group * n_size + n
    w_bytes = w_ptr.to(tl.pointer_type(tl.uint8))
    row = w_bytes + n_all[:, None].to(tl.int64) * (2 * k_size)
    acc = tl.zeros((BM, BN), tl.float32)
    for tile in range(0, k_size // BK):
        k = tile * BK + tl.arange(0, BK)
        a = tl.load(
            a_ptr + m[:, None] * a_stride_m + group * a_stride_g + k[None, :],
            mask=m_ok[:, None],
            other=0.0,
        )
        raw = tl.load(
            row + (tile * (2 * BK) + tl.arange(0, 2 * BK))[None, :],
            mask=n_ok[:, None],
            other=0,
        )
        lo, hi = tl.split(tl.reshape(raw, (BN, BK, 2)))
        w = (lo.to(tl.int16) | (hi.to(tl.int16) << 8)).to(tl.bfloat16, bitcast=True)
        acc += tl.dot(a, tl.trans(w))
    out = c_ptr + m[:, None] * (groups * n_size) + n_all[None, :]
    tl.store(out, acc.to(tl.bfloat16), mask=m_ok[:, None] & n_ok[None, :])


def _decode_weight(weight_u8: torch.Tensor, scale_bits: torch.Tensor) -> torch.Tensor:
    """The weight decoded to BF16, padded to a multiple of 64 rows. A fresh tensor
    each call, so that it is safe under CUDA graph capture."""
    total, k_size = weight_u8.shape
    rows = triton.cdiv(total, 64) * 64
    out = torch.empty(rows, k_size, dtype=torch.bfloat16, device=weight_u8.device)
    bk = 128 if k_size % 128 == 0 else 32
    _decode_kernel[(rows // 64, k_size // bk)](
        weight_u8, scale_bits, out, total, k_size, BN=64, BK=bk, num_warps=4
    )
    return out


def _prefill_linear(grouped, weight_u8, scale_bits, groups, quant):
    rows, _, k_size = grouped.shape
    total = weight_u8.shape[0]
    n_size = total // groups
    if quant:
        grouped = quantize_activation(grouped[:, 0]).unsqueeze(1)
    _, big, mid = _PREFILL_TILES.get((total, k_size), _DEFAULT_PREFILL)
    bm, bn, bk, warps, stages = big if rows >= 2048 else mid
    while k_size % bk:
        bk //= 2
    decoded = _decode_weight(weight_u8, scale_bits)
    out = torch.empty(rows, total, dtype=torch.bfloat16, device=grouped.device)
    _gemm_bf16_kernel[(triton.cdiv(rows, bm), groups * triton.cdiv(n_size, bn))](
        grouped,
        decoded,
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
        num_warps=warps,
        num_stages=stages,
    )
    return out


def fp8_block32_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    groups: int = 1,
    quant: bool = True,
    packed: bool = False,
    decode_once: bool | None = None,
) -> torch.Tensor:
    """``x`` [M, K] (or [M, G, K]) times the e4m3 ``weight`` [G * N, K] -> [M, G * N] BF16.

    scale: float32 [cdiv(G * N, 32), K // 32], powers of two (UE8M0 values).
    groups: G weights side by side, group g reading ``x[:, g]`` (DeepSeek-V4 wo_a).
    quant: quantize the activation per 32 values first (FP8 activation quant).
    packed: the packed BF16 weight decode (same values; needs packed_decode_fits).
    decode_once: force the prefill path on or off (from 64 rows); None picks it by
        the row count.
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

    if decode_once is None:
        decode_once = rows >= _PREFILL_TILES.get((total, k_size), _DEFAULT_PREFILL)[0]
    if decode_once and rows >= 64:
        return _prefill_linear(grouped, weight_u8, scale_bits, groups, quant)

    bm, bn = (16 if rows <= SMALL_M else 32), 64
    warps, stages, first = 4, None, rows > SMALL_M
    if rows <= SPLIT_M:
        if packed:
            tuned = _TUNED_PACKED.get((total, k_size), {}).get(bm)
            if tuned:
                bn, warps, stages = tuned[:3]
                first = first or tuned[3:] == (True,)
        else:
            bn, warps, stages = _TUNED.get((total, k_size), {}).get(
                bm, (bn, warps, stages)
            )
    if quant and first:
        # Large M (or a tuned shape): quantize once instead of once per N tile.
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
        PACKED=packed,
        num_warps=warps,
        **({} if stages is None else {"num_stages": stages}),
    )
    return out if split == 1 else _reduce_partials(out)
