"""Per-32 e4m3 activation fake-quant with integer ops, for GPUs without FP8 types.

DeepSeek-V4's FP8 activation quant gives each 32 values a power-of-two (UE8M0)
scale, the one at or above amax / 448 with amax floored at 1e-4, and rounds to
e4m3 to nearest even. ``fake_quant`` returns those values dequantized, exactly,
as BF16, using integer ops only, so it also runs on SM80 where Triton has no
FP8 types. Kernels that multiply FP8-quantized activations on BF16 tensor cores
(W8A8 arithmetic) call it in place of a cast to ``float8_e4m3fn`` and back.
"""

import torch
import triton
import triton.language as tl

# Up to this many rows the quant runs on 4 x 128 tiles: twice the programs of
# 16 x 256. Each 32-value group is quantized on its own, so the tile can't
# change the bits.
_SMALL_ROWS = 64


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
        if rows <= _SMALL_ROWS:
            bm = 4
            bk = 128 if cols % 128 == 0 else 64 if cols % 64 == 0 else 32
        else:
            bm, bk = 16, 256 if cols % 256 == 0 else 32
        _quant_kernel[(triton.cdiv(rows, bm), cols // bk)](
            x, y, x.stride(0), rows, cols, BM=bm, BK=bk, num_warps=4
        )
    return y
