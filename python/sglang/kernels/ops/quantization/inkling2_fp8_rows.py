"""bf16 rows <-> packed FP8 rows for byte-exact transport: each row of H channels becomes H FP8 e4m3 bytes followed by
H / 128 fp32 scales (amax / 448 per 128 channels), one contiguous uint8 row of H + H / 32 bytes. Used by Inkling2's
sequence-parallel prefill to all-gather the attention input in 8 bits (quantize on the block, gather the bytes,
dequantize the gathered rows). One program per row; the row is a (groups, 128) tile."""

import torch
import triton
import triton.language as tl

GROUP = 128
FP8_MAX = 448.0


def packed_row_bytes(hidden: int) -> int:
    return hidden + hidden // GROUP * 4


@triton.jit
def _round_to_e4m3(v):
    """v (fp32, |v| <= 448) rounded to the nearest e4m3 value, ties to even, still in fp32. Triton's fp32 -> fp8e4nv
    conversion on gfx950 rounds twice (through a 16-bit type): 151.99998 became 160, not 144. Rounding first makes
    the conversion exact."""
    bits = v.to(tl.int32, bitcast=True)
    # normal range: keep 3 mantissa bits (drop 20), round half to even on the magnitude bits
    bits = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -1048576
    normal = bits.to(tl.float32, bitcast=True)
    # subnormal range (|v| < 2^-6): multiples of 2^-9; adding 1.5 * 2^23 rounds to an integer, ties to even
    sub = ((tl.abs(v) * 512.0 + 12582912.0) - 12582912.0) * 0.001953125
    sub = (
        sub.to(tl.int32, bitcast=True) | (v.to(tl.int32, bitcast=True) & -2147483648)
    ).to(tl.float32, bitcast=True)
    return tl.where(tl.abs(v) < 0.015625, sub, normal)


@triton.jit
def _quantize_rows_kernel(
    X,
    Out,
    H: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    NGP: tl.constexpr,
    PACK: tl.constexpr,
    FMAX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, NGP)[:, None]
    c = tl.arange(0, G)[None, :]
    m = g < NG
    x = tl.load(X + row * H + g * G + c, m, other=0).to(tl.float32)
    # IEEE-rounded divisions (Triton's '/' lowers to an approximate one on ROCm): scales and codes reproducible
    scale = tl.maximum(tl.math.div_rn(tl.max(tl.abs(x), 1), FMAX), 1e-12)
    q = _round_to_e4m3(tl.math.div_rn(x, scale[:, None])).to(tl.float8e4nv)
    tl.store(Out + row * PACK + g * G + c, q.to(tl.uint8, bitcast=True), m)
    scales = (Out + row * PACK + H).to(tl.pointer_type(tl.float32))
    tl.store(scales + tl.arange(0, NGP), scale, tl.arange(0, NGP) < NG)


@triton.jit
def _dequantize_rows_kernel(
    P,
    Y,
    H: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    NGP: tl.constexpr,
    PACK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, NGP)[:, None]
    c = tl.arange(0, G)[None, :]
    m = g < NG
    q = (
        tl.load(P + row * PACK + g * G + c, m, other=0)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
    )
    scales = (P + row * PACK + H).to(tl.pointer_type(tl.float32))
    s = tl.load(scales + tl.arange(0, NGP), tl.arange(0, NGP) < NG, other=0)[:, None]
    tl.store(Y + row * H + g * G + c, (q * s).to(tl.bfloat16), m)


def fits(hidden: int) -> bool:
    # The packed row must stay a multiple of 16 bytes (the all-gather moves 16-byte atoms).
    return hidden % 512 == 0


def _check_hidden(hidden: int) -> None:
    assert fits(hidden), f"hidden {hidden} must be a multiple of 512"


def quantize_rows(x: torch.Tensor) -> torch.Tensor:
    """(..., H) bf16 -> (..., H + H / 32) uint8 packed FP8 rows."""
    hidden = x.shape[-1]
    _check_hidden(hidden)
    assert x.dtype == torch.bfloat16 and x.is_contiguous()
    pack = packed_row_bytes(hidden)
    out = torch.empty((*x.shape[:-1], pack), dtype=torch.uint8, device=x.device)
    rows = x.numel() // hidden
    if rows:
        ng = hidden // GROUP
        _quantize_rows_kernel[(rows,)](
            x,
            out,
            H=hidden,
            G=GROUP,
            NG=ng,
            NGP=triton.next_power_of_2(ng),
            PACK=pack,
            FMAX=FP8_MAX,
            num_warps=8,
        )
    return out


def dequantize_rows(packed: torch.Tensor, hidden: int) -> torch.Tensor:
    """(..., H + H / 32) uint8 packed FP8 rows -> (..., H) bf16."""
    _check_hidden(hidden)
    pack = packed_row_bytes(hidden)
    assert (
        packed.dtype == torch.uint8
        and packed.shape[-1] == pack
        and packed.is_contiguous()
    )
    y = torch.empty(
        (*packed.shape[:-1], hidden), dtype=torch.bfloat16, device=packed.device
    )
    rows = packed.numel() // pack
    if rows:
        ng = hidden // GROUP
        _dequantize_rows_kernel[(rows,)](
            packed,
            y,
            H=hidden,
            G=GROUP,
            NG=ng,
            NGP=triton.next_power_of_2(ng),
            PACK=pack,
            num_warps=8,
        )
    return y
