"""SM90 paged index logits on per-vector FP8 operands.

Each derived page stores PAGE x 128 E4M3 bytes followed by PAGE x 4
scale bytes. The caller owns this table and refreshes overwritten slots.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import aligned_new_empty
from sglang.kernels.ops.attention.deep_select import get_input_stride_alignment_bytes
from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import (
    rope_tail_fake_quant_fp4_row,
)
from sglang.kernels.ops.quantization.fp4_fake_quant import FP4_AMAX_FLOOR

Q_AMAX_FLOOR = tl.constexpr(FP4_AMAX_FLOOR)


@triton.jit
def _row_exp(v):
    amax = tl.max(tl.abs(v), 0)
    exponent = ((amax.to(tl.int32, bitcast=True) >> 23) & 255) - 127
    return tl.maximum(exponent - 7, -126)


@triton.jit
def _prepare_q_kernel(
    x,
    freq,
    q8,
    scales,
    H: tl.constexpr,
    FREQ_STRIDE: tl.constexpr,
    RD: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, 128)
    v = rope_tail_fake_quant_fp4_row(
        x + row * 128,
        freq + row // H * FREQ_STRIDE,
        128,
        RD,
        32,
        Q_AMAX_FLOOR,
        False,
        False,
    )
    exponent = _row_exp(v)
    norm = v / tl.exp2(exponent.to(tl.float32))
    tl.store(scales + row, exponent + 127)
    tl.store(q8 + row * 128 + d, norm.to(tl.float8e4nv).to(tl.uint8, bitcast=True))


def prepare_query(x, freqs, rope_dim):
    """Prepare E4M3 queries and biased exponent bytes, fusing RoPE and FP4 fake quantization."""
    x = x.contiguous()
    batch, heads, dim = x.shape
    assert dim == 128 and x.dtype == torch.bfloat16
    assert 0 < rope_dim <= dim and rope_dim % 2 == 0
    assert freqs.is_complex() and freqs.shape == (batch, rope_dim // 2)
    q8 = torch.empty_like(x, dtype=torch.uint8)
    scales = torch.empty((batch, heads, 1), device=x.device, dtype=torch.uint8)
    if batch:
        freq = torch.view_as_real(freqs.contiguous())
        _prepare_q_kernel[(batch * heads,)](
            x,
            freq,
            q8,
            scales,
            heads,
            freq.stride(0),
            rope_dim,
            num_warps=1,
        )
    return q8, scales


@triton.jit
def _e2m1_decode_bits(code):
    # Expand to FP32 before applying the row scale. Preserve signed zero.
    c = code.to(tl.int32)
    e = (c >> 1) & 3
    m = c & 1
    bits = tl.where(e == 0, m * 0x3F000000, ((e + 126) << 23) | (m << 22))
    return (bits | ((c >> 3) << 31)).to(tl.float32, bitcast=True)


@triton.jit
def _expand_kernel(
    source,
    side,
    slots,
    N,
    PAGE: tl.constexpr,
    ROWS: tl.constexpr,
    SKIP_ZERO: tl.constexpr,
):
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    slot = tl.load(slots + r, r < N, -1).to(tl.int64)
    valid = (r < N) & (slot >= 0)
    if SKIP_ZERO:
        valid = valid & (slot != 0)
    p, pos = slot // PAGE, slot % PAGE
    src = p * (PAGE * 68)
    dst = p * (PAGE * 132)
    j = tl.arange(0, 64)
    g = tl.arange(0, 4)
    packed = tl.load(source + (src + pos * 64)[:, None] + j[None, :], valid[:, None], 0)
    exps = tl.load(
        source + (src + PAGE * 64 + pos * 4)[:, None] + g[None, :], valid[:, None], 127
    )
    # 6 (largest E2M1 magnitude) * 2**6 fits in E4M3. Fold the four
    # block scales into one row scale and undo the shift after the dot.
    top = tl.max(exps.to(tl.int32), 1)
    delta = tl.exp2((exps.to(tl.int32) - top[:, None] + 6).to(tl.float32))
    factors = tl.reshape(tl.broadcast_to(delta[:, :, None], (ROWS, 4, 16)), (ROWS, 64))
    low = (_e2m1_decode_bits(packed & 15) * factors).to(tl.float8e4nv)
    high = (_e2m1_decode_bits(packed >> 4) * factors).to(tl.float8e4nv)
    meta = tl.broadcast_to(top[:, None], (ROWS, 4))
    payload = tl.interleave(low, high).to(tl.uint8, bitcast=True)
    tl.store(
        side + (dst + pos * 128)[:, None] + tl.arange(0, 128)[None, :],
        payload,
        valid[:, None],
    )
    tl.store(
        side + (dst + PAGE * 128 + pos * 4)[:, None] + g[None, :], meta, valid[:, None]
    )


def expand_keys(source, side, slots, page, *, skip_zero=False):
    """Refresh only the supplied physical slots in the derived E4M3 page table."""
    assert page > 0 and source.dtype == side.dtype == torch.uint8
    assert slots.dtype in (torch.int32, torch.int64)
    assert source.shape == (side.shape[0], page * 68)
    assert side.shape[1] == page * 132
    assert source.is_contiguous() and side.is_contiguous()
    if slots.numel():
        return _expand_kernel[(triton.cdiv(slots.numel(), 8),)](
            source,
            side,
            slots.contiguous(),
            slots.numel(),
            page,
            8,
            skip_zero,
            num_warps=4,
        )


@triton.jit
def _finish(score, w, valid):
    s = score.to(tl.bfloat16).to(tl.float32)
    weighted = (tl.maximum(s, 0.0) * w[:, None]).to(tl.bfloat16).to(tl.float32)
    return tl.where(
        valid, tl.sum(weighted, 0).to(tl.bfloat16).to(tl.float32), -float("inf")
    )


@triton.jit
def _row_cached_logits(q, qs, w, table, slot, valid, PAGE: tl.constexpr):
    base = (slot // PAGE) * (PAGE * 132)
    pos = slot % PAGE
    k = tl.load(
        table
        + tl.multiple_of(base + pos * 128, 16)[:, None]
        + tl.arange(0, 128)[None, :],
        valid[:, None],
        0,
    ).to(tl.float8e4nv, bitcast=True)
    e = tl.load(table + base + PAGE * 128 + pos * 4, valid, 127).to(tl.int32)
    dot = tl.trans(
        tl.dot(k, tl.trans(q), out_dtype=tl.float32, max_num_imprecise_acc=32)
    )
    return _finish(
        (dot * qs[:, None]) * tl.exp2((e - 133).to(tl.float32))[None, :], w, valid
    )


@triton.jit
def _sm90_index_k_logits_kernel(
    q8,
    scales,
    weights,
    req,
    req_table,
    lens,
    table,
    mask,
    out,
    B,
    L,
    req_stride,
    mask_stride,
    out_stride,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_MASK: tl.constexpr,
    H: tl.constexpr,
    TILE: tl.constexpr,
    BB: tl.constexpr,
):
    # Same contiguous work allocation over visible position tiles as BF16 decode.
    rows = tl.arange(0, BB)
    tiles = tl.cdiv(tl.minimum(tl.load(lens + rows, rows < B, 0), L), TILE).to(tl.int64)
    total = tl.sum(tiles, 0)
    pid = tl.program_id(0).to(tl.int64)
    t = pid * total // tl.num_programs(0)
    end = (pid + 1) * total // tl.num_programs(0)
    b = tl.sum((tl.cumsum(tiles, 0) <= t).to(tl.int32), 0)
    start = tl.sum(tl.where(rows < b, tiles, 0), 0)
    h = tl.arange(0, H)
    while t < end:
        n = tl.minimum(tl.load(lens + b), L)
        row_end = start + tl.cdiv(n, TILE)
        stop = tl.minimum(row_end, end)
        request = tl.load(req + b).to(tl.int64)
        w = tl.load(weights + b * H + h).to(tl.float32)
        q = tl.load(q8 + (b * H + h[:, None]) * 128 + tl.arange(0, 128)[None, :]).to(
            tl.float8e4nv, bitcast=True
        )
        exponent = tl.load(scales + b * H + h).to(tl.int32)
        qs = tl.exp2((exponent - 127).to(tl.float32))
        for tile in range(t, stop):
            col = (tile - start) * TILE + tl.arange(0, TILE)
            valid = col < n
            if HAS_MASK:
                valid = valid & tl.load(mask + b * mask_stride + col, col < n, False)
            slot = (
                tl.load(req_table + request * req_stride + col * RATIO, valid, 0).to(
                    tl.int64
                )
                // RATIO
            )
            logits = _row_cached_logits(q, qs, w, table, slot, valid, PAGE)
            tl.store(out + b * out_stride + col, logits, col < L)
        t = stop
        start = row_end
        b += 1


def score(
    q8,
    scales,
    weights,
    req,
    req_table,
    lens,
    table,
    page,
    width,
    ratio,
    mask,
):
    """Score visible paged positions; callers use lens to bound each output row."""
    batch, heads, dim = q8.shape
    assert dim == 128 and heads == 32 and batch <= 4096
    # Each 132-byte row contributes to the page stride. The kernel uses
    # a 16-byte alignment hint for the start of each payload.
    assert page > 0 and page % 4 == 0 and table.shape[1] == page * 132
    assert q8.dtype == torch.uint8 and q8.is_contiguous()
    assert scales.shape == (batch, heads, 1) and scales.dtype == torch.uint8
    assert scales.is_contiguous() and weights.shape == (batch, heads)
    assert req.shape == lens.shape == (batch,)
    assert req.dtype in (torch.int32, torch.int64)
    assert lens.dtype in (torch.int32, torch.int64)
    assert req_table.dtype in (torch.int32, torch.int64)
    assert ratio in (1, 2) and 0 <= width <= req_table.shape[1] // ratio
    assert req_table.stride(1) == 1
    if mask is not None:
        assert mask.shape[0] == batch and mask.shape[1] >= width and mask.stride(1) == 1
    assert table.dtype == torch.uint8 and table.stride() == (page * 132, 1)
    out = aligned_new_empty(
        shape=(batch, width),
        dtype=torch.float32,
        device=q8.device,
        alignment_bytes=get_input_stride_alignment_bytes(),
    )
    if not batch or not width:
        return out
    _sm90_index_k_logits_kernel[(current_arch().num_sms * 8,)](
        q8,
        scales,
        weights.to(torch.bfloat16).contiguous(),
        req.contiguous(),
        req_table,
        lens.contiguous(),
        table,
        mask,
        out,
        batch,
        width,
        req_table.stride(0),
        mask.stride(0) if mask is not None else 0,
        out.stride(0),
        page,
        ratio,
        mask is not None,
        heads,
        128,
        triton.next_power_of_2(batch),
        num_warps=4,
    )
    return out
