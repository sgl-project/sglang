"""Row-block short convolution for Inkling-2's fixed-width verify layout."""

import torch
import triton
import triton.language as tl

from sglang.srt.utils.device import is_gfx95_supported

_VERIFY_WIDTH = 8
_BLOCK = 256


@triton.jit
def _sconv_rowblock(
    X, Weight, Cache, Indices, Mask, Y, Attention, Partial, Window, WindowRows,
    SX: tl.constexpr, SW0: tl.constexpr, SW1: tl.constexpr, SC0: tl.constexpr, SC1: tl.constexpr,
    SWB: tl.constexpr, SWT: tl.constexpr, SWW: tl.constexpr,
    D: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr, T: tl.constexpr, RCH: tl.constexpr, EPILOGUE: tl.constexpr, HAS_WINDOW_ROWS: tl.constexpr,
):  # fmt: skip
    seq = tl.program_id(0)
    r0 = tl.program_id(1) * RCH
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    valid = col < D
    window_row = seq.to(tl.int64)
    if HAS_WINDOW_ROWS:
        window_row = tl.load(WindowRows + seq).to(tl.int64)
    slot = tl.load(Indices + seq).to(tl.int64)
    in_pool = tl.load(Mask + seq) != 0
    has_cache = in_pool & (slot > 0)
    w0 = tl.load(Weight + col * SW0 + 0 * SW1, valid, other=0).to(X.dtype.element_ty).to(tl.float32)
    w1 = tl.load(Weight + col * SW0 + 1 * SW1, valid, other=0).to(X.dtype.element_ty).to(tl.float32)
    w2 = tl.load(Weight + col * SW0 + 2 * SW1, valid, other=0).to(X.dtype.element_ty).to(tl.float32)
    w3 = tl.load(Weight + col * SW0 + 3 * SW1, valid, other=0).to(X.dtype.element_ty).to(tl.float32)
    base = seq * T
    # raw rows r0-3, r0-2, r0-1: from x inside the request, else from the conv cache (index s + 3)
    s3 = r0 - 3
    s2 = r0 - 2
    s1 = r0 - 1
    h3 = tl.where(s3 >= 0, tl.load(X + (base + s3) * SX + col, valid & (s3 >= 0), other=0),
                  tl.load(Cache + slot * SC0 + (s3 + 3) * SC1 + col, valid & in_pool & (s3 < 0), other=0)).to(tl.float32)
    h2 = tl.where(s2 >= 0, tl.load(X + (base + s2) * SX + col, valid & (s2 >= 0), other=0),
                  tl.load(Cache + slot * SC0 + (s2 + 3) * SC1 + col, valid & in_pool & (s2 < 0), other=0)).to(tl.float32)
    h1 = tl.where(s1 >= 0, tl.load(X + (base + s1) * SX + col, valid & (s1 >= 0), other=0),
                  tl.load(Cache + slot * SC0 + (s1 + 3) * SC1 + col, valid & in_pool & (s1 < 0), other=0)).to(tl.float32)
    zero = tl.zeros([BLOCK], dtype=tl.float32)
    for r in tl.static_range(RCH):
        row = base + r0 + r
        cur = tl.load(X + row * SX + col, valid, other=0).to(tl.float32)
        rr = r0 + r  # row index inside the request
        c3 = tl.where((rr - 3 >= 0) | has_cache, h3, zero)
        c2 = tl.where((rr - 2 >= 0) | has_cache, h2, zero)
        c1 = tl.where((rr - 1 >= 0) | has_cache, h1, zero)
        if EPILOGUE != 0:
            attention = tl.load(Attention + row * D + col, valid, other=0).to(tl.float32)
            if EPILOGUE == 1:
                part = tl.load(Partial + row * D + col, valid, other=0).to(tl.float32)
        wbase = Window + window_row * SWB + rr * SWT + col
        tl.store(wbase + 0 * SWW, h2, valid & in_pool)
        tl.store(wbase + 1 * SWW, h1, valid & in_pool)
        tl.store(wbase + 2 * SWW, cur, valid & in_pool)
        acc = tl.fma(c3, w0, zero)
        acc = tl.fma(c2, w1, acc)
        acc = tl.fma(c1, w2, acc)
        acc = tl.fma(cur, w3, acc)
        acc = acc + cur
        acc = acc * SCALE
        if EPILOGUE == 0:
            tl.store(Y + row * D + col, acc, valid)
        else:
            y = acc.to(X.dtype.element_ty).to(tl.float32)
            if EPILOGUE == 1:
                total = tl.zeros([BLOCK], dtype=tl.float32)
                total += part
                total += attention
                total += y
            else:
                total = attention + y
            tl.store(Y + row * D + col, total, valid)
        h3 = h2
        h2 = h1
        h1 = cur



def rowblock_verify(
    x, weight, cache, metadata, window, out, *,
    uniform_verify_width, window_rows=None, attention=None, partial=None,
):
    """Use only when the caller guarantees eight contiguous rows per request.

    Passing a width does not infer this layout from the total row count. The
    caller owns the layout contract and valid, distinct scratch-row indices.
    Return False without writes for unsupported device or tensor layouts.
    """
    if (
        uniform_verify_width != _VERIFY_WIDTH
        or not x.is_cuda
        or not is_gfx95_supported()
        or window is None
    ):
        return False
    rows, channels = x.shape
    batch, remainder = divmod(rows, _VERIFY_WIDTH)
    if batch == 0 or channels == 0 or remainder:
        return False
    slots, in_pool = metadata["safe_idx"], metadata["cache_mask"]
    if (
        any(t.dtype != torch.bfloat16 for t in (x, weight, cache, window))
        or weight.shape != (channels, 4)
        or cache.ndim != 3
        or cache.shape[1:] != (3, channels)
        or window.ndim != 4
        or window.shape[1:] != (_VERIFY_WIDTH, 3, channels)
        or window.shape[0] < batch
        or any(t.shape != (batch,) or not t.is_contiguous() for t in (slots, in_pool))
        or any(t.stride(-1) != 1 for t in (x, window, cache))
        or out.shape != x.shape
        or not out.is_contiguous()
    ):
        return False
    if window_rows is not None and (
        window_rows.dtype != torch.int32
        or window_rows.shape != (batch,)
        or not window_rows.is_contiguous()
    ):
        return False
    epilogue = 0
    if attention is not None:
        epilogue = 2 if partial is None else 1
        for tensor in (attention, partial):
            if tensor is not None and (
                tensor.dtype not in (torch.bfloat16, torch.float32)
                or tensor.shape != x.shape
                or not tensor.is_contiguous()
            ):
                return False
        if out.dtype != (attention if partial is None else partial).dtype:
            return False
    elif partial is not None or out.dtype != torch.bfloat16:
        return False

    _sconv_rowblock[(batch, 1, triton.cdiv(channels, _BLOCK))](
        x, weight, cache, slots, in_pool, out, attention, partial, window, window_rows,
        x.stride(0), *weight.stride(), *cache.stride()[:2], *window.stride()[:3],
        channels, 5**-0.5, _BLOCK, _VERIFY_WIDTH, _VERIFY_WIDTH, epilogue,
        window_rows is not None, enable_fp_fusion=False, num_warps=2,
    )  # fmt: skip
    return True
