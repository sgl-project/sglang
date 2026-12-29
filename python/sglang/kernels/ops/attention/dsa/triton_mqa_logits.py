"""DSA indexer MQA logits in Triton, for GPUs DeepGEMM does not cover.

    logits[b, j] = k_scale[j] * sum_h w[b, h] * relu(q[b, h, :] . k[j, :])

DeepGEMM's ``fp8_paged_mqa_logits`` / ``fp8_mqa_logits`` need SM90 or newer. These
two kernels compute the same logits with Triton only, from the raw e4m3 bytes, so
they also run where Triton has no FP8 types (SM80, SM86).

Paged (decode): one program is one query row times ``PAGES`` key pages of 64 keys.
Its page loop stops at the row's real length, so the work follows the context in
use while every shape stays fixed: a CUDA graph sized for the maximum context does
no work past each request's end.

Ragged (prefill): every query row scores its own key range ``[start, end)`` of one
shared key array. One program is ``ROWS`` consecutive query rows times
``KEYS_PER_PROG`` keys; key tiles outside the union of the rows' ranges are stored
as -inf without loading anything, so causal prefill does about half the work of
the full rectangle.

Numerics: an e4m3 byte becomes fp16 by bit placement, exactly ``value * 2**-8``
(see ``fp8_bytes.e4m3_from_byte``), so q and k go into one fp16 tensor-core dot
with fp32 accumulation. Every product is exact and the ``2**16`` factor is folded
into the head weights; only the 128-term dot sums and the head sum round.
"""

import torch
import triton
import triton.language as tl

BLOCK = 64  # keys per page of the index-K cache
PAGES = 8  # pages per paged program
ROWS = 4  # query rows per ragged program
KEY_TILE = 64  # keys per ragged dot
KEYS_PER_PROG = 1024  # keys per ragged program


@triton.jit
def _e4m3_fp16_scaled(code):
    """e4m3fn byte -> fp16 holding ``value * 2**-8``, exact, subnormals included."""
    c = code.to(tl.int32)
    bits = ((c & 0x7F) << 7) | ((c & 0x80) << 8)
    return bits.to(tl.int16).to(tl.float16, bitcast=True)


@triton.jit
def _paged_mqa_logits_kernel(
    q_ptr,  # [B, H, D] uint8, e4m3 bytes
    cache_ptr,  # [pages, BLOCK * (D + 4)] uint8: BLOCK * D bytes, then BLOCK fp32 scales
    scale_ptr,  # the same storage viewed as fp32
    w_ptr,  # [B, H] fp32
    lens_ptr,  # [B] int32
    tab_ptr,  # [B, P] int32 page ids
    out_ptr,  # [B, max_seq_len] fp32, zero-filled
    tab_stride,
    w_stride,
    out_stride,
    P,
    max_seq_len,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    PAGES: tl.constexpr,
):
    b = tl.program_id(0)
    first = tl.program_id(1) * PAGES
    n = tl.load(lens_ptr + b)
    last = tl.minimum(tl.minimum(first + PAGES, tl.cdiv(n, BLOCK)), P)

    h = tl.arange(0, H)
    d = tl.arange(0, D)
    j = tl.arange(0, BLOCK)
    row = b.to(tl.int64)
    q = _e4m3_fp16_scaled(tl.load(q_ptr + row * H * D + h[:, None] * D + d[None, :]))
    # Undo the two 2**-8 factors of q and k here, once per head.
    w = tl.load(w_ptr + row * w_stride + h) * 65536.0
    page_bytes = BLOCK * (D + 4)
    for pg in range(first, last):
        page = tl.maximum(tl.load(tab_ptr + row * tab_stride + pg), 0).to(tl.int64)
        k = _e4m3_fp16_scaled(
            tl.load(cache_ptr + page * page_bytes + j[:, None] * D + d[None, :])
        )
        s = tl.dot(q, tl.trans(k))  # [H, BLOCK] fp32
        logit = tl.sum(tl.maximum(s, 0.0) * w[:, None], axis=0)
        ks = tl.load(scale_ptr + page * (page_bytes // 4) + (BLOCK * D) // 4 + j)
        col = pg * BLOCK + j
        tl.store(
            out_ptr + row * out_stride + col,
            tl.where(col < n, logit * ks, 0.0),
            mask=col < max_seq_len,
        )


def triton_fp8_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_seq_len: int,
) -> torch.Tensor:
    """Paged MQA logits, the contract of DeepGEMM's ``fp8_paged_mqa_logits`` at
    ``next_n == 1`` without its schedule argument.

    :param q: [B, 1, H, D] e4m3
    :param kv_cache: [pages, 64, 1, D + 4]; per page 64 * D e4m3 bytes, then 64
        fp32 scales
    :param weights: [B, H]
    :param context_lens: [B] or [B, 1]
    :param block_tables: [B, P] page ids; entries below 0 are unused
    :return: [B, max_seq_len] fp32; columns at or past a row's length are 0
    """
    b, next_n, heads, dim = q.shape
    assert next_n == 1, f"next_n > 1 is not supported, got q of shape {q.shape}"
    pages, block, _, width = kv_cache.shape
    assert block == BLOCK and width == dim + 4, kv_cache.shape
    p = block_tables.shape[1]
    out = torch.zeros(b, max_seq_len, dtype=torch.float32, device=q.device)
    if b == 0 or p == 0:
        return out
    raw = kv_cache.view(torch.uint8).reshape(pages, block * width)
    lens = context_lens.reshape(b).to(torch.int32)
    tables = block_tables.to(torch.int32)
    w = weights.reshape(b, heads).float()
    _paged_mqa_logits_kernel[(b, triton.cdiv(p, PAGES))](
        q.reshape(b, heads, dim).contiguous().view(torch.uint8),
        raw,
        raw.view(torch.float32),
        w,
        lens,
        tables,
        out,
        tables.stride(0),
        w.stride(0),
        out.stride(0),
        p,
        max_seq_len,
        H=heads,
        D=dim,
        BLOCK=BLOCK,
        PAGES=PAGES,
        num_warps=4,
        num_stages=2,
    )
    return out


@triton.jit
def _ragged_mqa_logits_kernel(
    q_ptr,  # [n, H, D] uint8, e4m3 bytes
    k_ptr,  # [R, D] uint8, e4m3 bytes
    ks_ptr,  # [R] fp32
    w_ptr,  # [n, H] fp32
    starts_ptr,  # [n] int32
    ends_ptr,  # [n] int32
    out_ptr,  # [n, out_stride] fp32
    n,
    R,
    w_stride,
    out_stride,
    H: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    KEY_TILE: tl.constexpr,
    KEYS_PER_PROG: tl.constexpr,
):
    r0 = tl.program_id(0) * ROWS
    c_first = tl.program_id(1) * KEYS_PER_PROG
    rows = r0 + tl.arange(0, ROWS)
    rmask = rows < n
    st = tl.load(starts_ptr + rows, mask=rmask, other=2147483647)
    en = tl.load(ends_ptr + rows, mask=rmask, other=0)
    lo = tl.min(st, axis=0)
    hi = tl.max(en, axis=0)

    # The ROWS rows' heads stack into one dot: [ROWS * H, D] x [D, KEY_TILE].
    i = tl.arange(0, ROWS * H)
    qrow = r0 + i // H
    head = i % H
    d = tl.arange(0, D)
    qmask = qrow < n
    q = _e4m3_fp16_scaled(
        tl.load(
            q_ptr
            + qrow.to(tl.int64)[:, None] * (H * D)
            + head[:, None] * D
            + d[None, :],
            mask=qmask[:, None],
            other=0,
        )
    )
    w = tl.load(w_ptr + qrow.to(tl.int64) * w_stride + head, mask=qmask, other=0.0)
    w = w * 65536.0
    j = tl.arange(0, KEY_TILE)
    out_rows = out_ptr + rows.to(tl.int64)[:, None] * out_stride
    for c0 in range(c_first, tl.minimum(c_first + KEYS_PER_PROG, R), KEY_TILE):
        col = c0 + j
        cmask = col < R
        if (c0 < hi) & (c0 + KEY_TILE > lo):
            k = _e4m3_fp16_scaled(
                tl.load(
                    k_ptr + col.to(tl.int64)[:, None] * D + d[None, :],
                    mask=cmask[:, None],
                    other=0,
                )
            )
            s = tl.dot(q, tl.trans(k))  # [ROWS * H, KEY_TILE] fp32
            s = tl.maximum(s, 0.0) * w[:, None]
            logit = tl.sum(tl.reshape(s, (ROWS, H, KEY_TILE)), axis=1)
            ks = tl.load(ks_ptr + col, mask=cmask, other=0.0)
            inside = (col[None, :] >= st[:, None]) & (col[None, :] < en[:, None])
            val = tl.where(inside, logit * ks[None, :], float("-inf"))
        else:
            val = tl.full((ROWS, KEY_TILE), float("-inf"), tl.float32)
        tl.store(out_rows + col[None, :], val, mask=rmask[:, None] & cmask[None, :])


def triton_fp8_mqa_logits(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
) -> torch.Tensor:
    """Ragged MQA logits, the contract of DeepGEMM's ``fp8_mqa_logits``.

    :param q: [n, H, D] e4m3
    :param k_fp8: [R, D] e4m3
    :param k_scale: [R] fp32
    :param weights: [n, H]
    :param starts: [n] first key of each row's range
    :param ends: [n] one past the last key of each row's range
    :return: [n, R] fp32 with a row stride that is a multiple of 4; columns outside
        ``[start, end)`` are -inf
    """
    n, heads, dim = q.shape
    cols = k_fp8.shape[0]
    store = torch.empty(n, (cols + 3) // 4 * 4, dtype=torch.float32, device=q.device)
    out = store[:, :cols]
    if n == 0 or cols == 0:
        return out
    w = weights.reshape(n, heads).float()
    _ragged_mqa_logits_kernel[(triton.cdiv(n, ROWS), triton.cdiv(cols, KEYS_PER_PROG))](
        q.reshape(n, heads, dim).contiguous().view(torch.uint8),
        k_fp8.reshape(cols, dim).contiguous().view(torch.uint8),
        k_scale.reshape(cols).float().contiguous(),
        w,
        starts.to(torch.int32).contiguous(),
        ends.to(torch.int32).contiguous(),
        store,
        n,
        cols,
        w.stride(0),
        store.stride(0),
        H=heads,
        D=dim,
        ROWS=ROWS,
        KEY_TILE=KEY_TILE,
        KEYS_PER_PROG=KEYS_PER_PROG,
        num_warps=4,
        num_stages=2,
    )
    return out
