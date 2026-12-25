"""Triton kernels for the Hunyuan-4-Flash IndexPool indexer and window layers.

Layout contract (shared with ``hunyuan_v4_flash.FlashIndexPool``):

* Each completed group of ``RATIO`` tokens stores one pooled FP8 key (128 bytes)
  plus an fp32 scale in the DSA index-key cache, at the KV slot of the group's
  first token. A cache page holds ``PAGE`` tokens: the keys of the page first
  (``PAGE * 128`` bytes), then their scales (``PAGE * 4`` bytes).
* Logical token ``t`` of a request lives at slot ``pages[b, t // 64] * 64 + t % 64``.
* Rope is GPT-J style on the last 64 dims and emits the rotated half
  de-interleaved ([even pairs, odd pairs]); keys and queries share the layout.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.dsa.kpool_fp8_index import _hadamard128
from sglang.srt.utils import is_npu


def _use_cuda_kernel(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and not is_npu()


INDEX_DIM = 128
ROPE_DIM = 64
FP8_MAX = 448.0
TOKENS_PER_PAGE = 64

# Row counts, page-table widths and row offsets change with every batch;
# specializing on them compiles a new kernel variant while serving.
_PAGE_TABLE_ARGS = ("pages_stride", "num_pages")


@triton.jit
def _rope_quant_row(x, pos, inv_freq_ptr):
    """x: [128] fp32 (bf16 values). Returns (fp8 values as fp32 in [-448, 448],
    power-of-two scale)."""
    idx = tl.arange(0, 128)
    is_pe = idx >= 64
    j = tl.where(is_pe, idx - 64, 0)
    # De-interleaved output position j < 32 takes the even element of pair j,
    # j >= 32 the odd element of pair j - 32.
    pair = tl.where(j < 32, j, j - 32)
    inv = tl.load(inv_freq_ptr + pair, mask=is_pe, other=0.0)
    freq = pos.to(tl.float32) * inv
    c = tl.cos(freq)
    s = tl.sin(freq)
    even_idx = 64 + 2 * pair
    odd_idx = even_idx + 1
    xe = tl.gather(x, even_idx, 0)
    xo = tl.gather(x, odd_idx, 0)
    rot = tl.where(j < 32, xe * c - xo * s, xo * c + xe * s)
    x = tl.where(is_pe, rot.to(tl.bfloat16).to(tl.float32), x)
    x = _hadamard128(x)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    scale = tl.exp2(tl.ceil(tl.log2(amax / 448.0)))
    q = tl.minimum(tl.maximum(x / scale, -448.0), 448.0)
    return q, scale


@triton.jit
def _mrope_positions(p0, p1, p2, S1: tl.constexpr, S2: tl.constexpr):
    idx = tl.arange(0, 128)
    j = tl.where(idx >= 64, idx - 64, 0)
    pair = tl.where(j < 32, j, j - 32)
    use_h = (pair % 3 == 1) & (pair < 3 * S1)
    use_w = (pair % 3 == 2) & (pair < 3 * S2)
    return tl.where(use_h, p1, tl.where(use_w, p2, p0))


# With MROPE, pos_stride_a is the batch's token count.
@triton.jit(do_not_specialize=["pos_stride_a"])
def _query_kernel(
    query_ptr,  # [R, H, 128] bf16
    pos_ptr,  # [R] int64, or [R, 3] with MROPE
    hw_ptr,  # [R, H] fp32 head weights (raw projection)
    inv_freq_ptr,  # [32] fp32
    q_out_ptr,  # [R, H, 128] fp8
    w_out_ptr,  # [R, H] fp32
    q_stride_r,
    q_stride_h,
    hw_stride_r,
    pos_stride_r,
    pos_stride_a,
    weight_scale,
    H: tl.constexpr,
    MROPE: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    r = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, 128)
    x = tl.load(query_ptr + r * q_stride_r + h * q_stride_h + d).to(tl.float32)
    if MROPE:
        row = pos_ptr + r * pos_stride_r
        pos = _mrope_positions(
            tl.load(row),
            tl.load(row + pos_stride_a),
            tl.load(row + 2 * pos_stride_a),
            S1,
            S2,
        )
    else:
        pos = tl.load(pos_ptr + r)
    q, scale = _rope_quant_row(x, pos, inv_freq_ptr)
    tl.store(q_out_ptr + (r * H + h) * 128 + d, q.to(q_out_ptr.dtype.element_ty))
    hw = tl.load(hw_ptr + r * hw_stride_r + h).to(tl.float32)
    tl.store(w_out_ptr + r * H + h, hw * weight_scale * scale)


def _mrope_args(positions, mrope_section):
    if mrope_section is None:
        return positions, 0, 0, dict(MROPE=False, S1=0, S2=0)
    if positions.ndim == 1:
        positions = positions[:, None].expand(-1, 3)
    return (
        positions,
        positions.stride(0),
        positions.stride(1),
        dict(MROPE=True, S1=mrope_section[1], S2=mrope_section[2]),
    )


def indexpool_query(
    query, positions, head_weights, inv_freq, num_heads, mrope_section=None
):
    """Rope + Hadamard + FP8 of the indexer queries; head weights folded with the
    query scales. query: [R, H*128] bf16; head_weights: [R, H] (any float dtype,
    unit stride on the head axis)."""
    rows = query.shape[0]
    query = query.view(rows, num_heads, INDEX_DIM)
    if not _use_cuda_kernel(query):
        return _indexpool_query_eager(
            query, positions, head_weights, inv_freq, num_heads, mrope_section
        )
    q_out = torch.empty(
        (rows, num_heads, INDEX_DIM), dtype=torch.float8_e4m3fn, device=query.device
    )
    w_out = torch.empty((rows, num_heads), dtype=torch.float32, device=query.device)
    if rows == 0:
        return q_out, w_out
    positions, pos_stride_r, pos_stride_a, mrope = _mrope_args(positions, mrope_section)
    _query_kernel[(rows, num_heads)](
        query,
        positions,
        head_weights,
        inv_freq,
        q_out,
        w_out,
        query.stride(0),
        query.stride(1),
        head_weights.stride(0),
        pos_stride_r,
        pos_stride_a,
        num_heads**-0.5 * INDEX_DIM**-0.5,
        H=num_heads,
        num_warps=1,
        **mrope,
    )
    return q_out, w_out


@triton.jit
def _pool_write_kernel(
    raw_ptr,  # [slots, 128] bf16 raw keys
    member_ptr,  # [G, RATIO] int64 member slots
    first_pos_ptr,  # [G] position of the group's first token, [G, 3] with MROPE
    write_ptr,  # [G] int64 destination slot (< 0: skip)
    wv_ptr,  # [128, 128] fp32, transposed: [in, out]
    wg_ptr,  # [128, 128] fp32, transposed: [in, out]
    ape_ptr,  # [RATIO, 128] fp32
    norm_ptr,  # [128] fp32
    inv_freq_ptr,
    buf_ptr,  # uint8 index cache, [pages, PAGE * 132]
    buf_page_stride,
    pos_stride_g,
    pos_stride_a,
    eps,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    MROPE: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    g = tl.program_id(0)
    dst = tl.load(write_ptr + g)
    if dst < 0:
        return
    rows = tl.arange(0, 16)
    live = rows < RATIO
    slots = tl.load(member_ptr + g * RATIO + rows, mask=live, other=0)
    if MROPE:
        row = first_pos_ptr + g * pos_stride_g
        pos = _mrope_positions(
            tl.load(row),
            tl.load(row + pos_stride_a),
            tl.load(row + 2 * pos_stride_a),
            S1,
            S2,
        )
    else:
        pos = tl.load(first_pos_ptr + g)
    _pool_group(
        raw_ptr,
        slots,
        live,
        pos,
        dst,
        wv_ptr,
        wg_ptr,
        ape_ptr,
        norm_ptr,
        inv_freq_ptr,
        buf_ptr,
        buf_page_stride,
        eps,
        PAGE,
    )


@triton.jit
def _pool_group(
    raw_ptr,
    slots,  # [16] int64 member slots (rows >= RATIO masked by `live`)
    live,
    pos,  # position of the group's first token
    dst,  # destination slot
    wv_ptr,
    wg_ptr,
    ape_ptr,
    norm_ptr,
    inv_freq_ptr,
    buf_ptr,
    buf_page_stride,
    eps,
    PAGE: tl.constexpr,
):
    rows = tl.arange(0, 16)
    d = tl.arange(0, 128)
    # y = x @ W^T with W^T pre-transposed ([in, out], row-major); accumulate
    # over 32-wide input chunks to keep the weight tiles out of local memory.
    values = tl.zeros((16, 128), dtype=tl.float32)
    gates = tl.zeros((16, 128), dtype=tl.float32)
    for k0 in tl.static_range(0, 128, 32):
        kk = k0 + tl.arange(0, 32)
        x = tl.load(
            raw_ptr + slots[:, None] * 128 + kk[None, :], mask=live[:, None], other=0.0
        ).to(tl.float32)
        wv = tl.load(wv_ptr + kk[:, None] * 128 + d[None, :])
        wg = tl.load(wg_ptr + kk[:, None] * 128 + d[None, :])
        values += tl.dot(x, wv, input_precision="ieee")
        gates += tl.dot(x, wg, input_precision="ieee")
    ape = tl.load(
        ape_ptr + rows[:, None] * 128 + d[None, :], mask=live[:, None], other=0.0
    )
    logits = tl.where(live[:, None], gates + ape, -float("inf"))
    m = tl.max(logits, axis=0)
    e = tl.exp(logits - m[None, :])
    p = e / tl.sum(e, axis=0)[None, :]
    pooled = tl.sum(tl.where(live[:, None], values * p, 0.0), axis=0)
    w = tl.load(norm_ptr + d)
    pooled = pooled * tl.rsqrt(tl.sum(pooled * pooled, axis=0) / 128 + eps) * w
    pooled = pooled.to(tl.bfloat16).to(tl.float32)
    q, scale = _rope_quant_row(pooled, pos, inv_freq_ptr)
    page = dst // PAGE
    row = dst % PAGE
    base = buf_ptr + page * buf_page_stride
    tl.store(base + row * 128 + d, q.to(tl.float8e4nv).to(tl.uint8, bitcast=True))
    scale_ptr = (base + PAGE * 128 + row * 4).to(tl.pointer_type(tl.float32))
    tl.store(scale_ptr, scale)


@triton.jit(do_not_specialize=_PAGE_TABLE_ARGS)
def _decode_update_kernel(
    key_ptr,  # [R, >=128] bf16 raw key projection (before its RMSNorm)
    key_stride,
    key_norm_ptr,  # [128] bf16 RMSNorm weight of the raw key
    key_eps,
    out_loc_ptr,  # [R] this step's KV slot of each row
    seqlen_ptr,  # [R] int32 sequence length including this token
    pages_ptr,  # [R, NP] int32 64-token page table (row r is request r)
    pages_stride,
    num_pages,
    raw_ptr,  # [slots, 128] bf16 raw keys
    raw_slots,
    wv_ptr,
    wg_ptr,
    ape_ptr,
    norm_ptr,
    inv_freq_ptr,
    buf_ptr,
    buf_page_stride,
    xyz_ptr,  # [slots, 3] int32 MRoPE positions per KV slot (MROPE only)
    eps,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    MROPE: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    """Decode: normalize and store each row's raw key, then pool the row's group
    if this token completes it."""
    r = tl.program_id(0)
    d = tl.arange(0, 128)
    x = tl.load(key_ptr + r * key_stride + d).to(tl.float32)
    w = tl.load(key_norm_ptr + d).to(tl.float32)
    key = x * tl.rsqrt(tl.sum(x * x, axis=0) / 128 + key_eps) * w
    slot = tl.load(out_loc_ptr + r).to(tl.int64)
    slot = tl.minimum(tl.maximum(slot, 0), raw_slots - 1)
    tl.store(raw_ptr + slot * 128 + d, key.to(tl.bfloat16))
    pos = tl.load(seqlen_ptr + r).to(tl.int64) - 1
    if (pos >= 0) & (pos % RATIO == RATIO - 1):
        # The other threads re-read this row's key from global memory.
        tl.debug_barrier()
        rows = tl.arange(0, 16)
        live = rows < RATIO
        first = pos - (RATIO - 1)
        tok = first + tl.where(live, rows, 0)
        page = tl.load(
            pages_ptr + r * pages_stride + tl.minimum(tok // 64, num_pages - 1),
            mask=live,
            other=0,
        ).to(tl.int64)
        slots = tl.minimum(tl.maximum(page * 64 + tok % 64, 0), raw_slots - 1)
        dst = tl.sum(tl.where(rows == 0, slots, 0), axis=0)
        if MROPE:
            rope_pos = _mrope_positions(
                tl.load(xyz_ptr + dst * 3),
                tl.load(xyz_ptr + dst * 3 + 1),
                tl.load(xyz_ptr + dst * 3 + 2),
                S1,
                S2,
            )
        else:
            rope_pos = first
        _pool_group(
            raw_ptr,
            slots,
            live,
            rope_pos,
            dst,
            wv_ptr,
            wg_ptr,
            ape_ptr,
            norm_ptr,
            inv_freq_ptr,
            buf_ptr,
            buf_page_stride,
            eps,
            PAGE,
        )


def indexpool_decode_update(
    raw_key_proj,
    key_norm_weight,
    key_eps,
    out_loc,
    seq_lens,
    pages,
    raw_keys,
    wv_t,
    wg_t,
    ape,
    key_norm,
    eps,
    inv_freq,
    index_buf,
    page_size,
    rope_xyz=None,
    mrope_section=None,
    kv_page_size=TOKENS_PER_PAGE,
):
    """Decode step of the IndexPool cache: RMSNorm + store of each row's raw key,
    and the pooled FP8 key of every group this step completes.

    raw_key_proj: [R, 128] bf16 (row stride free); seq_lens: [R] int32 including
    this token; pages: [R, NP] int32 page table. With MRoPE, rope_xyz
    [slots, 3] int32 holds each KV slot's (t, h, w) position."""
    rows = raw_key_proj.shape[0]
    if rows == 0:
        return
    if not _use_cuda_kernel(raw_key_proj):
        _indexpool_decode_update_eager(
            raw_key_proj,
            key_norm_weight,
            key_eps,
            out_loc,
            seq_lens,
            pages,
            raw_keys,
            wv_t,
            wg_t,
            ape,
            key_norm,
            eps,
            inv_freq,
            index_buf,
            page_size,
            rope_xyz=rope_xyz,
            mrope_section=mrope_section,
            kv_page_size=kv_page_size,
        )
        return
    assert raw_key_proj.stride(1) == 1
    mrope = mrope_section is not None
    _decode_update_kernel[(rows,)](
        raw_key_proj,
        raw_key_proj.stride(0),
        key_norm_weight,
        key_eps,
        out_loc,
        seq_lens,
        pages,
        pages.stride(0),
        pages.shape[1],
        raw_keys,
        raw_keys.shape[0],
        wv_t,
        wg_t,
        ape,
        key_norm,
        inv_freq,
        index_buf,
        index_buf.stride(0),
        rope_xyz if mrope else raw_keys,
        eps,
        RATIO=4,
        PAGE=page_size,
        MROPE=mrope,
        S1=mrope_section[1] if mrope else 0,
        S2=mrope_section[2] if mrope else 0,
        num_warps=4,
    )


@triton.jit
def _verify_update_kernel(
    key_ptr,  # [R, >=128] bf16 raw key projection (before its RMSNorm)
    key_stride,
    key_norm_ptr,  # [128] bf16 RMSNorm weight of the raw key
    key_eps,
    out_loc_ptr,  # [R] KV slot of each verify row
    start_ptr,  # [B] position of each request's first verify row
    pages_ptr,  # [R, NP] int32 64-token page table (row b * WIDTH is request b)
    pages_stride,
    num_pages,
    raw_ptr,  # [slots, 128] bf16 raw keys
    raw_slots,
    wv_ptr,
    wg_ptr,
    ape_ptr,
    norm_ptr,
    inv_freq_ptr,
    buf_ptr,
    buf_page_stride,
    xyz_ptr,  # [slots, 3] int32 MRoPE positions per KV slot (MROPE only)
    eps,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    MROPE: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    """Target verify: program (b, i) normalizes and stores the raw keys of
    request b's verify rows in its i-th touched group, then pools that group if
    the block completes it."""
    b = tl.program_id(0)
    i = tl.program_id(1)
    base_row = b * WIDTH
    if tl.load(out_loc_ptr + base_row) == 0:
        return
    start = tl.load(start_ptr + b).to(tl.int64)
    group = start // RATIO + i
    j = tl.arange(0, BLOCK_W)
    mine = (j < WIDTH) & ((start + j) // RATIO == group)
    d = tl.arange(0, 128)
    x = tl.load(
        key_ptr + (base_row + j)[:, None] * key_stride + d[None, :],
        mask=mine[:, None],
        other=0.0,
    ).to(tl.float32)
    w = tl.load(key_norm_ptr + d).to(tl.float32)
    key = x * tl.rsqrt(tl.sum(x * x, axis=1) / 128 + key_eps)[:, None] * w[None, :]
    slot = tl.load(out_loc_ptr + base_row + j, mask=mine, other=0).to(tl.int64)
    slot = tl.minimum(tl.maximum(slot, 0), raw_slots - 1)
    tl.store(
        raw_ptr + slot[:, None] * 128 + d[None, :],
        key.to(tl.bfloat16),
        mask=mine[:, None],
    )
    if (group + 1) * RATIO <= start + WIDTH:
        # The pooling threads re-read the keys stored above from global memory.
        tl.debug_barrier()
        rows = tl.arange(0, 16)
        live = rows < RATIO
        first = group * RATIO
        tok = first + tl.where(live, rows, 0)
        page = tl.load(
            pages_ptr + base_row * pages_stride + tl.minimum(tok // 64, num_pages - 1),
            mask=live,
            other=0,
        ).to(tl.int64)
        slots = tl.minimum(tl.maximum(page * 64 + tok % 64, 0), raw_slots - 1)
        dst = tl.sum(tl.where(rows == 0, slots, 0), axis=0)
        if MROPE:
            rope_pos = _mrope_positions(
                tl.load(xyz_ptr + dst * 3),
                tl.load(xyz_ptr + dst * 3 + 1),
                tl.load(xyz_ptr + dst * 3 + 2),
                S1,
                S2,
            )
        else:
            rope_pos = first
        _pool_group(
            raw_ptr,
            slots,
            live,
            rope_pos,
            dst,
            wv_ptr,
            wg_ptr,
            ape_ptr,
            norm_ptr,
            inv_freq_ptr,
            buf_ptr,
            buf_page_stride,
            eps,
            PAGE,
        )


def indexpool_verify_update(
    raw_key_proj,
    key_norm_weight,
    key_eps,
    out_loc,
    block_starts,
    pages,
    raw_keys,
    wv_t,
    wg_t,
    ape,
    key_norm,
    eps,
    inv_freq,
    index_buf,
    page_size,
    rope_xyz=None,
    mrope_section=None,
):
    """Target-verify step of the IndexPool cache: RMSNorm + store of every verify
    row's raw key, and the pooled FP8 key of every group the block completes.

    raw_key_proj: [B * W, 128] bf16 (row stride free), W rows per request;
    out_loc: [B * W] KV slots, request b skipped when out_loc[b * W] == 0
    (CUDA-graph padding); block_starts: [B] position of each request's first
    row; pages: [B * W, NP] int32 64-token page table. With MRoPE, rope_xyz
    [slots, 3] int32 holds each KV slot's (t, h, w) position."""
    bs = block_starts.shape[0]
    if bs == 0:
        return
    width = raw_key_proj.shape[0] // bs
    assert raw_key_proj.stride(1) == 1 and width * bs == raw_key_proj.shape[0]
    assert pages.shape[0] >= bs * width, "pages must hold one row per verify row"
    mrope = mrope_section is not None
    _verify_update_kernel[(bs, (width + 2) // 4 + 1)](
        raw_key_proj,
        raw_key_proj.stride(0),
        key_norm_weight,
        key_eps,
        out_loc,
        block_starts,
        pages,
        pages.stride(0),
        pages.shape[1],
        raw_keys,
        raw_keys.shape[0],
        wv_t,
        wg_t,
        ape,
        key_norm,
        inv_freq,
        index_buf,
        index_buf.stride(0),
        rope_xyz if mrope else raw_keys,
        eps,
        WIDTH=width,
        BLOCK_W=triton.next_power_of_2(width),
        RATIO=4,
        PAGE=page_size,
        MROPE=mrope,
        S1=mrope_section[1] if mrope else 0,
        S2=mrope_section[2] if mrope else 0,
        num_warps=4,
    )


def indexpool_pool_write(
    raw_keys,
    member_slots,
    first_positions,
    write_slots,
    wv_t,
    wg_t,
    ape,
    key_norm,
    eps,
    inv_freq,
    index_buf,
    page_size,
    mrope_section=None,
):
    """Pool each group of raw keys and store its FP8 key at ``write_slots``.

    ``wv_t``/``wg_t`` are the value/gate projection weights transposed to
    [in, out] and contiguous. ``first_positions`` is [G], or [G, 3] with MRoPE."""
    groups = member_slots.shape[0]
    if groups == 0:
        return
    if not _use_cuda_kernel(raw_keys):
        _indexpool_pool_write_eager(
            raw_keys,
            member_slots,
            first_positions,
            write_slots,
            wv_t,
            wg_t,
            ape,
            key_norm,
            eps,
            inv_freq,
            index_buf,
            page_size,
            mrope_section=mrope_section,
        )
        return
    first_positions, pos_stride_g, pos_stride_a, mrope = _mrope_args(
        first_positions.contiguous(), mrope_section
    )
    _pool_write_kernel[(groups,)](
        raw_keys,
        member_slots.contiguous(),
        first_positions,
        write_slots.contiguous(),
        wv_t,
        wg_t,
        ape,
        key_norm,
        inv_freq,
        index_buf,
        index_buf.stride(0),
        pos_stride_g,
        pos_stride_a,
        eps,
        RATIO=member_slots.shape[1],
        PAGE=page_size,
        num_warps=4,
        **mrope,
    )


# Extend scores in row chunks that can start at any row.
@triton.jit(
    do_not_specialize=_PAGE_TABLE_ARGS,
    do_not_specialize_on_alignment=["row_batch_ptr", "pos_ptr"],
)
def _logits_kernel(
    q_ptr,  # [R, H, 128] fp8
    w_ptr,  # [R, H] fp32
    pages_ptr,  # [B, NP] int32
    row_batch_ptr,  # [R] int64
    pos_ptr,  # [R] int64 query positions; groups before the query's are scored
    buf_ptr,
    buf_page_stride,
    out_ptr,  # [R, G] fp32
    pages_stride,
    num_pages,
    G,
    len_ptr,  # [R] int32 scored groups per row (WRITE_LENGTHS)
    H: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    WRITE_LENGTHS: tl.constexpr,
):
    r = tl.program_id(0)
    pos = tl.load(pos_ptr + r)
    upper = tl.where(pos >= 0, pos // RATIO, 0)
    if WRITE_LENGTHS:
        # A length-aware top-k never reads past a row's length: walk only this
        # row's scored blocks, strided over the programs of the row.
        upper = tl.minimum(upper, G)  # Padded positions can exceed the scored width.
        if tl.program_id(1) == 0:
            tl.store(len_ptr + r, upper.to(tl.int32))
        for gb in tl.range(
            tl.program_id(1), tl.cdiv(upper, BLOCK_G), tl.num_programs(1)
        ):
            _logits_block(
                q_ptr,
                w_ptr,
                pages_ptr,
                row_batch_ptr,
                buf_ptr,
                buf_page_stride,
                out_ptr,
                pages_stride,
                num_pages,
                G,
                r,
                gb,
                upper,
                H,
                RATIO,
                PAGE,
                BLOCK_G,
            )
    else:
        gb = tl.program_id(1)
        if gb * BLOCK_G >= upper:
            groups = gb * BLOCK_G + tl.arange(0, BLOCK_G)
            tl.store(out_ptr + r * G + groups, -float("inf"), mask=groups < G)
        else:
            _logits_block(
                q_ptr,
                w_ptr,
                pages_ptr,
                row_batch_ptr,
                buf_ptr,
                buf_page_stride,
                out_ptr,
                pages_stride,
                num_pages,
                G,
                r,
                gb,
                upper,
                H,
                RATIO,
                PAGE,
                BLOCK_G,
            )


@triton.jit
def _logits_block(
    q_ptr,
    w_ptr,
    pages_ptr,
    row_batch_ptr,
    buf_ptr,
    buf_page_stride,
    out_ptr,
    pages_stride,
    num_pages,
    G,
    r,
    gb,
    upper,
    H: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    groups = gb * BLOCK_G + tl.arange(0, BLOCK_G)
    in_range = groups < G
    live = groups < upper
    b = tl.load(row_batch_ptr + r)
    tok = groups * RATIO
    page_col = tl.minimum(tok // 64, num_pages - 1)
    page = tl.load(pages_ptr + b * pages_stride + page_col, mask=live, other=0).to(
        tl.int64
    )
    slot = page * 64 + tok % 64
    kpage = slot // PAGE
    krow = slot % PAGE
    d = tl.arange(0, 128)
    kbase = buf_ptr + kpage * buf_page_stride
    k = (
        tl.load(
            kbase[:, None] + krow[:, None] * 128 + d[None, :],
            mask=live[:, None],
            other=0,
        )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.bfloat16)
    )
    ks = tl.load(
        (kbase + PAGE * 128 + krow * 4).to(tl.pointer_type(tl.float32)),
        mask=live,
        other=0.0,
    )
    hs = tl.arange(0, H)
    q = tl.load(q_ptr + (r * H + hs[:, None]) * 128 + d[None, :]).to(tl.bfloat16)
    w = tl.load(w_ptr + r * H + hs)
    s = tl.dot(q, tl.trans(k))  # [H, BLOCK_G] fp32
    s = tl.maximum(s, 0.0) * w[:, None]
    logits = tl.sum(s, axis=0) * ks
    logits = tl.where(live, logits, -float("inf"))
    tl.store(out_ptr + r * G + groups, logits, mask=in_range)


@triton.jit(
    do_not_specialize=[*_PAGE_TABLE_ARGS, "R"],
    do_not_specialize_on_alignment=["row_batch_ptr", "pos_ptr"],
)
def _logits_rows_kernel(
    q_ptr,  # [R, H, 128] fp8
    w_ptr,  # [R, H] fp32
    pages_ptr,  # [B, NP] int32
    row_batch_ptr,  # [R] int64
    pos_ptr,  # [R] int64
    buf_ptr,
    buf_page_stride,
    out_ptr,  # [R, G] fp32
    pages_stride,
    num_pages,
    R,
    G,
    len_ptr,  # [R] int32 scored groups per row (WRITE_LENGTHS)
    H: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_G: tl.constexpr,
    WRITE_LENGTHS: tl.constexpr,
):
    """BLOCK_R query rows share each tile of pooled keys (one MMA with
    M = BLOCK_R * H). A row block that spans two requests scores row by row."""
    rb = tl.program_id(0)
    gb = tl.program_id(1)
    rows = rb * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = rows < R
    last = tl.minimum(rb * BLOCK_R + BLOCK_R, R) - 1
    groups = gb * BLOCK_G + tl.arange(0, BLOCK_G)
    in_range = groups < G
    pos = tl.load(pos_ptr + rows, mask=row_mask, other=-1)
    upper = tl.where(pos >= 0, pos // RATIO, 0)
    out_offs = rows[:, None].to(tl.int64) * G + groups[None, :]
    out_mask = row_mask[:, None] & in_range[None, :]
    if WRITE_LENGTHS:
        if gb == 0:
            tl.store(len_ptr + rows, tl.minimum(upper, G).to(tl.int32), mask=row_mask)
    if gb * BLOCK_G >= tl.max(upper, axis=0):
        if not WRITE_LENGTHS:
            tl.store(out_ptr + out_offs, -float("inf"), mask=out_mask)
        return
    b_first = tl.load(row_batch_ptr + rb * BLOCK_R)
    b_last = tl.load(row_batch_ptr + last)
    d = tl.arange(0, 128)
    hs = tl.arange(0, H)
    if b_first == b_last:
        live_g = groups < tl.max(upper, axis=0)
        tok = groups * RATIO
        page_col = tl.minimum(tok // 64, num_pages - 1)
        page = tl.load(
            pages_ptr + b_first * pages_stride + page_col, mask=live_g, other=0
        ).to(tl.int64)
        slot = page * 64 + tok % 64
        kpage = slot // PAGE
        krow = slot % PAGE
        kbase = buf_ptr + kpage * buf_page_stride
        k = (
            tl.load(
                kbase[:, None] + krow[:, None] * 128 + d[None, :],
                mask=live_g[:, None],
                other=0,
            )
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.bfloat16)
        )
        ks = tl.load(
            (kbase + PAGE * 128 + krow * 4).to(tl.pointer_type(tl.float32)),
            mask=live_g,
            other=0.0,
        )
        qr = (rows[:, None] * H + hs[None, :]).reshape(BLOCK_R * H)
        qm = tl.broadcast_to(row_mask[:, None], (BLOCK_R, H)).reshape(BLOCK_R * H)
        q = tl.load(
            q_ptr + qr[:, None] * 128 + d[None, :], mask=qm[:, None], other=0.0
        ).to(tl.bfloat16)
        w = tl.load(w_ptr + qr, mask=qm, other=0.0)
        s = tl.dot(q, tl.trans(k))  # [BLOCK_R * H, BLOCK_G]
        s = tl.maximum(s, 0.0) * w[:, None]
        logits = tl.sum(s.reshape(BLOCK_R, H, BLOCK_G), axis=1) * ks[None, :]
        logits = tl.where(groups[None, :] < upper[:, None], logits, -float("inf"))
        tl.store(out_ptr + out_offs, logits, mask=out_mask)
    else:
        for i in tl.static_range(BLOCK_R):
            r = rb * BLOCK_R + i
            if r < R:
                p = tl.load(pos_ptr + r)
                up = tl.where(p >= 0, p // RATIO, 0)
                live = groups < up
                b = tl.load(row_batch_ptr + r)
                tok = groups * RATIO
                page = tl.load(
                    pages_ptr + b * pages_stride + tl.minimum(tok // 64, num_pages - 1),
                    mask=live,
                    other=0,
                ).to(tl.int64)
                slot = page * 64 + tok % 64
                kbase = buf_ptr + (slot // PAGE) * buf_page_stride
                krow = slot % PAGE
                k = (
                    tl.load(
                        kbase[:, None] + krow[:, None] * 128 + d[None, :],
                        mask=live[:, None],
                        other=0,
                    )
                    .to(tl.float8e4nv, bitcast=True)
                    .to(tl.bfloat16)
                )
                ks = tl.load(
                    (kbase + PAGE * 128 + krow * 4).to(tl.pointer_type(tl.float32)),
                    mask=live,
                    other=0.0,
                )
                q = tl.load(q_ptr + (r * H + hs[:, None]) * 128 + d[None, :]).to(
                    tl.bfloat16
                )
                w = tl.load(w_ptr + r * H + hs)
                s = tl.dot(q, tl.trans(k))
                s = tl.maximum(s, 0.0) * w[:, None]
                logits = tl.sum(s, axis=0) * ks
                logits = tl.where(live, logits, -float("inf"))
                tl.store(out_ptr + r.to(tl.int64) * G + groups, logits, mask=in_range)


# Rows from which scoring shares key tiles across query rows.
_LOGITS_ROW_BLOCK_MIN_ROWS = 64
# Programs per row when only the scored blocks are walked; arbitrary, it covers
# 64 * 64 * 4 = 16K tokens of context in one pass.
_LOGITS_DECODE_PROGRAMS_PER_ROW = 64
_LOGITS_ROWS_CONFIG = (8, 128, 4)  # (BLOCK_R, BLOCK_G, num_warps)


def indexpool_logits(
    q_fp8,
    weights,
    pages,
    row_to_batch,
    positions,
    index_buf,
    page_size,
    num_groups,
    lengths=None,
    kv_page_size=TOKENS_PER_PAGE,
):
    """Logits of every row against the pooled groups before its own
    (``positions // 4`` of them); -inf past those up to ``num_groups`` columns.

    With ``lengths`` ([R] int32) the scored group count of each row is written
    there and the columns past it are left unwritten, for a length-aware top-k."""
    rows, heads, _ = q_fp8.shape
    out = torch.empty((rows, num_groups), dtype=torch.float32, device=q_fp8.device)
    write_lengths = lengths is not None
    if rows == 0 or num_groups == 0:
        if write_lengths:
            lengths.zero_()
        return out
    if not _use_cuda_kernel(q_fp8):
        if write_lengths:
            upper = torch.where(
                positions >= 0, positions // 4, torch.zeros_like(positions)
            )
            lengths.copy_(upper.clamp_max(num_groups).to(lengths.dtype))
        return _indexpool_logits_eager(
            q_fp8,
            weights,
            pages,
            row_to_batch,
            positions,
            index_buf,
            page_size,
            num_groups,
            kv_page_size=kv_page_size,
        )
    block = 64
    if rows >= _LOGITS_ROW_BLOCK_MIN_ROWS:
        block_r, block, warps = _LOGITS_ROWS_CONFIG
        _logits_rows_kernel[
            (triton.cdiv(rows, block_r), triton.cdiv(num_groups, block))
        ](
            q_fp8,
            weights,
            pages,
            row_to_batch,
            positions,
            index_buf,
            index_buf.stride(0),
            out,
            pages.stride(0),
            pages.shape[1],
            rows,
            num_groups,
            lengths if write_lengths else positions,
            H=heads,
            RATIO=4,
            PAGE=page_size,
            BLOCK_R=block_r,
            BLOCK_G=block,
            WRITE_LENGTHS=write_lengths,
            num_warps=warps,
        )
        return out
    group_blocks = triton.cdiv(num_groups, block)
    if write_lengths:
        group_blocks = min(group_blocks, _LOGITS_DECODE_PROGRAMS_PER_ROW)
    _logits_kernel[(rows, group_blocks)](
        q_fp8,
        weights,
        pages,
        row_to_batch,
        positions,
        index_buf,
        index_buf.stride(0),
        out,
        pages.stride(0),
        pages.shape[1],
        num_groups,
        lengths if write_lengths else positions,
        H=heads,
        RATIO=4,
        PAGE=page_size,
        BLOCK_G=block,
        WRITE_LENGTHS=write_lengths,
        num_warps=4,
    )
    return out


@triton.jit(do_not_specialize=[*_PAGE_TABLE_ARGS, "K"])
def _expand_kernel(
    picked_ptr,  # [R, K] int64/int32 candidate groups (any order; < 0: none)
    value_ptr,  # [R, K] fp32 their logits (-inf: not a candidate; HAS_VALUES)
    pos_ptr,  # [R] int64
    pages_ptr,  # [B, NP] int32
    row_batch_ptr,  # [R] int64
    offset_ptr,  # [R] int64 ragged offsets (RAGGED only)
    out_ptr,  # [R, TOPK] int32
    pages_stride,
    num_pages,
    K,
    RAGGED: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TOPK: tl.constexpr,
    HAS_VALUES: tl.constexpr,
):
    r = tl.program_id(0)
    pos = tl.load(pos_ptr + r)
    upper = tl.where(pos >= 0, pos // RATIO, 0)
    b = tl.load(row_batch_ptr + r)
    off = 0
    if RAGGED:
        off = tl.load(offset_ptr + r)
    cols = tl.arange(0, TOPK)
    tl.store(out_ptr + r * TOPK + cols, tl.full((TOPK,), -1, tl.int32))
    tl.debug_barrier()
    # History: valid picked groups, packed in order of appearance.
    ks = tl.arange(0, BLOCK_K)
    in_k = ks < K
    group = tl.load(picked_ptr + r * K + ks, mask=in_k, other=-1).to(tl.int64)
    valid = in_k & (group >= 0) & (group < upper)
    if HAS_VALUES:
        val = tl.load(value_ptr + r * K + ks, mask=in_k, other=-float("inf"))
        valid = valid & (val > -float("inf"))
    dst = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    n_hist = tl.sum(valid.to(tl.int32), axis=0)
    for o in tl.static_range(RATIO):
        tok = group * RATIO + o
        if RAGGED:
            v = off + tok
        else:
            page = tl.load(
                pages_ptr + b * pages_stride + tl.minimum(tok // 64, num_pages - 1),
                mask=valid,
                other=0,
            ).to(tl.int64)
            v = page * 64 + tok % 64
        tl.store(out_ptr + r * TOPK + dst * RATIO + o, v.to(tl.int32), mask=valid)
    # Tail: the query's own group up to the query.
    t = tl.arange(0, RATIO)
    tok = upper * RATIO + t
    live = (pos >= 0) & (tok <= pos)
    if RAGGED:
        v = off + tok
    else:
        page = tl.load(
            pages_ptr + b * pages_stride + tl.minimum(tok // 64, num_pages - 1),
            mask=live,
            other=0,
        ).to(tl.int64)
        v = page * 64 + tok % 64
    tl.store(out_ptr + r * TOPK + n_hist * RATIO + t, v.to(tl.int32), mask=live)


def indexpool_expand(
    picked,
    values,
    positions,
    pages,
    row_to_batch,
    ragged_offsets,
    topk,
    kv_page_size=TOKENS_PER_PAGE,
    logical_only=False,
):
    """Packed sparse indices: the valid picked groups' tokens, then the query's
    own group up to the query, then -1. Without ``values``, a negative picked
    group marks an empty slot."""
    rows = positions.shape[0]
    out = torch.empty((rows, topk), dtype=torch.int32, device=positions.device)
    if rows == 0:
        return out
    if not _use_cuda_kernel(positions):
        return _indexpool_expand_eager(
            picked,
            values,
            positions,
            pages,
            row_to_batch,
            ragged_offsets,
            topk,
            kv_page_size=kv_page_size,
            logical_only=logical_only,
        )
    ragged = ragged_offsets is not None
    k = picked.shape[1]
    assert (k + 1) * 4 <= topk, f"{k} picked groups and the tail exceed topk {topk}"
    _expand_kernel[(rows,)](
        picked,
        values if values is not None else picked,
        positions,
        pages,
        row_to_batch,
        ragged_offsets if ragged else positions,
        out,
        pages.stride(0),
        pages.shape[1],
        k,
        RAGGED=ragged,
        RATIO=4,
        # Sized by topk, not k, so short contexts reuse the same kernel.
        BLOCK_K=triton.next_power_of_2(topk // 4),
        TOPK=topk,
        HAS_VALUES=values is not None,
        num_warps=4,
    )
    return out


@triton.jit(do_not_specialize=_PAGE_TABLE_ARGS)
def _window_kernel(
    pos_ptr,
    pages_ptr,
    row_batch_ptr,
    offset_ptr,
    out_ptr,
    pages_stride,
    num_pages,
    WINDOW: tl.constexpr,
    RAGGED: tl.constexpr,
    TOPK: tl.constexpr,
):
    r = tl.program_id(0)
    pos = tl.load(pos_ptr + r)
    cols = tl.arange(0, TOPK)
    first = tl.maximum(pos - WINDOW + 1, 0)
    tok = first + cols
    valid = (pos >= 0) & (tok <= pos)
    if RAGGED:
        off = tl.load(offset_ptr + r)
        val = off + tok
    else:
        b = tl.load(row_batch_ptr + r)
        page_col = tl.minimum(tok // 64, num_pages - 1)
        page = tl.load(pages_ptr + b * pages_stride + page_col, mask=valid, other=0).to(
            tl.int64
        )
        val = page * 64 + tok % 64
    tl.store(out_ptr + r * TOPK + cols, tl.where(valid, val, -1).to(tl.int32))


def window_indices(
    positions,
    pages,
    row_to_batch,
    ragged_offsets,
    window,
    topk,
    kv_page_size=TOKENS_PER_PAGE,
    logical_only=False,
):
    assert window <= topk, f"window {window} exceeds topk {topk}"
    rows = positions.shape[0]
    out = torch.empty((rows, topk), dtype=torch.int32, device=positions.device)
    if rows == 0:
        return out
    if not _use_cuda_kernel(positions):
        return _window_indices_eager(
            positions,
            pages,
            row_to_batch,
            ragged_offsets,
            window,
            topk,
            kv_page_size=kv_page_size,
            logical_only=logical_only,
        )
    ragged = ragged_offsets is not None
    _window_kernel[(rows,)](
        positions,
        pages,
        row_to_batch,
        ragged_offsets if ragged else positions,
        out,
        pages.stride(0),
        pages.shape[1],
        WINDOW=window,
        RAGGED=ragged,
        TOPK=topk,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# PyTorch reference kernels for non-CUDA devices (Ascend NPU / CPU)
# ---------------------------------------------------------------------------

_HADAMARD_128_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_hadamard_128(device: torch.device) -> torch.Tensor:
    mat = _HADAMARD_128_CACHE.get(device)
    if mat is None:
        # Build purely on-device (no H2D torch.tensor(list) copy) so it is safe
        # even if first invoked under ACLGraph/CUDAGraph capture.
        mat = torch.ones((1, 1), dtype=torch.float32, device=device)
        while mat.shape[0] < INDEX_DIM:
            mat = torch.cat(
                [torch.cat([mat, mat], dim=1), torch.cat([mat, -mat], dim=1)],
                dim=0,
            )
        mat = (mat * (INDEX_DIM**-0.5)).contiguous()
        capturing = is_npu() and torch.npu.is_current_stream_capturing()
        if not capturing:
            _HADAMARD_128_CACHE[device] = mat
    return mat


def _mrope_pair_positions_eager(
    positions: torch.Tensor, mrope_section: tuple[int, ...] | None
) -> torch.Tensor:
    """Return [..., 32] float32 positions for the 32 RoPE pairs."""
    if mrope_section is None:
        return positions.to(torch.float32).unsqueeze(-1).expand(*positions.shape, 32)
    if positions.ndim == 1:
        p0 = p1 = p2 = positions.to(torch.float32)
    else:
        p0 = positions[..., 0].to(torch.float32)
        p1 = positions[..., 1].to(torch.float32)
        p2 = positions[..., 2].to(torch.float32)
    pair = torch.arange(32, device=positions.device)
    use_h = (pair % 3 == 1) & (pair < 3 * mrope_section[1])
    use_w = (pair % 3 == 2) & (pair < 3 * mrope_section[2])
    out = p0.unsqueeze(-1).expand(*p0.shape, 32).clone()
    out = torch.where(use_h, p1.unsqueeze(-1), out)
    out = torch.where(use_w, p2.unsqueeze(-1), out)
    return out


def _rope_hadamard_eager(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: tuple[int, ...] | None = None,
) -> torch.Tensor:
    pos_pairs = _mrope_pair_positions_eager(positions, mrope_section)
    while pos_pairs.ndim < x.ndim:
        pos_pairs = pos_pairs.unsqueeze(-2)
    freq = pos_pairs * inv_freq.to(device=x.device, dtype=torch.float32)
    c = torch.cos(freq)
    s = torch.sin(freq)
    xe = x[..., 64::2]
    xo = x[..., 65::2]
    rot = torch.cat([xe * c - xo * s, xo * c + xe * s], dim=-1)
    rot = rot.to(torch.bfloat16).to(torch.float32)
    x_rot = torch.cat([x[..., :64], rot], dim=-1)
    return torch.matmul(x_rot, _get_hadamard_128(x.device))


def _indexpool_query_eager(
    query: torch.Tensor,
    positions: torch.Tensor,
    head_weights: torch.Tensor,
    inv_freq: torch.Tensor,
    num_heads: int,
    mrope_section=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = query.shape[0]
    if rows == 0:
        return (
            torch.empty(
                (0, num_heads, INDEX_DIM), dtype=torch.bfloat16, device=query.device
            ),
            torch.empty((0, num_heads), dtype=torch.float32, device=query.device),
        )
    q_rot = _rope_hadamard_eager(
        query.float(), positions, inv_freq, mrope_section=mrope_section
    )
    q_out = q_rot.to(torch.bfloat16)
    weight_scale = (num_heads**-0.5) * (INDEX_DIM**-0.5)
    w_out = head_weights.float() * weight_scale
    return q_out, w_out


def _write_pooled_keys_eager(
    pooled_rot: torch.Tensor,
    write_slots: torch.Tensor,
    index_buf: torch.Tensor,
    page_size: int,
) -> None:
    if write_slots.numel() == 0:
        return
    valid = write_slots >= 0
    if index_buf.dtype == torch.uint8 and index_buf.ndim == 2:
        if not bool(valid.any()):
            return
        dst = write_slots[valid].to(torch.int64)
        vals = pooled_rot[valid]
        pages = (dst // page_size).clamp(0, index_buf.shape[0] - 1)
        rows = dst % page_size
        amax = vals.abs().amax(dim=-1).clamp_min(1e-4)
        scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
        q = (vals / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX)
        q_bytes = q.to(torch.float8_e4m3fn).view(torch.uint8)
        scale_bytes = scale.to(torch.float32).contiguous().view(torch.uint8).view(-1, 4)
        page_view = index_buf.view(index_buf.shape[0], -1)
        d_col = torch.arange(INDEX_DIM, device=dst.device, dtype=torch.int64)
        s_col = torch.arange(4, device=dst.device, dtype=torch.int64)
        page_view[pages.unsqueeze(1), rows.unsqueeze(1) * INDEX_DIM + d_col] = q_bytes
        page_view[
            pages.unsqueeze(1), page_size * INDEX_DIM + rows.unsqueeze(1) * 4 + s_col
        ] = scale_bytes
    else:
        # Static-shape, zero-sync write for NPU BF16 index_k_buffer (ACLGraph-safe).
        flat = index_buf.view(-1, INDEX_DIM)
        safe_dst = write_slots.to(torch.int64).clamp(0, flat.shape[0] - 1)
        vals = pooled_rot.to(flat.dtype)
        flat[safe_dst] = torch.where(valid.unsqueeze(-1), vals, flat[safe_dst])


def _read_pooled_keys_eager(
    slots: torch.Tensor,
    index_buf: torch.Tensor,
    page_size: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    orig_shape = slots.shape
    flat_slots = slots.reshape(-1).to(torch.int64)
    if index_buf.dtype == torch.uint8 and index_buf.ndim == 2:
        pages = (flat_slots // page_size).clamp(0, index_buf.shape[0] - 1)
        rows = flat_slots % page_size
        n = flat_slots.shape[0]
        page_view = index_buf.view(index_buf.shape[0], -1)
        d_col = torch.arange(INDEX_DIM, device=slots.device, dtype=torch.int64)
        s_col = torch.arange(4, device=slots.device, dtype=torch.int64)
        k_bytes = page_view[pages.unsqueeze(1), rows.unsqueeze(1) * INDEX_DIM + d_col]
        s_bytes = page_view[
            pages.unsqueeze(1), page_size * INDEX_DIM + rows.unsqueeze(1) * 4 + s_col
        ]
        k = k_bytes.contiguous().view(torch.float8_e4m3fn).to(torch.bfloat16).float()
        ks = s_bytes.contiguous().view(torch.float32).view(n, 1)
        out = (k * ks).to(out_dtype)
    else:
        flat = index_buf.view(-1, INDEX_DIM)
        safe = flat_slots.clamp(0, flat.shape[0] - 1)
        out = flat[safe]
        if out.dtype != out_dtype:
            out = out.to(out_dtype)
    return out.view(*orig_shape, INDEX_DIM)


def _pool_groups_math_eager(
    raw_keys: torch.Tensor,
    member_slots: torch.Tensor,
    first_positions: torch.Tensor,
    wv_t: torch.Tensor,
    wg_t: torch.Tensor,
    ape: torch.Tensor,
    key_norm: torch.Tensor,
    eps: float,
    inv_freq: torch.Tensor,
    mrope_section=None,
) -> torch.Tensor:
    safe_slots = member_slots.to(torch.int64).clamp(0, raw_keys.shape[0] - 1)
    x = raw_keys[safe_slots].float()
    values = torch.matmul(x, wv_t.float())
    gates = torch.matmul(x, wg_t.float()) + ape.float().unsqueeze(0)
    p = torch.softmax(gates, dim=1)
    pooled = (values * p).sum(dim=1)
    pooled = (
        pooled
        * torch.rsqrt(pooled.square().mean(dim=-1, keepdim=True) + eps)
        * key_norm.float()
    )
    pooled = pooled.to(torch.bfloat16).to(torch.float32)
    return _rope_hadamard_eager(
        pooled, first_positions, inv_freq, mrope_section=mrope_section
    )


def _indexpool_pool_write_eager(
    raw_keys,
    member_slots,
    first_positions,
    write_slots,
    wv_t,
    wg_t,
    ape,
    key_norm,
    eps,
    inv_freq,
    index_buf,
    page_size,
    mrope_section=None,
) -> None:
    pooled_rot = _pool_groups_math_eager(
        raw_keys,
        member_slots,
        first_positions,
        wv_t,
        wg_t,
        ape,
        key_norm,
        eps,
        inv_freq,
        mrope_section=mrope_section,
    )
    _write_pooled_keys_eager(pooled_rot, write_slots, index_buf, page_size)


def _indexpool_decode_update_eager(
    raw_key_proj,
    key_norm_weight,
    key_eps,
    out_loc,
    seq_lens,
    pages,
    raw_keys,
    wv_t,
    wg_t,
    ape,
    key_norm,
    eps,
    inv_freq,
    index_buf,
    page_size,
    rope_xyz=None,
    mrope_section=None,
    kv_page_size=TOKENS_PER_PAGE,
) -> None:
    ratio = ape.shape[0]
    x = raw_key_proj.float()
    key = (
        x
        * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + key_eps)
        * key_norm_weight.float()
    ).to(torch.bfloat16)
    slots = out_loc.to(torch.int64).clamp(0, raw_keys.shape[0] - 1)
    raw_keys[slots] = key

    # Static-shape, zero-sync group completion (no .any() / nonzero -> ACLGraph-safe).
    pos = seq_lens.to(torch.int64) - 1
    completed = (pos >= 0) & (pos % ratio == ratio - 1)
    req_idx = torch.arange(pos.shape[0], device=pos.device, dtype=torch.int64)
    first = (pos - (ratio - 1)).clamp_min(0)
    tok = first.unsqueeze(-1) + torch.arange(
        ratio, device=pos.device, dtype=torch.int64
    )
    page_col = (tok // kv_page_size).clamp(0, pages.shape[1] - 1)
    req_pages = pages[req_idx.unsqueeze(-1), page_col].to(torch.int64)
    member_slots = (req_pages * kv_page_size + tok % kv_page_size).clamp(
        0, raw_keys.shape[0] - 1
    )
    dst = member_slots[:, 0]
    write_slots = torch.where(completed, dst, torch.full_like(dst, -1))
    if mrope_section is not None and rope_xyz is not None:
        first_positions = rope_xyz[dst]
    else:
        first_positions = first
    _indexpool_pool_write_eager(
        raw_keys,
        member_slots,
        first_positions,
        write_slots,
        wv_t,
        wg_t,
        ape,
        key_norm,
        eps,
        inv_freq,
        index_buf,
        page_size,
        mrope_section=mrope_section,
    )


def _indexpool_logits_eager(
    q_in: torch.Tensor,
    weights: torch.Tensor,
    pages: torch.Tensor,
    row_to_batch: torch.Tensor,
    positions: torch.Tensor,
    index_buf: torch.Tensor,
    page_size: int,
    num_groups: int,
    kv_page_size: int = TOKENS_PER_PAGE,
) -> torch.Tensor:
    rows = q_in.shape[0]
    device = q_in.device
    ratio = 4
    if rows == 0 or num_groups <= 0:
        return torch.full(
            (rows, max(num_groups, 0)),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )
    upper = torch.where(
        positions >= 0,
        positions.to(torch.int64) // ratio,
        torch.zeros(rows, dtype=torch.int64, device=device),
    )
    use_bf16_bmm = (
        q_in.dtype == torch.bfloat16
        and index_buf.dtype == torch.bfloat16
        and q_in.device.type != "cpu"
    )
    read_dtype = torch.bfloat16 if use_bf16_bmm else torch.float32
    q_mat = q_in if use_bf16_bmm else q_in.float()
    w_f = weights.float()
    row_b = row_to_batch.to(torch.int64).unsqueeze(1)
    max_page_col = pages.shape[1] - 1

    # Chunk along G when rows * num_groups is large to bound peak memory while
    # staying 100% static-shape (zero .item() / .tolist() / unique / nonzero).
    g_chunk = 4096 if rows * num_groups > 65536 else num_groups
    out = torch.empty((rows, num_groups), dtype=torch.float32, device=device)
    for g0 in range(0, num_groups, g_chunk):
        g1 = min(num_groups, g0 + g_chunk)
        groups = torch.arange(g0, g1, device=device, dtype=torch.int64)
        tok = groups * ratio
        page_col = (tok // kv_page_size).clamp(0, max_page_col)
        row_pages = pages[row_b, page_col.unsqueeze(0)].to(torch.int64)
        slots = row_pages * kv_page_size + (tok % kv_page_size).unsqueeze(0)
        k_g = _read_pooled_keys_eager(slots, index_buf, page_size, out_dtype=read_dtype)
        s = torch.bmm(q_mat, k_g.transpose(1, 2))
        if s.dtype != torch.float32:
            s = s.float()
        logits_g = (torch.relu(s) * w_f.unsqueeze(-1)).sum(dim=1)
        live = groups.unsqueeze(0) < upper.unsqueeze(1)
        out[:, g0:g1] = torch.where(
            live, logits_g, torch.full_like(logits_g, float("-inf"))
        )
    return out


def _tokens_to_output_indices_eager(
    tok: torch.Tensor,
    pages: torch.Tensor,
    row_to_batch: torch.Tensor,
    ragged_offsets: torch.Tensor | None,
    kv_page_size: int,
    logical_only: bool,
) -> torch.Tensor:
    if logical_only:
        return tok.to(torch.int32)
    if ragged_offsets is not None:
        return (ragged_offsets.unsqueeze(-1) + tok).to(torch.int32)
    safe_tok = tok.clamp_min(0)
    page_col = (safe_tok // kv_page_size).clamp(0, pages.shape[1] - 1)
    page = pages[row_to_batch.unsqueeze(-1), page_col].to(torch.int64)
    return (page * kv_page_size + safe_tok % kv_page_size).to(torch.int32)


def _indexpool_expand_eager(
    picked: torch.Tensor,
    values: torch.Tensor | None,
    positions: torch.Tensor,
    pages: torch.Tensor,
    row_to_batch: torch.Tensor,
    ragged_offsets: torch.Tensor | None,
    topk: int,
    kv_page_size: int = TOKENS_PER_PAGE,
    logical_only: bool = False,
) -> torch.Tensor:
    ratio = 4
    rows = positions.shape[0]
    k = picked.shape[1]
    assert (k + 1) * ratio <= topk, f"{k} picked groups and the tail exceed topk {topk}"
    device = positions.device

    pos = positions.to(torch.int64)
    upper = torch.where(pos >= 0, pos // ratio, torch.zeros_like(pos))
    group = picked.to(torch.int64)
    valid = (group >= 0) & (group < upper.unsqueeze(1))
    if values is not None:
        valid = valid & (values > float("-inf"))

    dst_group = torch.cumsum(valid.to(torch.int64), dim=1) - 1
    n_hist = valid.to(torch.int64).sum(dim=1)

    # Extra trash column at index `topk` absorbs masked writes via static-shape
    # scatter_ (zero bool(.any()) syncs, zero boolean indexing -> ACLGraph-safe).
    out = torch.full((rows, topk + 1), -1, dtype=torch.int32, device=device)
    offsets_r = torch.arange(ratio, device=device, dtype=torch.int64)

    if k > 0:
        hist_tok = (group.unsqueeze(-1) * ratio + offsets_r).reshape(rows, k * ratio)
        hist_vals = _tokens_to_output_indices_eager(
            hist_tok, pages, row_to_batch, ragged_offsets, kv_page_size, logical_only
        )
        hist_valid = valid.unsqueeze(-1).expand(rows, k, ratio).reshape(rows, k * ratio)
        hist_dst = (dst_group.unsqueeze(-1) * ratio + offsets_r).reshape(
            rows, k * ratio
        )
        safe_hist_dst = torch.where(
            hist_valid, hist_dst.clamp(0, topk - 1), torch.full_like(hist_dst, topk)
        )
        safe_hist_vals = torch.where(
            hist_valid, hist_vals, torch.full_like(hist_vals, -1)
        )
        out.scatter_(1, safe_hist_dst, safe_hist_vals)

    tail_tok = upper.unsqueeze(1) * ratio + offsets_r.unsqueeze(0)
    tail_live = (pos.unsqueeze(1) >= 0) & (tail_tok <= pos.unsqueeze(1))
    tail_vals = _tokens_to_output_indices_eager(
        tail_tok, pages, row_to_batch, ragged_offsets, kv_page_size, logical_only
    )
    tail_dst = n_hist.unsqueeze(1) * ratio + offsets_r.unsqueeze(0)
    safe_tail_dst = torch.where(
        tail_live, tail_dst.clamp(0, topk - 1), torch.full_like(tail_dst, topk)
    )
    safe_tail_vals = torch.where(tail_live, tail_vals, torch.full_like(tail_vals, -1))
    out.scatter_(1, safe_tail_dst, safe_tail_vals)
    return out[:, :topk].contiguous()


def _window_indices_eager(
    positions: torch.Tensor,
    pages: torch.Tensor,
    row_to_batch: torch.Tensor,
    ragged_offsets: torch.Tensor | None,
    window: int,
    topk: int,
    kv_page_size: int = TOKENS_PER_PAGE,
    logical_only: bool = False,
) -> torch.Tensor:
    device = positions.device
    pos = positions.to(torch.int64)
    cols = torch.arange(topk, device=device, dtype=torch.int64)
    first = (pos - window + 1).clamp_min(0)
    tok = first.unsqueeze(1) + cols.unsqueeze(0)
    valid = (pos.unsqueeze(1) >= 0) & (tok <= pos.unsqueeze(1))
    vals = _tokens_to_output_indices_eager(
        tok, pages, row_to_batch, ragged_offsets, kv_page_size, logical_only
    )
    return torch.where(valid, vals, torch.full_like(vals, -1))
