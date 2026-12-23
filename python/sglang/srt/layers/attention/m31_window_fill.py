"""Derived from DFlash. Fill the M3.1 window and all four prefix arrays.

Outputs:
  qo_indptr[0..bs]         = b * L
  kv_indptr[0..bs]         = cumsum(seq_lens)
  window_kv_indptr[0..bs]  = cumsum(min(seq, W))
  window_kv_offsets[b]     = seq[b] - min(seq[b], W)
  window_kv_indices[w_indptr[b] + i] = req_to_token[rpi[b], off[b] + i]
  mask_indptr[0..bs]       = cumsum(L * (seq + L))
"""

import triton
import triton.language as tl


@triton.jit
def _draft_verify_meta_kernel(
    seq_lens_ptr,
    rpi_ptr,
    r2t_ptr,
    stride_r2t,
    floors,
    qo_indptr_ptr,
    kv_indptr_ptr,
    w_indptr_ptr,
    w_indices_ptr,
    w_offsets_ptr,
    mask_indptr_ptr,
    bs,
    L,
    W,
    HAS_WINDOW: tl.constexpr,
    RING_ROWS: tl.constexpr,
    RING_PAGE: tl.constexpr,
    BLOCK_BS: tl.constexpr,
    BLOCK: tl.constexpr,
    NCHUNK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    offs_bs = tl.arange(0, BLOCK_BS)
    seqs = tl.load(seq_lens_ptr + offs_bs, mask=offs_bs < bs, other=0).to(tl.int64)
    before = offs_bs < b
    seq_b = tl.load(seq_lens_ptr + b).to(tl.int64)
    kv_start = tl.sum(tl.where(before, seqs, 0), 0)
    if HAS_WINDOW:
        if RING_ROWS:
            slots = tl.load(rpi_ptr + offs_bs, mask=offs_bs < bs, other=0)
            valid_from = tl.load(floors + slots, mask=(offs_bs < bs) & (slots >= 0), other=0)
            wls = tl.minimum(tl.maximum(seqs - valid_from, 0), W)
            wl_b = tl.sum(tl.where(offs_bs == b, wls, 0), 0)
        else:
            wls = tl.minimum(seqs, W)
            wl_b = tl.minimum(seq_b, W)
        w_start = tl.sum(tl.where(before, wls, 0), 0)
        off_b = seq_b - wl_b
    if c == 0:
        if b == 0:
            tl.store(qo_indptr_ptr, 0)
            tl.store(kv_indptr_ptr, 0)
            tl.store(mask_indptr_ptr, 0)
            if HAS_WINDOW:
                tl.store(w_indptr_ptr, 0)
        tl.store(qo_indptr_ptr + b + 1, (b + 1) * L)
        tl.store(kv_indptr_ptr + b + 1, (kv_start + seq_b).to(tl.int32))
        incl = offs_bs <= b
        mlen = tl.sum(tl.where(incl, L * (seqs + L), 0), 0)
        tl.store(mask_indptr_ptr + b + 1, mlen)
        if HAS_WINDOW:
            tl.store(w_indptr_ptr + b + 1, (w_start + wl_b).to(tl.int32))
            tl.store(w_offsets_ptr + b, off_b.to(tl.int32))
    slot = tl.load(rpi_ptr + b).to(tl.int64)
    row = slot * stride_r2t
    if HAS_WINDOW:
        for start in range(c * BLOCK, wl_b, NCHUNK * BLOCK):
            i = start + tl.arange(0, BLOCK)
            m = i < wl_b
            if RING_ROWS:
                loc = RING_PAGE + slot * RING_ROWS + (off_b + i) % RING_ROWS
                tok = tl.where(slot >= 0, loc, 0)
            else:
                tok = tl.load(r2t_ptr + row + off_b + i, mask=m, other=0)
            tl.store(w_indices_ptr + w_start + i, tok.to(tl.int64), mask=m)


def fill_draft_verify_metadata(
    *,
    bs,
    seq_lens,
    req_pool_indices,
    req_to_token,
    num_tokens_per_req,
    qo_indptr,
    kv_indptr,
    mask_indptr,
    window_size=None,
    window_kv_indptr=None,
    window_kv_indices=None,
    window_kv_offsets=None,
    ring=None,
):
    if not (window_size == 4095 and num_tokens_per_req in (3, 7) and 1 <= bs <= 128):
        raise ValueError(f"Unexpected DSpark window metadata shape bs={bs} L={num_tokens_per_req} W={window_size}")
    has_window = True
    BLOCK_BS = max(16, triton.next_power_of_2(bs))
    NCHUNK = 4
    dummy = kv_indptr
    _draft_verify_meta_kernel[(bs, NCHUNK)](
        seq_lens,
        req_pool_indices,
        req_to_token,
        req_to_token.stride(0),
        ring.min_pos if ring is not None else dummy,
        qo_indptr,
        kv_indptr,
        window_kv_indptr if has_window else dummy,
        window_kv_indices,
        window_kv_offsets if has_window else dummy,
        mask_indptr,
        bs,
        int(num_tokens_per_req),
        int(window_size) if has_window else 0,
        HAS_WINDOW=has_window,
        RING_ROWS=ring.rows_per_req if ring is not None else 0,
        RING_PAGE=ring.sink_rows if ring is not None else 0,
        BLOCK_BS=BLOCK_BS,
        BLOCK=1024,
        NCHUNK=NCHUNK,
        num_warps=4,
    )


@triton.jit
def _ring_indices_kernel(
    slots, starts, lengths, indptr, out,
    PAGE: tl.constexpr, ROWS: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    slot = tl.load(slots + row).to(tl.int64)
    first_pos = tl.load(starts + row).to(tl.int64)
    n = tl.load(lengths + row)
    first_dest = tl.load(indptr + row)
    loc = PAGE + slot * ROWS + (first_pos + col) % ROWS
    tl.store(out + first_dest + col, tl.where(slot >= 0, loc, 0), mask=col < n)


def fill_ring_indices(slots, starts, lengths, indptr, out, width, page, rows):
    """Gather DSpark window row IDs without touching the target page table."""
    if not slots.numel():
        return
    tile = 512
    _ring_indices_kernel[(slots.numel(), triton.cdiv(width, tile))](
        slots.contiguous(), starts.contiguous(), lengths.contiguous(),
        indptr, out, page, rows, tile, num_warps=4,
    )
