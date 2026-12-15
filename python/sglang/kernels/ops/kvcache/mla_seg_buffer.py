"""Seg-packed MLA KV pages for aiter's gfx1250 non-persistent asm MLA decode.

The kernel reads each KV page as ``[page_size x nope | page_size x rope]``
instead of ``page_size`` token rows of ``[nope | rope]``. The pool keeps its
``(num_slots, 1, nope + rope)`` shape and byte size; only the placement of a
token inside its page changes, so token ``loc`` lives at

    nope: page * page_size * (nope + rope) + slot * nope
    rope: page * page_size * (nope + rope) + page_size * nope + slot * rope

with ``page, slot = divmod(loc, page_size)``.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _seg_offsets(loc, PAGE_SIZE: tl.constexpr, NOPE: tl.constexpr, ROPE: tl.constexpr):
    page = loc // PAGE_SIZE
    slot = loc % PAGE_SIZE
    base = page * (PAGE_SIZE * (NOPE + ROPE))
    return base + slot * NOPE, base + PAGE_SIZE * NOPE + slot * ROPE


@triton.jit
def _seg_write_kernel(
    kv_ptr,
    nope_ptr,
    rope_ptr,
    loc_ptr,
    nope_stride,
    rope_stride,
    PAGE_SIZE: tl.constexpr,
    NOPE: tl.constexpr,
    ROPE: tl.constexpr,
    DCP_RANK: tl.constexpr = 0,
    DCP_WORLD_SIZE: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    loc = tl.load(loc_ptr + pid).to(tl.int64)
    # Slot 0 is the padded dummy slot; same skip as set_mla_kv_buffer_triton.
    # Under DCP the loc is widened: this rank stores the ids it owns, at
    # row loc // DCP_WORLD_SIZE.
    valid = (loc != 0) & (loc % DCP_WORLD_SIZE == DCP_RANK)
    loc = loc // DCP_WORLD_SIZE
    nope_off, rope_off = _seg_offsets(loc, PAGE_SIZE, NOPE, ROPE)
    offs_n = tl.arange(0, NOPE)
    tl.store(
        kv_ptr + nope_off + offs_n,
        tl.load(nope_ptr + pid * nope_stride + offs_n),
        mask=valid & (offs_n < NOPE),
    )
    offs_r = tl.arange(0, ROPE)
    tl.store(
        kv_ptr + rope_off + offs_r,
        tl.load(rope_ptr + pid * rope_stride + offs_r),
        mask=valid & (offs_r < ROPE),
    )


@triton.jit
def _seg_read_kernel(
    kv_ptr,
    nope_ptr,
    rope_ptr,
    loc_ptr,
    nope_stride,
    rope_stride,
    PAGE_SIZE: tl.constexpr,
    NOPE: tl.constexpr,
    ROPE: tl.constexpr,
):
    pid = tl.program_id(0)
    loc = tl.load(loc_ptr + pid).to(tl.int64)
    nope_off, rope_off = _seg_offsets(loc, PAGE_SIZE, NOPE, ROPE)
    offs_n = tl.arange(0, NOPE)
    nope = tl.load(kv_ptr + nope_off + offs_n)
    tl.store(
        nope_ptr + pid * nope_stride + offs_n,
        nope.to(nope_ptr.dtype.element_ty),
    )
    offs_r = tl.arange(0, ROPE)
    rope = tl.load(kv_ptr + rope_off + offs_r)
    tl.store(
        rope_ptr + pid * rope_stride + offs_r,
        rope.to(rope_ptr.dtype.element_ty),
    )


def _row_stride(t: torch.Tensor) -> int:
    assert t.stride(-1) == 1
    return t.stride(0)


def seg_set_mla_kv_buffer(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
    page_size: int,
    dcp_world_size: int = 1,
    dcp_rank: int = 0,
) -> None:
    """Scatter token rows into seg-packed pages. Inputs already in pool dtype.

    With ``dcp_world_size > 1``, ``loc`` holds DCP-widened ids: only the ids
    this rank owns are stored, at their collapsed rows.
    """
    n = loc.numel()
    if n == 0:
        return
    nope_dim = cache_k_nope.shape[-1]
    rope_dim = cache_k_rope.shape[-1]
    assert kv_buffer.is_contiguous() and kv_buffer.shape[-1] == nope_dim + rope_dim
    nope = cache_k_nope.reshape(n, nope_dim)
    rope = cache_k_rope.reshape(n, rope_dim)
    _seg_write_kernel[(n,)](
        kv_buffer,
        nope,
        rope,
        loc,
        _row_stride(nope),
        _row_stride(rope),
        PAGE_SIZE=page_size,
        NOPE=nope_dim,
        ROPE=rope_dim,
        DCP_RANK=dcp_rank,
        DCP_WORLD_SIZE=dcp_world_size,
    )


def seg_get_mla_kv_buffer(
    kv_buffer: torch.Tensor,
    loc: torch.Tensor,
    cache_k_nope: torch.Tensor,
    cache_k_rope: torch.Tensor,
    page_size: int,
) -> None:
    """Gather token rows out of seg-packed pages, casting to the output dtype."""
    n = loc.numel()
    if n == 0:
        return
    nope_dim = cache_k_nope.shape[-1]
    rope_dim = cache_k_rope.shape[-1]
    assert kv_buffer.is_contiguous() and kv_buffer.shape[-1] == nope_dim + rope_dim
    nope = cache_k_nope.view(n, nope_dim)
    rope = cache_k_rope.view(n, rope_dim)
    _seg_read_kernel[(n,)](
        kv_buffer,
        nope,
        rope,
        loc,
        _row_stride(nope),
        _row_stride(rope),
        PAGE_SIZE=page_size,
        NOPE=nope_dim,
        ROPE=rope_dim,
    )


@triton.jit
def _page_table_kernel(
    req_to_token_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    last_page_len_ptr,
    req_to_token_stride,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    DCP_RANK: tl.constexpr = 0,
    DCP_WORLD_SIZE: tl.constexpr = 1,
):
    b = tl.program_id(0)
    rp = tl.load(req_pool_indices_ptr + b).to(tl.int64)
    seq = tl.load(seq_lens_ptr + b).to(tl.int32)
    # This rank's share of the token-interleaved sequence.
    seq = (tl.maximum(seq, 0) + DCP_WORLD_SIZE - 1 - DCP_RANK) // DCP_WORLD_SIZE
    seq = tl.maximum(seq, 1)
    n_pages = tl.cdiv(seq, PAGE_SIZE)
    start = tl.load(kv_indptr_ptr + b)
    tl.store(last_page_len_ptr + b, seq - (n_pages - 1) * PAGE_SIZE)
    row = req_to_token_ptr + rp * req_to_token_stride
    # A widened page of PAGE_SIZE * DCP_WORLD_SIZE ids is backed by physical
    # page id // (PAGE_SIZE * DCP_WORLD_SIZE) on every rank.
    span = PAGE_SIZE * DCP_WORLD_SIZE
    for p0 in range(0, n_pages, BLOCK):
        p = p0 + tl.arange(0, BLOCK)
        mask = p < n_pages
        tok = tl.load(row + p * span, mask=mask, other=0)
        tl.store(kv_indices_ptr + start + p, (tok // span).to(tl.int32), mask=mask)


def build_mla_page_table(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    page_size: int,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    last_page_len: torch.Tensor,
    dcp_world_size: int = 1,
    dcp_rank: int = 0,
) -> None:
    """Page-level ragged indptr / page ids / last-page lengths, graph safe.

    ``kv_indptr`` holds ``bs + 1`` entries; a zero length counts as one token
    so cuda-graph padding rows still point at a real (dummy) page.
    With ``dcp_world_size > 1`` the table covers this rank's shard of each
    sequence (token ``pos`` lives on rank ``pos % dcp_world_size``).
    """
    bs = req_pool_indices.shape[0]
    local_lens = (
        seq_lens.clamp_min(0) + dcp_world_size - 1 - dcp_rank
    ) // dcp_world_size
    n_pages = (local_lens.clamp_min(1) + page_size - 1) // page_size
    kv_indptr[:1].zero_()
    torch.cumsum(n_pages.to(torch.int32), dim=0, out=kv_indptr[1 : bs + 1])
    _page_table_kernel[(bs,)](
        req_to_token,
        req_pool_indices,
        seq_lens,
        kv_indptr,
        kv_indices,
        last_page_len,
        req_to_token.stride(0),
        PAGE_SIZE=page_size,
        BLOCK=256,
        DCP_RANK=dcp_rank,
        DCP_WORLD_SIZE=dcp_world_size,
    )


@triton.jit
def _quant_pad_q_kernel(
    q_ptr,
    out_ptr,
    scale_ptr,
    q_row_stride,
    out_row_stride,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < DIM
    x = tl.load(q_ptr + row * q_row_stride + offs, mask=mask, other=0.0).to(tl.float32)
    inv = 1.0 / tl.load(scale_ptr)
    y = tl.clamp(x * inv, -FP8_MAX, FP8_MAX)
    tl.store(
        out_ptr + row * out_row_stride + offs,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def quant_pad_mla_q(
    q: torch.Tensor,
    fp8_dtype: torch.dtype,
    scale: Optional[torch.Tensor] = None,
    padded_dim: int = 768,
):
    """bf16 ``(T, H, D)`` Q -> fp8 rows of ``padded_dim`` and a per-tensor scale.

    ``scale`` None computes a dynamic per-tensor scale (one extra reduction);
    otherwise values are divided by it and saturated.
    Returns the ``(T, H, D)`` view of the padded buffer and the fp32 scale.
    """
    t, h, d = q.shape
    fp8_max = torch.finfo(fp8_dtype).max
    if scale is None:
        scale = (q.abs().amax().float() / fp8_max).clamp_min(1e-10).reshape(1)
    out = torch.empty((t, h, padded_dim), dtype=fp8_dtype, device=q.device)
    rows = q.reshape(t * h, d)
    if t:
        _quant_pad_q_kernel[(t * h,)](
            rows,
            out,
            scale,
            rows.stride(0),
            padded_dim,
            DIM=d,
            BLOCK=triton.next_power_of_2(d),
            FP8_MAX=fp8_max,
        )
    return out[..., :d], scale


@triton.jit
def _mask_empty_rows_kernel(
    o_ptr,
    lse_ptr,
    empty_ptr,
    O_ROW: tl.constexpr,
    LSE_ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(empty_ptr + row) != 0:
        for start in range(0, O_ROW, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            tl.store(
                o_ptr + row * O_ROW + offs,
                tl.zeros([BLOCK], dtype=o_ptr.dtype.element_ty),
                mask=offs < O_ROW,
            )
        for start in range(0, LSE_ROW, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            tl.store(
                lse_ptr + row * LSE_ROW + offs,
                tl.full([BLOCK], float("-inf"), dtype=lse_ptr.dtype.element_ty),
                mask=offs < LSE_ROW,
            )


def mask_empty_mla_rows(
    o: torch.Tensor, lse: torch.Tensor, empty: torch.Tensor
) -> None:
    """``o[empty] = 0`` and ``lse[empty] = -inf`` in one launch that writes the
    empty rows only. ``o`` is ``(T, H, D)``, ``lse`` ``(T, H)``, ``empty`` a
    bool ``(T,)``."""
    t = empty.shape[0]
    if t == 0:
        return
    assert o.is_contiguous() and lse.is_contiguous() and empty.is_contiguous()
    assert o.shape[0] == t and lse.shape[0] == t and empty.dtype == torch.bool
    _mask_empty_rows_kernel[(t,)](
        o,
        lse,
        empty.view(torch.uint8),
        O_ROW=o[0].numel(),
        LSE_ROW=lse[0].numel(),
        BLOCK=1024,
    )
