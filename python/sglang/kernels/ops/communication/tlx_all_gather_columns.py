"""gfx950 TLX all-gather along the last dimension: ``out[t, p * C + j] = peer_p.x[t, j]`` for every rank ``p``, pulled
straight from the peers' symmetric workspace inputs into the column-concatenated output in one launch (an all-gather
into a rank-major buffer and the permute copy, fused). The data moves as 32-bit words, so any dtype works when a row
of ``x`` is a whole number of 16-byte lane vectors.

The barriers, lane layout and per-program counters are those of the pulled collectives (``tlx_collectives_pull``), so
it shares their workspace: the first barrier tells every rank that the peers' inputs are complete, the second keeps a
rank from returning (and its caller from overwriting the input) while a peer may still read it. From 1 MiB per peer
block, programs each read one peer (``_all_gather_columns_by_peer_kernel``), as the pulled all-gather does
(``tlx_collectives_pull.BY_PEER_MIN_BYTES``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from sglang.kernels.ops.communication.tlx_collectives_all_reduce import (
    MAX_PROGRAMS,
    _barrier,
    _lane_layout,
    _signals,
)
from sglang.kernels.ops.communication.tlx_collectives_pull import (
    BY_PEER_BLOCK,
    BY_PEER_MIN_BYTES,
    BY_PEER_NW,
    BY_PEER_SLOTS,
)

# 16 bytes per lane and peer per iteration, as int32 words; one wave per program (remote reads are latency bound).
VEC = 4
NW = 1
BLOCK = 64 * VEC * NW


@triton.jit
def _all_gather_columns_kernel(
    BUF_PTRS,
    SIG_PTRS,
    FLAGS,
    OUT,
    words,
    src_off,
    row_words,
    out_stride,
    rank,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    NW: tl.constexpr,
    VEC: tl.constexpr,
):
    """``OUT[t * out_stride + p * row_words + j] = peer_p[src_off + t * row_words + j]`` for ``t * row_words + j <
    words``, all in 32-bit words."""
    pid = tl.program_id(0)
    count = tl.load(FLAGS + pid)
    base = tl.load(BUF_PTRS + tl.arange(0, W)).to(tl.pointer_type(tl.int32))
    peers = tl.multiple_of(base, [16])[:, None]
    peer_sig, own = _signals(SIG_PTRS, rank, W)
    _barrier(peer_sig, own, rank, 0, count + 1, W, False)
    layout: tl.constexpr = _lane_layout(W, BLOCK, NW, VEC)
    p = tl.arange(0, W)[:, None]
    for start in range(pid * BLOCK, words, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)[None, :]
        row = offs // row_words
        mask = tlx.require_layout((offs < words) & (p >= 0), layout)
        src = tl.max_contiguous(
            tl.multiple_of(tlx.require_layout(peers + src_off + offs, layout), [1, 16]),
            [1, VEC],
        )
        # row_words and out_stride are multiples of VEC (checked by the wrapper): a lane vector never straddles a row.
        dst = tl.max_contiguous(
            tl.multiple_of(
                tlx.require_layout(
                    OUT
                    + row.to(tl.int64) * out_stride
                    + p * row_words
                    + offs
                    - row * row_words,
                    layout,
                ),
                [1, 16],
            ),
            [1, VEC],
        )
        tl.store(dst, tl.load(src, mask=mask), mask=mask)
    _barrier(peer_sig, own, rank, 1, count + 2, W, False)
    tl.store(FLAGS + pid, count + 2)


@triton.jit
def _all_gather_columns_by_peer_kernel(
    BUF_PTRS,
    SIG_PTRS,
    FLAGS,
    OUT,
    words,
    src_off,
    row_words,
    out_stride,
    rank,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    VEC: tl.constexpr,
):
    """``_all_gather_columns_kernel``'s copy with program ``pid`` reading only peer ``pid % W``."""
    pid = tl.program_id(0)
    count = tl.load(FLAGS + pid)
    peer_sig, own = _signals(SIG_PTRS, rank, W)
    _barrier(peer_sig, own, rank, 0, count + 1, W, False)
    peer = pid % W
    slots = tl.num_programs(0) // W
    src = tl.multiple_of(
        tl.load(BUF_PTRS + peer).to(tl.pointer_type(tl.int32)) + src_off, 16
    )
    dst = OUT + peer * row_words
    for start in range(pid // W * BLOCK, words, slots * BLOCK):
        offs = tl.max_contiguous(tl.multiple_of(start + tl.arange(0, BLOCK), VEC), VEC)
        mask = offs < words
        row = offs // row_words
        # row_words and out_stride are multiples of VEC: a lane vector never straddles a row.
        d = tl.max_contiguous(
            tl.multiple_of(row.to(tl.int64) * out_stride + offs - row * row_words, VEC),
            VEC,
        )
        tl.store(dst + d, tl.load(src + offs, mask=mask), mask=mask)
    _barrier(peer_sig, own, rank, 1, count + 2, W, False)
    tl.store(FLAGS + pid, count + 2)


def all_gather_columns_supported(x: torch.Tensor, workspace, out: torch.Tensor) -> bool:
    """2-D ``x [rows, C]`` that is a contiguous view of ``workspace``'s symmetric input at a 16-byte offset, ``out
    [rows, world * C]`` of ``x``'s dtype with unit column stride, and a row of ``x`` and ``out``'s row stride whole
    numbers of 16-byte vectors."""
    if x.dim() != 2 or out.dim() != 2 or x.dtype != out.dtype or not x.is_contiguous():
        return False
    size = x.element_size()
    off = workspace.offset(x)
    return (
        out.shape[0] == x.shape[0]
        and out.shape[1] == workspace.world * x.shape[1]
        and out.stride(1) == 1
        and x.shape[1] * size % 16 == 0
        and out.stride(0) * size % 16 == 0
        and off is not None
        and off % 16 == 0
    )


def all_gather_columns(x: torch.Tensor, workspace, out: torch.Tensor) -> torch.Tensor:
    """``out[:, p * C:(p + 1) * C]`` = rank ``p``'s ``x``. Collective: every rank calls it with the same shapes and the
    same view of the workspace."""
    size = x.element_size()
    row_words = x.shape[1] * size // 4
    words = x.shape[0] * row_words
    if words == 0:
        return out
    W = workspace.world
    if words * 4 >= BY_PEER_MIN_BYTES and W * BY_PEER_SLOTS <= MAX_PROGRAMS:
        _all_gather_columns_by_peer_kernel[
            (W * min(BY_PEER_SLOTS, triton.cdiv(words, BY_PEER_BLOCK)),)
        ](
            workspace.buf_ptrs,
            workspace.sig_ptrs,
            workspace.flags,
            out.view(torch.int32),
            words,
            workspace.offset(x) // 4,
            row_words,
            out.stride(0) * size // 4,
            workspace.rank,
            W=W,
            BLOCK=BY_PEER_BLOCK,
            VEC=VEC,
            num_warps=BY_PEER_NW,
            num_stages=1,
        )
        return out
    programs = min(MAX_PROGRAMS, triton.cdiv(words, BLOCK))
    _all_gather_columns_kernel[(programs,)](
        workspace.buf_ptrs,
        workspace.sig_ptrs,
        workspace.flags,
        out.view(torch.int32),
        words,
        workspace.offset(x) // 4,
        row_words,
        out.stride(0) * size // 4,
        workspace.rank,
        W=workspace.world,
        BLOCK=BLOCK,
        NW=NW,
        VEC=VEC,
        num_warps=NW,
        num_stages=1,
    )
    return out
