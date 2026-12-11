# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/collectives/_pull.py at f1fbbeaaf (MIT); see kernels/README.md.
"""Pull copy over xGMI peer pointers on gfx950, shared by ``all_gather`` and ``all_to_all``.

Every rank reads its blocks straight out of the peers' symmetric input buffers. Each lane owns a 16-byte slice of a
chunk and loads it from all ``W`` peers at once (the pinned layout of ``all_reduce`` keeps the ``W`` copies in one
lane's registers, so a lane has ``W`` remote reads in flight), then stores peer ``p``'s slice into output block ``p``.
The data moves as 32-bit words, so any dtype works as long as a rank's block is a whole number of 16-byte slices.

Local edit (not upstream yet): from ``BY_PEER_MIN_BYTES`` per peer block, ``_pull_by_peer_kernel`` gives each program a
single peer, as aiter's custom all-gather splits its waves: a wave then streams one peer's block contiguously instead
of interleaving W remote streams, which raises the inbound rate on 8 x MI355X from ~228 GB/s to 370-385 GB/s
(eager, tlx_ports/ag/bench_bypeer.py: 16 MB per rank 482 -> 284 us, 4 MB 123 -> 76 us, 1 MB 29 -> 25 us; below
~0.75 MB the all-peers kernel's barrier-bound launch stays faster).

Barriers are those of ``all_reduce``: the first tells every rank that the peers' inputs are complete, the second keeps
a rank from returning (and its caller from overwriting the input) while a peer may still read it. The per-program
counters live in the workspace's ``flags``, which every collective of the workspace advances the same way.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from sglang.kernels.ops.communication.tlx_collectives_all_reduce import MAX_PROGRAMS, _barrier, _lane_layout, _signals

# 16 bytes per lane and peer per iteration, as int32 words.
VEC = 4
# One wave per program, as in ``all_reduce``: remote reads are latency bound, so programs (each with W reads in
# flight per lane) are spread over the CUs rather than made wider.
NW = 1
BLOCK = 64 * VEC * NW


@triton.jit
def _peer_words(ptrs, W: tl.constexpr):
    base = tl.load(ptrs + tl.arange(0, W)).to(tl.pointer_type(tl.int32))
    return tl.multiple_of(base, [16])[:, None]


@triton.jit
def _pull_kernel(BUF_PTRS, SIG_PTRS, FLAGS, OUT, words, src_off, out_stride, rank, W: tl.constexpr, BLOCK: tl.constexpr,
                 NW: tl.constexpr, VEC: tl.constexpr):
    """``OUT[p * out_stride + i] = peer_p[src_off + i]`` for ``i < words``, all in 32-bit words."""
    pid = tl.program_id(0)
    count = tl.load(FLAGS + pid)
    peers = _peer_words(BUF_PTRS, W)
    peer_sig, own = _signals(SIG_PTRS, rank, W)
    _barrier(peer_sig, own, rank, 0, count + 1, W, False)
    layout: tl.constexpr = _lane_layout(W, BLOCK, NW, VEC)
    rows = tl.arange(0, W)[:, None]
    for start in range(pid * BLOCK, words, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)[None, :]
        mask = tlx.require_layout((offs < words) & (rows >= 0), layout)
        src = tl.max_contiguous(tl.multiple_of(tlx.require_layout(peers + src_off + offs, layout), [1, 4 * VEC]),
                                [1, VEC])
        dst = tl.max_contiguous(
            tl.multiple_of(tlx.require_layout(OUT + rows * out_stride + offs, layout), [1, 4 * VEC]), [1, VEC])
        tl.store(dst, tl.load(src, mask=mask), mask=mask)
    _barrier(peer_sig, own, rank, 1, count + 2, W, False)
    tl.store(FLAGS + pid, count + 2)


# One-peer programs: 4 waves each, 16 per peer (128 programs at W = 8), from 1 MiB per peer block.
BY_PEER_MIN_BYTES = 1 << 20
BY_PEER_NW = 4
BY_PEER_SLOTS = 16
BY_PEER_BLOCK = 64 * VEC * BY_PEER_NW


@triton.jit
def _pull_by_peer_kernel(BUF_PTRS, SIG_PTRS, FLAGS, OUT, words, src_off, out_stride, rank, W: tl.constexpr,
                         BLOCK: tl.constexpr, VEC: tl.constexpr):
    """``_pull_kernel``'s copy with program ``pid`` reading only peer ``pid % W`` (chunks ``pid // W``, ... of it)."""
    pid = tl.program_id(0)
    count = tl.load(FLAGS + pid)
    peer_sig, own = _signals(SIG_PTRS, rank, W)
    _barrier(peer_sig, own, rank, 0, count + 1, W, False)
    peer = pid % W
    slots = tl.num_programs(0) // W
    src = tl.multiple_of(tl.load(BUF_PTRS + peer).to(tl.pointer_type(tl.int32)) + src_off, 16)
    dst = tl.multiple_of(OUT + peer.to(tl.int64) * out_stride, 16)
    for start in range(pid // W * BLOCK, words, slots * BLOCK):
        offs = tl.max_contiguous(tl.multiple_of(start + tl.arange(0, BLOCK), VEC), VEC)
        mask = offs < words
        tl.store(dst + offs, tl.load(src + offs, mask=mask), mask=mask)
    _barrier(peer_sig, own, rank, 1, count + 2, W, False)
    tl.store(FLAGS + pid, count + 2)


def pull(workspace, out_words, words, src_off, out_stride):
    """Launch the pull copy: ``words`` 32-bit words per peer from ``src_off`` of each peer's input, into block
    ``p`` of ``out_words`` (an int32 view) at ``p * out_stride``."""
    W = workspace.world
    if words * 4 >= BY_PEER_MIN_BYTES and W * BY_PEER_SLOTS <= MAX_PROGRAMS:
        programs = W * min(BY_PEER_SLOTS, triton.cdiv(words, BY_PEER_BLOCK))
        _pull_by_peer_kernel[(programs, )](workspace.buf_ptrs, workspace.sig_ptrs, workspace.flags, out_words, words,
                                           src_off, out_stride, workspace.rank, W=W, BLOCK=BY_PEER_BLOCK, VEC=VEC,
                                           num_warps=BY_PEER_NW, num_stages=1)
        return
    programs = min(MAX_PROGRAMS, triton.cdiv(words, BLOCK))
    _pull_kernel[(programs, )](workspace.buf_ptrs, workspace.sig_ptrs, workspace.flags, out_words, words, src_off,
                               out_stride, workspace.rank, W=workspace.world, BLOCK=BLOCK, NW=NW, VEC=VEC, num_warps=NW,
                               num_stages=1)
