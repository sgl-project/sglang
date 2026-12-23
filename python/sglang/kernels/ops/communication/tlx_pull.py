# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/collectives/_pull.py at f1fbbeaaf, on the unmerged facebookexperimental/triton#5744 branch (MIT); see kernels/README.md.
"""Pull copy over xGMI peer pointers on gfx950, shared by ``all_gather`` and ``all_to_all``.

Every rank reads its blocks straight out of the peers' symmetric input buffers. Each lane owns a 16-byte slice of a
chunk and loads it from all ``W`` peers at once (the pinned layout of ``all_reduce`` keeps the ``W`` copies in one
lane's registers, so a lane has ``W`` remote reads in flight), then stores peer ``p``'s slice into output block ``p``.
The data moves as 32-bit words, so any dtype works as long as a rank's block is a whole number of 16-byte slices.

Barriers are those of ``all_reduce``: the first tells every rank that the peers' inputs are complete, the second keeps
a rank from returning (and its caller from overwriting the input) while a peer may still read it. The per-program
counters live in the workspace's ``flags``, which every collective of the workspace advances the same way.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from sglang.kernels.ops.communication.tlx_all_reduce import MAX_PROGRAMS, _barrier, _lane_layout, _signals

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


def pull(workspace, out_words, words, src_off, out_stride):
    """Launch the pull copy: ``words`` 32-bit words per peer from ``src_off`` of each peer's input, into block
    ``p`` of ``out_words`` (an int32 view) at ``p * out_stride``."""
    programs = min(MAX_PROGRAMS, triton.cdiv(words, BLOCK))
    _pull_kernel[(programs, )](workspace.buf_ptrs, workspace.sig_ptrs, workspace.flags, out_words, words, src_off,
                               out_stride, workspace.rank, W=workspace.world, BLOCK=BLOCK, NW=NW, VEC=VEC, num_warps=NW,
                               num_stages=1)
