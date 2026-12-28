# Vendored from facebookexperimental/triton third_party/tlx/ops/kernels/collectives/reduce_scatter/gfx950.py at f1fbbeaaf, on the unmerged facebookexperimental/triton#5744 branch (MIT); see kernels/README.md.
"""Intra-node BF16 reduce-scatter over xGMI peer pointers on gfx950.

Rank ``r`` reduces partition ``r`` of the peers' symmetric inputs, which is the first half of ``all_reduce``'s
two-shot algorithm with the result written to the caller's output: the same FP32 sum (``_reduce``), rounded to BF16,
so the result is bitwise equal to the matching rows of ``all_reduce`` of the same inputs. Chunk and program counts are
the two-shot ones.
"""

from __future__ import annotations

import triton
import triton.language as tl

from sglang.kernels.ops.communication.tlx_all_reduce import _barrier, _peer_bases, _reduce, _signals, two_shot_config


@triton.jit
def _reduce_scatter_kernel(BUF_PTRS, SIG_PTRS, FLAGS, OUT, part, src, rank, W: tl.constexpr, BLOCK: tl.constexpr,
                           NW: tl.constexpr, VEC: tl.constexpr):
    pid = tl.program_id(0)
    count = tl.load(FLAGS + pid)
    peers = _peer_bases(BUF_PTRS, W)
    peer_sig, own = _signals(SIG_PTRS, rank, W)
    _barrier(peer_sig, own, rank, 0, count + 1, W, False)
    base = src + rank * part
    for start in range(pid * BLOCK, part, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < part
        tl.store(OUT + offs, _reduce(peers, base + offs, mask, W, BLOCK, NW, VEC), mask=mask)
    # A peer may still read this rank's input: no rank returns before every rank finished its partition.
    _barrier(peer_sig, own, rank, 1, count + 2, W, False)
    tl.store(FLAGS + pid, count + 2)


def reduce_scatter(x, workspace, out):
    W = workspace.world
    if out is None:
        out = x.new_empty((x.shape[0] // W, *x.shape[1:]))
    numel = x.numel()
    if numel == 0:
        return out
    chunk, programs = two_shot_config(numel, W)
    _reduce_scatter_kernel[(programs, )](workspace.buf_ptrs, workspace.sig_ptrs, workspace.flags, out, numel // W,
                                         workspace.offset(x) // 2, workspace.rank, W=W, BLOCK=chunk, NW=1,
                                         VEC=chunk // 64, num_warps=1, num_stages=1)
    return out
