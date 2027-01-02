# SPDX-License-Identifier: Apache-2.0
"""Pairwise reductions and peer writes for CUDA IPC buffers."""

import triton
import triton.language as tl

# Leave SMs for concurrent GEMMs.
_GRID = (12,)
_BLOCK = 2048


@triton.jit
def _pair_sum(a, b, index, mask):
    x = tl.load(a + index, mask, other=0, cache_modifier=".cg")
    y = tl.load(b + index, mask, other=0, cache_modifier=".cg")
    return (x.to(tl.float32) + y.to(tl.float32)).to(x.dtype)


@triton.jit
def _pair_reduce(a, b, local, peer, n, BLOCK: tl.constexpr):
    for begin in range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):
        index = begin + tl.arange(0, BLOCK)
        mask = index < n
        result = _pair_sum(a, b, index, mask)
        tl.store(local + index, result, mask)
        tl.store(peer + index, result, mask)


def pair_reduce(a, b, local, peer, n):
    """Write the first n contiguous pair sums to both output buffers."""
    _pair_reduce[_GRID](a, b, local, peer, n, BLOCK=_BLOCK, num_warps=8)


@triton.jit
def _pair_reduce_scatter(a, b, lo, hi, quarter, BLOCK: tl.constexpr):
    # Interleave tiles for both destinations to overlap local and peer writes.
    for tile in range(
        tl.program_id(0), 2 * tl.cdiv(quarter, BLOCK), tl.num_programs(0)
    ):
        index = (tile // 2) * BLOCK + tl.arange(0, BLOCK)
        mask = index < quarter
        result = _pair_sum(a, b, index + (tile & 1) * quarter, mask)
        if (tile & 1) == 0:
            tl.store(lo + index, result, mask)
        else:
            tl.store(hi + index, result, mask)


def pair_reduce_scatter(a, b, lo, hi, quarter):
    """Sum two contiguous quarters of a and b, writing one quarter per output."""
    _pair_reduce_scatter[_GRID](a, b, lo, hi, quarter, BLOCK=_BLOCK, num_warps=8)


@triton.jit
def _push_shard_to_peers(source, own, remote, local, n, BLOCK: tl.constexpr):
    for begin in range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):
        index = begin + tl.arange(0, BLOCK)
        mask = index < n
        value = tl.load(source + index, mask, other=0)
        tl.store(own + index, value, mask)
        tl.store(remote + index, value, mask)
        tl.store(local + index, value, mask)


def push_shard_to_peers(source, own, remote, local, n):
    """Copy n contiguous bytes to this rank and two peers."""
    _push_shard_to_peers[_GRID](
        source, own, remote, local, n, BLOCK=_BLOCK, num_warps=8
    )
