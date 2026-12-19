"""The two ends of a vocab-parallel greedy argmax around a rank-major all-gather (the DFlash draft sampler under TP):
``pack_shard_argmax`` writes each row's shard maximum and global id as one 16-byte row ``(max as FP32, id as int32
bits, 0, 0)`` for the gather, and ``select_global_argmax`` picks, per row, the id of the first rank holding the largest
maximum, the result of ``torch.argmax`` over the gathered maxima (first index among ties, NaN as the largest value)
followed by ``torch.gather`` of the ids. Ranks own ascending vocab shards, so the first rank is the lowest id, as for a
full-vocabulary argmax."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_kernel(MAX, ARG, OUT, n, start, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    m = tl.load(MAX + i, mask=mask, other=0.0).to(tl.float32)
    a = (tl.load(ARG + i, mask=mask, other=0) + start).to(tl.int32)
    tl.store(OUT + i * 4, m, mask=mask)
    tl.store(OUT + i * 4 + 1, a.to(tl.float32, bitcast=True), mask=mask)
    tl.store(OUT + i * 4 + 2, tl.zeros_like(m), mask=mask)
    tl.store(OUT + i * 4 + 3, tl.zeros_like(m), mask=mask)


@triton.jit
def _select_kernel(G, OUT, n, W: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    best = tl.load(G + i * 4, mask=mask, other=0.0)
    ids = tl.load(G + i * 4 + 1, mask=mask, other=0.0).to(tl.int32, bitcast=True)
    for p in tl.static_range(1, W):
        v = tl.load(G + (p * n + i) * 4, mask=mask, other=0.0)
        # torch.argmax: the first maximum wins ties; a NaN counts as the maximum (the first NaN wins).
        take = (v > best) | ((v != v) & (best == best))
        best = tl.where(take, v, best)
        ids = tl.where(
            take,
            tl.load(G + (p * n + i) * 4 + 1, mask=mask, other=0.0).to(
                tl.int32, bitcast=True
            ),
            ids,
        )
    tl.store(OUT + i, ids.to(tl.int64), mask=mask)


def pack_shard_argmax(
    local_max: torch.Tensor, local_arg: torch.Tensor, start: int, out: torch.Tensor
) -> torch.Tensor:
    """``out [n, 4]`` FP32 (contiguous) = ``(local_max, local_arg + start as int32 bits, 0, 0)`` per row; ``local_max``
    [n] FP32 / BF16 / FP16, ``local_arg`` [n] int32 / int64 (shard-local ids below 2^31 - start)."""
    n = local_max.shape[0]
    if n:
        _pack_kernel[(triton.cdiv(n, 256),)](
            local_max, local_arg, out, n, start, BLOCK=256, num_warps=1
        )
    return out


def select_global_argmax(gathered: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out [n]`` int64 = the packed id of the first rank whose maximum is the largest, from ``gathered [W, n, 4]``
    FP32 (contiguous, every rank's ``pack_shard_argmax`` rows)."""
    w, n = gathered.shape[0], gathered.shape[1]
    if n:
        _select_kernel[(triton.cdiv(n, 256),)](
            gathered, out, n, W=w, BLOCK=256, num_warps=1
        )
    return out
