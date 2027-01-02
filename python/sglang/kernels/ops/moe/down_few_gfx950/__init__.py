"""gfx950 FP8 block-scale MoE down stage for prefills of few tokens (GLM-5.3-Flash FP8: hidden 4096, per-rank
intermediate 512 at TP4, top-8 plus the fused shared expert).

down_prefill_gfx950 stores a row of 4096 per routed slot and adds them up afterwards. With few tokens per expert most
of the time goes into reading the weights, so here two HIP kernels (source `down_few.hip` next to this file, compiled
with hipcc) read each of them once and write only the sums:
  down_rows   : copies the activations of the sorted rows into the layout the MFMA reads, with their factors
                (scale x routed weight) and an exponent that bounds the row's results.
  down_strips : 256 workgroups, each 16 of the 4096 output columns of all tokens. The sums are int32 fixed point in LDS
                with an exponent per token, so the order of the additions does not matter; one rounding to bf16.
A token without a routed slot gets zeros, one with a NaN or an infinity in its activations, their scales or its routed
weights NaNs. Not checked: ``w2`` and its scales have to be finite, as a NaN there ends as finite wrong numbers, and the
scales of an expert's 128-column weight tiles at most a factor of 2^8 apart. Beyond it the columns with the small scales
lose precision to the exponent per token.

A workgroup of down_strips takes a whole compute unit and there is one for each, so while a shader of another stream
stays on one of them a call takes up to twice as long.
"""

from __future__ import annotations

import os

import torch

from sglang.kernels.jit.utils.hipcc import kernel_args, load_gfx950_kernels

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "down_few.hip")
DIM, INTER, BLOCK_M = 4096, 512, 64
# down_few.hip: its tokens, sorted blocks (aiter's worst case for MAX_TOK tokens) and experts at most; the LDS of a
# compute unit does not hold more
MAX_TOK, MAX_BLOCKS, MAX_EXPERTS = 2240, 604, 289


def load():
    return load_gfx950_kernels(_SRC, "down_rows", "down_strips")


def down_few(a2, a2s, w2, w2s, sid, swt, seid, nvalid, out) -> bool:
    """out[t] = sum over the routed slots j of token t of weight(t, j) * (a2[t * 9 + j] @ w2[expert(t, j)]), from the
    operands of down_prefill_gfx950's down stage (inter 512, 9 slots, blocks of 64 sorted rows). False if the kernels
    do not take the batch or cannot be built; ``out`` is untouched then."""
    tok, nblk, experts = out.shape[0], seid.numel(), w2.shape[0]
    if tok > MAX_TOK or nblk > MAX_BLOCKS or experts > MAX_EXPERTS:
        return False
    kernels = load()
    if kernels is None:
        return False
    down_rows, down_strips = kernels
    rows, device = nblk * BLOCK_M, out.device
    act = torch.empty(rows, INTER, dtype=torch.uint8, device=device)
    fac = torch.empty(rows, INTER // 128, dtype=torch.float32, device=device)
    rec = torch.empty(rows, dtype=torch.int32, device=device)
    blk = torch.empty(nblk, dtype=torch.int32, device=device)
    args = kernel_args(
        a2,
        a2s,
        w2,
        w2s,
        sid,
        swt,
        seid,
        nvalid,
        out,
        act,
        fac,
        rec,
        blk,
        tok,
        nblk,
        experts,
        0,
    )
    stream = torch.cuda.current_stream().cuda_stream
    # a workgroup takes 16 sorted rows, then 16 output columns
    down_rows.launch(rows // 16, args, stream, block=64)
    down_strips.launch(DIM // 16, args, stream, block=512)
    return True
