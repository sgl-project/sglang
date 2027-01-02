"""gfx950 FP8 block-scale MoE down stage for prefill batches (GLM-5.3-Flash FP8: hidden 4096, per-rank intermediate 512
at TP4, top-8 plus the fused shared expert).

The two launches of down_prefill_gfx950 pass the result of every routed slot, 8 KB, through memory, one after the other.
Here one launch does both (source `down_tile.hip` next to this file, compiled with hipcc; that of ROCm 7.2.4 lacks the
builtin for its DMAs). Its persistent workgroups take tiles, up to 384 sorted rows of one expert x 256 output columns,
and once all tiles of 256 columns are done, they sum up the slots of the tokens for these columns:
  - The weights reach LDS by DMA ahead of the MFMAs, so a wave does not wait for its loads.
  - The slots pass through scratch memory in 12 bits per value, with the 7 mantissa bits of bf16 and an exponent per
    row, and in whole cache lines.
  - The shared expert, which every token uses, is computed where the slots are summed up and never stored.
A token without a routed slot gets zeros.

The kernel relies on the following and does not check it:
  - Slot 8 of every token is the shared expert, the last one in ``w2``, and no other slot routes to it.
  - The blocks of an expert are next to each other in ``seid``, as aiter's sort leaves them.
  - All operands are finite and the weight scales not negative. A NaN or an infinity can end as finite wrong numbers.
  - The scales of an expert's 128-column weight tiles are at most a factor of 2^8 apart (26 in the FP8 checkpoint of
    GLM-5.3-Flash). Beyond it the columns with the small scales lose precision to the exponent per row.
  - No two launches run at the same time on one GPU: the workgroups wait for the first ones of their launch, and two
    launches could keep each other's first ones from starting. SGLang orders all MoE calls of a process on one stream,
    so only a second server on the GPU could do that. The eager calls share the scratch memory as well.

Scratch memory: 6 KB per sorted row, which is 1.02 GB at 16,384 tokens with 289 experts, outside --mem-fraction-static.
The first eager call allocates it for the server's largest prefill batch, and it is kept. If it grew with the batches,
every smaller buffer would stay in PyTorch's cache.
"""

from __future__ import annotations

import os

import torch

from sglang.kernels.jit.utils.hipcc import (
    kernel_args,
    load_gfx950_kernels,
    persistent_workers,
)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "down_tile.hip")
BLOCK_M, ROW_BYTES = 64, 4096 * 3 // 2
# down_tile.hip: its experts and sorted blocks at most, and the ints of its state
MAX_EXPERTS, MAX_BLOCKS, STATE_INTS = 512, 3200, 9728

_ws: dict = {}  # per device


def load():
    return load_gfx950_kernels(_SRC, "down_tile")


def _workspace(device, blocks: int, max_blocks: int):
    """(state, pos [rows], C [rows]) for the rows of so many sorted blocks, at least one per slot. The kernel wants a
    state of zeros and leaves one. Eager calls share the buffers for max_blocks; a graph keeps the addresses of its
    capture, so it gets its own and clears its state."""

    def allocate(rows):
        return (
            torch.zeros(STATE_INTS, dtype=torch.int32, device=device),
            torch.empty(rows, dtype=torch.int32, device=device),
            torch.empty(rows, ROW_BYTES, dtype=torch.uint8, device=device),
        )

    if torch.cuda.is_current_stream_capturing():
        return allocate(blocks * BLOCK_M)
    ws = _ws.get(device)
    if ws is None or ws[1].shape[0] < blocks * BLOCK_M:
        ws = _ws[device] = None  # frees the smaller buffers first
        ws = _ws[device] = allocate(max_blocks * BLOCK_M)
    return ws


def down_tile(a2, a2s, w2, w2s, sid, swt, seid, nvalid, out, max_blocks: int) -> bool:
    """out[t] = sum over the routed slots j of token t of weight(t, j) * (a2[t * 9 + j] @ w2[expert(t, j)]), from the
    operands of down_prefill_gfx950's down stage (inter 512, 9 slots, blocks of 64 sorted rows) within the limits of the
    module docstring. ``max_blocks``: those of the largest batch, for the scratch memory of the eager calls. False if
    the kernel does not take the batch or cannot be built; ``out`` is untouched then."""
    tok, nblk, experts = out.shape[0], seid.numel(), w2.shape[0]
    if experts > MAX_EXPERTS or nblk > MAX_BLOCKS:
        return False
    kernels = load()
    if kernels is None:
        return False
    workers = persistent_workers()
    state, pos, rows = _workspace(out.device, nblk, max_blocks)
    args = kernel_args(
        a2,
        a2s,
        w2,
        w2s,
        sid,
        swt,
        seid,
        nvalid,
        state,
        pos,
        rows,
        out,
        tok,
        nblk,
        experts,
        workers,
    )
    kernels[0].launch(workers, args, torch.cuda.current_stream().cuda_stream, block=512)
    return True
