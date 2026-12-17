"""MOEC8 (SGLANG_Q38_FIN_F=1, q38_ab key, read per call; default off): the TEP4 verify MoE finalize in F form.

With the FC engine on 2a-LL (q38fce_front opts ll + pub), the engine's FC2 epilogue writes every routed row value,
and its shared down every shared-partial value, straight into the four ranks' finalize rings (hcpf_finred.Ring,
symmetric memory over the TP group); the folded finalize all-reduce then runs reduce-only (hcpf_finred.finred, bitwise
the served hcpf_finalize). Engaged per call only where the served path would run the folded finalize (q38_hcpf armed
for "ffn") on a 4-rank TP group whose ranks own experts [128 r, 128 r + 128). The ring and the kernels are built in
eager calls (the capture's warmup), never in a capture; every decision here is the same on all ranks."""
from __future__ import annotations

import logging
import os
import sys

import torch

logger = logging.getLogger(__name__)

_F = os.environ.get("SGLANG_Q38_FIN_F", "0") == "1"
ROWS = (4, 5, 6)
_ring = None
_slot: dict = {}  # engine weight pointer -> ring slot (first-seen layer order, mod SLOTS: the same on every rank)
_pend = None  # (ring, slot, tids) of the engine call that published, until its finalize takes it
_seen: set = set()


def _fr():
    from sglang.kernels.ops.gemm import hcpf_finred

    return hcpf_finred


def prepare(rows, quant_info) -> bool:
    """q38_fce.prepare under ll: True when this call's engine publishes into the rings. Eager calls build the ring
    (a collective: every rank runs the same warmup) and compile the finalize."""
    global _ring
    if not _F or rows not in ROWS:
        return False
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() != 4:
        return False
    # static EP4 ownership only (MOEB2 RB: 512 local experts, offset 0 on every rank -> rank 0 alone would pass the
    # offset test and publish while its peers do not); both tests keep the decision the same on all ranks
    if quant_info.local_num_experts != 128 or quant_info.local_expert_offset != 128 * dist.get_rank():
        return False
    if _ring is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        _ring = _fr().build_ring(dist.get_rank())
        for s in range(_fr().SLOTS):  # device tables now: a capture cannot copy them in
            _ring.pub_table(s)
        for npin in (8, 16):
            _fr()._module_w(npin)
    hcpf = sys.modules.get("sglang.srt.layers.q38_hcpf")
    return hcpf is not None and hcpf.wants("ffn", rows)


def table(w1, tids) -> torch.Tensor:
    """The engine's pub table for this layer's slot; marks the call pending for its finalize (tids: the front's
    global top-k ids [rows, 10] int32)."""
    global _pend
    key = w1.data_ptr()
    if key not in _slot:
        _slot[key] = len(_slot) % _fr().SLOTS
    _pend = (_ring, _slot[key], tids)
    return _ring.pub_table(_slot[key])


def take():
    """(ring, slot, tids) when the engine of the current MoE call published (its finalize must be finred)."""
    global _pend
    p, _pend = _pend, None
    return p


def say(rows):
    if rows not in _seen and torch.cuda.is_current_stream_capturing():
        _seen.add(rows)
        logger.info("Q38_FIN_F_ENGAGED rank=%d rows=%d slots=%d", _ring.rank, rows, len(_slot))
