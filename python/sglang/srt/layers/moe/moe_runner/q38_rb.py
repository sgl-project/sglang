"""Rubin TEP4 rank-balanced MoE (RB): every EP rank holds all 512 experts, and each verify step's routed union is
cut by count into 4 contiguous chunks, one per rank, so the busiest rank runs ceil(U / 4) experts instead of its
id-range share (EP max-rank nv >= 11 on ~1/3 of the layers).

SGLANG_Q38_MOE_RB=1 at boot: at load every NVFP4 512-expert EP4 layer all-gathers the ranks' processed experts
(FC1 / FC2 weights and block scales, FC1 / FC2 alphas) into new 512-expert buffers next to the layer's own 128 (the
EP path keeps reading its own tensors). q38_fce then runs the FC engine's rb form (q38fce_front opt rb, TKE rows 4,
pub) on these copies. The engine still publishes every (row, k) into the finalize rings and the reduce groups the
rows by expert owner (id >> 7), so the MoE output is bitwise the EP one; only who computes each expert changes."""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

_BOOT = os.environ.get("SGLANG_Q38_MOE_RB", "0") == "1"
E, NLOC = 512, 128
NAMES = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale", "g1_alphas", "g2_alphas")
_REP: dict = {}  # the layer's own w13 data_ptr -> its NAMES over all 512 experts


def _eligible(m) -> bool:
    w = getattr(m, "w13_weight", None)
    return (isinstance(w, torch.Tensor) and w.dtype == torch.uint8 and getattr(m, "num_experts", None) == E
            and getattr(m, "num_local_experts", None) == NLOC
            and all(isinstance(getattr(m, n, None), torch.Tensor) for n in NAMES))


def _gather(t: torch.Tensor, n: int, group) -> torch.Tensor:
    assert t.is_contiguous() and t.shape[0] == NLOC, (tuple(t.shape), t.stride())
    src = t.reshape(-1).view(torch.uint8)  # bytes: fp8 / fp32 / uint8 alike
    buf = torch.empty(n * src.numel(), dtype=torch.uint8, device=t.device)
    torch.distributed.all_gather_into_tensor(buf, src, group=group)
    return buf.view(t.dtype).view((n * NLOC,) + tuple(t.shape[1:]))


def replicate(model) -> int:
    """Gather all experts onto every EP rank (boot, before memory profiling and capture; a collective). Returns the
    layer count."""
    if not _BOOT:
        return 0
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    g = get_moe_ep_group()
    n, r = g.world_size, g.rank_in_group
    mods = [m for m in model.modules() if _eligible(m)]
    if n * NLOC != E or not mods:
        logger.warning("Q38_MOE_RB off: moe ep world %d, %d eligible layers", n, len(mods))
        return 0
    torch.cuda.synchronize()
    free0 = torch.cuda.mem_get_info()[0]
    for m in mods:
        assert m.moe_ep_rank == r, (m.moe_ep_rank, r)
        full = tuple(_gather(getattr(m, k).data, n, g.device_group) for k in NAMES)
        assert torch.equal(full[0][r * NLOC:(r + 1) * NLOC], m.w13_weight.data)
        _REP[m.w13_weight.data.data_ptr()] = full
    torch.cuda.synchronize()
    logger.info("Q38_MOE_RB replicated %d layers on rank %d: %.2f GiB more per GPU", len(mods), r,
                (free0 - torch.cuda.mem_get_info()[0]) / 2**30)
    return len(mods)


def get(w13: torch.Tensor):
    """NAMES over all 512 experts for the layer whose own w13 is ``w13``, or None."""
    return _REP.get(w13.data_ptr())
