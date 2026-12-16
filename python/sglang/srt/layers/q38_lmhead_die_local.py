"""Die-local lm_head (SGLANG_Q38_LMHEAD_DIE_LOCAL=1, default off).

At load, the target lm_head weight (vocab x hidden, bf16) is copied into one K39 VMM range whose first half (rounded up
to the VMM granularity) is backed by LD 0 memory and the rest by LD 1, so it stays one contiguous tensor and every other
reader (prefill, the shared draft head) sees the same bytes. For decode-sized row counts the GEMM is split at N0 (a
multiple of 256 inside LD 0) into two torch.mm calls on the two per-LD green streams, each writing its column slice of
one [rows, vocab] logits buffer (fork / join, graph capturable). Each logit is the same dot product as the unsplit
GEMM, so outputs are bitwise equal whenever cuBLAS picks the same kernel family for both halves (checked by
mkstep/mb/lmh_mb.py).
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_Q38_LMHEAD_DIE_LOCAL", "0") == "1"
# The unsplit GEMM on LD-placed W streams one die at a time (153 us vs 95 stock at M <= 64), so split every call.
MAX_ROWS = int(os.environ.get("SGLANG_Q38_LMHEAD_DIE_LOCAL_MAX_ROWS", "1048576"))
_split: dict[int, int] = {}  # data_ptr of a placed weight -> N0
_keep: list = []


def place_model(model) -> bool:
    lm_head = getattr(model, "lm_head", None)
    w = getattr(lm_head, "weight", None)
    if w is None or w.dim() != 2 or w.dtype != torch.bfloat16 or not w.is_cuda or not w.is_contiguous():
        logger.warning("Die-local lm_head: not placed (no contiguous bf16 CUDA lm_head.weight)")
        return False
    from sglang.srt.layers.moe.moe_runner import k39_die_local as K

    mod = K._module()
    t = w.data
    v, h = t.shape
    n = t.numel() * t.element_size()
    base, c0, c1, o0, o1, gran = mod.ld_alloc2(n)
    if (o0, o1) != (0, 1):
        raise RuntimeError(f"Die-local lm_head: LD ordinals {o0}/{o1}")
    dst = mod.from_ptr(base, n).view(t.dtype).view(v, h)
    dst.copy_(t)
    torch.cuda.synchronize()
    _keep.append((base, dst))
    w.data = dst
    n0 = (c0 // (h * t.element_size())) // 256 * 256
    _split[w.data_ptr()] = n0
    torch.cuda.empty_cache()
    K.streams()
    logger.info("Die-local lm_head: %d x %d, rows [0, %d) on LD 0 streams, %d on LD 1 (%.2f / %.2f GiB, rows <= %d)",
                v, h, n0, v - n0, c0 / 2**30, c1 / 2**30, MAX_ROWS)
    return True


def matmul(hidden_states: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    n0 = _split.get(weight.data_ptr())
    m = hidden_states.shape[0]
    if n0 is None or hidden_states.dim() != 2 or m == 0 or m > MAX_ROWS:
        return None
    from sglang.srt.layers.moe.moe_runner import k39_die_local as K

    x = hidden_states.to(weight.dtype)
    out = torch.empty(m, weight.shape[0], dtype=weight.dtype, device=weight.device)
    s0, s1 = K.streams()
    cur = torch.cuda.current_stream()
    s0.wait_stream(cur)
    s1.wait_stream(cur)
    with torch.cuda.stream(s0):
        torch.mm(x, weight[:n0].T, out=out[:, :n0])
    with torch.cuda.stream(s1):
        torch.mm(x, weight[n0:].T, out=out[:, n0:])
    cur.wait_stream(s0)
    cur.wait_stream(s1)
    return out
