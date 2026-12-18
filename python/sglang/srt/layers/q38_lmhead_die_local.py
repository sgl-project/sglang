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


# SGLANG_Q38_HEAD_SHARD_DIE_LOCAL=1 (default off): the DEP draft head shard (head_shard_peer `_lam_gemm` / `topk`)
# multiplies all gathered rows by this rank's vocab slice W[me*S:(me+1)*S]. A per-rank copy of that slice (318 MB at
# DEP4) is placed half on LD 0 and half on LD 1, and the GEMM is split there on the two green streams. The verify key
# above would put each rank's whole slice on one die, which halves its bandwidth, so the draft reads the copy instead.
SHARD_ENABLED = os.environ.get("SGLANG_Q38_HEAD_SHARD_DIE_LOCAL", "0") == "1"
_shards: dict[tuple, tuple] = {}  # (data_ptr of W, me, G) -> (slice copy, split row)
_shard_logged = False


def place_shard(weight: torch.Tensor, me: int, world: int) -> bool:
    if weight is None or weight.dim() != 2 or weight.dtype != torch.bfloat16 or not weight.is_cuda or world <= 1:
        logger.warning("Die-local head shard: not placed (no bf16 CUDA weight or world %s)", world)
        return False
    from sglang.srt.layers.moe.moe_runner import k39_die_local as K

    mod = K._module()
    v, h = weight.shape
    s = v // world
    src = weight[me * s : (me + 1) * s]
    n = src.numel() * src.element_size()
    base, c0, c1, o0, o1, gran = mod.ld_alloc2(n)
    if (o0, o1) != (0, 1):
        raise RuntimeError(f"Die-local head shard: LD ordinals {o0}/{o1}")
    dst = mod.from_ptr(base, n).view(src.dtype).view(s, h)
    dst.copy_(src)
    torch.cuda.synchronize()
    split = (c0 // (h * src.element_size())) // 256 * 256
    _keep.append((base, dst))
    _shards[(weight.data_ptr(), me, world)] = (dst, split)
    K.streams()
    logger.info("Die-local head shard: rank %d/%d rows [%d, %d) copied, split %d / %d on the LD green streams (%.2f GiB)",
                me, world, me * s, (me + 1) * s, split, s - split, n / 2**30)
    return True


def shard_matmul(x: torch.Tensor, weight: torch.Tensor, me: int, world: int) -> Optional[torch.Tensor]:
    """x @ weight[me*S:(me+1)*S].T from the die-split copy, or None (not placed)."""
    hit = _shards.get((weight.data_ptr(), me, world))
    if hit is None or x.dim() != 2 or x.shape[0] == 0:
        return None
    dst, split = hit
    from sglang.srt.layers.moe.moe_runner import k39_die_local as K

    global _shard_logged
    if not _shard_logged:
        _shard_logged = True
        logger.info("HEAD_SHARD_DIE_LOCAL engaged: rows=%d slice=%d split=%d", x.shape[0], dst.shape[0], split)
    m = x.shape[0]
    out = torch.empty(m, dst.shape[0], dtype=dst.dtype, device=dst.device)
    s0, s1 = K.streams()
    cur = torch.cuda.current_stream()
    s0.wait_stream(cur)
    s1.wait_stream(cur)
    with torch.cuda.stream(s0):
        torch.mm(x, dst[:split].T, out=out[:, :split])
    with torch.cuda.stream(s1):
        torch.mm(x, dst[split:].T, out=out[:, split:])
    cur.wait_stream(s0)
    cur.wait_stream(s1)
    return out
