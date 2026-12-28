"""H88: B1 step-graph launch-boundary trims (opt-in, bitwise identical; every switch defaults off).

* ``SGLANG_OPT_SPEC_VERIFY_META_FOLD``: the verify replay's out-of-graph metadata prep defers its tiny
  device copies (the checkpoint ids, the mamba track slots, the verify query_start_loc and the
  replayssm ring indices with their int64->int32 cast) and issues them as one grouped small-copy
  launch at the end of the prep, before the forward reads them. At B1 that is 4 memcpy nodes and
  a cast kernel replaced by one kernel. A deferred copy keeps its source alive until the flush.
  A copy whose source or destination overlaps a deferred destination flushes the queue first, so
  every read sees the same bytes as in program order.
* ``SGLANG_OPT_SPEC_DRAFT_EXTEND_FUSED_ROW_COPY``: the draft-extend replay copies the hidden-state rows in the same
  grouped small-copy launch as its small per-field copies (one memcpy node fewer).
* ``SGLANG_OPT_SPEC_ACCEPT_GLUE_PDL``: the accept-path Triton glue between the verify sampling and the draft
  extend (chain accept, verify commit, KDA replayssm fold, conv window scatter, draft-extend
  lengths, the grouped small copy) launches with programmatic dependent launch. Each kernel runs
  ``griddepcontrol.wait`` as its very first instruction (before any global load or store, on
  every path) and then ``griddepcontrol.launch_dependents``, so its successor's launch and
  prologue overlap it while every memory access stays in stream order (a kernel's wait returns
  only once its predecessor grid has completed and flushed, and that predecessor completed only
  after its own wait).
* ``SGLANG_OPT_SPEC_VERIFY_EVENT_FORK`` (startup only: it changes the per-stage verify graph): the in-graph
  shared-read-done marker (an external event record node, the verify graph's root) is recorded
  on a forked side branch that joins at the end of the forward, so the forward's first kernel
  does not wait behind the event-record node.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

META_FOLD_ENV = "SGLANG_OPT_SPEC_VERIFY_META_FOLD"
DE_COPY_ENV = "SGLANG_OPT_SPEC_DRAFT_EXTEND_FUSED_ROW_COPY"
PDL_ENV = "SGLANG_OPT_SPEC_ACCEPT_GLUE_PDL"
EVFORK_ENV = "SGLANG_OPT_SPEC_VERIFY_EVENT_FORK"


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def meta_fold() -> bool:
    return _on(META_FOLD_ENV)


def de_copy() -> bool:
    return _on(DE_COPY_ENV)


def pdl() -> bool:
    return _on(PDL_ENV)


def evfork() -> bool:
    return _on(EVFORK_ENV)


def pdl_kwargs() -> dict:
    """Extra Triton launch kwargs for an H88 PDL glue kernel (empty when off)."""
    return {"launch_pdl": True} if pdl() else {}


stats = {"flushes": 0, "deferred": 0, "fallback": 0, "early_flush": 0, "substituted": 0}
_logged = set()


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info("H88 glue: " + msg, *args)


# --------------------------------------------------------------------------------------------
# Deferred tiny-copy queue (META_FOLD)
# --------------------------------------------------------------------------------------------

_SUPPORTED = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
)
_INTS = (torch.int32, torch.int64)
_MAX_NUMEL = 8192


def _extent(t: torch.Tensor) -> Tuple[int, int]:
    first = t.data_ptr()
    if t.numel() == 0:
        return first, first
    last = (sum((d - 1) * s for d, s in zip(t.shape, t.stride())) + 1) * t.element_size()
    return first, first + last


def _overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


class _Queue:
    __slots__ = ("dsts", "srcs", "dst_ranges")

    def __init__(self):
        self.dsts: List[torch.Tensor] = []
        self.srcs: List[torch.Tensor] = []
        self.dst_ranges: List[Tuple[int, int]] = []


_queue: Optional[_Queue] = None


def begin() -> bool:
    """Open the deferred-copy queue (META_FOLD). Returns True if this call opened it."""
    global _queue
    if _queue is not None or not meta_fold():
        return False
    _queue = _Queue()
    return True


def active() -> bool:
    return _queue is not None


def _eligible(dst: torch.Tensor, src: torch.Tensor) -> bool:
    return (
        dst.is_cuda
        and src.is_cuda
        and dst.device == src.device
        and dst.shape == src.shape
        and dst.ndim in (1, 2)
        and 0 < dst.numel() <= _MAX_NUMEL
        and dst.dtype in _SUPPORTED
        and src.dtype in _SUPPORTED
        and (dst.dtype == src.dtype or (dst.dtype in _INTS and src.dtype in _INTS))
        and not dst.requires_grad
        and not src.requires_grad
        and not dst.is_neg()
        and not src.is_neg()
        and dst.stride()[-1] > 0
    )


def copy(dst: torch.Tensor, src: torch.Tensor) -> bool:
    """Defer ``dst.copy_(src)`` into the open queue. False (nothing done) when the queue is not
    open or the pair is not eligible: the caller then copies as before (after ``flush_for``)."""
    q = _queue
    if q is None or not _eligible(dst, src):
        return False
    src_r, dst_r = _extent(src), _extent(dst)
    # A source that is exactly an earlier deferred destination reads that destination's own
    # source (same bytes once the copy lands; same dtype on both hops only).
    for i, r in enumerate(q.dst_ranges):
        d = q.dsts[i]
        if (
            r == src_r
            and d.shape == src.shape
            and d.stride() == src.stride()
            and d.dtype == src.dtype
            and q.srcs[i].dtype == d.dtype
        ):
            src = q.srcs[i]
            src_r = _extent(src)
            stats["substituted"] += 1
            break
    if any(_overlap(src_r, r) or _overlap(dst_r, r) for r in q.dst_ranges) or any(
        _overlap(dst_r, _extent(s)) for s in q.srcs
    ):
        # Program order needs the earlier copies to land first.
        flush()
        stats["early_flush"] += 1
        begin_again()
        q = _queue
    q.dsts.append(dst)
    q.srcs.append(src)
    q.dst_ranges.append(dst_r)
    stats["deferred"] += 1
    return True


def begin_again() -> None:
    global _queue
    _queue = _Queue()


def flush_for(*tensors: Optional[torch.Tensor]) -> None:
    """Before an op that reads or writes ``tensors`` outside the queue: land the deferred copies
    first if any of them overlaps a deferred destination (the queue stays open)."""
    q = _queue
    if q is None or not q.dsts:
        return
    for t in tensors:
        if t is None or not isinstance(t, torch.Tensor) or not t.is_cuda:
            continue
        r = _extent(t)
        if any(_overlap(r, d) for d in q.dst_ranges):
            flush()
            begin_again()
            stats["early_flush"] += 1
            return


def flush() -> None:
    """Issue the deferred copies (one grouped launch; per-tensor copies if that is refused)."""
    q = _queue
    if q is None or not q.dsts:
        return
    dsts, srcs = q.dsts, q.srcs
    q.dsts, q.srcs, q.dst_ranges = [], [], []
    stats["flushes"] += 1
    done = False
    if len(dsts) >= 2:
        from sglang.kernels.ops.memory.small_copy import try_small_copy

        done = try_small_copy(dsts, srcs)
    if not done:
        stats["fallback"] += len(dsts) >= 2
        for d, s in zip(dsts, srcs):
            d.copy_(s)
    _log_once("fold%d" % len(dsts), "verify metadata prep: %d tiny copies in %s", len(dsts),
              "one launch" if done else "per-tensor copies")


def end() -> None:
    """Flush and close the queue."""
    global _queue
    try:
        flush()
    finally:
        _queue = None


def abort() -> None:
    """Close the queue on an error path after landing what it holds."""
    end()


# --------------------------------------------------------------------------------------------
# SGLANG_OPT_SPEC_STEP_GRAPH_STAMPS (diagnostic, startup only): %globaltimer stamps around the step graph
# --------------------------------------------------------------------------------------------
# E0 = first eager op of the step's prelude, E1 = last eager op before the graph launch,
# G0 = the graph's first node, G1 = its last node (advances the ring). Device-side ring of 64
# cycles, so nothing but the stamp kernels themselves (~1 us each) perturbs the timeline; the
# host reads the ring every STAMP_EVERY replays (one host sync).

STAMP_ENV = "SGLANG_OPT_SPEC_STEP_GRAPH_STAMPS"
STAMP_EVERY = 512
_RING = 64
_stamp_state = {"buf": None, "cnt": None, "n": 0, "rows": []}


def stamp_on() -> bool:
    return _on(STAMP_ENV)


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _h88_stamp_kernel(buf, cnt, KIND: tl.constexpr, RING: tl.constexpr):
        z = tl.full([1], 0, tl.int32)
        t = tl.inline_asm_elementwise(
            "mov.u64 $0, %globaltimer;", "=l,r", [z], dtype=tl.int64, is_pure=False, pack=1
        )
        c = tl.load(cnt + tl.arange(0, 1))
        k = (c % RING).to(tl.int64)
        tl.store(buf + k * 4 + KIND, t)
        if KIND == 3:
            tl.store(cnt + tl.arange(0, 1), c + 1)

except Exception:  # noqa: BLE001
    _h88_stamp_kernel = None


def stamp(kind: int, device=None) -> None:
    if _h88_stamp_kernel is None:
        return
    st = _stamp_state
    if st["buf"] is None:
        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        st["buf"] = torch.zeros(_RING * 4, dtype=torch.int64, device=dev)
        st["cnt"] = torch.zeros(1, dtype=torch.int32, device=dev)
    _h88_stamp_kernel[(1,)](st["buf"], st["cnt"], KIND=kind, RING=_RING, num_warps=1)


def stamp_report() -> None:
    """Every STAMP_EVERY calls: one host read of the ring, a log line of per-cycle medians (us)."""
    st = _stamp_state
    st["n"] += 1
    if st["buf"] is None or st["n"] % STAMP_EVERY:
        return
    import statistics

    v = st["buf"].view(_RING, 4).tolist()
    c = int(st["cnt"].item())
    cur = c % _RING
    rows = []
    # entries cur-1 .. cur-62 are complete cycles; post uses the previous cycle's G1
    for back in range(2, _RING - 1):
        k = (cur - back) % _RING
        kp = (k - 1) % _RING
        e0, e1, g0, g1 = v[k]
        g1p = v[kp][3]
        if min(e0, e1, g0, g1, g1p) <= 0 or not (g1p < e0 <= e1 < g0 < g1):
            continue
        rows.append(((g0 - e1) / 1e3, (e1 - e0) / 1e3, (e0 - g1p) / 1e3, (g1 - g0) / 1e3, (g1 - g1p) / 1e3))
    if not rows:
        logger.info("H88 STAMP: no complete cycles (cnt=%d)", c)
        return
    med = [statistics.median(r[i] for r in rows) for i in range(5)]
    p90 = [sorted(r[i] for r in rows)[int(len(rows) * 0.9)] for i in range(5)]
    logger.info(
        "H88 STAMP n=%d cycles=%d (us, median/p90): graph_start %.2f/%.2f prelude %.2f/%.2f "
        "post_graph %.2f/%.2f graph %.1f/%.1f cycle %.1f/%.1f",
        len(rows), c, med[0], p90[0], med[1], p90[1], med[2], p90[2], med[3], p90[3], med[4], p90[4],
    )
