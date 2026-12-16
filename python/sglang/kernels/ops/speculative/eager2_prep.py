"""EAGER2 stage 2 (eager/README.md): one launch per eager region between the decode CUDA graphs.

Keys (default off; module attributes read per call, so q38_ab toggles them):
  SGLANG_Q38_EAGER2_R1  draft extend runner: graph-input field copy + QSA layout + QSA row metadata (mode 2)
  SGLANG_Q38_EAGER2_R2  draft decode runner: field copy + multi-step QSA draft metadata (mode 0, one job per step)
  SGLANG_Q38_EAGER2_R3  target verify runner: field copy + QSA row metadata (mode 1) + mamba replay state indices

A runner opens a region (``begin``) around its input copies and metadata prep. Inside it the field copy
(``defer_copy``), the QSA launchers (``defer_qsa`` / ``defer_draft_qsa``) and ``fused_replay_state_indices``
(``defer_mamba``) record their work instead of launching; ``end`` launches it all as one eager2_prep kernel
(kernels/jit/csrc/elementwise/eager2_prep.cuh) with the integer results of the kernels it replaces. Metadata
inputs that a deferred copy writes are read from the copy's source. Anything this module cannot express, and any
other GPU work that must see the deferred writes, flushes first (``flush``), so stream order always matches the
chain. Same bytes to the same destinations: Q1.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

logger = logging.getLogger(__name__)

R1 = os.environ.get("SGLANG_Q38_EAGER2_R1", "0") == "1"
R2 = os.environ.get("SGLANG_Q38_EAGER2_R2", "0") == "1"
R3 = os.environ.get("SGLANG_Q38_EAGER2_R3", "0") == "1"
# GLUE2: R1 also when the post-verify graph staged the draft extend inputs (SGLANG_PERFLL_RS_D1): QSA layout + row
# metadata as one launch; and R3's GDN track-index refresh as a field of the region's launch (read per call)
R1S = os.environ.get("SGLANG_Q38_EAGER2_R1S", "0") == "1"
TRACK = os.environ.get("SGLANG_Q38_EAGER2_TRACK", "0") == "1"

_MAX_COPY = 20
_MAX_QSA = 4
_COPY_E = 7
_VIEW_E = 5
_QSA_E = 3 * _VIEW_E + 9 + 3 + 10
_MAMBA_E = _VIEW_E + 7
_DESC = 3 + _MAX_COPY * _COPY_E + _MAX_QSA * _QSA_E + _MAMBA_E
_QSA0 = 3 + _MAX_COPY * _COPY_E
_MAMBA0 = _QSA0 + _MAX_QSA * _QSA_E
_INT = (torch.int32, torch.int64)
STATS: dict = {}


@cache_once
def _module():
    return load_jit(
        "eager2_prep",
        cuda_files=["elementwise/eager2_prep.cuh"],
        cuda_wrappers=[("run", "Eager2Prep::run")],
    )


# build the JIT module at boot when a key or a q38_ab arm can engage it, not in the first round that does
if R1 or R2 or R3 or R1S or "SGLANG_Q38_EAGER2" in os.environ.get("SGLANG_Q38_AB_ARMS", ""):
    _module()


class _Region:
    __slots__ = ("name", "dsts", "srcs", "copy_desc", "dst_key", "qsa", "mamba", "anchor")

    def __init__(self, name: str):
        self.name = name
        self.dsts: List[torch.Tensor] = []
        self.srcs: List[torch.Tensor] = []
        self.copy_desc: List[int] = []
        self.dst_key: tuple = ()
        self.qsa: list = []  # (desc entries, fallback closure or None)
        self.mamba = None  # (desc entries, fallback closure, written ranges)
        self.anchor: Optional[torch.Tensor] = None

    def empty(self) -> bool:
        return not self.dsts and not self.qsa and self.mamba is None


_active: Optional[_Region] = None
_desc_t: Optional[torch.Tensor] = None


def begin(name: str) -> None:
    global _active
    if _active is not None:
        flush()
    _active = _Region(name)


def end() -> None:
    global _active
    try:
        flush()
    finally:
        _active = None


def active() -> bool:
    return _active is not None


def _rng(t: torch.Tensor) -> tuple:
    # byte range of a contiguous-or-strided tensor (start, end of its last element)
    if t.numel() == 0:
        return (0, 0)
    last = sum((s - 1) * st for s, st in zip(t.shape, t.stride()))
    return (t.data_ptr(), t.data_ptr() + (last + 1) * t.element_size())


def _overlap(a: tuple, b: tuple) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _count(key: str) -> None:
    STATS[key] = STATS.get(key, 0) + 1
    if STATS[key] == 1:
        logger.info("Q38_EAGER2_%s", key)


def _copy_plan(dsts: List[torch.Tensor], srcs: List[torch.Tensor]):
    """(dst key, descriptor entries) for these fields, validated once per destination layout and source signature
    (small_field_copy's SmallFieldCopyPlan); None when a field is not supported."""
    key = tuple((d.data_ptr(), d.shape, d.stride(), d.dtype) for d in dsts)
    plan = _PLANS.get(key)
    sigs = [(s.dtype, s.shape, s.stride(), s.get_device()) for s in srcs]
    if plan is not None and plan[0] == sigs:
        desc = list(plan[1])
        for i, s in enumerate(srcs):
            desc[_COPY_E * i] = s.data_ptr()
        return key, desc
    from sglang.kernels.ops.memory.small_field_copy import _describe

    if any(s.requires_grad or s.is_neg() for s in srcs):
        return None
    desc = _describe(dsts, srcs)
    if desc is None:
        return None
    if len(_PLANS) >= 256:
        _PLANS.clear()
    _PLANS[key] = (sigs, list(desc))
    return key, desc


_PLANS: dict = {}
_VIEWS: dict = {}
_OUTS: dict = {}


def defer_copy(dsts: List[torch.Tensor], srcs: List[torch.Tensor]) -> bool:
    """The region's grouped field copy; False (nothing recorded) leaves it to the caller."""
    r = _active
    if r is None or not dsts:
        return False
    if r.qsa or r.mamba is not None or len(r.dsts) + len(dsts) > _MAX_COPY or len(dsts) != len(srcs):
        flush()
        return False
    plan = _copy_plan(dsts, srcs)
    if plan is None:
        flush()
        return False
    r.dsts += dsts
    r.srcs += srcs
    r.copy_desc += plan[1]
    r.dst_key += plan[0]
    r.anchor = dsts[0]
    return True


def _view(t: torch.Tensor) -> Optional[List[int]]:
    """A 1-D int metadata input as a view over the pending copies: src, buf, n_src, src_is64, buf_is64; None when
    a pending copy writes part of it some other way. The pairing depends only on destinations (cached)."""
    r = _active
    if t is None:
        return [0, 0, 0, 0, 0]
    key = (t.data_ptr(), t.dtype, t.shape, t.stride(), r.dst_key)
    hit = _VIEWS.get(key, False)
    if hit is False:
        hit = _pair(t)
        if len(_VIEWS) >= 1024:
            _VIEWS.clear()
        _VIEWS[key] = hit
    if hit is None:
        return None
    is64 = int(t.dtype == torch.int64)
    if hit < 0:
        return [0, t.data_ptr(), 0, 0, is64]
    src = r.srcs[hit]
    if src.dim() != 1 or src.dtype not in _INT or (src.numel() > 1 and src.stride(0) != 1):
        return None
    return [src.data_ptr(), t.data_ptr(), r.dsts[hit].numel(), int(src.dtype == torch.int64), is64]


def _pair(t: torch.Tensor):
    # index of the pending copy that writes t from its first element as a plain 1-D copy, -1 for none, None when
    # some pending copy writes into t otherwise
    r = _active
    if t.dtype not in _INT or t.dim() != 1 or (t.numel() > 1 and t.stride(0) != 1) or not t.is_cuda:
        return None
    ranges = _DRNG.get(r.dst_key)
    if ranges is None:
        ranges = [
            (*_rng(d), d.data_ptr(), d.dtype, d.dim() == 1 and (d.numel() <= 1 or d.stride(0) == 1)) for d in r.dsts
        ]
        if len(_DRNG) >= 256:
            _DRNG.clear()
        _DRNG[r.dst_key] = ranges
    tb, te = _rng(t)
    ptr, hit = t.data_ptr(), -1
    for i, (b, e, p, dt, plain) in enumerate(ranges):
        if not (b < te and tb < e):
            continue
        if hit < 0 and p == ptr and dt == t.dtype and plain:
            hit = i
            continue
        return None
    return hit


_DRNG: dict = {}


def _reads_ok(outs) -> bool:
    """A deferred job's outputs must not touch any pending copy destination (cached on the pointers). Sources are
    forward-batch tensors, never the backends' private graph buffers, and are not checked per call."""
    r = _active
    key = (tuple(o.data_ptr() for o in outs), r.dst_key)
    ok = _OUTS.get(key)
    if ok is None:
        ranges = [_rng(o) for o in outs]
        ok = not any(_overlap(_rng(d), o) for d in r.dsts for o in ranges)
        if len(_OUTS) >= 1024:
            _OUTS.clear()
        _OUTS[key] = ok
    return ok


def _qsa_entries(views, outs, r2t, ints) -> Optional[List[int]]:
    if r2t.dtype != torch.int32 or r2t.dim() != 2 or r2t.stride(1) != 1:
        return None
    for o, dt in zip(outs, (torch.int32,) * 7 + (torch.int64, torch.int32)):
        if o.dtype != dt or not o.is_contiguous() or not o.is_cuda:
            return None
    e = []
    for v in views:
        e += v
    e += [o.data_ptr() for o in outs]
    e += [r2t.data_ptr(), 0, r2t.stride(0)]
    e += ints
    return e


def defer_qsa(
    *, mode, bs, num_rows, seq_lens, req_pool_indices, extend_lens, extend_len, num_padding, metadata,
    req_to_token, pool, seq_offset, fallback,
) -> bool:
    """qsa/graph_metadata.launch_graph_metadata's job; ``fallback`` launches it the original way."""
    r = _active
    if r is None:
        return False
    from sglang.srt.layers.attention.qsa.metadata import pending_ring_rows

    indexer = metadata.indexer_metadata
    ratio = indexer.compress_ratio
    outs = (
        metadata.sequence_lengths,
        metadata.row_req_pool_indices,
        indexer.graph_prefix_lengths,
        indexer.graph_compressed_lengths,
        indexer.graph_write_locs,
        indexer.graph_compressed_page_table,
        indexer.decode_logical_positions,
        indexer.pending_ring_slots,
        indexer.graph_ring_group_locs,
    )
    views = [_view(seq_lens), _view(req_pool_indices), _view(extend_lens if mode == 2 else None)]
    if len(r.qsa) >= _MAX_QSA or any(v is None for v in views) or not _reads_ok(outs):
        flush()
        return False
    ints = [
        mode, num_rows, bs, num_padding, extend_len, seq_offset, indexer.graph_compressed_page_table.shape[1],
        ratio, pool.qsa_compressed_page_size * ratio, pending_ring_rows(ratio),
    ]
    e = _qsa_entries(views, outs, req_to_token, ints)
    if e is None:
        flush()
        return False
    r.qsa.append((e, fallback))
    r.anchor = r.anchor if r.anchor is not None else seq_lens
    return True


def defer_draft_qsa(args, seq_lens, req_pool_indices, bs, num_padding, fallback) -> bool:
    """qsa/graph_metadata.launch_draft_graph_metadata's jobs (one per draft step)."""
    r = _active
    if r is None:
        return False
    from sglang.srt.layers.attention.qsa.metadata import pending_ring_rows

    buffers, req_to_token, row_stride, max_pages, ratio, full_page = args
    views = [_view(seq_lens), _view(req_pool_indices), [0, 0, 0, 0, 0]]
    if len(r.qsa) + len(buffers) > _MAX_QSA or any(v is None for v in views):
        flush()
        return False
    pad = max(0, min(int(num_padding or 0), bs))
    jobs = []
    for step, b in enumerate(buffers):
        # prepare_draft_graph_metadata's order: seq, req, comp, write, table, logical, slots, ring, prefix
        outs = (b[0], b[1], b[8], b[2], b[3], b[4], b[5], b[6], b[7])
        if not _reads_ok(outs) or row_stride != req_to_token.stride(0):
            flush()
            return False
        e = _qsa_entries(
            views, outs, req_to_token,
            [0, bs, bs, pad, 0, step + 1, max_pages, ratio, full_page, pending_ring_rows(ratio)],
        )
        if e is None:
            flush()
            return False
        jobs.append((e, None))
    jobs[0] = (jobs[0][0], fallback)
    r.qsa += jobs
    r.anchor = r.anchor if r.anchor is not None else seq_lens
    return True


def defer_mamba(req_pool_indices, mapping, out, valid_bs, total_bs, v2p, fallback) -> bool:
    """mamba_state_indices_triton.fused_replay_state_indices' job."""
    r = _active
    if r is None or r.mamba is not None:
        return False
    if (
        mapping.dtype != torch.int32
        or out.dtype != torch.int32
        or (v2p is not None and v2p.dtype != torch.int64)
        or req_pool_indices.dtype not in _INT
        or not req_pool_indices.is_contiguous()
    ):
        flush()
        return False
    v = _view(req_pool_indices)
    if v is None:
        flush()
        return False
    zr = (
        req_pool_indices.data_ptr() + valid_bs * req_pool_indices.element_size(),
        req_pool_indices.data_ptr() + total_bs * req_pool_indices.element_size(),
    )
    # the zeroing runs after the copies and the metadata in the chain: it may not meet a pending copy's write past
    # valid_bs (nor the state-indices output), nor a row the deferred metadata still reads from the buffer
    key = ("mamba", zr, out.data_ptr(), total_bs, r.dst_key)
    ok = _OUTS.get(key)
    if ok is None:
        outr = _rng(out[:total_bs])
        ok = not any(
            (zr[0] < zr[1] and _overlap(_rng(d), zr)) or _overlap(_rng(d), outr) for d in r.dsts
        )
        _OUTS[key] = ok
    if not ok:
        flush()
        return False
    for e, _ in r.qsa:
        req_buf, n_src = e[_VIEW_E + 1], e[_VIEW_E + 2]
        mode, bs, pad = e[3 * _VIEW_E + 12], e[3 * _VIEW_E + 14], e[3 * _VIEW_E + 15]
        if req_buf == req_pool_indices.data_ptr() and max(n_src, valid_bs) < bs - pad:
            flush()
            return False
    e = v + [
        req_pool_indices.data_ptr(),
        int(req_pool_indices.dtype == torch.int64),
        mapping.data_ptr(),
        v2p.data_ptr() if v2p is not None else 0,
        out.data_ptr(),
        valid_bs,
        total_bs,
    ]
    r.mamba = (e, fallback)
    r.anchor = r.anchor if r.anchor is not None else out
    return True


def defer_tail_copy(dst: torch.Tensor, src: torch.Tensor) -> bool:
    """A copy that the chain runs after the region's metadata jobs, into a buffer none of them reads or writes. A
    ``src`` that a pending copy writes is read from that copy's source (same rows), so the copy may run beside the
    jobs; False (nothing recorded) leaves it to the caller after a flush."""
    r = _active
    if r is None or len(r.dsts) >= _MAX_COPY or dst.numel() != src.numel() or dst.numel() == 0:
        return False
    hit = _pair(src)
    if hit is None:
        return False
    if hit >= 0:
        if src.numel() > r.dsts[hit].numel() or r.srcs[hit].dim() != 1:
            return False
        src = r.srcs[hit][: src.numel()]
    db, de = _rng(dst)
    if any(_overlap((db, de), _rng(d)) for d in r.dsts) or _overlap((db, de), _rng(src)):
        return False
    # every tensor a deferred job touches is named by its start in the descriptor; dst is a buffer of its own
    ptrs = [p for e, _ in r.qsa for p in e] + (list(r.mamba[0]) if r.mamba is not None else [])
    if any(db <= p < de for p in ptrs):
        return False
    plan = _copy_plan([dst], [src])
    if plan is None:
        return False
    r.dsts.append(dst)
    r.srcs.append(src)
    r.copy_desc += plan[1]
    r.dst_key += plan[0]
    r.anchor = r.anchor if r.anchor is not None else dst
    return True


def _launch(r: _Region) -> bool:
    global _desc_t
    if _desc_t is None:
        _desc_t = torch.zeros((_DESC,), dtype=torch.int64)
    d = _desc_t.numpy()
    d[:] = 0
    d[0] = len(r.dsts)
    d[1] = len(r.qsa)
    d[2] = int(r.mamba is not None)
    d[3 : 3 + len(r.copy_desc)] = r.copy_desc
    for i, (e, _) in enumerate(r.qsa):
        d[_QSA0 + i * _QSA_E : _QSA0 + (i + 1) * _QSA_E] = e
    if r.mamba is not None:
        d[_MAMBA0 : _MAMBA0 + _MAMBA_E] = r.mamba[0]
    return _module().run(r.anchor, _desc_t) == 0


def flush() -> None:
    """Launch what the region deferred so far (one kernel), in the chain's order on refusal."""
    r = _active
    if r is None or r.empty():
        return
    try:
        if _launch(r):
            _count(f"{r.name}_ENGAGED copy={len(r.dsts)} qsa={len(r.qsa)} mamba={int(r.mamba is not None)}")
            return
        _count(f"{r.name}_REFUSED")
        if r.dsts:
            from sglang.kernels.ops.memory.small_field_copy import small_field_copy

            if not small_field_copy(r.dsts, r.srcs):
                torch._foreach_copy_(r.dsts, r.srcs)
        for _, fb in r.qsa:
            if fb is not None:
                fb()
        if r.mamba is not None:
            r.mamba[1]()
    finally:
        r.dsts, r.srcs, r.copy_desc, r.dst_key, r.qsa, r.mamba = [], [], [], (), [], None


__all__ = ["R1", "R2", "R3", "R1S", "TRACK", "defer_tail_copy", "begin", "end", "active", "flush", "defer_copy", "defer_qsa", "defer_draft_qsa",
           "defer_mamba", "STATS"]
