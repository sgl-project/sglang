"""msfp kvpool-l3swa (L3SWA-1): load the L3 SWA window at the deepest device-Full point.

Under kvpool-excl (SGLANG_MSFP_L3_EXCL=1, buffer_only) a chain's Full KV is written to L3 only when the
device evicts it, while SWA/window pools are written at insert. The storage lookup starts at the validated
device match W_v, which is truncated at the deepest live device SWA window. When the device window has
died but device Full reaches D_full > W_v, the KV query misses at its first page (those pages are on
device, so not in L3) and the request recomputes [W_v, D_full) although the L3 window exists.

SGLANG_MSFP_L3_SWALOAD=1 (default off; needs SGLANG_MSFP_L3_EXCL=1 and buffer_only) makes the availability
query excl-aware: the device-Full head [W_v, D_full) counts as present for the KV pool and the KV-derived
sidecars (they are device-resident exactly when Full is), while window pools (TRAILING_PAGES: SWA and
window-derived sidecars) are checked for real over the whole chain. The stock TRAILING scan then picks the
deepest stop point p whose window exists: the tip window at D_full, else the nearest older window, else
real L3 KV past D_full with its window. The stock buffer-mode pipeline already serves the result:
_trim_buffer_prefetch_full_head drops the device-resident Full head, only the SWA window (plus any real KV
past D_full) is read, prepare_staged_prefetch re-matches the device Full anchor and repairs the window's
tombstoned rows, init_load_back attaches the window and extends the match to p.

Numerics Q1: the window bytes are the ones the device held (same content-hash keys); a miss recomputes as
stock. The head never reaches the existence beliefs (the query returns no pool verdicts), so the excl
evict-time KV writes are never skipped as "covered".
"""

import logging
import os
import time
from collections import OrderedDict
from typing import Callable, List, Optional, Sequence

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_MSFP_L3_SWALOAD", "0") == "1"
_EXCL = os.environ.get("SGLANG_MSFP_L3_EXCL", "0") == "1"
# Drop assume_stored on retries: under excl a prior hit's span may hold a device-covered head that is not
# in L3, so "prefix-covered writes" no longer vouch for it. Default on.
_NO_ASSUME = os.environ.get("SGLANG_MSFP_L3_SWALOAD_NO_ASSUME", "1") == "1"
# Optional cap on the head (pages); 0 = no cap. A cap only limits how deep the window search reaches.
_MAX_HEAD_PAGES = int(os.environ.get("SGLANG_MSFP_L3_SWALOAD_MAX_HEAD_PAGES", "0") or 0)
_LOG_S = float(os.environ.get("SGLANG_MSFP_L3_SWALOAD_LOG_S", "30") or 30)
# Stale-prefetch watch (logging only): a prefetch still in ongoing_prefetch after this many seconds logs one
# "msfp kvpool-l3swa: STALL" warning (RES-4's v2 fork-probe wedge: a request never scheduled, no error).
_STALL_S = float(os.environ.get("SGLANG_MSFP_L3_SWALOAD_STALL_S", "300") or 300)

_engaged = False


def active() -> bool:
    return ENABLED and _EXCL and _engaged


# ------------------------------------------------------------------------------------------- pure core
def exists_with_head(
    keys: Sequence[str],
    transfers: Sequence,
    head: int,
    *,
    kv_exists: Callable[[List[str]], int],
    component_keys: Callable[[List[str], object], tuple],
    batch_exist: Callable[[List[str]], List[int]],
    kv_logical: bool,
    kv_name,
    all_pages,
    trailing_pages,
):
    """batch_exists_v2 (Mooncake semantics) with the first ``head`` chain pages taken as present for the KV
    pool and KV-derived sidecars. Window pools get the real check over the whole chain.

    Returns (kv_pages, hit_count, restorable) or None when a pool is not supported (the caller then runs the
    stock query): any ALL_PAGES pool that does not derive from KV, and every other policy except
    TRAILING_PAGES. ``component_keys(page_keys, transfer)`` must return (tagged keys, multiplier)."""
    for t in transfers:
        if t.hit_policy == trailing_pages:
            continue
        if t.hit_policy == all_pages and t.indices_from_pool == kv_name:
            continue
        return None
    n = len(keys)
    head = max(0, min(int(head), n))
    if kv_logical:
        kv_pages = n
    else:
        kv_pages = head + (kv_exists(list(keys[head:])) if head < n else 0)
    hit_count = {kv_name: kv_pages} if kv_pages else {}
    restorable = list(range(1, kv_pages + 1))
    if not restorable:
        return 0, hit_count, []

    prepared = []
    all_keys: List[str] = []
    for t in transfers:
        lo = head if t.indices_from_pool == kv_name else 0
        lo = min(lo, kv_pages)
        ck, mult = component_keys(list(keys[lo:kv_pages]), t)
        start = len(all_keys)
        all_keys.extend(ck)
        prepared.append((t, mult, lo, start, len(all_keys)))
    ex_all = batch_exist(all_keys) if all_keys else []

    for t, mult, lo, start, end in prepared:
        if not restorable:
            break
        ex = ex_all[start:end]
        span = kv_pages - lo
        if mult > 0:
            real = [all(r == 1 for r in ex[i * mult : (i + 1) * mult]) for i in range(span)]
        else:
            real = [False] * span
        page_exists = [True] * lo + real
        boundary = 0
        pool_restorable = []
        if t.hit_policy == all_pages:
            try:
                boundary = page_exists.index(False)
            except ValueError:
                boundary = kv_pages
            pool_restorable = list(range(1, boundary + 1))
        else:  # TRAILING_PAGES: a stop point works when the window ending there is complete
            trailing = max(1, len(t.keys) if t.keys else 1)
            run = 0
            ok = [False] * (kv_pages + 1)
            for i in range(kv_pages):
                run = run + 1 if page_exists[i] else 0
                p = i + 1
                ok[p] = run >= min(trailing, p)
            for p in range(kv_pages, 0, -1):
                if ok[p]:
                    pool_restorable.append(p)
                    if boundary == 0:
                        boundary = p
        if boundary:
            hit_count[t.name] = boundary
        s = set(pool_restorable)
        restorable = [p for p in restorable if p in s]

    final_pages = restorable[-1] if restorable else 0
    return final_pages, hit_count, restorable


# ------------------------------------------------------------------------------------- backend adapter
_BACKEND_NEEDS = (
    "batch_exists",
    "_get_hybrid_page_component_keys",
    "_tag_keys",
    "_batch_exist",
    "request_context",
    "_request_context_from_extra_info",
    "mem_pool_host",
)


def backend_query(backend, keys, transfers, extra_info, head):
    """Mooncake adapter for exists_with_head. Returns a PoolTransferResult or None (unsupported)."""
    for _ in range(3):  # unwrap a test proxy (HiCacheStorageFailureInjector._backend)
        if backend is None or hasattr(backend, "_get_hybrid_page_component_keys"):
            break
        backend = getattr(backend, "_backend", None)
    if (
        head <= 0
        or not transfers
        or backend is None
        or not all(hasattr(backend, a) for a in _BACKEND_NEEDS)
    ):
        return None
    from sglang.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransferResult,
    )

    ctx = backend._request_context_from_extra_info(extra_info)

    def kv_exists(ks):
        return backend.batch_exists(ks, extra_info)

    def comp_keys(page_keys, t):
        ck, mult = backend._get_hybrid_page_component_keys(page_keys, t)
        return backend._tag_keys(ck), mult

    def exist(ks):
        with backend.request_context(**ctx):
            return backend._batch_exist(ks)

    out = exists_with_head(
        keys,
        transfers,
        head,
        kv_exists=kv_exists,
        component_keys=comp_keys,
        batch_exist=exist,
        kv_logical=getattr(backend.mem_pool_host, "kv_buffer", 0) is None,
        kv_name=PoolName.KV,
        all_pages=PoolHitPolicy.ALL_PAGES,
        trailing_pages=PoolHitPolicy.TRAILING_PAGES,
    )
    if out is None:
        return None
    final_pages, hit_count, restorable = out
    return PoolTransferResult(final_pages, hit_count, restorable)


# ------------------------------------------------------------------------------------------ cache hooks
def engage(cache) -> None:
    """URC init (buffer_only pipeline built). Logs the engage line the launcher checks."""
    global _engaged
    if not ENABLED:
        return
    if not _EXCL:
        logger.warning("msfp kvpool-l3swa: inert (needs SGLANG_MSFP_L3_EXCL=1)")
        return
    if cache.tree_core.is_eagle:
        logger.warning("msfp kvpool-l3swa: inert (bigram/EAGLE tree keys not supported)")
        return
    _engaged = True
    cache._msfp_l3swa = _Stats()
    logger.info(
        "msfp kvpool-l3swa: engaged (device-Full head counts as KV-present in the L3 query; "
        "no_assume=%d max_head_pages=%d)",
        int(_NO_ASSUME),
        _MAX_HEAD_PAGES,
    )


def head_pages(cache, prefetch_key, matched_prefix_tokens, extra_key, cache_salt, storage_start) -> int:
    """Pages of the prefetch span the device still holds in Full (rank-identical: tree state)."""
    from array import array

    from sglang.srt.mem_cache.radix_cache import RadixKey

    n = len(prefetch_key)
    page = cache.page_size
    if n < page:
        return 0
    toks = array("q", matched_prefix_tokens or ())
    toks.extend(prefetch_key.token_ids[:n])
    d_full, _node, _end = cache.tree_core.match_full_device_prefix(
        RadixKey(toks, extra_key=extra_key, is_bigram=False, cache_salt=cache_salt)
    )
    h = (min(d_full, storage_start + n) - storage_start) // page
    if h <= 0:
        return 0
    if _MAX_HEAD_PAGES > 0:
        h = min(h, _MAX_HEAD_PAGES)
    return h


def on_submit(cache, head: int, assume_dropped: bool) -> None:
    st = cache._msfp_l3swa
    st.c["submits"] += 1
    if assume_dropped:
        st.c["assume_dropped"] += 1
    if head > 0:
        st.c["q_head"] += 1
        st.c["head_tok"] += head * cache.page_size
    st.maybe_log(cache)


def on_hit(cache, operation) -> None:
    """Scheduler thread, after the rank-agreed hit count (prefetch_hit_queue drain)."""
    head = getattr(operation, "msfp_dev_head_pages", 0)
    if head <= 0:
        return
    st = cache._msfp_l3swa
    page = cache.page_size
    head_tok = head * page
    hit = operation.storage_hit_count
    c = st.c
    c["hit_q"] += 1
    c["q_s"] += getattr(operation, "msfp_l3swa_q_s", 0.0)
    c["q_max_ms"] = max(c["q_max_ms"], 1e3 * getattr(operation, "msfp_l3swa_q_s", 0.0))
    if hit <= 0:
        c["miss"] += 1
    elif hit >= head_tok:
        c["at_dfull"] += 1
    else:
        c["fallback"] += 1
    c["ext_tok"] += min(hit, head_tok)
    c["beyond_tok"] += max(0, hit - head_tok)
    if hit > 0:
        st.ops[operation.id] = [operation.start_time, time.monotonic(), None]
        while len(st.ops) > 20000:
            st.ops.popitem(last=False)
    st.maybe_log(cache)


def on_staged(cache, operation, ok: bool) -> None:
    """IO done (ok) or the hybrid all-or-nothing check discarded it (window or KV read failed)."""
    st = cache._msfp_l3swa
    ent = st.ops.get(operation.id)
    if ent is None:
        return
    if ok:
        st.c["staged"] += 1
        ent[2] = time.monotonic()
    else:
        st.c["xfer_fail"] += 1
        st.ops.pop(operation.id, None)


def on_load_back_pre(cache, params):
    req = params.req
    plan = getattr(req, "staged_prefetch_plan", None) if req is not None else None
    if plan is None:
        return None
    st = cache._msfp_l3swa
    ent = st.ops.get(plan.operation_id)
    if ent is None:
        return None
    win = sum(w.num_tokens for w in plan.windows.values())
    return plan.operation_id, ent, win, plan.full_tokens, req.storage_hit_length


def on_load_back_post(cache, params, pre, out) -> None:
    if pre is None:
        return
    req = params.req
    if out is None or getattr(req, "staged_prefetch_plan", None) is not None:
        cache._msfp_l3swa.c["load_defer"] += 1
        return
    op_id, (t0, t_hit, t_staged), win, full_tok, credited = pre
    st = cache._msfp_l3swa
    st.ops.pop(op_id, None)
    now = time.monotonic()
    c = st.c
    c["loads"] += 1
    c["win_tok"] += win
    c["full_tok"] += full_tok
    c["credited_tok"] += credited
    st.admit_ms.append(1e3 * (now - t0))
    st.hit_ms.append(1e3 * (t_hit - t0))
    if t_staged is not None:
        st.stall_ms.append(1e3 * (t_staged - t0))
    st.maybe_log(cache, force=c["loads"] <= 8)  # the first loads always log (probes)


class _Stats:
    KEYS = (
        "submits", "assume_dropped", "q_head", "head_tok", "hit_q", "at_dfull", "fallback", "miss",
        "ext_tok", "beyond_tok", "staged", "xfer_fail", "loads", "load_defer", "win_tok", "full_tok",
        "credited_tok",
    )

    def __init__(self):
        self.c = {k: 0 for k in self.KEYS}
        self.c["q_s"] = 0.0
        self.c["q_max_ms"] = 0.0
        self.ops: "OrderedDict[int, tuple]" = OrderedDict()
        self.stall_ms: List[float] = []  # submit -> staged (query + IO): the admission gate the lever adds
        self.hit_ms: List[float] = []  # submit -> rank-agreed query result
        self.admit_ms: List[float] = []  # submit -> load-back commit (includes the scheduler's own queueing)
        self._last = time.monotonic()
        self.stale_seen: set = set()
        self.oldest_s, self.n_stale = 0.0, 0

    @staticmethod
    def _pct(xs, q):
        if not xs:
            return 0.0
        s = sorted(xs)
        return s[min(len(s) - 1, int(q * len(s)))]

    def maybe_log(self, cache, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last < _LOG_S:
            return
        self._last = now
        c = self.c
        bp = getattr(cache, "buffer_pipeline", None)
        logger.info(
            "msfp kvpool-l3swa: submits=%d assume_dropped=%d q_head=%d head_tok=%d hit_q=%d at_dfull=%d "
            "fallback=%d miss=%d ext_tok=%d beyond_tok=%d staged=%d xfer_fail=%d loads=%d load_defer=%d "
            "win_tok=%d full_tok=%d credited_tok=%d q_ms_sum=%.1f q_max_ms=%.1f hit_ms_p50=%.1f "
            "hit_ms_p90=%.1f stall_ms_p50=%.1f stall_ms_p90=%.1f stall_ms_max=%.1f admit_ms_p50=%.1f "
            "admit_ms_p90=%.1f anchor_cap_skips=%d anchor_locked_tok=%d",
            c["submits"], c["assume_dropped"], c["q_head"], c["head_tok"], c["hit_q"], c["at_dfull"],
            c["fallback"], c["miss"], c["ext_tok"], c["beyond_tok"], c["staged"], c["xfer_fail"],
            c["loads"], c["load_defer"], c["win_tok"], c["full_tok"], c["credited_tok"], 1e3 * c["q_s"],
            c["q_max_ms"], self._pct(self.hit_ms, 0.5), self._pct(self.hit_ms, 0.9),
            self._pct(self.stall_ms, 0.5), self._pct(self.stall_ms, 0.9),
            max(self.stall_ms) if self.stall_ms else 0.0,
            self._pct(self.admit_ms, 0.5), self._pct(self.admit_ms, 0.9),
            getattr(bp, "_anchor_lock_cap_skips", -1),
            getattr(bp, "anchor_locked_tokens_", -1),
        )
        self.scan_stale(cache, now)
        # Counters are cumulative; the percentiles cover the last interval.
        c["q_max_ms"] = 0.0
        self.stall_ms = []
        self.hit_ms = []
        self.admit_ms = []

    def scan_stale(self, cache, now: float) -> None:
        """Log ongoing prefetches older than _STALL_S once each, with their pipeline state (logging only)."""
        try:
            ongoing = getattr(cache, "ongoing_prefetch", None) or {}
            bp = getattr(cache, "buffer_pipeline", None)
            parked = {id(o) for o in (getattr(bp, "pending_hit_allocs", None) or ())}
            oldest, n_stale = 0.0, 0
            for handle, info in list(ongoing.items()):
                op = getattr(info, "operation", None)
                t0 = getattr(op, "start_time", None)
                if t0 is None:
                    continue
                age = now - t0
                oldest = max(oldest, age)
                if age < _STALL_S:
                    continue
                n_stale += 1
                if op.id in self.stale_seen:
                    continue
                self.stale_seen.add(op.id)
                ent = self.ops.get(op.id)
                logger.warning(
                    "msfp kvpool-l3swa: STALL rid=%s op=%s age_s=%.0f head_pages=%d hit=%s completed_tokens=%s "
                    "staged=%s parked=%s host_indices=%s storage_start=%s requested=%s",
                    getattr(handle, "rid", handle), op.id, age, getattr(op, "msfp_dev_head_pages", 0),
                    getattr(op, "storage_hit_count", None), getattr(op, "completed_tokens", None),
                    None if ent is None else (ent[2] is not None), id(op) in parked,
                    None if getattr(info, "host_indices", None) is None else len(info.host_indices),
                    getattr(op, "storage_start", None), getattr(op, "stats_requested_tokens", None),
                )
            self.oldest_s, self.n_stale = oldest, n_stale
            if n_stale:
                logger.warning("msfp kvpool-l3swa: STALL summary stale=%d oldest_s=%.0f ongoing=%d parked=%d",
                               n_stale, oldest, len(ongoing), len(parked))
        except Exception as e:  # noqa: BLE001  (diagnostics must never break the scheduler)
            logger.warning("msfp kvpool-l3swa: stale scan failed: %r", e)
