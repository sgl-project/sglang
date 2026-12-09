"""msfp kvpool-atrium (ATRIUM-1, 12-03): Atrium-style lifecycle for the exclusive Mooncake L3 pool (kvpool-excl buffer_only).

TRT-LLM's 113.3k recipe keeps one cluster-wide host directory (value eviction, dedupe, one live SWA window per chain
tip, rewind). Our pool loses its bytes to (b) superseded SWA windows (19-33% of resident), drops (7-9% of attempted
victim writes) and device-L3 duplicates (74.5% of evicted Full was already in L3), and its order to (a) covered
copies aging from their last L3 load (fixed by kvpool-l3res REWRITE + L3_TOUCH, which this overlay requires).
Notes: notes/serving/atrium.md.

Levers (all default off unless SGLANG_MSFP_ATRIUM=1; each has its own flag):
  GC      (SGLANG_MSFP_ATRIUM_GC, default 1): on every SWA window write ack, find the windows recorded at the ends of
          the node's device-tree ancestors (on-path windows, superseded by this one) and remove them from L3, keeping
          the newest GC_KEEP-1 on-path windows and (GC_ROOT, default 1) the shallowest one (the tree's first window:
          a later subagent forks there). The stock depth-2 prune links only ~15% of windows (res4_l3 diag).
  DROPFREE (SGLANG_MSFP_ATRIUM_DROPFREE, default 1): an L3 prefetch bounce may not take the last VRES (default .25) of
          the host staging pool, so device victims (whose unstaged write is a lost chain) keep room; the prefetch
          parks (host_capacity) instead. A prefetch with no other prefetch in flight is never blocked.
  DEDUP   (SGLANG_MSFP_ATRIUM_DEDUP, default 0): a chain loaded from L3 into the device leaves an L3 duplicate. After
          DEDUP_ACKS storage acks (rank-synced logical clock) still on device, its KV (+ KV-derived sidecar) objects
          are removed from L3 and its beliefs invalidated, so the device eviction stages it as a fresh victim (the
          same bytes are re-put). Frees the duplicate bytes for idle chains (value: duplicates first).
  CENSUS  (always with ATRIUM, TP0, every LOG_S): sampled exist probe of recorded window ends: window+Full (servable),
          Full without window (orphan), window without Full, neither.
Numerics: Q1 (cache placement only: removes or re-puts content-addressed bytes; a miss recomputes as stock).
Length-blind: no output-length input. Rank-deterministic: every decision runs in the rank-synced storage ack, the
load-back commit or the eviction walk, on identical tree state; each rank removes its own rank-suffixed keys.
"""
import logging
import os
import random
import time
from collections import OrderedDict

logger = logging.getLogger(__name__)

_E = os.environ.get
ON = _E("SGLANG_MSFP_ATRIUM", "0") == "1"
GC = ON and _E("SGLANG_MSFP_ATRIUM_GC", "1") == "1"
GC_KEEP = max(1, int(_E("SGLANG_MSFP_ATRIUM_GC_KEEP", "1")))
GC_ROOT = _E("SGLANG_MSFP_ATRIUM_GC_ROOT", "1") == "1"
GC_REC_MAX = int(_E("SGLANG_MSFP_ATRIUM_GC_REC_MAX", "400000"))
# GC'd window pages join kvpool-cap's NOREWRITE pruned set (a later hit through a device-resident node would
# otherwise re-back-up the window just removed: 115-131 GB measured 12-03). Run with SGLANG_MSFP_SWA_PRUNE=0 so the stock
# depth-2 prune cannot remove the GC_ROOT window.
GC_NOREWRITE = _E("SGLANG_MSFP_ATRIUM_GC_NOREWRITE", "1") == "1"
DROPFREE = ON and _E("SGLANG_MSFP_ATRIUM_DROPFREE", "1") == "1"
VRES = float(_E("SGLANG_MSFP_ATRIUM_VICTIM_RESERVE", "0.25"))
# DEDUP needs kvpool-l3res REWRITE=1 (KVPOOL-7 sign-off condition): with REWRITE=0 a victim whose beliefs still
# say covered gets no write, so a removed duplicate would become a hole. Refuse to engage otherwise.
_DEDUP_ASK = ON and _E("SGLANG_MSFP_ATRIUM_DEDUP", "0") == "1"
DEDUP = _DEDUP_ASK and _E("SGLANG_MSFP_L3_REWRITE", "0") == "1"
DEDUP_ACKS = int(_E("SGLANG_MSFP_ATRIUM_DEDUP_ACKS", "200"))
DEDUP_MAX_PER_ACK = int(_E("SGLANG_MSFP_ATRIUM_DEDUP_MAX", "8"))
LOG_S = float(_E("SGLANG_MSFP_ATRIUM_LOG_S", "60"))
CENSUS_N = int(_E("SGLANG_MSFP_ATRIUM_CENSUS_N", "64"))

_C = dict(acks=0, win_acks=0, gc_events=0, gc_windows=0, gc_pages=0, gc_kept=0, gc_root_kept=0, gc_nopath=0,
          gc_rec=0, gc_rec_dropped=0, pf_checks=0, pf_blocked=0, dup_loads=0, dup_tok=0, dup_evicted_pages=0,
          dup_removed_entries=0, dup_removed_pages=0, cen_n=0, cen_both=0, cen_orphan=0, cen_win_only=0, cen_none=0,
          errors=0)
_S = {"t_log": time.monotonic(), "engaged": False, "tp0": None}


def _engaged(pl):
    if not _S["engaged"]:
        _S["engaged"] = True
        logger.info("msfp kvpool-atrium: engaged gc=%d keep=%d root=%d dropfree=%d vres=%.2f dedup=%d dedup_acks=%d",
                    GC, GC_KEEP, GC_ROOT, DROPFREE, VRES, DEDUP, DEDUP_ACKS)
        if _DEDUP_ASK and not DEDUP:
            logger.warning("msfp kvpool-atrium: DEDUP requested but SGLANG_MSFP_L3_REWRITE != 1 -> DEDUP disabled")


def _backend(pl):
    b = getattr(pl._cache.cache_controller, "storage_backend", None)
    for _ in range(3):
        if b is None or hasattr(b, "msfp_remove_pool_pages"):
            break
        b = getattr(b, "_backend", None)
    return b if b is not None and hasattr(b, "msfp_remove_pool_pages") else None


def _state(pl):
    st = pl.__dict__.get("_msfp_atr")
    if st is None:
        st = pl._msfp_atr = {"rec": OrderedDict(), "dup": OrderedDict(), "dup_of": {}, "seq": 0}
    return st


def _remove(pl, beliefs, pool, pages, norewrite):
    b = _backend(pl)
    if b is None or not pages:
        return 0
    beliefs.pool(pool).invalidate_beyond(list(pages), 0)
    b.msfp_remove_pool_pages(pool, list(pages))
    if norewrite:
        if pl.__dict__.get("_msfp_swa_stats") is None:  # the pruned-set check (pipeline ~704) bumps st[4]
            pl._msfp_swa_stats = [0, 0, 0, time.monotonic(), 0]
        pr = pl.__dict__.get("_msfp_swa_pruned")
        if pr is None:
            pr = pl._msfp_swa_pruned = OrderedDict()
        for h in pages:
            pr[(pool, h)] = None
        mx = int(_E("SGLANG_MSFP_SWA_PRUNED_MAX", "1000000"))
        while len(pr) > mx:
            pr.popitem(last=False)
    return len(pages)


# ---------------------------------------------------------------- GC: one live window per chain tip
def _gc(pl, entry, written_pages, beliefs, comp, norewrite):
    intent = entry.intent
    pool = intent.pool
    snap = intent.snapshot
    written = list(entry.keys_by_pool.get(pool) or [])
    if written_pages is not None:
        written = written[:written_pages]
    if not written or not snap.hash_values:
        return
    _C["win_acks"] += 1
    st = _state(pl)
    rec = st["rec"]
    page = pl._cache.page_size
    win = -(-int(comp.sliding_window_size) // page) + 1
    end = snap.hash_values[-1]
    try:
        path = pl._cache.tree_core.get_prefix_hash_values(snap.node_id) or []
    except Exception:
        path = None
    full_path = (list(path) if path else []) + list(snap.hash_values)
    tail = set(full_path[-win:]) if full_path else set(written)
    mine = [h for h in dict.fromkeys(written) if h in tail] or written
    old = rec.pop((pool, end), None)
    rec[(pool, end)] = mine if old is None else list(dict.fromkeys(old + mine))
    _C["gc_rec"] += 1
    while len(rec) > GC_REC_MAX:
        rec.popitem(last=False)
        _C["gc_rec_dropped"] += 1
    if path is None:
        _C["gc_nopath"] += 1
        return
    onpath = [(i, h) for i, h in enumerate(path) if (pool, h) in rec]
    if not onpath:
        return
    _C["gc_events"] += 1
    onpath.sort(reverse=True)  # deepest first
    keep = set(h for _, h in onpath[: GC_KEEP - 1])
    if GC_ROOT:
        keep.add(onpath[-1][1])
        _C["gc_root_kept"] += 1
    _C["gc_kept"] += len(keep)
    keep_pages = set(mine)
    for h in keep:
        keep_pages.update(rec.get((pool, h)) or ())
    dead_pages = []
    for _, h in onpath:
        if h in keep:
            continue
        pages = rec.pop((pool, h), None) or []
        dead_pages.extend(p for p in pages if p not in keep_pages)
        _C["gc_windows"] += 1
    if dead_pages:
        _C["gc_pages"] += _remove(pl, beliefs, pool, list(dict.fromkeys(dead_pages)), norewrite)


# ---------------------------------------------------------------- DEDUP: device-L3 duplicates go first
def on_load_commit(pl, staged):
    """init_load_back committed a staged L3 prefetch into the device: its KV pages are now duplicates."""
    if not DEDUP:
        return
    try:
        hv = list(staged.hash_values or ())
        if not hv:
            return
        side = [t.name for t in (staged.aux_xfers or ()) if getattr(t, "indices_from_pool", None) is not None]
        st = _state(pl)
        st["seq"] += 1
        eid = st["seq"]
        st["dup"][eid] = (hv, side, _C["acks"])
        for h in hv:
            st["dup_of"][h] = eid
        _C["dup_loads"] += 1
        _C["dup_tok"] += len(hv) * pl._cache.page_size
    except Exception as e:
        _C["errors"] += 1
        logger.warning("msfp kvpool-atrium load hook failed: %r", e)


def on_victim(pl, node_id):
    """Device eviction of node_id (kvpool-excl pre-evict, before staging): its pages stop being duplicates."""
    if not DEDUP:
        return
    st = pl.__dict__.get("_msfp_atr")
    if not st or not st["dup_of"]:
        return
    try:
        tc = pl._cache.tree_core
        hv = (tc.get_hash_values(node_id) if hasattr(tc, "get_hash_values")
              else tc.node_by_id(node_id).hash_value) or ()
    except Exception:
        return
    d = st["dup_of"]
    for h in hv:
        if d.pop(h, None) is not None:
            _C["dup_evicted_pages"] += 1


def _dedup_tick(pl, beliefs, norewrite):
    st = _state(pl)
    dup, d = st["dup"], st["dup_of"]
    from sglang.srt.mem_cache.hicache_storage import PoolName  # noqa
    n = 0
    while dup and n < DEDUP_MAX_PER_ACK:
        eid, (hv, side, a0) = next(iter(dup.items()))
        if _C["acks"] - a0 < DEDUP_ACKS:
            break
        dup.pop(eid)
        live = [h for h in hv if d.get(h) == eid]
        for h in live:
            d.pop(h, None)
        if live:
            _C["dup_removed_pages"] += _remove(pl, beliefs, PoolName.KV, live, False)
            for name in side:
                _remove(pl, beliefs, name, live, False)
        _C["dup_removed_entries"] += 1
        n += 1


# ---------------------------------------------------------------- DROPFREE: victims keep staging room
def prefetch_blocked(pl, hit_tokens):
    if not DROPFREE:
        return False
    cc = pl._cache.cache_controller
    occ = int(getattr(cc, "prefetch_tokens_occupied", 0) or 0)
    _C["pf_checks"] += 1
    if occ <= 0:
        return False
    total = int(cc.mem_pool_host.size)
    if occ + int(hit_tokens) > (1.0 - VRES) * total:
        _C["pf_blocked"] += 1
        return True
    return False


# ---------------------------------------------------------------- census (TP0, logging only)
def _census(pl):
    st = pl.__dict__.get("_msfp_atr")
    b = _backend(pl)
    if not st or b is None or not st["rec"] or not hasattr(b, "store"):
        return
    from sglang.srt.mem_cache.hicache_storage import PoolName  # noqa
    items = list(st["rec"].items())
    sample = random.sample(items, min(CENSUS_N, len(items)))
    for (pool, h), pages in sample:
        try:
            kk = b.msfp_pool_keys(PoolName.KV, [h])
            wk = b.msfp_pool_keys(pool, [pages[0]]) if pages else []
            res = b.store.batch_is_exist(kk[:1] + wk[:1])
        except Exception:
            _C["errors"] += 1
            return
        kv = bool(res and res[0] == 1)
        wn = bool(len(res) > 1 and res[1] == 1)
        _C["cen_n"] += 1
        _C["cen_both" if kv and wn else "cen_orphan" if kv else "cen_win_only" if wn else "cen_none"] += 1


def _log(pl):
    now = time.monotonic()
    if now - _S["t_log"] < LOG_S:
        return
    _S["t_log"] = now
    if _S["tp0"] is None:
        try:
            import torch.distributed as dist
            _S["tp0"] = (not dist.is_initialized()) or dist.get_rank() % max(1, int(_E("MSFP_ATR_TP", "4"))) == 0
        except Exception:
            _S["tp0"] = True
    if _S["tp0"]:
        try:
            _census(pl)
        except Exception:
            _C["errors"] += 1
    st = pl.__dict__.get("_msfp_atr") or {}
    logger.info("msfp kvpool-atrium: " + " ".join(f"{k}={v}" for k, v in _C.items()) +
                f" rec={len(st.get('rec', ()))} dup_live={len(st.get('dup_of', ()))}")


def on_storage_ack(pl, entry, written_pages, beliefs, norewrite):
    """finish_storage_write_ack (rank-synced drain), after the beliefs update and the stock prune."""
    _engaged(pl)
    _C["acks"] += 1
    try:
        if GC:
            comp = next((c for c in pl._swa_components() if c.pool_name == entry.intent.pool), None)
            if comp is not None:
                _gc(pl, entry, written_pages, beliefs, comp, norewrite or GC_NOREWRITE)
        if DEDUP:
            _dedup_tick(pl, beliefs, norewrite)
    except Exception as e:
        _C["errors"] += 1
        logger.warning("msfp kvpool-atrium ack hook failed: %r", e)
    _log(pl)
