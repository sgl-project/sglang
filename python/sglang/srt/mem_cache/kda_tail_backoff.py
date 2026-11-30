"""KDA tail-backoff checkpoint (env-gated, default off), plus the
young host-mamba eviction diagnostic.

AgentX ``reset_context`` turns rewrite the tail of turn k-1's prompt, so turn k
leaves turn k-1's token path a few blocks before the KDA state turn k-1
published at its prompt end b. The hybrid match then falls back to turn k-1's
own prefix state and recomputes the whole of turn k-1's new segment.

With ``SGLANG_OPT_KDA_TAIL_BACKOFF=<T>`` a PD prefill worker's prompt-complete
(publishing) extend of length P also snapshots the KDA state (SSM + conv) at
``S = floor((P - T) / grid) * grid`` into the request's other ping-pong track
slot, and the publish inserts it host-only at depth S next to the state at b.
A continuation that diverges inside the last T tokens resumes at S.

Spec: ``0`` / unset (off) | ``<T>`` | ``<T>@dp:<i,j,...>`` (only those attention
DP ranks; same-server A/B) | ``file:<path>:<T>`` (on while <path> exists,
re-checked at most once a second).

Stats: a ``kda tail-backoff`` line every
``SGLANG_OPT_KDA_TAIL_BACKOFF_LOG_EVERY`` publishes (default 256) or 300 s.

``SGLANG_KDA_YOUNG_EVICT_LOG=1`` tracks the commit time of every host-only
KDA checkpoint and logs a ``kda young host-mamba eviction`` line when one
younger than ``SGLANG_KDA_YOUNG_EVICT_S`` (default 120 s) is freed by host
LRU eviction (rate-limited), plus a periodic summary by free reason.
"""

from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict
from contextlib import contextmanager
from typing import Optional

logger = logging.getLogger(__name__)

_SPEC = os.environ.get("SGLANG_OPT_KDA_TAIL_BACKOFF", "0").strip()
_LOG_EVERY = max(1, int(os.environ.get("SGLANG_OPT_KDA_TAIL_BACKOFF_LOG_EVERY", "256")))
_LOG_PERIOD_S = 300.0
_YOUNG_ENABLED = os.environ.get("SGLANG_KDA_YOUNG_EVICT_LOG", "0").strip() == "1"
# Per-request 'kda match' line at a request's first extend (A/B measurement).
_MATCH_LOG = os.environ.get("SGLANG_KDA_MATCH_LOG", "0").strip() == "1"
_YOUNG_S = float(os.environ.get("SGLANG_KDA_YOUNG_EVICT_S", "120") or 120)


def parse_spec(spec: str):
    """-> (T, dp_ranks or None, file path or None). T == 0 means off."""
    spec = (spec or "").strip()
    if spec in ("", "0"):
        return 0, None, None
    path = None
    if spec.startswith("file:"):
        body = spec[5:]
        path, _, t = body.rpartition(":")
        if not path:
            raise ValueError(f"SGLANG_OPT_KDA_TAIL_BACKOFF={spec!r}: expected file:<path>:<T>")
        spec = t
    ranks = None
    if "@dp:" in spec:
        spec, _, r = spec.partition("@dp:")
        ranks = frozenset(int(x) for x in r.split(",") if x.strip() != "")
    t = int(spec)
    if t < 0:
        raise ValueError(f"SGLANG_OPT_KDA_TAIL_BACKOFF: T must be >= 0, got {t}")
    return t, ranks, path


_T, _RANKS, _PATH = parse_spec(_SPEC)
_file_checked_at = 0.0
_file_value = False
_dp_rank: Optional[int] = None
# Every KDA prefill kernel in this process must write arbitrary chunk-boundary
# checkpoints (FlashInfer); otherwise the extra snapshot is not produced.
_kernel_ok: Optional[bool] = None


def configured() -> bool:
    return _T > 0


def register_kda_prefill_kernel(uses_state_checkpoints: bool) -> None:
    global _kernel_ok
    ok = bool(uses_state_checkpoints)
    _kernel_ok = ok if _kernel_ok is None else (_kernel_ok and ok)
    if configured() and not ok:
        logger.warning(
            "kda tail-backoff: disabled, the KDA prefill kernel does not take "
            "a per-chunk checkpoint list (use the FlashInfer KDA prefill backend)"
        )


def _attn_dp_rank() -> int:
    global _dp_rank
    if _dp_rank is None:
        try:
            from sglang.srt.runtime_context import get_parallel

            _dp_rank = int(get_parallel().attn_dp_rank or 0)
        except Exception:  # pragma: no cover - no runtime context (unit tests)
            _dp_rank = 0
    return _dp_rank


def backoff_tokens() -> int:
    """T for this scheduler process now (0: off)."""
    global _file_checked_at, _file_value
    if _T <= 0 or not _kernel_ok:
        return 0
    if _RANKS is not None and _attn_dp_rank() not in _RANKS:
        return 0
    if _PATH is not None:
        now = time.monotonic()
        if now - _file_checked_at >= 1.0:
            _file_checked_at = now
            _file_value = os.path.exists(_PATH)
        if not _file_value:
            return 0
    return _T


def tail_seqlen(prefix_len: int, seq_end: int, boundary: int, T: int, grid: int,
                cache_chunk_size: int) -> Optional[int]:
    """The tail-backoff depth S for an extend [prefix_len, seq_end) that tracks
    its state at ``boundary``, or None. S is on the checkpoint grid, strictly
    inside (prefix_len, boundary), and a whole number of cache chunks past the
    extend start (the kernel snapshots states at chunk boundaries only)."""
    if T <= 0 or grid <= 0 or seq_end - T <= 0:
        return None
    s = ((seq_end - T) // grid) * grid
    if not (prefix_len < s < boundary):
        return None
    if (s - prefix_len) % cache_chunk_size != 0:
        return None
    return s


# ---------------------------------------------------------------- stats
class _Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.planned = 0        # final extends that carried a tail snapshot
        self.published = 0      # tail states inserted host-only
        self.exists = 0         # S already held a state (no copy)
        self.declined = 0       # insert reported the state as existing
        self.failed = 0         # copy / insert raised
        self.skipped = {}       # reason -> count (publish side)
        self.copy_ms = 0.0
        self.copy_max_ms = 0.0
        self.host_bytes = 0
        self.hits = 0           # load-backs that resumed at a tail state
        self.saved_est = 0      # sum over hits of (S - publisher's cached prefix)
        self.t0 = time.monotonic()


STATS = _Stats()
_TOTALS = {"published": 0, "hits": 0, "saved_est": 0, "host_bytes": 0, "planned": 0}
_last_log = time.monotonic()
_state_bytes: Optional[int] = None

# host index -> (S, publisher cached prefix, publish time); bounded.
_TAIL_HOSTS: "OrderedDict[int, tuple]" = OrderedDict()
_TAIL_HOSTS_MAX = 1 << 16


def note_planned(n: int) -> None:
    if n:
        STATS.planned += n
        _TOTALS["planned"] += n


def note_skip(reason: str) -> None:
    STATS.skipped[reason] = STATS.skipped.get(reason, 0) + 1
    _maybe_log()


def note_published(host_index: Optional[int], s: int, base: int, ms: float,
                   state_bytes: int) -> None:
    STATS.published += 1
    STATS.copy_ms += ms
    STATS.copy_max_ms = max(STATS.copy_max_ms, ms)
    STATS.host_bytes += state_bytes
    _TOTALS["published"] += 1
    _TOTALS["host_bytes"] += state_bytes
    if host_index is not None:
        _TAIL_HOSTS[host_index] = (s, base, time.monotonic())
        _TAIL_HOSTS.move_to_end(host_index)
        while len(_TAIL_HOSTS) > _TAIL_HOSTS_MAX:
            _TAIL_HOSTS.popitem(last=False)
    if STATS.published % _LOG_EVERY == 0:
        log_stats()
    else:
        _maybe_log()


def note_exists() -> None:
    STATS.exists += 1


def note_declined() -> None:
    STATS.declined += 1


def note_failed(exc: BaseException) -> None:
    STATS.failed += 1
    if STATS.failed <= 4 or STATS.failed % 256 == 0:
        logger.warning("kda tail-backoff: publish failed (%d): %r", STATS.failed, exc)


_HIT_RIDS: "OrderedDict[str, int]" = OrderedDict()


def note_load_back(host_indices, rid=None) -> None:
    """A host-only KDA state was loaded back for an admitted request."""
    if not _TAIL_HOSTS:
        return
    for h in _host_ints(host_indices):
        info = _TAIL_HOSTS.get(h)
        if info is not None:
            s, base, _ = info
            STATS.hits += 1
            STATS.saved_est += max(0, s - base)
            _TOTALS["hits"] += 1
            _TOTALS["saved_est"] += max(0, s - base)
            if _MATCH_LOG and rid is not None:
                _HIT_RIDS[rid] = s
                while len(_HIT_RIDS) > 4096:
                    _HIT_RIDS.popitem(last=False)
    _maybe_log()


def match_log_enabled() -> bool:
    return _MATCH_LOG


def log_match(req, dp: int) -> None:
    """One line per request at its first extend: prompt length P, resume depth
    (KDA state + KV), the KV hit depth beyond it (mamba branching depth, grid
    floored; == pre when none), and the tail state it resumed from (0: none)."""
    try:
        pre = int(req.prefix_len)
        branch = req.mamba_branching_seqlen
        kvhit = int(branch) if branch is not None and branch > pre else pre
        tail = _HIT_RIDS.pop(req.rid, 0) if _HIT_RIDS else 0
        logger.info(
            "kda match: rid=%s dp=%d P=%d pre=%d kvhit=%d tail=%d T=%d",
            req.rid, dp, len(req.origin_input_ids), pre, kvhit, tail, backoff_tokens(),
        )
    except Exception:  # pragma: no cover - diagnostics only
        pass


def _maybe_log() -> None:
    if time.monotonic() - _last_log >= _LOG_PERIOD_S:
        log_stats()


def log_stats() -> None:
    global _last_log
    s = STATS
    if s.published or s.planned or s.hits or s.skipped or s.failed:
        n = max(1, s.published)
        logger.info(
            "kda tail-backoff: T=%d dp=%d planned=%d published=%d exists=%d declined=%d "
            "failed=%d copy_ms sum=%.1f mean=%.2f max=%.2f extra_host_bytes=%d hits=%d "
            "saved_est_tokens=%d skipped=%s | totals planned=%d published=%d hits=%d "
            "saved_est_tokens=%d extra_host_bytes=%d live_tail_states=%d",
            backoff_tokens(), _attn_dp_rank(), s.planned, s.published, s.exists, s.declined,
            s.failed, s.copy_ms, s.copy_ms / n, s.copy_max_ms, s.host_bytes, s.hits,
            s.saved_est, dict(sorted(s.skipped.items())), _TOTALS["planned"],
            _TOTALS["published"], _TOTALS["hits"], _TOTALS["saved_est"],
            _TOTALS["host_bytes"], len(_TAIL_HOSTS),
        )
    s.reset()
    _last_log = time.monotonic()
    if _YOUNG_ENABLED:
        _log_young_summary()


def _host_ints(host_indices):
    if host_indices is None:
        return []
    try:
        return [int(x) for x in host_indices.reshape(-1).tolist()]
    except AttributeError:
        return [int(host_indices)]


# ---------------------------------------------------------------- young host-mamba eviction
_COMMITS: dict = {}           # host index -> (commit time, is_tail)
_reason = "other"
_young = {"young": 0, "young_tail": 0, "ages": []}
_freed = {}                   # reason -> [n, n_young]
_young_logged_at = 0.0


def young_enabled() -> bool:
    return _YOUNG_ENABLED


def note_host_commit(host_indices, is_tail: bool = False) -> None:
    if not _YOUNG_ENABLED:
        return
    now = time.monotonic()
    for h in _host_ints(host_indices):
        _COMMITS[h] = (now, is_tail)


@contextmanager
def free_reason(reason: str):
    global _reason
    prev = _reason
    _reason = reason
    try:
        yield
    finally:
        _reason = prev


def note_host_free(host_indices) -> None:
    hs = _host_ints(host_indices)
    for h in hs:
        _TAIL_HOSTS.pop(h, None)
    if not _YOUNG_ENABLED:
        return
    global _young_logged_at
    now = time.monotonic()
    reason = _reason
    for h in hs:
        info = _COMMITS.pop(h, None)
        if info is None:
            continue
        t, is_tail = info
        age = now - t
        f = _freed.setdefault(reason, [0, 0])
        f[0] += 1
        if age < _YOUNG_S:
            f[1] += 1
            if reason.startswith("lru"):
                _young["young"] += 1
                _young["young_tail"] += int(is_tail)
                if len(_young["ages"]) < 4096:
                    _young["ages"].append(age)
                if now - _young_logged_at >= 10.0:
                    _young_logged_at = now
                    logger.info(
                        "kda young host-mamba eviction: reason=%s age_s=%.1f tail=%d "
                        "| young_lru=%d (tail %d) live_commits=%d",
                        reason, age, int(is_tail), _young["young"], _young["young_tail"],
                        len(_COMMITS),
                    )


def _log_young_summary() -> None:
    ages = sorted(_young["ages"])
    q = (lambda p: ages[min(len(ages) - 1, int(p * len(ages)))]) if ages else (lambda p: -1.0)
    logger.info(
        "kda young host-mamba eviction summary: threshold_s=%.0f young_lru=%d (tail %d) "
        "age_s q10=%.1f q50=%.1f q90=%.1f freed_by_reason={%s} live_commits=%d",
        _YOUNG_S, _young["young"], _young["young_tail"], q(0.1), q(0.5), q(0.9),
        ", ".join(f"{k}: n={v[0]} young={v[1]}" for k, v in sorted(_freed.items())),
        len(_COMMITS),
    )
