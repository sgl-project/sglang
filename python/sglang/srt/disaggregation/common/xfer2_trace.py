"""XFER-2: low-overhead P->D intake tracing (env XFER2_TRACE=1).

Accumulates per-key (count, seconds, bytes, max) under one lock and logs one line per XFER2_TRACE_S seconds:
  [XFER2] <role> rank=<r> {"key": [count, total_s, mean_ms, max_ms, MB], ...}
Per-room timelines (perf_counter seconds, process-local) are kept for rooms in flight and folded into
stage-lag keys when the room completes, so no per-request log volume.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

ON = os.environ.get("XFER2_TRACE", "0") == "1"
PERIOD = float(os.environ.get("XFER2_TRACE_S", "10"))

_lock = threading.Lock()
_acc: dict = {}
_rooms: dict = {}
_tag = {"role": "?", "rank": -1}
_started = False
now = time.perf_counter


def add(key: str, dt: float = 0.0, nbytes: int = 0, n: int = 1) -> None:
    if not ON:
        return
    with _lock:
        a = _acc.get(key)
        if a is None:
            a = _acc[key] = [0, 0.0, 0, 0.0]
        a[0] += n
        a[1] += dt
        a[2] += nbytes
        if dt > a[3]:
            a[3] = dt


def mark(room, ev: str, t: float | None = None, first: bool = True) -> None:
    """Record event `ev` for `room` (first occurrence unless first=False)."""
    if not ON:
        return
    t = now() if t is None else t
    with _lock:
        d = _rooms.setdefault(room, {})
        if first and ev in d:
            return
        d[ev] = t


def finish(room, pairs) -> None:
    """Fold a finished room's timeline into lag keys: pairs = [(key, ev_from, ev_to), ...]."""
    if not ON:
        return
    with _lock:
        d = _rooms.pop(room, None)
    if not d:
        return
    for key, a, b in pairs:
        if a in d and b in d:
            add(key, d[b] - d[a])


def drop(room) -> None:
    if ON:
        with _lock:
            _rooms.pop(room, None)


def start(role: str, rank: int) -> None:
    global _started
    if not ON or _started:
        return
    _started = True
    _tag.update(role=role, rank=rank)

    def loop():
        while True:
            time.sleep(PERIOD)
            with _lock:
                snap = {k: v[:] for k, v in _acc.items()}
                _acc.clear()
                inflight = len(_rooms)
            out = {k: [c, round(s, 3), round(1e3 * s / c, 2) if c else 0, round(1e3 * m, 1), round(b / 2**20, 1)]
                   for k, (c, s, b, m) in sorted(snap.items())}
            out["rooms_inflight"] = inflight
            logger.warning("[XFER2] %s rank=%s %s", _tag["role"], _tag["rank"], json.dumps(out))

    threading.Thread(target=loop, daemon=True, name="xfer2_trace").start()
