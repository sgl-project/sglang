"""Zero-critical-path telemetry registry for mainline ``--enable-paged-experts``.

Aggregates per-layer device and eager residency counters (hits, misses, H2D bytes,
exposed transfer time, and pre-copy utilization) without adding host syncs to the
decode hot path. Used for:
- ``WAIT`` admission control sliding-window miss rate (``recent_miss_rate``),
- Optional periodic / exit JSON telemetry snapshots (``SGLANG_PAGED_EXPERTS_STATS_FILE``).
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import threading
import time
import weakref
from typing import Any, Dict, List, Optional

import torch

from sglang.srt.utils.device import is_device_stream_capturing

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_LAYERS: List[weakref.ref] = []
_ATEIXT_REGISTERED = False

# Sliding-window state for WAIT admission control (polled between scheduler steps).
_WINDOW_LOCK = threading.Lock()
_LAST_SAMPLE_TIME = 0.0
_LAST_ROUTED = 0
_LAST_MISSES = 0
_RECENT_MISS_RATE = 0.0

_LAST_FILE_WRITE = 0.0


def stats_file_path() -> Optional[str]:
    path = os.environ.get("SGLANG_PAGED_EXPERTS_STATS_FILE", "").strip()
    return path or None


def timing_enabled() -> bool:
    return os.environ.get("SGLANG_PAGED_EXPERTS_TIMING", "0").strip() == "1"


def register_layer(method) -> None:
    """Register a ``PagedExpertsMoEMethod`` instance for aggregate telemetry."""
    global _ATEIXT_REGISTERED
    with _LOCK:
        _LAYERS[:] = [ref for ref in _LAYERS if ref() is not None]
        if all(ref() is not method for ref in _LAYERS):
            _LAYERS.append(weakref.ref(method))
        if not _ATEIXT_REGISTERED and stats_file_path():
            atexit.register(write_stats_file)
            _ATEIXT_REGISTERED = True


def active_layers():
    with _LOCK:
        alive = [ref() for ref in _LAYERS]
        alive = [m for m in alive if m is not None]
        _LAYERS[:] = [weakref.ref(m) for m in alive]
        return alive


def has_active_layers() -> bool:
    return bool(active_layers())


def snapshot_stats(reset: bool = False) -> Dict[str, Any]:
    """Read cumulative residency, H2D byte, transfer time, and pre-copy metrics.

    Avoids synchronizing while a device stream is capturing a graph.
    """
    from sglang.srt.layers.moe.paged_experts import precopy

    layers = active_layers()
    if not layers:
        return {}

    first_res = None
    for m in layers:
        if m.device_executor is not None:
            first_res = m.device_executor.residency
            break
    if first_res is not None and is_device_stream_capturing(first_res.step.device):
        return {}

    dev_routed = 0
    dev_hits = 0
    dev_misses = 0
    dev_steps = 0
    eager_routed = 0
    eager_hits = 0
    eager_misses = 0
    eager_steps = 0
    demand_h2d_bytes = 0
    exposed_transfer_ms = 0.0
    total_row_bytes = 0
    num_layers_with_row_bytes = 0

    dev_stats_tensors = []
    dev_row_bytes = []
    for m in layers:
        row_bytes = int(getattr(m.store, "row_bytes_total", 0))
        if row_bytes == 0 and getattr(m, "store", None) is not None:
            row_bytes = sum(
                h[0].numel() * h.element_size()
                for h in m.store.host.values()
                if h.numel()
            )
        if row_bytes > 0:
            total_row_bytes += row_bytes
            num_layers_with_row_bytes += 1

        if m.executor is not None:
            e_routed = int(getattr(m.executor, "stat_routed", 0))
            e_hits = int(getattr(m.executor, "stat_hits", 0))
            e_misses = int(getattr(m.executor, "stat_misses", 0))
            e_steps = int(getattr(m.executor, "stat_steps", 0))
            e_ms = float(getattr(m.executor, "stat_transfer_ms", 0.0))
            eager_routed += e_routed
            eager_hits += e_hits
            eager_misses += e_misses
            eager_steps += e_steps
            demand_h2d_bytes += e_misses * row_bytes
            exposed_transfer_ms += e_ms
            if reset:
                m.executor.stat_routed = 0
                m.executor.stat_hits = 0
                m.executor.stat_misses = 0
                m.executor.stat_steps = 0
                m.executor.stat_transfer_ms = 0.0

        if m.device_executor is not None:
            r = m.device_executor.residency
            st = getattr(r, "stats", None)
            if st is not None:
                dev_stats_tensors.append(st)
                dev_row_bytes.append(row_bytes)
            exposed_transfer_ms += float(
                getattr(m.device_executor, "stat_transfer_ms", 0.0)
            )
            if reset:
                m.device_executor.stat_transfer_ms = 0.0

    if dev_stats_tensors:
        stacked = torch.stack(dev_stats_tensors).cpu().tolist()
        for row, rb in zip(stacked, dev_row_bytes):
            dev_routed += int(row[0])
            dev_hits += int(row[1])
            dev_misses += int(row[2])
            dev_steps += int(row[3])
            demand_h2d_bytes += int(row[2]) * rb
        if reset:
            for st in dev_stats_tensors:
                st.zero_()

    precopy_counts = precopy.counts()
    precopy_h2d_bytes = 0
    if precopy_counts:
        avg_rb = (
            total_row_bytes // num_layers_with_row_bytes
            if num_layers_with_row_bytes
            else 0
        )
        precopy_h2d_bytes = int(precopy_counts.get("planned", 0)) * avg_rb
        settled = int(precopy_counts.get("used", 0)) + int(
            precopy_counts.get("wasted", 0)
        )
        precopy_counts = dict(precopy_counts)
        precopy_counts["hit_rate"] = (
            round(precopy_counts["used"] / settled, 6) if settled > 0 else None
        )

    total_routed = dev_routed + eager_routed
    total_hits = dev_hits + eager_hits
    total_token_misses = max(0, total_routed - total_hits)
    total_loads = dev_misses + eager_misses
    total_steps = dev_steps + eager_steps
    total_h2d_bytes = demand_h2d_bytes + precopy_h2d_bytes

    return {
        "num_layers": len(layers),
        "steps": total_steps,
        "device_steps": dev_steps,
        "eager_steps": eager_steps,
        "routed": total_routed,
        "hits": total_hits,
        "token_misses": total_token_misses,
        "misses": total_loads,
        "unique_expert_loads": total_loads,
        "hit_rate": round(total_hits / total_routed, 6) if total_routed > 0 else None,
        "miss_rate": round(total_token_misses / total_routed, 6) if total_routed > 0 else None,
        "demand_h2d_bytes": demand_h2d_bytes,
        "precopy_h2d_bytes": precopy_h2d_bytes,
        "h2d_bytes": total_h2d_bytes,
        "exposed_transfer_ms": round(exposed_transfer_ms, 3),
        "precopy": precopy_counts,
        "timestamp": time.time(),
    }


def recent_miss_rate(min_interval_s: float = 0.25) -> float:
    """Sliding-window token-expert miss rate for scheduler admission control (``WAIT``).

    Polls device counters at most once per ``min_interval_s`` to avoid sync overhead.
    """
    global _LAST_SAMPLE_TIME, _LAST_ROUTED, _LAST_MISSES, _RECENT_MISS_RATE
    now = time.monotonic()
    with _WINDOW_LOCK:
        if now - _LAST_SAMPLE_TIME < min_interval_s:
            return _RECENT_MISS_RATE
        _LAST_SAMPLE_TIME = now
    snap = snapshot_stats(reset=False)
    if not snap:
        return _RECENT_MISS_RATE
    routed = int(snap.get("routed", 0))
    token_misses = int(snap.get("token_misses", max(0, routed - int(snap.get("hits", 0)))))
    with _WINDOW_LOCK:
        d_routed = routed - _LAST_ROUTED
        d_misses = token_misses - _LAST_MISSES
        if d_routed > 0:
            _RECENT_MISS_RATE = max(0.0, min(1.0, d_misses / d_routed))
            _LAST_ROUTED = routed
            _LAST_MISSES = token_misses
        return _RECENT_MISS_RATE


def write_stats_file(path: Optional[str] = None) -> None:
    target = path or stats_file_path()
    if not target:
        return
    snap = snapshot_stats(reset=False)
    if not snap:
        return
    try:
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{target}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(snap, f, indent=2)
        os.replace(tmp, target)
    except Exception as exc:
        logger.debug("Paged experts: failed to write stats file %s: %s", target, exc)


def maybe_write_stats_file(min_interval_s: float = 1.0) -> None:
    """Throttled stats flush, no-op unless ``SGLANG_PAGED_EXPERTS_STATS_FILE`` is set."""
    global _LAST_FILE_WRITE
    if not stats_file_path() or not _LAYERS:
        return
    now = time.monotonic()
    if now - _LAST_FILE_WRITE < min_interval_s:
        return
    _LAST_FILE_WRITE = now
    write_stats_file()
