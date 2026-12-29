"""Offline hot-expert prior seeding and optional routing frequency recorder.

Integrates cleanly with ``PagedExpertsMoEMethod`` so resident GPU/NPU slots can be
seeded with empirically hot core experts at startup (instead of ``0..K-1``), eliminating
cold-start thrashing across the initial decode steps.

Environment variables (all opt-in, default off):
- ``SGLANG_PAGED_EXPERTS_PRIOR_PATH``: JSON file mapping layer IDs to ranked expert IDs
  (accepts ``{"layers": {"0": [...]}}`` or ``{"0": [...]}``).
- ``SGLANG_PAGED_EXPERTS_DUMP_PRIOR_PATH``: JSON output path to dump observed per-layer
  routing frequencies at process exit for offline prior generation.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import threading
import time
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

_PRIOR_CACHE_LOCK = threading.Lock()
_PRIOR_CACHE: Dict[str, Optional[Dict[str, List[int]]]] = {}


def prior_path() -> Optional[str]:
    path = os.environ.get("SGLANG_PAGED_EXPERTS_PRIOR_PATH", "").strip()
    return path or None


def dump_prior_path() -> Optional[str]:
    path = os.environ.get("SGLANG_PAGED_EXPERTS_DUMP_PRIOR_PATH", "").strip()
    return path or None


def _load_prior_file(path: str) -> Optional[Dict[str, List[int]]]:
    with _PRIOR_CACHE_LOCK:
        if path in _PRIOR_CACHE:
            return _PRIOR_CACHE[path]
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and isinstance(raw.get("layers"), dict):
                raw = raw["layers"]
            if not isinstance(raw, dict):
                logger.warning(
                    "Paged experts: prior file %s must contain a JSON object", path
                )
                _PRIOR_CACHE[path] = None
                return None
            parsed: Dict[str, List[int]] = {}
            for k, v in raw.items():
                if isinstance(v, list):
                    parsed[str(k)] = [int(x) for x in v]
            _PRIOR_CACHE[path] = parsed
            logger.info(
                "Paged experts: loaded hot-expert prior for %d layer(s) from %s",
                len(parsed),
                path,
            )
            return parsed
        except Exception as exc:
            logger.warning(
                "Paged experts: failed to load prior file %s (%s); using 0..K-1",
                path,
                exc,
            )
            _PRIOR_CACHE[path] = None
            return None


def load_prior_experts(
    layer_id: Optional[int],
    num_experts: int,
    num_slots: int,
    path: Optional[str] = None,
) -> Optional[List[int]]:
    """Return a deduplicated length-``num_slots`` list of initial experts for ``layer_id``,
    or ``None`` when no prior is configured or found for this layer."""
    resolved_path = path if path is not None else prior_path()
    if not resolved_path or layer_id is None:
        return None
    mapping = _load_prior_file(resolved_path)
    if not mapping:
        return None
    ranked = mapping.get(str(layer_id))
    if not ranked:
        return None
    chosen: List[int] = []
    seen = set()
    for e in ranked:
        if 0 <= e < num_experts and e not in seen:
            chosen.append(e)
            seen.add(e)
            if len(chosen) == num_slots:
                return chosen
    for e in range(num_experts):
        if e not in seen:
            chosen.append(e)
            seen.add(e)
            if len(chosen) == num_slots:
                return chosen
    return chosen


class PriorRecorder:
    """Process-wide optional routing frequency accumulator for offline prior generation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Dict[int, List[int]] = {}
        self._registered_atexit = False
        self._last_flush = 0.0

    def record(self, layer_id: Optional[int], routed_counts: Sequence[int], num_experts: int) -> None:
        out_path = dump_prior_path()
        if not out_path or layer_id is None:
            return
        should_flush = False
        with self._lock:
            if not self._registered_atexit:
                atexit.register(self.flush)
                self._registered_atexit = True
            buf = self._counts.get(layer_id)
            if buf is None or len(buf) < num_experts:
                buf = [0] * num_experts
                self._counts[layer_id] = buf
            for e in range(min(num_experts, len(routed_counts))):
                buf[e] += int(routed_counts[e])
            now = time.monotonic()
            if now - self._last_flush >= 2.0:
                self._last_flush = now
                should_flush = True
        if should_flush:
            self.flush(out_path)

    def flush(self, path: Optional[str] = None) -> Optional[str]:
        out_path = path or dump_prior_path()
        if not out_path:
            return None
        with self._lock:
            if not self._counts:
                return None
            layers_ranked = {
                str(lid): sorted(
                    range(len(cnts)), key=lambda e: (-cnts[e], e)
                )
                for lid, cnts in sorted(self._counts.items())
            }
        try:
            parent = os.path.dirname(os.path.abspath(out_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = f"{out_path}.tmp.{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"layers": layers_ranked}, f, indent=2)
            os.replace(tmp, out_path)
            logger.info(
                "Paged experts: dumped hot-expert prior for %d layer(s) to %s",
                len(layers_ranked),
                out_path,
            )
            return out_path
        except Exception as exc:
            logger.warning("Paged experts: failed to write prior %s: %s", out_path, exc)
            return None


_RECORDER = PriorRecorder()


def get_prior_recorder() -> PriorRecorder:
    return _RECORDER
