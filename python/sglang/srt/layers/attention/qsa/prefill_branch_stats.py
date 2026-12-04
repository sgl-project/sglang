"""Debug counters for the QSA prefill dispatch (off unless env-enabled).

``SGLANG_DEBUG_QSA_PREFILL_BRANCH_STATS=<dir>`` counts every prefill attention call:
on the host per branch (``cute_union``, ``triton_union``, ``triton_split``,
``direct``, ``generic``, ``fallback.<reason>``) with the call shapes seen per branch,
and on the device how many union calls the device-side overlap check sent to the
per-row kernel. Each rank writes ``<dir>/qsa_prefill_branch_stats_rank<r>.json`` at
most every ``_DUMP_INTERVAL_S``; ``snapshot()`` returns the same data in-process.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_STATS_DIR: Optional[str] = envs.SGLANG_DEBUG_QSA_PREFILL_BRANCH_STATS.get()
ENABLED = _STATS_DIR is not None
UNION_BRANCHES = ("cute_union", "triton_union", "triton_split")
_MAX_SHAPES = 512  # distinct shape keys kept per branch
_DUMP_INTERVAL_S = 10.0

_host_counts: dict[str, int] = {}
_shapes: dict[str, dict[str, int]] = {}
# per union branch: [calls that took the per-row kernel] (device-side decision)
_per_row: dict[str, torch.Tensor] = {}
_last_dump = 0.0


def _bucket(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()  # next power of two


def count(
    branch: str, *, num_tokens: int = 0, num_requests: int = 0, max_seqlen_k: int = 0
) -> None:
    _host_counts[branch] = _host_counts.get(branch, 0) + 1
    shapes = _shapes.setdefault(branch, {})
    reqs = num_requests if num_requests <= 8 else _bucket(num_requests)
    key = f"T<={_bucket(num_tokens)} B={reqs} K<={_bucket(max_seqlen_k)}"
    if key in shapes or len(shapes) < _MAX_SHAPES:
        shapes[key] = shapes.get(key, 0) + 1


def count_per_row(branch: str, *, counter: torch.Tensor, n_tiles: int) -> None:
    """Adds 1 on the device when this union call took the per-row kernel (graph-safe)."""
    acc = _per_row.get(branch)
    if acc is None:
        acc = _per_row[branch] = torch.zeros(
            1, dtype=torch.int64, device=counter.device
        )
    acc.add_((counter * 2 >= n_tiles).to(torch.int64))


def snapshot() -> dict:
    """Current counters (synchronizes the device; call outside CUDA-graph capture)."""
    return {
        "host_calls": dict(_host_counts),
        "device_per_row_calls": {b: int(t.item()) for b, t in _per_row.items()},
        "shapes": {b: dict(s) for b, s in _shapes.items()},
    }


def maybe_dump() -> None:
    """Writes this rank's JSON at most every _DUMP_INTERVAL_S; eager callers only."""
    global _last_dump
    now = time.monotonic()
    if now - _last_dump < _DUMP_INTERVAL_S or torch.cuda.is_current_stream_capturing():
        return
    _last_dump = now
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    data = snapshot()
    data.update(rank=rank, pid=os.getpid(), time=time.time())
    os.makedirs(_STATS_DIR, exist_ok=True)
    path = os.path.join(_STATS_DIR, f"qsa_prefill_branch_stats_rank{rank}.json")
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)
    logger.info(
        "[QSA prefill] branch stats rank %d: %s per-row %s",
        rank,
        data["host_calls"],
        data["device_per_row_calls"],
    )
