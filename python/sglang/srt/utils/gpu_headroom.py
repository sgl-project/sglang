"""Device-memory headroom guard and memory telemetry.

PyTorch's caching allocator keeps every block it ever reserved. On a 32k-chunk
PD prefill worker serving 100k-600k-token contexts, the reserved pool can grow
until the driver has ~0.1 GiB left: the caching allocator still serves its own
tensors, but every user outside it -- Triton module loads, symmetric-memory
(cuMemCreate) mappings, NCCL fallback buffers, the Mooncake transfer engine --
then runs on an empty device, and a large contiguous request makes the
allocator flush everything (an OOM retry with a full device sync).

Before a batch is launched, ``maybe_release`` checks the driver's free memory
(``cudaMemGetInfo``, no device sync). Below SGLANG_GPU_HEADROOM_MIN_MB it
returns the allocator's unused cached blocks to the driver
(``torch.cuda.empty_cache``), at most once per
SGLANG_GPU_HEADROOM_MIN_INTERVAL_S. Blocks held by in-flight batches are
untouched. With SGLANG_GPU_MEM_LOG_INTERVAL_S > 0 it also logs one memory
line per interval (driver free, its minimum, allocator reserved / allocated and
the interval's peak allocation).
"""

from __future__ import annotations

import logging
import time

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

TAG = "GPU headroom"

_GIB = float(1 << 30)
_state = {
    "last_release": 0.0,
    "last_log": 0.0,
    "releases": 0,
    "released_bytes": 0,
    "min_free": None,
    "checks": 0,
    "disabled": False,
}


def maybe_release() -> None:
    if _state["disabled"]:
        return
    min_mb = envs.SGLANG_GPU_HEADROOM_MIN_MB.get()
    log_s = envs.SGLANG_GPU_MEM_LOG_INTERVAL_S.get()
    if (min_mb is None or min_mb <= 0) and (log_s is None or log_s <= 0):
        _state["disabled"] = True
        return
    if not torch.cuda.is_available():
        _state["disabled"] = True
        return
    try:
        free, _total = torch.cuda.mem_get_info()
    except RuntimeError:
        return
    _state["checks"] += 1
    if _state["min_free"] is None or free < _state["min_free"]:
        _state["min_free"] = free
    now = time.monotonic()
    if (
        min_mb
        and min_mb > 0
        and free < (int(min_mb) << 20)
        and now - _state["last_release"]
        >= envs.SGLANG_GPU_HEADROOM_MIN_INTERVAL_S.get()
    ):
        _state["last_release"] = now
        reserved = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        free_after, _ = torch.cuda.mem_get_info()
        released = max(0, reserved - torch.cuda.memory_reserved())
        _state["releases"] += 1
        _state["released_bytes"] += released
        logger.info(
            "%s guard: driver free %.2f GiB < %.2f GiB; empty_cache returned "
            "%.2f GiB, free now %.2f GiB (releases=%d)",
            TAG,
            free / _GIB,
            min_mb / 1024.0,
            released / _GIB,
            free_after / _GIB,
            _state["releases"],
        )
        free = free_after
    if log_s and log_s > 0 and now - _state["last_log"] >= log_s:
        _state["last_log"] = now
        peak = torch.cuda.max_memory_allocated()
        logger.info(
            "%s mem: free=%.2f GiB min_free=%.2f GiB reserved=%.2f GiB "
            "allocated=%.2f GiB peak_allocated=%.2f GiB releases=%d released=%.2f GiB",
            TAG,
            free / _GIB,
            (_state["min_free"] or 0) / _GIB,
            torch.cuda.memory_reserved() / _GIB,
            torch.cuda.memory_allocated() / _GIB,
            peak / _GIB,
            _state["releases"],
            _state["released_bytes"] / _GIB,
        )
        torch.cuda.reset_peak_memory_stats()
        _state["min_free"] = free
