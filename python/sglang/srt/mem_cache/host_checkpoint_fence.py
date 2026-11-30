"""Producer fence for host-only KDA checkpoint copies, plus
per-pass scheduler stats.

With ``SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`` a finished request's KDA state is
copied to the host Mamba pool inside result processing, and the scheduler thread
waits for that copy (``finish_event.synchronize()``). The copy's start event is
recorded on the schedule stream. The overlap loop has already fenced that stream
behind the *next* forward (the whole-forward WAR barrier: HiCache leaves no
prefill shared-read-done event). So the CPU blocked until forward N+1 ended, and
the GPU then sat idle while batch N+2 was scheduled.

The copy's producer is forward N, whose result is being processed and which is
complete (its ``copy_done`` was synchronized). The copy needs only the
schedule-stream work queued before the barrier (the request's slot rows). The
fence records that point and runs the copy behind it on the device-to-host
stream. The copy still finishes before the scheduler returns, so the slot
lifetime and host-index publication do not change.

``SGLANG_OPT_MAMBA_HOST_CHECKPOINT_FENCE``: ``0`` (default, off), ``1`` (on), or
``file:<path>`` (on while <path> exists, re-checked at most once a second; for
same-server A/B). ``SGLANG_SCHEDULER_PASS_STATS=1`` logs scheduler phase timings and
checkpoint-copy waits every ``SGLANG_SCHEDULER_PASS_STATS_EVERY`` prefill passes.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager

import torch

logger = logging.getLogger(__name__)

_MODE = os.environ.get("SGLANG_OPT_MAMBA_HOST_CHECKPOINT_FENCE", "0").strip()
STATS_ENABLED = os.environ.get("SGLANG_SCHEDULER_PASS_STATS", "0").strip() == "1"
STATS_EVERY = max(1, int(os.environ.get("SGLANG_SCHEDULER_PASS_STATS_EVERY", "64")))

_file_checked_at = 0.0
_file_value = False


def fence_configured() -> bool:
    """Whether the fence can be on at all (decides whether to record the
    pre-barrier event)."""
    return _MODE not in ("", "0")


def fence_enabled() -> bool:
    global _file_checked_at, _file_value
    if _MODE in ("", "0"):
        return False
    if _MODE == "1":
        return True
    if _MODE.startswith("file:"):
        now = time.monotonic()
        if now - _file_checked_at >= 1.0:
            _file_checked_at = now
            _file_value = os.path.exists(_MODE[5:])
        return _file_value
    return False


# Per scheduler process (one tree cache each).
_pre_war_event = None
_producer_done = False


def record_pre_war_event(stream) -> None:
    """Record the schedule stream's state just before a WAR barrier."""
    global _pre_war_event
    if not fence_configured():
        return
    ev = torch.cuda.Event()
    ev.record(stream)
    _pre_war_event = ev


@contextmanager
def producer_done_scope(result):
    """Mark result processing of a completed forward: host-only checkpoint
    copies made inside may be fenced on the pre-barrier event."""
    global _producer_done
    copy_done = getattr(result, "copy_done", None)
    if not fence_configured() or copy_done is None:
        # No completion event to stand on: keep the stock ordering.
        yield
        return
    copy_done.synchronize()  # result processing synchronizes it first anyway
    _producer_done = True
    try:
        yield
    finally:
        _producer_done = False


def active_pre_war_event(cache=None):
    """The pre-barrier event when the fence applies to a copy made now, else None."""
    if not _producer_done or not fence_enabled():
        return None
    return _pre_war_event


class _Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.ckpt_n = 0
        self.ckpt_fenced = 0
        self.ckpt_wait_ms = 0.0
        self.ckpt_wait_max_ms = 0.0
        self.passes = 0
        self.gnb_ms = 0.0
        self.gnb_max_ms = 0.0
        self.run_ms = 0.0
        self.pbr_ms = 0.0
        self.pbr_max_ms = 0.0
        self.loop_ms = 0.0
        self.t0 = time.perf_counter()


STATS = _Stats()


def note_ckpt(wait_ms: float, fenced: bool) -> None:
    STATS.ckpt_n += 1
    STATS.ckpt_fenced += int(fenced)
    STATS.ckpt_wait_ms += wait_ms
    STATS.ckpt_wait_max_ms = max(STATS.ckpt_wait_max_ms, wait_ms)


def note_iteration(gnb_ms: float, run_ms: float, pbr_ms: float, loop_ms: float,
                   is_prefill: bool, log_rank: bool, tag: str = "") -> None:
    s = STATS
    s.gnb_ms += gnb_ms
    s.gnb_max_ms = max(s.gnb_max_ms, gnb_ms)
    s.run_ms += run_ms
    s.pbr_ms += pbr_ms
    s.pbr_max_ms = max(s.pbr_max_ms, pbr_ms)
    s.loop_ms += loop_ms
    if is_prefill:
        s.passes += 1
    if s.passes >= STATS_EVERY:
        if log_rank:
            wall = (time.perf_counter() - s.t0) * 1e3
            n = max(1, s.passes)
            logger.info(
                "kpd stats%s: passes=%d wall_ms=%.0f per_pass_ms: loop=%.1f "
                "get_next_batch=%.1f (max %.1f) run_batch=%.1f process_result=%.1f "
                "(max %.1f) | hostckpt n=%d fenced=%d wait_ms sum=%.1f per_pass=%.2f "
                "max=%.2f fence=%d",
                tag, s.passes, wall, s.loop_ms / n, s.gnb_ms / n, s.gnb_max_ms,
                s.run_ms / n, s.pbr_ms / n, s.pbr_max_ms, s.ckpt_n, s.ckpt_fenced,
                s.ckpt_wait_ms, s.ckpt_wait_ms / n, s.ckpt_wait_max_ms,
                int(fence_enabled()),
            )
        s.reset()
