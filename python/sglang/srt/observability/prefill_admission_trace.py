"""Bounded, opt-in evidence for a traced request's prefill admission check."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from sglang.srt.observability.req_time_stats import convert_time_to_realtime_ns

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

PREFILL_ADMISSION_TRACE_LEVEL = 4


def admission_trace_enabled(req: Req) -> bool:
    time_stats = getattr(req, "time_stats", None)
    if getattr(time_stats, "forward_entry_time", 0.0) != 0.0:
        return False
    ctx = getattr(time_stats, "trace_ctx", None)
    return (
        getattr(ctx, "tracing_enable", False) is True
        and isinstance(getattr(ctx, "trace_level", None), int)
        and ctx.trace_level >= PREFILL_ADMISSION_TRACE_LEVEL
    )


def record_admission_wait(req: Req, reason: str, **counts: int) -> None:
    """Emit a try_schedule event once per reason before the first forward pass.

    Recorded timestamps share the initial wait queue entry's realtime offset
    and fall between wait_queue_entry_time and forward_entry_time, so
    TraceReqContext attaches the cached event to PREFILL_WAITING even if a
    concurrent request arrival recalibrates the global clock diff.
    """
    if not admission_trace_enabled(req):
        return
    time_stats = req.time_stats
    ctx = time_stats.trace_ctx
    if getattr(ctx, "root_span_context", None) is None:
        return
    from opentelemetry import trace

    # tracing_enable describes process configuration, not this request's W3C
    # sampled flag. The root context also survives scheduler serialization.
    parent = trace.get_current_span(ctx.root_span_context).get_span_context()
    if not parent.trace_flags.sampled:
        return
    emitted = getattr(ctx, "_prefill_admission_reasons", None)
    if emitted is None:
        emitted = ctx._prefill_admission_reasons = set()
    if reason in emitted:
        return
    emitted.add(reason)
    mono_ts = time.perf_counter()
    wait_entry = getattr(time_stats, "wait_queue_entry_time", 0.0)
    if isinstance(wait_entry, (int, float)) and wait_entry > mono_ts:
        mono_ts = wait_entry
    offset = getattr(time_stats, "_wait_realtime_offset", None)
    now = convert_time_to_realtime_ns(mono_ts, offset=offset)
    ctx.trace_event(
        "try_schedule",
        PREFILL_ADMISSION_TRACE_LEVEL,
        now,
        {"reason": reason, **counts},
    )
