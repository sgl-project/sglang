"""PD prefill late binding: let the router pick the decode engine at prefill
completion instead of at prefill dispatch.

Dynamo's SGLang prefill handler yields the bootstrap info, which makes the
frontend route the decode leg, right after ``Engine.async_generate`` returns.
With ``SGLANG_PD_LATE_BIND=1`` on a PD prefill server:

* ``Engine.async_generate(stream=True)`` returns only once the scheduler has
  streamed a first ("bind") chunk for the request, so the decode engine is
  chosen against the decoding load at that moment;
* the prefill scheduler runs the request before its decode handshake
  (optimistic prefill: ``--optimistic-prefill-attempts >= 1`` is required) and
  streams the bind chunk once the request cannot progress without a decode
  peer: its prefill is done and its KV is parked, or it waits in the bootstrap
  queue without optimistic eligibility. Every such state signals, so a request
  never waits for a bootstrap that only its own signal would start;
* parked KV whose decode peer arrives while a forward runs is sent from a side
  stream, so the send does not wait for that forward.

``SGLANG_PD_LATE_BIND_POINT=launch`` signals when the request's last forward has
been launched instead of when it has finished (the handshake then overlaps the
forward's GPU tail). ``SGLANG_PD_LATE_BIND_CTRL=<path>`` gates the engine-side
wait on the existence of ``<path>`` (re-read at most once a second), for
same-stack A/B runs.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, AsyncIterator, List, Optional

logger = logging.getLogger(__name__)

_ENV_ENABLE = "SGLANG_PD_LATE_BIND"
_ENV_POINT = "SGLANG_PD_LATE_BIND_POINT"
_ENV_CTRL = "SGLANG_PD_LATE_BIND_CTRL"
_ENV_LOG_INTERVAL = "SGLANG_PD_LATE_BIND_LOG_INTERVAL_S"

FAKE_BOOTSTRAP_HOST = "2.2.2.2"  # sglang.srt.disaggregation.mode


def enabled() -> bool:
    return os.environ.get(_ENV_ENABLE, "0").strip().lower() in ("1", "true", "yes")


def bind_point() -> str:
    point = os.environ.get(_ENV_POINT, "complete").strip().lower()
    return "launch" if point == "launch" else "complete"


class _CtrlGate:
    """Existence of the control file, cached for ``ttl`` seconds."""

    def __init__(self, path: Optional[str], ttl: float = 1.0) -> None:
        self.path = path
        self.ttl = ttl
        self._checked_at = -1e18
        self._value = True

    def active(self) -> bool:
        if not self.path:
            return True
        now = time.monotonic()
        if now - self._checked_at >= self.ttl:
            self._checked_at = now
            try:
                value = os.path.exists(self.path)
            except OSError:
                value = self._value
            if value != self._value:
                logger.info("PD late bind control %s: active=%s", self.path, value)
            self._value = value
        return self._value


_GATE: Optional[_CtrlGate] = None


def _gate() -> _CtrlGate:
    global _GATE
    if _GATE is None:
        _GATE = _CtrlGate(os.environ.get(_ENV_CTRL) or None)
    return _GATE


def engine_waits_for_bind(server_args: Any, obj: Any) -> bool:
    """Whether ``async_generate`` should hold the stream until the bind chunk."""
    if not enabled():
        return False
    if getattr(server_args, "disaggregation_mode", "null") != "prefill":
        return False
    if getattr(server_args, "optimistic_prefill_attempts", 0) <= 0 and (
        getattr(server_args, "disaggregation_decode_allocation_policy", "early")
        != "prefill_complete"
    ):
        # Without optimistic prefill the request waits for its bootstrap before
        # it runs, and the bootstrap waits for this stream: never hold it.
        return False
    room = getattr(obj, "bootstrap_room", None)
    host = getattr(obj, "bootstrap_host", None)
    if room is None or isinstance(room, list):
        return False
    if host is None or isinstance(host, list) or host == FAKE_BOOTSTRAP_HOST:
        return False
    return _gate().active()


async def hold_until_first_output(generator: AsyncIterator[Any]) -> AsyncIterator[Any]:
    """Pull the first item, then hand back a stream that replays it first."""
    try:
        first = await generator.__anext__()
    except StopAsyncIteration:
        first = None
        exhausted = True
    else:
        exhausted = False

    async def _replay():
        if exhausted:
            return
        yield first
        async for item in generator:
            yield item

    return _replay()


def _pct(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    v = sorted(values)
    k = (len(v) - 1) * q
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


class LateBindStats:
    """Scheduler-side counters, logged on one rank every interval."""

    def __init__(self) -> None:
        self.interval = float(os.environ.get(_ENV_LOG_INTERVAL, "60"))
        self.last_log = time.monotonic()
        self.reset()

    def reset(self) -> None:
        self.signals = {"complete": 0, "launch": 0, "blocked": 0}
        self.sends = {"loop": 0, "launch_poll": 0}
        self.side_stream_sends = 0
        self.wait_ms: List[float] = []  # signal -> send issued
        self.park_ms: List[float] = []  # parked (prefill done) -> send issued

    def on_signal(self, reqs, where: str) -> None:
        now = time.perf_counter()
        for req in reqs:
            req.late_bind_signal_t = now
        self.signals[where] = self.signals.get(where, 0) + len(reqs)

    def on_park(self, req) -> None:
        req.late_bind_park_t = time.perf_counter()

    def on_send(self, req, where: str, side_stream: bool) -> None:
        now = time.perf_counter()
        self.sends[where] = self.sends.get(where, 0) + 1
        if side_stream:
            self.side_stream_sends += 1
        t = getattr(req, "late_bind_signal_t", None)
        if t is not None:
            self.wait_ms.append(1000.0 * (now - t))
        t = getattr(req, "late_bind_park_t", None)
        if t is not None:
            self.park_ms.append(1000.0 * (now - t))

    def maybe_log(self, *, parked: int, log: bool) -> None:
        now = time.monotonic()
        if now - self.last_log < self.interval:
            return
        if log:
            logger.info(
                "PD late bind: signals %s, sends %s (side stream %d), parked now %d, "
                "signal->send ms p50 %.1f p90 %.1f max %.1f (n %d), "
                "park->send ms p50 %.1f p90 %.1f max %.1f (n %d)",
                self.signals,
                self.sends,
                self.side_stream_sends,
                parked,
                _pct(self.wait_ms, 0.5),
                _pct(self.wait_ms, 0.9),
                max(self.wait_ms) if self.wait_ms else float("nan"),
                len(self.wait_ms),
                _pct(self.park_ms, 0.5),
                _pct(self.park_ms, 0.9),
                max(self.park_ms) if self.park_ms else float("nan"),
                len(self.park_ms),
            )
        self.last_log = now
        self.reset()
