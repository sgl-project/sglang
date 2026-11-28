"""PD decode admission cap: hold transferred requests in the prebuilt waiting
queue while the running batch is at ``k``, with a max-wait guard.

A transferred request normally joins the running decode batch at the next
scheduler iteration whenever fewer than ``max_running_requests`` run. Every
extra co-runner raises every co-runner's per-token cost, while the time a
request waits before its first token is not part of its inter-token latency
(the first token is streamed with the request's first decode output, i.e. after
admission). With ``SGLANG_PD_DECODE_ADMIT_CAP=k`` on a PD decode server:

* a waiting request is admitted at once only while fewer than ``k``
  unfinished requests run (and never past ``max_running_requests``);
* ``SGLANG_PD_DECODE_ADMIT_MAX_WAIT_MS=W`` admits the queue head anyway once
  it has waited ``W`` ms (unset: no guard). Health-check requests are never
  held;
* ``SGLANG_PD_DECODE_ADMIT_CAP_CTRL=<path>`` turns the cap on only if
  ``<path>`` exists when the scheduler starts (read once), for same-stack A/B
  runs;
* ``SGLANG_PD_DECODE_ADMIT_CAP_LOG_INTERVAL_S`` (default 30) sets the period
  of the ``PD decode admit cap:`` stats line.

Every rank of a decode engine must admit the same requests. The queue order
and the running set are identical on all ranks; the guard's clock is not, so
the number of expired head requests is MAX-reduced over the attention-TP and
attention-CP CPU groups (only while the cap holds a request back and a guard
is set). The cap is off under pipeline parallelism, where a collective at
batch selection would deadlock.

Unset ``SGLANG_PD_DECODE_ADMIT_CAP`` (or ``0``) leaves admission unchanged.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

_ENV_CAP = "SGLANG_PD_DECODE_ADMIT_CAP"
_ENV_MAX_WAIT_MS = "SGLANG_PD_DECODE_ADMIT_MAX_WAIT_MS"
_ENV_CTRL = "SGLANG_PD_DECODE_ADMIT_CAP_CTRL"
_ENV_LOG_INTERVAL = "SGLANG_PD_DECODE_ADMIT_CAP_LOG_INTERVAL_S"

_T0 = "_pd_admit_cap_t0"  # per-request time it was first seen waiting


def _env_int(name: str) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return 0
    try:
        return int(raw)
    except ValueError:
        logger.warning("%s=%r is not an integer; admission cap off", name, raw)
        return 0


def _env_ms(name: str) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return math.inf
    try:
        value = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; no max-wait guard", name, raw)
        return math.inf
    return value / 1000.0 if value >= 0 else math.inf


def _pct(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * q
    f = int(math.floor(k))
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


class AdmitCapStats:
    def __init__(self, interval_s: float) -> None:
        self.interval_s = interval_s
        self.last_log = time.monotonic()
        self.reset()

    def reset(self) -> None:
        self.admitted = 0
        self.held_admitted = 0  # admitted after waiting behind the cap
        self.guard_admitted = 0
        self.held_iters = 0  # iterations in which the cap held a request back
        self.reductions = 0
        self.waits: List[float] = []  # waits of held requests (s)

    def maybe_log(self, cap: "AdmitCap") -> None:
        now = time.monotonic()
        if now - self.last_log < self.interval_s:
            return
        self.last_log = now
        if cap.verbose and (self.admitted or self.held_iters):
            w = sorted(self.waits)
            logger.info(
                "PD decode admit cap: k=%d max_wait_ms=%s admitted=%d held=%d "
                "guard=%d held_iters=%d reductions=%d wait_ms p50=%.1f p90=%.1f "
                "max=%.1f",
                cap.k,
                "inf" if math.isinf(cap.max_wait_s) else f"{cap.max_wait_s * 1e3:g}",
                self.admitted,
                self.held_admitted,
                self.guard_admitted,
                self.held_iters,
                self.reductions,
                _pct(w, 0.5) * 1e3,
                _pct(w, 0.9) * 1e3,
                (w[-1] if w else 0.0) * 1e3,
            )
        self.reset()


class AdmitCap:
    def __init__(
        self,
        k: int,
        max_wait_s: float,
        groups: Sequence[Any],
        verbose: bool,
        log_interval_s: float = 30.0,
    ) -> None:
        self.k = k
        self.max_wait_s = max_wait_s
        self.groups = [
            g
            for g in groups
            if g is not None and torch.distributed.get_world_size(g) > 1
        ]
        self.verbose = verbose
        self.stats = AdmitCapStats(log_interval_s)
        self._guarded = 0  # head requests the last allowance() let past the cap

    # ------------------------------------------------------------------ policy
    def allowance(
        self, waiting_queue: Sequence[Any], running_reqs: Sequence[Any], free_slots: int
    ) -> int:
        """How many requests from the head of ``waiting_queue`` may be admitted
        this iteration (``free_slots`` = max_running_requests - running)."""
        now = time.monotonic()
        for req in waiting_queue:
            if getattr(req, _T0, None) is None:
                setattr(req, _T0, now)
        running = sum(1 for r in running_reqs if not r.finished())
        under_cap = max(0, self.k - running)
        n = len(waiting_queue)
        self._guarded = 0
        if n <= under_cap or free_slots <= under_cap:
            return free_slots
        # The cap holds requests back: the head beyond `under_cap` may still go
        # if it is a health check or has waited past the guard.
        if math.isinf(self.max_wait_s):
            extra = self._leading(waiting_queue, under_cap, None)
        else:
            extra = self._leading(waiting_queue, under_cap, now)
            if self.groups:
                flag = torch.tensor([extra], dtype=torch.int32)
                for g in self.groups:
                    torch.distributed.all_reduce(
                        flag, op=torch.distributed.ReduceOp.MAX, group=g
                    )
                extra = int(flag.item())
                self.stats.reductions += 1
        allowed = min(free_slots, under_cap + extra)
        if allowed < min(n, free_slots):
            self.stats.held_iters += 1
        self._guarded = max(0, allowed - under_cap)
        return allowed

    def _leading(self, waiting_queue: Sequence[Any], start: int, now: Optional[float]) -> int:
        from sglang.srt.disaggregation.checksum import is_health_check_req

        extra = 0
        for req in list(waiting_queue)[start:]:
            if is_health_check_req(req):
                extra += 1
            elif now is not None and now - getattr(req, _T0) >= self.max_wait_s:
                extra += 1
            else:
                break
        return extra

    def on_admitted(self, admitted: Sequence[Any]) -> None:
        now = time.monotonic()
        guarded, self._guarded = self._guarded, 0
        for req in admitted:
            t0 = getattr(req, _T0, None)
            setattr(req, _T0, None)
            self.stats.admitted += 1
            if t0 is not None and now - t0 > 0.002:
                self.stats.held_admitted += 1
                self.stats.waits.append(now - t0)
        self.stats.guard_admitted += guarded
        self.stats.maybe_log(self)


_UNSET = object()


def get(scheduler: Any) -> Optional[AdmitCap]:
    """The scheduler's admission cap, built from the environment on first use
    (None when off)."""
    cap = getattr(scheduler, "_pd_admit_cap", _UNSET)
    if cap is not _UNSET:
        return cap
    cap = None
    k = _env_int(_ENV_CAP)
    if k > 0:
        ctrl = os.environ.get(_ENV_CTRL, "").strip()
        from sglang.srt.runtime_context import get_parallel

        pp_size = get_parallel().pp_size
        if ctrl and not os.path.exists(ctrl):
            logger.info("PD decode admit cap off: control file %s absent", ctrl)
        elif pp_size > 1:
            logger.warning("PD decode admit cap off: not supported with PP (%d)", pp_size)
        else:
            groups = [
                getattr(scheduler, "attn_tp_cpu_group", None),
                getattr(scheduler, "attn_cp_cpu_group", None),
            ]
            verbose = get_parallel().tp_rank == 0
            interval = float(os.environ.get(_ENV_LOG_INTERVAL, "30") or 30)
            cap = AdmitCap(k, _env_ms(_ENV_MAX_WAIT_MS), groups, verbose, interval)
            logger.info(
                "PD decode admit cap on: k=%d, max wait %s ms, max-running-requests %s%s",
                cap.k,
                "inf" if math.isinf(cap.max_wait_s) else f"{cap.max_wait_s * 1e3:g}",
                getattr(scheduler, "max_running_requests", "?"),
                f", control file {ctrl}" if ctrl else "",
            )
    scheduler._pd_admit_cap = cap
    return cap
