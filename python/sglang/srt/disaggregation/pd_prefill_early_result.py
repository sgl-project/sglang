"""Process a finished prefill result before
the next launch, plus per-pass stats.

The PD-prefill overlap loop launches batch N+1 (``run_batch``) and only then
processes the result of batch N, which is where the last chunk's KV, the request
state and the first-token aux are handed to the transfer worker
(``send_kv_chunk(last_chunk=True)``). When the host loop is the bottleneck,
forward N has usually finished by the time batch N+1 is selected, yet its send
waits for the whole CPU launch of N+1 (hundreds of ms of kernel launches).

With ``SGLANG_OPT_PD_PREFILL_EARLY_RESULT=1`` the loop asks, after batch N+1 is
selected and before it is launched, whether result N is complete (a
non-blocking event query, MIN-reduced over the attention-DP shard so both shard
ranks take the same branch). If so, it processes N first. Nothing waits for
the GPU: a result that is not complete keeps the stock order. The result is
processed by the same code; only its position moves ahead of the launch:

* backups queued meanwhile are submitted after the launch, as before (their
  copies are fenced on the forward stream that then holds forward N+1);
* the WAR barrier for forward N+1 is applied after result processing in every
  barrier mode (the coarse one already was), so the send's host-index copy and
  ``indices_event`` never queue behind forward N+1 on the schedule stream.

``SGLANG_PD_PREFILL_EARLY_RESULT_STATS=1`` logs one 'early-result stats' line
every ``SGLANG_PD_PREFILL_EARLY_RESULT_LOG_EVERY`` passes, with or without the
reorder: with it off the loop only queries the event (the would-be-early
fraction of the stock loop).
"""

from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


ENABLED = _env_flag("SGLANG_OPT_PD_PREFILL_EARLY_RESULT")
STATS_ENABLED = _env_flag("SGLANG_PD_PREFILL_EARLY_RESULT_STATS")
LOG_EVERY = max(1, int(os.environ.get("SGLANG_PD_PREFILL_EARLY_RESULT_LOG_EVERY", "64") or 64))


def local_result_state(result) -> int:
    """0: copy not submitted; 1: submitted, unfinished; 2: finished (non-blocking)."""
    copy_done = getattr(result, "copy_done", None)
    if copy_done is None or getattr(result, "delay_sample_func", None) is not None:
        return 0
    return 2 if copy_done.query() else 1


class EarlyResultStats:
    """Per scheduler process. Cumulative counters plus a window that resets at
    every log line; the log carries both."""

    __slots__ = (
        "enabled",
        "reorder",
        "rank_tag",
        "tot_checks",
        "tot_ready_local",
        "tot_ready",
        "tot_early",
        "checks",
        "ready_local",
        "ready",
        "early",
        "early_pbr_ms",
        "late_pbr_ms",
        "late_n",
        "run_ms",
        "run_n",
        "ready_wait_ms",
        "ready_wait_n",
        "_t_check",
        "_ready_at_check",
        "_t_run0",
        "t0",
    )

    def __init__(self, enabled: bool, reorder: bool, rank_tag: str = ""):
        self.enabled = enabled
        self.reorder = reorder
        self.rank_tag = rank_tag
        self.tot_checks = self.tot_ready_local = self.tot_ready = self.tot_early = 0
        self._t_check = None
        self._ready_at_check = False
        self._t_run0 = None
        self._reset_window()

    def _reset_window(self) -> None:
        self.checks = self.ready_local = self.ready = self.early = 0
        self.early_pbr_ms = self.late_pbr_ms = 0.0
        self.late_n = 0
        self.run_ms = 0.0
        self.run_n = 0
        self.ready_wait_ms = 0.0
        self.ready_wait_n = 0
        self.t0 = time.perf_counter()

    # -- the check before a launch ------------------------------------------------
    def note_check(self, ready_local: bool, ready: bool) -> None:
        if not self.enabled:
            return
        self._t_check = time.perf_counter()
        self._ready_at_check = ready_local
        self.checks += 1
        self.tot_checks += 1
        self.ready_local += int(ready_local)
        self.tot_ready_local += int(ready_local)
        self.ready += int(ready)
        self.tot_ready += int(ready)

    def note_process(self, early: bool, ms: float, t_start: float) -> None:
        """Result processing of the checked result (early or after the launch)."""
        if not self.enabled:
            return
        if early:
            self.early += 1
            self.tot_early += 1
            self.early_pbr_ms += ms
        else:
            self.late_n += 1
            self.late_pbr_ms += ms
        if self._t_check is not None and self._ready_at_check:
            # Host time between finding the result complete and processing it.
            self.ready_wait_ms += (t_start - self._t_check) * 1e3
            self.ready_wait_n += 1
        self._t_check = None
        self._ready_at_check = False

    def run_begin(self) -> None:
        if self.enabled:
            self._t_run0 = time.perf_counter()

    def run_end(self) -> None:
        if self.enabled and self._t_run0 is not None:
            self.run_ms += (time.perf_counter() - self._t_run0) * 1e3
            self.run_n += 1
            self._t_run0 = None
            self.maybe_log()

    def maybe_log(self) -> None:
        if self.run_n < LOG_EVERY:
            return
        wall = time.perf_counter() - self.t0
        checks = max(self.checks, 1)
        logger.info(
            "early-result stats%s: reorder=%d passes=%d checks=%d "
            "ready_local=%d ready=%d early=%d ready_frac=%.4f early_frac=%.4f "
            "early_pbr_ms=%.2f late_pbr_ms=%.2f run_ms=%.2f ready_wait_ms=%.2f "
            "ready_wait_n=%d wall_s=%.2f tot_checks=%d tot_ready=%d tot_early=%d",
            self.rank_tag,
            int(self.reorder),
            self.run_n,
            self.checks,
            self.ready_local,
            self.ready,
            self.early,
            self.ready / checks,
            self.early / checks,
            self.early_pbr_ms / max(self.early, 1),
            self.late_pbr_ms / max(self.late_n, 1),
            self.run_ms / max(self.run_n, 1),
            self.ready_wait_ms / max(self.ready_wait_n, 1),
            self.ready_wait_n,
            wall,
            self.tot_checks,
            self.tot_ready,
            self.tot_early,
        )
        self._reset_window()


# -- transfer-worker timing (Mooncake) -----------------------------------------
# ``SGLANG_PD_DCP_SEND_STATS=1``: per last-chunk send, the queue wait (enqueue ->
# worker dequeue), the wait on the host-index copy (``indices_event``, plus the
# early-send ``wait_event``) and enqueue -> worker done. One 'send stats'
# line every ``SGLANG_PD_DCP_SEND_STATS_EVERY`` last chunks per process.
SEND_STATS_ENABLED = _env_flag("SGLANG_PD_DCP_SEND_STATS")
SEND_STATS_EVERY = max(
    1, int(os.environ.get("SGLANG_PD_DCP_SEND_STATS_EVERY", "256") or 256)
)


def _pct(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    i = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


class SendStats:
    def __init__(self):
        import threading

        self._lock = threading.Lock()
        self._rows = []  # (qwait_ms, idx_wait_ms, total_ms, proc_ms)
        self._all_idx_ms = 0.0
        self._all_idx_n = 0
        self._tot = 0

    def note_index_wait(self, ms: float) -> None:
        with self._lock:
            self._all_idx_ms += ms
            self._all_idx_n += 1

    def note_last_chunk(
        self, qwait_ms: float, idx_wait_ms: float, total_ms: float, proc_ms: float
    ) -> None:
        with self._lock:
            self._rows.append((qwait_ms, idx_wait_ms, total_ms, proc_ms))
            self._tot += 1
            if len(self._rows) < SEND_STATS_EVERY:
                return
            rows, self._rows = self._rows, []
            all_idx = self._all_idx_ms / max(self._all_idx_n, 1)
            all_n = self._all_idx_n
            self._all_idx_ms = 0.0
            self._all_idx_n = 0
            tot = self._tot
        cols = list(zip(*rows))
        out = []
        for vals in cols:
            v = sorted(vals)
            out.append((sum(v) / len(v), _pct(v, 0.5), _pct(v, 0.9), v[-1]))
        logger.info(
            "send stats: n=%d tot=%d "
            "qwait_ms mean=%.2f p50=%.2f p90=%.2f max=%.2f "
            "idxwait_ms mean=%.2f p50=%.2f p90=%.2f max=%.2f "
            "enq_done_ms mean=%.2f p50=%.2f p90=%.2f max=%.2f "
            "proc_ms mean=%.2f p50=%.2f p90=%.2f max=%.2f "
            "all_chunk_idxwait_ms=%.2f all_chunk_n=%d",
            len(rows),
            tot,
            *out[0],
            *out[1],
            *out[2],
            *out[3],
            all_idx,
            all_n,
        )


SEND_STATS = SendStats() if SEND_STATS_ENABLED else None
