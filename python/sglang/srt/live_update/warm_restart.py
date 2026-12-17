"""Surviving-HTTP Warm Restart coordinator and WeightCacheDaemon digest guard (Part 2).

Respawns all TP ``Scheduler`` and ``DetokenizerManager`` child processes from the
committed ``SourceTree`` while the parent HTTP / ``TokenizerManager`` process
preserves its listening socket, PID, and ``LiveUpdateManager`` history.

When ``WeightCacheDaemon`` (``#50943`` / ``#53081`` / ``#51486``) is attached:
- ``reload_weights=False``: verifies ``weight_digest`` matches the daemon's cached
  ``weight_code_digest`` and re-attaches via zero-copy ``vmm_fd`` / ``cudaIpc``
  in ~1–5 s without re-reading safetensors;
- ``reload_weights=True``: increments the weight generation key so the daemon
  invalidates the stale tensor layout and reloads cleanly from ``SourceTree``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import inspect
import os
import signal
from typing import Any, Callable, Optional, Sequence


@dataclass
class WeightCacheGenerationTracker:
    """Tracks WeightCacheDaemon ``weight_code_digest`` compatibility across warm restarts."""

    active_weight_digest: str
    generation: int = 0
    available: bool = True

    def decide_reuse(
        self, *, candidate_weight_digest: str, reload_weights: bool
    ) -> tuple[bool, int]:
        """Return ``(reuse_existing_snapshot, effective_generation)``."""
        if (
            not self.available
            or reload_weights
            or candidate_weight_digest != self.active_weight_digest
        ):
            self.generation += 1
            self.active_weight_digest = candidate_weight_digest
            self.available = True
            return (False, self.generation)
        return (True, self.generation)


@dataclass
class WarmRestartHandles:
    """Captured launch callables and child handles in the surviving HTTP parent."""

    server_args: Any
    init_tokenizer_manager_fn: Callable[..., tuple[Any, Any]]
    run_scheduler_process_fn: Callable[..., Any]
    run_detokenizer_process_fn: Callable[..., Any]
    scheduler_result: Any
    watchdog: Optional[Any] = None
    generation: int = 0
    weight_tracker: WeightCacheGenerationTracker = field(
        default_factory=lambda: WeightCacheGenerationTracker(active_weight_digest="")
    )


def terminate_worker_group_simultaneously(
    pids: Sequence[int],
    *,
    kill_fn: Callable[[int, int], None] = os.kill,
    reap_fn: Optional[Callable[[int], None]] = None,
) -> list[int]:
    """Send ``SIGKILL`` to every old worker PID in one tight pass before reaping.

    On TP > 1, killing rank 0 sequentially causes peer TP ranks to observe a
    broken Gloo/TCPStore socket and invoke ``kill_process_tree(os.getppid())``,
    which would kill the surviving HTTP parent. Issuing ``SIGKILL`` across all
    old worker PIDs first prevents any peer rank from running its disconnect handler.
    """
    unique_pids: list[int] = []
    seen: set[int] = set()
    for pid in pids:
        if pid > 0 and pid not in seen:
            seen.add(pid)
            unique_pids.append(pid)

    for pid in unique_pids:
        try:
            kill_fn(pid, signal.SIGKILL)
        except OSError:
            pass

    if reap_fn is not None:
        for pid in unique_pids:
            try:
                reap_fn(pid)
            except (ChildProcessError, ProcessLookupError):
                pass
    return unique_pids


class WarmRestartCoordinator:
    """Executes surviving-HTTP worker respawn and ``ServerStatus.Up`` swapover."""

    def __init__(
        self,
        handles: WarmRestartHandles,
        *,
        port_args_factory: Callable[[Any], Any],
        launch_schedulers_fn: Callable[
            [Any, Any, Callable[..., Any]], tuple[Any, Sequence[Any]]
        ],
        launch_detokenizers_fn: Callable[..., tuple[Sequence[Any], Sequence[str]]],
        watchdog_factory: Callable[[Sequence[Any], Sequence[str]], Any],
        set_global_state_fn: Callable[[Any, Any, dict[str, Any]], None],
        server_up_status: Any,
        refresh_weight_daemon_fn: Optional[Callable[[str, int], None]] = None,
        rebuild_http_handlers_fn: Optional[Callable[[Any, Any], None]] = None,
        kill_fn: Callable[[int, int], None] = os.kill,
        reap_fn: Optional[Callable[[int], None]] = None,
        on_teardown_state_fn: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self._handles = handles
        self._port_args_factory = port_args_factory
        self._launch_schedulers_fn = launch_schedulers_fn
        self._launch_detokenizers_fn = launch_detokenizers_fn
        self._watchdog_factory = watchdog_factory
        self._set_global_state_fn = set_global_state_fn
        self._server_up_status = server_up_status
        self._refresh_weight_daemon_fn = refresh_weight_daemon_fn
        self._rebuild_http_handlers_fn = rebuild_http_handlers_fn
        self._kill_fn = kill_fn
        self._reap_fn = reap_fn
        self._on_teardown_state_fn = on_teardown_state_fn

    @property
    def generation(self) -> int:
        return self._handles.generation

    def collect_old_worker_pids(self) -> list[int]:
        sched_res = self._handles.scheduler_result
        pids = list(getattr(sched_res, "all_child_pids", []) or [])
        for proc in getattr(sched_res, "scheduler_procs", []) or []:
            proc_pid = getattr(proc, "pid", 0) or 0
            if proc_pid > 0 and proc_pid not in pids:
                pids.append(proc_pid)
        return pids

    def _terminate_with_guard(self, pids: Sequence[int]) -> list[int]:
        if self._on_teardown_state_fn is not None:
            self._on_teardown_state_fn(True)
        try:
            return terminate_worker_group_simultaneously(
                pids, kill_fn=self._kill_fn, reap_fn=self._reap_fn
            )
        finally:
            if self._on_teardown_state_fn is not None:
                self._on_teardown_state_fn(False)

    def warm_restart(
        self,
        *,
        tree_digest: str,
        weight_digest: str,
        forward_digest: str,
        reload_weights: bool,
        invalidate_graph_archive: bool,
        deadline: Optional[float] = None,
    ) -> dict[str, Any]:
        """Stop watchdog, SIGKILL old worker group simultaneously, respawn from updated
        ``SourceTree``, swap global ``TokenizerManager`` with ``ServerStatus.Up``, and re-arm watchdog."""
        tracker = self._handles.weight_tracker
        # decide_reuse advances the generation on a cache miss, so preview on a copy.
        reuse_wc, wc_gen = replace(tracker).decide_reuse(
            candidate_weight_digest=weight_digest,
            reload_weights=reload_weights,
        )
        refresh = self._refresh_weight_daemon_fn
        if not reuse_wc and refresh is None:
            if tracker.active_weight_digest or not tracker.available:
                err = RuntimeError(
                    "WeightCacheDaemon refresh requires refresh_weight_daemon_fn"
                )
                err.preflight_only = True  # type: ignore[attr-defined]
                raise err
            wc_gen = tracker.generation  # No daemon attached.

        if self._handles.watchdog is not None:
            self._handles.watchdog.stop()

        old_pids = self.collect_old_worker_pids()
        killed_pids = self._terminate_with_guard(old_pids)

        # Allocate next worker generation and publish env BEFORE refreshing daemon or spawning workers!
        next_gen = self._handles.generation + 1
        os.environ["SGLANG_LIVE_UPDATE_GEN"] = str(next_gen)
        os.environ["SGLANG_LIVE_UPDATE_WEIGHT_DIGEST"] = weight_digest
        os.environ["SGLANG_LIVE_UPDATE_WEIGHT_GEN"] = str(wc_gen)
        if not reuse_wc and refresh is not None:
            # Mark daemon unavailable before tearing down the old daemon so recovery
            # after a mid-refresh failure always rebuilds instead of reusing a dead daemon.
            tracker.available = False
            tracker.active_weight_digest = ""
            refresh(weight_digest, wc_gen)
            tracker.active_weight_digest = weight_digest
            tracker.generation = wc_gen
            tracker.available = True

        sargs = self._handles.server_args
        new_port_args = self._port_args_factory(sargs)
        sched_res, sched_procs = self._launch_schedulers_fn(
            sargs, new_port_args, self._handles.run_scheduler_process_fn
        )
        # Track the replacement scheduler immediately so even a detokenizer-launch error
        # cleans up the newly launched scheduler PIDs rather than targeting old PIDs twice!
        self._handles.scheduler_result = sched_res
        self._handles.generation = next_gen

        detok_procs, detok_names = self._launch_detokenizers_fn(
            server_args=sargs,
            port_args=new_port_args,
            run_detokenizer_process_func=self._handles.run_detokenizer_process_fn,
        )
        sched_res.detokenizer_procs = list(detok_procs)
        for dp in detok_procs:
            dp_pid = getattr(dp, "pid", 0) or 0
            if dp_pid > 0:
                sched_res.all_child_pids.append(dp_pid)

        new_tm, new_tpl = self._handles.init_tokenizer_manager_fn(sargs, new_port_args)
        wait_fn = sched_res.wait_for_ready
        try:
            sig = inspect.signature(wait_fn)
            accepts_deadline = "deadline" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_deadline = False
        try:
            if deadline is not None and accepts_deadline:
                wait_fn(deadline=deadline)
            else:
                wait_fn()
        except TimeoutError:
            self._terminate_with_guard(self.collect_old_worker_pids())
            raise
        sched_info = sched_res.scheduler_infos[0]
        if "max_req_len" in sched_info:
            new_tm.max_req_len = sched_info["max_req_len"]
        new_tm.max_req_input_len = sched_info["max_req_input_len"]

        all_procs = list(sched_procs) + list(detok_procs)
        all_names = [f"scheduler_{i}" for i in range(len(sched_procs))] + list(
            detok_names
        )
        new_wd = self._watchdog_factory(all_procs, all_names)
        new_wd.start()
        new_tm._subprocess_watchdog = new_wd
        self._handles.watchdog = new_wd

        # Rebuild HTTP app.state serving handlers (e.g. openai_serving_chat) bound to the new
        # TokenizerManager BEFORE publishing ServerStatus.Up so no handler retains the dead manager!
        if self._rebuild_http_handlers_fn is not None:
            self._rebuild_http_handlers_fn(new_tm, new_tpl)

        new_tm.server_status = self._server_up_status
        self._set_global_state_fn(new_tm, new_tpl, sched_res.scheduler_infos[0])
        return {
            "generation": self._handles.generation,
            "tree_digest": tree_digest,
            "weight_digest": weight_digest,
            "forward_digest": forward_digest,
            "reused_weight_cache": reuse_wc,
            "weight_cache_generation": wc_gen,
            "invalidated_graph_archive": invalidate_graph_archive,
            "killed_pids": killed_pids,
        }
