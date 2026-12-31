"""Replace the TP group and detokenizer while the tokenizer and HTTP listeners survive."""

from __future__ import annotations

import os
import signal
from dataclasses import dataclass

from sglang.srt.environ import envs

EXTERNAL_REFRESH = (
    "Stop attached engines and refresh the external WeightCacheDaemon "
    "before starting the service with the new weights."
)


@dataclass
class WarmRestartHandles:
    server_args: object
    init_tokenizer_manager_fn: object
    run_scheduler_process_fn: object
    run_detokenizer_process_fn: object
    scheduler_result: object
    watchdog: object = None
    generation: int = 0
    weight_cache_enabled: bool = False
    weight_cache_available: bool = True
    weight_cache_generation: int = 0
    disk_source: tuple | None = None
    weight_version: str | None = None


def terminate_worker_group_simultaneously(pids, *, kill_fn=os.kill, reap_fn=None):
    targets = list(dict.fromkeys(pid for pid in pids if pid > 0))
    for pid in targets:
        try:
            kill_fn(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if reap_fn:
        for pid in targets:
            try:
                reap_fn(pid)
            except (ChildProcessError, ProcessLookupError):
                pass
    return targets


class WarmRestartCoordinator:
    def __init__(
        self,
        handles,
        *,
        port_args_factory,
        launch_schedulers_fn,
        launch_detokenizers_fn,
        watchdog_factory,
        set_global_state_fn,
        server_up_status,
        refresh_weight_daemon_fn=None,
        kill_fn=os.kill,
        reap_fn=None,
        on_teardown_state_fn=None,
        read_only_weights=False,
    ):
        self.group = handles
        self.ports = port_args_factory
        self.schedulers = launch_schedulers_fn
        self.detokenizers = launch_detokenizers_fn
        self.watchdog = watchdog_factory
        self.publish = set_global_state_fn
        self.up = server_up_status
        self.refresh = refresh_weight_daemon_fn
        self.kill, self.reap = kill_fn, reap_fn
        self.guard = on_teardown_state_fn or (lambda _: None)
        self.read_only_weights = bool(read_only_weights)

    def stop(self):
        h = self.group
        if h.watchdog:
            h.watchdog.stop()
            h.watchdog = None
        group = h.scheduler_result
        pids = list(group.all_child_pids)
        pids.extend(
            p.pid
            for p in (*group.scheduler_procs, *getattr(group, "detokenizer_procs", ()))
        )
        return terminate_worker_group_simultaneously(
            pids, kill_fn=self.kill, reap_fn=self.reap
        )

    def _spawn(self, deadline, check_alive=None):
        h = self.group
        args = h.server_args
        ports = self.ports(args)
        group, schedulers = self.schedulers(args, ports, h.run_scheduler_process_fn)
        h.scheduler_result = group
        detok, names = self.detokenizers(
            server_args=args,
            port_args=ports,
            run_detokenizer_process_func=h.run_detokenizer_process_fn,
        )
        group.detokenizer_procs = list(detok)
        group.all_child_pids.extend(p.pid for p in detok)
        tm, template = h.init_tokenizer_manager_fn(args, ports)
        wait = {"deadline": deadline} if deadline is not None else {}
        if check_alive is not None:
            wait["check_alive"] = check_alive
        group.wait_for_ready(**wait)
        if h.weight_version is not None or h.disk_source is not None:
            sources = [r.get("live_weight_source") for r in group.scheduler_infos]
            if (
                not sources
                or len(sources) != len(schedulers)
                or any(
                    not src
                    or len(src) != 3
                    or h.weight_version is not None
                    and src[2] != h.weight_version
                    or h.disk_source is not None
                    and src != h.disk_source
                    for src in sources
                )
            ):
                raise RuntimeError(
                    "Restarted ranks did not confirm the current weight source and version"
                )
        info = group.scheduler_infos[0]
        tm.max_req_input_len = info["max_req_input_len"]
        if "max_req_len" in info:
            tm.max_req_len = info["max_req_len"]
        labels = [f"scheduler_{i}" for i in range(len(schedulers))]
        h.watchdog = self.watchdog([*schedulers, *detok], labels + list(names))
        h.watchdog.start()
        tm._subprocess_watchdog = h.watchdog
        tm.server_status = self.up
        self.publish(tm, template, info)

    def warm_restart(
        self,
        *,
        tree_digest,
        forward_digest,
        reload_weights,
        invalidate_graph_archive,
        deadline=None,
        ready=None,
        check_alive=None,
    ):
        h = self.group
        refresh = h.weight_cache_enabled and (
            reload_weights or not h.weight_cache_available
        )
        if refresh and self.refresh is None:
            exc = RuntimeError(EXTERNAL_REFRESH)
            exc.preflight_only = True
            raise exc
        self.guard(True)
        spawned = False
        try:
            killed = self.stop()
            h.generation += 1
            envs.SGLANG_LIVE_UPDATE_GEN.set(h.generation)
            if refresh:
                h.weight_cache_available = False
                h.weight_cache_generation += 1
            envs.SGLANG_LIVE_UPDATE_WEIGHT_GEN.set(
                f"daemon:{h.weight_cache_generation}"
                if self.refresh is not None
                else ""
            )
            if refresh:
                self.refresh()
                h.weight_cache_available = True
            spawned = True
            self._spawn(deadline, check_alive)
            if ready:
                ready()
        except BaseException as exc:
            # Invalidate writable shared weights BEFORE fallible cleanup (stop/reap)
            # so any failed post-spawn candidate — reused or freshly refreshed — can
            # never leave a contaminated generation reusable.
            if h.weight_cache_enabled and spawned and not self.read_only_weights:
                h.weight_cache_available = False
                if isinstance(exc, Exception):
                    exc.corrupt = True
            try:
                self.stop()
            except Exception as stop_exc:
                if h.weight_cache_enabled and spawned and not self.read_only_weights:
                    stop_exc.corrupt = True
                raise
            raise
        finally:
            self.guard(False)
        return {
            "generation": h.generation,
            "tree_digest": tree_digest,
            "forward_digest": forward_digest,
            "reused_weight_cache": h.weight_cache_enabled and not refresh,
            "weight_cache_generation": h.weight_cache_generation,
            "killed_pids": killed,
        }
