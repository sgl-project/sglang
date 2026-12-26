"""Replace the TP group and detokenizer while the tokenizer and HTTP listeners survive."""

from __future__ import annotations

import os
import signal
from dataclasses import dataclass, field, replace

from sglang.srt.environ import envs


@dataclass
class WeightCacheGenerationTracker:
    active_weight_digest: str = ""
    generation: int = 0
    available: bool = True
    enabled: bool | None = None

    def __post_init__(self):
        if self.enabled is None:
            self.enabled = bool(self.active_weight_digest)

    def decide_reuse(self, *, candidate_weight_digest, reload_weights):
        if not self.enabled:
            return False, 0
        reuse = (
            self.available
            and not reload_weights
            and candidate_weight_digest == self.active_weight_digest
        )
        if not reuse:
            self.generation += 1
            self.active_weight_digest = candidate_weight_digest
            self.available = True
        return reuse, self.generation


@dataclass
class WarmRestartHandles:
    server_args: object
    init_tokenizer_manager_fn: object
    run_scheduler_process_fn: object
    run_detokenizer_process_fn: object
    scheduler_result: object
    watchdog: object = None
    generation: int = 0
    weight_tracker: WeightCacheGenerationTracker = field(
        default_factory=WeightCacheGenerationTracker
    )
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
        weight_digest,
        forward_digest,
        reload_weights,
        invalidate_graph_archive,
        deadline=None,
        ready=None,
        check_alive=None,
    ):
        h = self.group
        tracker = replace(h.weight_tracker)
        reuse, gen = tracker.decide_reuse(
            candidate_weight_digest=weight_digest, reload_weights=reload_weights
        )
        if tracker.enabled and not reuse and not self.refresh:
            exc = RuntimeError("No WeightCacheDaemon refresh callback")
            exc.preflight_only = True
            raise exc
        self.guard(True)
        try:
            killed = self.stop()
            h.generation += 1
            envs.SGLANG_LIVE_UPDATE_GEN.set(h.generation)
            envs.SGLANG_LIVE_UPDATE_WEIGHT_GEN.set(
                f"daemon:{gen}" if tracker.enabled else ""
            )
            if tracker.enabled and not reuse:
                h.weight_tracker.available = False
                self.refresh(weight_digest, gen)
                h.weight_tracker = tracker
            self._spawn(deadline, check_alive)
            if ready:
                ready()
        except BaseException:
            self.stop()
            raise
        finally:
            self.guard(False)
        return {
            "generation": h.generation,
            "tree_digest": tree_digest,
            "weight_digest": weight_digest,
            "forward_digest": forward_digest,
            "reused_weight_cache": reuse,
            "weight_cache_generation": gen,
            "killed_pids": killed,
        }
