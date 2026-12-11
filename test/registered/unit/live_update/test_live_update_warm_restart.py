from __future__ import annotations

import signal
from types import SimpleNamespace

from sglang.srt.live_update.warm_restart import (
    WarmRestartCoordinator,
    WarmRestartHandles,
    WeightCacheGenerationTracker,
)


def test_warm_restart_simultaneous_sigkill_watchdog_and_wc_digest_guard() -> None:
    events: list[tuple[str, object]] = []

    class FakeWatchdog:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def start(self) -> None:
            events.append(("wd_start", self.tag))

        def stop(self) -> None:
            events.append(("wd_stop", self.tag))

    old_sched_res = SimpleNamespace(
        all_child_pids=[1001, 1002, 1003],
        scheduler_procs=[SimpleNamespace(pid=1001), SimpleNamespace(pid=1002)],
    )
    handles = WarmRestartHandles(
        server_args=SimpleNamespace(tp_size=2),
        init_tokenizer_manager_fn=lambda sargs, pargs: (
            SimpleNamespace(server_status="Starting", max_req_input_len=0),
            SimpleNamespace(),
        ),
        run_scheduler_process_fn=lambda *a: None,
        run_detokenizer_process_fn=lambda *a: None,
        scheduler_result=old_sched_res,
        watchdog=FakeWatchdog("gen0"),
        weight_tracker=WeightCacheGenerationTracker(active_weight_digest="wdig_v1"),
    )

    def _kill(pid: int, sig: int) -> None:
        events.append(("kill", (pid, sig)))

    def _reap(pid: int) -> None:
        events.append(("reap", pid))

    new_sched_res = SimpleNamespace(
        all_child_pids=[2001, 2002],
        scheduler_procs=[SimpleNamespace(pid=2001), SimpleNamespace(pid=2002)],
        scheduler_infos=[{"max_req_input_len": 32768}],
        wait_for_ready=lambda: events.append(("wait_ready", True)),
    )
    installed_state: list[object] = []

    coord = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda sargs: SimpleNamespace(nccl_port=29500),
        launch_schedulers_fn=lambda s, p, fn: (
            new_sched_res,
            [SimpleNamespace(pid=2001), SimpleNamespace(pid=2002)],
        ),
        launch_detokenizers_fn=lambda **kw: (
            [SimpleNamespace(pid=2003)],
            ["detokenizer"],
        ),
        watchdog_factory=lambda procs, names: FakeWatchdog("gen1"),
        set_global_state_fn=lambda tm, tpl, info: installed_state.append((tm, info)),
        server_up_status="Up",
        kill_fn=_kill,
        reap_fn=_reap,
    )

    # 1. Warm restart with unchanged weight_digest -> reuses WeightCacheDaemon!
    r1 = coord.warm_restart(
        tree_digest="tdig_v2",
        weight_digest="wdig_v1",
        forward_digest="fdig_v2",
        reload_weights=False,
        invalidate_graph_archive=True,
    )
    assert r1["reused_weight_cache"] is True
    assert r1["weight_cache_generation"] == 0
    # Verify watchdog stopped BEFORE any kill, and ALL SIGKILLs issued BEFORE any reap!
    assert events[0] == ("wd_stop", "gen0")
    kill_indices = [i for i, (k, _) in enumerate(events) if k == "kill"]
    reap_indices = [i for i, (k, _) in enumerate(events) if k == "reap"]
    assert max(kill_indices) < min(reap_indices)
    assert [events[i][1] for i in kill_indices] == [
        (1001, signal.SIGKILL),
        (1002, signal.SIGKILL),
        (1003, signal.SIGKILL),
    ]
    tm_installed, _ = installed_state[-1]
    assert tm_installed.server_status == "Up"
    assert tm_installed.max_req_input_len == 32768

    # 2. Warm restart with changed weight_digest -> bumps WeightCache generation!
    r2 = coord.warm_restart(
        tree_digest="tdig_v3",
        weight_digest="wdig_v2",
        forward_digest="fdig_v3",
        reload_weights=True,
        invalidate_graph_archive=True,
    )
    assert r2["reused_weight_cache"] is False
    assert r2["weight_cache_generation"] == 1
    assert coord.generation == 2
