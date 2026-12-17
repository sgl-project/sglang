from __future__ import annotations

import signal
from types import SimpleNamespace

import pytest

from sglang.srt.live_update.warm_restart import (
    WarmRestartCoordinator,
    WarmRestartHandles,
    WeightCacheGenerationTracker,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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
            SimpleNamespace(server_status="Starting", max_req_len=0, max_req_input_len=0),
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
        scheduler_infos=[{"max_req_len": 32774, "max_req_input_len": 32768}],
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
    assert tm_installed.max_req_len == 32774
    assert tm_installed.max_req_input_len == 32768

    # 2. Fail fast BEFORE stopping watchdog or killing workers if daemon refresh lacks callback!
    ev_len_before = len(events)
    try:
        coord.warm_restart(
            tree_digest="tdig_v3",
            weight_digest="wdig_v2",
            forward_digest="fdig_v3",
            reload_weights=True,
            invalidate_graph_archive=True,
        )
        raise AssertionError("Expected RuntimeError when refresh_weight_daemon_fn is missing")
    except RuntimeError as exc:
        assert "refresh_weight_daemon_fn" in str(exc)
    assert len(events) == ev_len_before
    assert handles.weight_tracker.active_weight_digest == "wdig_v1"
    assert handles.weight_tracker.generation == 0

    # 3. With refresh callback wired, changed weight_digest refreshes and bumps WeightCache generation!
    new_sched_res.scheduler_infos = [{"max_req_len": 16390, "max_req_input_len": 16384}]
    refreshed: list[tuple[str, int]] = []
    coord._refresh_weight_daemon_fn = lambda wd, wg: refreshed.append((wd, wg))
    r2 = coord.warm_restart(
        tree_digest="tdig_v3",
        weight_digest="wdig_v2",
        forward_digest="fdig_v3",
        reload_weights=True,
        invalidate_graph_archive=True,
    )
    assert r2["reused_weight_cache"] is False
    assert r2["weight_cache_generation"] == 1
    assert refreshed == [("wdig_v2", 1)]
    assert coord.generation == 2
    tm_installed2, _ = installed_state[-1]
    assert tm_installed2.max_req_len == 16390
    assert tm_installed2.max_req_input_len == 16384


def test_warm_restart_propagates_confirmed_reap_failure() -> None:
    """If reap_fn reports an old worker still alive, warm_restart must abort instead of reusing IPC endpoints."""
    old_sched_res = SimpleNamespace(
        all_child_pids=[3001],
        scheduler_procs=[SimpleNamespace(pid=3001)],
    )
    handles = WarmRestartHandles(
        server_args=SimpleNamespace(tp_size=1),
        init_tokenizer_manager_fn=lambda s, p: (SimpleNamespace(), SimpleNamespace()),
        run_scheduler_process_fn=lambda *a: None,
        run_detokenizer_process_fn=lambda *a: None,
        scheduler_result=old_sched_res,
        watchdog=SimpleNamespace(start=lambda: None, stop=lambda: None),
        weight_tracker=WeightCacheGenerationTracker(active_weight_digest=""),
    )
    launched = []

    def _fail_reap(pid: int) -> None:
        raise RuntimeError(f"Old worker pid={pid} remained alive after teardown")

    coord = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda s: SimpleNamespace(),
        launch_schedulers_fn=lambda *a: launched.append(a),
        launch_detokenizers_fn=lambda **kw: ([], []),
        watchdog_factory=lambda p, n: SimpleNamespace(start=lambda: None, stop=lambda: None),
        set_global_state_fn=lambda *a: None,
        server_up_status="Up",
        kill_fn=lambda pid, sig: None,
        reap_fn=_fail_reap,
    )
    with pytest.raises(RuntimeError, match="remained alive"):
        coord.warm_restart(
            tree_digest="t1",
            weight_digest="w1",
            forward_digest="f1",
            reload_weights=False,
            invalidate_graph_archive=True,
        )
    assert not launched


def test_warm_restart_daemon_refresh_failure_forces_rebuild_on_recovery() -> None:
    """After a mid-refresh daemon failure, recovery onto the old digest must rebuild the daemon."""
    teardown_states: list[bool] = []
    refresh_calls: list[tuple[str, int, bool]] = []
    fail_first = [True]

    def _refresh(digest: str, gen: int) -> None:
        refresh_calls.append((digest, gen, bool(teardown_states and teardown_states[-1])))
        if fail_first[0]:
            fail_first[0] = False
            raise RuntimeError("new daemon failed to start")

    old_sched_res = SimpleNamespace(
        all_child_pids=[4001],
        scheduler_procs=[SimpleNamespace(pid=4001)],
    )
    handles = WarmRestartHandles(
        server_args=SimpleNamespace(tp_size=1),
        init_tokenizer_manager_fn=lambda s, p: (
            SimpleNamespace(server_status="Starting", max_req_len=0, max_req_input_len=0),
            SimpleNamespace(),
        ),
        run_scheduler_process_fn=lambda *a: None,
        run_detokenizer_process_fn=lambda *a: None,
        scheduler_result=old_sched_res,
        watchdog=SimpleNamespace(start=lambda: None, stop=lambda: None),
        weight_tracker=WeightCacheGenerationTracker(active_weight_digest="wdig_A"),
    )
    new_sched_res = SimpleNamespace(
        all_child_pids=[4002],
        scheduler_procs=[SimpleNamespace(pid=4002)],
        scheduler_infos=[{"max_req_len": 1024, "max_req_input_len": 1024}],
        wait_for_ready=lambda deadline=None: None,
    )
    coord = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda s: SimpleNamespace(),
        launch_schedulers_fn=lambda s, p, fn: (new_sched_res, new_sched_res.scheduler_procs),
        launch_detokenizers_fn=lambda **kw: ([], []),
        watchdog_factory=lambda p, n: SimpleNamespace(start=lambda: None, stop=lambda: None),
        set_global_state_fn=lambda *a: None,
        server_up_status="Up",
        refresh_weight_daemon_fn=_refresh,
        kill_fn=lambda pid, sig: None,
        reap_fn=lambda pid: None,
        on_teardown_state_fn=teardown_states.append,
    )

    with pytest.raises(RuntimeError, match="new daemon failed"):
        coord.warm_restart(
            tree_digest="tB",
            weight_digest="wdig_B",
            forward_digest="fB",
            reload_weights=False,
            invalidate_graph_archive=True,
        )
    assert handles.weight_tracker.available is False
    # Teardown guard was already cleared before refresh() ran.
    assert refresh_calls == [("wdig_B", 1, False)]

    # Recovery onto old digest A with reload_weights=False must NOT reuse dead daemon.
    res = coord.warm_restart(
        tree_digest="tA",
        weight_digest="wdig_A",
        forward_digest="fA",
        reload_weights=False,
        invalidate_graph_archive=True,
    )
    assert res["reused_weight_cache"] is False
    assert handles.weight_tracker.available is True
    assert handles.weight_tracker.active_weight_digest == "wdig_A"
    assert len(refresh_calls) == 2 and refresh_calls[1][0] == "wdig_A"


def test_warm_restart_wait_for_ready_timeout_terminates_candidates() -> None:
    killed: list[int] = []
    seen_deadlines: list[object] = []

    def _timeout_ready(deadline=None):
        seen_deadlines.append(deadline)
        raise TimeoutError("scheduler hung")

    old_sched_res = SimpleNamespace(
        all_child_pids=[5001],
        scheduler_procs=[SimpleNamespace(pid=5001)],
    )
    cand_sched_res = SimpleNamespace(
        all_child_pids=[6001],
        scheduler_procs=[SimpleNamespace(pid=6001)],
        scheduler_infos=[],
        wait_for_ready=_timeout_ready,
    )
    handles = WarmRestartHandles(
        server_args=SimpleNamespace(tp_size=1),
        init_tokenizer_manager_fn=lambda s, p: (SimpleNamespace(), SimpleNamespace()),
        run_scheduler_process_fn=lambda *a: None,
        run_detokenizer_process_fn=lambda *a: None,
        scheduler_result=old_sched_res,
        watchdog=SimpleNamespace(start=lambda: None, stop=lambda: None),
        weight_tracker=WeightCacheGenerationTracker(active_weight_digest=""),
    )
    coord = WarmRestartCoordinator(
        handles,
        port_args_factory=lambda s: SimpleNamespace(),
        launch_schedulers_fn=lambda s, p, fn: (cand_sched_res, cand_sched_res.scheduler_procs),
        launch_detokenizers_fn=lambda **kw: ([SimpleNamespace(pid=6002)], ["detok"]),
        watchdog_factory=lambda p, n: SimpleNamespace(start=lambda: None, stop=lambda: None),
        set_global_state_fn=lambda *a: None,
        server_up_status="Up",
        kill_fn=lambda pid, sig: killed.append(pid),
        reap_fn=lambda pid: None,
    )
    with pytest.raises(TimeoutError, match="scheduler hung"):
        coord.warm_restart(
            tree_digest="t1",
            weight_digest="w1",
            forward_digest="f1",
            reload_weights=False,
            invalidate_graph_archive=True,
            deadline=1234.5,
        )
    assert seen_deadlines == [1234.5]
    assert 6001 in killed and 6002 in killed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
