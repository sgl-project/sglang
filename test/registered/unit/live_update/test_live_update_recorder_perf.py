"""Stage coverage for live update's repeated PY_START fast paths."""

from __future__ import annotations

import sys
import threading
import types

import pytest
from sglang.srt.live_update import recorder, swap
from sglang.srt.live_update.plan import FileChange, Level, plan
from sglang.srt.live_update.recorder import ProcessRole, Stage, capture_scope
from sglang.srt.live_update.source_tree import SourceTree
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

pytestmark = pytest.mark.skipif(
    not hasattr(sys, "monitoring"), reason="requires sys.monitoring"
)


@pytest.fixture
def rank(tmp_path, monkeypatch):
    state = recorder._RecorderState("", str(tmp_path))
    state.role = ProcessRole.RANK
    state.general_armed = True
    # This fixture starts immediately after a successful server warmup.
    state.coverage_complete = True
    state.stages_opened.update((*recorder._EXPECTED_RANK_STAGES, Stage.SERVE))
    state.tls.stack = [Stage.SCHED_INIT, Stage.SERVE]
    state.serving_started = True
    monkeypatch.setattr(recorder, "_STATE", state)
    recorder._install_monitoring(state)
    try:
        yield state
    finally:
        recorder.disarm()


def _module(tmp_path, rel, source):
    mod = types.ModuleType("sglang." + rel[:-3].replace("/", "."))
    mod.__file__ = str(tmp_path / rel)
    exec(compile(source, mod.__file__, "exec", dont_inherit=True), vars(mod))  # noqa: S102 - fixed test code
    return mod


def test_capture_dedup_rearms_for_new_code_nested_scopes_and_errors(
    tmp_path, rank, monkeypatch
):
    rel = "srt/layers/toy.py"
    src = "def helper(): return 1\n"
    mod = _module(tmp_path, rel, src)
    seen = []
    record = recorder._record_symbol_stage

    def count(state, key, stack, cap):
        if key == rel + "::helper":
            seen.append(state.current_stage(stack, cap))
        return record(state, key, stack, cap)

    monkeypatch.setattr(recorder, "_record_symbol_stage", count)
    with pytest.raises(ValueError, match="rollback"), capture_scope(Stage.GRAPHS):
        for _ in range(100):
            mod.helper()
        with capture_scope(Stage.BACKENDS):
            mod.helper()
            mod.helper()
        mod.helper()
        swap.apply(module=mod, old_src=src, new_src=src.replace("1", "2"))
        assert mod.helper() == 2
        raise ValueError("rollback")
    assert rank.active_captures == 0
    with capture_scope(Stage.GRAPHS):
        mod.helper()
    mod.helper()
    assert seen == [
        Stage.GRAPHS,
        Stage.BACKENDS,
        Stage.GRAPHS,
        Stage.GRAPHS,
        Stage.SERVE,
    ]
    assert not rank.monitoring_gap


def test_overlapping_capture_and_unrelated_worker(tmp_path, rank):
    rel = "srt/layers/toy.py"
    mod = _module(tmp_path, rel, "def helper(): pass\n")
    start = threading.Event()
    done = threading.Event()

    def other_thread():
        rank.tls.stack = [Stage.SCHED_INIT, Stage.SERVE]
        if start.wait(timeout=5):
            mod.helper()
            with capture_scope(Stage.BACKENDS):
                mod.helper()
            done.set()

    thread = threading.Thread(target=other_thread)
    thread.start()
    try:
        with capture_scope(Stage.GRAPHS):
            mod.helper()
            start.set()
            assert done.wait(timeout=5)
            mod.helper()
    finally:
        start.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert set(rank.functions[rel + "::helper"]) == {
        Stage.GRAPHS,
        Stage.SERVE,
        Stage.BACKENDS,
    }


def test_serve_and_forward_remain_distinct(tmp_path, rank):
    rel = "srt/layers/toy.py"
    mod = _module(tmp_path, rel, "def f(): pass\ndef g(): pass\n")
    runner = _module(
        tmp_path,
        recorder.RUNNER,
        "class ModelRunner:\n    def forward(self, fn): fn()\n",
    ).ModelRunner()
    for _ in range(5):
        mod.f()
        runner.forward(mod.g)
    assert set(rank.functions[rel + "::f"]) == {Stage.SERVE}
    assert set(rank.functions[rel + "::g"]) == {Stage.FWD}
    runner.forward(mod.f)
    mod.g()
    with capture_scope(Stage.GRAPHS):
        mod.f()
        mod.g()
    for fn in ("f", "g"):
        assert set(rank.functions[rel + "::" + fn]) == {
            Stage.SERVE,
            Stage.FWD,
            Stage.GRAPHS,
        }


def test_ten_updates_discover_late_graph_dependency(tmp_path, rank):
    rel = "srt/layers/toy.py"
    file = tmp_path / rel
    file.parent.mkdir(parents=True)
    tree = SourceTree(str(tmp_path))

    def version(i):
        # First four edits only change forward. Version 5 starts using
        # a previously serve-only function, at the very last shape.
        extra = " + (helper(x) if x == 110 else 0)" if i >= 5 else ""
        return (
            f"def helper(x): return x + {max(i - 5, 0)}\n"
            f"def forward(x): return {min(i, 5)}{extra}\n"
        )

    old = version(0)
    file.write_text(old)
    mod = _module(tmp_path, rel, old)
    mod.helper(1)
    with capture_scope(Stage.GRAPHS):
        mod.forward(1)
    for i in range(1, 11):
        new = version(i)
        p = plan(
            changes=[FileChange(path=rel, old=old, new=new)],
            records=[rank.to_record()],
            source_tree=tree,
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert p.level == Level.MODEL_FORWARD and Stage.GRAPHS in p.rerun
        swap.apply(module=mod, old_src=old, new_src=new)
        with capture_scope(Stage.GRAPHS):
            for x in range(1, 111):
                assert mod.forward(x) == (i + 110 if i >= 5 and x == 110 else min(i, 5))
        obs = rank.functions[rel + "::helper"]
        assert (Stage.GRAPHS in obs) == (i >= 5)
        assert Stage.SERVE in obs and not rank.monitoring_gap
        file.write_text(new)
        old = new


def test_finalize_releases_obsolete_code_without_losing_stage_history(tmp_path, rank):
    import gc
    import weakref

    from sglang.srt.live_update.manager import RankUpdater, _RankTx

    rel = "srt/layers/toy.py"
    src = "def hot(): return 1\n"
    mod = _module(tmp_path, rel, src)
    mod.hot()
    with capture_scope(Stage.GRAPHS):
        mod.hot()
    old = weakref.ref(mod.hot.__code__)
    swap.apply(module=mod, old_src=src, new_src=src.replace("1", "2"))
    expected = rank.to_record().functions
    assert old() is not None
    gates = []
    adapter = types.SimpleNamespace(set_live_update_gate=gates.append)
    updater = RankUpdater(rank=0, scheduler=adapter)
    updater._tx = _RankTx("swap")
    updater._tx.state = "rebuilt"
    assert updater._step_finalize("swap").ok
    gc.collect()
    assert old() is None
    assert gates == [False]
    assert rank.to_record().functions == expected
    assert not rank.monitoring_gap
    assert mod.hot() == 2
    assert rank.served
    with capture_scope(Stage.BACKENDS):
        mod.hot()
    assert set(rank.functions[rel + "::hot"]) == {
        Stage.SERVE,
        Stage.GRAPHS,
        Stage.BACKENDS,
    }


def test_swap_helper_moved_by_previous_update(tmp_path):
    rel = "srt/layers/moved.py"
    initial = "def forward(x): return x\ndef helper(x): return x + 1\n"
    moved = initial.replace(" return x\n", "\n    return helper(x)\n")
    changed = moved.replace("x + 1", "x + 2")
    mod = _module(tmp_path, rel, initial)
    old_helper = mod.helper.__code__
    first = swap.apply(module=mod, old_src=initial, new_src=moved)
    assert mod.forward(3) == 4 and mod.helper.__code__ is old_helper
    second = swap.apply(module=mod, old_src=moved, new_src=changed)
    swap.verify(module=mod, expected_src=changed)
    assert mod.forward(3) == 5
    swap.rollback(second)
    swap.verify(module=mod, expected_src=moved)
    assert mod.forward(3) == 4
    swap.rollback(first)
    assert mod.forward(3) == 3


def test_shifted_code_with_stale_contents_still_refused(tmp_path):
    rel = "srt/layers/moved.py"
    initial = "def helper(x): return x + 1\n"
    mod = _module(tmp_path, rel, initial)
    stale = "\n\n" + initial.replace("+ 1", "+ 2")
    with pytest.raises(swap.Refused, match="lineno"):
        swap.apply(module=mod, old_src=stale, new_src=stale.replace("+ 2", "+ 3"))
    assert mod.helper(0) == 1


def test_disable_needs_all_stages_and_must_leave_markers_armed(tmp_path, rank):
    """Prove actual interpreter suppression via PY_START counts, not just the dictionary."""
    rel = "srt/layers/shared.py"
    shared = _module(tmp_path, rel, "def helper(): pass\n").helper
    late = _module(tmp_path, rel, "def late(): pass\n").late
    forward = (
        _module(
            tmp_path,
            recorder.RUNNER,
            "class ModelRunner:\n    def forward(self,fn): fn()\n",
        )
        .ModelRunner()
        .forward
    )
    sched = (
        _module(
            tmp_path,
            recorder.SCHED,
            "class Scheduler:\n    def init_all_cuda_graphs(self,fn): fn()\n",
        )
        .Scheduler()
        .init_all_cuda_graphs
    )
    mon = sys.monitoring
    t = rank.tool_id
    seen = []
    targets = [shared.__code__, forward.__code__, sched.__code__]

    def inspect_event(code, offset):
        result = original(code, offset)
        if any(code is c for c in targets):
            seen.append((code.co_name, result is mon.DISABLE))
        return result

    original = mon.register_callback(t, mon.events.PY_START, inspect_event)
    try:
        for stage in Stage:
            if stage != Stage.GRAPHS:
                with capture_scope(stage):
                    shared()
                    forward(lambda: None)
                    sched(lambda: None)
        assert not any(disabled for _, disabled in seen)
        with capture_scope(Stage.GRAPHS):
            for _ in range(50):
                shared()
                forward(lambda: None)
                sched(lambda: None)
        assert set(rank.functions[rel + "::helper"]) == set(Stage)
        assert seen.count(("helper", True)) == 1
        assert seen.count(("helper", False)) == len(Stage) - 1
        assert seen.count(("forward", False)) == 50 + len(Stage) - 1
        assert seen.count(("init_all_cuda_graphs", False)) == 50 + len(Stage) - 1
        # Marker callbacks must still expose late dependencies.
        forward(late)
        sched(late)
        assert set(rank.functions[rel + "::late"]) == {Stage.FWD, Stage.GRAPHS}
    finally:
        mon.register_callback(t, mon.events.PY_START, original)


def test_shared_first_hit_and_late_branch_in_pool(tmp_path, rank, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    rel = "srt/layers/pool.py"
    mod = _module(tmp_path, rel, "def shared(): pass\ndef late():pass\n")
    actual = recorder._record_symbol_stage
    writes = []

    def count(st, key, stack, cap):
        if key.startswith(rel + "::") and cap is not None:
            writes.append((key, cap))
        return actual(st, key, stack, cap)

    monkeypatch.setattr(recorder, "_record_symbol_stage", count)
    barrier = threading.Barrier(4, timeout=10)

    def fire(i):
        with capture_scope(Stage.GRAPHS):
            barrier.wait()
            for _ in range(500):
                mod.shared()
            if i == 3:
                mod.late()

    with ThreadPoolExecutor(max_workers=4) as pool, capture_scope(Stage.GRAPHS):
        list(pool.map(fire, range(4)))
        with capture_scope(Stage.BACKENDS):
            mod.shared()
        mod.shared()
    assert not rank.capture_seen
    assert writes.count((rel + "::shared", Stage.GRAPHS)) == 1
    assert writes.count((rel + "::shared", Stage.BACKENDS)) == 1
    assert writes.count((rel + "::late", Stage.GRAPHS)) == 1
    with capture_scope(Stage.GRAPHS):
        mod.shared()
    assert writes.count((rel + "::shared", Stage.GRAPHS)) == 2


def test_do_not_hide_outer_stage_on_overlapping_workers(tmp_path, rank):
    rel = "srt/layers/overlap.py"
    mod = _module(tmp_path, rel, "def shared():pass\n")
    gate = threading.Barrier(2, timeout=10)

    def inherited():
        rank.tls.stack = [Stage.WEIGHTS, Stage.CONSTRUCT]
        gate.wait()
        mod.shared()

    worker = threading.Thread(target=inherited)
    worker.start()
    rank.tls.stack = [Stage.BOOT, Stage.CONSTRUCT]
    rank.serving_started = False
    try:
        mod.shared()
        gate.wait()
    finally:
        worker.join(timeout=10)
    assert not worker.is_alive()
    assert set(rank.functions[rel + "::shared"]) == {Stage.CONSTRUCT, Stage.WEIGHTS}


def test_tenth_revision_new_graph_only_dependency(tmp_path, rank):
    rel = "srt/layers/end.py"
    f = tmp_path / rel
    f.parent.mkdir(parents=True)

    def body(n):
        expr = " + last()" if n >= 10 else ""
        return (
            f"def forward(): return {min(n, 10)}{expr}\n"
            f"def last(): return {max(0, n - 10)}\n"
        )

    tree = SourceTree(str(tmp_path))
    src = body(0)
    f.write_text(src)
    mod = _module(tmp_path, rel, src)
    with capture_scope(Stage.GRAPHS):
        mod.forward()
    for i in range(1, 12):
        new = body(i)
        result = plan(
            changes=[FileChange(path=rel, old=src, new=new)],
            records=[rank.to_record()],
            source_tree=tree,
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert result.level == Level.MODEL_FORWARD and Stage.GRAPHS in result.rerun
        swap.apply(module=mod, old_src=src, new_src=new)
        with capture_scope(Stage.GRAPHS):
            assert mod.forward() == i
        assert (rel + "::last" in rank.functions) == (i >= 10)
        recorder.clear_code_lookups()
        f.write_text(new)
        src = new
    assert not rank.monitoring_gap


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
