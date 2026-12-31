"""Real CPython sys.monitoring stage-recording tests for Lean Live Update."""

import inspect
import sys

import pytest
from sglang_live_update import recorder
from sglang_live_update.capabilities import build_capabilities
from sglang_live_update.plan import FileChange, Level, plan
from sglang_live_update.recorder import ProcessRole, Stage, capture_scope

PATH = "srt/layers/test_layer.py"
SOURCE = """
def step(x): return x + 1
def graph_fn(): return step(1)
def load_fn(): return graph_fn()
def inspected(): return 42
"""


@pytest.fixture
def armed(tmp_path, monkeypatch):
    if not hasattr(sys, "monitoring"):
        pytest.skip("sys.monitoring needs Python 3.12")
    monkeypatch.setattr(recorder, "_STATE", None)
    monkeypatch.setenv("SGLANG_LIVE_UPDATE_PKG_ROOT", str(tmp_path))
    recorder.arm(str(tmp_path / "records"))
    try:
        target = tmp_path / PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(SOURCE)
        env = {}
        exec(compile(SOURCE, str(target), "exec"), env)  # noqa: S102 - fixed fixture
        yield env
    finally:
        recorder.disarm()
        assert recorder._STATE.tool_id is None


def test_stage_scopes_capture_transitions_and_disarm_after_warmup(armed, tmp_path):
    recorder.bind_process(ProcessRole.RANK)
    with capture_scope(Stage.WEIGHTS):
        assert armed["load_fn"]() == 2
    for stage in (
        Stage.LOAD_OTHER,
        Stage.POOLS,
        Stage.BACKENDS,
        Stage.GRAPHS,
        Stage.SCHED_INIT,
        Stage.POST_CAPTURE,
    ):
        with capture_scope(stage):
            if stage is Stage.GRAPHS:
                assert armed["graph_fn"]() == 2
    assert recorder.finish_warmup()
    assert recorder._STATE.tool_id is None
    rec = recorder.snapshot()
    assert rec.coverage_complete and not rec.coverage_gap
    assert Stage.WEIGHTS in rec.functions[PATH + "::load_fn"]
    assert Stage.GRAPHS in rec.functions[PATH + "::graph_fn"]
    assert {Stage.WEIGHTS, Stage.GRAPHS} <= set(rec.functions[PATH + "::step"])
    assert recorder.load_records([tmp_path / "records"]) == [rec]
    change = FileChange(path=PATH, old=SOURCE, new=SOURCE.replace("x + 1", "x + 2"))
    update = plan([change], [rec], backend_certified=True, allow_live_runtime=True)
    assert update.level == Level.WARM_RESTART and not update.reload_weights
    assert not update.functions[0].swappable and not update.live_eligible


def test_inspecting_a_signature_is_not_runtime_evidence(armed):
    recorder.bind_process(ProcessRole.HTTP)
    assert not inspect.signature(armed["inspected"]).parameters
    with capture_scope(Stage.SERVE):
        assert armed["step"](1) == 2
    assert recorder.finish_warmup()
    rec = recorder.snapshot()
    assert PATH + "::inspected" not in rec.pinned
    rank = recorder.StageRecord(
        role=ProcessRole.RANK, pid=999, coverage_complete=True, loaded_files=(PATH,)
    )
    caps = build_capabilities([rec, rank], allow_live_runtime=True)
    assert caps.ready
    assert PATH + "::inspected" not in caps.live_entries
    assert PATH + "::step" in caps.live_entries


@pytest.mark.parametrize("pool", [False, True])
def test_nested_graph_build_keeps_weight_owner(armed, pool):
    from concurrent.futures import ThreadPoolExecutor

    def build():
        with capture_scope(Stage.GRAPHS):
            return armed["step"](1)

    recorder.bind_process(ProcessRole.WEIGHT_DAEMON)
    with ThreadPoolExecutor(1) as executor:
        executor.submit(lambda: None).result()
        with capture_scope(Stage.WEIGHTS):
            assert (executor.submit(build).result(timeout=5) if pool else build()) == 2
    assert recorder.finish_warmup()
    rec = recorder.snapshot()
    assert set(rec.functions[PATH + "::step"]) == {Stage.WEIGHTS, Stage.GRAPHS}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


def test_only_unobserved_edits_are_watched_until_first_use(armed):
    recorder.bind_process(ProcessRole.HTTP)
    assert recorder.finish_warmup()
    code = armed["step"].__code__
    saved = recorder.watch_edits([(code, code)])
    tool = recorder._STATE.tool_id
    assert sys.monitoring.get_events(tool) == 0
    assert sys.monitoring.get_local_events(tool, code) == sys.monitoring.events.PY_START
    assert armed["step"](1) == 2
    assert recorder._STATE.tool_id is None
    assert recorder.snapshot().functions[PATH + "::step"] == {Stage.SERVE: ()}
    assert not recorder.watch_edits([(code, code)])
    recorder.watch_edits(saved, restore=True)
    assert PATH + "::step" not in recorder.snapshot().functions
