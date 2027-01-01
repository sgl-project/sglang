"""Exercise real CPython monitoring and the engine's decorator registry."""

import subprocess
import sys
from pathlib import Path

import pytest
from sglang_live_update import monitor
from sglang_live_update.records import has_complete_coverage, load_records

import sglang
from sglang.srt.live_update import lifecycle
from sglang.srt.live_update.lifecycle import ProcessRole, Stage

PATH = "srt/models/monitor_fixture.py"
SOURCE = """
from sglang.srt.live_update.lifecycle import Stage, mark_stage

def step(x):
    return x + 1

@mark_stage(Stage.FWD)
def run_model(x):
    return step(x)

@mark_stage(Stage.GRAPHS)
def capture():
    return run_model(1)

@mark_stage(Stage.WEIGHTS)
def load(fail=False):
    if fail:
        raise ValueError("load failed")
    return step(2)

@mark_stage(Stage.SERVE)
def serve(callback):
    return callback()

@mark_stage(Stage.SCHED_INIT)
def run_loop(callback):
    return serve(callback)

@mark_stage(Stage.SCHED_INIT)
def start():
    load()
    return capture()
"""


def test_monitor_import_is_light():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from sglang_live_update import monitor; "
                "assert 'sglang' not in sys.modules and monitor.snapshot() is None"
            ),
        ],
        check=True,
    )


@pytest.fixture
def armed(tmp_path, monkeypatch):
    if sys.version_info < (3, 12):
        pytest.skip("sys.monitoring needs Python 3.12")
    markers = lifecycle.STAGE_MARKERS.copy()
    monkeypatch.setattr(monitor, "_STATE", None)
    monitor.arm(str(tmp_path), base_digest="d0", capability_epoch="epoch-1")
    try:
        env = {}
        filename = str(Path(sglang.__file__).parent / PATH)
        exec(compile(SOURCE, filename, "exec"), env)  # noqa: S102 - fixed fixture
        yield env
    finally:
        lifecycle.STAGE_MARKERS.clear()
        lifecycle.STAGE_MARKERS.update(markers)
        monitor.disarm()


def test_rank_startup_and_recapture(armed, tmp_path):
    monitor.bind_process(ProcessRole.RANK, rank=0)
    assert armed["start"]() == 2
    assert armed["run_model"](3) == 4
    for stage in (Stage.POST_CAPTURE, Stage.LOAD_OTHER, Stage.POOLS, Stage.BACKENDS):
        with monitor.capture_scope(stage):
            assert monitor.coverage_lost()
    assert not monitor.snapshot().coverage_complete
    record = monitor.serving_snapshot()
    assert has_complete_coverage(record, base_digest="d0", capability_epoch="epoch-1")
    assert not has_complete_coverage(
        record, base_digest="d1", capability_epoch="epoch-1"
    )
    assert not has_complete_coverage(
        record, base_digest="d0", capability_epoch="epoch-2"
    )
    assert load_records([tmp_path]) == [record]
    assert set(record.functions[PATH + "::run_model"]) == {Stage.GRAPHS, Stage.FWD}
    assert set(record.functions[PATH + "::step"]) == {
        Stage.WEIGHTS,
        Stage.GRAPHS,
        Stage.FWD,
    }
    assert PATH in record.loaded_files
    armed["step"](1)
    assert monitor.snapshot() == record
    with monitor.capture_scope(), monitor.capture_scope(Stage.BACKENDS):
        armed["run_model"](1)
    updated = monitor.snapshot()
    assert set(updated.functions[PATH + "::run_model"]) == {
        Stage.BACKENDS,
        Stage.GRAPHS,
        Stage.FWD,
    }
    assert updated.resource_epoch > record.resource_epoch
    assert load_records([tmp_path]) == [updated]
    assert not monitor.coverage_lost()


def test_unwind_restores_parent_and_keeps_gap(armed):
    monitor.bind_process(ProcessRole.RANK)
    with monitor.capture_scope(Stage.POOLS):
        with pytest.raises(ValueError, match="load failed"):
            armed["load"](True)
        armed["step"](1)
    assert not monitor.finish_warmup()
    record = monitor.snapshot()
    assert record.monitoring_gap and Stage.WEIGHTS in record.missing
    assert record.functions[PATH + "::step"] == {Stage.POOLS: ()}


def test_local_watch_uses_registered_forward_and_can_be_undone(armed):
    monitor.bind_process(ProcessRole.HTTP)
    assert monitor.finish_warmup()
    code = armed["step"].__code__
    saved = monitor.watch_edits([(code, code)])
    assert armed["run_model"](1) == 2
    assert monitor.snapshot().functions[PATH + "::step"] == {Stage.FWD: ()}
    monitor.watch_edits(saved, restore=True)
    assert PATH + "::step" not in monitor.snapshot().functions


def test_recapture_uses_new_marker_code_and_releases_probes(armed, tmp_path):
    monitor.bind_process(ProcessRole.HTTP)
    assert monitor.finish_warmup()
    capture = armed["capture"]
    capture.__code__ = capture.__code__.replace()
    with monitor.capture_scope(Stage.BACKENDS):
        assert capture() == 2
    assert set(monitor.snapshot().functions[PATH + "::step"]) == {
        Stage.BACKENDS,
        Stage.GRAPHS,
    }
    monitor.disarm()
    assert load_records([tmp_path])[0].monitoring_gap
    monitor.arm("")
    monitor.bind_process(ProcessRole.HTTP)
    assert armed["run_model"](3) == 4
    assert monitor.serving_snapshot().functions[PATH + "::step"] == {Stage.FWD: ()}


def test_executor_capture_keeps_enclosing_resource(armed):
    from concurrent.futures import ThreadPoolExecutor

    monitor.bind_process(ProcessRole.WEIGHT_DAEMON)
    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        monitor.capture_scope(Stage.WEIGHTS),
    ):
        assert executor.submit(armed["capture"]).result(timeout=5) == 2
    assert monitor.finish_warmup()
    assert set(monitor.snapshot().functions[PATH + "::step"]) == {
        Stage.WEIGHTS,
        Stage.GRAPHS,
    }


def test_warmup_seals_inside_persistent_dispatch(armed):
    monitor.bind_process(ProcessRole.RANK)
    armed["start"]()
    for stage in (Stage.POST_CAPTURE, Stage.LOAD_OTHER, Stage.POOLS, Stage.BACKENDS):
        with monitor.capture_scope(stage):
            pass
    record = armed["run_loop"](monitor.serving_snapshot)
    assert has_complete_coverage(record, base_digest="d0", capability_epoch="epoch-1")
    assert set(record.functions[PATH + "::run_loop"]) == {Stage.SCHED_INIT}
    assert set(record.functions[PATH + "::serve"]) == {Stage.SERVE}
    assert not monitor.coverage_lost()
