"""Exercise the ordinary Python call path with the development package installed."""

import runpy
from pathlib import Path

import pytest
from sglang_live_update import recorder
from sglang_live_update.plan import plan
from sglang_live_update.source_tree import SourceTree

from sglang.srt.environ import envs
from sglang.srt.live_update.lifecycle import RUNNER, Level, ProcessRole, Stage
from sglang.srt.live_update.plan import FileChange

HELPER = "srt/layers/long_context.py"
SOURCE = "def attention(x): return x + 1\n"
MODEL = """
class ModelRunner:
    def forward(self, x):
        return self.long_context(x) if x > 8192 else x

    def long_context(self, x):
        from ..layers.long_context import attention as long_attention
        return long_attention(x)
"""


@pytest.fixture
def warm_engine(tmp_path, monkeypatch):
    tree = SourceTree(str(tmp_path))
    tree.write({RUNNER: MODEL, HELPER: SOURCE})
    monkeypatch.setattr(recorder, "_STATE", None)
    with envs.SGLANG_LIVE_UPDATE_PKG_ROOT.override(str(tmp_path)):
        recorder.arm("")
        try:
            recorder.bind_process(ProcessRole.RANK)
            runpy.run_path(str(tmp_path / HELPER))
            model = runpy.run_path(str(tmp_path / RUNNER))["ModelRunner"]()
            for stage in recorder._REQUIRED_BY_ROLE[ProcessRole.RANK]:
                with recorder.capture_scope(stage):
                    pass
            assert model.forward(42) == 42
            assert recorder.finish_warmup()
            yield tree, model
        finally:
            recorder.disarm()


def test_warmup_tracks_forward_without_wrapping_it(warm_engine):
    _, model = warm_engine
    record = recorder.snapshot()
    key = f"{RUNNER}::ModelRunner.forward"
    assert set(record.functions[key]) == {Stage.FWD}
    assert f"{HELPER}::attention" not in record.functions
    assert recorder._STATE.tool_id is None
    assert model.forward.__func__.__code__.co_filename.endswith(RUNNER)


def test_unexecuted_helper_inherits_forward_and_weight_dependencies(warm_engine):
    tree, _ = warm_engine
    evidence = recorder.snapshot()
    change = FileChange(path=HELPER, old=SOURCE, new=SOURCE.replace("+ 1", "+ 2"))

    def classify():
        return plan(
            [change],
            [evidence],
            tree,
            infer_dormant=True,
            allow_live_runtime=True,
            backend_certified=True,
        )

    result = classify()
    assert result.level == Level.MODEL_FORWARD and result.rebuild_graphs
    assert result.functions[0].inferred_stages == (Stage.FWD,)

    loader = """
    def finalize_startup_weight_load(self):
        from ..layers.long_context import attention
        return attention(1)
"""
    tree.write({RUNNER: MODEL + loader})
    assert classify().level == Level.WARM_RESTART


def test_repeated_graph_calls_do_not_hide_nested_resource_use(warm_engine):
    tree, _ = warm_engine
    fn = runpy.run_path(str(Path(tree.root) / HELPER))["attention"]
    with recorder.capture_scope(Stage.GRAPHS):
        assert fn(1) == 2
        assert fn(2) == 3
        with recorder.capture_scope(Stage.BACKENDS):
            assert fn(3) == 4
    stages = recorder.snapshot().functions[HELPER + "::attention"]
    assert {Stage.GRAPHS, Stage.BACKENDS} <= stages.keys()
    assert recorder._STATE.tool_id is None


def test_explicit_graph_observation_with_a_pending_local_probe(warm_engine):
    tree, _ = warm_engine
    fn = runpy.run_path(str(Path(tree.root) / HELPER))["attention"]
    code = fn.__code__
    journal = recorder.watch_edits([(code, code)])
    assert recorder._STATE.tool_id is not None
    with recorder.capture_scope(Stage.GRAPHS):
        assert fn(41) == 42
    assert recorder._STATE.tool_id is None
    assert Stage.GRAPHS in recorder.snapshot().functions[HELPER + "::attention"]
    recorder.watch_edits(journal, restore=True)
    assert HELPER + "::attention" not in recorder.snapshot().functions
