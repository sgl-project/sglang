# SPDX-License-Identifier: Apache-2.0
"""A planning preview must give the same answers as a real staging directory."""

import functools
import os
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

from sglang.srt.live_update.manager import (
    LiveUpdateManager,
    RankStep,
    RankStepReply,
    RankUpdater,
)
from sglang.srt.live_update.plan import Level, Plan, _get_tree_index
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import (
    InvalidSourcePathError,
    SourceTree,
    StaleTreeError,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _digests(tree):
    return tree.digest(), tree.weight_digest(), tree.forward_digest()


def test_preview_is_equivalent_to_staging_and_candidate_local(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write_bytes(
        {
            "a.py": b"def first(): return 1\n",
            "b.py": b"def other(): return 2\n",
            "call.py": b"from sglang.a import first\n",
            "srt/models/layer.py": b"def compute(): return 1\r\n",
            "kernels/run.py": b'HEADER = "outer.cuh"\n',
            "kernels/outer.cuh": b'#include "initial.h"\n',
            "kernels/blob.co": b"\x00\xff",
        }
    )
    base = _digests(tree)
    for module, name in (("a", "first"), ("b", "other"), ("a", "first")):
        patch = {
            "call.py": f"from sglang.{module} import {name}\n".encode(),
            "srt/models/layer.py": b"def compute(): return 7\r\n",
            "kernels/outer.cuh": f'#include "{module}.h"\n'.encode(),
            "kernels/blob.co": b"",
        }
        view = tree.stage_for_plan(patch, base_digest=base[0])
        index = _get_tree_index(view)
        disk = tree.stage_bytes(patch, base_digest=base[0])
        try:
            assert _digests(view) == _digests(disk)
            assert view.weight_digest() != base[1]
            assert view.forward_digest() != base[2]
            assert index.any_importers[module] == {"call.py"}
            assert index.native_header_importers[module + ".h"] == {"kernels/run.py"}
            fresh = _get_tree_index(disk)
            for key in (
                "module_importers",
                "explicit_symbol_importers",
                "native_header_importers",
                "native_include_edges",
                "file_called_attrs",
                "reexports",
                "loader_files",
            ):
                assert getattr(index, key) == getattr(fresh, key)
        finally:
            disk.discard_staged()
            view.discard_staged()
        assert _digests(tree) == base
        assert not (tree._file_index_cache.keys() & patch.keys())


def test_preview_reuses_only_verified_files(tmp_path, monkeypatch):
    tree = SourceTree(str(tmp_path))
    tree.write({"unchanged.py": "x = 1", "a.py": "x = 2"})
    base = tree.digest()
    unchanged = tmp_path / "unchanged.py"
    stat = unchanged.stat()
    reads = []
    original = Path.read_bytes

    def read(path):
        if path == unchanged:
            reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    for v in (3, 4):
        view = tree.stage_for_plan({"a.py": f"x = {v}".encode()}, base_digest=base)
        assert _get_tree_index(view) is not None
        view.discard_staged()
    assert reads == [unchanged]
    assert unchanged.stat().st_ctime_ns == stat.st_ctime_ns
    unchanged.write_text("x = 9")
    os.utime(unchanged, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(StaleTreeError):
        tree.stage_for_plan({"a.py": b"x = 3"}, base_digest=base)


def test_preview_rejects_drift_during_index_read(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({"a.py": "x = 2", "b.py": "x = 1"})
    view = tree.stage_for_plan({"a.py": b"x = 3"}, base_digest=tree.digest())
    (tmp_path / "b.py").write_text("x = 4")
    with pytest.raises(StaleTreeError):
        _get_tree_index(view)


def test_preview_path_guards_and_structural_changes(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({"a.py": "x = 1"})
    base = tree.digest()
    for patch in ({"a.py": None}, {"nested/b.py": b"x = 3"}):
        stage = tree.stage_for_plan(patch, base_digest=base)
        try:
            assert isinstance(stage, SourceTree)
            assert stage.digest() != base
        finally:
            stage.discard_staged()
    (tmp_path / "link.py").symlink_to("a.py")
    for path in ("link.py", "../a.py", "a.py"):
        with pytest.raises(InvalidSourcePathError):
            tree.stage_for_plan({path: b"x = 3"}, base_digest=base)


def test_quiesce_revalidates_before_any_destructive_step(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({"example.py": "def step(): return 1\n", "unrelated.py": "x = 1"})
    supervisor = Mock()
    rec = StageRecord(
        pid=5,
        role=ProcessRole.RANK,
        coverage_complete=True,
        functions={"example.py::step": {Stage.GRAPHS: ()}},
        loaded_files=("example.py",),
    )
    supervisor.expected_processes.return_value = [(rec.role, 0, 5, 0)]
    supervisor.collect_records.return_value = [rec]
    steps = []

    def step(*, tx_id, step, **kwargs):
        steps.append(step)
        if step == RankStep.QUIESCE:
            (tmp_path / "unrelated.py").write_text("x = 2")
        return [
            RankStepReply(
                rank=0, pid=5, generation=0, tx_id=tx_id, step=step, record=rec
            )
        ]

    supervisor.run_rank_step.side_effect = step
    manager = LiveUpdateManager(
        source_tree=tree, supervisor=supervisor, backend_certified=True
    )
    reply = manager.commit(
        base_digest=tree.digest(), files={"example.py": "def step(): return 2\n"}
    )
    assert not reply.success and "stale base_digest" in reply.message
    assert steps == [RankStep.QUIESCE, RankStep.ABORT]
    supervisor.warm_restart.assert_not_called()
    assert tree.read("example.py") == "def step(): return 1\n"


def test_external_planner_reads_real_files(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({"a.py": "n = 1"})
    supervisor = Mock()
    rec = StageRecord(pid=5, role=ProcessRole.RANK, coverage_complete=True)
    supervisor.expected_processes.return_value = [(rec.role, 0, 5, 0)]
    supervisor.collect_records.return_value = [rec]
    seen = []

    def plan_fn(*, source_tree, **kwargs):
        seen.append((Path(source_tree.root) / "a.py").read_bytes())
        return Plan(level=Level.RUNTIME)

    manager = LiveUpdateManager(
        source_tree=tree, supervisor=supervisor, plan_fn=plan_fn
    )
    assert manager.check(files={"a.py": "n = 2"}).success
    assert seen == [b"n = 2"]
    assert tree.read("a.py") == "n = 1"


def test_rank_updater_pins_lru_dict_cuda_tensors_on_runtime_and_clears_on_graph_teardown():
    class Tensor:
        def __init__(self, tag: str):
            self.is_cuda = True
            self.tag = tag

    ws = Tensor("graph_ws")
    mod_name = "sglang.srt._ut_runtime_pin_mod"
    mod = types.ModuleType(mod_name)

    @functools.cache
    def get_workspace():
        return {"ws": ws}

    mod.get_workspace = get_workspace
    sys.modules[mod_name] = mod

    class FakeSched:
        def is_fully_idle(self):
            return True

        def set_live_update_gate(self, closed):
            pass

        def capture_model_signature(self):
            return b"sig"

        def verify_model_signature(self, sig):
            assert sig == b"sig"

        def invalidate_cuda_graph_archive(self):
            pass

        def release_cuda_graphs(self):
            pass

        def flush_cache(self):
            return True

        def init_all_attention_backends(self):
            pass

        def init_all_cuda_graphs(self):
            pass

    try:
        first_ws = mod.get_workspace()
        ru = RankUpdater(rank=0, scheduler=FakeSched(), snapshot_fn=lambda: None)
        for idx in range(3):
            tid = f"t_rt_{idx}"
            assert ru.handle_step(tx_id=tid, step=RankStep.QUIESCE).ok
            assert ru.handle_step(
                tx_id=tid,
                step=RankStep.SWAP_AND_FLUSH,
                old_files={},
                files={},
                plan=Plan(level=Level.RUNTIME),
            ).ok
            # Repeated RUNTIME swaps keep GPU workspace cache intact with zero reallocation or leak.
            assert mod.get_workspace() is first_ws
            assert ru.handle_step(
                tx_id=tid,
                step=RankStep.REBUILD_AND_VERIFY,
                plan=Plan(level=Level.RUNTIME),
            ).ok
            assert ru.handle_step(tx_id=tid, step=RankStep.FINALIZE).ok

        # A subsequent MODEL_FORWARD teardown releases graphs and clears GPU workspace caches.
        assert ru.handle_step(tx_id="t_fwd", step=RankStep.QUIESCE).ok
        assert ru.handle_step(
            tx_id="t_fwd",
            step=RankStep.SWAP_AND_FLUSH,
            old_files={},
            files={},
            plan=Plan(level=Level.MODEL_FORWARD, rerun=(Stage.GRAPHS,)),
        ).ok
        assert mod.get_workspace() is not first_ws
    finally:
        sys.modules.pop(mod_name, None)


def test_prepare_pure_python_skips_disk_staging_clone(tmp_path, monkeypatch):
    tree = SourceTree(str(tmp_path))
    tree.write({"srt/managers/schedule_policy.py": "def score(x):\n    return x + 1\n"})
    base = tree.digest()
    rec = StageRecord(
        pid=5,
        role=ProcessRole.RANK,
        coverage_complete=True,
        functions={"srt/managers/schedule_policy.py::score": {Stage.SERVE: ()}},
        loaded_files=("srt/managers/schedule_policy.py",),
    )
    supervisor = Mock()
    supervisor.expected_processes.return_value = [(rec.role, 0, 5, 0)]
    supervisor.collect_records.return_value = [rec]

    stage_bytes_calls = 0
    orig_stage_bytes = SourceTree.stage_bytes

    def _counting_stage_bytes(self, *args, **kwargs):
        nonlocal stage_bytes_calls
        stage_bytes_calls += 1
        return orig_stage_bytes(self, *args, **kwargs)

    monkeypatch.setattr(SourceTree, "stage_bytes", _counting_stage_bytes)
    manager = LiveUpdateManager(
        source_tree=tree,
        supervisor=supervisor,
        backend_certified=True,
        allow_live_runtime=True,
    )
    reply = manager.prepare(
        files={"srt/managers/schedule_policy.py": "def score(x):\n    return x + 2\n"},
        base_digest=base,
    )
    assert reply.success, reply.message
    assert reply.tx_id
    assert stage_bytes_calls == 0



if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
