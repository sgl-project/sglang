"""Contracts the live_update interfaces fix for the parts that implement them."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sglang.srt.live_update import recorder
from sglang.srt.live_update.manager import (
    LiveUpdateReply,
    LiveUpdateStatus,
    PreparedUpdate,
    RankStep,
    RankStepReply,
)
from sglang.srt.live_update.plan import STAGE_LEVEL, FunctionPlan, Level, Plan
from sglang.srt.live_update.recorder import (
    LOAD_MODEL_UTILS,
    LOADER,
    SCHED,
    ProcessRole,
    Stage,
    StageRecord,
)
from sglang.srt.live_update.stage_checks import check_stage_markers
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# How the sitecustomize shim loads the recorder: by path, before the engine.
_LOAD_RECORDER_BY_PATH = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("_live_update_recorder", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
print(sorted(name for name in sys.modules if name.split(".")[0] == "sglang"))
"""


class TestLiveUpdateInterface(CustomTestCase):
    def test_every_stage_has_a_level(self):
        """A stage without a level fails the plan of every function filed under it."""
        self.assertEqual(set(STAGE_LEVEL), set(Stage))

    def test_interface_structs_roundtrip_provenance_and_orthogonal_flags(self):
        """Provenance links, orthogonal plan flags, and reply fields stay msgspec-serializable."""
        import msgspec

        rec = StageRecord(
            pid=123,
            role=ProcessRole.RANK,
            coverage_complete=True,
            monitoring_gap=True,
            functions={
                "srt/models/qwen3.py::Qwen3.forward": {
                    Stage.GRAPHS: ("ModelRunner.capture_bs",),
                    Stage.FWD: ("ModelRunner.forward",),
                }
            },
            code_as_data=("srt/models/qwen3.py::Qwen3.forward",),
            weight_manifest_version="gen-42",
            graph_archive_digest="arch-abc",
        )
        p = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            functions=(
                FunctionPlan(
                    function="srt/models/qwen3.py::Qwen3.forward",
                    level=Level.MODEL_FORWARD,
                    stages={Stage.GRAPHS: ("ModelRunner.capture_bs",)},
                ),
            ),
            reload_weights=False,
            invalidate_graph_archive=True,
            reenter_event_loop=True,
        )
        prep = PreparedUpdate(
            tx_id="tx1",
            base_digest="d0",
            candidate_digest="d1",
            weight_digest="w0",
            forward_digest="f1",
            plan=p,
            loaded_kernels=("argmax_fp16",),
        )
        reply = LiveUpdateReply(
            success=True,
            tx_id=prep.tx_id,
            plan=p,
            status=LiveUpdateStatus(
                tree_digest="d1",
                rollback_depth=1,
                retained_versions=2,
                loaded_kernels={"k": "sha"},
            ),
            seconds={"commit": 0.5},
        )
        snap_reply = RankStepReply(
            rank=0,
            pid=123,
            generation=0,
            tx_id="tx0",
            step=RankStep.SNAPSHOT,
            ok=True,
            record=rec,
        )
        for obj, cls in (
            (rec, StageRecord),
            (p, Plan),
            (prep, PreparedUpdate),
            (snap_reply, RankStepReply),
            (reply, LiveUpdateReply),
        ):
            decoded = msgspec.convert(msgspec.to_builtins(obj), cls)
            self.assertEqual(decoded, obj)

    def test_cuda_graph_demo_batching_and_failed_flush(self):
        script = (
            Path(__file__).resolve().parents[4]
            / "scripts/playground/live_update_cuda_graph_demo.py"
        )
        flag = "enable_tokenizer_batch_encode"
        with tempfile.TemporaryDirectory() as out:
            argv = [str(script), "--out-dir", out, "--tp-size", "2"]
            for options, expected in [
                ({}, True),
                ({flag: False}, False),
                ({"enable_dynamic_batch_tokenizer": True}, None),
                ({"dp_size": 2}, None),
                ({"attn_dp_size": 2}, None),
                ({"dwdp_size": 2}, None),
            ]:
                args = argv + ["--engine-kwargs", json.dumps(options)]
                with (
                    self.subTest(options=options),
                    patch.dict(os.environ),
                    patch.object(sys, "argv", args),
                    patch("sglang.Engine", new_callable=Mock) as engine,
                ):
                    llm = engine.return_value
                    llm.flush_cache.return_value = Mock(success=False, message="busy")
                    llm.generate.side_effect = AssertionError(
                        "generated after failed flush"
                    )
                    with self.assertRaisesRegex(RuntimeError, "busy"):
                        runpy.run_path(str(script), run_name="__main__")
                    kwargs = engine.call_args.kwargs
                    if expected is None:
                        self.assertNotIn(flag, kwargs)
                    else:
                        self.assertIs(kwargs[flag], expected)
                    llm.shutdown.assert_called_once_with()

    def test_recorder_loads_without_importing_sglang(self):
        """An sglang import in recorder.py runs engine code before recording starts."""
        out = subprocess.run(
            [sys.executable, "-c", _LOAD_RECORDER_BY_PATH, recorder.__file__],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(out.stdout.strip(), "[]")

    def test_stage_checks_detect_order_duplicate_indirect_and_nested_scope_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sched_path = root / SCHED
            sched_path.parent.mkdir(parents=True)
            # Reordered first two calls + conditional duplicate + indirect subscript call.
            sched_path.write_text(
                "class Scheduler:\n"
                "    def init_tp_model_worker(self): pass\n"
                "    def init_memory_pools(self): pass\n"
                "    def init_all_attention_backends(self): pass\n"
                "    def init_all_cuda_graphs(self): pass\n"
                "    def init_model_worker(self, flag=False):\n"
                "        self.init_memory_pools()\n"
                "        self.init_tp_model_worker()\n"
                "        self.init_all_attention_backends()\n"
                "        self.init_all_cuda_graphs()\n"
                "        def _def_time(x=self.hooks[0]()): pass\n",
                encoding="utf-8",
            )
            lmu_path = root / LOAD_MODEL_UTILS
            lmu_path.parent.mkdir(parents=True)
            # Generator body is deferred and must not count as executing loader.load_model().
            lmu_path.write_text(
                "def load_model_with_memory_saver(loader):\n"
                "    _unused = (loader.load_model() for _ in range(1))\n",
                encoding="utf-8",
            )
            loader_path = root / LOADER
            loader_path.parent.mkdir(parents=True)
            # One async wildcard match alongside a sync one must fail!
            loader_path.write_text(
                "class GoodLoader:\n"
                "    def load_model(self): pass\n"
                "class BadAsyncLoader:\n"
                "    async def load_model(self): pass\n",
                encoding="utf-8",
            )
            errs = check_stage_markers(
                root,
                markers={
                    (SCHED, "Scheduler.init_all_cuda_graphs"): Stage.GRAPHS,
                    (LOAD_MODEL_UTILS, "load_model_with_memory_saver"): Stage.WEIGHTS,
                    (LOADER, "*.load_model"): Stage.WEIGHTS,
                },
                extra_markers=(),
            )
            self.assertTrue(
                any(
                    "saw ('init_memory_pools', 'init_tp_model_worker'" in e
                    for e in errs
                )
            )
            self.assertTrue(any("self.hooks[0]" in e for e in errs))
            self.assertTrue(any("load_model_with_memory_saver" in e for e in errs))
            self.assertTrue(any("*.load_model" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
