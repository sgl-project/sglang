"""Contracts the live_update interfaces fix for the parts that implement them."""

import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang import _stage_markers
from sglang.srt.live_update import lifecycle
from sglang.srt.live_update.lifecycle import (
    STAGE_LEVEL,
    Level,
    Stage,
)
from sglang.srt.live_update.manager import parse_live_update_http_json
from sglang.srt.live_update.stage_checks import check_stage_markers
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Check the standalone contract without importing the engine.
_LOAD_LIFECYCLE_BY_PATH = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("_live_update_lifecycle", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
print(sorted(name for name in sys.modules if name.split(".")[0] == "sglang"))
"""


class TestLiveUpdateInterface(CustomTestCase):
    def test_every_stage_has_a_level(self):
        """A stage without a level fails the plan of every function filed under it."""
        self.assertEqual(set(STAGE_LEVEL), set(Stage))
        self.assertEqual(STAGE_LEVEL[Stage.FWD], Level.MODEL_FORWARD)
        self.assertEqual(STAGE_LEVEL[Stage.WEIGHTS], Level.WARM_RESTART)

    def test_strict_check_request(self):
        import msgspec

        request = parse_live_update_http_json(b'{"files":{"srt/model.py":null}}')
        self.assertEqual(request.phase, "check")
        self.assertEqual(request.files, {"srt/model.py": None})
        with self.assertRaises(msgspec.ValidationError):
            parse_live_update_http_json(b'{"unchecked":true}')

    def test_lifecycle_loads_without_importing_sglang(self):
        """Lifecycle declarations must be readable before engine startup."""
        out = subprocess.run(
            [sys.executable, "-c", _LOAD_LIFECYCLE_BY_PATH, lifecycle.__file__],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(out.stdout.strip(), "[]")

    def test_stage_follows_definition(self):
        """A moved method registers its own code location and keeps its identity."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(_stage_markers, "_PACKAGE_ROOT", Path(tmp)),
            patch.dict(lifecycle.STAGE_MARKERS, clear=True),
        ):
            source = Path(tmp, "first.py")
            source.write_text(
                "class Moved:\n"
                "    @mark_stage(Stage.FWD)\n"
                "    def forward(self): return 42\n",
                encoding="utf-8",
            )
            moved = source.rename(Path(tmp, "relocated.py"))
            module = runpy.run_path(
                str(moved),
                init_globals={"mark_stage": lifecycle.mark_stage, "Stage": Stage},
            )
            method = module["Moved"].forward
            self.assertEqual(method.__code__.co_filename, str(moved))
            self.assertEqual(
                lifecycle.STAGE_MARKERS, {("relocated.py", "Moved.forward"): Stage.FWD}
            )
            self.assertIs(lifecycle.mark_stage(Stage.FWD)(method), method)
            self.assertEqual(module["Moved"]().forward(), 42)

    def test_missing_markers_before_engine_import(self):
        """Detect unmarked graph capture and indirect loader overrides with a cold registry."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(lifecycle.STAGE_MARKERS, clear=True),
        ):
            root = Path(tmp)
            (root / "base.py").write_text(
                "class ShardedStateLoader(BaseModelLoader): pass\n", encoding="utf-8"
            )
            (root / "moved.py").write_text(
                "class Custom(ShardedStateLoader):\n"
                "    def load_model(self): pass\n"
                "class DecodeCudaGraphRunner:\n"
                "    def capture(self): pass\n",
                encoding="utf-8",
            )
            errors = check_stage_markers(root)
            for name in ("Custom.load_model", "DecodeCudaGraphRunner.capture"):
                self.assertTrue(
                    any(f"moved.py::{name} must declare" in e for e in errors)
                )

    def test_stage_checks_detect_order_duplicate_indirect_and_nested_scope_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sched_path = root / "moved/worker.py"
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
            lmu_path = root / "loading/entry.py"
            lmu_path.parent.mkdir(parents=True)
            # Generator body is deferred and must not count as executing loader.load_model().
            lmu_path.write_text(
                "def load_model_with_memory_saver(loader):\n"
                "    _unused = (loader.load_model() for _ in range(1))\n",
                encoding="utf-8",
            )
            loader_path = root / "loading/loader.py"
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
                    ("moved/worker.py", "Scheduler.init_all_cuda_graphs"): Stage.GRAPHS,
                    ("loading/entry.py", "load_model_with_memory_saver"): Stage.WEIGHTS,
                    ("loading/loader.py", "*.load_model"): Stage.WEIGHTS,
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
