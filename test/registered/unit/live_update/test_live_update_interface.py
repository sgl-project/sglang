"""Contracts the live_update interfaces fix for the parts that implement them."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sglang.srt.live_update import recorder
from sglang.srt.live_update.plan import STAGE_LEVEL
from sglang.srt.live_update.recorder import LOAD_MODEL_UTILS, LOADER, SCHED, Stage
from sglang.srt.live_update.table_check import check_stage_markers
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

    def test_recorder_loads_without_importing_sglang(self):
        """An sglang import in recorder.py runs engine code before recording starts."""
        out = subprocess.run(
            [sys.executable, "-c", _LOAD_RECORDER_BY_PATH, recorder.__file__],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(out.stdout.strip(), "[]")

    def test_stage_markers_and_post_capture_match_source_tree(self):
        """STAGE_MARKERS and Scheduler.init_model_worker post-capture calls stay in sync."""
        self.assertEqual(check_stage_markers(), ())

    def test_table_check_detects_order_duplicate_indirect_and_nested_scope_drift(self):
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
