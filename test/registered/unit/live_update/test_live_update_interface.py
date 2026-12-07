"""Contracts the live_update interfaces fix for the parts that implement them."""

import subprocess
import sys
import unittest

from sglang.srt.live_update import recorder
from sglang.srt.live_update.plan import STAGE_LEVEL
from sglang.srt.live_update.recorder import Stage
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


if __name__ == "__main__":
    unittest.main()
