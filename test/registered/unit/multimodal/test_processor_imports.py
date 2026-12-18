"""Every srt/multimodal module imports in the serving environment.

import_processors logs and skips a processor that fails to import, so a broken
processor would leave its architecture unserved with every test green. A PR
touching only VLM-only code runs the vlm lane instead of the base stages; this
keeps every processor covered there, not just the few the lane serves.
"""

import importlib
import traceback
import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.ci.path_routing import module_paths, under
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-small")


class TestProcessorImports(CustomTestCase):
    def test_every_multimodal_module_imports(self):
        modules = sorted(m for m in module_paths() if under(m, "sglang.srt.multimodal"))
        failures = []
        for module in modules:
            try:
                importlib.import_module(module)
            except Exception:
                failures.append(f"{module}:\n{traceback.format_exc(limit=-3)}")
        self.assertEqual(failures, [], "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
