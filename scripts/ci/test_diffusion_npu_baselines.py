"""The NPU diffusion lane must load the performance baselines shipped in-tree."""

import importlib.util
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARSER_PATH = (
    ROOT / "scripts" / "ci" / "utils" / "diffusion" / "diffusion_case_parser.py"
)


def _load_parser():
    spec = importlib.util.spec_from_file_location(
        "diffusion_case_parser_npu_baseline_test", PARSER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestNpuBaselinePath(unittest.TestCase):
    def test_npu_baseline_path_loads_shipped_baselines(self):
        old = os.environ.get("USE_NPU_CONFIGS")
        os.environ["USE_NPU_CONFIGS"] = "1"
        try:
            parser = _load_parser()
        finally:
            if old is None:
                os.environ.pop("USE_NPU_CONFIGS", None)
            else:
                os.environ["USE_NPU_CONFIGS"] = old

        baseline_path = ROOT / parser.BASELINE_REL_PATH
        self.assertTrue(
            baseline_path.is_file(),
            f"USE_NPU_CONFIGS baseline path does not exist: {parser.BASELINE_REL_PATH}",
        )
        baselines = parser.load_baselines(baseline_path)
        self.assertTrue(
            baselines,
            "NPU baselines loaded empty; every case would silently fall back to "
            "DEFAULT_EST_TIME_SECONDS and distort CI partitioning",
        )


if __name__ == "__main__":
    unittest.main()