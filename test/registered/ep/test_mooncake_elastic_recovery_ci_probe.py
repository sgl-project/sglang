"""Single-test wrapper for the two-node Mooncake Elastic EP recovery test."""

import os
import sys
from pathlib import Path

from sglang.test.ci.ci_register import register_cuda_ci

TEST_ROOT = Path(__file__).resolve().parents[2]
if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT))

# Set this before importing the manual module: it reads the value into a
# module-level constant during import.
os.environ.setdefault("DEFAULT_MODEL_CACHE_DIR", "/mnt/qjh000/models")
os.environ.setdefault(
    "SGLANG_ELASTIC_RECOVER_TEST_MODEL",
    "neuralmagic/DeepSeek-Coder-V2-Lite-Instruct-FP8",
)
os.environ.setdefault("SGLANG_ELASTIC_RECOVER_REQUEST_TIMEOUT_S", "300")

from manual.ep.test_elastic_recover import (  # noqa: E402
    TestElasticRecover4To4 as _TestElasticRecover4To4,
)

register_cuda_ci(est_time=900, stage="extra-b", runner_config="8-gpu-h200")


class TestMooncakeElasticRecovery(_TestElasticRecover4To4):
    """Expose only the two-node 4-rank-to-4-rank recovery test."""

    __unittest_skip__ = False
    __unittest_skip_why__ = ""


# unittest also discovers imported TestCase classes. Hide the manual base class
# so this targeted probe starts exactly one recovery test class.
del _TestElasticRecover4To4


if __name__ == "__main__":
    import unittest

    unittest.main()
