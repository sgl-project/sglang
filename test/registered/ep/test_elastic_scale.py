"""Registered CI entry point for the manual Elastic EP scale test."""

import os
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import DEFAULT_MLA_FP8_MODEL_NAME_FOR_TEST


TEST_ROOT = Path(__file__).resolve().parents[2]
if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT))

# The private DSV3 cache is not available to the standalone rerun workflow.
# Reuse the public FP8 MLA model already covered by the NIXL registered test.
os.environ.setdefault("NIXL_EP_TEST_MODEL", DEFAULT_MLA_FP8_MODEL_NAME_FOR_TEST)

from manual.ep.test_elastic_scale import (  # noqa: E402
    TestElasticScaleUp4To6 as _TestElasticScaleUp4To6,
)


register_cuda_ci(est_time=600, stage="extra-b", runner_config="8-gpu-h200")


class TestElasticScaleUp4To6(_TestElasticScaleUp4To6):
    """CI entry point for the original 4-to-6 scale-up test."""


if __name__ == "__main__":
    unittest.main()
