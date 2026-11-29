import unittest
from typing import ClassVar

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import JET_NEMOTRON_2B_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=400, suite="full-test-1-npu-a3", nightly=True)


class TestNpuJetNemotron2BGsm8k(GSM8KAscendMixin, CustomTestCase):
    model = JET_NEMOTRON_2B_WEIGHTS_PATH
    # Match the published Jet-Nemotron-2B GSM8K score.
    accuracy = 0.762
    # Match the default decode graph limit on a single 64 GB NPU.
    other_args: ClassVar[list[str]] = ["--max-running-requests", "64"]


if __name__ == "__main__":
    unittest.main()
