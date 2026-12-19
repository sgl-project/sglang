import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import NEMOTRON_NANO_9B_V2_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(
    est_time=400,
    suite="full-test-1-npu-a3",
    nightly=True,
)


class TestNemotronNano9BV2(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that nvidia/NVIDIA-Nemotron-Nano-9B-v2 achieves expected GSM8K accuracy on Ascend NPU.

    [Test Category] Model
    [Test Target] nvidia/NVIDIA-Nemotron-Nano-9B-v2
    """

    model = NEMOTRON_NANO_9B_V2_WEIGHTS_PATH
    accuracy = 0.85
    env = {
        **GSM8KAscendMixin.env,
        "ASCEND_USE_FIA": "1",
    }
    other_args = [
        "--trust-remote-code",
        "--mem-fraction-static",
        "0.8",
        "--attention-backend",
        "ascend",
        "--dtype",
        "bfloat16",
        "--mamba-ssm-dtype",
        "float32",
    ]


if __name__ == "__main__":
    unittest.main()
