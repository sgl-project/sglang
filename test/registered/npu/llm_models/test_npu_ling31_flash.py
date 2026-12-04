import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import LING_31_FLASH_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3600, suite="full-test-16-npu-a3", nightly=True)


class TestLing31Flash(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that the inference accuracy of the inclusionAI/Ling-3.1-flash model on the GSM8K dataset is no less than 0.80.

    [Test Category] Model
    [Test Target] inclusionAI/Ling-3.1-flash
    """

    # FP8 checkpoint (~574 GB); the BF16 base (~1.14 TB) does not fit one node.
    model = LING_31_FLASH_WEIGHTS_PATH
    accuracy = 0.80
    timeout_for_server_launch = 5400
    env = {**GSM8KAscendMixin.env, "SGLANG_NPU_USE_MLAPO": "0"}
    other_args = [
        "--trust-remote-code",
        "--mem-fraction-static",
        "0.85",
        "--attention-backend",
        "ascend",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        # The FP8 checkpoint needs all 16 A3 dies.
        "--tp-size",
        "16",
        # Hybrid KDA/Mamba: the NPU mamba-radix strategy requires page_size=1,
        # while the Ascend attention kernels run at page_size=128.
        "--disable-radix-cache",
    ]


if __name__ == "__main__":
    unittest.main()
