import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import JAIS_3_32B_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=400, suite="full-test-2-npu-a3", nightly=True)


class TestJais3_32B(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that the inference accuracy of the inception42/Jais-3-32B model on the GSM8K dataset is no less than 0.80.

    [Test Category] Model
    [Test Target] inception42/Jais-3-32B
    """

    model = JAIS_3_32B_WEIGHTS_PATH
    accuracy = 0.80
    timeout_for_server_launch = 1800
    other_args = [
        *GSM8KAscendMixin.other_args,
        "--dtype",
        "bfloat16",
        "--tp-size",
        "2",
    ]


if __name__ == "__main__":
    unittest.main()
