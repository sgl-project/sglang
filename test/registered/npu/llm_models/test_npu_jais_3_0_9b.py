import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import JAIS_3_0_9B_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=400, suite="full-test-1-npu-a3", nightly=True)


class TestJais3_0_9B(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that the inference accuracy of the inception42/Jais-3-0.9B model on the GSM8K dataset is no less than 0.30.

    [Test Category] Model
    [Test Target] inception42/Jais-3-0.9B
    """

    model = JAIS_3_0_9B_WEIGHTS_PATH
    accuracy = 0.30
    other_args = [*GSM8KAscendMixin.other_args, "--dtype", "bfloat16"]


if __name__ == "__main__":
    unittest.main()
