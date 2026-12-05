import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import GRANITE_SWASH_3B_A600M_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(
    est_time=400,
    suite="full-test-1-npu-a3",
    nightly=True,
)


class TestGraniteSwash3BA600M(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that the inference accuracy of the ibm-granite/granite-swash-3b-a600m model on the GSM8K dataset is no less than 0.35.

    [Test Category] Model
    [Test Target] ibm-granite/granite-swash-3b-a600m
    """

    model = GRANITE_SWASH_3B_A600M_WEIGHTS_PATH
    accuracy = 0.35
    other_args = [
        "--trust-remote-code",
        "--mem-fraction-static",
        "0.8",
        "--attention-backend",
        "ascend",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
    ]


if __name__ == "__main__":
    unittest.main()
