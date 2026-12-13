import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import MELLUM2_12B_A2_5B_BASE_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(
    est_time=900,
    suite="full-test-4-npu-a3",
    nightly=True,
)


class TestMellum2_12B_A2_5B_Base(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify Mellum2-12B-A2.5B-Base accuracy on GSM8K on Atlas A3 NPUs.

    Covers the per-layer-type RoPE (default on sliding-window layers, YaRN on
    full-attention layers) fused NPU path and the hybrid sliding-window attention
    backend with NPU graphs enabled.

    [Test Category] Model
    [Test Target] JetBrains/Mellum2-12B-A2.5B-Base
    """

    model = MELLUM2_12B_A2_5B_BASE_WEIGHTS_PATH
    # ModelScope reference: GSM8K 81.73 (see .eval_results/mellum2.yaml).
    accuracy = 0.75
    other_args = [
        "--trust-remote-code",
        "--mem-fraction-static",
        "0.8",
        "--attention-backend",
        "ascend",
        "--tp-size",
        "4",
    ]


if __name__ == "__main__":
    unittest.main()
