import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import GIGACHAT35_BASE_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=1800, suite="full-test-16-npu-a3", nightly=True)


class TestGigaChat35Base(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that the inference accuracy of the ai-sage/GigaChat3.5-432B-A28B-base model on the GSM8K dataset is no less than 0.90.

    [Test Category] Model
    [Test Target] ai-sage/GigaChat3.5-432B-A28B-base
    """

    model = GIGACHAT35_BASE_WEIGHTS_PATH
    accuracy = 0.90
    timeout_for_server_launch = 3600
    # The q/kv norms carry a low-rank sigmoid gate; the fused MLAPO preprocess
    # reads the raw norm weight and would drop it, so keep it off.
    env = {**GSM8KAscendMixin.env, "SGLANG_NPU_USE_MLAPO": "0"}
    other_args = [
        "--trust-remote-code",
        "--mem-fraction-static",
        "0.92",
        "--attention-backend",
        "ascend",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        # The BF16 checkpoint (808 GB) needs all 16 A3 dies.
        "--tp-size",
        "16",
        # GDN is a hybrid Mamba model. Its NPU radix-cache strategy requires
        # page_size=1, while the Ascend attention kernels run at page_size=128,
        # so serve without the radix cache until the two are reconciled.
        "--disable-radix-cache",
    ]


if __name__ == "__main__":
    unittest.main()
