import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import LING_3_1_FLASH_W4A8_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(
    est_time=3600,
    suite="full-test-16-npu-a3",
    nightly=False,
    disabled=(
        "Validated on 16-die Atlas A3 (TP=16, EP=16, moe_a2a=deepep, "
        "ASCEND_USE_FIA=1, ModelSlim AscendV1 W4A8_DYNAMIC): smoke 3/3 PASS, "
        "B=1 4/4 bit-exact deterministic (max_lp_diff=0.0), GSM8K 5-shot 200q "
        "raw=0.875 (175/200, >=0.80 PASS), Invalid=0.000, 660.361s, 43.626 tok/s "
        "(vs FP8 0.845 / 2288.270s / 13.228 tok/s); enable once A3 CI weights "
        "are staged."
    ),
)


class TestLing31FlashW4A8(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that the inference accuracy of Eco-Tech/Ling-3.1-flash-w4a8
    on the GSM8K dataset is no less than 0.80.

    [Test Category] Model
    [Test Target] Eco-Tech/Ling-3.1-flash-w4a8
    """

    model = LING_3_1_FLASH_W4A8_WEIGHTS_PATH
    accuracy = 0.80
    timeout_for_server_launch = 3600
    env = {
        **GSM8KAscendMixin.env,
        "SGLANG_NPU_USE_MLAPO": "0",
        "SGLANG_DISABLE_NPU_FUSED_SPLIT_QK_NORM": "1",
        "ASCEND_USE_FIA": "1",
        "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
        "STREAMS_PER_DEVICE": "32",
        "HCCL_BUFFSIZE": "1000",
    }
    other_args = [
        "--trust-remote-code",
        "--quantization",
        "modelslim",
        "--mem-fraction-static",
        "0.85",
        "--attention-backend",
        "ascend",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--tp-size",
        "16",
        "--ep-size",
        "16",
        "--moe-a2a-backend",
        "deepep",
        "--deepep-mode",
        "auto",
        "--disable-radix-cache",
    ]


if __name__ == "__main__":
    unittest.main()
