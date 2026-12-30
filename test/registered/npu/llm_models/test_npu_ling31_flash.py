import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import LING_31_FLASH_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(
    est_time=3600,
    suite="full-test-16-npu-a3",
    nightly=True,
    disabled=(
        "Validated on 16-die A3 FP8 (TP2xPP8, ASCEND_USE_FIA=1): GSM8K "
        "169/200=84.50% raw / 183/200=91.50% first-#### (>=0.80 PASS), "
        "4/4 bit-exact deterministic; enable once A3 CI weights are staged."
    ),
)


class TestLing31Flash(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that the inference accuracy of the inclusionAI/Ling-3.1-flash model on the GSM8K dataset is no less than 0.80.

    [Test Category] Model
    [Test Target] inclusionAI/Ling-3.1-flash
    """

    # FP8 E4M3FN [128, 128] checkpoint (~535 GB); moe_intermediate_size=1280
    # requires tp in {1, 2, 5, 10}, so 16-die A3 uses TP2xPP8.
    model = LING_31_FLASH_WEIGHTS_PATH
    accuracy = 0.80
    timeout_for_server_launch = 3600
    env = {
        **GSM8KAscendMixin.env,
        "SGLANG_NPU_USE_MLAPO": "0",
        "SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8": "0",
        "SGLANG_DISABLE_NPU_FUSED_SPLIT_QK_NORM": "1",
        "ASCEND_USE_FIA": "1",
    }
    other_args = [
        "--trust-remote-code",
        "--mem-fraction-static",
        "0.85",
        "--attention-backend",
        "ascend",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--tp-size",
        "2",
        "--pp-size",
        "8",
        # Hybrid KDA/Mamba: the NPU mamba-radix strategy requires page_size=1,
        # while the Ascend attention kernels run at page_size=128.
        "--disable-radix-cache",
    ]


if __name__ == "__main__":
    unittest.main()
