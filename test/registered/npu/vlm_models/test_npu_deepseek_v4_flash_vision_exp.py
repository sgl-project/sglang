import unittest

from sglang.test.ascend.test_ascend_utils import (
    DEEPSEEK_V4_FLASH_VISION_EXP_WEIGHTS_PATH,
)
from sglang.test.ascend.vlm_utils import TestVLMModels
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=600, suite="full-test-8-npu-a3", nightly=True)


class TestDeepSeekV4FlashVisionExp(TestVLMModels):
    """Testcase: Verify DeepSeek-V4-Flash-Vision-Exp MMMU accuracy on 8 NPUs."""

    model = DEEPSEEK_V4_FLASH_VISION_EXP_WEIGHTS_PATH
    mmmu_accuracy = 0.2
    other_args = [
        "--trust-remote-code",
        "--attention-backend",
        "dsv4",
        "--mm-attention-backend",
        "ascend_attn",
        "--enable-multimodal",
        "--tp-size",
        8,
        "--mem-fraction-static",
        0.8,
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
    ]
    timeout_for_server_launch = 3000

    def test_vlm_mmmu_benchmark(self):
        self._run_vlm_mmmu_test()


if __name__ == "__main__":
    unittest.main()
