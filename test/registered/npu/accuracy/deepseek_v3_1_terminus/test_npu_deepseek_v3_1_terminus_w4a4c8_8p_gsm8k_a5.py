import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import (
    DEEPSEEK_V3_1_TERMINUS_W4A4C8_WEIGHTS_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=1800, suite="nightly-acc-test-8-npu-a5", nightly=True)

GSM8K_THRESHOLD = 0.95
GSM8K_NUM_QUESTIONS = 1319

ENV = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "ASCEND_USE_FIA": "1",
    "SGLANG_USE_FIA_NZ": "1",
    "SGLANG_NPU_USE_MLAPO": "1",
}

OTHER_ARGS = [
    "--device",
    "npu",
    "--attention-backend",
    "ascend",
    "--quantization",
    "modelslim",
    "--dtype",
    "bfloat16",
    "--dp-size",
    1,
    "--ep-size",
    1,
    "--moe-a2a-backend",
    "none",
    "--page-size",
    128,
    "--max-running-requests",
    16,
    "--cuda-graph-max-bs-decode",
    16,
    "--mem-fraction-static",
    0.85,
    "--chunked-prefill-size",
    1024,
    "--trust-remote-code",
    "--tp-size",
    8,
    "--kv-cache-dtype",
    "fp8_e4m3",
]


class TestMLAC8E2E1Accuracy(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify that the inference accuracy of DeepSeek-V3.1-Terminus-W4A4C8 on the GSM8K dataset is no less than 0.95 on a single 8-card node with the MLA C8 KV cache enabled.

    [Test Category] Accuracy
    [Test Target] --quantization modelslim --kv-cache-dtype fp8_e4m3 (Q_FP8_DYNAMIC_KV_FP8 scheme), TP8
    [Test Config] 1x 950PR node with 8 cards, GSM8K full 1319 questions, 5-shot completion, max_tokens 512, 128 threads, page_size 128
    """

    model = DEEPSEEK_V3_1_TERMINUS_W4A4C8_WEIGHTS_PATH
    other_args = OTHER_ARGS
    env = ENV
    # gsm8k compares the score against this value directly, with no fluctuation tolerance.
    accuracy = GSM8K_THRESHOLD
    num_questions = GSM8K_NUM_QUESTIONS


if __name__ == "__main__":
    unittest.main()
