"""MI35x DeepSeek-V4-Pro FP8 Test (8-GPU)

Combined accuracy + performance test for DeepSeek-V4-Pro (1.6T) FP8 on
MI35x ROCm 7.2.
- Accuracy: GSM8K few-shot eval
- Performance: server_batch with input_len=8192, output_len=1024 (bs=1)

Both tests share a single launched server.

Registry: nightly-test-8-gpu-amd-mi35x-deepseek-v4-pro suite
"""

import os
import unittest

from sglang.srt.utils import kill_process_tree
from sglang.test.amd.deepseek_v4 import check_perf_8k_1k, launch_deepseek_v4
from sglang.test.amd.few_shot import check_gsm8k
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
)

register_amd_ci(
    est_time=14400, suite="nightly-test-8-gpu-amd-mi35x-deepseek-v4-pro", nightly=True
)

DEEPSEEK_V4_PRO_FP8_MODEL_PATH = os.environ.get(
    "DEEPSEEK_V4_PRO_MODEL_PATH_FP8", "sgl-project/DeepSeek-V4-Pro-FP8"
)
# Pro is 1.6T; weight load + warmup is much longer than Flash 285B.
SERVER_LAUNCH_TIMEOUT = 5400
FLASHMLA_BACKEND = os.environ.get("SGLANG_HACK_FLASHMLA_BACKEND", "unified_kv_triton")

COMMON_ENV_VARS = {
    "SGLANG_DEFAULT_THINKING": "1",
    "SGLANG_DSV4_REASONING_EFFORT": "max",
    "SGLANG_USE_ROCM700A": "0",
    "SGLANG_DP_USE_GATHERV": "1",
    "SGLANG_HACK_FLASHMLA_BACKEND": FLASHMLA_BACKEND,
    "AITER_BF16_FP8_MOE_BOUND": "0",
}

# FP8 variant
FP8_ENV_VARS = {
    "SGLANG_DSV4_FP4_EXPERTS": "false",
}


class TestDeepseekV4ProFp8(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEEPSEEK_V4_PRO_FP8_MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST

        env = os.environ.copy()
        env.update(COMMON_ENV_VARS)
        env.update(FP8_ENV_VARS)

        cls.process = launch_deepseek_v4(
            cls.model, cls.base_url, SERVER_LAUNCH_TIMEOUT, env
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_a_gsm8k(self):
        check_gsm8k(self, f"deepseek-v4-pro-fp8, {FLASHMLA_BACKEND}", min_accuracy=0.91)

    @unittest.skipIf(
        os.environ.get("SGLANG_DSV4_ACCURACY_ONLY") == "1",
        "SGLANG_DSV4_ACCURACY_ONLY=1: accuracy-only run (skipping perf)",
    )
    def test_b_perf_8k_1k(self):
        check_perf_8k_1k(
            self,
            f"deepseek-v4-pro-fp8, {FLASHMLA_BACKEND}",
            "/tmp/deepseek_v4_pro_fp8_perf.json",
        )


if __name__ == "__main__":
    # run_suite.py's run_one_file launches each test file with `python3 <file> -f`,
    # which enables unittest fail-fast. For this file, `test_a_gsm8k` (accuracy)
    # and `test_b_perf_8k_1k` (performance) are independent measurements that
    # share a very expensive server launch in setUpClass; we want perf data even
    # if accuracy fails. Strip `-f` locally so subsequent test methods still run.
    import sys

    sys.argv = [a for a in sys.argv if a not in ("-f", "--failfast")]
    unittest.main()
