"""B200 nightly coverage for the GLM-5.3-Flash High Throughput recipe."""

import unittest

from test_glm53_flash_b200 import COMMON_SERVER_ARGS, GLM53FlashB200Base

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin

register_cuda_ci(est_time=550, stage="nightly", runner_config="4-gpu-b200")


class TestGLM53FlashB200HighThroughput(
    GSM8KMixin,
    GLM53FlashB200Base,
):
    gsm8k_score_threshold = 0.96
    gsm8k_num_examples = 1319
    gsm8k_num_threads = 256
    gsm8k_backend = "sgl_eval"
    gsm8k_thinking = True
    gsm8k_max_tokens = 8192
    gsm8k_temperature = 1.0
    gsm8k_top_p = 0.95
    server_args = [
        *COMMON_SERVER_ARGS,
        "--attn-dp-size",
        "4",
        "--mm-enable-dp-encoder",
    ]


if __name__ == "__main__":
    unittest.main()
