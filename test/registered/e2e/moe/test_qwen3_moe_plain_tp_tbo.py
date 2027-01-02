"""Exercise both overlapped all-reduces with plain TP on Qwen3-MoE."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_cuda_ci(est_time=90, stage="base-b", runner_config="2-gpu-large")


class TestQwen3MoePlainTpTbo(GSM8KMixin, DefaultServerBase):
    model = "Qwen/Qwen3-30B-A3B"
    # Keep the threshold below a typical GSM8K prompt so individual prefills split.
    other_args = [
        "--tp",
        "2",
        "--enable-two-batch-overlap",
        "--tbo-min-extend-tokens",
        "64",
    ]
    gsm8k_backend = "sgl_eval"
    gsm8k_chat_template_kwargs = {"enable_thinking": False}
    gsm8k_max_tokens = 1024
    gsm8k_num_examples = 128
    gsm8k_score_threshold = 0.80


if __name__ == "__main__":
    unittest.main()
