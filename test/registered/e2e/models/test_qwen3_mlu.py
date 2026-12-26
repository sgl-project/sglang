import unittest

from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.mlu.test_utils import QWEN3_8B_WEIGHTS_PATH
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_mlu_ci(est_time=256, suite="nightly-test-1-mlu", nightly=True)


class TestQwen38BMLU(GSM8KMixin, DefaultServerBase):
    """Check BF16 Qwen3-8B accuracy on one MLU."""

    model = QWEN3_8B_WEIGHTS_PATH
    gsm8k_backend = "sgl_eval"
    gsm8k_score_threshold = 0.85
    gsm8k_num_examples = 200
    gsm8k_num_threads = 32
    gsm8k_max_tokens = 1024
    gsm8k_temperature = 0
    other_args = [
        "--tp-size",
        "1",
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "mlu",
        "--max-running-requests",
        "32",
        "--cuda-graph-max-bs-decode",
        "32",
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
    ]


class TestQwen38BInt8KVCacheMLU(TestQwen38BMLU):
    """Check Qwen3-8B accuracy with int8 KV cache on one MLU."""

    other_args = [*TestQwen38BMLU.other_args, "--kv-cache-dtype", "int8"]


if __name__ == "__main__":
    unittest.main()
