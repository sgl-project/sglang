import os
import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import (
    QWEN3_NEXT_80B_A3B_INSTRUCT_WEIGHTS_PATH,
)
from sglang.test.ascend.test_mmlu import TestMMLU
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(
    est_time=200,
    suite="full-test-8-npu-a3",
    nightly=True,
)


class TestAscendOpsQwen3NextLowLatency(GSM8KAscendMixin, TestMMLU, CustomTestCase):
    """
    Testcase:Test the Qwen3-Next-80B-A3B-Instruct-W8A8 model with the Ascend Ops MoE A2A backend (prefill alltoallv,
    decode low_latency) enabled, and verify that there is no drop in accuracy compared to when the A2A backend is not enabled.

    [Test Category] Parameter
    [Test Target] --moe-a2a-backend ascend_ops, --moe-ascend-ops-config
    """

    model = QWEN3_NEXT_80B_A3B_INSTRUCT_WEIGHTS_PATH
    other_args = [
        "--trust-remote-code",
        "--attention-backend",
        "ascend",
        "--device",
        "npu",
        "--tp-size",
        8,
        "--mem-fraction-static",
        0.8,
        "--max-running-requests",
        80,
        "--watchdog-timeout",
        9000,
        "--disable-radix-cache",
        "--cuda-graph-bs-decode",
        2,
        4,
        6,
        8,
        "--chunked-prefill-size",
        1024,
        "--max-prefill-tokens",
        28672,
        "--max-total-tokens",
        450560,
        "--moe-a2a-backend",
        "ascend_ops",
        "--moe-ascend-ops-config",
        '{"prefill": "alltoallv", "decode": "low_latency"}',
    ]
    env = {
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "STREAMS_PER_DEVICE": "32",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_ALGO": "level0:NA;level1:ring",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "160",
        "HCCL_BUFFSIZE": "2048",
        "GDN_ATTN_BACKEND_TRITON": "1",
        **os.environ,
    }

    # MMLU Configs
    mmlu_num_examples = 8
    accuracy_mmlu_threshold = 0.56  # MMLU accuracy ≥0.56

    # GSM8K Configs
    accuracy = 0.9  # GSM8K accuracy ≥0.9
    num_questions = 200
    gsm8k_num_shots = 5


if __name__ == "__main__":
    unittest.main()
