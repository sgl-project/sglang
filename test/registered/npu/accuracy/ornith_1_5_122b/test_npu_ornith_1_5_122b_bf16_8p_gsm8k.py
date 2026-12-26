import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    ORNITH_1_5_122B_MODEL_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=14400, suite="full-acc-test-8-npu-a3", nightly=True)

ORNITH_1_5_122B_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "HCCL_BUFFSIZE": "2400",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "GDN_ATTN_BACKEND_TRITON": "1",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "32",
    "SGLANG_NPU_USE_MULTI_STREAM": "0",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "8192",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "8",
}

# Mirrors the official Qwen3.5-122B (same qwen3_5_moe architecture) Ascend
# deployment best practices: 8x NPUs, tp8 + ep8 + deepep with dp-attention.
ORNITH_1_5_122B_OTHER_ARGS = [
    "--tp-size",
    8,
    "--ep-size",
    8,
    "--attn-dp-size",
    8,
    "--enable-dp-lm-head",
    "--moe-a2a-backend",
    "deepep",
    "--nnodes",
    1,
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--dtype",
    "bfloat16",
    "--mamba-ssm-dtype",
    "bfloat16",
    "--chunked-prefill-size",
    32768,
    "--disable-radix-cache",
    "--trust-remote-code",
    "--mem-fraction-static",
    0.878,
    "--max-running-requests",
    128,
    "--cuda-graph-bs-decode",
    16,
    "--stream-interval",
    128,
    "--schedule-conservativeness",
    0.21,
]


class TestNPUOrnith1_5_122B_GSM8K(TestNpuAccuracyTestCaseBase):
    model = ORNITH_1_5_122B_MODEL_PATH
    envs = ORNITH_1_5_122B_ENVS
    other_args = ORNITH_1_5_122B_OTHER_ARGS
    accuracy = 0.85
    datasets = ["gsm8k"]
    dataset_args = {"gsm8k": {"few_shot_num": 5}}
    generation_config = {
        "max_tokens": 8192,
        "temperature": 0.6,
    }
    eval_batch_size = 64
    limit = 100

    def test_gsm8k(self):
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
