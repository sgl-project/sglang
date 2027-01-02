import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    ORNITH_1_5_35B_A3B_MODEL_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=4800, suite="full-acc-test-2-npu-a3", nightly=True)

ORNITH_1_5_35B_A3B_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "ASCEND_LAUNCH_BLOCKING": "1",
    "HCCL_BUFFSIZE": "2400",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "GDN_ATTN_BACKEND_TRITON": "1",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "8192",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "8",
}

ORNITH_1_5_35B_A3B_OTHER_ARGS = [
    "--tp-size",
    2,
    "--ep-size",
    2,
    "--nnodes",
    1,
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--chunked-prefill-size",
    4096,
    "--max-prefill-tokens",
    280000,
    "--disable-radix-cache",
    "--trust-remote-code",
    "--mem-fraction-static",
    0.7,
    "--cuda-graph-bs-decode",
    16,
    "--enable-multimodal",
    "--mm-attention-backend",
    "ascend_attn",
    "--mamba-ssm-dtype",
    "bfloat16",
    "--moe-a2a-backend",
    "deepep",
    "--dtype",
    "bfloat16",
]


class TestNPUOrnith1_5_35B_A3B_GSM8K(TestNpuAccuracyTestCaseBase):
    model = ORNITH_1_5_35B_A3B_MODEL_PATH
    envs = ORNITH_1_5_35B_A3B_ENVS
    other_args = ORNITH_1_5_35B_A3B_OTHER_ARGS
    accuracy = 0.85
    datasets = ["gsm8k"]
    # few-shot must be passed via dataset_args; the harness does not forward a
    # bare few_shot_num attribute (EvalScope would fall back to its default).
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

