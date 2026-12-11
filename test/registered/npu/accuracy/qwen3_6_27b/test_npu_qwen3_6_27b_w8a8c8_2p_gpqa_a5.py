import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyTestCaseBase,
)
from sglang.test.ascend.test_ascend_utils import (
    QWEN3_6_27B_W8A8C8_LINEARALL_WEIGHTS_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3600, suite="nightly-acc-test-4-npu-a5", nightly=True)

GPQA_THRESHOLD = 0.85

ENV = {
    "ASCEND_USE_FIA": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "STREAMS_PER_DEVICE": "32",
    "HCCL_NPU_SOCKET_PORT_RANGE": "auto",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
}

SERVER_ARGS = [
    "--device",
    "npu",
    "--attention-backend",
    "ascend",
    "--quantization",
    "modelslim",
    "--page-size",
    512,
    "--dtype",
    "bfloat16",
    "--mamba-ssm-dtype",
    "bfloat16",
    "--mamba-track-interval",
    512,
    "--chunked-prefill-size",
    8192,
    "--max-running-requests",
    64,
    "--mem-fraction-static",
    0.85,
    "--trust-remote-code",
    "--reasoning-parser",
    "qwen3",
    "--kv-cache-dtype",
    "fp8_e4m3",
    # TP2 shards the C8 KV quant scales across two cards.
    "--tp-size",
    2,
    # NEXTN uses the MTP layer shipped inside the checkpoint.
    "--speculative-algorithm",
    "NEXTN",
    # MTP is not C8-quantized in this checkpoint; force the draft KV pool to BF16.
    "--speculative-draft-kv-cache-dtype",
    "bf16",
]

GPQA_GENERATION_CONFIG = {
    "temperature": 1.0,
    "top_p": 0.95,
    "presence_penalty": 0.0,
    "max_tokens": 81920,
    "timeout": 3600,
    "extra_body": {"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0},
}


class TestGQAC8TP2MTPAccuracy(TestNpuAccuracyTestCaseBase):
    """Testcase: Verify that the inference accuracy of Qwen/Qwen3.6-27B-W8A8C8 on the GPQA-Diamond dataset is no less than 0.85 with the C8 KV cache sharded across two cards and NEXTN speculative decoding enabled.

    [Test Category] Accuracy
    [Test Target] --quantization modelslim --kv-cache-dtype fp8_e4m3, TP2 per-rank V scale slicing, --speculative-algorithm NEXTN
    [Test Config] 1x 950PR node with 2 cards, GPQA-Diamond 198 questions (evalscope), batch 64, temperature 1.0 / top_p 0.95 / top_k 20, max_tokens 81920
    """

    model = QWEN3_6_27B_W8A8C8_LINEARALL_WEIGHTS_PATH
    envs = ENV
    # gpqa_diamond tolerates a 5/198-question fluctuation, so 0.85 is enforced
    # as 0.85 - 5/198 by the framework.
    accuracy = GPQA_THRESHOLD
    datasets = ["gpqa_diamond"]
    generation_config = GPQA_GENERATION_CONFIG
    eval_batch_size = 64
    stream = True
    timeout = 6000
    other_args = SERVER_ARGS

    def test_gpqa(self):
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
