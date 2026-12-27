import os
import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    BENCHMARK_TOOL_DEFAULT,
    TestNpuAccuracyMultiNodePdMixTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=4800,
    suite="",
    nightly=True,
    disabled="accuracy testcase",
)

HY4_PREVIEW_MODEL_PATH = os.environ.get(
    "HY4_PREVIEW_MODEL_PATH",
    "/root/.cache/modelscope/hub/models/Tencent-Hunyuan/Hy4-preview",
)

HY4_PREVIEW_32P_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "SGLANG_WARMUP_TIMEOUT": "1800",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "TP_SOCKET_IFNAME": NIC_NAME,
    "HCCL_CONNECT_TIMEOUT": "1800",
    "HCCL_EXEC_TIMEOUT": "1800",
    "HCCL_BUFFSIZE": "256",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "TASK_QUEUE_ENABLE": "1",
}

HY4_PREVIEW_32P_OTHER_ARGS = [
    "--nnodes",
    2,
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--dtype",
    "bfloat16",
    "--tp-size",
    32,
    "--attn-dp-size",
    2,
    "--served-model-name",
    "tencent/Hy4-preview",
    "--mem-fraction-static",
    0.88,
    "--chunked-prefill-size",
    8192,
    "--context-length",
    32768,
    "--max-running-requests",
    16,
    "--schedule-conservativeness",
    0.25,
    "--cuda-graph-bs-decode",
    2,
    4,
    8,
    16,
    "--disable-prefill-cuda-graph",
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    3,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    4,
    "--reasoning-parser",
    "auto",
    "--tool-call-parser",
    "auto",
    "--watchdog-timeout",
    1800,
]


class TestNPUHy4PreviewBF1632PGSM8K(TestNpuAccuracyMultiNodePdMixTestCaseBase):
    benchmark_tool = BENCHMARK_TOOL_DEFAULT
    accuracy = 0.95
    datasets = ["gsm8k"]
    few_shot_num = 0
    eval_batch_size = 16
    generation_config = {
        "max_tokens": 8192,
        "temperature": 0.9,
        "top_p": 1.0,
        "seed": 42,
        "stream": True,
        "timeout": 900,
    }
    timeout = 7200

    @classmethod
    def setUpClass(cls):
        cls.model_config = {
            "model_path": HY4_PREVIEW_MODEL_PATH,
            "other_args": HY4_PREVIEW_32P_OTHER_ARGS,
            "node_envs": HY4_PREVIEW_32P_ENVS,
        }
        super().setUpClass()

    def test_npu_hy4_preview_bf16_32p_gsm8k(self):
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
