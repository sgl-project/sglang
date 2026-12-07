"""B200 per-commit coverage for the GLM-5.3-Flash Low Latency recipe.

Runs the Low Latency TP4 recipe on four B200 GPUs: GSM8K accuracy, EAGLE
speculative acceptance, and single-request decode performance. The High
Throughput recipe runs nightly in test_glm53_flash_b200_high_throughput.py.
"""

import unittest

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.kits.spec_decoding_kit import SpecDecodingMixin
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    _wait_for_gpu_idle_in_ci,
    popen_launch_server,
    try_cached_model,
)

register_cuda_ci(est_time=600, stage="extra-b", runner_config="4-gpu-b200")

MODEL_PATH = "zai-org/GLM-5.3-Flash"
SERVER_LAUNCH_TIMEOUT = 3600
GPU_IDLE_TIMEOUT = 120

COMMON_SERVER_ARGS = [
    "--tp-size",
    "4",
    "--dsa-prefill-backend",
    "trtllm",
    "--dsa-decode-backend",
    "trtllm",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--moe-runner-backend",
    "flashinfer_trtllm",
    "--reasoning-parser",
    "auto",
    "--tool-call-parser",
    "auto",
]


def _stop_server(process):
    if process:
        kill_process_tree(process.pid)
        _wait_for_gpu_idle_in_ci(timeout=GPU_IDLE_TIMEOUT)


class GLM53FlashB200Base(CustomTestCase):
    server_args: list[str]

    @classmethod
    def setUpClass(cls):
        cls.model = try_cached_model(MODEL_PATH)
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = None
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=SERVER_LAUNCH_TIMEOUT,
            other_args=cls.server_args,
        )

    @classmethod
    def tearDownClass(cls):
        _stop_server(getattr(cls, "process", None))


class TestGLM53FlashB200LowLatency(
    SpecDecodingMixin,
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
    accept_length_thres = 4.0
    bs_1_speed_thres = 250
    server_args = [
        *COMMON_SERVER_ARGS,
        "--speculative-algorithm",
        "EAGLE",
        "--speculative-num-steps",
        "5",
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        "6",
    ]


if __name__ == "__main__":
    unittest.main()
