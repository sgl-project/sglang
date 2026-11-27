"""Qwen3.8-Flash-Next (Qwen4-Exp) E2E on B200; the plain-serving case is kept:
MTP's verify widths never exercise the QSA sparse-decode path."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
    try_cached_model,
)

register_cuda_ci(est_time=1420, stage="extra-b", runner_config="4-gpu-b200")

MODEL = "nvidia/Qwen3.8-Flash-Next-NVFP4"

SERVER_LAUNCH_TIMEOUT = 3600
GSM8K_SCORE_THRESHOLD = 0.94

BASE_ARGS = [
    "--tp-size",
    "4",
    "--mem-fraction-static",
    "0.85",
    "--chunked-prefill-size",
    "8192",
    "--linear-attn-prefill-backend",
    "flashinfer",
    "--linear-attn-decode-backend",
    "flashinfer",
    "--mamba-ssm-dtype",
    "bfloat16",
    "--reasoning-parser",
    "qwen3-thinking",
]


class _Qwen4ExpServer:
    server_args: list[str] = []
    server_env: dict[str, str] | None = None
    model = try_cached_model(MODEL)
    base_url = DEFAULT_URL_FOR_TEST
    gsm8k_backend = "sgl_eval"
    gsm8k_thinking = True
    gsm8k_num_examples = 200
    gsm8k_num_threads = 32
    gsm8k_max_tokens = 16384
    gsm8k_score_threshold = GSM8K_SCORE_THRESHOLD

    @classmethod
    def setUpClass(cls):
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=SERVER_LAUNCH_TIMEOUT,
            other_args=BASE_ARGS + cls.server_args,
            env=cls.server_env,
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process)


class TestQwen4ExpBase(_Qwen4ExpServer, GSM8KMixin, CustomTestCase):
    """Normal autoregressive serving."""


class TestQwen4ExpPLENVLink(_Qwen4ExpServer, GSM8KMixin, CustomTestCase):
    """Serve PLE shards over NVLink in two attention-TP groups of two GPUs."""

    server_env = {"SGLANG_USE_ATTN_TP_NGRAM": "1"}
    server_args = [
        "--enable-ple-nvlink",
        "--attn-dp-size",
        "2",
        "--ep-size",
        "4",
        "--no-ple-offload-embedding",
    ]


class TestQwen4ExpPLENVLinkFullTP(_Qwen4ExpServer, GSM8KMixin, CustomTestCase):
    """Share one PLE table across TP4 while serving two attention-DP groups."""

    server_env = {"SGLANG_USE_ATTN_TP_NGRAM": "0"}
    server_args = [
        "--enable-ple-nvlink",
        "--attn-dp-size",
        "2",
        "--ep-size",
        "4",
        "--no-ple-offload-embedding",
    ]


class TestQwen4ExpMTP(_Qwen4ExpServer, GSM8KMixin, CustomTestCase):
    """NEXTN MTP serving (3 steps, topk 1, 4 draft tokens)."""

    # GSM8K accept length measured at 3.02-3.03 (max 4.0 with 3 steps);
    # 2.9 leaves noise margin while still failing on a real drop.
    gsm8k_accept_length_thres = 2.9
    server_args = [
        "--speculative-algorithm",
        "NEXTN",
        "--speculative-num-steps",
        "3",
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        "4",
    ]


if __name__ == "__main__":
    unittest.main()
