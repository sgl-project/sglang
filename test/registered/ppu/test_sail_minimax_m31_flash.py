# SPDX-License-Identifier: Apache-2.0
"""Manual eight-card MiniMax-M3.1-Flash MSA validation on SAIL M890 and 810E."""

import io
import os
import unittest

import requests
import torch

from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_ppu_ci(est_time=3600, suite="nightly-test-8-gpu-ppu")


class _SailMiniMaxM31FlashMixin(GSM8KMixin):
    process = None
    base_url = DEFAULT_URL_FOR_TEST
    served_model_name = "sail-minimax-m31-flash"
    gsm8k_backend = "sgl_eval"
    gsm8k_score_threshold = 0.95
    gsm8k_num_examples = 1319
    gsm8k_num_threads = 128
    gsm8k_max_tokens = 32768
    gsm8k_temperature = 1.0
    gsm8k_top_p = 0.95

    @classmethod
    def setUpClass(cls):
        if not is_sail() or cls.board not in torch.cuda.get_device_name():
            raise unittest.SkipTest(f"Requires SAIL {cls.board}")
        if torch.cuda.device_count() < 8:
            raise RuntimeError(
                f"MiniMax-M3.1-Flash requires 8 visible {cls.board} devices"
            )
        checkpoint = os.environ.get(cls.model_env)
        if not checkpoint:
            raise RuntimeError(f"Set {cls.model_env} to the local quantized checkpoint")

        cls.model = cls.served_model_name
        cls.server_log = io.StringIO()
        cls.process = popen_launch_server(
            checkpoint,
            cls.base_url,
            timeout=3600,
            env={"SGLANG_SYNC_TOKEN_IDS_ACROSS_TP": "1", **cls.server_env},
            return_stdout_stderr=(cls.server_log, cls.server_log),
            other_args=[
                "--trust-remote-code",
                "--served-model-name",
                cls.served_model_name,
                "--dtype",
                "bfloat16",
                "--tp-size",
                "8",
                "--mem-fraction-static",
                "0.9",
                "--attention-backend",
                "fa3",
                "--moe-runner-backend",
                "deep_gemm",
                "--page-size",
                "128",
                "--watchdog-timeout",
                "3600",
                "--dist-timeout",
                "3600",
                "--cuda-graph-backend-prefill=disabled",
                "--disable-radix-cache",
                "--reasoning-parser",
                "minimax-m3",
                "--tool-call-parser",
                "minimax-m3",
                "--tokenizer-worker-num",
                "8",
                *cls.server_args,
            ],
        )

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)

    def test_sparse_prefill_and_decode(self):
        # A single successful rank can hide other ranks falling back to Triton.
        warmup = "[MiniMaxSparse][SAIL MSA] warmup done (indexer=msa, main_attn=msa(direct_nhd)"
        self.assertEqual(self.server_log.getvalue().count(warmup), 8)
        # Put the answer outside the local window and exceed the 16-page top-k.
        records = [f"Session {i} begins at noon in hall {i}." for i in range(320)]
        records[48] = "The Cobalt conference was held in Rome."
        prompt = "\n".join(records) + (
            "\nQ: In which city was the Cobalt conference held? Reply in a full sentence.\nA:"
        )
        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": prompt,
                "sampling_params": {"temperature": 0, "max_new_tokens": 64},
            },
            timeout=180,
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn("rome", result["text"].lower())
        meta = result["meta_info"]
        self.assertGreater(meta["prompt_tokens"], 16 * 128)
        self.assertGreater(meta["completion_tokens"], 1)
        if self.board == "M890":
            self.assertGreater(meta.get("spec_verify_ct", 0), 0)


class TestSailMiniMaxM31FlashM890(_SailMiniMaxM31FlashMixin, CustomTestCase):
    board = "M890"
    model_env = "SGLANG_TEST_MINIMAX_M31_FLASH_FP8_MODEL"
    server_env = {
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "512",
        "SGLANG_SAIL_DEEPEP_RECV_HOOK": "0",
        "SGLANG_WARMUP_TIMEOUT": "3600",
    }
    server_args = [
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-use-block-verification",
        "--max-running-requests",
        "512",
        "--cuda-graph-max-bs-decode",
        "64",
        "--moe-dense-tp-size",
        "1",
        "--attn-dp-size",
        "8",
        "--enable-dp-lm-head",
        "--ep-size",
        "8",
        "--moe-a2a-backend",
        "deepep",
        "--deepep-mode",
        "auto",
    ]


class TestSailMiniMaxM31Flash810E(_SailMiniMaxM31FlashMixin, CustomTestCase):
    board = "810E"
    model_env = "SGLANG_TEST_MINIMAX_M31_FLASH_INT8_MODEL"
    server_env = {
        "SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED": "1",
        "TORCHINDUCTOR_WORKER_START": "spawn",
    }
    server_args = [
        "--quantization",
        "w8a8_int8",
        "--chunked-prefill-size",
        "32768",
        # Leave room for MSA workspaces with the 1M-context request table.
        "--max-running-requests",
        "128",
    ]


if __name__ == "__main__":
    unittest.main()
