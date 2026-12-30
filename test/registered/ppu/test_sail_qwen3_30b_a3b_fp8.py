"""Model-level SAIL Qwen3-30B-A3B FP8 MoE nightly sanity test (SM89+ only)."""

import os
import unittest

import requests
import torch

from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.kits.basic_api_contract_kit import BasicAPIContractMixin
from sglang.test.kits.basic_decode_correctness_kit import (
    BasicDecodeCorrectnessMixin,
)
from sglang.test.kits.eval_accuracy_kit import MMLUSanityMixin
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_ppu_ci(est_time=1200, suite="nightly-test-1-gpu-ppu")


class TestSailQwen3MoEFP8(
    BasicAPIContractMixin,
    BasicDecodeCorrectnessMixin,
    MMLUSanityMixin,
    CustomTestCase,
):
    model_env = "SGLANG_TEST_QWEN3_MOE_FP8_MODEL"
    default_model = "Qwen/Qwen3-30B-A3B-FP8"
    served_model_name = "sail-qwen3-30b-a3b-fp8"
    mmlu_score_threshold = 0.65
    process = None

    @classmethod
    def setUpClass(cls):
        if not is_sail() or not torch.cuda.is_available():
            raise unittest.SkipTest("SAIL PPU device required.")
        if get_device_sm() < 89:
            raise unittest.SkipTest(
                "Qwen3-30B-A3B-FP8 requires SM89+ SAIL FP8 support."
            )

        cls.model = os.environ.get(cls.model_env) or cls.default_model
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH * 3,
            other_args=[
                "--trust-remote-code",
                "--served-model-name",
                cls.served_model_name,
                "--attention-backend",
                "fa3",
                "--moe-runner-backend",
                "deep_gemm",
                "--tp-size",
                "1",
                "--cuda-graph-max-bs-decode",
                "8",
                "--cuda-graph-backend-prefill=disabled",
                "--max-running-requests",
                "16",
                "--context-length",
                "4096",
                "--mem-fraction-static",
                "0.80",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)

    def test_color_completion(self):
        out = self._decode_generate(
            "Q: The three primary colors are red, blue, and ___. "
            "Fill in the blank.\nA:",
            self.sanity_max_new_tokens_short,
        ).lower()
        self.assertTrue(
            "green" in out or "yellow" in out,
            f"expected an RGB or RYB primary color, got: {out!r}",
        )

    def test_openai_chat_completion(self):
        resp = requests.post(
            self.base_url + "/v1/chat/completions",
            json={
                "model": self.served_model_name,
                "messages": [{"role": "user", "content": "Say hi in one word."}],
                "temperature": 0.0,
                "max_tokens": 16,
            },
            timeout=60,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertIn("choices", body)
        self.assertGreater(len(body["choices"]), 0)
        msg = body["choices"][0]["message"]
        text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        self.assertGreater(len(text.strip()), 0)
        self.assertIn("usage", body)

    def test_non_thinking_chat_probe(self):
        resp = requests.post(
            self.base_url + "/v1/chat/completions",
            json={
                "model": self.served_model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": "What is the capital of France? Answer in one word.",
                    }
                ],
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0.0,
                "max_tokens": 32,
            },
            timeout=60,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        msg = resp.json()["choices"][0]["message"]
        content = msg.get("content") or ""
        self.assertNotIn("<think>", content.lower())
        self.assertIn("paris", content.lower())


if __name__ == "__main__":
    unittest.main()
