"""End-to-end Ascend NPU server test for Inkling (hybrid SWA/ShortConv + MoE + multimodal).

Mirrors ``test/registered/e2e/models/test_inkling.py`` on Ascend A3 (910C) using
the official shrunken ``thinkingmachines/Inkling`` (``test`` revision) checkpoint.
Exercises:
  - NPU auto-triton attention override + ACLGraph decode capture/replay
  - Basic text generation
  - Long context (>512 SWA & >1024 rel_extent) + UnifiedRadixCache prefix reuse
  - Offline prefill vs decode logprob / KL consistency (< 1e-2)
  - 8-way concurrent mixed short/long request isolation
  - Inkling reasoning parser and multimodal vision path
"""

import base64
import io
import math
import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.srt.utils import is_npu, kill_process_tree
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=300, suite="full-test-1-npu-a3", nightly=True)

_MODEL_PATH = os.environ.get("INKLING_TEST_MODEL_PATH", "thinkingmachines/Inkling")
_MODEL_REVISION = os.environ.get("INKLING_TEST_MODEL_REVISION", "test")


def _small_image_data_uri() -> str:
    from PIL import Image

    im = Image.new("RGB", (64, 64), (200, 60, 60))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@unittest.skipUnless(is_npu(), "Requires Ascend NPU")
class TestNpuInklingServer(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _MODEL_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        other_args = [
            "--trust-remote-code",
            "--device",
            "npu",
            "--tp-size",
            "1",
            "--page-size",
            "128",
            "--mem-fraction-static",
            "0.5",
            "--cuda-graph-max-bs-decode",
            "16",
            "--reasoning-parser",
            "inkling",
            "--tool-call-parser",
            "inkling",
            "--enable-multimodal",
        ]
        if _MODEL_REVISION:
            other_args.extend(["--revision", _MODEL_REVISION])
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def _post(self, path: str, payload: dict, timeout: int = 180) -> dict:
        r = requests.post(f"{self.base_url}{path}", json=payload, timeout=timeout)
        self.assertEqual(r.status_code, 200, f"{path} failed: {r.text[:500]}")
        return r.json()

    def test_1_basic_generation(self):
        for prompt in ["The capital of France is", "1 + 2 + 3 + 4 + 5 ="]:
            out = self._post(
                "/generate",
                {
                    "text": prompt,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 24},
                },
            )
            self.assertTrue(out["text"].strip(), f"Empty completion for {prompt!r}")

    def test_2_long_context_swa_and_prefix_cache(self):
        long_prefix = " ".join(
            [
                f"Section {i}: The quick brown fox jumps over the lazy dog number {i}."
                for i in range(1, 95)
            ]
        )
        payload = {
            "text": long_prefix + " Next:",
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 24},
            "return_logprob": True,
        }
        d1 = self._post("/generate", payload)
        d2 = self._post("/generate", payload)
        self.assertGreater(d1["meta_info"]["prompt_tokens"], 1024)
        self.assertEqual(d1["text"], d2["text"])

    def test_3_prefill_decode_logprob_consistency(self):
        long_prefix = " ".join(
            [
                f"Section {i}: The quick brown fox jumps over the lazy dog number {i}."
                for i in range(1, 95)
            ]
        )
        prompts = [
            "Explain synchronous vs asynchronous accelerator execution:",
            long_prefix[:2600] + " Summarize:",
            long_prefix + " Continue:",
        ]
        for idx, kp in enumerate(prompts):
            tag = f"[NPU_KL_{idx}_{int(time.time() * 1000) % 100000}] "
            gen = self._post(
                "/generate",
                {
                    "text": tag + kp,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 32},
                    "return_logprob": True,
                    "top_logprobs_num": 10,
                },
            )
            out_lps = gen["meta_info"]["output_token_logprobs"]
            out_tops = gen["meta_info"]["output_top_logprobs"]
            out_ids = [x[1] for x in out_lps]
            requests.post(f"{self.base_url}/flush_cache", timeout=30)
            pref = self._post(
                "/generate",
                {
                    "text": tag + kp + gen["text"],
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
                    "return_logprob": True,
                    "logprob_start_len": 0,
                    "top_logprobs_num": 10,
                },
            )
            in_lps = pref["meta_info"]["input_token_logprobs"][-len(out_ids) :]
            in_tops = pref["meta_info"]["input_top_logprobs"][-len(out_ids) :]
            kls = []
            for k in range(len(out_ids)):
                if in_lps[k] is None or in_lps[k][1] != out_ids[k]:
                    continue
                dt = {tid: lp for lp, tid, *_ in out_tops[k]}
                pt = {tid: lp for lp, tid, *_ in in_tops[k]}
                common = set(dt) & set(pt)
                if common:
                    zd = sum(math.exp(dt[t]) for t in common)
                    zp = sum(math.exp(pt[t]) for t in common)
                    kl_tok = sum(
                        (math.exp(dt[t]) / zd)
                        * (
                            math.log(math.exp(dt[t]) / zd)
                            - math.log(math.exp(pt[t]) / zp)
                        )
                        for t in common
                    )
                    kls.append(max(0.0, kl_tok))
            self.assertGreater(len(kls), 0)
            mean_kl = sum(kls) / len(kls)
            self.assertLess(mean_kl, 1e-2, f"Sample {idx} KL too high: {mean_kl}")

    def test_4_concurrent_isolation(self):
        long_prefix = " ".join(
            [
                f"Section {i}: The quick brown fox jumps over the lazy dog number {i}."
                for i in range(1, 60)
            ]
        )
        prompts = [
            "Hello world! Count: 1 2 3",
            "Explain matrix multiplication briefly:",
            long_prefix[:1800] + " Summary:",
            "def fib(n):\n",
            "The sum of 17 and 25 is",
            long_prefix[:3000] + " Continue:",
            "List 3 colors:",
            "Ascend NPU architecture uses",
        ]
        singles = [
            self._post(
                "/generate",
                {
                    "text": p,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 20},
                },
            )["text"]
            for p in prompts
        ]
        requests.post(f"{self.base_url}/flush_cache", timeout=30)
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [
                ex.submit(
                    self._post,
                    "/generate",
                    {
                        "text": p,
                        "sampling_params": {"temperature": 0.0, "max_new_tokens": 20},
                    },
                )
                for p in prompts
            ]
            concurrent = [f.result()["text"] for f in futs]
        matches = sum(a == b for a, b in zip(singles, concurrent))
        self.assertGreaterEqual(
            matches, len(prompts) - 1, f"Concurrent isolation {matches}/{len(prompts)}"
        )

    def test_5_reasoning_and_multimodal_vision(self):
        r_think = self._post(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": [
                    {"role": "user", "content": "What is 17 * 24? Think step by step."}
                ],
                "temperature": 0.0,
                "max_tokens": 64,
                "chat_template_kwargs": {"thinking": True},
            },
        )
        msg = r_think["choices"][0]["message"]
        produced = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
        self.assertTrue(produced.strip(), f"Empty thinking completion: {msg}")

        uri = _small_image_data_uri()
        r_txt = self._post(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": "Describe."}],
                "temperature": 0.0,
                "max_tokens": 32,
            },
        )
        r_img = self._post(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe."},
                            {"type": "image_url", "image_url": {"url": uri}},
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 32,
                "chat_template_kwargs": {"thinking": True},
            },
        )
        self.assertGreater(
            r_img["usage"]["prompt_tokens"],
            r_txt["usage"]["prompt_tokens"],
            "Image tokens were not consumed!",
        )


if __name__ == "__main__":
    unittest.main()
