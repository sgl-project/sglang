"""Exercise the real BF16 decoder through chat, decode graphs and prefix reuse."""

import re
import unittest

import requests
from prometheus_client.parser import text_string_to_metric_families

from sglang.srt.hf_transformers import get_tokenizer
from sglang.srt.state_capturer.routed_experts import (
    extract_routed_experts_from_meta_info,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_cuda_ci(est_time=500, stage="nightly", runner_config="1-gpu-large")

MODEL = "soketlabs/EKA-1"
SERVER_ARGS = [
    "--dtype",
    "bfloat16",
    "--tp-size",
    "1",
    "--context-length",
    "8192",
    "--max-running-requests",
    "8",
    "--max-mamba-cache-size",
    "40",
    "--enable-metrics",
]


def _flush_cache(base_url):
    response = requests.post(
        base_url + "/flush_cache", params={"timeout": 10}, timeout=30
    )
    response.raise_for_status()


def _decode_passes(base_url, mode):
    response = requests.get(base_url + "/metrics", timeout=30)
    response.raise_for_status()
    return sum(
        sample.value
        for metric in text_string_to_metric_families(response.text)
        for sample in metric.samples
        if sample.name == "sglang:cuda_graph_passes_total"
        and sample.labels.get("mode") == mode
    )


class TestEkaV1Server(DefaultServerBase):
    model = MODEL
    other_args = [
        *SERVER_ARGS,
        "--enable-return-routed-experts",
        "--chunked-prefill-size",
        "128",
        "--cuda-graph-max-bs-decode",
        "8",
    ]

    def test_chat(self):
        response = requests.post(
            self.base_url + "/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": "What is 17 + 25?"}],
                "temperature": 0,
                "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=120,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        numbers = re.findall(r"[+-]?(?:\d*\.)?\d+", content.replace(",", ""))
        self.assertTrue(numbers, content)
        self.assertEqual(float(numbers[-1]), 42, content)

    def test_hybrid_prefix_reuse(self):
        _flush_cache(self.base_url)
        payload = {
            "text": "The capital of France is Paris. " * 40
            + "The capital of France is",
            "return_routed_experts": True,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": 3,
                "ignore_eos": True,
            },
        }

        def generate():
            response = requests.post(
                self.base_url + "/generate", json=payload, timeout=120
            )
            response.raise_for_status()
            return response.json()

        before = _decode_passes(self.base_url, "decode_cuda_graph")
        cold = generate()
        self.assertGreater(_decode_passes(self.base_url, "decode_cuda_graph"), before)
        warm = generate()
        self.assertEqual(cold["meta_info"]["cached_tokens"], 0)
        self.assertGreaterEqual(warm["meta_info"]["cached_tokens"], 128)
        self.assertGreater(len(cold["output_ids"]), 0)
        self.assertEqual(cold["output_ids"], warm["output_ids"])
        # Layer 1 is the first MoE layer. Check both prefill and decode.
        routes = extract_routed_experts_from_meta_info(cold).reshape(-1, 52, 6)
        for selected in (routes[0, 1], routes[-1, 1]):
            self.assertEqual(len(set(selected)), 6)


class TestEkaV1Deterministic(DefaultServerBase):
    model = MODEL
    server_env = {"SGLANG_TEST_RETRACT": "1", "SGLANG_TEST_RETRACT_INTERVAL": "5"}
    other_args = [
        *SERVER_ARGS,
        "--enable-deterministic-inference",
        "--chunked-prefill-size",
        "256",
        "--cuda-graph-max-bs-decode",
        "4",
    ]

    def _generate(self, prompts, count):
        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": prompts,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": count,
                    "ignore_eos": True,
                },
                "return_logprob": True,
                "logprob_start_len": -1,
                "top_logprobs_num": 3,
            },
            timeout=120,
        )
        response.raise_for_status()
        rows = response.json()
        self.assertEqual(len(rows), len(prompts))
        for row in rows:
            self.assertEqual(len(row["output_ids"]), count)
            scores = row["meta_info"]["output_top_logprobs"]
            self.assertEqual([len(top) for top in scores], [3] * count)
        return rows

    def test_graph_fallback(self):
        tokenizer = get_tokenizer(self.model)
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                add_generation_prompt=True,
                return_dict=False,
            )
            for question in (
                "தமிழ்நாட்டின் தலைநகரம் எது?",
                "What is the capital city of Italy?",
            )
        ]
        # Token 14 must match across the graph limit and after retraction.
        before = _decode_passes(self.base_url, "decode_cuda_graph")
        solo = [self._generate([prompt], 17)[0] for prompt in prompts]
        self.assertGreater(_decode_passes(self.base_url, "decode_cuda_graph"), before)
        before = _decode_passes(self.base_url, "decode_none")
        batch = self._generate(prompts * 4, 17)
        self.assertGreater(_decode_passes(self.base_url, "decode_none"), before)
        self.assertTrue(any(row["meta_info"]["num_retractions"] for row in batch))
        for expected, row in zip(solo * 4, batch, strict=True):
            self._assert_same_generation(expected, row)

    def test_reuse_only_prompt_checkpoints(self):
        _flush_cache(self.base_url)
        # Prefill can save token 128. Only decode can cross the 256 boundary.
        seed = [1] + [42] * 249
        donor = self._generate([seed], 8)[0]
        prompt = seed + donor["output_ids"][:7]
        warm = self._generate([prompt], 6)[0]
        self.assertEqual(warm["meta_info"]["cached_tokens"], 128)
        _flush_cache(self.base_url)
        cold = self._generate([prompt], 6)[0]
        self.assertEqual(cold["meta_info"]["cached_tokens"], 0)
        self._assert_same_generation(cold, warm)

    def _assert_same_generation(self, left, right):
        self.assertEqual(left["output_ids"], right["output_ids"])
        self.assertEqual(
            left["meta_info"]["output_top_logprobs"],
            right["meta_info"]["output_top_logprobs"],
        )


if __name__ == "__main__":
    unittest.main()
