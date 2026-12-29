import unittest

import requests
from transformers import AutoTokenizer

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_xpu_ci(est_time=360, suite="extra-scheduled-test-1-gpu-xpu")

# Natural-language prompt (>384 tokens so it spans multiple 128-token pages)
# rather than synthetic token-ID ranges, whose flat high-entropy distribution
# can flip greedy argmax on 1-ULP bf16 differences between cold and warm runs.
PROMPT_TEXT = (
    "You are a helpful assistant. Please summarize the key properties of "
    "relational databases, including ACID transactions, indexing with B-trees, "
    "query planning, normalization, and isolation levels. "
) * 14
FOLLOW_UP_TEXT = "\nNow list the four ACID properties in order: 1."
XPU_ARGS = ["--device", "xpu", "--attention-backend", "intel_xpu"]


class MambaRadixCacheXPUMixin:
    expected_page_size = 128
    expected_strategy = "extra_buffer"

    def _get_prompt_ids(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model)
        prompt = tokenizer.encode(PROMPT_TEXT)
        follow_up_suffix = tokenizer.encode(FOLLOW_UP_TEXT, add_special_tokens=False)
        return prompt, follow_up_suffix

    def _generate(self, input_ids):
        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {"max_new_tokens": 16, "temperature": 0},
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()

    def _flush(self):
        requests.post(self.base_url + "/flush_cache", timeout=30).raise_for_status()

    def test_radix_cache_layout(self):
        info = requests.get(self.base_url + "/server_info", timeout=30).json()
        self.assertFalse(info["disable_radix_cache"])
        self.assertEqual(info["page_size"], self.expected_page_size)
        self.assertEqual(info["mamba_radix_cache_strategy"], self.expected_strategy)

    def test_follow_up_turn_hits_cache_and_matches_cold_output(self):
        prompt, follow_up_suffix = self._get_prompt_ids()
        self._flush()
        first = self._generate(prompt)
        follow_up = prompt + first["output_ids"] + follow_up_suffix
        self._flush()
        cold = self._generate(follow_up)
        self._flush()
        self._generate(prompt)
        warm = self._generate(follow_up)
        self.assertGreater(warm["meta_info"]["cached_tokens"], 0)
        self.assertEqual(warm["output_ids"], cold["output_ids"])


class TestQwen35RadixCacheNoOverlapXPU(MambaRadixCacheXPUMixin, DefaultServerBase):
    model = "Qwen/Qwen3.5-0.8B"
    other_args = XPU_ARGS + ["--disable-overlap-schedule"]


class TestQwen35RadixCacheOverlapXPU(MambaRadixCacheXPUMixin, DefaultServerBase):
    model = "Qwen/Qwen3.5-0.8B"
    other_args = XPU_ARGS


class TestLfm2RadixCacheNoBufferXPU(MambaRadixCacheXPUMixin, DefaultServerBase):
    model = "LiquidAI/LFM2-350M"
    other_args = XPU_ARGS
    expected_page_size = 1
    expected_strategy = "no_buffer"


if __name__ == "__main__":
    unittest.main()
