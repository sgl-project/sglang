"""Cover --disaggregation-decode-radix-cache-prompt-only on the Ascend PD path.

With the flag, decode keeps only the prompt KV that prefill sent: the KV decode
computes for output tokens is freed when the request finishes, so a later turn
receives those tokens' KV from prefill again and its outputs match a decode
without the radix cache.
"""

import unittest

import requests

from sglang.test.ascend.npu_new_args_test_utils import NPU_PD_ARGS, NpuPDServerMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)

register_npu_ci(est_time=300, suite="nightly-test-4-npu-a3", nightly=True)
register_npu_ci(est_time=300, suite="nightly-acc-test-4-npu-a5", nightly=True)

FIRST_PROMPT = "The capital of France is"


class TestNpuPdDecodeRadixCachePromptOnly(NpuPDServerMixin, PDDisaggregationServerBase):
    extra_prefill_args = NPU_PD_ARGS
    extra_decode_args = NPU_PD_ARGS + [
        "--num-reserved-decode-tokens",
        "64",
        "--disaggregation-decode-enable-radix-cache",
        "--disaggregation-decode-radix-cache-prompt-only",
    ]

    def _two_turns(self):
        first = self.generate(FIRST_PROMPT)
        self.assertEqual(first.status_code, 200, first.text)
        first_text = first.json()["text"]
        second = self.generate(FIRST_PROMPT + first_text)
        self.assertEqual(second.status_code, 200, second.text)
        return first_text, second.json()["text"]

    def test_flags_reported_by_decode(self):
        info = self.get_server_info(self.decode_url)
        self.assertTrue(info["disaggregation_decode_enable_radix_cache"])
        self.assertTrue(info["disaggregation_decode_radix_cache_prompt_only"])
        # Prefill keeps its own default cache configuration.
        prefill_info = self.get_server_info(self.prefill_url)
        self.assertFalse(prefill_info["disaggregation_decode_radix_cache_prompt_only"])

    def test_repeated_prompt_is_served_consistently(self):
        first = self.generate(FIRST_PROMPT)
        second = self.generate(FIRST_PROMPT)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(first.json()["text"], second.json()["text"])

    def test_multi_turn_output_does_not_depend_on_decode_cache(self):
        # Warm the decode radix cache with one two-turn conversation, then drop
        # the cache and repeat it: prompt-only decode must give the same tokens
        # in both runs, because output KV is never reused from decode.
        warm_first, warm_second = self._two_turns()
        response = requests.post(self.decode_url + "/flush_cache", timeout=60)
        self.assertEqual(response.status_code, 200, response.text)
        cold_first, cold_second = self._two_turns()
        self.assertEqual(warm_first, cold_first)
        self.assertEqual(warm_second, cold_second)
        self.assert_engines_healthy()

    def test_output_token_kv_is_freed_from_the_decode_cache(self):
        # Greedy outputs match whether or not output KV is reused, so compare
        # the cache hits instead: turn 2 shares FIRST_PROMPT plus turn 1's
        # output, but only FIRST_PROMPT can be a hit because the output KV was
        # freed when turn 1 finished. A server that kept it would hit the
        # whole shared prefix.
        first = self.generate(FIRST_PROMPT)
        self.assertEqual(first.status_code, 200, first.text)
        first_body = first.json()
        second = self.generate(FIRST_PROMPT + first_body["text"])
        self.assertEqual(second.status_code, 200, second.text)
        cached = second.json()["meta_info"]["cached_tokens"]
        self.assertGreater(cached, 0, "decode radix cache never hit")
        self.assertLessEqual(
            cached,
            first_body["meta_info"]["prompt_tokens"],
            "decode reused output-token KV despite "
            "--disaggregation-decode-radix-cache-prompt-only",
        )


if __name__ == "__main__":
    unittest.main()
