"""Cover --disaggregation-enable-kv-checksum on the Ascend PD path.

Prefill computes an Adler-32 checksum over the KV pages it sends and decode
verifies it; ``SGLANG_TEST_DISAGG_KV_CHECKSUM_MISMATCH_PROB`` flips the expected
digest on the decode side so the verification path can be exercised on purpose.
"""

import unittest
from concurrent.futures import ThreadPoolExecutor

from sglang.test.ascend.npu_new_args_test_utils import NPU_PD_ARGS, NpuPDServerMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)

register_npu_ci(est_time=300, suite="nightly-test-4-npu-a3", nightly=True)
register_npu_ci(est_time=300, suite="nightly-acc-test-4-npu-a5", nightly=True)

PROMPTS = [
    "The capital of France is",
    "List three primary colors:",
    "Explain in two sentences why the sky is blue. " * 8,
]


class TestNpuPdKvChecksum(NpuPDServerMixin, PDDisaggregationServerBase):
    """Checksum on, no injected corruption: every request must complete."""

    extra_prefill_args = NPU_PD_ARGS + ["--disaggregation-enable-kv-checksum"]
    extra_decode_args = NPU_PD_ARGS + [
        "--disaggregation-enable-kv-checksum",
        "--num-reserved-decode-tokens",
        "64",
    ]
    # A real mismatch must abort the request, not raise inside the scheduler.
    decode_env_extra = {"SGLANG_IS_IN_CI": "false"}

    def test_checksum_and_allocation_policy_reported_by_both_roles(self):
        for url in (self.prefill_url, self.decode_url):
            with self.subTest(url=url):
                info = self.get_server_info(url)
                self.assertTrue(info["disaggregation_enable_kv_checksum"])
                # `early` is the only allocation policy Ascend accepts.
                self.assertEqual(
                    info["disaggregation_decode_allocation_policy"], "early"
                )

    def test_requests_complete_with_checksum(self):
        for prompt in PROMPTS:
            with self.subTest(prompt=prompt[:32]):
                response = self.generate(prompt)
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertTrue(body["text"])
                self.assertEqual(body["meta_info"]["completion_tokens"], 16)
        self.assert_engines_healthy()

    def test_concurrent_requests_complete(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            responses = list(executor.map(self.generate, PROMPTS * 2))
        for response in responses:
            self.assertEqual(response.status_code, 200, response.text)
        self.assert_engines_healthy()


class TestNpuPdKvChecksumMismatch(NpuPDServerMixin, PDDisaggregationServerBase):
    """Decode-side digest corruption must be caught and the request aborted."""

    extra_prefill_args = NPU_PD_ARGS + ["--disaggregation-enable-kv-checksum"]
    extra_decode_args = NPU_PD_ARGS + [
        "--disaggregation-enable-kv-checksum",
        "--num-reserved-decode-tokens",
        "64",
    ]
    mismatch_env = {
        "SGLANG_TEST_DISAGG_KV_CHECKSUM_MISMATCH_PROB": "1.0",
        "SGLANG_IS_IN_CI": "false",
    }
    prefill_env_extra = mismatch_env
    decode_env_extra = mismatch_env

    def test_mismatch_aborts_request_and_engines_survive(self):
        mismatches = 0
        for prompt in PROMPTS * 2:
            response = self.generate(prompt)
            self.assertIn(response.status_code, (200, 500), response.text)
            if response.status_code == 500:
                self.assertIn("KV checksum mismatch", response.text)
                mismatches += 1
        self.assertGreater(
            mismatches,
            0,
            "decode never rejected a corrupted KV checksum",
        )
        # A detected mismatch must not take either role down.
        self.assert_engines_healthy()


if __name__ == "__main__":
    unittest.main()
