"""Mooncake direct linker on Kimi Linear (MLA + KDA, as Kimi-K3): an L3 hit decodes
bit-for-bit like a device hit."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_radix_cache_kit import _random_suffixes
from sglang.test.kl_test_utils import (
    _extract_output_logprobs,
    _flush_cache,
    _generate,
    get_input_ids,
)
from sglang.test.mooncake_utils import MooncakeTestServices
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    find_available_port,
    popen_launch_server,
    terminate_and_kill_process_tree,
    unified_radix_tree_server_env,
)

register_cuda_ci(
    est_time=64,
    stage="extra-b",
    # Direct GPU transfers require an RDMA-capable runner, even for TP=1.
    runner_config="4-gpu-h100",
)

_MODEL_PATH = "yujiepan/kimi-linear-tiny-random"

PAGE_SIZE = 64
TRACK_INTERVAL = 128
# A checkpoint boundary; requests end inside the next page so both hits stop here.
PREFIX_LEN = 1024


class TestKimiLinearUnifiedCacheLinker(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _MODEL_PATH
        cls.base_url = f"http://127.0.0.1:{find_available_port(30000)}"
        cls.mooncake = MooncakeTestServices()
        cls.addClassCleanup(cls.mooncake.stop)
        cls.mooncake.start()
        other_args = [
            "--trust-remote-code",
            "--attention-backend",
            "triton",
            "--linear-attn-backend",
            "triton",
            "--mamba-backend",
            "triton",
            "--page-size",
            str(PAGE_SIZE),
            "--mamba-radix-cache-strategy",
            "extra_buffer",
            "--mamba-track-interval",
            str(TRACK_INTERVAL),
            "--enable-deterministic-inference",
            "--mem-fraction-static",
            "0.6",
            "--max-running-requests",
            "1",
            "--enable-cache-report",
            "--enable-unified-cache-external-linker",
        ]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=unified_radix_tree_server_env("python", **cls.mooncake.server_env()),
        )
        cls.addClassCleanup(
            terminate_and_kill_process_tree, cls.process, wait_timeout=60
        )
        cls.input_ids = get_input_ids(
            tokenizer_path=cls.model, num_samples=4, trust_remote_code=True
        )

    def test_l3_hit_matches_device_hit(self):
        prompts = [list(ids[: PREFIX_LEN + 1]) for ids in self.input_ids]
        for ids in prompts:
            _generate(self.base_url, [ids], 1)
        requests = [
            prompt + suffix
            for prompt, suffix in zip(
                prompts, _random_suffixes(len(prompts), PAGE_SIZE - 1, seed=100)
            )
        ]

        run = lambda: [
            _generate(self.base_url, [ids], 32, return_logprob=True)[0]
            for ids in requests
        ]
        device_results = run()
        _flush_cache(self.base_url)
        l3_results = run()

        for device, l3 in zip(device_results, l3_results):
            for result, storage_tokens in ((device, 0), (l3, PREFIX_LEN)):
                meta = result["meta_info"]
                details = meta.get("cached_tokens_details") or {}
                self.assertEqual(meta["cached_tokens"], PREFIX_LEN)
                self.assertEqual(int(details.get("storage", 0)), storage_tokens)
            self.assertEqual(l3["output_ids"], device["output_ids"])
            self.assertEqual(
                _extract_output_logprobs(l3), _extract_output_logprobs(device)
            )

    def test_l3_short_extend_preserves_device_prefix(self):
        _flush_cache(self.base_url)
        prefix = list(self.input_ids[0][:PREFIX_LEN])
        _generate(self.base_url, [list(self.input_ids[0][: PREFIX_LEN + 1])], 1)
        suffix_a, suffix_b = _random_suffixes(2, 8, seed=200)
        short_req = prefix + suffix_a
        followup_req = prefix + suffix_b

        device_first = _generate(self.base_url, [short_req], 1, return_logprob=True)[0]
        device_second = _generate(
            self.base_url, [followup_req], 1, return_logprob=True
        )[0]
        for ref in (device_first, device_second):
            meta = ref["meta_info"]
            details = meta.get("cached_tokens_details") or {}
            self.assertEqual(meta["cached_tokens"], PREFIX_LEN)
            self.assertEqual(int(details.get("storage", 0)), 0)
        _flush_cache(self.base_url)

        l3_first = _generate(self.base_url, [short_req], 1, return_logprob=True)[0]
        preserved_second = _generate(
            self.base_url, [followup_req], 1, return_logprob=True
        )[0]

        for result, ref, storage_tokens in (
            (l3_first, device_first, PREFIX_LEN),
            (preserved_second, device_second, 0),
        ):
            meta = result["meta_info"]
            details = meta.get("cached_tokens_details") or {}
            self.assertEqual(meta["cached_tokens"], PREFIX_LEN)
            self.assertEqual(int(details.get("storage", 0)), storage_tokens)
            self.assertEqual(result["output_ids"], ref["output_ids"])
            self.assertEqual(
                _extract_output_logprobs(result), _extract_output_logprobs(ref)
            )


if __name__ == "__main__":
    unittest.main()
