"""Accuracy of split-head Mooncake direct-linker reloads within and across TP sizes."""

import json
import unittest
from contextlib import contextmanager

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_radix_cache_kit import _random_suffixes
from sglang.test.kl_test_utils import (
    _extract_output_logprobs,
    _flush_cache,
    _generate,
    compare_kl_divergence,
)
from sglang.test.mooncake_utils import MooncakeTestServices
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    find_available_port,
    get_gpu_count,
    popen_launch_server,
    terminate_and_kill_process_tree,
    unified_radix_tree_server_env,
)

# Direct GPU transfers require an RDMA-capable runner even at TP=1.
register_cuda_ci(est_time=480, stage="extra-b", runner_config="4-gpu-h100")

MODEL = "Qwen/Qwen2.5-7B-Instruct"
PAGE_SIZE = 64
PREFIX_LEN = 12 * PAGE_SIZE
DECODE_LEN = 32


@contextmanager
def _store():
    # Objects outlive server restarts, but never leak into another test or retry.
    mooncake = MooncakeTestServices()
    try:
        mooncake.start()
        yield mooncake
    finally:
        mooncake.stop()


@contextmanager
def _server(mooncake, load_mode, tp_size=1):
    # At TP1, four KV heads split into two objects. A BF16 page is 3.5 MiB
    # (28 layers, K/V, 64 tokens, 4 heads, dim 128). With two or three
    # slots, 12 MiB fits one full page per slot, forcing repeated reuse.
    config = {
        "load_mode": load_mode,
        "prefetch_policy": "wait_complete",
        "linker_staging_mb": 12,
        "linker_load_threads": 2,
        "linker_load_layer_group": [4, 8],
    }
    base_url = f"http://127.0.0.1:{find_available_port(30000)}"
    process = popen_launch_server(
        MODEL,
        base_url,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=[
            "--tp-size",
            str(tp_size),
            "--attention-backend",
            "triton",
            "--enable-deterministic-inference",
            "--max-running-requests",
            "1",
            "--max-total-tokens",
            "4096",
            "--page-size",
            str(PAGE_SIZE),
            "--enable-cache-report",
            "--enable-unified-cache-external-linker",
            "--unified-cache-external-linker-config",
            json.dumps(config),
            "--hicache-storage-key-scheme",
            "unified",
            "--hicache-storage-head-partition",
            "2",
        ],
        env=unified_radix_tree_server_env("python", **mooncake.server_env()),
    )
    try:
        yield base_url
    finally:
        terminate_and_kill_process_tree(process, wait_timeout=60)


class TestMooncakeLinkerPageStaging(CustomTestCase):
    def test_prefetch(self):
        self._check_reload("prefetch")

    def test_layer_wise(self):
        self._check_reload("layer_wise")

    def _cold_prefill(self, base_url, prompt):
        (result,) = _generate(base_url, [prompt], 1)
        self.assertEqual(result["meta_info"]["cached_tokens"], 0)

    def _hit(self, base_url, prompt, tier):
        (result,) = _generate(base_url, [prompt], DECODE_LEN, return_logprob=True)
        meta = result["meta_info"]
        details = meta.get("cached_tokens_details") or {}
        self.assertEqual(meta["cached_tokens"], PREFIX_LEN, details)
        self.assertEqual(details.get(tier), PREFIX_LEN, details)
        self.assertEqual(len(result["output_ids"]), DECODE_LEN)
        self.assertEqual(len(meta["output_token_logprobs"]), DECODE_LEN)
        return result

    def _check_reload(self, load_mode):
        # Leave one uncached token so both hits compute the same suffix.
        prompt, filler = _random_suffixes(2, PREFIX_LEN + 1, seed=42)
        with _store() as mooncake, _server(mooncake, load_mode) as url:
            self._cold_prefill(url, prompt)
            device = self._hit(url, prompt, "device")
            _flush_cache(url)
            # Overwrite the old KV rows so a missing scatter cannot pass on stale data.
            self._cold_prefill(url, filler)
            _flush_cache(url)
            restored = self._hit(url, prompt, "storage")

        self.assertEqual(restored["output_ids"], device["output_ids"])
        self.assertEqual(
            _extract_output_logprobs(restored), _extract_output_logprobs(device)
        )

    @unittest.skipUnless(get_gpu_count() >= 2, "TP switch requires two GPUs")
    def test_cross_tp(self):
        # TP1 stages both objects; each TP2 rank reads/writes one directly.
        # Different prompts make the writer unambiguous in each direction.
        a, b = _random_suffixes(2, PREFIX_LEN + 1, seed=100)
        with _store() as mooncake:
            with _server(mooncake, "layer_wise", tp_size=1) as url:
                self._cold_prefill(url, a)
                _flush_cache(url)
            with _server(mooncake, "layer_wise", tp_size=2) as url:
                self._check_import(url, a, "TP1 -> TP2")
                self._cold_prefill(url, b)
                _flush_cache(url)
            with _server(mooncake, "layer_wise", tp_size=1) as url:
                self._check_import(url, b, "TP2 -> TP1")

    def _check_import(self, base_url, prompt, direction):
        restored = self._hit(base_url, prompt, "storage")
        # TP reductions can change BF16 logits and flip greedy choices. Score
        # the same continuation from scratch at the reader TP instead.
        tokens = restored["output_ids"]
        (fresh,) = _generate(
            base_url,
            [prompt + tokens],
            max_new_tokens=0,
            return_logprob=True,
            logprob_start_len=0,
        )
        meta = fresh["meta_info"]
        self.assertEqual(meta["cached_tokens"], 0)
        scored = meta["input_token_logprobs"][-DECODE_LEN:]
        self.assertEqual([entry[1] for entry in scored], tokens)
        compare_kl_divergence(
            [[entry[0] for entry in scored]],
            [_extract_output_logprobs(restored)],
            {MODEL: {"kl_div": 0.005}},
            MODEL,
            direction,
        )


if __name__ == "__main__":
    unittest.main()
