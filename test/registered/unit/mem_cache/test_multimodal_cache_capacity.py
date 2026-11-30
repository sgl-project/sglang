"""Capacity reporting and admission for the multimodal embedding cache.

The numbers are pinned to a Qwen3-VL shape: 8160 visual tokens of 8192 dims at
2 B is 127.5 MiB for a 4K image, which does not fit the 100 MiB default budget.
"""

import torch

from sglang.srt.mem_cache.mm_cache_capacity import (
    EmbeddingCapacityView,
    estimate_bytes_per_token_from_model,
)
from sglang.srt.mem_cache.multimodal_cache import (
    EmbeddingResult,
    MultiModalStaticCache,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1024 * 1024
# Qwen3-VL-2B: merger out dim 2048 with three deepstack features, so the
# cached width is 2048 * (1 + 3) = 8192.
WIDTH = 8192
TOKENS_4K = 8160
TOKENS_1080P = 2010
BYTES_PER_TOKEN = WIDTH * 2


def embedding(tokens: int, fill: float = 0.0) -> EmbeddingResult:
    return EmbeddingResult(
        embedding=torch.full((tokens, WIDTH), fill, dtype=torch.bfloat16)
    )


class TestCapacityView(CustomTestCase):
    def test_budget_is_reported_in_visual_tokens(self):
        view = EmbeddingCapacityView(
            budget_bytes=100 * MIB, bytes_per_token=BYTES_PER_TOKEN
        )
        self.assertEqual(view.tokens_that_fit, 6400)
        line = view.format_lines("Qwen3-VL-2B")[0]
        self.assertIn("multimodal embedding cache budget is 100 MiB", line)
        self.assertIn("= 6400 visual tokens at 16384 bytes/token", line)

    def test_static_report_names_the_images_that_are_turned_away(self):
        view = EmbeddingCapacityView(
            budget_bytes=100 * MIB, bytes_per_token=BYTES_PER_TOKEN
        )
        lines = view.format_lines("Qwen3-VL-2B")
        self.assertEqual(len(lines), 2)
        self.assertIn("images larger than 6400 visual tokens are not cached", lines[1])
        self.assertIn("SGLANG_VLM_CACHE_SIZE_MB", lines[1])
        self.assertIn("SGLANG_VLM_CACHE_POLICY=elastic", lines[1])
        self.assertIn("reserved out of the KV cache", lines[1])

    def test_elastic_report_states_the_ceiling_and_the_reserve(self):
        view = EmbeddingCapacityView(
            budget_bytes=100 * MIB,
            bytes_per_token=BYTES_PER_TOKEN,
            policy="elastic",
            elastic_ceiling_bytes=256 * MIB,
        )
        lines = view.format_lines("Qwen3-VL-2B")
        self.assertEqual(len(lines), 1)
        self.assertIn("elastic policy: grows on demand up to 256 MiB", lines[0])
        self.assertIn("free-VRAM reserve 512 MiB", lines[0])

    def test_host_tier_is_reported_only_when_enabled(self):
        off = EmbeddingCapacityView(
            budget_bytes=100 * MIB, bytes_per_token=BYTES_PER_TOKEN
        )
        self.assertFalse(any("host-RAM" in line for line in off.format_lines()))
        on = EmbeddingCapacityView(
            budget_bytes=100 * MIB,
            bytes_per_token=BYTES_PER_TOKEN,
            host_budget_bytes=512 * MIB,
        )
        host_line = on.format_lines()[-1]
        self.assertIn("host-RAM spill tier is 512 MiB", host_line)
        self.assertIn("SGLANG_VLM_CACHE_HOST_MB", host_line)

    def test_width_is_unknown_before_the_first_request(self):
        view = EmbeddingCapacityView(budget_bytes=100 * MIB, bytes_per_token=None)
        self.assertIsNone(view.tokens_that_fit)
        self.assertIn("unknown before the first request", view.format_lines()[0])

    def test_estimate_reads_the_deepstack_expanded_width(self):
        class Visual:
            out_hidden_size = WIDTH
            dtype = torch.bfloat16

        class Model:
            visual = Visual()

        self.assertEqual(estimate_bytes_per_token_from_model(Model()), BYTES_PER_TOKEN)

    def test_estimate_is_none_without_a_hint(self):
        class Model:
            pass

        self.assertIsNone(estimate_bytes_per_token_from_model(Model()))


class TestRefusalReporting(CustomTestCase):
    def test_4k_image_is_refused_at_the_default_budget(self):
        cache = MultiModalStaticCache(100 * MIB)
        with self.assertLogs("sglang.srt.mem_cache.multimodal_cache", level="WARNING"):
            self.assertFalse(cache.set(b"4k", embedding(TOKENS_4K)))
        self.assertIsNone(cache.get_single(b"4k"))
        # The width is still learned from a refused entry: the message needs it.
        self.assertEqual(cache.bytes_per_token, BYTES_PER_TOKEN)

    def test_warning_states_the_real_size_and_the_budget_that_would_admit_it(self):
        cache = MultiModalStaticCache(100 * MIB)
        with self.assertLogs(
            "sglang.srt.mem_cache.multimodal_cache", level="WARNING"
        ) as logs:
            cache.set(b"4k", embedding(TOKENS_4K))
        message = "\n".join(logs.output)
        self.assertIn("8160 visual tokens", message)
        self.assertIn("needs 127.5 MiB", message)
        self.assertIn("holds at most 6400 tokens", message)
        self.assertIn("SGLANG_VLM_CACHE_SIZE_MB to at least 128", message)
        self.assertIn("SGLANG_VLM_CACHE_HOST_MB", message)

    def test_256_mib_budget_admits_the_same_image(self):
        cache = MultiModalStaticCache(256 * MIB)
        self.assertTrue(cache.set(b"4k", embedding(TOKENS_4K)))
        self.assertIsNotNone(cache.get_single(b"4k"))

    def test_1080p_image_fits_the_default_budget(self):
        cache = MultiModalStaticCache(100 * MIB)
        self.assertTrue(cache.set(b"1080p", embedding(TOKENS_1080P)))
        self.assertIsNotNone(cache.get_single(b"1080p"))

    def test_refusal_is_reported_once_per_token_width(self):
        cache = MultiModalStaticCache(100 * MIB)
        with self.assertLogs(
            "sglang.srt.mem_cache.multimodal_cache", level="WARNING"
        ) as logs:
            cache.set(b"4k-a", embedding(TOKENS_4K))
            cache.set(b"4k-b", embedding(TOKENS_4K))
        self.assertEqual(len(logs.output), 1)


class TestAdmissionSemanticsUnchanged(CustomTestCase):
    def test_combined_hash_resolves(self):
        cache = MultiModalStaticCache(64 * MIB)
        key = b"key-a"
        cache.set(cache.combine_hashes([key]), embedding(1, 17.0))
        self.assertIsNotNone(cache.get([key]))

    def test_lru_evicts_the_oldest_entry(self):
        cache = MultiModalStaticCache(100)
        for name in (b"a", b"b", b"c"):
            cache.set(name, EmbeddingResult(embedding=torch.zeros(10)))
        self.assertIsNone(cache.get_single(b"a"))
        self.assertIsNotNone(cache.get_single(b"b"))
        self.assertIsNotNone(cache.get_single(b"c"))

    def test_free_and_clear_keep_the_accounting_consistent(self):
        cache = MultiModalStaticCache(1000)
        cache.set(b"a", EmbeddingResult(embedding=torch.zeros(10)))
        self.assertEqual(cache.current_size, 40)
        self.assertTrue(cache.free(b"a", None))
        self.assertEqual(cache.current_size, 0)
        self.assertFalse(cache.free(b"a", None))
        cache.set(b"b", EmbeddingResult(embedding=torch.zeros(10)))
        cache.clear()
        self.assertEqual(cache.current_size, 0)
        self.assertEqual(len(cache), 0)

    def test_refused_entry_does_not_evict_resident_entries(self):
        cache = MultiModalStaticCache(100)
        cache.set(b"small", EmbeddingResult(embedding=torch.zeros(10)))
        self.assertFalse(
            cache.set(b"huge", EmbeddingResult(embedding=torch.zeros(1000)))
        )
        self.assertIsNotNone(cache.get_single(b"small"))

    def test_admitted_slice_is_cloned(self):
        cache = MultiModalStaticCache(1000)
        source = torch.zeros(100)
        cache.set(b"view", EmbeddingResult(embedding=source[:10]))
        cached = cache.get_single(b"view")
        self.assertNotEqual(cached.embedding.data_ptr(), source.data_ptr())


if __name__ == "__main__":
    import unittest

    unittest.main()
