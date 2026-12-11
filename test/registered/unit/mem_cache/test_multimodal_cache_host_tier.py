"""Two-level behaviour of the multimodal embedding cache.

An embedding too large for the device budget is kept in host RAM, so a later
request copies it over PCIe rather than re-running the vision tower. Everything
runs on CPU tensors: the elastic free-memory guard reports "cannot measure" off
device and falls back to the ceiling, which is the deterministic path.
"""

import torch

from sglang.srt.mem_cache.multimodal_cache import (
    EmbeddingResult,
    MultiModalStaticCache,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MIB = 1024 * 1024
WIDTH = 8192
BYTES_PER_TOKEN = WIDTH * 2
TOKENS_4K = 8160  # 127.5 MiB


def entry(size_mib: int, fill: float = 0.0) -> EmbeddingResult:
    tokens = max(1, size_mib * MIB // BYTES_PER_TOKEN)
    return EmbeddingResult(
        embedding=torch.full((tokens, WIDTH), fill, dtype=torch.bfloat16)
    )


class TestHostTier(CustomTestCase):
    def test_device_refused_entry_is_kept_in_host_ram(self):
        cache = MultiModalStaticCache(100 * MIB, host_max_size=512 * MIB)
        self.assertTrue(cache.set(b"4k", entry(127)))
        self.assertEqual(len(cache.mm_cache), 0)
        self.assertEqual(len(cache.host_cache), 1)
        self.assertTrue(cache.has(b"4k"))

    def test_host_hit_returns_the_data_on_the_host(self):
        cache = MultiModalStaticCache(100 * MIB, host_max_size=512 * MIB)
        cache.set(b"4k", entry(127, 3.0))
        hit = cache.get_single(b"4k")
        self.assertIsNotNone(hit)
        self.assertEqual(hit.embedding.device.type, "cpu")
        self.assertEqual(float(hit.embedding[0, 0]), 3.0)

    def test_cpu_view_spill_keeps_compact_storage(self):
        base = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        for view in (base[:4], base[:, ::2]):
            with self.subTest(shape=view.shape, stride=view.stride()):
                cache = MultiModalStaticCache(32, host_max_size=64)
                self.assertTrue(cache.set(b"view", EmbeddingResult(embedding=view)))

                stored = cache.host_cache[b"view"].embedding
                logical_size = view.numel() * view.element_size()
                self.assertEqual(stored.untyped_storage().nbytes(), logical_size)
                self.assertNotEqual(
                    stored.untyped_storage().data_ptr(),
                    view.untyped_storage().data_ptr(),
                )
                self.assertEqual(cache.host_size, logical_size)
                self.assertTrue(torch.equal(stored, view))

    def test_host_hit_does_not_promote_back_to_device(self):
        cache = MultiModalStaticCache(100 * MIB, host_max_size=512 * MIB)
        cache.set(b"4k", entry(127))
        cache.get_single(b"4k")
        self.assertEqual(len(cache.mm_cache), 0)
        self.assertEqual(cache.current_size, 0)

    def test_re_setting_a_host_entry_does_not_double_count_it(self):
        cache = MultiModalStaticCache(100 * MIB, host_max_size=512 * MIB)
        cache.set(b"4k", entry(127))
        first = cache.host_size
        self.assertTrue(cache.set(b"4k", entry(127)))
        self.assertEqual(cache.host_size, first)

    def test_eviction_from_a_full_device_budget_spills(self):
        cache = MultiModalStaticCache(100 * MIB, host_max_size=200 * MIB)
        for name, fill in ((b"a", 1.0), (b"b", 2.0), (b"c", 3.0)):
            cache.set(name, entry(40, fill))
        self.assertLessEqual(cache.current_size, cache.max_size)
        self.assertNotIn(b"a", cache.mm_cache)
        self.assertIn(b"a", cache.host_cache)
        self.assertEqual(float(cache.get_single(b"a").embedding[0, 0]), 1.0)

    def test_host_tier_bounds_itself(self):
        cache = MultiModalStaticCache(40 * MIB, host_max_size=200 * MIB)
        cache.set(b"x", entry(127))
        cache.set(b"y", entry(127))
        self.assertLessEqual(cache.host_size, cache.host_max_size)
        self.assertNotIn(b"x", cache.host_cache)
        self.assertIn(b"y", cache.host_cache)

    def test_entry_too_large_for_the_host_tier_is_refused(self):
        cache = MultiModalStaticCache(100 * MIB, host_max_size=64 * MIB)
        with self.assertLogs(
            "sglang.srt.mem_cache.multimodal_cache", level="WARNING"
        ) as logs:
            self.assertFalse(cache.set(b"4k", entry(127)))
        self.assertIsNone(cache.get_single(b"4k"))
        self.assertIn("host-RAM tier (64.0 MiB", "\n".join(logs.output))

    def test_without_a_host_tier_the_refusal_is_unchanged(self):
        cache = MultiModalStaticCache(100 * MIB)
        with self.assertLogs(
            "sglang.srt.mem_cache.multimodal_cache", level="WARNING"
        ) as logs:
            self.assertFalse(cache.set(b"4k", entry(127)))
        self.assertEqual(len(cache), 0)
        self.assertIn("SGLANG_VLM_CACHE_HOST_MB", "\n".join(logs.output))

    def test_free_and_clear_span_both_tiers(self):
        cache = MultiModalStaticCache(100 * MIB, host_max_size=512 * MIB)
        cache.set(b"1080p", entry(31))
        cache.set(b"4k", entry(127))
        self.assertEqual(len(cache), 2)
        self.assertTrue(cache.free(b"4k", None))
        self.assertTrue(cache.free(b"1080p", None))
        self.assertEqual(cache.host_size, 0)
        cache.set(b"4k", entry(127))
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.host_size, 0)


class TestHostTierWithElastic(CustomTestCase):
    def test_elastic_admits_and_the_next_entry_pushes_the_first_to_host(self):
        cache = MultiModalStaticCache(
            100 * MIB, elastic_ceiling=256 * MIB, host_max_size=512 * MIB
        )
        cache.set(b"first", entry(127))
        self.assertEqual(len(cache.mm_cache), 1)
        self.assertEqual(cache.host_size, 0)
        cache.set(b"second", entry(127))
        self.assertIn(b"second", cache.mm_cache)
        self.assertIn(b"first", cache.host_cache)
        self.assertGreater(cache.host_size, 0)

    def test_floor_eviction_spills_instead_of_dropping(self):
        cache = MultiModalStaticCache(
            100 * MIB, elastic_ceiling=400 * MIB, host_max_size=400 * MIB
        )
        cache.set(b"grown", entry(150))
        self.assertGreater(cache.max_size, cache.floor_size)
        self.assertTrue(cache._evict_to_floor())
        self.assertEqual(len(cache.mm_cache), 0)
        self.assertIsNotNone(cache.get_single(b"grown"))
        self.assertLessEqual(cache.max_size, cache.floor_size)

    def test_ceiling_below_the_entry_falls_back_to_the_host_tier(self):
        cache = MultiModalStaticCache(
            100 * MIB, elastic_ceiling=120 * MIB, host_max_size=512 * MIB
        )
        self.assertTrue(cache.set(b"4k", entry(127)))
        self.assertEqual(len(cache.mm_cache), 0)
        self.assertIn(b"4k", cache.host_cache)


if __name__ == "__main__":
    import unittest

    unittest.main()
