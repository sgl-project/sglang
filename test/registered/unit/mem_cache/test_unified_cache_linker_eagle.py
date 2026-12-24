import sys
import unittest
from array import array
from collections import defaultdict

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.kits.unified_radix_cache.config import (
    CacheConfig,
)
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
)
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=18, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small-amd")
from sglang.test.unified_cache_linker_utils import (
    _InMemoryUnifiedCacheLinker,
    _TreeCoreBackendTestMixin,
)


@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures need CUDA")
class TestUnifiedCacheLinkerPythonBackend(
    _TreeCoreBackendTestMixin, UnifiedRadixCacheFixtures, CustomTestCase
):
    def test_eagle_lookup_uses_bigram_tail_hashes(self):
        cfg = CacheConfig(
            page_size=2,
            is_eagle=True,
            kv_size=64,
            max_context_len=64,
        )
        self.cfg = cfg
        stored_keys = defaultdict(set)
        tokens = list(range(1, 10))

        producer, producer_allocator, producer_req_pool = build_fixture(cfg)
        producer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        producer.init_cache_linker(producer_linker)
        self._insert(producer, producer_allocator, producer_req_pool, tokens)
        self.assertEqual(len(producer_linker.offload_calls), 1)
        (kv_offload,) = producer_linker.offload_calls[0]
        self.assertEqual(len(kv_offload.keys), 4)
        producer_linker.complete_next_offload(True)
        producer.check_hicache_events()

        consumer, consumer_allocator, consumer_req_pool = build_fixture(cfg)
        consumer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        consumer.init_cache_linker(consumer_linker)
        consumer.write_through_threshold = sys.maxsize
        self._insert(
            consumer,
            consumer_allocator,
            consumer_req_pool,
            tokens[:5],
        )
        req = self._make_req(consumer_req_pool)
        lookup_key = RadixKey(array("q", tokens))

        match = consumer.match_prefix(MatchPrefixParams(key=lookup_key, req=req))

        self.assertTrue(lookup_key.is_bigram)
        self.assertEqual(match.device_prefix_len, 4)
        self.assertEqual(match.host_hit_length, 4)
        self.assertEqual(len(consumer_linker.lookup_calls), 1)
        _, transfers = consumer_linker.lookup_calls[0]
        (kv_lookup,) = transfers
        self.assertEqual(kv_lookup.keys, kv_offload.keys[2:])


class TestUnifiedCacheLinkerRustBackend(TestUnifiedCacheLinkerPythonBackend):
    tree_core_backend = "rust"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
