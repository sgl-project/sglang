# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Logical eviction must not charge SCALA's physical retirement delay twice."""

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.mem_cache.allocator.base import scala_ledger_of
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import evict_from_tree_cache
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
from sglang.srt.scala.tree_cache import ScalaUnifiedRadixCache
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestRadixEvictionQuarantine(CustomTestCase):
    def setUp(self):
        # check_decode_mem reads the speculative configuration.
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def make_cache(self, size, scala):
        allocator_class = (
            ScalaPagedTokenToKVPoolAllocator if scala else PagedTokenToKVPoolAllocator
        )
        allocator = allocator_class(
            size=size,
            page_size=64,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=allocator,
            page_size=64,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
            tree_core_backend=None if scala else "python",
        )
        if scala:
            allocator.scala_ledger = object()
            return ScalaUnifiedRadixCache(params)
        return UnifiedRadixCache(params)

    def key(self, token, length):
        return RadixKey(array("q", [token] * length))

    def insert(self, cache, token, length):
        allocator = cache.token_to_kv_pool_allocator
        value = allocator.alloc(length)
        self.assertIsNotNone(value)
        pages = tuple((value[::64] // 64).tolist())
        cache.insert(
            InsertParams(
                key=self.key(token, length),
                value=value,
                scala_pages=(pages if scala_ledger_of(allocator) is not None else None),
            )
        )
        return pages

    def match(self, cache, token, length):
        return cache.match_prefix(MatchPrefixParams(self.key(token, length)))

    def quarantine_credit(self, allocator):
        # What the eviction shortfall sees beyond what an allocation can take.
        return allocator.owner_available_size() - allocator.available_size()

    def test_prefill_eviction_then_decode_preserves_refresh_prefix(self):
        # Reduced real-model sequence: prefill's conservative extra page evicts
        # fill-0; the actual allocation fits without publishing its freed pages.
        for scala in (False, True):
            with self.subTest(scala=scala):
                cache = self.make_cache(6144, scala)
                allocator = cache.token_to_kv_pool_allocator
                evicted_pages = self.insert(cache, 50000, 1024)
                prefix_pages = self.insert(cache, 50001, 2048)
                evict_from_tree_cache(cache, 3072 + 64)
                self.assertIsNotNone(allocator.alloc(3072))
                self.assertEqual(allocator.available_size(), 0 if scala else 1024)

                req = SimpleNamespace(
                    rid="fill-2",
                    kv=ReqKvInfo(kv_committed_len=3072, kv_allocated_len=3072),
                    beam_group=None,
                )
                batch = ScheduleBatch(
                    reqs=[req],
                    token_to_kv_pool_allocator=allocator,
                    tree_cache=cache,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    device="cpu",
                )
                self.assertEqual(batch.check_decode_mem(), not scala)
                self.assertEqual(cache.evictable_size(), 2048)
                hit = self.match(cache, 50001, 2047)
                self.assertEqual(hit.device_prefix_len, 1984)
                hit_node = cache.resolve_node_handle(hit.last_device_node)
                self.assertEqual(
                    hit_node.component_data[ComponentType.FULL].lock_ref, 0
                )

                if scala:
                    self.assertEqual(
                        cache.path_scala_pages(hit.last_device_node), prefix_pages[:-1]
                    )
                    self.assertTrue(batch.needs_decode_mem_scala_retire())
                    self.assertIsNone(allocator.alloc(64))
                    allocator.retire_scala_pages(has_inflight_consumer=True)
                    # Repeated checks in either quarantine epoch must not evict
                    # again, nor make in-flight pages physically allocatable.
                    self.assertFalse(batch.check_decode_mem())
                    self.assertEqual(cache.evictable_size(), 2048)
                    self.assertIsNone(allocator.alloc(64))
                    allocator.retire_scala_pages(has_inflight_consumer=False)
                    self.assertTrue(batch.check_decode_mem())
                    self.assertEqual(allocator.scala_quarantined_size, 0)
                    self.assertEqual(allocator.available_size(), 1024)
                    reused = allocator.alloc(64)
                    self.assertIn(int(reused[0]) // 64, evicted_pages)
                    self.assertEqual(
                        cache.path_scala_pages(
                            self.match(cache, 50001, 2047).last_device_node
                        ),
                        prefix_pages[:-1],
                    )

    def test_partial_quarantine_evicts_only_remaining_logical_shortfall(self):
        for scala in (False, True):
            with self.subTest(scala=scala):
                cache = self.make_cache(256, scala)
                allocator = cache.token_to_kv_pool_allocator
                for token in range(10, 14):
                    self.insert(cache, token, 64)
                evict_from_tree_cache(cache, 64)
                evict_from_tree_cache(cache, 128)
                self.assertEqual(cache.evictable_size(), 128)
                self.assertEqual(self.match(cache, 12, 64).device_prefix_len, 64)
                self.assertEqual(allocator.available_size(), 0 if scala else 128)
                self.assertEqual(self.quarantine_credit(allocator), 128 if scala else 0)
                if scala:
                    self.assertEqual(allocator.scala_quarantined_size, 128)

    def test_one_allocation_shortfall_evicts_one_leaf_of_several(self):
        # An allocation-driven walk runs until the allocator can serve the
        # demand, not until a token count is evicted. A SCALA free raises no
        # physical availability, so only the quarantine credit stops the walk.
        for scala in (False, True):
            with self.subTest(scala=scala):
                cache = self.make_cache(512, scala)
                for token in range(10, 14):
                    self.insert(cache, token, 128)

                result = cache.evict_for_alloc(KVDemand(full_tokens=64))
                self.assertEqual(result.num_tokens_evicted, 128)
                self.assertEqual(cache.evictable_size(), 384)
                self.assertEqual(self.match(cache, 10, 128).device_prefix_len, 0)
                self.assertEqual(self.match(cache, 11, 128).device_prefix_len, 128)

                # The freed leaf already covers the same demand asked again.
                result = cache.evict_for_alloc(KVDemand(full_tokens=64))
                self.assertEqual(result.num_tokens_evicted, 0)
                self.assertEqual(cache.evictable_size(), 384)

    def test_prefill_budget_survives_logical_eviction_and_physical_retirement(self):
        # A quarantined page has already left Radix's evictable count. Losing
        # it from the logical budget as well can latch batch_is_full until an
        # unrelated request finishes, even after physical retirement completes.
        for scala in (False, True):
            with self.subTest(scala=scala):
                cache = self.make_cache(256, scala)
                allocator = cache.token_to_kv_pool_allocator
                self.insert(cache, 10, 128)
                self.insert(cache, 11, 128)
                adder = PrefillAdder(
                    page_size=allocator.page_size,
                    tree_cache=cache,
                    token_to_kv_pool_allocator=allocator,
                    running_batch=None,
                    estimator=DecodeTokenEstimator.fixed(1.0),
                    rem_input_tokens=256,
                    rem_chunk_tokens=None,
                )
                adder.memory_budget.total_offset = 64
                adder.memory_budget.current_offset = 32

                def reserve_pages(prefix_len, seq_len):
                    # The physical gate as the adder applies it: SCALA only.
                    return not adder._scala_admission or (
                        adder.memory_budget.reserve_pages(
                            prefix_len=prefix_len, seq_len=seq_len
                        )
                    )

                self.assertEqual(adder._scala_admission, scala)
                self.assertEqual(adder.rem_total_tokens, 192)
                self.assertEqual(adder.cur_rem_tokens, 224)
                evict_from_tree_cache(cache, 128)
                self.assertEqual(cache.evictable_size(), 128)
                self.assertEqual(adder.rem_total_tokens, 192)
                self.assertEqual(adder.cur_rem_tokens, 224)
                if scala:
                    # Logical credit never grants physical reuse before the
                    # immutable consumer retires, and must not evict again.
                    self.assertFalse(reserve_pages(0, 64))
                    self.assertTrue(adder.memory_budget.reclaim_pending)
                    self.assertIsNone(allocator.alloc(64))
                    self.assertEqual(cache.evictable_size(), 128)
                    allocator.retire_scala_pages(has_inflight_consumer=True)
                    self.assertEqual(adder.rem_total_tokens, 192)
                    self.assertIsNone(allocator.alloc(64))
                    allocator.retire_scala_pages(has_inflight_consumer=False)
                self.assertEqual(adder.rem_total_tokens, 192)
                self.assertEqual(adder.cur_rem_tokens, 224)
                self.assertTrue(reserve_pages(0, 64))
                self.assertIsNotNone(allocator.alloc(64))


if __name__ == "__main__":
    unittest.main()
