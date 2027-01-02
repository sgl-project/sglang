"""Unit tests for all-SWA RadixCache release semantics."""

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.allocator.swa import PureSWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictResult,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.pure_swa_radix_cache import PureSWARadixCache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeReqToTokenPool:
    def __init__(self, req_to_token):
        self.req_to_token = req_to_token

    def write(self, indices, values):
        self.req_to_token[indices] = values


class _FakeAllocator:
    """Rows routed to the full side are skipped: all-SWA has no full pool."""

    device = "cpu"
    storage = None
    # The pools take their rows from memories of their own.
    pools_share_memory = False

    def window_pool_names(self):
        return ("swa",)

    def window_available_size(self, sub_pool):
        return self.swa_available_size()

    def target_window_pool(self):
        return "swa"

    def get_kvcache(self):
        return SimpleNamespace(request_window=None)

    def __init__(self, page_size=1):
        self.page_size = page_size
        self.freed = []
        self.skipped = []
        self.window_freed = []

    def free_segment(self, indices, *, start_pos):
        self.freed.extend(indices.tolist())

    def free_segments(self, segments):
        for indices, start_pos in segments:
            self.free_segment(indices, start_pos=start_pos)

    def free_full_segments(self, segments):
        for indices, _ in segments:
            self.skipped.extend(indices.tolist())

    def free_swa_segment(self, indices, *, start_pos):
        self.window_freed.extend(indices.tolist())


def _make_cache(*, disable, num_tokens, page_size=1):
    req_to_token_pool = _FakeReqToTokenPool(
        torch.arange(num_tokens, dtype=torch.int64).unsqueeze(0)
    )
    allocator = _FakeAllocator(page_size)
    # The one window pool keeps the cache's 4-token window, as the cache
    # builder binds it.
    kv_storage_of(req_to_token_pool, allocator).bind_window_retention(4, None)
    return PureSWARadixCache(
        CacheInitParams(
            disable=disable,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=page_size,
            sliding_window_size=4,
        )
    )


class TestPureSWARadixCache(CustomTestCase):
    def test_finish_inserts_up_to_the_evict_floor_and_frees_the_rest(self):
        cache = _make_cache(disable=False, num_tokens=8)
        allocator = cache.token_to_kv_pool_allocator
        token_ids = array("q", range(8))
        req = SimpleNamespace(
            origin_input_ids=token_ids,
            output_ids=array("q"),
            full_untruncated_fill_ids=token_ids,
            extra_key=None,
            cache_salt=None,
            media_prefix_identity=None,
            _user_cache_salt=None,
            last_node=cache.root_node,
            lock=None,
            priority=0,
            bidir_prefix_len=-1,
            kv=ReqKvInfo(
                req_pool_idx=0,
                window_evict_floor=4,
                window_evicted_seqlens={"swa": 6},
            ),
        )

        cache.checkpoint(req, up_to=8)
        cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, 8)])
        cache.unlock(req.lock)

        # [0, 4) went into the tree; [4, 6) was window-evicted; [6, 8) is freed.
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(token_ids)))
        self.assertEqual(match.device_prefix_len, 4)
        self.assertEqual(allocator.freed, [6, 7])
        self.assertEqual(allocator.skipped, [4, 5])

    def test_finish_does_not_cache_window_evicted_slots_without_a_floor(self):
        cache = _make_cache(disable=False, num_tokens=8)
        allocator = cache.token_to_kv_pool_allocator
        token_ids = array("q", range(8))
        req = SimpleNamespace(
            origin_input_ids=token_ids[:4],
            output_ids=array("q", range(4, 8)),
            full_untruncated_fill_ids=token_ids,
            extra_key=None,
            cache_salt=None,
            _user_cache_salt=None,
            last_node=cache.root_node,
            lock=None,
            priority=0,
            kv=ReqKvInfo(req_pool_idx=0),
        )

        # The prompt is cached after prefill, so the tree owns [0, 4).
        cache.checkpoint(req, up_to=4)
        self.assertEqual(req.kv.cache_protected_len, 4)
        # Decode slides the window past [4, 6) and frees those slots.
        # Without a prefill-aware floor, window_evict_floor stays 0.
        req.kv.set_evicted_seqlen("swa", 6)

        cache.checkpoint(req, up_to=8)
        cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, 8)])
        cache.unlock(req.lock)

        # Only the prompt stays cached; the freed [4, 6) must not reenter the tree.
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(token_ids)))
        self.assertEqual(match.device_prefix_len, 4)
        self.assertEqual(cache.total_size(), 4)
        self.assertEqual(allocator.freed, [6, 7])
        self.assertEqual(allocator.skipped, [4, 5])

    def test_window_evicted_slots_are_not_shared_with_the_next_request(self):
        # Real pool and allocator: the window frees slots back to the allocator.
        # The next request must not get slots the tree still serves.
        size, window = 32, 2
        kv_pool = SWAKVPool(
            size=0,
            size_swa=size,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=4,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[],
            device="cpu",
        )
        allocator = PureSWATokenToKVPoolAllocator(
            size,
            page_size=1,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        pool = ReqToTokenPool(
            size=2, row_width=size, device="cpu", enable_memory_saver=False
        )
        kv_storage_of(pool, allocator).bind_window_retention(window, None)
        cache = PureSWARadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                sliding_window_size=window,
            )
        )
        token_ids = array("q", range(1, 12))
        pool.req_to_token[0, :11] = allocator.alloc(11)
        req = SimpleNamespace(
            origin_input_ids=token_ids[:4],
            output_ids=token_ids[4:],
            full_untruncated_fill_ids=token_ids,
            extra_key=None,
            cache_salt=None,
            _user_cache_salt=None,
            last_node=cache.root_node,
            lock=None,
            priority=0,
            kv=ReqKvInfo(req_pool_idx=0),
        )
        req.kv.kv_committed_len = req.kv.kv_allocated_len = 11

        # The prompt is cached, then decode retires window rows past it.
        cache.checkpoint(req, up_to=4)
        retire_window(req, 10, cache)
        self.assertGreater(req.kv.get_evicted_seqlen("swa"), req.kv.cache_protected_len)
        cache.checkpoint(req, up_to=11)
        cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, 11)])
        cache.unlock(req.lock)

        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(token_ids)))
        tree_slots = set(cache.path_device_indices(match.last_device_node).tolist())
        self.assertEqual(allocator.available_size() + cache.evictable_size(), size)
        # The next request takes every free slot; none may still belong to the tree.
        next_slots = set(allocator.alloc(allocator.available_size()).tolist())
        self.assertEqual(tree_slots & next_slots, set())


class TestDisabledPureSWARadixCache(CustomTestCase):
    def test_finished_req_skips_protected_prefix_and_evicted_range(self):
        cache = _make_cache(disable=True, num_tokens=10)
        allocator = cache.token_to_kv_pool_allocator
        token_ids = array("q", range(8))
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(token_ids)))
        req = SimpleNamespace(
            origin_input_ids=token_ids,
            output_ids=array("q"),
            full_untruncated_fill_ids=token_ids,
            extra_key=None,
            cache_salt=None,
            media_prefix_identity=None,
            _user_cache_salt=None,
            last_node=match.last_device_node,
            lock=cache.lock(match.last_device_node),
            priority=0,
            bidir_prefix_len=-1,
            kv=ReqKvInfo(
                req_pool_idx=0,
                cache_protected_len=2,
                window_evict_floor=3,
                window_evicted_seqlens={"swa": 6},
            ),
        )

        # protected 2, floor 3, cursor 6: [2, 3) and [6, 8) go back, [3, 6) is dead
        cache.checkpoint(req, up_to=8)
        cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, 8)])
        cache.unlock(req.lock)

        self.assertEqual(req.kv.cache_protected_len, 2)
        self.assertEqual(allocator.freed, [2, 6, 7])
        self.assertEqual(allocator.skipped, [3, 4, 5])
        self.assertEqual(cache.total_size(), 0)

    def test_window_eviction_frees_up_to_the_window(self):
        cache = _make_cache(disable=True, num_tokens=20, page_size=8)
        req = SimpleNamespace(kv=ReqKvInfo(req_pool_idx=0))

        retire_window(req, 20, cache)

        # pre_len 20 - window 4 = 16, page-aligned: [0, 16) slides out. A
        # prefix-sharing cache would keep max(window, page) and stop at 8.
        self.assertEqual(cache.token_to_kv_pool_allocator.window_freed, list(range(16)))
        self.assertEqual(req.kv.get_evicted_seqlen("swa"), 16)


class TestPureSWADecodeReclaim(CustomTestCase):
    def test_window_demand_evicts_from_the_single_pool(self):
        """A window demand (what a decode preallocation reclaims for) evicts
        from the one pool an all-SWA cache keeps, though the tree has no
        window slot."""
        cache = _make_cache(disable=False, num_tokens=16)
        evicted = []

        def evict(params):
            evicted.append(params)
            return EvictResult()

        cache.evict = evict
        allocator = cache.token_to_kv_pool_allocator
        allocator.swa_available_size = lambda: 2
        allocator.full_available_size = lambda: 2
        cache.evict_for_alloc(KVDemand(window_tokens={"swa": 6}))

        self.assertEqual(len(evicted), 1)
        self.assertEqual(evicted[0].num_tokens, 4)


if __name__ == "__main__":
    unittest.main()
