"""
Unit tests for the RadixCache implementation.

This module tests the core functionality of RadixCache, RadixKey, and TreeNode
following SGLang testing patterns.

Test Coverage:
- RadixKey: token ID management, slicing, iteration, representation
- TreeNode: node properties, reference counting, hash values
- RadixCache: insert/match operations, eviction, page alignment, error handling
- Cache events and request handling
- Boundary conditions with parameterized testing

Usage:
    python test_radix_cache_unit.py
    python -m pytest test_radix_cache_unit.py -v
    python -m pytest test_radix_cache_unit.py::TestRadixCache::test_insert_basic
"""

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

# CPU-based unit test, runs quickly on any GPU runner
register_cuda_ci(est_time=16, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=5, suite="base-b-test-1-gpu-small-amd")

import random
import unittest
import unittest.mock
from array import array
from types import SimpleNamespace

import msgspec
import torch

from sglang.srt.disaggregation.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    StorageMedium,
)
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    EvictResult,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.events import KVCacheEventRecorder, LoRANameTable
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode
from sglang.srt.utils import get_device
from sglang.test.test_utils import CustomTestCase

# Test constants
DEFAULT_PAGE_SIZE = 4


class TestKVCacheEventQueue(unittest.TestCase):
    def test_coalescing_preserves_request_salt_presence(self):
        for first, second in ((msgspec.UNSET, None), (None, "tenant-a")):
            queue = KVCacheEventRecorder(enabled=True, page_size=2)
            a, b = self._store(1, None), self._store(2, 1)
            a.request_cache_salt, b.request_cache_salt = first, second
            queue.enqueue(a)
            queue.enqueue(b)
            self.assertEqual(len(queue.take()), 2)

    @staticmethod
    def _store(
        block_hash: int,
        parent_block_hash: int | None,
        *,
        block_size: int = 2,
        medium: StorageMedium = StorageMedium.GPU,
        lora_id: int | None = None,
        cache_salt: str | None = None,
        session_id: str | None = None,
    ) -> BlockStored:
        return BlockStored(
            block_hashes=[block_hash],
            parent_block_hash=parent_block_hash,
            token_ids=[block_hash, block_hash + 1][:block_size],
            block_size=block_size,
            lora_id=lora_id,
            medium=medium,
            cache_salt=cache_salt,
            session_id=session_id,
        )

    def test_enqueue_coalesces_compatible_stores(self):
        queue = KVCacheEventRecorder(enabled=True, page_size=DEFAULT_PAGE_SIZE)
        queue.enqueue(self._store(1, None))
        queue.enqueue(self._store(2, 1))

        events = queue.take()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].block_hashes, [1, 2])
        self.assertEqual(events[0].parent_block_hash, None)
        self.assertEqual(events[0].token_ids, [1, 2, 2, 3])

    def test_enqueue_coalesces_compatible_removes(self):
        queue = KVCacheEventRecorder(enabled=True, page_size=DEFAULT_PAGE_SIZE)
        queue.enqueue(BlockRemoved(block_hashes=[1], medium=StorageMedium.GPU))
        queue.enqueue(BlockRemoved(block_hashes=[2, 3], medium=StorageMedium.GPU))

        events = queue.take()
        self.assertEqual(len(events), 1)
        self.assertIsInstance(events[0], BlockRemoved)
        self.assertEqual(events[0].block_hashes, [1, 2, 3])

    def test_enqueue_preserves_fusion_boundaries(self):
        incompatible_stores = [
            self._store(2, 1, medium=StorageMedium.CPU),
            self._store(3, 1, lora_id=1),
            self._store(4, 1, block_size=1),
            self._store(5, None),
        ]
        for incoming in incompatible_stores:
            queue = KVCacheEventRecorder(enabled=True, page_size=DEFAULT_PAGE_SIZE)
            queue.enqueue(self._store(1, None))
            queue.enqueue(incoming)
            self.assertEqual(len(queue.take()), 2)

        queue = KVCacheEventRecorder(enabled=True, page_size=DEFAULT_PAGE_SIZE)
        queue.enqueue(self._store(1, None))
        queue.enqueue(BlockRemoved(block_hashes=[1], medium=StorageMedium.GPU))
        queue.enqueue(AllBlocksCleared())
        queue.enqueue(self._store(2, None))
        self.assertEqual(len(queue.take()), 4)

        queue = KVCacheEventRecorder(enabled=True, page_size=DEFAULT_PAGE_SIZE)
        queue.enqueue(BlockRemoved(block_hashes=[1], medium=StorageMedium.GPU))
        queue.enqueue(BlockRemoved(block_hashes=[2], medium=StorageMedium.CPU))
        self.assertEqual(len(queue.take()), 2)

        queue = KVCacheEventRecorder(enabled=True, page_size=DEFAULT_PAGE_SIZE)
        queue.enqueue(self._store(1, None, cache_salt="tenant-a"))
        queue.enqueue(self._store(2, 1, cache_salt="tenant-b"))
        self.assertEqual(len(queue.take()), 2)

        queue = KVCacheEventRecorder(enabled=True, page_size=DEFAULT_PAGE_SIZE)
        queue.enqueue(self._store(1, None, session_id="session-a"))
        queue.enqueue(self._store(2, 1, session_id="session-b"))
        self.assertEqual(len(queue.take()), 2)


class TestLoRANameTable(unittest.TestCase):
    def test_resolves_the_lora_id_suffix_of_extra_key(self):
        lora_id = "0123456789abcdef0123456789abcdef"
        table = LoRANameTable()
        table.register(lora_id=lora_id, lora_name="adapter-a")

        # Req adds lora_id to the end of the extra_key from the caller.
        self.assertEqual(table.resolve("tenant-" + lora_id), "adapter-a")
        self.assertIsNone(table.resolve("tenant-" + "f" * 32))


class TestRadixKey(unittest.TestCase):
    """Test cases for RadixKey class."""

    def test_request_salt_survives_key_views_without_changing_matching(self):
        for salt in (None, "tenant-a"):
            for bigram in (False, True):
                with self.subTest(salt=salt, bigram=bigram):
                    req = SimpleNamespace(
                        extra_key="adapter-a",
                        cache_salt="sglang-mm-v1:internal",
                        _user_cache_salt=salt,
                        media_prefix_identity=None,
                    )
                    key = RadixKey.from_req(
                        req, array("q", range(7)), is_bigram=bigram, limit=5
                    )
                    self.assertEqual(
                        (key.extra_key, key.is_bigram, key.limit),
                        ("adapter-a", bigram, 5),
                    )
                    self.assertEqual(list(key.raw_token_ids()), [0, 1, 2, 3, 4])
                    query = RadixKey(
                        key.raw_token_ids(),
                        extra_key=req.extra_key,
                        cache_salt=req.cache_salt,
                        is_bigram=bigram,
                    )
                    self.assertEqual(key.match(query), len(key))
                    for view in (key, key[1:], key[:0], key.page_aligned(2)):
                        self.assertEqual(view.request_cache_salt, salt)
                        self.assertEqual(view.cache_salt, req.cache_salt)
                    self.assertEqual(query.request_cache_salt, req.cache_salt)

    def test_init_with_extra_key(self):
        """Test initialization with extra_key."""
        token_ids = [1, 2, 3]
        extra_key = "test_key"
        key = RadixKey(array("q", token_ids), extra_key)
        self.assertEqual(list(key.token_ids), token_ids)
        self.assertEqual(key.extra_key, extra_key)

    def test_len_and_iter(self):
        """Test __len__ and __iter__ methods."""
        test_cases = [
            ([1, 2, 3], 3),
            ([], 0),
            ([42], 1),
        ]

        for tokens, expected in test_cases:
            with self.subTest(tokens=tokens):
                key = RadixKey(array("q", tokens))
                self.assertEqual(len(key), expected)
                self.assertEqual(list(key), tokens)

    def test_getitem_int(self):
        """Test __getitem__ with int index."""
        test_cases = [
            ([10, 20, 30], 0, [10]),
            ([10, 20, 30], -1, [30]),
            ([10, 20, 30], 2, [30]),
        ]

        for tokens, index, expected in test_cases:
            with self.subTest(tokens=tokens, index=index):
                key = RadixKey(array("q", tokens))
                result = key[index]
                self.assertIsInstance(result, RadixKey)
                self.assertEqual(list(result.token_ids), expected)

    def test_getitem_slice(self):
        """Test __getitem__ with slice and edge cases."""
        key = RadixKey(array("q", [1, 2, 3, 4, 5]), "extra")

        # Basic slice
        sliced = key[1:4]
        self.assertIsInstance(sliced, RadixKey)
        self.assertEqual(list(sliced.token_ids), [2, 3, 4])
        self.assertEqual(sliced.extra_key, "extra")

        # Edge cases
        self.assertEqual(list(key[2:2].token_ids), [])  # Empty slice
        self.assertEqual(list(key[:].token_ids), [1, 2, 3, 4, 5])  # Full slice

    def test_cache_salt_is_preserved_by_slicing(self):
        key = RadixKey(
            array("q", [1, 2, 3, 4]),
            extra_key="classification",
            cache_salt="tenant-a",
        )
        sliced = key[1:3]
        self.assertEqual(sliced.extra_key, "classification")
        self.assertEqual(sliced.cache_salt, "tenant-a")

    def test_getitem_invalid_index(self):
        """Test __getitem__ with invalid indices."""
        key = RadixKey(array("q", [1, 2, 3]))
        with self.assertRaises(IndexError):
            _ = key[10]  # Out of bounds

    def _assert_match(self, a, b, page_size, expected, is_bigram=False):
        key_a = RadixKey(array("q", a), is_bigram=is_bigram)
        key_b = RadixKey(array("q", b), is_bigram=is_bigram)
        self.assertEqual(key_a.match(key_b, page_size=page_size), expected)

    def test_match_page_size_1(self):
        """match() with page_size=1: full, partial, none, prefix, and empty keys."""
        self._assert_match([1, 2, 3, 4], [1, 2, 3, 4], 1, 4)  # identical
        self._assert_match([1, 2, 3, 4], [1, 2, 9, 9], 1, 2)  # diverge at index 2
        self._assert_match([9, 2, 3], [1, 2, 3], 1, 0)  # diverge at index 0
        self._assert_match([1, 2, 3, 4], [1, 2, 3], 1, 3)  # other is a prefix
        self._assert_match([], [1, 2], 1, 0)  # empty self
        self._assert_match([1, 2], [], 1, 0)  # empty other
        self._assert_match([], [], 1, 0)  # both empty

    def test_match_page_size_gt_1_rounds_down(self):
        """match() with page_size>1 rounds the shared length down to a page."""
        self._assert_match([1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 9, 8], 4, 4)
        self._assert_match(
            [1, 2, 3, 4], [1, 9, 3, 4], 4, 0
        )  # diverge inside first page
        self._assert_match([1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 9, 6, 7, 8], 4, 4)
        self._assert_match([1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 8], 4, 8)
        self._assert_match([1, 2, 3], [1, 2, 3], 4, 0)  # shorter than one page

    def test_match_long_keys_exponential_search(self):
        """Deep divergences exercise the doubling gallop windows + binary search.

        ``base`` has distinct values, so flipping one position diverges the prefix
        exactly there; the shared length is that index rounded down to the page.
        """
        base = list(range(2000))
        for div in (1, 2, 63, 64, 65, 127, 128, 511, 512, 513, 1234, 1999):
            b = base[:]
            b[div] = -1
            for page_size in (1, 4, 64):
                with self.subTest(div=div, page_size=page_size):
                    self._assert_match(
                        base, b, page_size, (div // page_size) * page_size
                    )
        # Full match of a long key: the gallop must reach the end.
        self._assert_match(base, base[:], 64, (2000 // 64) * 64)

    def test_match_bigram(self):
        """is_bigram: L matching raw tokens imply L-1 matching bigrams."""
        self._assert_match([1, 2, 3, 4, 5], [1, 2, 3, 9, 5], 1, 2, is_bigram=True)
        self._assert_match([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], 1, 4, is_bigram=True)
        self._assert_match([1, 2], [1, 2], 1, 1, is_bigram=True)
        # Raw diverge at token 70 -> 69 matching bigrams -> rounded down to 64.
        long_a = list(range(130))
        long_b = list(range(130))
        long_b[70] = -1
        self._assert_match(long_a, long_b, 64, 64, is_bigram=True)


class TestTreeNode(unittest.TestCase):
    """Test cases for TreeNode class."""

    def setUp(self):
        """Reset the counter before each test."""
        TreeNode.counter = 0

    def test_init_basic(self):
        """Test basic initialization of TreeNode."""
        node = TreeNode()
        self.assertEqual(node.id, 0)
        self.assertEqual(len(node.children), 0)
        self.assertIsNone(node.parent)
        self.assertIsNone(node.key)
        self.assertIsNone(node.value)
        self.assertEqual(node.lock_ref, 0)
        self.assertEqual(node.hit_count, 0)
        self.assertIsNone(node.hash_value)

    def test_init_with_id(self):
        """Test initialization with custom ID."""
        node = TreeNode(id=42)
        self.assertEqual(node.id, 42)
        node2 = TreeNode()
        self.assertEqual(node2.id, 1)  # Counter was incremented

    def test_evicted_property(self):
        """Test the evicted property."""
        node = TreeNode()
        self.assertTrue(node.evicted)
        node.value = torch.tensor([1, 2, 3])
        self.assertFalse(node.evicted)


class TestRadixCache(CustomTestCase):
    """Test cases for RadixCache class."""

    def test_request_salt_survives_split_and_delayed_store_only_in_dynamo_format(self):
        for dynamo_format in (False, True):
            for user_salt in (None, "tenant-a"):
                with self.subTest(dynamo_format=dynamo_format, user_salt=user_salt):
                    cache = RadixCache.create_simulated(
                        page_size=2,
                        enable_kv_cache_events=True,
                        dynamo_kv_event_format=dynamo_format,
                    )
                    cache.take_events()
                    internal_salt = "sglang-mm-v1:internal"
                    req = SimpleNamespace(
                        extra_key=None,
                        cache_salt=internal_salt,
                        _user_cache_salt=user_salt,
                        media_prefix_identity=None,
                    )
                    first = cache.insert(
                        InsertParams(
                            key=RadixKey.from_req(req, array("q", [1, 2, 3, 4]))
                        )
                    )
                    cache.insert(
                        InsertParams(
                            key=RadixKey.from_req(req, array("q", [1, 2, 5, 6]))
                        )
                    )
                    del req
                    initial = [
                        e for e in cache.take_events() if isinstance(e, BlockStored)
                    ]
                    cache.kv_events.record_store(
                        first.last_device_node, medium=StorageMedium.CPU
                    )
                    delayed = cache.take_events()
                    self.assertTrue(initial)
                    self.assertTrue(delayed)
                    for event in initial + delayed:
                        self.assertEqual(event.cache_salt, internal_salt)
                        self.assertEqual(
                            event.request_cache_salt,
                            user_salt if dynamo_format else msgspec.UNSET,
                        )

    def setUp(self):
        """Set up test fixtures."""
        TreeNode.counter = 0

    def test_init_variations(self):
        """Test cache initialization with different parameters."""
        test_cases = [
            (1, False, False),
            (4, False, True),
            (1, True, False),
        ]

        for page_size, disable, enable_events in test_cases:
            with self.subTest(
                page_size=page_size, disable=disable, enable_events=enable_events
            ):
                cache = RadixCache.create_simulated(
                    disable=disable,
                    page_size=page_size,
                    enable_kv_cache_events=enable_events,
                )

                self.assertEqual(cache.page_size, page_size)
                self.assertEqual(cache.disable, disable)
                self.assertEqual(cache.supports_prefix_sharing(), not disable)
                self.assertEqual(cache.kv_events.enabled, enable_events)
                self.assertEqual(cache.device, torch.device("cpu"))
                self.assertIsNotNone(cache.root_node)
                self.assertEqual(len(cache.root_node.key), 0)

    def test_disabled_cache_skips_events_and_eviction_config(self):
        def make(disable):
            return RadixCache(
                CacheInitParams(
                    disable=disable,
                    req_to_token_pool=None,
                    token_to_kv_pool_allocator=None,
                    page_size=1,
                    enable_kv_cache_events=True,
                    eviction_policy="lru",
                    eviction_policy_config={"not_an_lru_option": 1},
                )
            )

        cache = make(disable=True)
        cache.reset()
        self.assertEqual(cache.take_events(), [])

        with self.assertRaises(TypeError):
            make(disable=False)

    def test_reset(self):
        """Test reset method."""
        cache = RadixCache.create_simulated()

        # Insert some data
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [1, 2, 3])),
                value=torch.tensor([10, 20, 30], dtype=torch.int64),
            )
        )
        self.assertGreater(cache.total_size(), 0)

        # Reset
        cache.reset()
        self.assertEqual(cache.total_size(), 0)
        self.assertEqual(cache.evictable_size(), 0)
        self.assertEqual(cache.protected_size(), 0)

    def test_insert_and_match_basic(self):
        """Test basic insert and match operations."""
        for disable_cache in [False, True]:
            with self.subTest(disable_cache=disable_cache):
                cache = RadixCache.create_simulated(disable=disable_cache)

                key = RadixKey(array("q", [1, 2, 3]))
                value = torch.tensor([10, 20, 30], dtype=torch.int64)
                result = cache.insert(InsertParams(key=key, value=value))
                prefix_len = result.prefix_len

                if disable_cache:
                    self.assertEqual(prefix_len, 0)
                    self.assertEqual(cache.total_size(), 0)
                    continue

                self.assertEqual(prefix_len, 0)  # No existing prefix
                self.assertEqual(cache.total_size(), 3)
                self.assertEqual(cache.evictable_size(), 3)

                # Test match_prefix
                result = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", [1, 2, 3])))
                )
                self.assertEqual(result.device_prefix_len, 3)
                torch.testing.assert_close(
                    cache.path_device_indices(result.last_device_node), value
                )

                # Test partial match
                result = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", [1, 2])))
                )
                self.assertEqual(result.device_prefix_len, 2)
                torch.testing.assert_close(
                    cache.path_device_indices(result.last_device_node),
                    torch.tensor([10, 20], dtype=torch.int64),
                )

    def test_insert_with_none_value(self):
        """Test insert with None value (should use token_ids as list)."""
        cache = RadixCache.create_simulated()

        key = RadixKey(array("q", [1, 2, 3]))
        result = cache.insert(InsertParams(key=key, value=None))
        prefix_len = result.prefix_len

        # When None is passed, it should create value from token_ids
        self.assertEqual(prefix_len, 0)
        self.assertEqual(cache.total_size(), 3)

    def test_total_size(self):
        """Test total_size calculation."""
        cache = RadixCache.create_simulated()

        self.assertEqual(cache.total_size(), 0)

        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [1, 2, 3])),
                value=torch.tensor([10, 20, 30], dtype=torch.int64),
            )
        )
        self.assertEqual(cache.total_size(), 3)

        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [4, 5])),
                value=torch.tensor([40, 50], dtype=torch.int64),
            )
        )
        self.assertEqual(cache.total_size(), 5)

    def test_checkpoint_deferred_free_owns_original_indices(self):
        class ReqToTokenPool:
            def __init__(self, row):
                self.req_to_token = row.unsqueeze(0)

            def write(self, indices, values):
                self.req_to_token[indices] = values

        allocator = TokenToKVPoolAllocator(
            size=16,
            dtype=torch.float16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        cache = RadixCache.create_simulated(mock_allocator=allocator)
        token_ids = array("q", [1, 2, 3])
        tree_indices = allocator.alloc(3)
        request_indices = allocator.alloc(3)
        assert tree_indices is not None
        assert request_indices is not None
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", token_ids)),
                value=tree_indices,
            )
        )
        cache.req_to_token_pool = ReqToTokenPool(request_indices.clone())
        req = unittest.mock.Mock(
            kv=ReqKvInfo(req_pool_idx=0, cache_protected_len=0),
            extra_key=None,
            cache_salt=None,
            media_prefix_identity=None,
            _user_cache_salt=None,
            priority=0,
            last_node=cache.root_node,
            lock=None,
            bidir_prefix_len=-1,
        )
        req.full_untruncated_fill_ids = token_ids
        req.origin_input_ids = token_ids
        req.output_ids = array("q")

        available_before_free = allocator.available_size()
        allocator.free_group_begin()
        cache.checkpoint(req, up_to=len(token_ids))
        allocator.free_group_end()

        self.assertEqual(
            allocator.available_size(),
            available_before_free + request_indices.numel(),
        )
        torch.testing.assert_close(allocator.free_pages[-3:], request_indices)
        torch.testing.assert_close(
            cache.req_to_token_pool.req_to_token[0], tree_indices
        )

    def _checkpoint_split_request(self, priority):
        """Checkpoint a finished request; returns (cache, prompt_ids, output_ids)."""

        class ReqToTokenPool:
            def __init__(self, row):
                self.req_to_token = row.unsqueeze(0)

            def write(self, indices, values):
                self.req_to_token[indices] = values

        allocator = TokenToKVPoolAllocator(
            size=16,
            dtype=torch.float16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        cache = RadixCache.create_simulated(mock_allocator=allocator)
        prompt_ids = array("q", [1, 2, 3])
        output_ids = array("q", [4, 5])
        kv_indices = allocator.alloc(len(prompt_ids) + len(output_ids))
        self.assertIsNotNone(kv_indices)
        cache.req_to_token_pool = ReqToTokenPool(kv_indices)
        req = unittest.mock.Mock(
            origin_input_ids=prompt_ids,
            output_ids=output_ids,
            full_untruncated_fill_ids=prompt_ids + output_ids,
            kv=ReqKvInfo(req_pool_idx=0, cache_protected_len=0),
            extra_key=None,
            cache_salt=None,
            media_prefix_identity=None,
            _user_cache_salt=None,
            priority=priority,
            last_node=cache.root_node,
            lock=None,
            bidir_prefix_len=-1,
        )

        up_to = len(prompt_ids) + len(output_ids)
        cache.checkpoint(req, up_to=up_to)
        cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, up_to)])
        cache.unlock(req.lock)
        return cache, prompt_ids, output_ids

    @staticmethod
    def _split_nodes(cache):
        (prompt_node,) = cache.root_node.children.values()
        (output_node,) = prompt_node.children.values()
        return prompt_node, output_node

    def test_finished_request_splits_prompt_from_output_for_eviction(self):
        cache, prompt_ids, output_ids = self._checkpoint_split_request(priority=0)
        prompt_node, output_node = self._split_nodes(cache)
        self.assertEqual(len(prompt_node.key), len(prompt_ids))
        self.assertEqual(len(output_node.key), len(output_ids))

        result = cache.evict(EvictParams(num_tokens=len(output_ids)))
        self.assertEqual(result.num_tokens_evicted, len(output_ids))
        match = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(prompt_ids + output_ids))
        )
        self.assertEqual(match.device_prefix_len, len(prompt_ids))

    def test_prompt_priority_boost_saturates_at_int64_max(self):
        """The prompt is kept one priority above the request; priorities are
        signed 64-bit integers, so at INT64_MAX the boost saturates."""
        int64_max = torch.iinfo(torch.int64).max
        cache, _, _ = self._checkpoint_split_request(priority=int64_max)
        prompt_node, output_node = self._split_nodes(cache)
        self.assertEqual(prompt_node.priority, int64_max)
        self.assertEqual(output_node.priority, int64_max)

    def test_kv_cache_events(self):
        """Test KV cache events functionality."""
        test_cases = [
            (1, True),
            (2, True),
            (1, False),
        ]

        for page_size, enable_events in test_cases:
            with self.subTest(page_size=page_size, enable_events=enable_events):
                cache = RadixCache.create_simulated(
                    page_size=page_size, enable_kv_cache_events=enable_events
                )

                # Insert data
                cache.insert(
                    InsertParams(key=RadixKey(array("q", [1, 2, 3, 4, 5])), value=None)
                )

                # Take events
                events = cache.take_events()

                if enable_events:
                    self.assertGreater(len(events), 0)
                    # Verify events include BlockStored events (there might be other event types)
                    block_stored_events = [
                        e for e in events if isinstance(e, BlockStored)
                    ]
                    self.assertGreater(len(block_stored_events), 0)
                    for event in block_stored_events:
                        self.assertLessEqual(event.block_size, page_size)
                        self.assertEqual(
                            len(event.token_ids),
                            event.block_size * len(event.block_hashes),
                        )
                else:
                    self.assertEqual(len(events), 0)

    def test_kv_cache_events_with_eviction(self):
        """Test KV cache events include removal events."""
        mock_allocator = unittest.mock.Mock()
        mock_allocator.device = torch.device("cpu")

        cache = RadixCache.create_simulated(
            mock_allocator=mock_allocator,
            page_size=2,
            enable_kv_cache_events=True,
        )

        # Insert and then evict data
        seq = [1, 2, 3, 4]
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", seq)),
                value=torch.tensor([10, 20, 30, 40], dtype=torch.int64),
            )
        )
        result = cache.evict(EvictParams(num_tokens=len(seq)))
        self.assertIsInstance(result, EvictResult)
        self.assertGreaterEqual(
            result.num_tokens_evicted,
            len(seq),
            f"evicted {result.num_tokens_evicted} tokens, expected at least {len(seq)}",
        )

        # Take events - should include both store and remove events
        events = cache.take_events()
        self.assertGreater(len(events), 0)

        # Check event types
        event_types = [type(event).__name__ for event in events]
        self.assertIn("BlockStored", event_types)

        stored_hashes = [
            block_hash
            for event in events
            if isinstance(event, BlockStored)
            for block_hash in event.block_hashes
        ]
        self.assertEqual(len(stored_hashes), 2)

        # Verify BlockRemoved event content
        remove_events = [e for e in events if isinstance(e, BlockRemoved)]
        self.assertEqual(len(remove_events), 1)
        self.assertEqual(remove_events[0].block_hashes, stored_hashes)

    def test_extra_key_isolation(self):
        """Test that keys with different extra_key values are isolated."""
        cache = RadixCache.create_simulated()

        # Insert same token sequence with different extra keys
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [1, 2, 3]), "key1"),
                value=torch.tensor([10, 20, 30], dtype=torch.int64),
            )
        )
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [1, 2, 3]), "key2"),
                value=torch.tensor([40, 50, 60], dtype=torch.int64),
            )
        )
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [1, 2, 3]), None),
                value=torch.tensor([70, 80, 90], dtype=torch.int64),
            )
        )

        # Keys with different extra_key should not match each other
        result1 = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", [1, 2, 3]), "key1"))
        )
        result2 = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", [1, 2, 3]), "key2"))
        )
        result3 = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", [1, 2, 3]), None))
        )
        result4 = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", [1, 2, 3]), "nonexistent"))
        )

        # Each should match only its own data
        self.assertEqual(result1.device_prefix_len, 3)
        torch.testing.assert_close(
            cache.path_device_indices(result1.last_device_node),
            torch.tensor([10, 20, 30], dtype=torch.int64),
        )

        self.assertEqual(result2.device_prefix_len, 3)
        torch.testing.assert_close(
            cache.path_device_indices(result2.last_device_node),
            torch.tensor([40, 50, 60], dtype=torch.int64),
        )

        self.assertEqual(result3.device_prefix_len, 3)
        torch.testing.assert_close(
            cache.path_device_indices(result3.last_device_node),
            torch.tensor([70, 80, 90], dtype=torch.int64),
        )

        # Non-existent extra_key should not match
        self.assertEqual(result4.device_prefix_len, 0)

    def test_cache_salt_isolation_is_independent_of_extra_key(self):
        cache = RadixCache.create_simulated()
        tokens = array("q", [1, 2, 3])

        cache.insert(
            InsertParams(
                key=RadixKey(tokens, extra_key="bc", cache_salt="a"),
                value=torch.tensor([10, 20, 30], dtype=torch.int64),
            )
        )
        cache.insert(
            InsertParams(
                key=RadixKey(tokens, extra_key="c", cache_salt="ab"),
                value=torch.tensor([40, 50, 60], dtype=torch.int64),
            )
        )

        first = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(tokens, extra_key="bc", cache_salt="a"))
        )
        second = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(tokens, extra_key="c", cache_salt="ab"))
        )
        torch.testing.assert_close(
            cache.path_device_indices(first.last_device_node),
            torch.tensor([10, 20, 30], dtype=torch.int64),
        )
        torch.testing.assert_close(
            cache.path_device_indices(second.last_device_node),
            torch.tensor([40, 50, 60], dtype=torch.int64),
        )

    def test_cache_salt_is_included_in_store_and_remove_events(self):
        mock_allocator = unittest.mock.Mock()
        mock_allocator.device = torch.device("cpu")
        cache = RadixCache.create_simulated(
            mock_allocator=mock_allocator,
            page_size=2,
            enable_kv_cache_events=True,
        )
        tokens = array("q", [1, 2, 3, 4])
        cache.insert(
            InsertParams(
                key=RadixKey(tokens, cache_salt="tenant-a"),
                value=torch.tensor([10, 20, 30, 40], dtype=torch.int64),
            )
        )
        cache.evict(EvictParams(num_tokens=len(tokens)))
        events = cache.take_events()
        stored = [event for event in events if isinstance(event, BlockStored)]
        removed = [event for event in events if isinstance(event, BlockRemoved)]

        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].cache_salt, "tenant-a")
        self.assertEqual(stored[0].parent_block_hash, None)
        self.assertEqual(len(stored[0].block_hashes), 2)
        self.assertEqual(removed[0].block_hashes, stored[0].block_hashes)

        unsalted = RadixCache.create_simulated(page_size=2, enable_kv_cache_events=True)
        unsalted.insert(InsertParams(key=RadixKey(tokens), value=None))
        unsalted_hashes = [
            block_hash
            for event in unsalted.take_events()
            if isinstance(event, BlockStored)
            for block_hash in event.block_hashes
        ]
        self.assertNotEqual(unsalted_hashes, stored[0].block_hashes)

    def test_extra_key_does_not_move_published_block_hashes(self):
        """Adding extra_key preserves event hashes and split-parent links."""
        for cache_salt in (None, "tenant-a"):
            published = []
            for extra_key in (None, "lora-a"):
                cache = RadixCache.create_simulated(
                    page_size=2, enable_kv_cache_events=True
                )
                namespace = dict(extra_key=extra_key, cache_salt=cache_salt)
                for tokens in ([1, 2, 3, 4, 5, 6], [1, 2, 7, 8]):
                    cache.insert(
                        InsertParams(
                            key=RadixKey(array("q", tokens), **namespace),
                            value=torch.tensor(tokens, dtype=torch.int64),
                        )
                    )
                published.append(
                    [
                        (event.parent_block_hash, tuple(event.block_hashes))
                        for event in cache.take_events()
                        if isinstance(event, BlockStored)
                    ]
                )
            self.assertEqual(published[0], published[1])
            self.assertIsNotNone(published[1][-1][0])

    def test_dynamo_format_separates_lora_blocks_from_base_blocks(self):
        """Adapter blocks and base blocks with the same tokens share block hashes in
        the default format. The dynamo format gives them different hashes."""
        lora_id = "0123456789abcdef0123456789abcdef"
        lora_names = LoRANameTable()
        lora_names.register(lora_id=lora_id, lora_name="adapter-a")
        tokens = [1, 2, 3, 4]
        mock_allocator = unittest.mock.Mock()
        mock_allocator.device = torch.device("cpu")
        cache = RadixCache.create_simulated(
            mock_allocator=mock_allocator,
            page_size=2,
            enable_kv_cache_events=True,
            dynamo_kv_event_format=True,
            kv_event_lora_names=lora_names,
        )
        for extra_key in (None, lora_id):
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", tokens), extra_key=extra_key),
                    value=torch.tensor(tokens, dtype=torch.int64),
                )
            )

        base, lora = [e for e in cache.take_events() if isinstance(e, BlockStored)]
        self.assertNotEqual(lora.block_hashes, base.block_hashes)
        self.assertEqual(lora.lora_name, "adapter-a")

        cache.evict(EvictParams(num_tokens=2 * len(tokens)))
        removed = [
            block_hash
            for event in cache.take_events()
            if isinstance(event, BlockRemoved)
            for block_hash in event.block_hashes
        ]
        self.assertCountEqual(removed, base.block_hashes + lora.block_hashes)

    def test_dynamo_format_parent_link_survives_node_split(self):
        cache = RadixCache.create_simulated(
            page_size=2, enable_kv_cache_events=True, dynamo_kv_event_format=True
        )
        for tokens in ([1, 2, 3, 4], [1, 2, 9, 10]):
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", tokens), extra_key="lora-a"),
                    value=torch.tensor(tokens, dtype=torch.int64),
                )
            )
        first, branch = [e for e in cache.take_events() if isinstance(e, BlockStored)]
        self.assertEqual(branch.parent_block_hash, first.block_hashes[0])

    def test_base_request_with_empty_lora_path_keeps_base_hashes(self):
        """lora_path="" resolves to no adapter; it must not namespace the
        base-model blocks published after it."""
        published = []
        for register_empty in (False, True):
            cache = RadixCache.create_simulated(
                page_size=2, enable_kv_cache_events=True
            )
            if register_empty:
                base_req = SimpleNamespace(extra_key=None, lora_id=None)
                cache.kv_events.lora_names.register(base_req, "")
            cache.insert(InsertParams(key=RadixKey(array("q", [1, 2, 3, 4]))))
            published.append(
                [
                    (event.lora_name, tuple(event.block_hashes))
                    for event in cache.take_events()
                    if isinstance(event, BlockStored)
                ]
            )
        self.assertEqual(published[0], published[1])

    def test_loaded_adapter_id_does_not_namespace_a_base_request(self):
        """A base request's user extra_key cannot borrow a loaded adapter's hashes."""
        extra_key = "0123456789abcdef0123456789abcdef"
        published = []
        for namespace in (None, extra_key):
            cache = RadixCache.create_simulated(
                page_size=2, enable_kv_cache_events=True
            )
            cache.kv_events.lora_names.register(
                lora_id=extra_key, lora_name="adapter-a"
            )
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", [1, 2, 3, 4]), extra_key=namespace)
                )
            )
            published.append(
                [
                    (event.lora_name, tuple(event.block_hashes))
                    for event in cache.take_events()
                    if isinstance(event, BlockStored)
                ]
            )
        self.assertEqual(published[0], published[1])

    def test_cache_salt_event_hashes_are_preserved_across_node_split(self):
        cache = RadixCache.create_simulated(page_size=2, enable_kv_cache_events=True)
        original = RadixKey(array("q", [1, 2, 3, 4]), cache_salt="tenant-a")
        cache.insert(
            InsertParams(
                key=original,
                value=torch.tensor([10, 20, 30, 40], dtype=torch.int64),
            )
        )
        original_node = cache.match_prefix(
            MatchPrefixParams(key=original)
        ).last_device_node
        original_hashes = list(original_node.event_hash_value)

        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [1, 2, 9, 10]), cache_salt="tenant-a"),
                value=torch.tensor([10, 20, 90, 100], dtype=torch.int64),
            )
        )
        split_child = cache.match_prefix(
            MatchPrefixParams(key=original)
        ).last_device_node
        split_parent = split_child.parent

        self.assertEqual(
            split_parent.event_hash_value + split_child.event_hash_value,
            original_hashes,
        )

    def test_lock_ref_operations(self):
        """Test lock reference counting operations."""
        cache = RadixCache.create_simulated()

        # Insert sequence
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [1, 2, 3])),
                value=torch.tensor([10, 20, 30], dtype=torch.int64),
            )
        )

        # Get node
        result = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", [1, 2, 3])))
        )
        node = result.last_device_node

        initial_evictable = cache.evictable_size()
        initial_protected = cache.protected_size()

        # Lock the node
        cache.inc_lock_ref(node)
        self.assertEqual(cache.protected_size(), initial_protected + 3)
        self.assertEqual(cache.evictable_size(), initial_evictable - 3)

        # Unlock the node
        cache.dec_lock_ref(node)
        self.assertEqual(cache.protected_size(), initial_protected)
        self.assertEqual(cache.evictable_size(), initial_evictable)

    def test_evict_functionality(self):
        """Test eviction functionality."""
        mock_allocator = unittest.mock.Mock()
        mock_allocator.device = torch.device("cpu")

        cache = RadixCache.create_simulated(mock_allocator=mock_allocator)

        # Insert sequences
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [1, 2])),
                value=torch.tensor([10, 20], dtype=torch.int64),
            )
        )
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [3, 4])),
                value=torch.tensor([30, 40], dtype=torch.int64),
            )
        )

        initial_size = cache.total_size()

        # Evict some tokens
        result = cache.evict(EvictParams(num_tokens=2))
        self.assertIsInstance(result, EvictResult)
        self.assertGreaterEqual(
            result.num_tokens_evicted,
            2,
            f"evicted {result.num_tokens_evicted} tokens, expected at least 2",
        )

        # Should have called free_segment and reduced size
        mock_allocator.free_segment.assert_called()
        self.assertLess(cache.total_size(), initial_size)

    def test_page_alignment_boundary(self):
        """Test page alignment with different sizes."""
        test_cases = [
            (1, 5),
            (2, 5),
            (4, 6),
        ]

        for page_size, sequence_length in test_cases:
            with self.subTest(page_size=page_size, sequence_length=sequence_length):
                cache = RadixCache.create_simulated(page_size=page_size)

                tokens = list(range(sequence_length))
                key = RadixKey(array("q", tokens))
                cache.insert(
                    InsertParams(
                        key=key,
                        value=torch.tensor(tokens, dtype=torch.int64)[: len(key)],
                    )
                )

                result = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", tokens)))
                )
                self.assertGreater(result.device_prefix_len, 0)

                # Match length should be page-aligned
                match_len = result.device_prefix_len
                self.assertEqual(match_len % page_size, 0)

    @staticmethod
    def _make_paged_cache(
        page_size: int,
        *,
        is_eagle: bool = False,
        disable: bool = False,
    ) -> RadixCache:
        return RadixCache(
            CacheInitParams(
                disable=disable,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                page_size=page_size,
                is_eagle=is_eagle,
            )
        )

    @classmethod
    def _build_two_edge_paged_cache(
        cls,
        page_size: int,
        *,
        is_eagle: bool = False,
        extra_key: str | None = None,
        cache_salt: str | None = None,
        add_sibling: bool = False,
    ) -> tuple[RadixCache, array]:
        """Build a fresh tree with root -> [0..2p) -> [2p..4p)."""
        cache = cls._make_paged_cache(page_size, is_eagle=is_eagle)
        extra = int(is_eagle)
        tokens = array("q", range(5 * page_size + extra))
        for length in (2 * page_size, 4 * page_size):
            cache.insert(
                InsertParams(
                    key=RadixKey(
                        tokens[: length + extra],
                        extra_key=extra_key,
                        cache_salt=cache_salt,
                    ),
                    value=torch.arange(length, dtype=torch.int64),
                )
            )
        if add_sibling:
            sibling = array("q", range(1000, 1000 + page_size + extra))
            cache.insert(
                InsertParams(
                    key=RadixKey(
                        sibling,
                        extra_key=extra_key,
                        cache_salt=cache_salt,
                    ),
                    value=torch.arange(1000, 1000 + page_size, dtype=torch.int64),
                )
            )
        return cache, tokens

    @staticmethod
    def _reset_access_times(cache: RadixCache) -> None:
        stack = [cache.root_node]
        while stack:
            node = stack.pop()
            node.last_access_time = -1.0
            stack.extend(node.children.values())

    @staticmethod
    def _touched_value_spans(cache: RadixCache) -> list[tuple[int, int]]:
        """Return (start, end) value spans for nodes with refreshed access times."""
        spans = []
        stack = [cache.root_node]
        while stack:
            node = stack.pop()
            if node.last_access_time > -1.0:
                if node is cache.root_node:
                    spans.append((0, 0))
                else:
                    start = int(node.value[0])
                    spans.append((start, start + len(node.value)))
            stack.extend(node.children.values())
        return sorted(spans)

    @staticmethod
    def _paged_raw_lengths(page_size: int, is_eagle: bool) -> list[int]:
        """Raw token lengths spanning empty, sub-page, exact-page, and split boundaries."""
        extra = int(is_eagle)
        logical_lengths = [
            0,
            page_size,
            2 * page_size,
            3 * page_size,
            4 * page_size,
        ]
        if page_size > 1:
            logical_lengths.extend(
                [
                    page_size - 1,
                    2 * page_size - 1,
                    2 * page_size + 1,
                    3 * page_size - 1,
                    4 * page_size - 1,
                    5 * page_size - 1,
                ]
            )
        raw_lengths = {length + extra for length in logical_lengths}
        # In EAGLE bigram mode, both 0 and 1 raw tokens have logical length 0.
        raw_lengths.add(0)
        return sorted(raw_lengths)

    @staticmethod
    def _make_query_key(
        tokens: array,
        raw_len: int,
        *,
        use_limit: bool,
        extra_key: str | None = None,
        cache_salt: str | None = None,
    ) -> RadixKey:
        if use_limit:
            return RadixKey(
                tokens, extra_key=extra_key, limit=raw_len, cache_salt=cache_salt
            )
        return RadixKey(tokens[:raw_len], extra_key=extra_key, cache_salt=cache_salt)

    def test_paged_match_prefix_matches_page_aligned_key(self):
        """match_prefix on unaligned keys equals matching the page-aligned key."""
        for page_size in (1, 4):
            for is_eagle in (False, True):
                for use_limit in (False, True):
                    for raw_len in self._paged_raw_lengths(page_size, is_eagle):
                        with self.subTest(
                            page_size=page_size,
                            is_eagle=is_eagle,
                            use_limit=use_limit,
                            raw_len=raw_len,
                        ):
                            cache, tokens = self._build_two_edge_paged_cache(
                                page_size, is_eagle=is_eagle, add_sibling=True
                            )
                            ref_cache, _ = self._build_two_edge_paged_cache(
                                page_size, is_eagle=is_eagle, add_sibling=True
                            )
                            self._reset_access_times(cache)
                            self._reset_access_times(ref_cache)

                            key = self._make_query_key(
                                tokens, raw_len, use_limit=use_limit
                            )
                            ref_key = self._make_query_key(
                                tokens, raw_len, use_limit=use_limit
                            )
                            ref_key, _ = ref_key.maybe_to_bigram_view(is_eagle)
                            ref_key = ref_key.page_aligned(page_size)

                            result = cache.match_prefix(MatchPrefixParams(key=key))
                            ref_result = ref_cache.match_prefix(
                                MatchPrefixParams(key=ref_key)
                            )

                            logical_len = max(0, raw_len - 1) if is_eagle else raw_len
                            expected = min(
                                4 * page_size,
                                (logical_len // page_size) * page_size,
                            )
                            self.assertEqual(result.device_prefix_len, expected)
                            self.assertEqual(
                                result.device_prefix_len,
                                ref_result.device_prefix_len,
                            )
                            self.assertTrue(
                                torch.equal(
                                    cache.path_device_indices(result.last_device_node),
                                    torch.arange(expected, dtype=torch.int64),
                                )
                            )
                            self.assertTrue(
                                torch.equal(
                                    cache.path_device_indices(result.last_device_node),
                                    ref_cache.path_device_indices(
                                        ref_result.last_device_node
                                    ),
                                )
                            )
                            touched = self._touched_value_spans(cache)
                            self.assertEqual(
                                touched, self._touched_value_spans(ref_cache)
                            )
                            self.assertEqual(cache.total_size(), ref_cache.total_size())
                            if expected == 0:
                                self.assertIs(result.last_device_node, cache.root_node)
                                self.assertEqual(touched, [])
                            elif expected == 2 * page_size:
                                self.assertNotIn(
                                    (2 * page_size, 4 * page_size), touched
                                )

    def test_paged_match_prefix_divergence_namespaces_and_disable(self):
        """Paged lookups handle misses, namespace isolation, and disabled caches."""
        for is_eagle in (False, True):
            extra = int(is_eagle)
            with self.subTest(case="root_miss", is_eagle=is_eagle):
                cache, tokens = self._build_two_edge_paged_cache(4, is_eagle=is_eagle)
                self._reset_access_times(cache)
                root_children = len(cache.root_node.children)
                for div_idx in (0, 3):
                    miss = array("q", tokens[: 11 + extra])
                    miss[div_idx] = -1
                    res = cache.match_prefix(MatchPrefixParams(key=RadixKey(miss)))
                    self.assertEqual(res.device_prefix_len, 0)
                    self.assertIs(res.last_device_node, cache.root_node)
                    self.assertEqual(len(cache.root_node.children), root_children)
                    self.assertEqual(self._touched_value_spans(cache), [(0, 0)])

            with self.subTest(case="second_edge_miss", is_eagle=is_eagle):
                cache, tokens = self._build_two_edge_paged_cache(4, is_eagle=is_eagle)
                self._reset_access_times(cache)
                edge1 = next(iter(cache.root_node.children.values()))
                edge1_children = len(edge1.children)
                miss = array("q", tokens[: 15 + extra])
                miss[11] = -1
                res = cache.match_prefix(MatchPrefixParams(key=RadixKey(miss)))
                self.assertEqual(res.device_prefix_len, 8)
                self.assertIs(res.last_device_node, edge1)
                self.assertEqual(len(edge1.children), edge1_children)
                self.assertEqual(self._touched_value_spans(cache), [(0, 0), (0, 8)])

            with self.subTest(case="namespaces", is_eagle=is_eagle):
                cache, tokens = self._build_two_edge_paged_cache(
                    4,
                    is_eagle=is_eagle,
                    extra_key="lora-a",
                    cache_salt="tenant-a",
                )
                hit = cache.match_prefix(
                    MatchPrefixParams(
                        key=RadixKey(
                            tokens,
                            extra_key="lora-a",
                            limit=15 + extra,
                            cache_salt="tenant-a",
                        )
                    )
                )
                self.assertEqual(hit.device_prefix_len, 12)
                self.assertTrue(
                    torch.equal(
                        cache.path_device_indices(hit.last_device_node),
                        torch.arange(12, dtype=torch.int64),
                    )
                )
                for bad_extra, bad_salt in (
                    ("lora-b", "tenant-a"),
                    ("lora-a", "tenant-b"),
                ):
                    miss = cache.match_prefix(
                        MatchPrefixParams(
                            key=RadixKey(
                                tokens,
                                extra_key=bad_extra,
                                limit=15 + extra,
                                cache_salt=bad_salt,
                            )
                        )
                    )
                    self.assertEqual(miss.device_prefix_len, 0)
                    self.assertIs(miss.last_device_node, cache.root_node)

            with self.subTest(case="disable", is_eagle=is_eagle):
                cache = self._make_paged_cache(4, is_eagle=is_eagle, disable=True)
                self._reset_access_times(cache)
                res = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", range(8 + extra))))
                )
                self.assertEqual(res.device_prefix_len, 0)
                self.assertIs(res.last_device_node, cache.root_node)
                cache.touch_prefix(RadixKey(array("q", range(8 + extra))))
                self.assertEqual(self._touched_value_spans(cache), [])

    def test_paged_touch_prefix_boundaries_and_fresh_keys(self):
        """touch_prefix handles fresh unconverted keys across page boundaries."""
        for page_size in (1, 4):
            for is_eagle in (False, True):
                for use_limit in (False, True):
                    for raw_len in self._paged_raw_lengths(page_size, is_eagle):
                        with self.subTest(
                            page_size=page_size,
                            is_eagle=is_eagle,
                            use_limit=use_limit,
                            raw_len=raw_len,
                        ):
                            cache, tokens = self._build_two_edge_paged_cache(
                                page_size, is_eagle=is_eagle, add_sibling=True
                            )
                            ref_cache, _ = self._build_two_edge_paged_cache(
                                page_size, is_eagle=is_eagle, add_sibling=True
                            )
                            self._reset_access_times(cache)
                            self._reset_access_times(ref_cache)

                            # Pass a brand-new key (is_bigram=False) directly to
                            # touch_prefix without going through match_prefix.
                            key = self._make_query_key(
                                tokens, raw_len, use_limit=use_limit
                            )
                            ref_key = self._make_query_key(
                                tokens, raw_len, use_limit=use_limit
                            )
                            ref_key, _ = ref_key.maybe_to_bigram_view(is_eagle)
                            ref_key = ref_key.page_aligned(page_size)

                            cache.touch_prefix(key)
                            ref_cache.touch_prefix(ref_key)

                            self.assertEqual(key.is_bigram, is_eagle)
                            touched = self._touched_value_spans(cache)
                            self.assertEqual(
                                touched, self._touched_value_spans(ref_cache)
                            )
                            self.assertNotIn((1000, 1000 + page_size), touched)
                            self.assertEqual(cache.total_size(), ref_cache.total_size())

                            logical_len = max(0, raw_len - 1) if is_eagle else raw_len
                            expected = min(
                                4 * page_size,
                                (logical_len // page_size) * page_size,
                            )
                            if expected == 0:
                                self.assertEqual(touched, [])
                            elif expected == 2 * page_size:
                                self.assertEqual(touched, [(0, 0), (0, 2 * page_size)])
                            elif expected == 3 * page_size:
                                self.assertIn((2 * page_size, 3 * page_size), touched)
                            elif expected == 4 * page_size:
                                self.assertEqual(
                                    touched,
                                    [
                                        (0, 0),
                                        (0, 2 * page_size),
                                        (2 * page_size, 4 * page_size),
                                    ],
                                )

    def test_paged_lookup_and_touch_avoid_key_copies(self):
        """match_prefix and touch_prefix never call page_aligned or slice the query key."""
        orig_getitem = RadixKey.__getitem__

        def count_query_slices(cache: RadixCache, fn):
            tree_buffers = set()
            stack = [cache.root_node]
            while stack:
                node = stack.pop()
                tree_buffers.add(id(node.key.token_ids))
                stack.extend(node.children.values())
            slices = 0

            def spy_getitem(self_key, idx):
                nonlocal slices
                if id(self_key.token_ids) not in tree_buffers:
                    slices += 1
                return orig_getitem(self_key, idx)

            with (
                unittest.mock.patch.object(
                    RadixKey,
                    "page_aligned",
                    side_effect=AssertionError(
                        "lookup/touch must not call page_aligned"
                    ),
                ),
                unittest.mock.patch.object(RadixKey, "__getitem__", spy_getitem),
            ):
                return fn(), slices

        def make_tree(
            page_size: int, edges: tuple[int, ...], is_eagle: bool, tokens: array
        ):
            cache = self._make_paged_cache(page_size, is_eagle=is_eagle)
            for length in edges:
                cache.insert(
                    InsertParams(
                        key=RadixKey(tokens[: length + int(is_eagle)]),
                        value=torch.arange(length, dtype=torch.int64),
                    )
                )
            return cache

        # (name, page_size, edges, logical_len, flip_first, expected_len, expected_touched)
        scenarios = [
            ("short_key", 4, (8,), 3, False, 0, []),
            ("first_page_miss_unaligned", 4, (8, 16), 15, True, 0, [(0, 0)]),
            ("first_page_miss_aligned", 4, (8, 16), 16, True, 0, [(0, 0)]),
            ("single_edge_exact", 4, (8,), 8, False, 8, [(0, 0), (0, 8)]),
            ("single_edge_partial_tail", 4, (8,), 11, False, 8, [(0, 0), (0, 8)]),
            ("single_edge_split", 4, (8,), 7, False, 4, [(0, 0), (0, 4), (4, 8)]),
            ("two_edge_exact", 4, (8, 16), 16, False, 16, [(0, 0), (0, 8), (8, 16)]),
            (
                "two_edge_partial_tail",
                4,
                (8, 16),
                19,
                False,
                16,
                [(0, 0), (0, 8), (8, 16)],
            ),
            (
                "two_edge_split",
                4,
                (8, 16),
                15,
                False,
                12,
                [(0, 0), (0, 8), (8, 12), (12, 16)],
            ),
            (
                "three_edge_exact",
                4,
                (4, 8, 16),
                16,
                False,
                16,
                [(0, 0), (0, 4), (4, 8), (8, 16)],
            ),
            (
                "ps1_three_edge_exact",
                1,
                (4, 8, 16),
                16,
                False,
                16,
                [(0, 0), (0, 4), (4, 8), (8, 16)],
            ),
        ]

        for is_eagle in (False, True):
            extra = int(is_eagle)
            tokens = array("q", range(20 + extra))
            for (
                name,
                page_size,
                edges,
                logical_len,
                flip_first,
                expected_len,
                expected_touched,
            ) in scenarios:
                with self.subTest(case=name, is_eagle=is_eagle):
                    if flip_first:
                        q_tokens = array("q", tokens[: logical_len + extra])
                        q_tokens[0] = -1
                        make_key = lambda qt=q_tokens: RadixKey(qt)
                    else:
                        make_key = lambda n=logical_len + extra: RadixKey(
                            tokens, limit=n
                        )

                    match_cache = make_tree(page_size, edges, is_eagle, tokens)
                    self._reset_access_times(match_cache)
                    res, match_slices = count_query_slices(
                        match_cache,
                        lambda: match_cache.match_prefix(
                            MatchPrefixParams(key=make_key())
                        ),
                    )
                    self.assertEqual(match_slices, 0)
                    self.assertEqual(res.device_prefix_len, expected_len)
                    self.assertTrue(
                        torch.equal(
                            match_cache.path_device_indices(res.last_device_node),
                            torch.arange(expected_len, dtype=torch.int64),
                        )
                    )
                    self.assertEqual(
                        self._touched_value_spans(match_cache), expected_touched
                    )

                    touch_cache = make_tree(page_size, edges, is_eagle, tokens)
                    self._reset_access_times(touch_cache)
                    _, touch_slices = count_query_slices(
                        touch_cache,
                        lambda: touch_cache.touch_prefix(make_key()),
                    )
                    self.assertEqual(touch_slices, 0)
                    self.assertEqual(
                        self._touched_value_spans(touch_cache), expected_touched
                    )

    def test_advanced_prefix_match_with_node_splits(self):
        """Advanced prefix matching: splits inside nodes and across pages."""
        for page_size in [1, 2]:
            with self.subTest(page_size=page_size):
                cache = RadixCache.create_simulated(page_size=page_size)

                # Insert a long sequence that will be split later.
                seq1 = [1, 2, 3, 4, 5, 6, 7, 8]
                val1 = torch.tensor([x * 10 for x in seq1], dtype=torch.int64)
                cache.insert(InsertParams(key=RadixKey(array("q", seq1)), value=val1))

                # Insert a diverging branch to create an internal node on the path.
                seq2 = [1, 2, 9, 10]
                val2 = torch.tensor([x * 10 for x in seq2], dtype=torch.int64)
                cache.insert(InsertParams(key=RadixKey(array("q", seq2)), value=val2))
                print(cache.pretty_print())

                baseline_total = cache.total_size()
                expected_total = 10  # 8 + 2
                self.assertEqual(baseline_total, expected_total)

                # Match that causes a split inside an existing node:
                # take first 4 tokens of seq1, then diverge.
                query1 = [1, 2, 3, 4, 999, 1000]
                result1 = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", query1)))
                )
                torch.testing.assert_close(
                    cache.path_device_indices(result1.last_device_node), val1[:4]
                )
                # No data change after structural split during matching.
                self.assertEqual(cache.total_size(), baseline_total)

                # Full match of the long sequence still returns the full indices.
                result_full = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", seq1)))
                )
                torch.testing.assert_close(
                    cache.path_device_indices(result_full.last_device_node), val1
                )

                # Another split deeper on the path (after matching 6 tokens, then diverge).
                query2 = [1, 2, 3, 4, 5, 6, 777, 888]
                result2 = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", query2)))
                )
                torch.testing.assert_close(
                    cache.path_device_indices(result2.last_device_node), val1[:6]
                )
                self.assertEqual(cache.total_size(), baseline_total)

                # Matching the short diverging branch should return exactly its indices.
                result_branch = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", seq2)))
                )
                torch.testing.assert_close(
                    cache.path_device_indices(result_branch.last_device_node), val2
                )

    def test_hash_value_storage(self):
        """Test that hash_value is stored correctly after insert operations."""
        cache = RadixCache.create_simulated(
            page_size=4,
            enable_kv_cache_events=True,
        )

        # Insert a sequence
        cache.insert(
            InsertParams(key=RadixKey(array("q", [1, 2, 3, 4, 5, 6, 7, 8])), value=None)
        )

        # Trigger event emission to compute hash_value lazily
        cache.take_events()

        # Find the inserted node (traverse from root)
        node = cache.root_node
        for i in range(0, 8, 4):  # page_size=4, so 2 pages
            child_key = tuple([1, 2, 3, 4][:4]) if i == 0 else tuple([5, 6, 7, 8][:4])
            if child_key in node.children:
                node = node.children[child_key]
                break

        # Verify hash_value is set (computed lazily during event emission)
        self.assertIsNotNone(node.hash_value)
        # Should have 2 pages (8 tokens / 4 page_size)
        self.assertEqual(len(node.hash_value), 2)

    def test_hash_value_repeating_tokens(self):
        """Test that repeating token patterns get different hash values."""
        cache = RadixCache.create_simulated(
            page_size=4,
            enable_kv_cache_events=True,
        )

        # Insert a sequence with repeating token pattern: [1,2,3,4, 1,2,3,4]
        cache.insert(
            InsertParams(key=RadixKey(array("q", [1, 2, 3, 4, 1, 2, 3, 4])), value=None)
        )

        events = cache.take_events()
        block_stored_events = [e for e in events if isinstance(e, BlockStored)]

        # The two pages should be represented by one parent-linked store event.
        self.assertEqual(len(block_stored_events), 1)
        self.assertEqual(len(block_stored_events[0].block_hashes), 2)

        # Extract block hashes
        block_hash_1, block_hash_2 = block_stored_events[0].block_hashes

        # The two blocks should have DIFFERENT hashes despite same content
        # because they are at different positions (sequence-aware hashing)
        self.assertNotEqual(
            block_hash_1,
            block_hash_2,
            "Repeating token patterns should get different sequence-aware hashes",
        )

        # The coalesced event keeps the original root parent and ordered hashes.
        self.assertIsNone(block_stored_events[0].parent_block_hash)

    def test_hash_value_split(self):
        """Test that hash_value is split correctly when nodes are split."""
        cache = RadixCache.create_simulated(
            page_size=2,
            enable_kv_cache_events=True,
        )

        # Insert a sequence that will cause a split
        cache.insert(InsertParams(key=RadixKey(array("q", [1, 2, 3, 4])), value=None))
        cache.take_events()  # Clear events and compute hash_value for first node

        # Insert a diverging sequence that will cause a split at page boundary
        cache.insert(InsertParams(key=RadixKey(array("q", [1, 2, 5, 6])), value=None))
        cache.take_events()  # Trigger event emission to compute hash_value

        # Find the split node
        node = cache.root_node
        child_key = tuple([1, 2])
        if child_key in node.children:
            node = node.children[child_key]
            # After split and event emission, hash_value should be computed
            # Note: If hash_value wasn't set before split, it will be computed lazily
            # during event emission. If it was set, it will be split.
            # Either way, after events are emitted, it should be set.
            self.assertIsNotNone(node.hash_value)
            # Should have 1 page (split at page_size=2)
            self.assertEqual(len(node.hash_value), 1)

    def test_memory_allocated(self):
        keys, values = [], []

        num_seqs = 10000
        vocab_size = 1000
        base_prefix_len = 10000
        suffix_len = 100

        torch_allocated_before = torch.get_device_module().memory_allocated()

        # build dataset with common prefix
        common_prefix = [
            random.randint(1, vocab_size - 1) for _ in range(base_prefix_len)
        ]
        for _ in range(num_seqs):
            suffix = [random.randint(1, vocab_size - 1) for _ in range(suffix_len)]
            seq = common_prefix + suffix
            keys.append(seq)
            values.append(torch.zeros(len(seq), device=get_device(), dtype=torch.int32))

        cache: RadixCache = RadixCache.create_simulated()

        for key, value in zip(keys, values):
            cache.insert(InsertParams(key=RadixKey(array("q", key)), value=value))

        del values

        torch_allocated = (
            torch.get_device_module().memory_allocated() - torch_allocated_before
        )
        cache_size_bytes = cache.total_size() * 4
        print(f"\nCache size (MB): {cache_size_bytes / (1024 * 1024)}")
        print(f"Torch allocated (MB): {torch_allocated / (1024 * 1024)}")

        # The cache size should be within reasonable bounds of the actual allocated memory.
        self.assertLess(torch_allocated, cache_size_bytes * 2)


if __name__ == "__main__":
    unittest.main()
