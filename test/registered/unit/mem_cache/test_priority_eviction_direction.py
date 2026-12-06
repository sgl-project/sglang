"""
Unit tests for the priority direction of radix-cache eviction.

A request's priority enters the tree as an eviction sort key (larger =
evicted later). With --schedule-low-priority-values-first lower integer
values mean higher priority, so the key is order-reversed (~p = -p - 1,
a bijection on the signed int64 range) on the way in; the lowest-priority
prefix is then evicted first under both directions.

Usage:
    python test_priority_eviction_direction.py
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import sys
import unittest
import unittest.mock
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    EvictParams,
    InitLoadBackParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.test.test_utils import CustomTestCase


class TestPriorityEvictionDirection(CustomTestCase):
    """PriorityStrategy must evict the lowest-priority prefix first under
    both --schedule-low-priority-values_first directions."""

    HIGH_TOKENS = [1, 2, 3, 4]
    LOW_TOKENS = [5, 6, 7, 8]

    @staticmethod
    def _make_cache(low_first: bool, eviction_policy="priority") -> RadixCache:
        mock_allocator = unittest.mock.Mock()
        mock_allocator.device = torch.device("cpu")
        mock_allocator.page_size = 1
        req_pool = SimpleNamespace(
            req_to_token=torch.arange(64, dtype=torch.int64).unsqueeze(0)
        )
        return RadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=mock_allocator,
                page_size=1,
                eviction_policy=eviction_policy,
                schedule_low_priority_values_first=low_first,
            )
        )

    def _insert_req(self, cache: RadixCache, tokens, priority) -> None:
        """Insert through _insert_cache so the business priority passes the
        eviction-sort-key conversion (the code path a real request takes)."""
        req = SimpleNamespace(
            priority=priority,
            extra_key=None,
            cache_salt=None,
            _user_cache_salt=None,
            media_prefix_identity=None,
            kv=SimpleNamespace(
                req_pool_idx=0,
                cache_inserted_len=0,
                cache_protected_len=0,
                record_insert=lambda n: None,
            ),
        )
        cache._insert_cache(req, array("q", tokens))

    @staticmethod
    def _present(cache: RadixCache, tokens) -> bool:
        return cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        ).device_prefix_len == len(tokens)

    def _assert_low_evicted_high_kept(
        self, low_first: bool, high_prio: int, low_prio: int
    ) -> None:
        cache = self._make_cache(low_first)
        self._insert_req(cache, self.HIGH_TOKENS, priority=high_prio)
        self._insert_req(cache, self.LOW_TOKENS, priority=low_prio)

        cache.evict(EvictParams(num_tokens=len(self.LOW_TOKENS)))

        self.assertFalse(
            self._present(cache, self.LOW_TOKENS),
            f"low-priority prefix should be evicted first (low_first={low_first})",
        )
        self.assertTrue(
            self._present(cache, self.HIGH_TOKENS),
            f"high-priority prefix should survive (low_first={low_first})",
        )

    def test_default_direction_low_priority_evicted_first(self):
        """By default higher values are higher priority: 0 is evicted before 100."""
        self._assert_low_evicted_high_kept(low_first=False, high_prio=100, low_prio=0)

    def test_non_priority_insert_skips_conversion(self):
        for policy in ("lru", "lfu"):
            for low_first in (False, True):
                for priority in (None, -100, 100):
                    with self.subTest(
                        policy=policy, low_first=low_first, priority=priority
                    ):
                        cache = self._make_cache(low_first, policy)
                        with unittest.mock.patch.object(
                            cache,
                            "_priority_sort_key",
                            side_effect=AssertionError(
                                "non-priority cache called conversion"
                            ),
                        ):
                            self._insert_req(cache, self.HIGH_TOKENS, priority)
                        node = cache.root_node.children[self.HIGH_TOKENS[0]]
                        self.assertEqual(node.priority, priority or 0)

    def test_normal_direction_skips_conversion_under_priority_policy(self):
        """Priority eviction is the default policy on profiled hardware
        (e.g. Qwen3-VL on an 80 GB H100), so under the normal direction —
        where the conversion is the identity — the per-checkpoint call is
        skipped and the raw priority enters the tree unchanged."""
        for priority in (None, -100, 100):
            with self.subTest(priority=priority):
                cache = self._make_cache(low_first=False, eviction_policy="priority")
                with unittest.mock.patch.object(
                    cache,
                    "_priority_sort_key",
                    side_effect=AssertionError(
                        "normal-direction priority cache called conversion"
                    ),
                ):
                    self._insert_req(cache, self.HIGH_TOKENS, priority)
                node = cache.root_node.children[self.HIGH_TOKENS[0]]
                self.assertEqual(node.priority, priority or 0)

    def test_low_first_direction_low_priority_evicted_first(self):
        """With --schedule-low-priority-values-first, 100 is the low priority
        and must be evicted before 0 despite being the larger value."""
        self._assert_low_evicted_high_kept(low_first=True, high_prio=0, low_prio=100)

    def test_sentinel_priority_evicted_first_in_both_directions(self):
        """A request without an explicit priority is sentineled by the
        scheduler: -sys.maxsize-1 by default, +sys.maxsize under
        --schedule-low-priority-values-first. Both must sort as the lowest
        priority in the eviction order."""
        sentinel_cases = [
            (False, -sys.maxsize - 1, 50),
            (True, sys.maxsize, 50),
        ]
        for low_first, sentinel, other in sentinel_cases:
            with self.subTest(low_first=low_first):
                self._assert_low_evicted_high_kept(
                    low_first=low_first, high_prio=other, low_prio=sentinel
                )

    def test_int64_extremes_stay_in_sort_key_range(self):
        """The order reversal must stay inside the signed int64 range.
        ~p (= -p - 1) is a bijection, so INT64_MIN maps to INT64_MAX with
        no clamping and no value leaves the range."""
        int64_min, int64_max = -(1 << 63), (1 << 63) - 1

        # low_first: INT64_MIN is the highest priority; ~INT64_MIN = INT64_MAX,
        # the largest in-range sort key, without any clamping.
        cache = self._make_cache(low_first=True)
        self._insert_req(cache, self.HIGH_TOKENS, priority=int64_min)
        node = cache.root_node.children[1]
        self.assertEqual(node.priority, int64_max)

        # Default direction: INT64_MIN stays the smallest in-range sort key
        # and must be evicted before priority 0.
        cache = self._make_cache(low_first=False)
        self._insert_req(cache, self.HIGH_TOKENS, priority=int64_min)
        self._insert_req(cache, self.LOW_TOKENS, priority=0)
        cache.evict(EvictParams(num_tokens=len(self.HIGH_TOKENS)))
        self.assertFalse(self._present(cache, self.HIGH_TOKENS))
        self.assertTrue(self._present(cache, self.LOW_TOKENS))

    def test_int64_extremes_stay_distinct_under_reversal(self):
        """INT64_MIN and INT64_MIN + 1 are the two most urgent priorities
        under --schedule-low-priority-values-first and must not collapse
        onto the same sort key: a plain negation clamps both to INT64_MAX,
        and the LRU tiebreak then evicts whichever leaf is older — the more
        urgent one when it was inserted first."""
        int64_min = -(1 << 63)
        cache = self._make_cache(low_first=True)
        # The more urgent leaf is inserted first, so a key collision would
        # make the LRU tiebreak evict it first.
        self._insert_req(cache, self.HIGH_TOKENS, priority=int64_min)
        self._insert_req(cache, self.LOW_TOKENS, priority=int64_min + 1)

        high_node = cache.root_node.children[self.HIGH_TOKENS[0]]
        low_node = cache.root_node.children[self.LOW_TOKENS[0]]
        self.assertNotEqual(high_node.priority, low_node.priority)

        cache.evict(EvictParams(num_tokens=len(self.LOW_TOKENS)))
        self.assertFalse(
            self._present(cache, self.LOW_TOKENS),
            "INT64_MIN + 1 must be evicted before INT64_MIN under low_first",
        )
        self.assertTrue(
            self._present(cache, self.HIGH_TOKENS),
            "the most urgent priority (INT64_MIN) must survive the eviction",
        )

    def test_shared_prefix_protects_most_urgent_request_in_both_directions(self):
        """A shared prefix node aggregates the max sort key of its branches,
        so it is protected at the level of the most urgent request using it,
        and evicting the low-priority branch only removes its unique tokens."""
        # (low_first, high_prio, low_prio): under low_first 0 is the high priority.
        cases = [(False, 100, 0), (True, 0, 100)]
        for low_first, high_prio, low_prio in cases:
            with self.subTest(low_first=low_first):
                cache = self._make_cache(low_first=low_first)
                self._insert_req(cache, [1, 2, 3, 4], priority=high_prio)
                self._insert_req(cache, [1, 2, 3, 5], priority=low_prio)

                # The shared [1,2,3] node carries the max sort key, i.e. the
                # high-priority request's key — the sort-key space keeps the
                # max() propagation meaning "protect the highest priority".
                # ~x = -x - 1 reverses the order bijectively, so the max of
                # the reversed keys is the reversal of the min.
                shared = cache.root_node.children[1]
                if cache.priority_sign > 0:
                    expected = max(high_prio, low_prio)
                else:
                    expected = ~min(high_prio, low_prio)
                self.assertEqual(shared.priority, expected)

                # Evicting one token removes only the low-priority branch's
                # unique token; the shared prefix and the high-priority
                # branch survive.
                cache.evict(EvictParams(num_tokens=1))
                self.assertFalse(self._present(cache, [1, 2, 3, 5]))
                self.assertTrue(self._present(cache, [1, 2, 3, 4]))
                self.assertTrue(self._present(cache, [1, 2, 3]))


class TestPromptSplitWithinTier(CustomTestCase):
    """The prompt/tail preference must stay within a request-priority tier:
    the prompt-split re-insert ranks the prompt above the same request's
    output tail under equal priority, but never above the next tier up,
    and never through a +1 sort-key boost that saturates at INT64_MAX."""

    @staticmethod
    def _make_cache(low_first: bool) -> RadixCache:
        return TestPriorityEvictionDirection._make_cache(low_first)

    @staticmethod
    def _present(cache, tokens) -> bool:
        return TestPriorityEvictionDirection._present(cache, tokens)

    def _insert_req_with_prompt(
        self, cache: RadixCache, prompt, output, priority
    ) -> None:
        """Insert through _insert_cache with split_prompt=True: the prompt
        boundary re-insert runs, as it does for every chunked checkpoint."""
        req = SimpleNamespace(
            priority=priority,
            extra_key=None,
            cache_salt=None,
            _user_cache_salt=None,
            media_prefix_identity=None,
            origin_input_ids=list(prompt),
            kv=SimpleNamespace(
                req_pool_idx=0,
                cache_inserted_len=0,
                cache_protected_len=0,
                record_insert=lambda n: None,
            ),
        )
        cache._insert_cache(
            req, array("q", list(prompt) + list(output)), split_prompt=True
        )

    def test_prompt_outranks_tail_within_request_tier(self):
        for low_first in (False, True):
            with self.subTest(low_first=low_first):
                cache = self._make_cache(low_first)
                self._insert_req_with_prompt(
                    cache, prompt=[1, 2], output=[3, 4], priority=10
                )
                # The prompt keeps the request's own sort key — the old
                # min(key + 1, INT64_MAX) boost is gone.
                prompt_node = cache.root_node.children[1]
                self.assertEqual(prompt_node.priority, ~10 if low_first else 10)
                self.assertEqual(prompt_node.priority_boost, 1)
                self.assertEqual(prompt_node.children[3].priority_boost, 0)

                cache.evict(EvictParams(num_tokens=2))
                self.assertFalse(self._present(cache, [1, 2, 3, 4]))
                self.assertTrue(self._present(cache, [1, 2]))

    def test_prompt_preference_stays_within_tier(self):
        """Under the old +1 boost, request A's prompt (priority 5) ranked
        like priority 6 and tied with request B's whole tier; the LRU
        tiebreak then evicted the older B first. The within-tier rank
        keeps A's prompt below every priority-6 node."""
        cache = self._make_cache(low_first=False)
        self._insert_req_with_prompt(cache, prompt=[5, 6], output=[7, 8], priority=6)
        self._insert_req_with_prompt(cache, prompt=[1, 2], output=[3, 4], priority=5)

        cache.evict(EvictParams(num_tokens=4))
        # A's tail, then A's prompt; B survives in full.
        self.assertFalse(self._present(cache, [1, 2]))
        self.assertTrue(self._present(cache, [5, 6, 7, 8]))

    def test_prompt_split_keeps_extreme_tiers_distinct(self):
        """Review scenario: under low values first the two most urgent
        priorities (INT64_MIN and INT64_MIN + 1) have distinct keys, but
        the +1 prompt boost saturated both at INT64_MAX, so once the
        tails were gone the LRU tiebreak evicted the older — the more
        urgent — prompt first. The within-tier rank keeps the keys
        distinct and the more urgent prompt last."""
        int64_min = -(1 << 63)
        cache = self._make_cache(low_first=True)
        # The more urgent request is inserted first, so any key collision
        # makes the LRU tiebreak evict its prompt first.
        self._insert_req_with_prompt(
            cache, prompt=[1, 2], output=[3, 4], priority=int64_min
        )
        self._insert_req_with_prompt(
            cache, prompt=[5, 6], output=[7, 8], priority=int64_min + 1
        )

        prompt_a = cache.root_node.children[1]
        prompt_b = cache.root_node.children[5]
        self.assertEqual(prompt_a.priority, (1 << 63) - 1)
        self.assertEqual(prompt_b.priority, (1 << 63) - 2)
        self.assertNotEqual(prompt_a.priority, prompt_b.priority)

        cache.evict(EvictParams(num_tokens=6))
        self.assertFalse(self._present(cache, [5, 6]))
        self.assertFalse(self._present(cache, [1, 2, 3, 4]))
        self.assertTrue(
            self._present(cache, [1, 2]),
            "the most urgent priority's prompt must survive the eviction",
        )

    def test_low_priority_reuse_never_raises_the_tier_rank(self):
        """A priority-1 prompt that reuses a priority-10 output must not
        raise the output's within-tier rank: the (priority, boost) pair
        maxes as a unit, so an older priority-10 prompt is not evicted
        first."""
        cache = self._make_cache(low_first=False)
        # An older priority-10 prompt.
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", [9, 8])),
                priority=10,
                priority_boost=1,
            )
        )
        # A priority-10 request: full sequence, then its prompt re-insert.
        self._insert_req_with_prompt(cache, prompt=[1, 2], output=[3, 4], priority=10)
        # A priority-1 prompt reuses the priority-10 output and re-inserts
        # its own prompt with the within-tier boost.
        self._insert_req_with_prompt(
            cache, prompt=[1, 2, 3, 4], output=[5, 6], priority=1
        )

        prompt_node = cache.root_node.children[1]
        self.assertEqual(prompt_node.priority, 10)
        self.assertEqual(prompt_node.priority_boost, 1)
        reused_tail = prompt_node.children[3]
        self.assertEqual(reused_tail.priority, 10)
        # The reuse must not raise the tail's within-tier rank.
        self.assertEqual(reused_tail.priority_boost, 0)

        # Evicting the low-priority tail and the reused output never drops
        # the older priority-10 prompt.
        cache.evict(EvictParams(num_tokens=4))
        self.assertFalse(self._present(cache, [5, 6]))
        self.assertFalse(self._present(cache, [1, 2, 3, 4]))
        self.assertTrue(self._present(cache, [9, 8]))

    def test_prompt_split_passes_no_boost_under_lru(self):
        """Only priority eviction consumes the within-tier rank: under the
        default LRU policy the prompt re-insert passes no boost, so chunk
        checkpoints skip the per-node boost bookkeeping."""
        cache = TestPriorityEvictionDirection._make_cache(
            low_first=False, eviction_policy="lru"
        )
        self._insert_req_with_prompt(cache, prompt=[1, 2], output=[3, 4], priority=7)
        prompt_node = cache.root_node.children[1]
        self.assertEqual(prompt_node.priority, 7)
        self.assertEqual(prompt_node.priority_boost, 0)
        self.assertEqual(prompt_node.children[3].priority_boost, 0)


class TestHiCacheRestoredPriority(CustomTestCase):
    @staticmethod
    def _make_cache(low_first, eviction_policy="priority"):
        from sglang.test.kits.unified_radix_cache import fixtures
        from sglang.test.kits.unified_radix_cache.config import CacheConfig

        with unittest.mock.patch.object(fixtures, "get_device", return_value="cpu"):
            cache, allocator, _ = fixtures.build_fixture(
                CacheConfig(
                    page_size=1,
                    kv_size=32,
                    num_layers=1,
                    full_attention_layer_ids=(0,),
                    eviction_policy=eviction_policy,
                ),
                tree_core_backend="python",
            )
        cache.priority_sign = -1 if low_first else 1
        return cache, allocator

    @staticmethod
    def _key(tokens):
        return RadixKey(array("q", tokens))

    def test_checkpoint_conversion_is_gated_by_eviction_policy(self):
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.mixins import (
            UnifiedRadixCacheFixtures,
        )

        for policy in ("lru", "lfu", "PRIORITY"):
            for low_first in (False, True):
                for priority in (None, 100):
                    with self.subTest(
                        policy=policy, low_first=low_first, priority=priority
                    ):
                        cache, allocator = self._make_cache(low_first, policy)
                        fixture = UnifiedRadixCacheFixtures()
                        fixture.cfg = CacheConfig()
                        req, _ = fixture._make_inflight_req(
                            cache, allocator, cache.req_to_token_pool, [1, 2, 3, 4]
                        )
                        req.priority = priority
                        converts = policy.lower() == "priority" and low_first
                        with unittest.mock.patch.object(
                            cache, "_priority_sort_key", wraps=cache._priority_sort_key
                        ) as convert:
                            if not converts:
                                convert.side_effect = AssertionError(
                                    "checkpoint called conversion outside the "
                                    "reversed priority direction"
                                )
                            cache.checkpoint_into_tree(req, up_to=2)
                            cache.checkpoint_into_tree(req, up_to=4)
                            cache.advance_unpublished_req(req)
                            self.assertEqual(convert.call_count, 3 if converts else 0)
                        node = cache.tree_core.node_by_id(req.last_node)
                        expected = priority or 0
                        if converts:
                            expected = ~expected
                        self.assertEqual(node.priority, expected)

    def test_finished_checkpoint_keeps_extreme_prompt_tiers_distinct(self):
        from sglang.test.kits.unified_radix_cache.config import CacheConfig
        from sglang.test.kits.unified_radix_cache.mixins import (
            UnifiedRadixCacheFixtures,
        )

        cache, allocator = self._make_cache(low_first=True)
        fixture = UnifiedRadixCacheFixtures()
        fixture.cfg = CacheConfig()
        prompts = []
        # Insert the more urgent request first so a saturated-key collision
        # would incorrectly evict its older prompt through the LRU tiebreak.
        for tokens, priority in (
            ([1, 2, 3, 4], -(1 << 63)),
            ([5, 6, 7, 8], -(1 << 63) + 1),
        ):
            req, _ = fixture._make_inflight_req(
                cache, allocator, cache.req_to_token_pool, tokens[:2], tokens[2:]
            )
            req.priority = priority
            with unittest.mock.patch.object(req, "finished", return_value=True):
                cache.checkpoint(req, up_to=4)
            # The scheduler releases the request's tree lock on completion.
            cache.unlock(req.lock)
            req.lock = None
            match = cache.match_prefix(MatchPrefixParams(key=self._key(tokens[:2])))
            prompt = cache.tree_core.node_by_id(match.last_device_node)
            self.assertEqual(prompt.priority, ~priority)
            self.assertEqual(prompt.priority_boost, 1)
            prompts.append(prompt)

        self.assertNotEqual(prompts[0].priority, prompts[1].priority)
        cache.evict(EvictParams(num_tokens=6))
        self.assertTrue(TestPriorityEvictionDirection._present(cache, [1, 2]))
        self.assertFalse(TestPriorityEvictionDirection._present(cache, [1, 2, 3, 4]))
        self.assertFalse(TestPriorityEvictionDirection._present(cache, [5, 6]))

    def test_cache_mode_prefetch_checkpoint_and_eviction(self):
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        # Include negative keys in both directions, adjacent int64 keys, and
        # priority zero (which must not be mistaken for an omitted key).
        cases = [
            (False, -10, -100),
            (True, 10, 100),
            (True, sys.maxsize - 1, sys.maxsize),
            (False, -sys.maxsize, -sys.maxsize - 1),
            (False, 1, 0),
            (True, -1, 0),
        ]
        for low_first, high, low in cases:
            with self.subTest(low_first=low_first, high=high, low=low):
                cache, allocator = self._make_cache(low_first)
                local, restored = self._key([1, 2]), self._key([3, 4])
                cache.insert(
                    InsertParams(
                        key=local,
                        value=allocator.alloc(2),
                        priority=cache._priority_sort_key(high),
                    )
                )
                # Supply fake asynchronous I/O, retaining the real prefetch
                # submission, host insertion and device checkpoint paths.
                cache.enable_storage = True
                cache.host_memory_mode = "cache"
                cache.prefetch_threshold = 1
                cache.cache_controller = unittest.mock.Mock()
                cache.cache_controller.prefetch_rate_limited.return_value = False
                cache.cache_controller.get_prefetch_submission.return_value = None
                cache.cache_controller.prefetch_tokens_occupied = 0
                request = CacheRequestHandle("restore", 0)
                operation = SimpleNamespace(
                    handle=request,
                    completed_tokens=2,
                    hash_value=["a", "b"],
                    storage_start=0,
                    deadline_expired=False,
                    assume_stored=False,
                    pool_storage_result=None,
                )
                cache.cache_controller.submit_prefetch.return_value = SimpleNamespace(
                    operation=operation,
                    decision=None,
                )
                root = cache.tree_core.root_node_handle()
                cache.prefetch_from_storage(
                    request,
                    root,
                    restored.raw_token_ids(),
                    priority=low,
                )
                info = cache.ongoing_prefetch[request]
                cache.ongoing_prefetch[request] = info._replace(
                    host_indices=torch.tensor([10, 11]),
                )
                with unittest.mock.patch.object(
                    cache, "_check_hybrid_prefetch_result", return_value=True
                ):
                    UnifiedRadixCache._handle_prefetch_result(cache, operation)
                node = cache.tree_core.node_by_id(
                    cache.tree_core.get_child_node_ids(root)[-1]
                )
                self.assertEqual(node.priority, cache._priority_sort_key(low))
                # A real checkpoint merges with max(), so an inherited 0 or
                # root sentinel cannot be repaired here after a bad restore.
                cache.insert(
                    InsertParams(
                        key=restored,
                        value=allocator.alloc(2),
                        priority=cache._priority_sort_key(low),
                    )
                )
                cache.evict(EvictParams(num_tokens=2))
                self.assertFalse(TestPriorityEvictionDirection._present(cache, [3, 4]))
                self.assertTrue(TestPriorityEvictionDirection._present(cache, [1, 2]))

    def test_host_rematch_promotes_priority_before_device_checkpoint(self):
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

        for low_first in (False, True):
            for write_back in (False, True):
                with self.subTest(low_first=low_first, write_back=write_back):
                    cache, _ = self._make_cache(low_first)
                    core = cache.tree_core
                    core.is_write_back = write_back
                    root = core.root_node_handle()
                    low, middle, high = (100, 50, 10) if low_first else (10, 50, 100)
                    key = self._key([1, 2])
                    first = core.insert_host(
                        root,
                        key,
                        torch.tensor([10, 11]),
                        ["a", "b"],
                        priority=cache._priority_sort_key(low),
                    )
                    core.insert_host(
                        root,
                        self._key([3, 4]),
                        torch.tensor([20, 21]),
                        ["c", "d"],
                        priority=cache._priority_sort_key(middle),
                    )
                    # Two in-flight restores can publish the same path. The
                    # queued request has not checkpointed any device KV yet.
                    core.insert_host(
                        root,
                        key,
                        torch.tensor([30, 31]),
                        ["a", "b"],
                        priority=cache._priority_sort_key(high),
                    )
                    self.assertEqual(
                        core.node_by_id(first.inserted_host_node).priority,
                        cache._priority_sort_key(high),
                    )
                    eviction = core.drive_host_eviction(ComponentType.FULL, 2)
                    freed = eviction.host_frees.pop(ComponentType.FULL)
                    self.assertTrue(
                        any(
                            torch.equal(value, torch.tensor([20, 21]))
                            for value in freed
                        )
                    )
                    self.assertEqual(
                        core.node_by_id(first.inserted_host_node).priority,
                        cache._priority_sort_key(high),
                    )

    def test_host_split_promotes_only_the_matched_prefix(self):
        cache, _ = self._make_cache(low_first=True)
        core = cache.tree_core
        root = core.root_node_handle()
        first = core.insert_host(
            root,
            self._key([1, 2]),
            torch.tensor([10, 11]),
            ["a", "b"],
            priority=~100,
        )
        matched = core.insert_host(
            root,
            self._key([1]),
            torch.tensor([12]),
            ["a"],
            priority=~10,
        )
        self.assertEqual(core.node_by_id(matched.inserted_host_node).priority, ~10)
        self.assertEqual(core.node_by_id(first.inserted_host_node).priority, ~100)
        # A restore anchored below the root also protects the consumed prefix,
        # without promoting its unrelated child.
        core.insert_host(
            matched.inserted_host_node,
            self._key([3]),
            torch.tensor([13]),
            ["c"],
            priority=~0,
        )
        self.assertEqual(core.node_by_id(matched.inserted_host_node).priority, ~0)
        self.assertEqual(core.root_node.priority, ~0)
        self.assertEqual(core.node_by_id(first.inserted_host_node).priority, ~100)

    def test_host_suffix_does_not_inherit_shared_prefix_priority(self):
        for low_first in (False, True):
            with self.subTest(low_first=low_first):
                cache, allocator = self._make_cache(low_first)
                high, low = (10, 100) if low_first else (100, 10)
                high_key, low_key = map(cache._priority_sort_key, (high, low))
                core = cache.tree_core
                root = core.root_node_handle()
                # Seed a host path, then split it with a less urgent restore.
                first = core.insert_host(
                    root,
                    self._key([1, 2]),
                    torch.tensor([10, 11]),
                    ["a", "b"],
                    priority=high_key,
                )
                second = core.insert_host(
                    root,
                    self._key([1, 3]),
                    torch.tensor([12, 13]),
                    ["a", "c"],
                    priority=low_key,
                )
                self.assertEqual(
                    core.node_by_id(second.inserted_host_node).priority, low_key
                )
                self.assertEqual(
                    core.node_by_id(first.inserted_host_node).priority, high_key
                )
                shared = core.node_by_id(core.get_child_node_ids(root)[0])
                self.assertEqual(shared.priority, high_key)
                # Re-matching a path must not lower its historical priority.
                core.insert_host(
                    root,
                    self._key([1, 2]),
                    torch.tensor([14, 15]),
                    ["a", "b"],
                    priority=low_key,
                )
                self.assertEqual(
                    core.node_by_id(first.inserted_host_node).priority, high_key
                )
                # Legacy callers still inherit the anchor's priority.
                inherited = core.insert_host(
                    shared.id, self._key([4]), torch.tensor([16]), ["d"]
                )
                self.assertEqual(
                    core.node_by_id(inherited.inserted_host_node).priority, high_key
                )

    def test_boosted_prefix_survives_unboosted_within_tier(self):
        """The python tree core ranks the within-tier boost below the sort
        key: two same-priority prefixes evict tail-first, prompt-last."""
        for low_first in (False, True):
            with self.subTest(low_first=low_first):
                cache, allocator = self._make_cache(low_first)
                key = cache._priority_sort_key(10)
                cache.insert(
                    InsertParams(
                        key=self._key([1, 2]),
                        value=allocator.alloc(2),
                        priority=key,
                        priority_boost=1,
                    )
                )
                cache.insert(
                    InsertParams(
                        key=self._key([3, 4]),
                        value=allocator.alloc(2),
                        priority=key,
                    )
                )
                cache.evict(EvictParams(num_tokens=2))
                self.assertFalse(TestPriorityEvictionDirection._present(cache, [3, 4]))
                self.assertTrue(TestPriorityEvictionDirection._present(cache, [1, 2]))

    def test_reinsert_maxes_boost_and_split_inherits_it(self):
        """The prompt-split flow through the python tree core: the full-path
        insert carries no boost, the prompt re-insert raises the matched
        prefix's boost, and the split prefix inherits while the unvisited
        tail keeps its historical (zero) boost."""
        from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams

        cache, allocator = self._make_cache(low_first=False)
        cache.insert(
            InsertParams(
                key=self._key([1, 2, 3, 4]),
                value=allocator.alloc(4),
                priority=7,
            )
        )
        cache.insert(
            InsertParams(
                key=self._key([1, 2]),
                value=allocator.alloc(2),
                priority=7,
                priority_boost=1,
            )
        )
        root = cache.tree_core.root_node_handle()
        parent = cache.tree_core.node_by_id(cache.tree_core.get_child_node_ids(root)[0])
        self.assertEqual(parent.priority, 7)
        self.assertEqual(parent.priority_boost, 1)
        match = cache.match_prefix(MatchPrefixParams(key=self._key([1, 2, 3, 4])))
        tail = cache.tree_core.node_by_id(match.last_device_node)
        self.assertEqual(tail.priority, 7)
        self.assertEqual(tail.priority_boost, 0)
        # A later boost-free insert never lowers the historical boost.
        cache.insert(
            InsertParams(
                key=self._key([1, 2]),
                value=allocator.alloc(2),
                priority=7,
            )
        )
        self.assertEqual(
            cache.tree_core.node_by_id(
                cache.tree_core.get_child_node_ids(root)[0]
            ).priority_boost,
            1,
        )

    def test_low_priority_reuse_never_raises_the_tier_rank(self):
        """A priority-1 prompt that reuses a priority-10 output must not
        raise the output's within-tier rank: the (priority, boost) pair
        maxes as a unit, so an older priority-10 prompt is not evicted
        first."""
        cache, allocator = self._make_cache(low_first=False)
        # An older priority-10 prompt.
        cache.insert(
            InsertParams(
                key=self._key([9, 8]),
                value=allocator.alloc(2),
                priority=10,
                priority_boost=1,
            )
        )
        # A priority-10 request: full sequence, then its prompt re-insert.
        cache.insert(
            InsertParams(
                key=self._key([1, 2, 3, 4]),
                value=allocator.alloc(4),
                priority=10,
            )
        )
        cache.insert(
            InsertParams(
                key=self._key([1, 2]),
                value=allocator.alloc(2),
                priority=10,
                priority_boost=1,
            )
        )
        # A priority-1 prompt reuses the priority-10 output and re-inserts
        # its own prompt with the within-tier boost.
        cache.insert(
            InsertParams(
                key=self._key([1, 2, 3, 4]),
                value=allocator.alloc(4),
                priority=1,
                priority_boost=1,
            )
        )
        prompt = cache.tree_core.node_by_id(
            cache.match_prefix(
                MatchPrefixParams(key=self._key([1, 2]))
            ).last_device_node
        )
        self.assertEqual((prompt.priority, prompt.priority_boost), (10, 1))
        reused_tail = cache.tree_core.node_by_id(
            cache.match_prefix(
                MatchPrefixParams(key=self._key([1, 2, 3, 4]))
            ).last_device_node
        )
        # The reuse must not raise the tail's within-tier rank.
        self.assertEqual((reused_tail.priority, reused_tail.priority_boost), (10, 0))
        # Evicting two tokens drops the reused tail, never the older
        # priority-10 prompt.
        cache.evict(EvictParams(num_tokens=2))
        self.assertFalse(TestPriorityEvictionDirection._present(cache, [1, 2, 3, 4]))
        self.assertTrue(TestPriorityEvictionDirection._present(cache, [9, 8]))


class TestFlexKVRestoredPriority(CustomTestCase):
    """Both FlexKV load paths must stamp the restored suffix with the
    restoring request's eviction sort key instead of inheriting the
    anchor's: with low values first, a priority-100 restore under a
    priority-0 anchor would otherwise keep the anchor's key and a
    priority-50 leaf would be evicted before it."""

    @staticmethod
    def _import_flexkv():
        import sys

        # The connector module requires the native FlexKV package; the
        # restore paths under test only need its name resolvable.
        connector = unittest.mock.Mock(FlexKVConnector=object)
        with unittest.mock.patch.dict(
            sys.modules,
            {"sglang.srt.mem_cache.storage.flexkv.flexkv_connector": connector},
        ):
            from sglang.srt.mem_cache.storage.flexkv import flexkv_radix_cache
            from sglang.srt.mem_cache.storage.flexkv.flexkv_radix_cache import (
                FlexKVMode,
                FlexKVRadixCache,
                _LoadBackMarker,
            )
        return FlexKVMode, FlexKVRadixCache, _LoadBackMarker, flexkv_radix_cache

    @staticmethod
    def _make_cache(low_first: bool) -> RadixCache:
        return TestPriorityEvictionDirection._make_cache(low_first)

    @staticmethod
    def _insert_req(cache: RadixCache, tokens, priority) -> None:
        TestPriorityEvictionDirection._insert_req(None, cache, tokens, priority)

    @staticmethod
    def _present(cache, tokens) -> bool:
        return TestPriorityEvictionDirection._present(cache, tokens)

    @staticmethod
    def _as_flexkv(cache: RadixCache, FlexKVRadixCache):
        """A FlexKVRadixCache view over the RadixCache's state: the restore
        methods resolve through the FlexKV class while sharing the tree."""
        flexkv = FlexKVRadixCache.__new__(FlexKVRadixCache)
        flexkv.__dict__.update(cache.__dict__)
        return flexkv

    @staticmethod
    def _restoring_allocator():
        """Allocator double for _allocate_and_load: enough capacity, and
        absorbs every free call the evict/insert paths can make."""
        return SimpleNamespace(
            device=torch.device("cpu"),
            page_size=1,
            available_size=lambda: 64,
            alloc=lambda n: torch.arange(n, dtype=torch.int64),
            free=lambda slots: None,
            free_segment=lambda *args, **kwargs: None,
        )

    def test_mp_load_back_stamps_restoring_request_key(self):
        FlexKVMode, FlexKVRadixCache, _LoadBackMarker, module = self._import_flexkv()
        assert FlexKVMode  # imported for the IP test below

        for low_first in (False, True):
            with self.subTest(low_first=low_first):
                cache = self._make_cache(low_first)
                self._insert_req(cache, [1, 2], priority=0)
                self._insert_req(cache, [5, 6, 7, 8], priority=50)
                anchor = cache.root_node.children[1]

                handle = CacheRequestHandle("restore", 0)
                cache._load_markers = {
                    handle: _LoadBackMarker(
                        key=RadixKey(array("q", [1, 2, 3, 4])), value_numel=2
                    )
                }
                cache.flexkv_connector = unittest.mock.Mock()
                cache.flexkv_connector.retrieve_kv.return_value = 2
                cache.token_to_kv_pool_allocator = self._restoring_allocator()
                req = SimpleNamespace(priority=100, cache_request_handle=handle)
                with unittest.mock.patch.object(
                    module, "shares_memory", return_value=False
                ):
                    num, node = self._as_flexkv(cache, FlexKVRadixCache).init_load_back(
                        InitLoadBackParams(
                            best_match_node=anchor, host_hit_length=2, req=req
                        )
                    )
                self.assertEqual(num, 2)
                suffix = anchor.children[3]
                expected = ~100 if low_first else 100
                self.assertEqual(suffix.priority, expected)
                self.assertNotEqual(suffix.priority, anchor.priority)

                # The restoring request's own checkpoint cannot repair an
                # inherited key (max() only raises), so the stamp decides
                # the eviction order.
                cache.evict(EvictParams(num_tokens=2))
                if low_first:
                    # Bot scenario: the priority-100 suffix goes before the
                    # priority-50 leaf; an inherited anchor key (-1) would
                    # have kept the suffix and evicted the leaf first.
                    self.assertFalse(self._present(cache, [1, 2, 3, 4]))
                    self.assertTrue(self._present(cache, [5, 6, 7, 8]))
                else:
                    # Normal direction: 50 is the lower priority, so the
                    # leaf goes first; an inherited anchor key (0) would
                    # have evicted the suffix before the leaf.
                    self.assertFalse(self._present(cache, [5, 6, 7, 8]))
                    self.assertTrue(self._present(cache, [1, 2, 3, 4]))
                self.assertTrue(self._present(cache, [1, 2]))

    def test_ip_match_prefix_stamps_restoring_request_key(self):
        FlexKVMode, FlexKVRadixCache, _LoadBackMarker, module = self._import_flexkv()

        for low_first in (False, True):
            with self.subTest(low_first=low_first):
                cache = self._make_cache(low_first)
                self._insert_req(cache, [1, 2], priority=0)
                anchor = cache.root_node.children[1]

                cache._mode = FlexKVMode.IP
                cache.flexkv_connector = unittest.mock.Mock()
                cache.flexkv_connector.lookup_kv.return_value = (0, 2)
                cache.flexkv_connector.start_load_kv_layerwise.return_value = (2, None)
                cache.token_to_kv_pool_allocator = self._restoring_allocator()
                req = SimpleNamespace(priority=100)
                with unittest.mock.patch.object(
                    module, "shares_memory", return_value=False
                ):
                    result = self._as_flexkv(cache, FlexKVRadixCache).match_prefix(
                        MatchPrefixParams(
                            key=RadixKey(array("q", [1, 2, 3, 4])), req=req
                        )
                    )
                self.assertEqual(result.device_prefix_len, 4)
                suffix = anchor.children[3]
                expected = ~100 if low_first else 100
                self.assertEqual(suffix.priority, expected)
                self.assertEqual(result.last_device_node, suffix)

    def test_ip_match_prefix_without_req_inherits_anchor_key(self):
        FlexKVMode, FlexKVRadixCache, _LoadBackMarker, module = self._import_flexkv()

        cache = self._make_cache(low_first=True)
        self._insert_req(cache, [1, 2], priority=0)
        anchor = cache.root_node.children[1]

        cache._mode = FlexKVMode.IP
        cache.flexkv_connector = unittest.mock.Mock()
        cache.flexkv_connector.lookup_kv.return_value = (0, 2)
        cache.flexkv_connector.start_load_kv_layerwise.return_value = (2, None)
        cache.token_to_kv_pool_allocator = self._restoring_allocator()
        with unittest.mock.patch.object(module, "shares_memory", return_value=False):
            result = self._as_flexkv(cache, FlexKVRadixCache).match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", [1, 2, 3, 4])), req=None)
            )
        # Legacy callers without a request keep the documented fallback:
        # the suffix inherits the anchor's key.
        suffix = anchor.children[3]
        self.assertEqual(suffix.priority, anchor.priority)
        self.assertEqual(result.device_prefix_len, 4)


if __name__ == "__main__":
    unittest.main()
