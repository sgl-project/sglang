import itertools
import unittest
from array import array
from unittest.mock import DEFAULT, patch

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.schedule_policies.bounded_lpm import BoundedLpmAdmission
from sglang.srt.managers.schedule_policies.planner import (
    FORCED_SKIP_MAX_IN_A_ROW,
    SchedulePlanner,
)
from sglang.srt.managers.schedule_policies.policy import SchedulePolicy
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.common import ceil_div
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_req(rid, origin_input_text, origin_input_ids, sampling_params=None, **kwargs):
    if sampling_params is None:
        sampling_params = SamplingParams()
    return Req(
        rid,
        origin_input_text,
        array("q", origin_input_ids),
        sampling_params,
        **kwargs,
    )


def _make_planner(policy, *, tree_cache=None, priority=False, low_first=False, **kw):
    return SchedulePlanner(
        policy=policy,
        tree_cache=tree_cache or RadixCache.create_simulated(),
        enable_hierarchical_cache=False,
        enable_priority_scheduling=priority,
        schedule_low_priority_values_first=low_first,
        **kw,
    )


def _mixed_queue(n):
    """Mixed priorities, output budgets, routing keys, and prefixes shared past
    the in-batch dedupe threshold."""
    queue = []
    for i in range(n):
        req = _make_req(
            f"r{i}",
            "",
            [i % 3] * 40 + [i],
            SamplingParams(max_new_tokens=1 + i % 11),
            priority=i % 3,
            routing_key=f"k{i % 4}",
        )
        req.time_stats.wait_queue_entry_time = float(i)
        queue.append(req)
    return queue


def _running():
    return [
        _make_req(f"run{i}", "", [0], routing_key=key)
        for i, key in enumerate(["k1", "k1", "k2"])
    ]


class _ServerArgsTestCase(CustomTestCase):
    def setUp(self):
        # Ranking reads the disaggregation, memory, and encoder replay config.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)


class TestPolicyOrder(_ServerArgsTestCase):
    def test_calc_priority_returns_a_permutation(self):
        for policy in SchedulePolicy:
            for priority in (False, True):
                for n in (8, 200):
                    with self.subTest(policy=policy.value, priority=priority, n=n):
                        planner = _make_planner(policy.value, priority=priority)
                        queue = _mixed_queue(n)
                        order = planner.calc_priority(
                            list(queue), running_reqs=_running()
                        )
                        self.assertCountEqual(map(id, order), map(id, queue))
        with self.subTest(policy="lpm", bounded_batch=True):
            planner = _make_planner("lpm")
            planner._bounded._should_start_batch = lambda waiting: True
            queue = _mixed_queue(200)
            order = planner.calc_priority(list(queue))
            self.assertTrue(planner.bounded_lpm_active)
            self.assertCountEqual(map(id, order), map(id, queue))

    def test_priority_scheduling_puts_the_chosen_priority_first(self):
        for policy in ("fcfs", "lof", "lpm"):
            for low_first in (False, True):
                for n in (8, 200):
                    with self.subTest(policy=policy, low_first=low_first, n=n):
                        planner = _make_planner(
                            policy, priority=True, low_first=low_first
                        )
                        order = planner.calc_priority(_mixed_queue(n))
                        priorities = [r.priority for r in order]
                        self.assertEqual(
                            priorities, sorted(priorities, reverse=not low_first)
                        )

    def test_cache_agnostic_policies_follow_their_defining_order(self):
        queue = _mixed_queue(8)
        with self.subTest("fcfs keeps arrival order"):
            self.assertEqual(_make_planner("fcfs").calc_priority(list(queue)), queue)
        with self.subTest("lof puts the longest output budget first"):
            order = _make_planner("lof").calc_priority(list(queue))
            budgets = [r.sampling_params.max_new_tokens for r in order]
            self.assertEqual(budgets, sorted(budgets, reverse=True))
        with self.subTest("routing-key puts the key most frequent in running first"):
            counts = {"k1": 2, "k2": 1}
            order = _make_planner("routing-key").calc_priority(
                list(queue), running_reqs=_running()
            )
            ranks = [-counts.get(r.routing_key, 0) for r in order]
            self.assertEqual(ranks, sorted(ranks))


class TestRankersAreReadOnly(_ServerArgsTestCase):
    """A ranker reads matches the planner made; it writes no request or tree state."""

    TREE_WRITES = (
        "match_prefix",
        "touch_prefix",
        "insert",
        "evict",
        "inc_lock_ref",
        "dec_lock_ref",
    )

    def test_sort_writes_no_request_or_tree_state(self):
        for policy, priority in itertools.product(SchedulePolicy, (False, True)):
            with self.subTest(policy=policy.value, priority=priority):
                planner = _make_planner(policy.value, priority=priority)
                queue = _mixed_queue(8)
                planner.calc_priority(queue)
                before = [dict(vars(r)) for r in queue]
                tree = planner.tree_cache
                # Record every attribute assignment during the sort, so a ranker
                # writing a value the planner already set is still caught.
                assigned = []
                original_setattr = Req.__setattr__

                def spy(req, name, value):
                    assigned.append(f"{req.rid}.{name}")
                    original_setattr(req, name, value)

                with (
                    patch.multiple(
                        tree,
                        **{
                            name: DEFAULT
                            for name in self.TREE_WRITES
                            if hasattr(tree, name)
                        },
                    ) as writes,
                    patch.object(Req, "__setattr__", spy),
                ):
                    planner.ranker.sort(
                        list(queue),
                        set(),
                        processed_tokens=1000,
                        running_reqs=queue[:2],
                    )
                self.assertEqual(assigned, [])
                for name, mock in writes.items():
                    self.assertFalse(mock.called, name)
                for req, snapshot in zip(queue, before):
                    self.assertEqual(vars(req).keys(), snapshot.keys())
                    for key, value in vars(req).items():
                        self.assertIs(value, snapshot[key], f"{req.rid}.{key}")


class TestSchedulePolicyMediaIdentity(CustomTestCase):
    def test_in_batch_prefix_uses_complete_media_identity_and_caller_salt(self):
        planner = _make_planner("lpm")
        waiting = []
        for rid, digest, salt in (
            ("first", b"a" * 32, "tenant"),
            ("duplicate", b"a" * 32, "tenant"),
            ("different-image", b"b" * 32, "tenant"),
            ("other-tenant", b"a" * 32, "other"),
        ):
            item = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(4, 4)])
            item.set_identity(digest)
            # A deliberately shared one-token placeholder must not collapse two
            # distinct media histories or the plain text that follows them.
            req = _make_req(rid, "", [1, 2, 3, 4, 1000001] + [5] * 63, cache_salt=salt)
            req.media_prefix_enabled = True
            req.extend_image_inputs(
                MultimodalInputs(mm_items=[item], causal_media_prefix=True)
            )
            waiting.append(req)
        self.assertEqual(planner._compute_prefix_matches(waiting), {"duplicate"})
        self.assertEqual(
            [req.rid for req in planner.calc_priority(waiting)],
            ["first", "different-image", "other-tenant", "duplicate"],
        )


class TestHrrn(CustomTestCase):
    def make_req(self, rid, prompt_len, *, cached=0, arrived_at=0):
        req = _make_req(rid, "", list(range(prompt_len)))
        req.num_matched_prefix_tokens = cached
        req.arrival_processed_tokens = arrived_at
        return req

    def rank(self, queue, processed_tokens):
        planner = _make_planner("hrrn")
        with patch.object(planner, "_compute_prefix_matches", return_value=set()):
            order = planner.calc_priority(queue, processed_tokens=processed_tokens)
        return [r.rid for r in order]

    def test_highest_response_ratio_goes_first(self):
        # ratio = prefill tokens processed while waiting / uncached prompt tokens
        with self.subTest("equal wait: less uncached work first"):
            queue = [self.make_req("long", 10), self.make_req("mid", 3)]
            queue.append(self.make_req("short", 1))
            self.assertEqual(self.rank(queue, 1000), ["short", "mid", "long"])
        with self.subTest("a cached prefix is not uncached work"):
            queue = [self.make_req("cold", 100), self.make_req("hot", 100, cached=90)]
            self.assertEqual(self.rank(queue, 1000), ["hot", "cold"])
        with self.subTest("a long wait overtakes a new short request"):
            queue = [
                self.make_req("short_new", 1, arrived_at=100_000),
                self.make_req("long_old", 100),
            ]
            self.assertEqual(self.rank(queue, 100_000), ["long_old", "short_new"])


class TestShortestPrefillFirst(_ServerArgsTestCase):
    def setUp(self):
        super().setUp()
        self.planner = _make_planner("shortest-prefill-first")

    def make_req(self, rid, uncached, *, cached=0, arrived=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def rank(self, queue, deprioritized=()):
        with patch.object(
            self.planner, "_compute_prefix_matches", return_value=set(deprioritized)
        ):
            return [r.rid for r in self.planner.calc_priority(queue)]

    def test_less_uncached_work_goes_first(self):
        with self.subTest("a cached prefix is not work"):
            queue = [self.make_req("long", 1024), self.make_req("short", 32)]
            queue.append(self.make_req("cached", 16, cached=4096))
            self.assertEqual(self.rank(queue), ["cached", "short", "long"])
        with self.subTest("retracted output is work"):
            replay = self.make_req("replay", 16, cached=1024)
            replay.output_ids.extend([0] * 64)
            queue = [replay, self.make_req("short", 32)]
            self.assertEqual(self.rank(queue), ["short", "replay"])
        with self.subTest("a staged storage prefix is not work"):
            staged = self.make_req("staged", 4096, cached=512)
            staged_end = {staged.cache_request_handle: 4600}
            with patch.object(
                self.planner.tree_cache,
                "staged_storage_prefix_end",
                side_effect=lambda handle: staged_end.get(handle, 0),
            ):
                queue = [self.make_req("short", 1024), staged]
                self.assertEqual(self.rank(queue), ["staged", "short"])
        with self.subTest("equal work keeps arrival order"):
            queue = [
                self.make_req("a", 32, arrived=2),
                self.make_req("z", 32, arrived=1),
            ]
            self.assertEqual(self.rank(queue), ["z", "a"])
        with self.subTest("a deprioritized duplicate goes last"):
            queue = [self.make_req("duplicate", 1), self.make_req("other", 1024)]
            self.assertEqual(self.rank(queue, {"duplicate"}), ["other", "duplicate"])

    def test_a_shared_prefix_is_led_by_its_shorter_request(self):
        # long and short share 32 tokens, the dedupe threshold.
        shared = list(range(32))
        long = _make_req("long", "", shared + list(range(1000, 5000)))
        other = _make_req("other", "", list(range(20000, 26000)))
        short = _make_req("short", "", shared + list(range(9000, 9393)))
        for arrived, req in enumerate([long, other, short]):
            req.full_untruncated_fill_ids = req.origin_input_ids[:]
            req.time_stats.wait_queue_entry_time = arrived
        queue = self.planner.calc_priority([long, other, short])
        self.assertEqual([req.rid for req in queue], ["short", "other", "long"])

    def test_aging_bounds_a_wait(self):
        planner = _make_planner(
            "shortest-prefill-first", shortest_prefill_aging_factor=0.5
        )
        old_long = self.make_req("old_long", 1000)
        new_short = self.make_req("new_short", 10)
        new_short.arrival_processed_tokens = 3000
        queue = [new_short, old_long]
        # rank = uncached work - 0.5 * prefill tokens processed while waiting
        planner.ranker.sort(queue, set(), processed_tokens=1000)
        self.assertEqual(queue, [new_short, old_long])
        planner.ranker.sort(queue, set(), processed_tokens=3000)
        self.assertEqual(queue, [old_long, new_short])

    def test_chunk_limit_reserves_whole_pages_only_for_requests_ranked_ahead(self):
        page = 256
        continuation = self.make_req("continuation", 16384)

        def limit(waiting, budget, planner=self.planner, processed_tokens=0):
            return planner.next_chunk_tokens(
                continuation, waiting, budget, page, processed_tokens=processed_tokens
            )

        for works in ([512, 1024], [257], [3840]):
            with self.subTest(ranked_ahead=works):
                waiting = [self.make_req(f"r{i}", w) for i, w in enumerate(works)]
                cap = limit(waiting, 4096)
                reserved = sum(ceil_div(w, page) * page for w in works)
                self.assertEqual(cap % page, 0)
                self.assertGreaterEqual(cap, page)
                self.assertLessEqual(cap + reserved, 4096)
        with self.subTest("a budget that is not a page multiple"):
            waiting = [self.make_req("ahead", 1000)]
            reserved = ceil_div(1000, page) * page
            cap = limit(waiting, 4100)
            self.assertEqual(cap % page, 0)
            self.assertGreaterEqual(cap, page)
            self.assertLessEqual(cap + reserved, 4100)
        for name, waiting, budget in [
            ("nothing waits", [], 4096),
            ("not ranked ahead", [self.make_req("same", 16384)], 4096),
            ("leaves the chunk no page", [self.make_req("too-large", 4096)], 4096),
            ("budget below two pages", [self.make_req("short", 1)], 256),
        ]:
            with self.subTest(name):
                self.assertEqual(limit(waiting, budget), budget)
        with self.subTest("aging ranks the old continuation ahead"):
            aging = _make_planner(
                "shortest-prefill-first", shortest_prefill_aging_factor=0.5
            )
            fresh_short = self.make_req("fresh_short", 10)
            fresh_short.arrival_processed_tokens = 40000
            self.assertEqual(
                limit([fresh_short], 4096, planner=aging, processed_tokens=40000),
                4096,
            )


class TestForcedChunkSkip(_ServerArgsTestCase):
    def skips(self, planner, passes):
        chunked = _make_req("chunked", "", list(range(64)))
        return [
            planner.next_chunk_tokens(chunked, [], 4096, 16, processed_tokens=0) == 0
            for _ in range(passes)
        ]

    def test_forced_skips_agree_across_ranks_and_end(self):
        for prob in (0.5, 1.0):
            with (
                self.subTest(prob=prob),
                envs.SGLANG_TEST_FORCE_SKIP_CHUNK_PROB.override(prob),
            ):
                skips = self.skips(_make_planner("fcfs"), 64)
                self.assertEqual(skips, self.skips(_make_planner("fcfs"), 64))
                self.assertIn(True, skips)
                runs = [
                    len(list(g)) for skipped, g in itertools.groupby(skips) if skipped
                ]
                self.assertLessEqual(max(runs), FORCED_SKIP_MAX_IN_A_ROW)


class TestAdmissionMatchedPrefixTokens(CustomTestCase):
    PREFIX = list(range(64))

    def test_rematch_after_retraction_records_again(self):
        # Load snapshots and cache-hit reporting read the field after
        # admission; retraction zeroes it, and the next match must set it again.
        tree_cache = RadixCache.create_simulated()
        tree_cache.insert(InsertParams(key=RadixKey(token_ids=array("q", self.PREFIX))))
        req = _make_req("warm", "", self.PREFIX + [7, 8, 9])
        req.init_next_round_input(tree_cache)
        req.reset_for_retract()
        self.assertEqual(req.num_matched_prefix_tokens, 0)
        req.init_next_round_input(tree_cache)
        self.assertEqual(req.num_matched_prefix_tokens, len(self.PREFIX))


class TestShortestPrefillFirstWithPriority(CustomTestCase):
    def setUp(self):
        # calc_priority and the chunk reservation read the server config.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def make_policy(self, *, low_values_first=False):
        return SchedulePlanner(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=low_values_first,
        )

    def make_req(self, rid, uncached, *, priority, arrived=0, prefix=()):
        req = _make_req(
            rid,
            "",
            list(prefix) + list(range(1000, 1000 + uncached)),
            priority=priority,
        )
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def sort(self, policy, queue):
        with patch.object(policy, "_compute_prefix_matches", return_value=set()):
            return [r.rid for r in policy.calc_priority(queue)]

    def test_priority_outranks_shorter_work(self):
        queue = [
            self.make_req("low_short", 32, priority=0, arrived=1),
            self.make_req("high_long", 1024, priority=10, arrived=2),
            self.make_req("high_short", 64, priority=10, arrived=3),
        ]
        self.assertEqual(
            self.sort(self.make_policy(), queue),
            ["high_short", "high_long", "low_short"],
        )
        self.assertEqual(
            self.sort(self.make_policy(low_values_first=True), queue),
            ["low_short", "high_short", "high_long"],
        )

    def test_shared_prefix_leader_is_highest_priority(self):
        """Of two requests sharing a prefix, the one that runs first must be the
        higher-priority one, not the shorter one, or the low-priority request
        is the only one prefilling that prefix."""
        shared = list(range(32))
        high_long = self.make_req("high_long", 4000, priority=10, prefix=shared)
        high_other = self.make_req("high_other", 6000, priority=10, arrived=1)
        low_short = self.make_req("low_short", 400, priority=0, prefix=shared)
        order = self.make_policy().calc_priority([low_short, high_other, high_long])
        self.assertEqual(
            [r.rid for r in order], ["high_long", "high_other", "low_short"]
        )

    def test_chunk_limit_reserves_for_higher_priority_only(self):
        policy = self.make_policy()
        # A shorter lower-priority request does not rank ahead of the chunk.
        self.assertEqual(
            policy.next_chunk_tokens(
                self.make_req("high_chunk", 16384, priority=10),
                [self.make_req("low_short", 512, priority=0)],
                4096,
                256,
                processed_tokens=0,
            ),
            4096,
        )
        # A longer higher-priority request does.
        self.assertEqual(
            policy.next_chunk_tokens(
                self.make_req("low_chunk", 1024, priority=0),
                [self.make_req("high_long", 2048, priority=10)],
                4096,
                256,
                processed_tokens=0,
            ),
            2048,
        )

    def test_decode_server_keeps_prealloc_prefix(self):
        """A PD decode server sorts by priority only; matching would overwrite
        the prefix_len and last_node set at prealloc or retraction."""
        prompt = list(range(64))
        policy = self.make_policy()
        policy.tree_cache.insert(
            InsertParams(key=RadixKey(token_ids=array("q", prompt)))
        )
        low = self.make_req("low", 8, priority=0, prefix=prompt)
        high = self.make_req("high", 512, priority=10, arrived=1, prefix=prompt)
        for req in (low, high):
            req.prefix_len = 0
        last_nodes = [low.last_node, high.last_node]

        with get_context().override_server_args(disaggregation_mode="decode"):
            order = policy.calc_priority([low, high])

        self.assertEqual([r.rid for r in order], ["high", "low"])
        self.assertEqual([low.prefix_len, high.prefix_len], [0, 0])
        self.assertEqual([low.last_node, high.last_node], last_nodes)


class TestLpmWithPriority(_ServerArgsTestCase):
    def make_planner(self, tree_cache=None):
        return _make_planner("lpm", tree_cache=tree_cache, priority=True)

    def make_req(self, rid, *, priority, cached=0, arrived=0.0):
        req = _make_req(rid, "", list(range(cached + 8)), priority=priority)
        req.num_matched_prefix_tokens = cached
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def sort(self, planner, queue):
        # Keep the num_matched_prefix_tokens set by make_req.
        with patch.object(planner, "_compute_prefix_matches", return_value=set()):
            return [r.rid for r in planner.calc_priority(queue)]

    def test_priority_outranks_cache_hit(self):
        queue = [
            self.make_req("low_hot", priority=0, cached=100_000, arrived=1),
            self.make_req("high_cold", priority=10, cached=0, arrived=2),
            self.make_req("high_hot", priority=10, cached=50_000, arrived=3),
        ]
        self.assertEqual(
            self.sort(self.make_planner(), queue), ["high_hot", "high_cold", "low_hot"]
        )

    def test_late_high_priority_leads_a_long_queue(self):
        """A bounded batch or the prefix-match window must not hold a later
        high-priority request behind lower-priority ones."""
        planner = self.make_planner()
        queue = [
            self.make_req(f"low{i}", priority=0, cached=i, arrived=float(i))
            for i in range(200)
        ]
        with patch.object(
            BoundedLpmAdmission, "_should_start_batch", return_value=True
        ):
            self.sort(planner, queue)
            queue.append(self.make_req("late_high", priority=10, arrived=1_000.0))
            self.assertEqual(self.sort(planner, queue)[0], "late_high")

    def test_decode_server_keeps_prealloc_prefix(self):
        """A PD decode server sorts by priority only; matching would overwrite
        the prefix_len and last_node set at prealloc or retraction."""
        prompt = list(range(64))
        tree_cache = RadixCache.create_simulated()
        tree_cache.insert(InsertParams(key=RadixKey(token_ids=array("q", prompt))))
        planner = self.make_planner(tree_cache=tree_cache)
        low = _make_req("low", "", prompt + [1], priority=0)
        high = _make_req("high", "", prompt + [2], priority=10)
        for i, req in enumerate((low, high)):
            req.prefix_len = 0
            req.time_stats.wait_queue_entry_time = float(i)
        retracted_last_node = high.last_node

        with get_context().override_server_args(disaggregation_mode="decode"):
            order = planner.calc_priority([low, high])

        self.assertEqual([r.rid for r in order], ["high", "low"])
        self.assertEqual([r.prefix_len for r in order], [0, 0])
        self.assertIs(high.last_node, retracted_last_node)

    def test_cache_agnostic_policy_on_decode_server_keeps_prealloc_match_state(self):
        """A decode server does not prefill, so a fast-match cache must not be
        matched for the waiting requests of fcfs or lof."""
        prompt = list(range(64))
        for policy in ("fcfs", "lof"):
            with self.subTest(policy=policy):
                tree_cache = RadixCache.create_simulated()
                tree_cache.insert(
                    InsertParams(key=RadixKey(token_ids=array("q", prompt)))
                )
                # RadixCache reports no fast match; a cache that does is the
                # one a non-decode server would match for the waiting queue.
                tree_cache.supports_fast_match_prefix = lambda: True
                planner = _make_planner(policy, tree_cache=tree_cache)
                queue = [_make_req(f"r{i}", "", prompt + [i]) for i in range(3)]
                for req in queue:
                    req.prefix_len = 0
                before = [(r.prefix_len, r.last_node) for r in queue]

                with get_context().override_server_args(disaggregation_mode="decode"):
                    planner.calc_priority(queue)

                for req, (prefix_len, last_node) in zip(queue, before):
                    self.assertEqual(req.prefix_len, prefix_len, req.rid)
                    self.assertIs(req.last_node, last_node, req.rid)


class TestRetractPreservesAgingCredit(_ServerArgsTestCase):
    def _make_enqueue_host(self):
        from types import SimpleNamespace

        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
        )

        host = Scheduler.__new__(Scheduler)
        host.waiting_queue = IndexedReqList(ListKind.WAITING)
        host.processed_tokens_counter = 0
        host.uocr_runtime = None
        host.max_queued_requests = None
        host.enable_priority_scheduling = False
        host.abort_on_priority_when_disabled = False
        host.invariant_checker = SimpleNamespace(expect_output=lambda _r: None)
        host._flush_linker_ingress_batch = lambda: None
        host._uses_pp_linker_boundary = lambda: False
        host._prefetch_kvcache = lambda _r: None
        return host

    def test_retracted_request_keeps_token_and_wall_arrival_across_policies(self):
        from sglang.srt.managers.schedule_policies.rankers.cache_agnostic import (
            FcfsRanker,
        )
        from sglang.srt.managers.schedule_policies.rankers.hrrn import HrrnRanker
        from sglang.srt.managers.schedule_policies.rankers.shortest_prefill import (
            ShortestPrefillFirstRanker,
        )
        from sglang.srt.managers.schedule_policies.rankers.uniboost import (
            UniBoostRanker,
        )

        host = self._make_enqueue_host()
        retracted = _make_req("retracted", "", list(range(1000)), priority=1)
        fresh = _make_req("fresh", "", list(range(2000, 2900)), priority=1)
        for req in (retracted, fresh):
            req.num_matched_prefix_tokens = 0

        with patch(
            "sglang.srt.observability.req_time_stats.time.perf_counter",
            side_effect=[10.0, 20.0, 30.0],
        ):
            host.processed_tokens_counter = 0
            host._add_request_to_queue(retracted, is_retracted=False)

            # Admitted, then newer request arrives after enough tokens for
            # token-based aging to outweigh the 100-token work difference.
            host.waiting_queue._leave([retracted])
            retracted._list = None
            host.processed_tokens_counter = 15_000
            host._add_request_to_queue(fresh, is_retracted=False)

            # Retracted back to waiting queue at processed_tokens=20_000, t=30.0.
            host.processed_tokens_counter = 20_000
            host._add_request_to_queue(retracted, is_retracted=True)

        self.assertEqual(retracted.arrival_processed_tokens, 0)
        self.assertAlmostEqual(retracted.time_stats.first_wait_queue_entry_time, 10.0)
        self.assertAlmostEqual(retracted.time_stats.wait_queue_entry_time, 30.0)

        tree_cache = RadixCache.create_simulated()
        with self.subTest("hrrn"):
            q = [fresh, retracted]
            HrrnRanker().sort(q, set(), processed_tokens=20_000)
            self.assertEqual([r.rid for r in q], ["retracted", "fresh"])
        with self.subTest("shortest-prefill-first with aging"):
            q = [fresh, retracted]
            ShortestPrefillFirstRanker(tree_cache, aging_factor=1.0).sort(
                q, set(), processed_tokens=20_000
            )
            self.assertEqual([r.rid for r in q], ["retracted", "fresh"])
        with self.subTest("uniboost wall-clock and rank-invariant"):
            for rank_invariant in (False, True):
                q = [fresh, retracted]
                UniBoostRanker(
                    tree_cache,
                    gamma=1.0,
                    gamma_ada=None,
                    rank_invariant=rank_invariant,
                ).sort(q, set(), processed_tokens=20_000)
                self.assertEqual(
                    [r.rid for r in q],
                    ["retracted", "fresh"],
                    f"rank_invariant={rank_invariant}",
                )
        with self.subTest("fcfs with equal priority"):
            q = [fresh, retracted]
            FcfsRanker(priority_sign=-1).sort(q, set())
            self.assertEqual([r.rid for r in q], ["retracted", "fresh"])

    def test_bare_requeue_after_reset_for_retract_preserves_aging_across_policies(self):
        """Priority preemption and retract_all call req.reset_for_retract()
        followed by bare _add_request_to_queue(req) (default is_retracted=False);
        both arrival_processed_tokens and first_wait_queue_entry_time must stay
        intact so single-rank and rank-invariant policies agree."""
        from sglang.srt.managers.schedule_policies.rankers.hrrn import HrrnRanker
        from sglang.srt.managers.schedule_policies.rankers.shortest_prefill import (
            ShortestPrefillFirstRanker,
        )
        from sglang.srt.managers.schedule_policies.rankers.uniboost import (
            UniBoostRanker,
        )

        host = self._make_enqueue_host()
        retracted = _make_req("retracted", "", list(range(1000)), priority=1)
        fresh = _make_req("fresh", "", list(range(2000, 2900)), priority=1)
        for req in (retracted, fresh):
            req.num_matched_prefix_tokens = 0

        with patch(
            "sglang.srt.observability.req_time_stats.time.perf_counter",
            side_effect=[10.0, 20.0, 30.0],
        ):
            host.processed_tokens_counter = 0
            host._add_request_to_queue(retracted)

            host.waiting_queue._leave([retracted])
            retracted._list = None
            host.processed_tokens_counter = 15_000
            host._add_request_to_queue(fresh)

            # Simulate priority preemption / retract_all bare requeue path.
            retracted.reset_for_retract()
            self.assertTrue(retracted.is_retracted)
            host.processed_tokens_counter = 20_000
            host._add_request_to_queue(retracted)

        self.assertEqual(retracted.arrival_processed_tokens, 0)
        self.assertAlmostEqual(retracted.time_stats.first_wait_queue_entry_time, 10.0)
        self.assertAlmostEqual(retracted.time_stats.wait_queue_entry_time, 30.0)

        tree_cache = RadixCache.create_simulated()
        for rank_invariant in (True, False):
            with self.subTest(policy="uniboost", rank_invariant=rank_invariant):
                q = [fresh, retracted]
                UniBoostRanker(
                    tree_cache,
                    gamma=1.0,
                    gamma_ada=None,
                    rank_invariant=rank_invariant,
                    priority_sign=1,
                ).sort(q, set(), processed_tokens=20_000)
                self.assertEqual([r.rid for r in q], ["retracted", "fresh"])
        with self.subTest(policy="hrrn"):
            q = [fresh, retracted]
            HrrnRanker().sort(q, set(), processed_tokens=20_000)
            self.assertEqual([r.rid for r in q], ["retracted", "fresh"])
        with self.subTest(policy="shortest-prefill-first"):
            q = [fresh, retracted]
            ShortestPrefillFirstRanker(tree_cache, aging_factor=1.0).sort(
                q, set(), processed_tokens=20_000
            )
            self.assertEqual([r.rid for r in q], ["retracted", "fresh"])


if __name__ == "__main__":
    unittest.main()
