import itertools
import random
import unittest
from array import array
from unittest.mock import DEFAULT, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.mm_cache_proof import MM_PAGE_PROOF_NAMESPACE
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.schedule_policies import planner as planner_mod
from sglang.srt.managers.schedule_policies.bounded_lpm import BoundedLpmAdmission
from sglang.srt.managers.schedule_policies.planner import (
    FORCED_SKIP_MAX_IN_A_ROW,
    SchedulePlanner,
)
from sglang.srt.managers.schedule_policies.policy import SchedulePolicy
from sglang.srt.managers.scheduler_components.shortest_prefill_tiers import (
    ShortestPrefillTiers,
)
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.multimodal.cache.prefix_identity import MediaPrefixIdentity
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


def _kv_room(room):
    """A KV probe that admits the first `room` requests it is asked about."""
    admitted = []

    def probe(req):
        if len(admitted) == room:
            return False
        admitted.append(req)
        return True

    return probe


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
        for policy in ("fcfs", "lof", "lpm", "random", "routing-key"):
            for low_first in (False, True):
                for n in (8, 200):
                    with self.subTest(policy=policy, low_first=low_first, n=n):
                        planner = _make_planner(
                            policy, priority=True, low_first=low_first
                        )
                        order = planner.calc_priority(
                            _mixed_queue(n), running_reqs=_running()
                        )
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


class TestPrefillChunkShare(_ServerArgsTestCase):
    def make_planner(
        self, share_min_tokens, *, schedule_policy="fcfs", enable_priority=False
    ):
        return SchedulePlanner(
            policy=schedule_policy,
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=enable_priority,
            schedule_low_priority_values_first=False,
            prefill_chunk_share_min_tokens=share_min_tokens,
        )

    def make_req(self, rid, uncached, *, cached=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        return req

    def make_cached_turn(self, planner, *, cached, new):
        """A turn whose first `cached` tokens are in the prefix cache."""
        import torch

        history = array("q", range(cached))
        planner.tree_cache.insert(
            InsertParams(
                key=RadixKey(token_ids=history, extra_key=None),
                value=torch.empty(len(history), dtype=torch.bool),
            )
        )
        return _make_req("turn", "", list(history) + list(range(-new, 0)))

    def limit(
        self,
        planner,
        waiting,
        budget,
        *,
        join_slots=8,
        kv_admits=None,
        chunked_priority=0,
    ):
        chunked = self.make_req("continuation", 300000)
        chunked.priority = chunked_priority
        return planner.next_chunk_tokens(
            chunked,
            waiting,
            budget,
            256,
            processed_tokens=0,
            join_slots=join_slots,
            kv_admits=kv_admits or (lambda req: True),
        )

    def test_long_waiter_is_passed_over_not_a_stop(self):
        """In queue order, a cold prompt ahead of a short turn does not keep the
        turn out of the continuing chunk's batch."""
        planner = self.make_planner(1024)
        waiting = [self.make_req("cold", 200000), self.make_req("turn", 1500)]
        self.assertEqual(self.limit(planner, waiting, 4096), 2560)

    def test_continuation_keeps_the_page_rounded_minimum(self):
        planner = self.make_planner(1000)
        for budget, waiting, expected in [
            # The second request would leave the continuation under 1024 tokens.
            (4096, [self.make_req("a", 2000), self.make_req("b", 2000)], 2048),
            # Mixed decode rows leave a budget off the page grid.
            (4090, [self.make_req("a", 3000)], 4090),
            (4090, [self.make_req("a", 2500)], 1280),
        ]:
            with self.subTest(budget=budget, waiting=[r.rid for r in waiting]):
                self.assertEqual(self.limit(planner, waiting, budget), expected)

    def test_lower_priority_request_does_not_cap_the_chunk(self):
        """Under priority scheduling, a waiting request that ranks behind the
        chunked prompt's priority gets no room in its pass, as under the other
        chunk caps; one of equal or higher priority still does."""
        planner = self.make_planner(1024, enable_priority=True)
        for turn_priority, expected in [(0, 4096), (10, 3584), (20, 3584)]:
            with self.subTest(turn_priority=turn_priority):
                turn = self.make_req("turn", 500)
                turn.priority = turn_priority
                self.assertEqual(
                    self.limit(planner, [turn], 4096, chunked_priority=10),
                    expected,
                )

    def test_reservation_is_bounded_by_the_requests_that_can_join(self):
        """With no request slot or KV left to admit anyone, the chunk keeps the
        whole pass; otherwise it reserves for at most that many requests."""
        planner = self.make_planner(1024)
        waiting = [self.make_req("a", 500), self.make_req("b", 500)]
        for join_slots, expected in [(0, 4096), (1, 3584), (2, 3072)]:
            with self.subTest(join_slots=join_slots):
                self.assertEqual(
                    self.limit(planner, waiting, 4096, join_slots=join_slots),
                    expected,
                )

    def test_reservation_stops_where_the_kv_would_refuse_a_joiner(self):
        """A capped chunk commits its unfinished rest to the KV budget; a request
        the KV then refuses cannot join, so it reserves nothing, and admission
        ends there, so neither does any request behind it."""
        planner = self.make_planner(1024)
        waiting = [self.make_req(rid, 500) for rid in "abc"]
        for kv_room, expected in [(0, 4096), (1, 3584), (2, 3072)]:
            with self.subTest(kv_room=kv_room):
                self.assertEqual(
                    self.limit(
                        planner,
                        waiting,
                        4096,
                        kv_admits=_kv_room(kv_room),
                    ),
                    expected,
                )

    def test_cached_turn_is_sized_by_its_uncached_tail(self):
        """FCFS never matches the waiting queue itself, so the reservation does:
        a turn behind a long cached prefix fits by its new tokens alone."""
        planner = self.make_planner(1024)
        turn = self.make_cached_turn(planner, cached=100000, new=500)
        self.assertEqual(turn.num_matched_prefix_tokens, 0)
        self.assertEqual(self.limit(planner, [turn], 4096), 3584)
        self.assertTrue(planner.fits_shared_chunk(turn, 512, 256))

    def test_cached_turn_is_charged_its_encoder_replay_rows(self):
        """Admission charges a hit up to 128 encoder replay rows beside the chunk;
        the reservation and the join check must too, or the turn is admitted
        into a pass with no room for its replay and ends admission."""
        planner = self.make_planner(1024)
        turn = self.make_cached_turn(planner, cached=100000, new=450)
        with patch.object(
            planner_mod,
            "prefill_replay_len",
            lambda req, prefix_len: 128 if prefix_len else 0,
        ):
            # 512 page-ceiled new tokens plus 128 replay rows.
            self.assertEqual(self.limit(planner, [turn], 8192), 7424)
            self.assertFalse(planner.fits_shared_chunk(turn, 512, 256))
            self.assertTrue(planner.fits_shared_chunk(turn, 640, 256))

    def test_off_by_default_and_rejected_where_it_does_not_apply(self):
        planner = self.make_planner(0)
        self.assertEqual(self.limit(planner, [self.make_req("turn", 512)], 4096), 4096)
        self.assertTrue(
            planner.fits_shared_chunk(self.make_req("cold", 200000), 0, 256)
        )
        for schedule_policy, share_min_tokens in [
            # Both reserve room for shorter prefills themselves.
            ("shortest-prefill-first", 1024),
            ("uniboost", 1024),
            ("fcfs", -1),
        ]:
            with self.subTest(policy=schedule_policy, share=share_min_tokens):
                with self.assertRaises(ValueError):
                    self.make_planner(share_min_tokens, schedule_policy=schedule_policy)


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


class TestShortestPrefillTiers(_ServerArgsTestCase):
    """Shortest-prefill-first with a 16K small class and 120 s / 240 s age caps."""

    def setUp(self):
        super().setUp()
        self.planner = self.make_planner()

    def make_planner(
        self, *, share_min_tokens=4096, schedule_policy=None, priority=False
    ):
        return SchedulePlanner(
            policy=schedule_policy or "shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=priority,
            schedule_low_priority_values_first=False,
            prefill_chunk_share_min_tokens=share_min_tokens,
            shortest_prefill_tiers=ShortestPrefillTiers.from_args(
                small_tokens=16384, soft_age_s=120.0, hard_age_s=None
            ),
        )

    def make_req(self, rid, uncached, *, entered=None, arrived=0, priority=None):
        req = _make_req(rid, "", list(range(uncached)), priority=priority)
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.time_stats.wait_queue_entry_time = arrived
        req.prefill_queue_clock = entered
        return req

    def rank(self, queue, now):
        with patch.object(self.planner, "_compute_prefix_matches", return_value=set()):
            return [r.rid for r in self.planner.calc_priority(queue, consensus_now=now)]

    def test_admission_order_across_the_classes(self):
        """Hard-aged oldest first, then small shortest first, then soft-aged
        oldest first, then the rest shortest first; the hard cap defaults to
        twice the soft one."""
        now = 1000.0
        queue = [
            self.make_req("rest_long", 400000, entered=now - 10),
            self.make_req("rest_mid", 40000, entered=now - 10),
            self.make_req("soft_newer", 300000, entered=now - 130),
            self.make_req("soft_older", 500000, entered=now - 200),
            self.make_req("small_big", 16384, entered=now - 1),
            self.make_req("small", 512, entered=now - 1),
            self.make_req("hard_newer", 20000, entered=now - 250),
            self.make_req("hard_older", 900000, entered=now - 400),
        ]
        self.assertEqual(
            self.rank(queue, now),
            [
                "hard_older",
                "hard_newer",
                "small",
                "small_big",
                "soft_older",
                "soft_newer",
                "rest_mid",
                "rest_long",
            ],
        )

    def test_wait_accrues_from_the_first_ranking_pass(self):
        """A request is stamped once, by the first pass that ranks it; restamping
        every pass would keep its wait at zero and the age caps would never fire."""
        long = self.make_req("long", 400000, arrived=0)
        short = self.make_req("short", 40000, arrived=1)
        self.assertEqual(self.rank([long, short], 1000.0), ["short", "long"])
        self.assertEqual(long.prefill_queue_clock, 1000.0)
        later = self.make_req("later", 20000, arrived=2)
        self.assertEqual(
            self.rank([long, short, later], 1121.0), ["long", "short", "later"]
        )

    def test_aged_chunk_still_shares_the_pass_with_the_small_class(self):
        """A long prompt aged past the small class keeps at least the floor of each
        pass and leaves the rest to small requests, not to other long ones."""
        now = 1000.0
        self.planner.ranker.clock_now = now
        chunk = self.make_req("chunk", 300000, entered=now - 300)
        waiting = [
            self.make_req("small_a", 2000, entered=now),
            self.make_req("rest", 20000, entered=now),
            self.make_req("small_b", 3000, entered=now),
            self.make_req("small_c", 9000, entered=now),
        ]

        def limit(join_slots=8, kv_admits=lambda req: True):
            return self.planner.next_chunk_tokens(
                chunk,
                waiting,
                16384,
                64,
                processed_tokens=0,
                join_slots=join_slots,
                kv_admits=kv_admits,
            )

        # 2048 + 3008 fit beside the 4096 floor of a 16384 pass; 9024 would not.
        self.assertEqual(limit(), 16384 - 2048 - 3008)
        self.assertFalse(self.planner.fits_shared_chunk(waiting[1], 5056, 64))
        self.assertTrue(self.planner.fits_shared_chunk(waiting[2], 5056, 64))
        # Nobody can join, or the KV refuses the first joiner: the pass stays whole.
        self.assertEqual(limit(join_slots=0), 16384)
        self.assertEqual(limit(kv_admits=lambda req: False), 16384)

    def test_hard_aged_chunk_keeps_half_the_pass_without_a_floor(self):
        """Unset, the floor is one page; a hard-aged prompt then keeps half of
        each pass, or a stream of small requests holds it to one page a pass."""
        now = 1000.0
        planner = self.make_planner(share_min_tokens=0)
        planner.ranker.clock_now = now
        small = [self.make_req("small", 8000, entered=now)]
        fits = [self.make_req("fits", 2000, entered=now)]

        def limit(chunk, waiting):
            return planner.next_chunk_tokens(
                chunk,
                waiting,
                8192,
                64,
                processed_tokens=0,
                join_slots=8,
                kv_admits=lambda req: True,
            )

        hard = self.make_req("hard", 300000, entered=now - 300)
        self.assertEqual(limit(hard, small), 8192)
        self.assertEqual(limit(hard, fits), 8192 - 2048)
        # A chunk the small class outranks keeps one page, as before.
        fresh = self.make_req("fresh", 300000, entered=now)
        self.assertEqual(limit(fresh, small), 192)

    def test_shared_prefix_leader_is_the_member_admitted_first(self):
        """Of requests sharing a prefix only the leader runs; a hard-aged member
        must lead, or it waits behind the whole queue for a newer, shorter one."""
        now = 1000.0
        shared = list(range(64))
        aged = _make_req("aged", "", shared + list(range(1000, 61000)))
        newer = _make_req("newer", "", shared + list(range(100000, 140000)))
        other = _make_req("other", "", list(range(200000, 250000)))
        small = _make_req("small", "", list(range(300000, 300512)))
        for req, entered in ((aged, now - 400), (newer, now - 5)):
            req.prefill_queue_clock = entered
        for arrived, req in enumerate([aged, newer, other, small]):
            req.full_untruncated_fill_ids = req.origin_input_ids[:]
            req.time_stats.wait_queue_entry_time = arrived
        queue = self.planner.calc_priority(
            [aged, newer, other, small], consensus_now=now
        )
        self.assertEqual(
            [req.rid for req in queue], ["aged", "small", "other", "newer"]
        )

    def test_small_chunk_yields_only_to_shorter_small_requests(self):
        """Within the small class the shortest goes first: a small prompt split at
        the end of a pass is not capped for longer small requests, only for a
        shorter one."""
        now = 1000.0
        self.planner.ranker.clock_now = now
        chunk = self.make_req("chunk", 3000, entered=now)

        def limit(waiting):
            return self.planner.next_chunk_tokens(
                chunk,
                waiting,
                8192,
                64,
                processed_tokens=0,
                join_slots=8,
                kv_admits=lambda req: True,
            )

        longer = [self.make_req(rid, 4000, entered=now) for rid in "ab"]
        self.assertEqual(limit(longer), 8192)
        self.assertEqual(limit([self.make_req("c", 1000, entered=now)]), 8192 - 1024)

    def test_tiers_order_requests_within_a_priority(self):
        """With priority scheduling the priority goes first and the tiers order
        each priority; a hard-aged request does not pass a higher priority, in
        the queue or in the room its chunk leaves to the small class."""
        now = 1000.0
        self.planner = self.make_planner(priority=True)
        queue = [
            self.make_req("low_hard", 300000, entered=now - 500, priority=0),
            self.make_req("low_small", 500, entered=now, priority=0),
            self.make_req("high_rest", 300000, entered=now, priority=1),
            self.make_req("high_small", 500, entered=now, priority=1),
        ]
        self.assertEqual(
            self.rank(queue, now), ["high_small", "high_rest", "low_hard", "low_small"]
        )
        chunk = self.make_req("high_hard", 300000, entered=now - 500, priority=1)

        def limit(waiting):
            return self.planner.next_chunk_tokens(
                chunk,
                waiting,
                16384,
                64,
                processed_tokens=0,
                join_slots=8,
                kv_admits=lambda req: True,
            )

        self.assertEqual(
            limit([self.make_req("low", 2000, entered=now, priority=0)]), 16384
        )
        self.assertEqual(
            limit([self.make_req("high", 2000, entered=now, priority=1)]), 16384 - 2048
        )

    def test_rejected_where_it_does_not_apply(self):
        with self.assertRaises(ValueError):
            self.make_planner(schedule_policy="fcfs")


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
                continuation,
                waiting,
                budget,
                page,
                processed_tokens=processed_tokens,
                join_slots=8,
                kv_admits=lambda req: True,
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
            planner.next_chunk_tokens(
                chunked,
                [],
                4096,
                16,
                processed_tokens=0,
                join_slots=8,
                kv_admits=lambda req: True,
            )
            == 0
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


class TestDfsWeightWithPriority(_ServerArgsTestCase):
    def setUp(self):
        super().setUp()
        self.prefix_a = list(range(100, 164))
        self.prefix_b = list(range(200, 264))
        self.tree_cache = RadixCache.create_simulated()
        for prefix in (self.prefix_a, self.prefix_b):
            self.tree_cache.insert(
                InsertParams(key=RadixKey(token_ids=array("q", prefix)))
            )

    def make_policy(self, *, enable_priority, low_values_first=False):
        return _make_planner(
            "dfs-weight",
            tree_cache=self.tree_cache,
            priority=enable_priority,
            low_first=low_values_first,
        )

    def make_queue(self):
        # Prefix A holds four requests and B one, so depth-first visits A first.
        queue = [
            _make_req("high_b", "", self.prefix_b + [1], priority=10),
            _make_req("low_a0", "", self.prefix_a + [2], priority=0),
            _make_req("high_a", "", self.prefix_a + [3], priority=10),
            _make_req("low_a1", "", self.prefix_a + [4], priority=0),
            _make_req("low_a2", "", self.prefix_a + [5], priority=0),
        ]
        for i, req in enumerate(queue):
            req.time_stats.wait_queue_entry_time = float(i)
        return queue

    def sort(self, policy):
        return [r.rid for r in policy.calc_priority(self.make_queue())]

    def test_priority_outranks_subtree_weight(self):
        self.assertEqual(
            self.sort(self.make_policy(enable_priority=False)),
            ["low_a0", "high_a", "low_a1", "low_a2", "high_b"],
        )
        # Within a priority the depth-first order holds: high_a's subtree is heavier.
        self.assertEqual(
            self.sort(self.make_policy(enable_priority=True)),
            ["high_a", "high_b", "low_a0", "low_a1", "low_a2"],
        )
        self.assertEqual(
            self.sort(self.make_policy(enable_priority=True, low_values_first=True)),
            ["low_a0", "low_a1", "low_a2", "high_a", "high_b"],
        )

    def test_decode_server_keeps_prealloc_prefix(self):
        """A PD decode server sorts by priority only; matching would overwrite
        the prefix_len and last_node set at prealloc or retraction."""
        policy = self.make_policy(enable_priority=True)
        queue = self.make_queue()
        for req in queue:
            req.prefix_len = 0
        last_nodes = [req.last_node for req in queue]

        with get_context().override_server_args(disaggregation_mode="decode"):
            order = policy.calc_priority(queue)

        self.assertEqual(
            [r.rid for r in order], ["high_b", "high_a", "low_a0", "low_a1", "low_a2"]
        )
        self.assertEqual([r.prefix_len for r in queue], [0] * len(queue))
        self.assertEqual([r.last_node for r in queue], last_nodes)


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
                join_slots=8,
                kv_admits=lambda req: True,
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
                join_slots=8,
                kv_admits=lambda req: True,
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


class TestInBatchPrefixCaching(_ServerArgsTestCase):
    def test_host_hits_do_not_deprioritize_cold_requests(self):
        """A host-only hit must not take the cold group's first slot."""
        planner = _make_planner("lpm")
        cache = planner.tree_cache
        match = cache.match_prefix
        hits = {"host": 64, "cold": 0, "boundary": 32}
        queue = [
            _make_req(rid, "", list(range(32)) + [i] * 40) for i, rid in enumerate(hits)
        ]

        def host_match(params):
            return match(params)._replace(host_hit_length=hits[params.req.rid])

        with patch.object(cache, "match_prefix", side_effect=host_match):
            self.assertEqual(planner._compute_prefix_matches(queue), {"boundary"})

    def test_differential_equivalence_against_simulated_radix_cache(self):
        rng = random.Random(2026)
        t_deprio = planner_mod.IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD
        planner = _make_planner("shortest-prefill-first")
        salts = (None, "", "s1", "s2")
        extras = (None, "lora_a", "lora_b")
        imgs = (b"\x01" * 32, b"\x02" * 32, b"\x03" * 32)
        media_opts = (
            None,
            MediaPrefixIdentity(((2, imgs[0]),)),
            MediaPrefixIdentity(((2, imgs[1]),)),
            MediaPrefixIdentity(((2, imgs[0]), (t_deprio + 1, imgs[2]))),
        )

        for trial in range(200):
            shared_pool = [
                [rng.randrange(4) for _ in range(t_deprio + 4)] for _ in range(3)
            ]
            queue = []
            for i in range(rng.randint(1, 14)):
                shared = rng.choice(shared_pool)
                share_len = rng.choice([0, t_deprio - 1, t_deprio, t_deprio + 2])
                total_len = rng.choice([max(1, t_deprio - 2), t_deprio, t_deprio + 4])
                tokens = shared[: min(share_len, total_len)]
                while len(tokens) < total_len:
                    tokens.append(rng.randrange(4))
                split = (
                    rng.randint(1, len(tokens)) if rng.random() < 0.3 else len(tokens)
                )
                req = _make_req(
                    f"t{trial}_r{i}", "", tokens[:split], extra_key=rng.choice(extras)
                )
                req.output_ids = array("q", tokens[split:])
                if (salt := rng.choice(salts)) is not None:
                    req.cache_salt = salt
                if (media := rng.choice(media_opts)) is not None:
                    req.media_prefix_identity = media
                queue.append(req)

            actual = planner._compute_prefix_matches(queue)

            ref_tree = RadixCache.create_simulated()
            expected = set()
            for r in queue:
                key_ids = (r.origin_input_ids + r.output_ids)[:t_deprio]
                key = RadixKey.from_req(r, key_ids)
                res = ref_tree.match_prefix(MatchPrefixParams(key=key))
                if res.device_prefix_len >= t_deprio:
                    expected.add(r.rid)
                else:
                    ref_tree.insert(
                        InsertParams(
                            key=key,
                            value=torch.empty(len(key_ids), dtype=torch.bool),
                        )
                    )
            self.assertEqual(actual, expected, f"mismatch at trial {trial}")

    def test_edge_modes_and_mm_page_proof(self):
        t_deprio = planner_mod.IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD
        base = list(range(200, 200 + t_deprio + 4))
        planner = _make_planner("shortest-prefill-first")
        pair = [_make_req("a", "", base + [1]), _make_req("b", "", base + [2])]

        with self.subTest("force_miss"):
            with patch.object(envs.SGLANG_RADIX_FORCE_MISS, "get", return_value=True):
                self.assertEqual(planner._compute_prefix_matches(pair), set())

        for non_pos in (0, -1):
            with self.subTest("non_positive_threshold", threshold=non_pos):
                with patch.object(
                    planner_mod,
                    "IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD",
                    non_pos,
                ):
                    self.assertEqual(planner._compute_prefix_matches(pair), {"a", "b"})

        with self.subTest("disabled_check_threshold"):
            with patch.object(
                planner_mod, "IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD", -1
            ):
                self.assertEqual(planner._compute_prefix_matches(pair), set())

        with self.subTest("mm_page_proof_alignment_and_projection"):
            page_size = t_deprio - 8 if t_deprio > 8 else t_deprio + 1
            aligned_t = ceil_div(t_deprio, page_size) * page_size
            mm_planner = _make_planner(
                "shortest-prefill-first",
                tree_cache=RadixCache.create_simulated(page_size=page_size),
            )
            mm_salt = f"{MM_PAGE_PROOF_NAMESPACE}test"
            short_toks = list(range(300, 300 + t_deprio))
            full_toks = list(range(300, 300 + aligned_t + 4))
            reqs = [
                _make_req("s1", "", short_toks),
                _make_req("s2", "", short_toks),
                _make_req("a", "", full_toks),
                _make_req("b", "", full_toks),
                _make_req("c", "", full_toks),
            ]
            for req in reqs:
                req.cache_salt = mm_salt
            reqs[2].cache_key_token_ids = lambda ids: array("q", [1] * len(ids))
            reqs[3].cache_key_token_ids = lambda ids: array("q", [2] * len(ids))
            reqs[4].cache_key_token_ids = lambda ids: array("q", [1] * len(ids))
            self.assertEqual(mm_planner._compute_prefix_matches(reqs), {"c"})

        with self.subTest("spf_end_to_end_order"):
            leader = _make_req("leader", "", base[:t_deprio] + [1])
            dup = _make_req("dup", "", base[:t_deprio] + [2, 3])
            unique = _make_req("unique", "", list(range(900, 900 + t_deprio + 20)))
            ordered = planner.calc_priority([dup, unique, leader])
            self.assertEqual([r.rid for r in ordered], ["leader", "unique", "dup"])


if __name__ == "__main__":
    unittest.main()
