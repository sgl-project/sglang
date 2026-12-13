import unittest
from array import array
from unittest.mock import patch

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.schedule_policy import (
    CacheAgnosticPolicy,
    CacheAwarePolicy,
    PrefillAdder,
    SchedulePolicy,
)
from sglang.srt.managers.scheduler_components.shortest_prefill_tiers import (
    ShortestPrefillTiers,
)
from sglang.srt.managers.shortest_prefill_load import ShortestPrefillLoadScaling
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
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


class TestPrefillChunkShare(CustomTestCase):
    def setUp(self):
        # Charging encoder replay rows reads the published server config.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def make_policy(self, share_min_tokens, *, schedule_policy="fcfs"):
        return SchedulePolicy(
            policy=schedule_policy,
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            prefill_chunk_share_min_tokens=share_min_tokens,
        )

    def make_req(self, rid, uncached, *, cached=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        return req

    def make_cached_turn(self, policy, *, cached, new):
        """A turn whose first `cached` tokens are in the prefix cache."""
        import torch

        history = array("q", range(cached))
        policy.tree_cache.insert(
            InsertParams(
                key=RadixKey(token_ids=history, extra_key=None),
                value=torch.empty(len(history), dtype=torch.bool),
            )
        )
        return _make_req("turn", "", list(history) + list(range(-new, 0)))

    def limit(self, policy, waiting, budget, *, join_slots=8, kv_admits=None):
        return policy.continuing_chunk_limit(
            self.make_req("continuation", 300000),
            waiting,
            budget,
            256,
            processed_tokens=0,
            join_slots=join_slots,
            kv_admits=kv_admits or (lambda reqs: True),
        )

    def test_long_waiter_is_passed_over_not_a_stop(self):
        """In queue order, a cold prompt ahead of a short turn does not keep the
        turn out of the continuing chunk's batch."""
        policy = self.make_policy(1024)
        waiting = [self.make_req("cold", 200000), self.make_req("turn", 1500)]
        self.assertEqual(self.limit(policy, waiting, 4096), 2560)

    def test_continuation_keeps_the_page_rounded_minimum(self):
        policy = self.make_policy(1000)
        for budget, waiting, expected in [
            # The second request would leave the continuation under 1024 tokens.
            (4096, [self.make_req("a", 2000), self.make_req("b", 2000)], 2048),
            # Mixed decode rows leave a budget off the page grid.
            (4090, [self.make_req("a", 3000)], None),
            (4090, [self.make_req("a", 2500)], 1280),
        ]:
            with self.subTest(budget=budget, waiting=[r.rid for r in waiting]):
                self.assertEqual(self.limit(policy, waiting, budget), expected)

    def test_reservation_is_bounded_by_the_requests_that_can_join(self):
        """With no request slot or KV left to admit anyone, the chunk keeps the
        whole pass; otherwise it reserves for at most that many requests."""
        policy = self.make_policy(1024)
        waiting = [self.make_req("a", 500), self.make_req("b", 500)]
        for join_slots, expected in [(0, None), (1, 3584), (2, 3072)]:
            with self.subTest(join_slots=join_slots):
                self.assertEqual(
                    self.limit(policy, waiting, 4096, join_slots=join_slots),
                    expected,
                )

    def test_reservation_stops_where_the_kv_would_refuse_a_joiner(self):
        """A capped chunk commits its unfinished rest to the KV budget; a request
        the KV then refuses cannot join, so it reserves nothing, and admission
        ends there, so neither does any request behind it."""
        policy = self.make_policy(1024)
        waiting = [self.make_req(rid, 500) for rid in "abc"]
        for kv_room, expected in [(0, None), (1, 3584), (2, 3072)]:
            with self.subTest(kv_room=kv_room):
                self.assertEqual(
                    self.limit(
                        policy,
                        waiting,
                        4096,
                        kv_admits=lambda reqs: len(reqs) <= kv_room,
                    ),
                    expected,
                )

    def test_cached_turn_is_sized_by_its_uncached_tail(self):
        """FCFS never matches the waiting queue itself, so the reservation does:
        a turn behind a long cached prefix fits by its new tokens alone."""
        policy = self.make_policy(1024)
        turn = self.make_cached_turn(policy, cached=100000, new=500)
        self.assertEqual(turn.num_matched_prefix_tokens, 0)
        self.assertEqual(self.limit(policy, [turn], 4096), 3584)
        self.assertTrue(policy.fits_shared_chunk(turn, 512, 256))

    def test_cached_turn_is_charged_its_encoder_replay_rows(self):
        """Admission charges a hit up to 128 encoder replay rows beside the chunk;
        the reservation and the join check must too, or the turn is admitted
        into a pass with no room for its replay and ends admission."""
        policy = self.make_policy(1024)
        turn = self.make_cached_turn(policy, cached=100000, new=450)
        with patch.object(
            PrefillAdder,
            "_replay_len",
            staticmethod(lambda req, prefix_len: 128 if prefix_len else 0),
        ):
            # 512 page-ceiled new tokens plus 128 replay rows.
            self.assertEqual(self.limit(policy, [turn], 8192), 7424)
            self.assertFalse(policy.fits_shared_chunk(turn, 512, 256))
            self.assertTrue(policy.fits_shared_chunk(turn, 640, 256))

    def test_off_by_default_and_rejected_where_it_does_not_apply(self):
        policy = self.make_policy(0)
        self.assertIsNone(self.limit(policy, [self.make_req("turn", 512)], 4096))
        self.assertTrue(policy.fits_shared_chunk(self.make_req("cold", 200000), 0, 256))
        for schedule_policy, share_min_tokens in [
            # Both reserve room for shorter prefills themselves.
            ("shortest-prefill-first", 1024),
            ("uniboost", 1024),
            ("fcfs", -1),
        ]:
            with self.subTest(policy=schedule_policy, share=share_min_tokens):
                with self.assertRaises(ValueError):
                    self.make_policy(share_min_tokens, schedule_policy=schedule_policy)


class TestSchedulePolicyMediaIdentity(CustomTestCase):
    def test_in_batch_prefix_uses_complete_media_identity_and_caller_salt(self):
        policy = SchedulePolicy(
            policy="lpm",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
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
        self.assertEqual(
            policy._compute_prefix_matches(waiting, CacheAwarePolicy.LPM), {"duplicate"}
        )
        self.assertEqual(
            [req.rid for req in policy.calc_priority(waiting)],
            ["first", "different-image", "other-tenant", "duplicate"],
        )


class TestShortestPrefillTiers(CustomTestCase):
    """Shortest-prefill-first with a 16K small class and 120 s / 240 s age caps."""

    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.policy = self.make_policy()

    def make_policy(self, *, share_min_tokens=4096, schedule_policy=None):
        return SchedulePolicy(
            policy=schedule_policy or "shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            prefill_chunk_share_min_tokens=share_min_tokens,
            shortest_prefill_tiers=ShortestPrefillTiers.from_args(
                small_tokens=16384, soft_age_s=120.0, hard_age_s=None
            ),
        )

    def make_req(self, rid, uncached, *, entered=None, arrived=0):
        req = _make_req(rid, "", list(range(uncached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.time_stats.wait_queue_entry_time = arrived
        req.prefill_queue_clock = entered
        return req

    def rank(self, queue, now):
        with patch.object(self.policy, "_compute_prefix_matches", return_value=set()):
            return [r.rid for r in self.policy.calc_priority(queue, consensus_now=now)]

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
        self.policy._clock_now = now
        chunk = self.make_req("chunk", 300000, entered=now - 300)
        waiting = [
            self.make_req("small_a", 2000, entered=now),
            self.make_req("rest", 20000, entered=now),
            self.make_req("small_b", 3000, entered=now),
            self.make_req("small_c", 9000, entered=now),
        ]

        def limit(join_slots=8, kv_admits=lambda reqs: True):
            return self.policy.continuing_chunk_limit(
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
        self.assertFalse(self.policy.fits_shared_chunk(waiting[1], 5056, 64))
        self.assertTrue(self.policy.fits_shared_chunk(waiting[2], 5056, 64))
        # Nobody can join, or the KV refuses the first joiner: the pass stays whole.
        self.assertIsNone(limit(join_slots=0))
        self.assertIsNone(limit(kv_admits=lambda reqs: False))

    def test_hard_aged_chunk_keeps_half_the_pass_without_a_floor(self):
        """Unset, the floor is one page; a hard-aged prompt then keeps half of
        each pass, or a stream of small requests holds it to one page a pass."""
        now = 1000.0
        policy = self.make_policy(share_min_tokens=0)
        policy._clock_now = now
        small = [self.make_req("small", 8000, entered=now)]
        fits = [self.make_req("fits", 2000, entered=now)]

        def limit(chunk, waiting):
            return policy.continuing_chunk_limit(
                chunk,
                waiting,
                8192,
                64,
                processed_tokens=0,
                join_slots=8,
                kv_admits=lambda reqs: True,
            )

        hard = self.make_req("hard", 300000, entered=now - 300)
        self.assertIsNone(limit(hard, small))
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
        queue = self.policy.calc_priority(
            [aged, newer, other, small], consensus_now=now
        )
        self.assertEqual(
            [req.rid for req in queue], ["aged", "small", "other", "newer"]
        )

    def test_rejected_where_it_does_not_apply(self):
        with self.assertRaises(ValueError):
            self.make_policy(schedule_policy="fcfs")


class TestSchedulePolicyHRRN(CustomTestCase):
    def test_calc_priority_hrrn(self):
        """HRRN sorts by response ratio (waited_tokens / uncached_tokens).

        With three fresh reqs (waited_tokens = 0 for all), the ratio is 0 / uncached for each,
        and stable sort keeps original order among equal keys -- effectively pure SUF via the
        rid tie-breaker is avoided, so we set a non-zero arrival snapshot on some reqs to exercise
        the aging half of the formula.
        """
        tree_cache = RadixCache.create_simulated()

        # r_short: small uncached, just arrived (waited=0)
        # r_long:  large uncached, just arrived (waited=0)
        # r_aged:  medium uncached, arrived long ago (waited>>0)
        r_short = _make_req("short", "a", [1])
        r_long = _make_req("long", "a" * 10, list(range(10)))
        r_aged = _make_req("aged", "a" * 3, [1, 2, 3])

        # Fresh reqs arrived with the counter still at 0.
        r_short.arrival_processed_tokens = 0
        r_long.arrival_processed_tokens = 0
        r_aged.arrival_processed_tokens = 0

        waiting_queue = [r_long, r_aged, r_short]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=1000 -> waited_tokens is 1000 for every req here.
        # Ratios: short = 1000/1 = 1000; aged = 1000/3 ~= 333; long = 1000/10 = 100.
        # Highest ratio first -> short, aged, long.
        waiting_queue = policy.calc_priority(waiting_queue, processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "short")
        self.assertEqual(waiting_queue[1].rid, "aged")
        self.assertEqual(waiting_queue[2].rid, "long")

    def test_calc_priority_hrrn_aging_overtakes_short(self):
        """A long request that has waited enough should overtake a
        just-arrived short request."""
        tree_cache = RadixCache.create_simulated()

        r_long_old = _make_req("long_old", "a" * 100, list(range(100)))
        r_short_new = _make_req("short_new", "a", [1])

        # long_old arrived at counter=0 and has been waiting; short_new
        # just arrived (its snapshot equals the current counter).
        r_long_old.arrival_processed_tokens = 0
        r_short_new.arrival_processed_tokens = 100000

        waiting_queue = [r_short_new, r_long_old]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=100000 -> long_old.waited = 100000, ratio = 100000/100 = 1000.
        #                            short_new.waited = 0, ratio = 0.
        # long_old should now be first.
        waiting_queue = policy.calc_priority(waiting_queue, processed_tokens=100000)

        self.assertEqual(waiting_queue[0].rid, "long_old")
        self.assertEqual(waiting_queue[1].rid, "short_new")

    def test_calc_priority_hrrn_cached_length_affects_order(self):
        """Cached prefix length shortens uncached, so reqs with the same input
        length can sort differently by HRRN. Also verifies rid tie-break for
        equal-ratio reqs.

        Uses _sort_by_hrrn directly to bypass the prefix-match pass inside
        calc_priority, which would overwrite num_matched_prefix_tokens.
        """
        r_more_cached = _make_req("a", "x" * 100, list(range(100)))
        r_less_cached = _make_req("b", "x" * 100, list(range(100)))
        r_tie = _make_req("c", "x" * 100, list(range(100)))

        # r_more_cached: 90 cached -> uncached = 10 -> ratio = 1000 / 10 = 100.
        # r_less_cached:  0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10.
        # r_tie:          0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10 (ties with r_less_cached; rid "b" < "c").
        r_more_cached.num_matched_prefix_tokens = 90
        r_less_cached.num_matched_prefix_tokens = 0
        r_tie.num_matched_prefix_tokens = 0
        r_more_cached.arrival_processed_tokens = 0
        r_less_cached.arrival_processed_tokens = 0
        r_tie.arrival_processed_tokens = 0

        waiting_queue = [r_tie, r_less_cached, r_more_cached]
        SchedulePolicy._sort_by_hrrn(waiting_queue, set(), processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "a")
        self.assertEqual(waiting_queue[1].rid, "b")
        self.assertEqual(waiting_queue[2].rid, "c")


class TestShortestPrefillFirst(CustomTestCase):
    def setUp(self):
        # The chunk reservation reads the encoder replay flag.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def make_req(self, rid, uncached, *, cached=0, arrived=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def test_calc_priority_uses_uncached_work(self):
        cached = self.make_req("cached", 16, cached=4096)
        short = self.make_req("short", 32)
        long = self.make_req("long", 1024)
        queue = [long, short, cached]
        with patch.object(self.policy, "_compute_prefix_matches", return_value=set()):
            queue = self.policy.calc_priority(queue)
        self.assertEqual([req.rid for req in queue], ["cached", "short", "long"])

    def _rank_three_times(self, req, matched_tokens, probes_external_store):
        probes = []

        def match(r, tree_cache, token_ids=None, *, probe_external=True, **kwargs):
            probes.append(probe_external)
            r.num_matched_prefix_tokens = matched_tokens[len(probes) - 1]

        with (
            patch(
                "sglang.srt.managers.schedule_policy.match_kv_cache", side_effect=match
            ),
            patch.object(
                self.policy.tree_cache,
                "probes_external_store",
                return_value=probes_external_store,
            ),
        ):
            for _ in matched_tokens:
                self.policy._compute_prefix_matches(
                    [req], CacheAwarePolicy.SHORTEST_PREFILL_FIRST
                )
        return probes

    def test_ranking_looks_up_the_external_store_once(self):
        req = self.make_req("a", 64)
        probes = self._rank_three_times(req, [48, 16, 16], True)
        self.assertEqual(probes, [True, False, False])
        self.assertEqual(req.num_matched_prefix_tokens, 48)
        req.reset_for_retract()
        self.assertIsNone(req.external_hit_end)

    def test_ranking_without_an_external_store_uses_the_latest_match(self):
        req = self.make_req("a", 64)
        self._rank_three_times(req, [48, 16, 16], False)
        self.assertEqual(req.num_matched_prefix_tokens, 16)

    def test_equal_work_uses_arrival_time(self):
        older = self.make_req("z", 32, arrived=1)
        newer = self.make_req("a", 32, arrived=2)
        queue = [newer, older]
        self.policy._sort_by_shortest_prefill(queue, set(), processed_tokens=0)
        self.assertEqual(queue, [older, newer])

    def test_duplicate_prefix_is_deprioritized(self):
        duplicate = self.make_req("duplicate", 1)
        other = self.make_req("other", 1024)
        queue = [duplicate, other]
        with patch.object(
            self.policy, "_compute_prefix_matches", return_value={duplicate.rid}
        ):
            queue = self.policy.calc_priority(queue)
        self.assertEqual(queue, [other, duplicate])

    def test_shared_prefix_holds_the_longer_request_not_the_shorter(self):
        # long and short share 32 tokens, the dedupe threshold.
        shared = list(range(32))
        long = _make_req("long", "", shared + list(range(1000, 5000)))
        other = _make_req("other", "", list(range(20000, 26000)))
        short = _make_req("short", "", shared + list(range(9000, 9393)))
        for arrived, req in enumerate([long, other, short]):
            req.full_untruncated_fill_ids = req.origin_input_ids[:]
            req.time_stats.wait_queue_entry_time = arrived
        queue = self.policy.calc_priority([long, other, short])
        self.assertEqual([req.rid for req in queue], ["short", "other", "long"])

    def test_retracted_output_is_part_of_uncached_work(self):
        replay = self.make_req("replay", 16, cached=1024)
        replay.output_ids.extend([0] * 64)
        short = self.make_req("short", 32)
        queue = [replay, short]
        self.policy._sort_by_shortest_prefill(queue, set(), processed_tokens=0)
        self.assertEqual(queue, [short, replay])

    def test_chunk_limit_reserves_complete_short_prefills(self):
        continuation = self.make_req("continuation", 16384)
        waiting = [self.make_req("a", 512), self.make_req("b", 1024)]
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, waiting, 4096, 256, processed_tokens=0
            ),
            2560,
        )

    def test_reservation_rounds_to_pages_and_keeps_continuation_progress(self):
        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation,
                [self.make_req("short", 257)],
                4096,
                256,
                processed_tokens=0,
            ),
            3584,
        )
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation,
                [self.make_req("short", 3840)],
                4096,
                256,
                processed_tokens=0,
            ),
            256,
        )

    def test_no_reservation_when_request_cannot_fit_or_is_not_shorter(self):
        continuation = self.make_req("continuation", 8192)
        for waiting, budget in [
            ([], 4096),
            ([self.make_req("same", 8192)], 4096),
            ([self.make_req("too-large", 4096)], 4096),
            ([self.make_req("short", 1)], 256),
        ]:
            with self.subTest(budget=budget, waiting=[req.rid for req in waiting]):
                self.assertIsNone(
                    self.policy.shortest_prefill_chunk_limit(
                        continuation, waiting, budget, 256, processed_tokens=0
                    )
                )

    def test_staged_storage_prefix_counts_as_cached(self):
        # A buffer-mode storage hit stays outside the tree until admission.
        staged = self.make_req("staged", 4096, cached=512)
        short = self.make_req("short", 1024)
        tree_cache = self.policy.tree_cache
        staged_end = {staged.cache_request_handle: 4600}
        with (
            patch.object(
                tree_cache, "can_poll_prefetch_progress", return_value=True
            ) as can_poll,
            patch.object(tree_cache, "poll_prefetch_progress", create=True) as poll,
            patch.object(
                tree_cache,
                "staged_storage_prefix_end",
                side_effect=lambda handle: staged_end.get(handle, 0),
            ),
        ):
            queue = [short, staged]
            self.policy.poll_storage_prefetches(queue)
            self.policy._sort_by_shortest_prefill(queue, set(), processed_tokens=0)
            self.assertEqual(queue, [staged, short])
            self.assertEqual(
                self.policy.shortest_prefill_chunk_limit(
                    self.make_req("continuation", 16384),
                    [staged],
                    4096,
                    256,
                    processed_tokens=0,
                ),
                3840,
            )
            # Neither a stop policy that polling would cut short nor another
            # schedule policy polls.
            can_poll.return_value = False
            self.policy.poll_storage_prefetches(queue)
            can_poll.return_value = True
            self.policy.policy = CacheAgnosticPolicy.FCFS
            self.policy.poll_storage_prefetches(queue)
        poll.assert_called_once_with(
            [short.cache_request_handle, staged.cache_request_handle]
        )

    def test_aging_promotes_waiting_long_requests(self):
        policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_aging_factor=0.5,
        )
        old_long = self.make_req("old_long", 1000)
        new_short = self.make_req("new_short", 10)
        new_short.arrival_processed_tokens = 3000
        queue = [new_short, old_long]
        # Rank = uncached work - 0.5 * prefill tokens processed while waiting.
        policy._sort_by_shortest_prefill(queue, set(), processed_tokens=1000)
        self.assertEqual(queue, [new_short, old_long])
        policy._sort_by_shortest_prefill(queue, set(), processed_tokens=3000)
        self.assertEqual(queue, [old_long, new_short])

        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            policy.shortest_prefill_chunk_limit(
                continuation, [new_short], 4096, 256, processed_tokens=3000
            ),
            3840,
        )
        fresh_short = self.make_req("fresh_short", 10)
        fresh_short.arrival_processed_tokens = 40000
        self.assertIsNone(
            policy.shortest_prefill_chunk_limit(
                continuation, [fresh_short], 4096, 256, processed_tokens=40000
            )
        )


class TestAdmissionMatchedPrefixTokens(CustomTestCase):
    """The admission re-match must record num_matched_prefix_tokens.

    Cache-agnostic policies (fcfs, lof, random, routing-key) skip the
    sort-time match unless the tree supports fast matching, so this is the only
    place their requests record it; a request left at 0 makes load snapshots and
    cache-hit reporting read zero reuse (#43094).
    """

    PREFIX = list(range(64))

    def _cache_with_prefix(self):
        tree_cache = RadixCache.create_simulated()
        tree_cache.insert(InsertParams(key=RadixKey(token_ids=array("q", self.PREFIX))))
        return tree_cache

    def test_rematch_after_retraction_records_again(self):
        # Retraction zeroes the field; the next admission must record the
        # reuse again rather than keep the reset value.
        tree_cache = self._cache_with_prefix()
        req = _make_req("warm", "", self.PREFIX + [7, 8, 9])
        req.init_next_round_input(tree_cache)
        req.reset_for_retract()
        self.assertEqual(req.num_matched_prefix_tokens, 0)
        req.init_next_round_input(tree_cache)
        self.assertEqual(req.num_matched_prefix_tokens, len(self.PREFIX))


class TestShortestPrefillLoadScaling(CustomTestCase):
    make_req = TestShortestPrefillFirst.make_req

    def setUp(self):
        # The chunk reservation reads the encoder replay flag.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def make_policy(self, **scaling):
        return SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            shortest_prefill_load_scaling=resolve(chunked_prefill_size=4096, **scaling),
        )

    def sort(self, policy, queue, chunked_req=None):
        with patch.object(policy, "_compute_prefix_matches", return_value=set()):
            return policy.calc_priority(queue, chunked_req=chunked_req)

    def sorted_rids(self, policy, queue):
        return [req.rid for req in self.sort(policy, queue)]

    def test_unset_values_derive_and_explicit_zeros_stay(self):
        self.assertIsNone(resolve(chunked_prefill_size=32768, halving_chunks=0))
        derived = resolve(chunked_prefill_size=32768, halving_chunks=2.5)
        self.assertEqual(
            (
                derived.halving_tokens,
                derived.decay_start_tokens,
                derived.budget_min_tokens,
                derived.budget_doubling_tokens,
                derived.budget_full_backlog,
            ),
            (81920, 163840, 4096, 81920, 245760),
        )
        zeros = resolve(
            chunked_prefill_size=32768,
            halving_chunks=2.5,
            decay_start_chunks=0,
            budget_min_ratio=0,
        )
        self.assertEqual(zeros.decay_start_tokens, 0)
        self.assertIsNone(zeros.token_budget(0, page_size=1, align=None))

    def test_needs_chunked_prefill(self):
        with self.assertRaises(ValueError):
            resolve(chunked_prefill_size=None, halving_chunks=1)

    def test_mid_size_request_moves_to_arrival_class_as_backlog_grows(self):
        policy = self.make_policy(halving_chunks=0.5, decay_start_chunks=3.5)
        queue = [
            self.make_req("long-new", 4200, arrived=5),
            self.make_req("mid", 2500, arrived=4),
            self.make_req("short", 500, arrived=3),
            self.make_req("long-old", 6000, arrived=1),
        ]
        # Up to the decay start the boundary is the chunk size, so only
        # chunk-sized requests go by arrival.
        self.assertEqual(
            self.sorted_rids(policy, queue), ["short", "mid", "long-old", "long-new"]
        )
        self.assertEqual(policy.shortest_prefill_backlog, 13200)
        self.assertEqual(policy.shortest_prefill_class_boundary, 4096)
        # Half a chunk past the decay start, the boundary halves.
        queue.append(self.make_req("newcomer", 3184, arrived=6))
        self.assertEqual(
            self.sorted_rids(policy, queue),
            ["short", "long-old", "mid", "long-new", "newcomer"],
        )
        self.assertEqual(policy.shortest_prefill_backlog, 16384)
        self.assertEqual(policy.shortest_prefill_class_boundary, 2048)

    def test_backlog_counts_what_the_continuing_chunk_has_left(self):
        policy = self.make_policy(halving_chunks=0.5, decay_start_chunks=2)
        continuation = self.make_req("continuation", 6000, cached=2000)
        continuation.prefix_len = 4000
        self.sort(
            policy,
            [self.make_req("a", 3000), self.make_req("b", 5288)],
            chunked_req=continuation,
        )
        self.assertEqual(policy.shortest_prefill_backlog, 12288)
        self.assertEqual(policy.shortest_prefill_class_boundary, 1024)

    def test_backlog_skips_confirmed_storage_hit_until_the_prefetch_drops(self):
        policy = self.make_policy(halving_chunks=0.5, decay_start_chunks=2)
        stored = self.make_req("stored", 12000, cached=1000, arrived=1)
        short = self.make_req("short", 500, arrived=2)
        spans = {stored.cache_request_handle: (0, 12000)}
        with patch.object(
            policy.tree_cache,
            "waiting_storage_span",
            side_effect=lambda handle: spans.get(handle),
        ):
            # The hit beyond the device match is not backlog; the sort still
            # ranks the request by its full work.
            self.assertEqual(
                self.sorted_rids(policy, [stored, short]), ["short", "stored"]
            )
            self.assertEqual(policy.shortest_prefill_backlog, 1500)
            self.assertEqual(policy.shortest_prefill_class_boundary, 4096)
            # A revoked or failed prefetch drops its span: full work next pass.
            spans.clear()
            self.assertEqual(
                self.sorted_rids(policy, [stored, short]), ["short", "stored"]
            )
            self.assertEqual(policy.shortest_prefill_backlog, 12500)
            self.assertAlmostEqual(
                policy.shortest_prefill_class_boundary, 4096 * 2 ** (-4308 / 2048)
            )

    def test_reservation_stops_at_the_first_arrival_ordered_request(self):
        # 14768 tokens left in the chunk and 1616 waiting: two halvings of 2 chunks.
        policy = self.make_policy(halving_chunks=2, decay_start_chunks=0)
        continuation = self.make_req("continuation", 14768)
        queue = [
            self.make_req("mid", 1104, arrived=1),
            self.make_req("small", 512, arrived=2),
        ]
        queue = self.sort(policy, queue, chunked_req=continuation)
        self.assertEqual(policy.shortest_prefill_class_boundary, 1024)
        self.assertEqual(
            policy.shortest_prefill_chunk_limit(
                continuation, queue, 4096, 256, processed_tokens=0
            ),
            3584,
        )
        # Without the boundary, the mid-size request fits beside the small one.
        self.assertEqual(
            self.make_policy(halving_chunks=0).shortest_prefill_chunk_limit(
                continuation, queue, 4096, 256, processed_tokens=0
            ),
            2304,
        )

    def test_token_budget_scales_with_backlog_and_rounds_to_page_and_alignment(self):
        for min_ratio, doubling_chunks, page_size, align, backlog, budget in (
            # An empty queue gets the minimum, rounded down to a page.
            (0.24, 1, 64, None, 0, 960),
            (0.24, 1, 64, None, 4096, 1920),
            # No cap once the budget reaches the chunk size.
            (0.24, 0.001, 64, None, 2000, None),
            # Never below one page, or one alignment unit.
            (0.005, 1, 64, None, 0, 64),
            (0.25, 1, 64, 1536, 0, 1536),
        ):
            with self.subTest(min_ratio=min_ratio, align=align, backlog=backlog):
                scaling = resolve(
                    chunked_prefill_size=4096,
                    halving_chunks=1,
                    budget_min_ratio=min_ratio,
                    budget_doubling_chunks=doubling_chunks,
                )
                self.assertEqual(
                    scaling.token_budget(backlog, page_size=page_size, align=align),
                    budget,
                )


def resolve(**kwargs):
    return ShortestPrefillLoadScaling.resolve(
        **{
            "decay_start_chunks": None,
            "budget_min_ratio": None,
            "budget_doubling_chunks": None,
            **kwargs,
        }
    )


if __name__ == "__main__":
    unittest.main()
