"""Unit tests for UniBoost decode time-slicing (decode_preemption.py)."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.managers.decode_preemption import (
    PREEMPT_COOLDOWN_S,
    RESERVE_MAX_PASSES,
    DecodePreemptor,
    PrefixReleaseBudget,
    is_preemptible,
    plan_decode_preemption,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch, preempt_decode
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.managers.scheduler_components.prefill_admission import (
    CLIP_MAX_NEW_TOKENS,
    PrefillAdder,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.session.session_controller import Session
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 64
MAX_NEW = 8192  # above the clip, so every reserve is CLIP * ratio


def _req(rid, *, input_len, output_len=0, device_prefix=0, queued_at=None, ids=None):
    req = Req(
        rid,
        "",
        array("q", ids if ids is not None else [1] * input_len),
        SamplingParams(max_new_tokens=MAX_NEW),
    )
    req.output_ids.extend([2] * output_len)
    req.prefix_len = device_prefix
    if queued_at is not None:
        req.time_stats.wait_queue_entry_time = queued_at
    return req


def _edge(parent, tokens, refs=1):
    node = TreeNode()
    node.parent = parent
    node.key = node.value = range(tokens)
    node.lock_ref = refs
    return node


def _running(rid, *, input_len, output_len, shared_node=None):
    req = _req(rid, input_len=input_len, output_len=output_len)
    shared = len(shared_node.key) if shared_node is not None else 0
    parent = shared_node if shared_node is not None else TreeNode()
    req.last_node = _edge(parent, input_len - shared)
    req.kv.cache_protected_len = input_len
    req.kv.kv_allocated_len = input_len + output_len
    return req


def _plan(waiting, running, have, **kw):
    args = dict(
        now_s=100.0,
        waiting_queue=waiting,
        running_reqs=running,
        have_tokens=have,
        new_token_ratio=0.5,
        page_size=PAGE,
        wait_s=30.0,
        quantum_tokens=512,
        max_per_req=2,
    )
    tree = kw.pop("tree_cache", None)
    args.update(kw)
    if tree is not None:
        return plan_decode_preemption(tree_cache=tree, **args)
    tree = RadixCache.create_simulated(page_size=PAGE)
    with patch.object(Req, "init_next_round_input"):
        return plan_decode_preemption(tree_cache=tree, **args)


class TestPlanDecodePreemption(CustomTestCase):
    def test_trigger_requires_a_memory_deficit_on_the_adder_budget(self):
        # The deficit must use PrefillAdder's budget: available + evictable
        # minus every running request's clipped decode reserve. A waiter that
        # fits is starving for another reason, so releasing decodes would
        # only add stalls.
        waiter = _req("w", input_len=100_000, device_prefix=40_000, queued_at=50.0)
        need = 100_000 - 40_000 + CLIP_MAX_NEW_TOKENS + PAGE
        running = [_running("r", input_len=90_000, output_len=4_000)]
        reserve = min(MAX_NEW - 4_000, CLIP_MAX_NEW_TOKENS) * 0.5
        self.assertIsNone(_plan([waiter], running, have=int(need + reserve) + 1))
        plan = _plan([waiter], running, have=int(need + reserve))
        self.assertIsNotNone(plan)
        self.assertEqual(plan.target_rid, "w")
        self.assertEqual(plan.deficit_tokens, 0)

    def test_mixed_chunk_decode_tokens_are_charged(self):
        # With --enable-mixed-chunk, PrefillBudget subtracts one token per
        # running decode, so a waiter with less headroom than that still waits.
        waiter = _req("w", input_len=100_000, queued_at=50.0)
        need = 100_000 + CLIP_MAX_NEW_TOKENS + PAGE
        running = [_running("r", input_len=90_000, output_len=4_000)]
        reserve = min(MAX_NEW - 4_000, CLIP_MAX_NEW_TOKENS) * 0.5
        have = int(need + reserve) + 10
        self.assertIsNone(_plan([waiter], running, have=have))
        plan = _plan([waiter], running, have=have, num_mixed_decode_tokens=64)
        self.assertEqual(plan.victim_indices, (0,))
        self.assertEqual(plan.deficit_tokens, 54)

    def test_ignore_eos_decodes_reserve_their_full_remainder(self):
        # PrefillAdder reserves ratio 1.0 for ignore_eos requests; a planner
        # using the decayed ratio would see a deficit admission never sees.
        waiter = _req("w", input_len=10_000, queued_at=1.0)
        need = 10_000 + CLIP_MAX_NEW_TOKENS + PAGE
        r = _running("r", input_len=20_000, output_len=1_000)
        r.sampling_params.ignore_eos = True
        reserve = min(MAX_NEW - 1_000, CLIP_MAX_NEW_TOKENS)
        self.assertIsNone(_plan([waiter], [r], have=need + reserve + 1))
        self.assertIsNotNone(_plan([waiter], [r], have=need + reserve - 1))

    def test_victims_are_the_minimal_longest_attained_prefix(self):
        # Heavy-tailed outputs: the most decoded request has the longest
        # expected remaining hold, so release in that order and stop as soon
        # as the waiter fits -- not every eligible decode.
        waiter = _req("w", input_len=150_000, queued_at=1.0)
        running = [
            _running("young", input_len=100_000, output_len=100),  # < quantum
            _running("mid", input_len=60_000, output_len=3_000),
            _running("short", input_len=60_000, output_len=800),
            _running("long", input_len=60_000, output_len=5_000),
        ]
        plan = _plan([waiter], running, have=0)
        self.assertEqual(
            [running[i].rid for i in plan.victim_indices], ["long", "mid", "short"]
        )
        # Room for most of the need already: one release suffices.
        plan = _plan([waiter], running, have=120_000)
        self.assertEqual([running[i].rid for i in plan.victim_indices], ["long"])

    def test_no_plan_when_eligible_releases_cannot_cover_the_deficit(self):
        waiter = _req("w", input_len=250_000, queued_at=1.0)
        running = [_running("r", input_len=20_000, output_len=1_000)]
        with patch.object(PrefixReleaseBudget, "release") as release:
            self.assertIsNone(_plan([waiter], running, have=0))
        release.assert_not_called()

    def test_waiter_prefix_is_excluded_from_evictable_tokens(self):
        tree = RadixCache.create_simulated(page_size=PAGE)
        waiter = _req("w", input_len=PAGE * 2, queued_at=1.0)
        tree.insert(InsertParams(key=RadixKey(waiter.origin_input_ids[:PAGE])))
        running = [_running("r", input_len=PAGE * 2, output_len=1024)]
        reserve = CLIP_MAX_NEW_TOKENS * 0.5
        need = PAGE + CLIP_MAX_NEW_TOKENS + PAGE
        plan = _plan([waiter], running, have=need + reserve, tree_cache=tree)
        self.assertEqual(plan.deficit_tokens, PAGE)
        self.assertEqual(tree.evictable_size(), PAGE)

    def test_victim_prefix_needed_by_waiter_stays_pinned(self):
        tree = RadixCache.create_simulated(page_size=PAGE)
        waiter = _req("w", input_len=PAGE * 2, queued_at=1.0)
        key = RadixKey(waiter.origin_input_ids[:PAGE])
        tree.insert(InsertParams(key=key))
        node = tree.match_prefix(MatchPrefixParams(key=key)).last_device_node
        tree.inc_lock_ref(node)
        running = _running("r", input_len=PAGE, output_len=1024)
        running.last_node = node
        need = PAGE + CLIP_MAX_NEW_TOKENS + PAGE
        self.assertIsNone(_plan([waiter], [running], have=need - 1024, tree_cache=tree))
        plan = _plan([waiter], [running], have=need - 1023, tree_cache=tree)
        self.assertEqual(plan.victim_indices, (0,))
        self.assertEqual(node.lock_ref, 1)

    def test_chunked_continuation_is_charged_before_waiter(self):
        waiter = _req("w", input_len=PAGE * 2, queued_at=1.0)
        chunk = _req("chunk", input_len=PAGE * 3)
        chunk.refresh_fill_ids()
        chunk.extend_end = PAGE
        victim = _running("r", input_len=PAGE, output_len=1024)
        need = PAGE * 2 + CLIP_MAX_NEW_TOKENS + PAGE
        reserve = CLIP_MAX_NEW_TOKENS * 0.5
        have = need + reserve + 1
        self.assertIsNone(_plan([waiter], [victim], have=have))
        self.assertIsNone(_plan([waiter], [victim], have=have, chunked_req=chunk))
        bigger = _running("big", input_len=PAGE * 32, output_len=4096)
        plan = _plan([waiter], [bigger], have=have, chunked_req=chunk)
        self.assertEqual(plan.deficit_tokens, CLIP_MAX_NEW_TOKENS + PAGE * 3 - 1)

    def test_only_first_token_waiters_trigger(self):
        # A released decode re-queues with output already streamed; letting it
        # trigger releases of its own would cascade stalls between decodes.
        released = _req("rel", input_len=100_000, output_len=2_000, queued_at=1.0)
        running = [_running("r", input_len=200_000, output_len=6_000)]
        self.assertIsNone(_plan([released], running, have=0))
        fresh = _req("w", input_len=100_000, queued_at=1.0)
        plan = _plan([released, fresh], running, have=0)
        self.assertEqual(plan.target_rid, "w")
        # Not yet starving: no trigger.
        recent = _req("w2", input_len=100_000, queued_at=80.0)
        self.assertIsNone(_plan([recent], running, have=0))


class TestReleasedTokens(CustomTestCase):
    def test_a_prefix_another_running_request_locks_is_not_freed(self):
        tree = RadixCache.create_simulated()
        shared = 1_000 * PAGE
        parent = _edge(tree.root_node, shared, refs=2)
        victim = _running("v", input_len=100_000, output_len=4_000, shared_node=parent)
        stays = _running("s", input_len=80_000, output_len=10, shared_node=parent)
        budget = PrefixReleaseBudget(tree)
        self.assertEqual(budget.release(victim), 104_000 - shared)
        self.assertEqual(budget.release(stays), 80_010)
        self.assertEqual(parent.lock_ref, 2)

    def test_unified_cache_accounts_for_full_locks_by_node_id(self):
        cache = UnifiedRadixCache(
            params=CacheInitParams(
                disable=False,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=None,
                page_size=PAGE,
                tree_core_backend="python",
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        key = RadixKey(array("q", range(PAGE)))
        cache.insert(InsertParams(key=key, value=torch.arange(PAGE)))
        match = cache.match_prefix(MatchPrefixParams(key=key))
        node_id = match.last_device_node
        self.assertIsInstance(node_id, int)
        self.assertEqual(PrefixReleaseBudget(cache).retain_prefix(node_id), PAGE)

        cache.inc_lock_ref(node_id)
        cache.inc_lock_ref(node_id)
        victim = _running("v", input_len=PAGE, output_len=4)
        victim.last_node = node_id
        budget = PrefixReleaseBudget(cache)
        self.assertEqual(budget.release(victim), 4)
        self.assertEqual(budget.release(victim), PAGE + 4)
        self.assertEqual(PrefixReleaseBudget(cache).retain_prefix(node_id), 0)

    def test_distinct_cache_namespaces_do_not_share_locks(self):
        for extra_key, cache_salt in (("other-lora", None), (None, "other-salt")):
            with self.subTest(extra_key=extra_key, cache_salt=cache_salt):
                tree = RadixCache.create_simulated(page_size=PAGE)
                ids = array("q", range(PAGE))
                for key in (
                    RadixKey(ids),
                    RadixKey(ids, extra_key=extra_key, cache_salt=cache_salt),
                ):
                    tree.insert(InsertParams(key=key, value=torch.arange(PAGE)))
                    node = tree.match_prefix(
                        MatchPrefixParams(key=key)
                    ).last_device_node
                    tree.inc_lock_ref(node)
                victim = _running("v", input_len=PAGE, output_len=4)
                victim.last_node = node
                self.assertEqual(PrefixReleaseBudget(tree).release(victim), PAGE + 4)

    def test_two_victims_on_one_context_free_it_once(self):
        # A shared context counted per victim would make the deficit look
        # covered while the waiter still does not fit.
        waiter = _req("w", input_len=150_000, queued_at=1.0)
        shared = 1_400 * PAGE
        parent = _edge(TreeNode(), shared, refs=2)
        a = _running("a", input_len=100_000, output_len=3_000, shared_node=parent)
        b = _running("b", input_len=100_000, output_len=2_000, shared_node=parent)
        need = 150_000 + CLIP_MAX_NEW_TOKENS + PAGE
        reserves = 2 * CLIP_MAX_NEW_TOKENS * 0.5
        freed_both = 103_000 + 102_000 - shared + reserves
        have = int(need + reserves - freed_both)
        self.assertIsNone(_plan([waiter], [a, b], have=have))
        plan = _plan([waiter], [a, b], have=have + 1)
        self.assertEqual(plan.victim_indices, (0, 1))
        self.assertEqual(plan.freed_tokens, int(freed_both))


class TestIsPreemptible(CustomTestCase):
    def test_quantum_doubles_per_release_and_the_cap_ends_releases(self):
        # Progress guarantee: after k releases a request must decode
        # quantum * 2**k tokens since its latest admission before the next,
        # and max_per_req releases end it.
        r = _running("r", input_len=200_000, output_len=3_000)
        kw = dict(quantum_tokens=512, max_per_req=2)
        r.num_preemptions = 1
        r.preempt_resume_output_len = 3_000 - 1_023  # 1023 < 512 << 1
        self.assertFalse(is_preemptible(r, **kw))
        r.preempt_resume_output_len = 3_000 - 1_024
        self.assertTrue(is_preemptible(r, **kw))
        r.num_preemptions = 2  # == max_per_req
        r.preempt_resume_output_len = 0
        self.assertFalse(is_preemptible(r, **kw))

    def test_streaming_session_turn_is_not_preemptible(self):
        kw = dict(quantum_tokens=512, max_per_req=2)
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                r = _running("r", input_len=1_000, output_len=3_000)
                r.session = Session(capacity_of_str_len=1, streaming=streaming)
                self.assertEqual(is_preemptible(r, **kw), not streaming)


class TestDecodePreemptor(CustomTestCase):
    def test_reserved_waiter_heads_the_queue_until_admitted(self):
        # The released memory must reach the waiter: it heads the sorted queue
        # (the misfit break then stops later arrivals from taking the memory)
        # until admitted; admission ends the reservation and restarts the
        # released decode's quantum.
        pre = DecodePreemptor(wait_s=30.0, quantum_tokens=512, max_per_req=2, dp_rank=0)
        waiter = _req("w", input_len=100_000, queued_at=1.0)
        victim = _running("v", input_len=200_000, output_len=6_000)
        with patch.object(Req, "init_next_round_input"):
            plan = pre.maybe_plan(
                now_s=100.0,
                waiting_queue=[waiter],
                running_reqs=[victim],
                have_tokens=0,
                new_token_ratio=0.5,
                page_size=PAGE,
                chunked_req=None,
                tree_cache=RadixCache.create_simulated(),
            )
        pre.on_preempted(plan, [victim], now_s=100.0)
        self.assertEqual(victim.num_preemptions, 1)

        # The scheduler's waiting queue is an IndexedReqList (no list
        # mutators); the promoted order is applied with reorder().
        a, b = _req("a", input_len=10), _req("b", input_len=10)
        queue = IndexedReqList(ListKind.WAITING)
        move([a, b, waiter, victim], queue)
        queue.reorder(pre.promote_target(queue))
        self.assertEqual([r.rid for r in queue], ["w", "a", "b", "v"])

        # Within the cooldown no second plan, even with a starving waiter.
        self.assertIsNone(
            pre.maybe_plan(
                now_s=100.0 + PREEMPT_COOLDOWN_S / 2,
                waiting_queue=queue,
                running_reqs=[_running("x", input_len=200_000, output_len=9_000)],
                have_tokens=0,
                tree_cache=RadixCache.create_simulated(),
                new_token_ratio=0.5,
                page_size=PAGE,
                chunked_req=None,
            )
        )

        pre.on_admitted([waiter, victim])
        self.assertEqual(victim.preempt_resume_output_len, 6_000)
        self.assertEqual([r.rid for r in pre.promote_target([a, b])], ["a", "b"])

    def test_attempt_without_a_plan_starts_the_cooldown(self):
        pre = DecodePreemptor(wait_s=30.0, quantum_tokens=512, max_per_req=2, dp_rank=0)
        waiter = _req("w", input_len=100_000, queued_at=1.0)

        def attempt(now_s, have_tokens):
            with patch.object(Req, "init_next_round_input"):
                return pre.maybe_plan(
                    now_s=now_s,
                    waiting_queue=[waiter],
                    running_reqs=[_running("v", input_len=200_000, output_len=6_000)],
                    have_tokens=have_tokens,
                    new_token_ratio=0.5,
                    page_size=PAGE,
                    chunked_req=None,
                    tree_cache=RadixCache.create_simulated(),
                )

        self.assertIsNone(attempt(100.0, have_tokens=10**9))
        self.assertIsNone(attempt(100.0 + PREEMPT_COOLDOWN_S / 2, have_tokens=0))
        self.assertIsNotNone(attempt(100.0 + PREEMPT_COOLDOWN_S, have_tokens=0))

    def test_off_and_unsupported_configs(self):
        common = dict(quantum_tokens=512, max_per_req=2, dp_rank=0)
        ok = dict(
            attn_tp_size=1,
            attn_cp_size=1,
            pp_size=1,
            tree_supports_mamba=False,
            tree_supports_swa=False,
        )
        # Off must construct nothing (the scheduler path stays bit-identical).
        self.assertIsNone(DecodePreemptor.maybe_create(wait_s=0.0, **common, **ok))
        self.assertIsNotNone(DecodePreemptor.maybe_create(wait_s=30.0, **common, **ok))
        # Ranks sharing one queue would read different wall clocks.
        for bad in (
            dict(ok, tree_supports_swa=True),
            dict(ok, tree_supports_mamba=True),
            dict(ok, attn_tp_size=2),
            dict(ok, attn_cp_size=2),
            dict(ok, pp_size=2),
        ):
            with self.assertRaises(ValueError):
                DecodePreemptor.maybe_create(wait_s=30.0, **common, **bad)

    def test_reservation_expires_when_waiter_does_not_fit(self):
        pre = DecodePreemptor(wait_s=30.0, quantum_tokens=512, max_per_req=2, dp_rank=0)
        waiter = _req("w", input_len=100_000, queued_at=1.0)
        victim = _running("v", input_len=200_000, output_len=6_000)
        pre.on_preempted(_plan([waiter], [victim], have=0), [victim], now_s=100.0)
        queue = [victim, waiter]
        for _ in range(RESERVE_MAX_PASSES):
            self.assertEqual([r.rid for r in pre.promote_target(queue)], ["w", "v"])
        self.assertEqual([r.rid for r in pre.promote_target(queue)], ["v", "w"])


class TestPreemptDecodeRelease(CustomTestCase):
    def test_release_checkpoints_into_the_tree_and_keeps_the_output(self):
        # The point of preempting instead of retracting: the KV is checkpointed
        # into the radix tree, so the request resumes from its own cache; OOM
        # retraction drops the uncached tail.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        keep = _running("keep", input_len=10, output_len=5)
        victim = _running("victim", input_len=10, output_len=7)
        victim.kv.req_pool_idx = 3  # decoding: holds a KV row
        tree_cache = object()
        retirer = RequestRetirer(
            tree_cache=tree_cache,
            beam_coordinator=Mock(),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=Mock(),
            send_abort_output=Mock(),
            stream_output=Mock(),
        )
        batch = ScheduleBatch.__new__(ScheduleBatch)
        batch.reqs = [keep, victim]
        batch.filter_batch = Mock()

        def _release(req, tree_cache, *, checkpoint):
            req.kv.req_pool_idx = None  # what freeing the row does

        with patch.object(
            request_retirer, "release_kv_cache", side_effect=_release
        ) as rel:
            preempted = preempt_decode(
                batch=batch, indices=(1,), request_retirer=retirer
            )
        rel.assert_called_once_with(victim, tree_cache, checkpoint=True)
        self.assertEqual(preempted, [victim])
        batch.filter_batch.assert_called_once_with(keep_indices=[0])
        self.assertTrue(victim.is_retracted)
        self.assertEqual(victim.retraction_count, 1)
        self.assertEqual(len(victim.output_ids), 7)


class TestSchedulerPreemptGlue(CustomTestCase):
    def test_released_decodes_rejoin_the_waiting_queue(self):
        # A released request is no longer in any batch; if it does not
        # re-enter the waiting queue it never finishes.
        sched = Scheduler.__new__(Scheduler)
        waiter = _req("w", input_len=100_000, queued_at=1.0)
        victim = _running("v", input_len=200_000, output_len=6_000)
        sched.waiting_queue = [waiter]
        sched.decode_preemptor = DecodePreemptor(
            wait_s=30.0, quantum_tokens=512, max_per_req=2, dp_rank=0
        )
        sched.token_to_kv_pool_allocator = SimpleNamespace(available_size=lambda: 0)
        sched.tree_cache = RadixCache.create_simulated()
        sched.new_token_ratio_tracker = SimpleNamespace(current=0.5)
        sched.logical_page_size = PAGE
        sched.decode_offload_manager = None
        sched.chunked_reqs = []
        sched.is_mixed_chunk = False
        sched.request_retirer = Mock()
        requeued = []
        sched._add_request_to_queue = lambda req, is_retracted=False: requeued.append(
            (req, is_retracted)
        )
        batch = SimpleNamespace(reqs=[victim])
        release = patch(
            "sglang.srt.managers.scheduler.preempt_decode", return_value=[victim]
        )
        with release as preempt, patch("time.perf_counter", return_value=100.0):
            sched.max_queued_requests = 1
            sched._preempt_for_starving_waiters(batch)
            preempt.assert_not_called()
            self.assertEqual(requeued, [])

        # The rejected attempt starts the cooldown like any other.
        with (
            release as preempt,
            patch("time.perf_counter", return_value=100.0 + PREEMPT_COOLDOWN_S),
        ):
            sched.max_queued_requests = 2
            sched._preempt_for_starving_waiters(batch)
        preempt.assert_called_once_with(
            batch=batch, indices=(0,), request_retirer=sched.request_retirer
        )
        self.assertEqual(requeued, [(victim, True)])


class TestPlannerMatchesAdmission(CustomTestCase):
    # The planner copies PrefillAdder's charge and PrefillBudget's strict
    # check; this runs the real adder so the two cannot drift apart.
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    @staticmethod
    def _allocator(free, page_size):
        allocator = MagicMock()
        allocator.pools_share_memory = False
        allocator.has_window_pool = False
        allocator.full_available_size.return_value = free
        allocator.available_size.return_value = free
        allocator.swa_available_size.return_value = 0
        allocator.size_swa = 1_000_000
        allocator.swa_req_ring = False
        allocator.request_slot_reserve.return_value = 0
        allocator.page_size = page_size
        allocator.create_prefill_budget.side_effect = lambda tree_cache, **kw: (
            PrefillBudget(allocator, tree_cache, **kw)
        )
        return allocator

    def _outcomes(self, free, *, page_size, mixed):
        running = [_running("v", input_len=PAGE * 64, output_len=4_096)]
        mixed_tokens = len(running) if mixed else 0
        tree = RadixCache.create_simulated(page_size=page_size)
        waiter = _req("w", input_len=PAGE * 40 + 5, queued_at=1.0)
        plan = _plan(
            [waiter],
            running,
            have=free,
            page_size=page_size,
            tree_cache=tree,
            num_mixed_decode_tokens=mixed_tokens,
        )
        batch = MagicMock()
        batch.reqs = running
        adder = PrefillAdder(
            page_size=page_size,
            tree_cache=tree,
            token_to_kv_pool_allocator=self._allocator(free, page_size),
            running_batch=batch,
            new_token_ratio=0.5,
            rem_input_tokens=10**7,
            rem_chunk_tokens=None,
            num_mixed_decode_tokens=mixed_tokens,
        )
        waiter = _req("w", input_len=PAGE * 40 + 5, queued_at=1.0)
        waiter.init_next_round_input(tree, cow_mamba=False)
        adder.add_one_req(waiter, has_chunked_req=False, truncation_align_size=None)
        return plan is None, adder.can_run_list == [waiter]

    def test_plan_is_none_exactly_when_admission_admits(self):
        for page_size in (1, PAGE):
            for mixed in (False, True):
                lo, hi = 0, 10**7
                while lo < hi:  # smallest free count admission admits
                    mid = (lo + hi) // 2
                    if self._outcomes(mid, page_size=page_size, mixed=mixed)[1]:
                        hi = mid
                    else:
                        lo = mid + 1
                for free in range(lo - 2, lo + 3):
                    with self.subTest(page_size=page_size, mixed=mixed, free=free):
                        no_plan, admitted = self._outcomes(
                            free, page_size=page_size, mixed=mixed
                        )
                        self.assertEqual(admitted, free >= lo)
                        self.assertEqual(no_plan, admitted)


if __name__ == "__main__":
    unittest.main()
