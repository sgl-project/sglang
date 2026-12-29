import unittest
import unittest.mock
from array import array
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
    PrefillOutcome,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.mem_cache.prefill_match import PrefillScan, PrefixMatchMode
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.scheduler_test_utils import empty_request_lists

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(rid):
    return Req(rid, "", array("q", [1, 2, 3]), SamplingParams())


def _finish(req):
    req.finished_reason = FINISH_LENGTH(length=1)


def _invariant_checker(**getters):
    return SchedulerInvariantChecker(
        page_size=1,
        tree_cache=None,
        token_to_kv_pool_allocator=None,
        req_to_token_pool=None,
        pool_stats_observer=None,
        scheduler_stage_metrics=None,
        **getters,
    )


def _scheduler():
    s = Scheduler.__new__(Scheduler)
    empty_request_lists(s)
    s.prefill_admission_no_token = False
    s.dllm_manager = SimpleNamespace(waiting_queue=IndexedReqList(ListKind.DLLM))
    s.running_batch = ScheduleBatch(reqs=[])
    s.invariant_checker = _invariant_checker(
        get_request_lists=s.request_lists,
        get_chunked_req=lambda: s.chunked_req,
        get_running_batches=lambda: (s.running_batch,),
    )
    s.enable_hisparse = False
    # run_batch up to the forward
    s.scheduler_stage_metrics = None
    s.metrics_reporter = MagicMock()
    s.forward_ct = 0
    s._sched_idled = False
    s.processed_tokens_counter = 0
    s.scripted_scheduler_hook = None
    s.profiler_manager = MagicMock()
    s.forward_sleep_time = None
    s.enable_staging = False
    # process_batch_result, with the mode-specific processing mocked
    s.publish_load_snapshot = Mock()
    s.load_publisher = MagicMock()
    s.load_inquirer = MagicMock()
    s.batch_result_processor = MagicMock()
    s.tree_cache = MagicMock()
    s._record_step_counters = Mock()
    s.enable_fpm = False
    s._maybe_clear_mm_inputs = Mock()
    s.maybe_send_health_check_signal = Mock()
    return s


class TestRequestListsCheck(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.waiting_queue = IndexedReqList(ListKind.WAITING)
        self.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        self.running_batch = ScheduleBatch(reqs=[])
        lists = {
            ListKind.WAITING: self.waiting_queue,
            ListKind.CHUNKED: self.chunked_reqs,
            ListKind.PREFILL_LAUNCHED: self.prefill_launched_reqs,
            ListKind.DECODING: self.running_reqs,
        }
        checker = _invariant_checker(
            get_request_lists=lambda: lists,
            get_chunked_req=lambda: next(iter(self.chunked_reqs), None),
            get_running_batches=lambda: (self.running_batch,),
        )
        self.check = partial(checker.run, CheckPhase.LAUNCH)
        enter_scope(self, published_topology())
        enter_scope(self, envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True))

    def _start_running(self, reqs):
        self.running_batch = ScheduleBatch(reqs=reqs)
        move(reqs, self.running_reqs)

    def test_fails_a_request_owned_by_another_list(self):
        req = _req("a")
        move([req], IndexedReqList(ListKind.WAITING))
        # Corrupt the lists: running also holds the request another list owns.
        self.running_reqs._reqs[req] = None

        with self.assertRaisesRegex(
            RuntimeError, "a is in DECODING but owned by WAITING"
        ):
            self.check(ScheduleBatch(reqs=[]))

    def test_fails_a_launched_row_in_no_list(self):
        orphan, done = _req("o"), _req("d")
        _finish(done)

        with self.assertRaisesRegex(RuntimeError, r"in no list: \['o'\]"):
            self.check(ScheduleBatch(reqs=[orphan, done]))

    def test_fails_a_running_batch_row_not_running(self):
        decoding, retracted, chunk = _req("r"), _req("w"), _req("c")
        self._start_running([decoding])
        self.running_batch.reqs += [retracted, chunk]
        move([retracted], self.waiting_queue)
        move([chunk], self.chunked_reqs)

        with self.assertRaisesRegex(
            RuntimeError, r"running batch but not in running: \['w'\]"
        ):
            self.check(self.running_batch)

    def test_fails_a_running_request_held_by_nothing(self):
        decoding, lost = _req("r"), _req("l")
        self._start_running([decoding])
        move([lost], self.running_reqs)

        with self.assertRaisesRegex(
            RuntimeError, r"in no running batch or step: \['l'\]"
        ):
            self.check(self.running_batch)

    def test_fails_a_launched_prefill_in_a_running_batch(self):
        merged = _req("m")
        self.running_batch = ScheduleBatch(reqs=[merged])
        move([merged], self.prefill_launched_reqs)

        with self.assertRaisesRegex(
            RuntimeError, r"prefill_launched but in a running batch: \['m'\]"
        ):
            self.check(self.running_batch)


class TestRunningReqsHooks(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def test_preemption_leaves_even_when_nothing_is_admitted(self):
        s = _scheduler()
        victim, other = _req("v"), _req("o")
        running_batch = ScheduleBatch(reqs=[victim, other])
        move(running_batch.reqs, s.running_reqs)
        waiting = SimpleNamespace(
            owner_list=None,
            beam_group=None,
            session=None,
            init_next_round_input=Mock(),
            kv=SimpleNamespace(holds_kv=False, holds_mamba=False),
        )

        class _Adder(PrefillAdder):
            def __init__(self, page_size, tree_cache, allocator, batch, *_, **__):
                self.memory_budget = SimpleNamespace(has_state_slots=False)
                self.running_batch = batch
                self.can_run_list = []
                self.preempt_list = []
                self.chunked_req_waits = False
                self.counted_reqs = []

            def budget_state(self):
                return AddReqResult.CONTINUE

            def preempt_to_schedule(self, req, request_retirer):
                self.preempt_list.append(self.running_batch.reqs.pop(0))
                return True

            def add_one_req(self, req, **_):
                return PrefillOutcome(
                    admitted=False, scan_verdict=AddReqResult.NO_TOKEN
                )

        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = True
        s.is_hybrid_swa = False
        move([waiting], s.waiting_queue)
        s.min_free_slots_delayer = None
        s.get_num_allocatable_reqs = lambda *args, **kwargs: 0
        s.schedule_planner = Mock(
            bounded_lpm_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
            admission_candidates=lambda waiting: iter(waiting),
        )
        s.disagg_prefill_bootstrap_queue = None
        s.chunked_prefill_size = 8192
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: _Adder
        s.request_retirer = None
        s.page_size = 1
        s.tree_cache = RadixCache.create_simulated()
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.tree_cache.token_to_kv_pool_allocator = s.token_to_kv_pool_allocator
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 1 << 20
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 4
        s.enable_lora = False
        s.enable_hicache_storage = False
        s.enable_unified_cache_external_linker = False
        s.enable_lmcache = False
        s.truncation_align_size = None
        s.uocr_runtime = None
        s._set_or_validate_priority = Mock(return_value=True)
        s._abort_on_queued_limit = Mock(return_value=False)
        s._prefetch_kvcache = Mock()

        new_batch, _ = s._get_new_batch_prefill_raw(None, running_batch)

        self.assertIsNone(new_batch)
        self.assertEqual(list(s.waiting_queue), [waiting, victim])
        self.assertEqual(list(s.running_reqs), [other])


class _FakeRetryReq(SimpleNamespace):
    """Hashable duck-typed request (SimpleNamespace defines __eq__ but no hash)."""

    __hash__ = object.__hash__


def _prefetch_retry_req(rid, last_match_len=None, prefix_len=0):
    return _FakeRetryReq(
        owner_list=None,
        beam_group=None,
        input_embeds=None,
        token_indices_to_pool=None,
        bidir_prefix_len=-1,
        lora_id=None,
        kv=SimpleNamespace(holds_mamba=False, holds_kv=False),
        init_next_round_input=Mock(),
        cache_request_handle=(rid, 0),
        time_stats=MagicMock(),
        external_prefetch_pending=False,
        external_prefetch_min_hbm_tokens=0,
        origin_input_ids=(),
        storage_prefetch_last_match_len=last_match_len,
        storage_prefetch_retry_attempts=0,
        prefix_len=prefix_len,
        session=None,
        rid=rid,
    )


class _OneShotAdder(PrefillAdder):
    """Admits requests whose rid starts with 'admit', blocks 'blocked', skips others."""

    def __init__(self, *, running_batch, prefill_delayer_single_pass):
        self.running_batch = running_batch
        self.memory_budget = SimpleNamespace(has_state_slots=False)
        self.can_run_list = []
        self.preempt_list = []
        self.chunked_req_waits = False
        self.counted_reqs = []
        self.new_chunked_req = None

    def budget_state(self):
        return AddReqResult.CONTINUE

    def should_defer(self, req):
        return False

    def batch_is_full_after_no_token(self, req):
        return False

    def add_one_req(self, req, **_):
        if req.rid.startswith("blocked"):
            return PrefillOutcome(admitted=False, scan_verdict=AddReqResult.NO_TOKEN)
        if req.rid.startswith("admit"):
            self.can_run_list.append(req)
            self.counted_reqs.append(req)
            return PrefillOutcome(admitted=True, scan_verdict=AddReqResult.CONTINUE)
        return PrefillOutcome(admitted=False, scan_verdict=AddReqResult.CONTINUE)


def _prefill_retry_scheduler(s):
    s.device = "cpu"
    s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
    s.enable_priority_preemption = False
    s.is_hybrid_swa = False
    s.min_free_slots_delayer = None
    s.get_num_allocatable_reqs = lambda *args, **kwargs: 100
    s.schedule_planner = Mock(
        bounded_lpm_active=False,
        needs_consensus_clock=False,
        calc_priority=lambda waiting, *args, **kwargs: list(waiting),
        admission_candidates=lambda waiting: iter(waiting),
        prefill_token_budget=lambda **kwargs: None,
    )
    s.disagg_prefill_bootstrap_queue = None
    s.processed_tokens_counter = 0
    s.chunked_prefill_size = 8192
    s.dynamic_chunk_sizer = None
    s.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            attn_backend=SimpleNamespace(), prefill_aware_swa=False
        )
    )
    s.req_to_token_pool = MagicMock()
    s.model_config = MagicMock()
    s.hisparse_coordinator = None
    s.enable_priority_scheduling = False
    s.enable_hierarchical_cache = False
    s._create_prefill_adder = _OneShotAdder
    s.request_retirer = None
    s.page_size = 1
    linker = SimpleNamespace(
        load_mode="prefetch",
        prefetches={},
        prefetch_lookahead=0,
        _windows=(),
        cache_linker=SimpleNamespace(pinned_slots=lambda pool: 0),
    )
    linker.active_prefetch_count = lambda: sum(
        1 for st in linker.prefetches.values() if not st.discard
    )
    linker.advance_active_prefetch_timeouts = lambda: None
    linker.stop_displaced_active_prefetches = lambda keep: None
    s.tree_cache = SimpleNamespace(
        buffer_pipeline=None,
        linker=linker,
        page_size=1,
        components={},
        prefetch_stop_policy="best_effort",
        storage_prefetch_retries=None,
        check_prefetch_progress=lambda handle: True,
        pop_prefetch_loaded_span=lambda handle: (0, 0),
        pop_prefetch_rejected_tokens=lambda handle: 0,
        evictable_size=lambda: 0,
        _all_reduce_attn_groups=lambda tensor, op: None,
        ready_to_load_host_cache=lambda: -1,
        discard_prefill_match=Mock(),
    )
    s.tree_cache.prefill_scan = lambda budget, *, num_candidates: nullcontext(
        PrefillScan(
            cache=s.tree_cache,
            mode=PrefixMatchMode.PREFILL,
            track_state=False,
            budget=budget,
        )
    )
    s.token_to_kv_pool_allocator = SimpleNamespace(
        state_slots=None,
        pools_share_memory=False,
        available_size=lambda: 1 << 20,
        owner_available_size=lambda: 1 << 20,
    )
    s.tree_cache.token_to_kv_pool_allocator = s.token_to_kv_pool_allocator
    linker.cache = s.tree_cache
    linker.prefetch_capacity_limit = partial(
        UnifiedCacheLinkerWrapper.prefetch_capacity_limit, linker
    )
    s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
    s.max_prefill_tokens = 1 << 20
    s.is_mixed_chunk = False
    s.priority_scheduling_preemption_threshold = 0
    s.max_prefill_bs = 0
    s.max_running_requests = 4
    s.enable_lora = False
    s.enable_hicache_storage = False
    s.enable_unified_cache_external_linker = True
    s.enable_lmcache = False
    s.truncation_align_size = None
    s.uocr_runtime = None
    s.prefill_delayer = SimpleNamespace(coalesce=False)
    s._set_or_validate_priority = Mock(return_value=True)
    s._abort_on_queued_limit = Mock(return_value=False)
    s.prefill_admission_no_token = False
    s.max_total_num_tokens = 1 << 20
    s._prefetch_kvcache = Mock()
    s._maybe_log_schedule_decision = Mock()
    s._coalesce_pending_tokens = Mock(return_value=0)
    s.has_bootstrapped_parked_chunk = Mock(return_value=False)
    s.invariant_checker = MagicMock()
    s.spec_algorithm = SpeculativeAlgorithm.NONE
    s.sampling_params_pool = SimpleNamespace(admit=Mock())
    s.load_inquirer = MagicMock()
    return s


class TestExternalPrefetchRetryOrdering(CustomTestCase):
    """The eviction re-prefetch must not allocate HBM mid-admission-loop."""

    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def _row_limited_scheduler(self):
        s = _prefill_retry_scheduler(_scheduler())
        s.req_to_token_pool.available_size.return_value = 0
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.get_admission_cap = lambda: 4
        del s.get_num_allocatable_reqs  # Use the scheduler's real row budget.
        return s

    def test_deferred_held_row_beyond_ordinary_window_reaches_admission(self):
        s = self._row_limited_scheduler()
        held = _prefetch_retry_req("held")
        held.kv.holds_kv = True
        held.external_prefetch_pending = True
        move(
            [_prefetch_retry_req("first"), _prefetch_retry_req("second"), held],
            s.waiting_queue,
        )

        s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))

        s._prefetch_kvcache.assert_called_once_with(held)
        self.assertFalse(held.external_prefetch_pending)
        held.init_next_round_input.assert_called_once()

    def test_free_row_preserves_ordinary_prefetch_head(self):
        s = self._row_limited_scheduler()
        s.req_to_token_pool.available_size.return_value = 1
        s.tree_cache.linker.prefetch_lookahead = 1
        first = _prefetch_retry_req("first")
        held = _prefetch_retry_req("held")
        held.kv.holds_kv = True
        first.external_prefetch_pending = held.external_prefetch_pending = True
        move([first, held], s.waiting_queue)

        s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))

        s._prefetch_kvcache.assert_called_once_with(first)
        self.assertTrue(held.external_prefetch_pending)

    def test_no_token_window_keeps_first_ranked_actual_borrower(self):
        s = self._row_limited_scheduler()
        s.prefill_admission_no_token = True
        stale = _prefetch_retry_req("no-parked-row")
        borrower = _prefetch_retry_req("borrower")
        held = _prefetch_retry_req("held")
        stale.session = borrower.session = SimpleNamespace(streaming=True)
        held.kv.holds_kv = True
        borrower.external_prefetch_pending = held.external_prefetch_pending = True
        s.tree_cache = Mock(spec=UnifiedRadixCache, **vars(s.tree_cache))
        s.tree_cache.session = SimpleNamespace(will_lend_record=lambda r: r is borrower)
        move([held, borrower, stale], s.waiting_queue)
        s.schedule_planner.calc_priority = Mock(return_value=[stale, borrower, held])
        linker = s.tree_cache.linker
        linker.prefetches[stale.cache_request_handle] = SimpleNamespace(
            discard=False, lookup_future=None
        )
        linker.stop_displaced_active_prefetches = Mock(
            side_effect=lambda keep: linker.prefetches.clear()
        )

        s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))

        linker.stop_displaced_active_prefetches.assert_called_once_with(
            {borrower.cache_request_handle}
        )
        s._prefetch_kvcache.assert_called_once_with(borrower)
        self.assertTrue(held.external_prefetch_pending)

    def test_retry_dispatch_fires_when_nothing_is_admitted(self):
        s = _prefill_retry_scheduler(_scheduler())
        retry = _prefetch_retry_req("retry-x", last_match_len=100, prefix_len=50)
        move([retry], s.waiting_queue)
        running_batch = ScheduleBatch(reqs=[])

        new_batch, _ = s._get_new_batch_prefill_raw(None, running_batch)

        self.assertIsNone(new_batch)
        s._prefetch_kvcache.assert_called_once_with(retry)

    def test_uncovered_streaming_media_aborts_before_prefetch_retry(self):
        s = _prefill_retry_scheduler(_scheduler())
        s.server_args = SimpleNamespace(enable_streaming_session=True)
        s._abort_unavailable = Mock()
        invalid = _prefetch_retry_req("invalid", last_match_len=15, prefix_len=4)
        invalid.multimodal_inputs = SimpleNamespace(released_mm_before_pos=8)
        retry = _prefetch_retry_req("retry", last_match_len=15, prefix_len=4)
        move([invalid, retry], s.waiting_queue)

        s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))

        self.assertEqual(invalid.storage_prefetch_retry_attempts, 0)
        self.assertEqual(retry.storage_prefetch_retry_attempts, 1)
        s._abort_unavailable.assert_called_once()
        self.assertIs(s._abort_unavailable.call_args.args[0], invalid)
        s._prefetch_kvcache.assert_called_once_with(retry)

    def test_retry_dispatch_waits_until_after_prepare_for_extend(self):
        s = _prefill_retry_scheduler(_scheduler())
        admit = _prefetch_retry_req("admit-me")
        retry = _prefetch_retry_req("retry-y", last_match_len=100, prefix_len=50)
        move([admit, retry], s.waiting_queue)
        running_batch = ScheduleBatch(reqs=[])

        order = []
        s._prefetch_kvcache = Mock(side_effect=lambda req: order.append("prefetch"))
        batch = MagicMock()
        batch.reqs = [admit]
        batch.prepare_for_extend = Mock(side_effect=lambda: order.append("prepare"))
        with (
            unittest.mock.patch.object(ScheduleBatch, "init_new", return_value=batch),
            unittest.mock.patch(
                "sglang.srt.managers.scheduler.PrefillStats.from_adder",
                return_value=None,
            ),
        ):
            new_batch, _ = s._get_new_batch_prefill_raw(None, running_batch)

        self.assertIsNotNone(new_batch)
        s._prefetch_kvcache.assert_called_once_with(retry)
        self.assertEqual(order, ["prepare", "prefetch"])

    def test_rejected_prefetch_rearms_behind_hbm_gate(self):
        s = _prefill_retry_scheduler(_scheduler())
        retry = _prefetch_retry_req("rej-1", last_match_len=None, prefix_len=0)
        move([retry], s.waiting_queue)
        s.tree_cache.pop_prefetch_rejected_tokens = lambda handle: 500
        running_batch = ScheduleBatch(reqs=[])

        new_batch, _ = s._get_new_batch_prefill_raw(None, running_batch)

        self.assertIsNone(new_batch)
        self.assertTrue(retry.external_prefetch_pending)
        self.assertEqual(retry.external_prefetch_min_hbm_tokens, 500)
        self.assertEqual(retry.storage_prefetch_retry_attempts, 1)
        self.assertTrue(s.prefill_admission_no_token)
        s._prefetch_kvcache.assert_not_called()

    def test_rejected_prefetch_fallthrough_after_retry_cap(self):
        s = _prefill_retry_scheduler(_scheduler())
        retry = _prefetch_retry_req("rej-2", last_match_len=None, prefix_len=0)
        retry.storage_prefetch_retry_attempts = 4
        move([retry], s.waiting_queue)
        s.tree_cache.pop_prefetch_rejected_tokens = lambda handle: 500
        running_batch = ScheduleBatch(reqs=[])

        s._get_new_batch_prefill_raw(None, running_batch)

        # Retry cap reached: no re-arm, admission proceeds without the prefetch.
        self.assertFalse(retry.external_prefetch_pending)
        self.assertEqual(retry.external_prefetch_min_hbm_tokens, 0)
        self.assertFalse(s.prefill_admission_no_token)

    def test_rearmed_pending_break_keeps_no_token_flag(self):
        s = _prefill_retry_scheduler(_scheduler())
        retry = _prefetch_retry_req("rej-3", last_match_len=None, prefix_len=0)
        retry.external_prefetch_pending = True
        retry.external_prefetch_min_hbm_tokens = 500
        move([retry], s.waiting_queue)
        # A full prefetch window keeps the trigger from firing (and clearing)
        # the re-armed request before admission breaks on it.
        for i in range(6):
            s.tree_cache.linker.prefetches[("inflight", i)] = SimpleNamespace(
                discard=False
            )
        running_batch = ScheduleBatch(reqs=[])

        s._get_new_batch_prefill_raw(None, running_batch)

        # The admission break on a re-armed pending request must re-assert
        # NO_TOKEN so the next tick's arrivals stay behind the HBM gate.
        self.assertTrue(s.prefill_admission_no_token)

    def test_no_token_rearms_retry_instead_of_firing(self):
        s = _prefill_retry_scheduler(_scheduler())
        retry = _prefetch_retry_req("retry-z", last_match_len=100, prefix_len=50)
        blocked = _prefetch_retry_req("blocked-1")
        move([retry, blocked], s.waiting_queue)
        running_batch = ScheduleBatch(reqs=[])

        new_batch, _ = s._get_new_batch_prefill_raw(None, running_batch)

        self.assertIsNone(new_batch)
        # NO_TOKEN during the pass re-arms the retry behind the gate instead
        # of prefetching into a full HBM.
        self.assertTrue(s.prefill_admission_no_token)
        self.assertTrue(retry.external_prefetch_pending)
        self.assertEqual(retry.external_prefetch_min_hbm_tokens, 50)
        s._prefetch_kvcache.assert_not_called()

    def test_evicted_prefix_waits_for_the_exposed_span(self):
        scheduler = _prefill_retry_scheduler(_scheduler())
        req = _prefetch_retry_req("retry", last_match_len=100, prefix_len=50)
        move([req], scheduler.waiting_queue)
        scheduler.token_to_kv_pool_allocator.owner_available_size = lambda: 49
        scheduler._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))
        self.assertTrue(req.external_prefetch_pending)
        self.assertEqual(req.external_prefetch_min_hbm_tokens, 50)
        scheduler.token_to_kv_pool_allocator.owner_available_size = lambda: 50
        scheduler._trigger_deferred_external_prefetches(2, running_bs=1)
        self.assertFalse(req.external_prefetch_pending)
        self.assertEqual(req.storage_prefetch_retry_attempts, 1)
        scheduler._prefetch_kvcache.assert_called_once_with(req)

    def test_disabled_lookahead_does_not_rearm_rejected_prefetch(self):
        s = _prefill_retry_scheduler(_scheduler())
        retry = _prefetch_retry_req("rej-disabled", last_match_len=None, prefix_len=0)
        move([retry], s.waiting_queue)
        s.tree_cache.pop_prefetch_rejected_tokens = lambda handle: 500
        s.tree_cache.linker.prefetch_lookahead = -1
        running_batch = ScheduleBatch(reqs=[])

        s._get_new_batch_prefill_raw(None, running_batch)

        self.assertFalse(retry.external_prefetch_pending)
        self.assertEqual(retry.external_prefetch_min_hbm_tokens, 0)

    def test_disabled_lookahead_does_not_rearm_retry_on_no_token(self):
        s = _prefill_retry_scheduler(_scheduler())
        retry = _prefetch_retry_req("retry-disabled", last_match_len=100, prefix_len=50)
        blocked = _prefetch_retry_req("blocked-disabled")
        move([retry, blocked], s.waiting_queue)
        s.tree_cache.linker.prefetch_lookahead = -1
        running_batch = ScheduleBatch(reqs=[])

        s._get_new_batch_prefill_raw(None, running_batch)

        self.assertFalse(retry.external_prefetch_pending)
        s._prefetch_kvcache.assert_called_once_with(retry)


def _trigger_fake(waiting, room=None, evictable=0, running=1, reduce=None):
    scheduler = _prefill_retry_scheduler(_scheduler())
    scheduler.waiting_queue = waiting
    scheduler.running_batch = SimpleNamespace(reqs=[None] * running)
    cache = scheduler.tree_cache
    cache.evictable_size = lambda: evictable
    cache._all_reduce_attn_groups = reduce or (lambda tensor, op: None)
    cache.token_to_kv_pool_allocator.owner_available_size = lambda: (
        room if room is not None else 1 << 20
    )
    return scheduler, cache.linker


class TestTriggerDeferredGateConsensus(CustomTestCase):
    """The HBM gate is rank-consensus, and a sync rejection stops the scan."""

    def test_remote_capacity_veto_keeps_retry_pending(self):
        calls = []

        def reduce(tensor, op):
            calls.append((tensor.clone(), op))
            # A peer cannot fit the first candidate.
            tensor[0] = 0

        rearmed = SimpleNamespace(
            external_prefetch_pending=True,
            external_prefetch_min_hbm_tokens=80,
            cache_request_handle="h0",
            origin_input_ids=list(range(80)),
        )
        fake, _ = _trigger_fake([rearmed], room=100, reduce=reduce)
        fired = []
        fake._prefetch_kvcache = lambda req: fired.append(req)

        Scheduler._trigger_deferred_external_prefetches(fake, 2, no_token=False)

        self.assertEqual(len(calls), 1)
        tensor, op = calls[0]
        self.assertEqual(tensor.tolist(), [1, 1])
        self.assertEqual(op, torch.distributed.ReduceOp.MIN)
        self.assertEqual(fired, [])
        self.assertTrue(rearmed.external_prefetch_pending)

    def test_sync_rejection_breaks_lookahead_scan(self):
        first, second = _prefetch_retry_req("first"), _prefetch_retry_req("second")
        first.external_prefetch_pending = second.external_prefetch_pending = True
        fake, _ = _trigger_fake([first, second])
        rejected = {}
        fake.tree_cache.pop_prefetch_rejected_tokens = lambda handle: rejected.pop(
            handle, 0
        )
        fired = []

        def prefetch(req):
            fired.append(req.rid)
            rejected[req.cache_request_handle] = 10

        fake._prefetch_kvcache = prefetch
        Scheduler._trigger_deferred_external_prefetches(fake, 2)
        self.assertEqual(fired, ["first"])
        self.assertTrue(first.external_prefetch_pending)
        self.assertEqual(first.external_prefetch_min_hbm_tokens, 10)
        self.assertEqual(first.storage_prefetch_retry_attempts, 1)
        self.assertFalse(rejected)

    def test_retry_waits_for_capacity_then_resumes(self):
        first, second = _prefetch_retry_req("first"), _prefetch_retry_req("second")
        for req in (first, second):
            req.external_prefetch_pending = True
            req.external_prefetch_min_hbm_tokens = 60
        fake, linker = _trigger_fake([first, second], room=100)
        # These LOAD slots are already deducted from the 100 free tokens.
        linker.prefetches["other"] = SimpleNamespace(discard=False, lookup_future=None)
        fired = []
        fake._prefetch_kvcache = lambda req: fired.append(req.rid)
        Scheduler._trigger_deferred_external_prefetches(fake, 2)
        self.assertEqual(fired, ["first"])
        self.assertTrue(second.external_prefetch_pending)
        Scheduler._trigger_deferred_external_prefetches(fake, 2)
        self.assertEqual(fired, ["first", "second"])

    def test_discarded_prefetch_does_not_block_lookahead_window(self):
        waiting_req = SimpleNamespace(
            external_prefetch_pending=True,
            external_prefetch_min_hbm_tokens=0,
            cache_request_handle="h1",
            origin_input_ids=list(range(16)),
        )
        fake, linker = _trigger_fake([waiting_req], room=100)
        linker.prefetch_lookahead = 1
        linker.prefetches["discarded"] = SimpleNamespace(discard=True)
        fired = []
        fake._prefetch_kvcache = lambda req: fired.append(req.cache_request_handle)

        Scheduler._trigger_deferred_external_prefetches(fake, 2, no_token=False)

        self.assertEqual(fired, ["h1"])
        self.assertFalse(waiting_req.external_prefetch_pending)

    def test_idle_retry_falls_back_only_after_discarded_write_drains(self):
        head = _prefetch_retry_req("head")
        head.external_prefetch_pending = True
        head.external_prefetch_min_hbm_tokens = 80
        fake, linker = _trigger_fake([head], room=10, running=0)
        linker.prefetches[head.cache_request_handle] = SimpleNamespace(discard=True)
        Scheduler._trigger_deferred_external_prefetches(fake, 1)
        self.assertTrue(head.external_prefetch_pending)
        linker.prefetches.clear()
        Scheduler._trigger_deferred_external_prefetches(fake, 1)
        self.assertFalse(head.external_prefetch_pending)
        self.assertEqual(head.external_prefetch_min_hbm_tokens, 0)
        fake._prefetch_kvcache.assert_not_called()

    def test_sync_prefill_admission_no_token_max_reduces_across_ranks(self):
        seen = []

        def reduce_max(tensor, op):
            self.assertEqual(op, torch.distributed.ReduceOp.MAX)
            seen.append(tensor.tolist())
            tensor[0] = 1
            tensor[1] = 1

        fake, linker = _trigger_fake([], room=100, reduce=reduce_max)
        linker.prefetch_lookahead = 1
        fake.prefill_admission_no_token = False
        running_batch = SimpleNamespace(batch_is_full=False)

        Scheduler._sync_prefill_admission_no_token(fake, running_batch)

        self.assertEqual(seen, [[0, 0]])
        self.assertTrue(fake.prefill_admission_no_token)
        self.assertTrue(running_batch.batch_is_full)

    def test_auto_shrunk_window_advances_timeout_and_best_effort_stops_displaced(self):
        """Auto-shrunk window=1 (no_token) still advances timeout and stops displaced best_effort loads."""
        pending_b = SimpleNamespace(
            external_prefetch_pending=True,
            external_prefetch_min_hbm_tokens=0,
            cache_request_handle="b",
            origin_input_ids=list(range(16)),
        )
        other_a = SimpleNamespace(
            external_prefetch_pending=False,
            external_prefetch_min_hbm_tokens=0,
            cache_request_handle="a",
            origin_input_ids=list(range(16)),
        )
        fake, linker = _trigger_fake([pending_b, other_a], room=100)
        linker.prefetch_lookahead = (
            0  # auto mode: base_limit >= 2, shrinks to 1 on no_token
        )
        fake.tree_cache.prefetch_stop_policy = "timeout"
        active_state = SimpleNamespace(discard=False, lookup_future=None)
        linker.prefetches["a"] = active_state
        timeout_calls = [0]

        def expire_active():
            timeout_calls[0] += 1
            active_state.discard = True

        linker.advance_active_prefetch_timeouts = expire_active
        fired = []
        fake._prefetch_kvcache = lambda req: fired.append(req.cache_request_handle)

        Scheduler._trigger_deferred_external_prefetches(fake, 2, no_token=True)

        self.assertEqual(timeout_calls[0], 1)
        self.assertEqual(fired, ["b"])
        self.assertFalse(pending_b.external_prefetch_pending)

        # Under best_effort, a displaced active prefetch behind the shrunk head window is stopped.
        pending_b.external_prefetch_pending = True
        active_state.discard = False
        fake.tree_cache.prefetch_stop_policy = "best_effort"
        stopped_keep = []

        def stop_displaced(keep):
            stopped_keep.append(set(keep))
            if "a" not in keep:
                active_state.discard = True

        linker.stop_displaced_active_prefetches = stop_displaced
        fired.clear()

        Scheduler._trigger_deferred_external_prefetches(fake, 2, no_token=True)

        self.assertEqual(stopped_keep, [{"b"}])
        self.assertEqual(fired, ["b"])

    def test_hbm_blocked_head_advances_timeout_and_respects_fresh_running_bs(self):
        """HBM-short head advances active timeouts and honors fresh running_bs over stale self.running_batch."""
        pending_b = SimpleNamespace(
            external_prefetch_pending=True,
            external_prefetch_min_hbm_tokens=200,
            cache_request_handle="b",
            origin_input_ids=list(range(200)),
        )
        fake, linker = _trigger_fake([pending_b], room=50, running=0)
        linker.prefetch_lookahead = 2
        fake.tree_cache.prefetch_stop_policy = "timeout"
        # First verify fresh running_bs=1 prevents premature deadlock-guard clear when active=0.
        Scheduler._trigger_deferred_external_prefetches(
            fake, 2, no_token=False, running_bs=1
        )
        self.assertTrue(pending_b.external_prefetch_pending)
        self.assertEqual(pending_b.external_prefetch_min_hbm_tokens, 200)

        # Now with an active prefetch behind head B, timeout polling still runs on HBM shortage.
        linker.prefetches["a"] = SimpleNamespace(discard=False, lookup_future=None)
        timeout_calls = [0]
        linker.advance_active_prefetch_timeouts = lambda: timeout_calls.__setitem__(
            0, timeout_calls[0] + 1
        )
        Scheduler._trigger_deferred_external_prefetches(
            fake, 2, no_token=False, running_bs=1
        )
        self.assertEqual(timeout_calls[0], 1)

    def test_reordered_pending_head_advances_active_prefetch_timeout(self):
        pending_head = SimpleNamespace(
            external_prefetch_pending=True,
            external_prefetch_min_hbm_tokens=0,
            cache_request_handle="b",
            origin_input_ids=list(range(16)),
        )
        fake, linker = _trigger_fake([pending_head], room=100)
        linker.prefetch_lookahead = 1
        fake.tree_cache.prefetch_stop_policy = "timeout"
        active_state = SimpleNamespace(discard=False, lookup_future=None)
        linker.prefetches["a"] = active_state

        def expire_active():
            active_state.discard = True

        linker.advance_active_prefetch_timeouts = expire_active
        fired = []
        fake._prefetch_kvcache = lambda req: fired.append(req.cache_request_handle)

        Scheduler._trigger_deferred_external_prefetches(fake, 2, no_token=False)

        self.assertEqual(fired, ["b"])
        self.assertFalse(pending_head.external_prefetch_pending)

    def test_rearmed_req_with_draining_discarded_handle_stays_pending(self):
        rearmed = SimpleNamespace(
            external_prefetch_pending=True,
            external_prefetch_min_hbm_tokens=0,
            cache_request_handle="h1",
            origin_input_ids=list(range(16)),
        )
        fake, linker = _trigger_fake([rearmed], room=100)
        linker.prefetch_lookahead = 2
        linker.prefetches["h1"] = SimpleNamespace(discard=True)
        fired = []
        fake._prefetch_kvcache = lambda req: fired.append(req.cache_request_handle)

        Scheduler._trigger_deferred_external_prefetches(fake, 2, no_token=False)

        self.assertEqual(fired, [])
        self.assertTrue(rearmed.external_prefetch_pending)


if __name__ == "__main__":
    unittest.main()
