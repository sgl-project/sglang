import gc
import itertools
import unittest
import weakref
from array import array
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.scheduler_test_utils import empty_request_lists, leaving_retirer

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(rid):
    return Req(rid, "", array("q", [1, 2, 3]), SamplingParams())


def _queued_req(rid, priority):
    req = _req(rid)
    req.priority = priority
    req.time_stats.wait_queue_entry_time = 0.0
    return req


def _finish(req):
    req.finished_reason = FINISH_LENGTH(length=1)


def _batch(reqs, mode, chunked_req=None):
    batch = ScheduleBatch(reqs=reqs, forward_mode=mode, chunked_req=chunked_req)
    n = len(reqs)
    batch.device = "cpu"
    batch.model_config = MagicMock(is_encoder_decoder=False)
    batch.sampling_info = MagicMock()
    batch.req_pool_indices = torch.arange(n)
    batch.req_pool_indices_cpu = torch.arange(n)
    batch.seq_lens = torch.full((n,), 4)
    batch.seq_lens_cpu = torch.full((n,), 4)
    batch.orig_seq_lens = torch.full((n,), 4, dtype=torch.int32)
    return batch


def _waiting_req(priority=0):
    return SimpleNamespace(
        priority=priority,
        owner_list=None,
        session=None,
        beam_group=None,
        token_indices_to_pool=None,
        bidir_prefix_len=-1,
        input_embeds=None,
        init_next_round_input=Mock(),
        kv=SimpleNamespace(holds_kv=False, holds_mamba=False),
    )


class _PassSeen(Exception):
    pass


def _seat_by_rows(s, free_rows):
    """Let the row gate of ``s`` seat requests on ``free_rows()`` free rows
    and the rows they already hold, with no microbatch limit."""
    s._row_budgets = (
        lambda running_bs, running_batch=None, num_held_rows=0, admitted_reqs=(): (
            1 << 30,
            free_rows() + num_held_rows,
        )
    )


def _prepare_preempting_pass(s, adder_class, waiting):
    """Let `_get_new_batch_prefill_raw` of ``s`` offer ``waiting`` to
    ``adder_class`` with priority preemption on."""
    s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
    s.enable_priority_preemption = True
    s.is_hybrid_swa = False
    move(waiting, s.waiting_queue)
    s.min_free_slots_delayer = None
    s.policy = Mock(
        _bounded_active=False,
        calc_priority=lambda waiting, *args, **kwargs: list(waiting),
        admission_candidates=lambda waiting: iter(waiting),
        prefill_token_budget=lambda **kwargs: None,
    )
    s.disagg_prefill_bootstrap_queue = None
    s.chunked_prefill_size = 8192
    s.dynamic_chunk_sizer = None
    s.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
    )
    s.get_prefill_adder_class = lambda: adder_class
    s.request_retirer = None
    s.page_size = 1
    s.tree_cache = SimpleNamespace(buffer_pipeline=None)
    s.token_to_kv_pool_allocator = SimpleNamespace(
        state_slots=None, pools_share_memory=False
    )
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


class _ForwardLaunched(Exception):
    pass


class _Scheduler(Scheduler):
    """Real scheduling up to the model forward, which run_batch never reaches."""

    @property
    def is_generation(self):
        raise _ForwardLaunched


def _invariant_checker(s):
    return SchedulerInvariantChecker(
        page_size=1,
        tree_cache=None,
        token_to_kv_pool_allocator=None,
        req_to_token_pool=None,
        pool_stats_observer=None,
        scheduler_stage_metrics=None,
        get_request_lists=s.request_lists,
        get_chunked_req=lambda: s.chunked_req,
        get_running_batches=lambda: (s.running_batch,),
    )


def _scheduler():
    s = _Scheduler.__new__(_Scheduler)
    empty_request_lists(s)
    s.dllm_manager = SimpleNamespace(waiting_queue=IndexedReqList(ListKind.DLLM))
    s.running_batch = ScheduleBatch(reqs=[])
    s.invariant_checker = _invariant_checker(s)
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


def _schedule_without_admission(s):
    s.process_pending_chunked_abort = Mock()
    s._process_hicache_events = Mock()
    s.require_mlp_sync = False
    s.spec_algorithm = SpeculativeAlgorithm.NONE
    s._should_defer_prefill = Mock(return_value=True)
    s.update_running_batch = lambda b: b
    s.dp_attn_adapter = SimpleNamespace(
        maybe_prepare_mlp_sync_batch=lambda b, **_: b,
        maybe_convert_decode_to_extend=lambda b: b,
    )
    s._arm_prefill_decode_interval = Mock()
    s.ngram_embedding_manager = SimpleNamespace(prepare_for_forward=lambda b, **_: b)


def _launch(s, batch):
    try:
        s.run_batch(batch)
    except _ForwardLaunched:
        pass


class TestRequestListsCheck(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.s = _scheduler()
        self.check = partial(self.s.invariant_checker.run, CheckPhase.LAUNCH)
        enter_scope(self, published_topology())
        enter_scope(self, envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True))

    def _start_running(self, reqs):
        self.s.running_batch = ScheduleBatch(reqs=reqs)
        move(reqs, self.s.running_reqs)

    def test_fails_a_request_owned_by_another_list(self):
        req = _req("a")
        move([req], IndexedReqList(ListKind.WAITING))
        # Corrupt the lists: running also holds the request another list owns.
        self.s.running_reqs._reqs[req] = None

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
        self.s.running_batch.reqs += [retracted, chunk]
        move([retracted], self.s.waiting_queue)
        move([chunk], self.s.chunked_reqs)

        with self.assertRaisesRegex(
            RuntimeError, r"running batch but not in running: \['w'\]"
        ):
            self.check(self.s.running_batch)

    def test_fails_a_running_request_held_by_nothing(self):
        decoding, lost = _req("r"), _req("l")
        self._start_running([decoding])
        move([lost], self.s.running_reqs)

        with self.assertRaisesRegex(
            RuntimeError, r"in no running batch or step: \['l'\]"
        ):
            self.check(self.s.running_batch)

    def test_fails_a_launched_prefill_in_a_running_batch(self):
        merged = _req("m")
        self.s.running_batch = ScheduleBatch(reqs=[merged])
        move([merged], self.s.prefill_launched_reqs)

        with self.assertRaisesRegex(
            RuntimeError, r"prefill_launched but in a running batch: \['m'\]"
        ):
            self.check(self.s.running_batch)

    def test_passes_a_request_its_queued_result_finishes(self):
        # Overlap took it out of the running batch; its queued result finishes it.
        decoding, finishing = _req("r"), _req("f")
        self._start_running([decoding, finishing])
        _launch(self.s, _batch([decoding, finishing], ForwardMode.DECODE))
        self.s.running_batch = ScheduleBatch(reqs=[decoding])

        self.assertEqual(finishing.inflight_steps, 1)
        self.check(_batch([decoding], ForwardMode.DECODE))

    def test_passes_the_decode_rows_of_another_microbatch_mixed_step(self):
        # A mixed step of another microbatch took these decode rows out of its
        # running batch.
        new, decoding = _req("n"), _req("d")
        mixed = _batch([new, decoding], ForwardMode.MIXED)
        move([decoding], self.s.running_reqs)
        move([new], self.s.prefill_launched_reqs)
        _launch(self.s, mixed)
        self.s.invariant_checker.get_pp_mbs = lambda: [mixed, None]
        self.s.invariant_checker.get_running_batches = lambda: (
            self.s.running_batch,
            ScheduleBatch(reqs=[]),
        )

        self.assertEqual(list(self.s.prefill_launched_reqs), [new])
        self.check(_batch([], ForwardMode.IDLE))


class TestRunningReqsHooks(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def test_prefills_wait_in_prefill_launched_until_the_merge(self):
        s = _scheduler()
        a, chunk, new, decoding = (_req(rid) for rid in ("a", "c", "n", "d"))
        s.running_batch = ScheduleBatch(reqs=[decoding])
        move([decoding], s.running_reqs)
        move([chunk], s.chunked_reqs)
        # A parked chunk: scheduling has no KV of it to stash.
        chunk.extend_end = chunk.prefix_len
        # As admission leaves them.
        move([a, new], s.prefill_launched_reqs)

        # A launch moves no request between lists.
        _launch(s, _batch([a, chunk], ForwardMode.EXTEND, chunked_req=chunk))
        mixed = _batch([new, decoding], ForwardMode.MIXED)
        _launch(s, mixed)
        _launch(s, _batch([decoding], ForwardMode.DECODE))

        self.assertEqual(list(s.running_reqs), [decoding])

        # The merge moves the mixed step's prefill; its decode row stays put.
        _schedule_without_admission(s)
        with envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True):
            Scheduler.get_next_batch_to_run(
                s, ScheduleBatch(reqs=[], batch_is_full=False), mixed
            )
        self.assertEqual(list(s.prefill_launched_reqs), [a])
        self.assertEqual(list(s.running_reqs), [decoding, new])

        # dLLM keeps its requests in its own queue.
        s = _scheduler()
        s.dllm_config = object()
        move([_req("p")], s.dllm_manager.waiting_queue)
        _launch(s, _batch(list(s.dllm_manager.waiting_queue), ForwardMode.EXTEND))
        self.assertEqual(list(s.prefill_launched_reqs), [])

    def test_ngram_grammar_step_launches_no_finished_row(self):
        # A grammar row under NGRAM processes the previous result early; once it
        # finishes, the loop overlaps again.
        done, kept = _req("done"), _req("kept")
        done.grammar = MagicMock()
        for req in (done, kept):
            req.kv.kv_committed_len = 4
        running = _batch([done, kept], ForwardMode.DECODE)
        running.spec_algorithm = SpeculativeAlgorithm.NGRAM
        running.has_grammar = True
        # No custom logit processor: under NGRAM one would process every result early.
        running.sampling_info.facts = SamplingFacts()
        s = Scheduler.__new__(Scheduler)
        empty_request_lists(s)
        s.running_batch = running
        s.last_batch = None
        move(running.reqs, s.running_reqs)
        s.enable_hisparse = False
        s.invariant_checker = _invariant_checker(s)
        s._confidence_budget_prepare = None
        # Event loop
        s.gracefully_exit = False
        s.pause_state = PauseState()
        s.increment_scheduler_iterations = Mock()
        s.ingest_requests = Mock(side_effect=[None, None, None, StopIteration])
        s.is_generation = True
        s.enable_unified_memory = False
        s._apply_war_barrier = Mock()
        # Scheduling: no admission; every step decodes.
        s.scheduler_stage_metrics = None
        s.process_pending_chunked_abort = Mock()
        s._process_hicache_events = Mock()
        s.require_mlp_sync = False
        s.spec_algorithm = SpeculativeAlgorithm.NGRAM
        s.is_mixed_chunk = False
        s._should_defer_prefill = Mock(return_value=False)
        s.get_new_batch_prefill = lambda b: NextBatchPlan(None, b)
        s.update_running_batch = lambda b: b
        s.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda b, **_: b,
            maybe_convert_decode_to_extend=lambda b: b,
        )
        s._arm_prefill_decode_interval = Mock()
        s.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda b, **_: b
        )
        # Launch up to the forward.
        s.metrics_reporter = MagicMock()
        s.forward_ct = 0
        s._sched_idled = False
        s.processed_tokens_counter = 0
        s.scripted_scheduler_hook = None
        s.profiler_manager = MagicMock()
        s.forward_sleep_time = None
        s.sampling_params_pool = SamplingParamsPool(
            num_rows=8, vocab_size=1, device="cpu"
        )
        s.future_map = Mock()
        s.future_map.resolve_seq_lens_cpu.side_effect = _ForwardLaunched
        # Each launch's rows, and whether each has an earlier step unprocessed.
        launched = []

        def run_batch(batch):
            rids = [req.rid for req in batch.reqs]
            try:
                Scheduler.run_batch(s, batch)
            except _ForwardLaunched:
                launched.append((rids, [r.inflight_steps > 1 for r in batch.reqs]))
                return SimpleNamespace()

        def process_batch_result(batch, result):
            _finish(done)
            leaving_retirer().release(done, checkpoint=True)
            s._on_step_processed(batch, result)

        s.run_batch = run_batch
        s.process_batch_result = process_batch_result

        with (
            envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True),
            self.assertRaises(StopIteration),
        ):
            s.event_loop_overlap()

        self.assertEqual(
            launched,
            [
                (["done", "kept"], [False, False]),
                (["kept"], [False]),
                (["kept"], [True]),
            ],
        )

    def test_preemption_leaves_even_when_nothing_is_admitted(self):
        self._assert_preempted_victim_requeued(free_rows=0)

    def test_preemption_with_a_free_row_sees_the_prepared_request(self):
        """With a row free the batch is not full, so a memory shortage itself
        must preempt, and only once the request's prompt is prepared."""
        self._assert_preempted_victim_requeued(free_rows=1)

    def test_a_row_preemption_freed_serves_the_next_candidate(self):
        """A release may free more rows than its request takes, so the next
        candidate preempts for a row only if it lacks one itself."""
        asked = []
        rows = {"free": 0}

        class _Adder(PrefillAdder):
            preempts_by_demand = True

            def __init__(self, *_, **__):
                self.can_run_list = []
                self.preempt_list = []
                self.preempt_aborted = []

            def budget_state(self):
                return AddReqResult.CONTINUE

            def preempt_before_matching(self, req, request_retirer):
                return True

            def preempt_after_matching(self, req, request_retirer, *, min_victims, **_):
                asked.append(min_victims)
                if len(asked) == 2:
                    raise _PassSeen
                # The release frees a row more than the request takes.
                rows["free"] = 2
                return True

            def add_one_req(self, req, **_):
                self.can_run_list.append(req)
                return AddReqResult.CONTINUE

        s = _scheduler()
        _prepare_preempting_pass(s, _Adder, [_waiting_req(), _waiting_req()])
        _seat_by_rows(s, lambda: rows["free"])
        running = _req("r")
        move([running], s.running_reqs)

        with self.assertRaises(_PassSeen):
            s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[running]))

        self.assertEqual(asked, [1, 0])

    def test_a_session_turn_needs_no_free_row_for_its_parked_one(self):
        """With every row taken, a streaming-session turn runs on the row its
        session parked, so it must not preempt anyone for a row."""
        for parked in (True, False):
            with self.subTest(parked=parked):
                asked = []

                class _Adder(PrefillAdder):
                    preempts_by_demand = True

                    def __init__(self, *_, **__):
                        self.can_run_list = []
                        self.preempt_list = []
                        self.preempt_aborted = []

                    def budget_state(self):
                        return AddReqResult.CONTINUE

                    def preempt_before_matching(self, req, request_retirer):
                        return True

                    def preempt_after_matching(
                        self, req, request_retirer, *, min_victims, **_
                    ):
                        asked.append(min_victims)
                        raise _PassSeen

                s = _scheduler()
                turn = _waiting_req()
                turn.session = SimpleNamespace(streaming=True, session_id="s")
                turn.to_finish = None
                _prepare_preempting_pass(s, _Adder, [turn])
                session = StreamingSession(cache=None)
                if parked:
                    session.slots["s"] = SessionSlot(kv=SimpleNamespace(holds_kv=True))
                s.tree_cache = SimpleNamespace(buffer_pipeline=None, session=session)
                # No row is free: only rows requests already hold count.
                _seat_by_rows(s, lambda: 0)
                running = _req("r")
                move([running], s.running_reqs)

                with (
                    patch(
                        "sglang.srt.managers.scheduler.UnifiedRadixCache",
                        SimpleNamespace,
                    ),
                    self.assertRaises(_PassSeen),
                ):
                    s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[running]))

                self.assertEqual(asked, [int(not parked)])

    def _full_shared_table(self, waiting, running, *, threshold=0):
        """A scheduler on a shared memory with no request row free, and what
        its pass did before it ended or reached preemption."""
        s = _scheduler()
        did = []

        class _Adder(PrefillAdder):
            preempts_by_demand = True

            def __init__(self, *_, **__):
                did.append("adder")
                self.can_run_list = []
                self.preempt_list = []
                self.preempt_aborted = []

            def budget_state(self):
                return AddReqResult.CONTINUE

            def preempt_before_matching(self, req, request_retirer):
                raise _PassSeen

            def should_defer(self, req):
                raise _PassSeen

        _prepare_preempting_pass(s, _Adder, waiting)
        s.token_to_kv_pool_allocator.pools_share_memory = True
        s.priority_scheduling_preemption_threshold = threshold
        s.policy.calc_priority = lambda waiting, *args, **kwargs: (
            did.append("rank") or list(waiting)
        )
        s._ack_waiting_health_checks = lambda: did.append("ack")
        _seat_by_rows(s, lambda: 0)
        move(running, s.running_reqs)
        return s, ScheduleBatch(reqs=list(running)), did

    def test_a_full_shared_table_no_request_can_preempt_ends_the_pass_early(self):
        """With no row free and no waiting request that outranks a running
        one past the threshold, the pass ranks no queue and builds no adder,
        whose construction prices every running request."""
        for waiting_priority, threshold in ((0, 0), (2, 2), (-1, 0)):
            with self.subTest(priority=waiting_priority, threshold=threshold):
                s, running_batch, did = self._full_shared_table(
                    [_waiting_req(waiting_priority)],
                    [_queued_req("r", 0), _queued_req("q", 0)],
                    threshold=threshold,
                )

                new_batch, _ = s._get_new_batch_prefill_raw(None, running_batch)

                self.assertIsNone(new_batch)
                self.assertEqual(did, [])
                self.assertTrue(running_batch.batch_is_full)

    def test_a_full_shared_table_goes_on_for_a_request_that_outranks(self):
        for waiting_priority, threshold in ((1, 0), (3, 2)):
            with self.subTest(priority=waiting_priority, threshold=threshold):
                s, running_batch, did = self._full_shared_table(
                    [_waiting_req(0), _waiting_req(waiting_priority)],
                    [_queued_req("r", 5), _queued_req("q", 0)],
                    threshold=threshold,
                )

                with self.assertRaises(_PassSeen):
                    s._get_new_batch_prefill_raw(None, running_batch)

                self.assertEqual(did, ["ack", "rank", "adder"])

    def test_a_running_request_preemption_cannot_take_keeps_no_pass_alive(self):
        """Only running requests preemption may take count: not a session
        turn, one that cannot resume, or one already finished."""

        def session_turn(req):
            req.session = SimpleNamespace(streaming=True)

        def sent_embeds_output(req):
            req.input_embeds = [[0.0]]
            req.send_token_offset = 1

        for mark in (session_turn, sent_embeds_output, _finish):
            with self.subTest(running=mark.__name__):
                running = _queued_req("r", 0)
                mark(running)
                s, running_batch, did = self._full_shared_table(
                    [_waiting_req(9)], [running]
                )

                new_batch, _ = s._get_new_batch_prefill_raw(None, running_batch)

                self.assertIsNone(new_batch)
                self.assertEqual(did, [])

    def test_a_full_shared_table_goes_on_for_a_parked_session_turn(self):
        """A session turn runs on the row its session parked, so the pass goes
        on for it though it outranks no one."""
        for parked in (True, False):
            with self.subTest(parked=parked):
                turn = _waiting_req(0)
                turn.session = SimpleNamespace(streaming=True, session_id="s")
                turn.to_finish = None
                s, running_batch, did = self._full_shared_table(
                    [turn], [_queued_req("r", 0)]
                )
                session = StreamingSession(cache=None)
                if parked:
                    session.slots["s"] = SessionSlot(kv=SimpleNamespace(holds_kv=True))
                s.tree_cache = SimpleNamespace(buffer_pipeline=None, session=session)

                with patch(
                    "sglang.srt.managers.scheduler.UnifiedRadixCache", SimpleNamespace
                ):
                    try:
                        s._get_new_batch_prefill_raw(None, running_batch)
                    except _PassSeen:
                        pass

                self.assertEqual(did, ["ack", "rank", "adder"] if parked else [])

    def test_a_full_fixed_pool_goes_on_as_before(self):
        s, running_batch, did = self._full_shared_table(
            [_waiting_req(0)], [_queued_req("r", 0)]
        )
        s.token_to_kv_pool_allocator.pools_share_memory = False

        with self.assertRaises(_PassSeen):
            s._get_new_batch_prefill_raw(None, running_batch)

        self.assertEqual(did, ["ack", "rank", "adder"])

    def test_a_full_dllm_pass_no_request_can_preempt_is_skipped(self):
        for waiting_priority, skipped in ((0, True), (1, False)):
            with self.subTest(priority=waiting_priority):
                s, running_batch, _ = self._full_shared_table(
                    [_waiting_req(waiting_priority)], [_queued_req("r", 0)]
                )
                _seat_by_rows(s, lambda: 0)
                s.dllm_manager = SimpleNamespace(is_empty=lambda: True)
                running_batch.batch_is_full = False

                self.assertEqual(
                    s._should_skip_prefill(running_batch=running_batch), skipped
                )

    def _counting_traversals(self, queue):
        """How many times ``queue`` was traversed, as a one-item list."""
        traversals = [0]
        traverse = IndexedReqList.__iter__

        def counted(self_):
            traversals[0] += self_ is queue
            return traverse(self_)

        patcher = patch.object(IndexedReqList, "__iter__", counted)
        patcher.start()
        self.addCleanup(patcher.stop)
        return traversals

    def test_a_full_table_check_traverses_an_unchanged_queue_once(self):
        """The check reads the waiting queue when it first asks, and after
        that only what joins it: a blocked backlog is not traversed again."""
        s, running_batch, _ = self._full_shared_table(
            [_waiting_req(0) for _ in range(50)], [_queued_req("r", 0)]
        )
        traversals = self._counting_traversals(s.waiting_queue)

        self.assertFalse(s.full_table_may_admit(running_batch))
        self.assertEqual(traversals, [1])
        for _ in range(3):
            self.assertFalse(s.full_table_may_admit(running_batch))
        self.assertEqual(traversals, [1])

        # A request that joins without outranking anyone costs no traversal.
        move([_waiting_req(-3)], s.waiting_queue)
        self.assertFalse(s.full_table_may_admit(running_batch))
        self.assertEqual(traversals, [1])

    def test_a_full_table_check_sees_a_request_that_joins_and_one_that_leaves(self):
        """A request that outranks a running one is seen as soon as it joins.
        Once it leaves, the next check reads the queue once to find that no
        one outranks any more, and later checks traverse nothing."""
        for low_first in (False, True):
            with self.subTest(low_values_first=low_first):
                override = get_context().override_server_args(
                    schedule_low_priority_values_first=low_first
                )
                override.install()
                self.addCleanup(override.restore)
                urgent_priority = -1 if low_first else 1
                s, running_batch, _ = self._full_shared_table(
                    [_waiting_req(0) for _ in range(50)], [_queued_req("r", 0)]
                )
                self.assertFalse(s.full_table_may_admit(running_batch))

                urgent = _waiting_req(urgent_priority)
                move([urgent], s.waiting_queue)
                self.assertTrue(s.full_table_may_admit(running_batch))
                self.assertTrue(s.full_table_may_admit(running_batch))

                leaving_retirer().abort(urgent)
                traversals = self._counting_traversals(s.waiting_queue)
                self.assertFalse(s.full_table_may_admit(running_batch))
                self.assertEqual(traversals, [1])
                self.assertFalse(s.full_table_may_admit(running_batch))
                self.assertEqual(traversals, [1])

                # One that rejoins at the front is a join like any other.
                move([urgent], s.waiting_queue, at=0)
                self.assertTrue(s.full_table_may_admit(running_batch))

    def test_a_full_table_check_follows_the_waiting_session_turns(self):
        """The parked-row question looks at the waiting session turns only:
        one that joins later is seen once its session parks a row, and one
        that left is not asked about again."""
        s, running_batch, _ = self._full_shared_table(
            [_waiting_req(0) for _ in range(50)], [_queued_req("r", 0)]
        )
        session = StreamingSession(cache=None)
        s.tree_cache = SimpleNamespace(buffer_pipeline=None, session=session)
        asked = []
        will_lend = session.will_lend_record
        session.will_lend_record = lambda req: asked.append(req) or will_lend(req)
        patcher = patch(
            "sglang.srt.managers.scheduler.UnifiedRadixCache", SimpleNamespace
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.assertFalse(s.full_table_may_admit(running_batch))
        self.assertEqual(asked, [])

        turn = _waiting_req(0)
        turn.session = SimpleNamespace(streaming=True, session_id="s")
        turn.to_finish = None
        move([turn], s.waiting_queue)
        traversals = self._counting_traversals(s.waiting_queue)
        self.assertFalse(s.full_table_may_admit(running_batch))
        self.assertEqual(asked, [turn])

        session.slots["s"] = SessionSlot(kv=SimpleNamespace(holds_kv=True))
        self.assertTrue(s.full_table_may_admit(running_batch))

        leaving_retirer().abort(turn)
        del asked[:]
        self.assertFalse(s.full_table_may_admit(running_batch))
        self.assertEqual(asked, [])
        self.assertEqual(traversals, [0])

    def test_the_full_table_index_does_not_own_departed_session_turns(self):
        """A burst of waiting turns must not stay alive after they leave the
        queue, and indexing them must preserve the queue's leave observer."""
        s, running_batch, _ = self._full_shared_table(
            [_waiting_req(0)], [_queued_req("r", 0)]
        )
        observed = []
        s.waiting_queue.set_on_leave(lambda reqs: observed.extend(reqs))
        turns = [_queued_req(f"turn{i}", 0) for i in range(100)]
        for turn in turns:
            turn.session = SimpleNamespace(streaming=True, session_id=turn.rid)
        move(turns, s.waiting_queue)
        self.assertFalse(s.full_table_may_admit(running_batch))
        refs = [weakref.ref(turn) for turn in turns]
        retirer = leaving_retirer()
        for turn in turns:
            retirer.abort(turn)
        self.assertEqual(observed, turns)
        observed.clear()
        retirer.reset_mock()
        list(s.waiting_queue)  # compact the departed entries
        del turns, turn
        gc.collect()
        self.assertEqual([ref() for ref in refs], [None] * len(refs))

    def test_a_fixed_pool_preempts_for_a_full_batch_before_matching(self):
        """A fixed pool's adder preempts by token counts as soon as the batch
        is full; the victim is requeued and the pass goes on to the request."""
        s = _scheduler()
        victim = _req("v")
        running_batch = ScheduleBatch(reqs=[victim])
        move(running_batch.reqs, s.running_reqs)
        waiting = _waiting_req()
        seen = []

        class _Adder(PrefillAdder):
            memory_budget = SimpleNamespace(prices_by_demand=False)

            def __init__(self, page_size, tree_cache, allocator, batch, *_, **__):
                self.running_batch = batch
                self.can_run_list = []
                self.preempt_list = []
                self.preempt_aborted = []

            def budget_state(self):
                return AddReqResult.CONTINUE

            def preempt_to_schedule(self, req, request_retirer, **kwargs):
                seen.append(("preempt", req.init_next_round_input.called, kwargs))
                self.preempt_list.append(self.running_batch.reqs.pop(0))
                return True

            def add_one_req(self, req, **_):
                seen.append(("add", req.init_next_round_input.called))
                return AddReqResult.NO_TOKEN

        _prepare_preempting_pass(s, _Adder, [waiting])
        _seat_by_rows(s, lambda: 0)

        s._get_new_batch_prefill_raw(None, running_batch)

        self.assertEqual(seen, [("preempt", False, {}), ("add", True)])
        self.assertEqual(list(s.waiting_queue), [waiting, victim])

    def test_victims_rejoin_the_queue_once_the_batch_holds_its_memory(self):
        """Queueing a request may start a prefetch that takes device memory,
        and what a release freed is promised to the request it was made for:
        the pass queues the victims after the admitted batch took its memory."""
        s = _scheduler()
        victim = _req("v")
        running_batch = ScheduleBatch(reqs=[victim])
        move(running_batch.reqs, s.running_reqs)

        class _Admitted(SimpleNamespace):
            # The pass keeps the requests of its batch in a set.
            __hash__ = object.__hash__

        waiting = _Admitted(**vars(_waiting_req()), time_stats=Mock())
        free_slots = [0]
        events = []

        class _Adder(PrefillAdder):
            preempts_by_demand = True
            new_chunked_req = None

            def __init__(self, page_size, tree_cache, allocator, batch, *_, **__):
                self.running_batch = batch
                self.can_run_list = []
                self.preempt_list = []
                self.preempt_aborted = []

            def budget_state(self):
                return AddReqResult.CONTINUE

            def preempt_before_matching(self, req, request_retirer):
                return True

            def preempt_after_matching(self, req, request_retirer, **_):
                self.preempt_list.append(self.running_batch.reqs.pop(0))
                free_slots[0] += 2
                return True

            def add_one_req(self, req, **_):
                self.can_run_list.append(req)
                return AddReqResult.OTHER

        def take(count):
            taken = free_slots[0] >= count
            free_slots[0] -= count * taken
            return taken

        def prepare_for_extend():
            events.append(("batch", take(2), list(s.waiting_queue)))

        _prepare_preempting_pass(s, _Adder, [waiting])
        _seat_by_rows(s, lambda: 0)
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, storage_prefetch_retries=None
        )
        s.invariant_checker = MagicMock()
        s.log_schedule_decisions = False
        s.req_to_token_pool = s.model_config = None
        s.spec_algorithm = SpeculativeAlgorithm.NONE
        s.enable_hierarchical_cache = False
        # A prefetch that hits takes a slot when it is submitted.
        s._prefetch_kvcache = lambda req: events.append(("prefetch", req, take(1)))
        s.sampling_params_pool = SimpleNamespace(admit=Mock(side_effect=_PassSeen))
        new_batch = SimpleNamespace(
            reqs=[waiting], prepare_for_extend=prepare_for_extend
        )

        with (
            patch.object(ScheduleBatch, "init_new", return_value=new_batch),
            self.assertRaises(_PassSeen),
        ):
            s._get_new_batch_prefill_raw(None, running_batch)

        self.assertEqual(events, [("batch", True, []), ("prefetch", victim, False)])
        self.assertEqual(list(s.waiting_queue), [victim])
        self.assertEqual(list(s.prefill_launched_reqs), [waiting])

    def test_a_request_no_release_admits_ends_the_pass(self):
        """With the batch full and no release that admits the matched request,
        the pass drops what its match staged and offers no later candidate."""
        s = _scheduler()
        running = _req("r")
        first, second = _waiting_req(), _waiting_req()
        asked = []

        class _Adder(PrefillAdder):
            preempts_by_demand = True

            def __init__(self, *_, **__):
                self.can_run_list = []
                self.preempt_list = []
                self.preempt_aborted = []

            def budget_state(self):
                return AddReqResult.CONTINUE

            def preempt_before_matching(self, req, request_retirer):
                return True

            def preempt_after_matching(self, req, request_retirer, *, min_victims, **_):
                asked.append((req, min_victims))
                return False

            def add_one_req(self, req, **_):
                raise AssertionError("a refused preemption admits no one")

        _prepare_preempting_pass(s, _Adder, [first, second])
        s._drop_unadmitted_match = Mock()
        # No row is free; a leaving request gives one back.
        _seat_by_rows(s, lambda: 0)
        move([running], s.running_reqs)

        new_batch, _ = s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[running]))

        self.assertIsNone(new_batch)
        self.assertEqual(asked, [(first, 1)])
        s._drop_unadmitted_match.assert_called_once_with(first)
        self.assertEqual(list(s.waiting_queue), [first, second])

    def test_rows_short_count_the_requests_that_must_leave(self):
        """Each leaving request gives one row back, so the count is how many
        rows the pass is short of once the candidate joins the requests it
        already admitted: one row for each of those, the beam width for a beam
        candidate, beside the rows promised to beam members."""
        s = _scheduler()
        running_bs = 4
        leader = SimpleNamespace(member_rows=2)  # the members of a width of three
        for case in (
            # Nothing free: one row, or the rows promised, or the beam's.
            dict(expected=1),
            dict(promised=2, expected=3),
            dict(beam_width=3, expected=3),
            dict(admitted=[None], expected=2),
            dict(promised=9, expected=5),  # more than the four running: none does
            # The gate prices the admitted requests at the candidate's beam
            # width; the rows seat them at one each.
            dict(free=3, admitted=[None], beam_width=2, gate_full=True, expected=0),
            dict(free=8, admitted=[None] * 3, beam_width=3, gate_full=True, expected=0),
            dict(free=2, admitted=[None], beam_width=2, gate_full=True, expected=1),
            dict(free=3, admitted=[None], expected=0),
            # A leader already admitted keeps its members' rows.
            dict(free=4, admitted=[leader], expected=0),
            dict(free=4, admitted=[leader], beam_width=2, gate_full=True, expected=1),
            # A continuing chunk holds the row it is counted for.
            dict(free=1, held=1, admitted=[None], expected=0),
            dict(held=1, admitted=[None], gate_full=True, expected=1),
            # The microbatch takes no more requests until one leaves.
            dict(free=8, pp=4, gate_full=True, expected=1),
            dict(free=8, pp=5, admitted=[None], gate_full=True, expected=1),
        ):
            with self.subTest(**{k: v for k, v in case.items() if k != "admitted"}):
                admitted = case.get("admitted", [])
                beam_width = case.get("beam_width")
                s.req_to_token_pool = SimpleNamespace(
                    available_size=lambda: case.get("free", 0)
                )
                s.beam_coordinator = SimpleNamespace(
                    pending_member_rows=lambda batch: case.get("promised", 0),
                    pending_member_rows_of=lambda reqs: sum(
                        r.member_rows for r in reqs if r is not None
                    ),
                )
                override = get_context().override_server_args(
                    pp_max_micro_batch_size=case.get("pp", 64)
                )
                override.install()
                try:
                    gate = dict(
                        num_held_rows=case.get("held", 0), admitted_reqs=admitted
                    )
                    victims = s.victims_for_a_row(
                        running_bs, len(admitted), beam_width, **gate
                    )
                    allocatable = s.get_num_allocatable_reqs(
                        running_bs, beam_width, **gate
                    )
                finally:
                    override.restore()
                self.assertEqual(victims, case["expected"])
                if "free" in case or "held" in case:
                    self.assertEqual(
                        len(admitted) >= allocatable, case.get("gate_full", False)
                    )

    def test_a_beam_request_the_free_rows_seat_releases_no_one(self):
        """The row gate calls the batch full for a beam request that follows
        an admitted one, pricing both at the beam width. With rows for both,
        preemption is asked to release no one for a row."""
        asked = []

        class _Adder(PrefillAdder):
            preempts_by_demand = True

            def __init__(self, *_, **__):
                self.can_run_list = []
                self.preempt_list = []
                self.preempt_aborted = []

            def budget_state(self):
                return AddReqResult.CONTINUE

            def preempt_before_matching(self, req, request_retirer):
                asked.append("full")
                return True

            def preempt_after_matching(self, req, request_retirer, *, min_victims, **_):
                asked.append(min_victims)
                if len(self.can_run_list) == 1:
                    raise _PassSeen
                return True

            def add_one_req(self, req, **_):
                self.can_run_list.append(req)
                return AddReqResult.CONTINUE

        override = get_context().override_server_args(pp_max_micro_batch_size=64)
        override.install()
        self.addCleanup(override.restore)
        for free_rows, expected in ((3, [0, "full", 0]), (2, [0, "full", 1])):
            with self.subTest(free_rows=free_rows):
                asked.clear()
                s = _scheduler()
                ordinary, beam = _waiting_req(), _waiting_req()
                beam.beam_group = SimpleNamespace(beam_width=2)
                _prepare_preempting_pass(s, _Adder, [ordinary, beam])
                s.req_to_token_pool = SimpleNamespace(available_size=lambda: free_rows)
                s.beam_coordinator = SimpleNamespace(
                    pending_member_rows=lambda batch: 0,
                    pending_member_rows_of=lambda reqs: 0,
                )
                running = _req("r")
                move([running], s.running_reqs)

                with self.assertRaises(_PassSeen):
                    s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[running]))

                self.assertEqual(asked, expected)

    def _assert_preempted_victim_requeued(self, *, free_rows):
        s = _scheduler()
        victim, other = _req("v"), _req("o")
        running_batch = ScheduleBatch(reqs=[victim, other])
        move(running_batch.reqs, s.running_reqs)
        waiting = _waiting_req()

        class _Adder(PrefillAdder):
            def __init__(self, page_size, tree_cache, allocator, batch, *_, **__):
                self.running_batch = batch
                self.can_run_list = []
                self.preempt_list = []
                self.preempt_aborted = []

            preempts_by_demand = True

            def budget_state(self):
                return AddReqResult.CONTINUE

            def preempt_before_matching(self, req, request_retirer):
                return True

            def preempt_after_matching(self, req, request_retirer, **_):
                req.init_next_round_input.assert_called_once()
                self.preempt_list.append(self.running_batch.reqs.pop(0))
                return True

            def add_one_req(self, req, **_):
                return AddReqResult.NO_TOKEN

        _prepare_preempting_pass(s, _Adder, [waiting])
        _seat_by_rows(s, lambda: free_rows)

        new_batch, _ = s._get_new_batch_prefill_raw(None, running_batch)

        self.assertIsNone(new_batch)
        self.assertEqual(list(s.waiting_queue), [waiting, victim])
        self.assertEqual(list(s.running_reqs), [other])

    def test_launch_counts_in_flight_steps_and_processing_drops_them(self):
        s = _scheduler()
        a, b = _req("a"), _req("b")
        first = _batch([a, b], ForwardMode.DECODE)
        second = _batch([a], ForwardMode.DECODE)
        s.running_batch = ScheduleBatch(reqs=[a, b])
        move([a, b], s.running_reqs)
        _launch(s, first)
        _launch(s, second)
        self.assertEqual((a.inflight_steps, b.inflight_steps), (2, 1))

        with envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True):
            s.process_batch_result(first, MagicMock())
            s.process_batch_result(second, MagicMock())
            self.assertEqual((a.inflight_steps, b.inflight_steps), (0, 0))
            with self.assertRaisesRegex(RuntimeError, r"launched with \[\]"):
                never_launched = _batch([_req("c")], ForwardMode.DECODE)
                s.process_batch_result(never_launched, MagicMock())


class TestRequeuePreempted(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def test_requeues_the_preempted_and_aborts_those_that_cannot_resume(self):
        s = _scheduler()
        resumed, lost = _req("resumed"), _req("lost")
        lost.to_finish = object()
        s._add_request_to_queue = Mock()
        s.request_retirer = Mock()
        s.metrics_reporter.enable_metrics = True
        collector = s.metrics_reporter.metrics_collector

        s.requeue_preempted(
            SimpleNamespace(preempt_list=[resumed], preempt_aborted=[lost])
        )

        s._add_request_to_queue.assert_called_once_with(resumed)
        collector.increment_retraction_aborts.assert_called_once_with(1)
        s.request_retirer.abort_retracted.assert_called_once_with(
            lost, reason=lost.to_finish
        )

        collector.reset_mock()
        s.requeue_preempted(SimpleNamespace(preempt_list=[resumed], preempt_aborted=[]))
        collector.increment_retraction_aborts.assert_not_called()

    def test_queue_check_agrees_with_the_queue_limit(self):
        """Preemption releases only requests the queue takes back, so the check
        must say yes exactly when `_abort_on_queued_limit` then queues them all,
        whatever order they come back in, and never yes to a lost request when
        a preempted one shares a waiting request's rid."""
        priorities = (0, 1, 2)
        cases = itertools.product(
            (1, 2, 3),  # limit
            itertools.product(priorities, repeat=2),  # other waiting requests
            ((p,) for p in priorities),  # one preempted request
            (False, True),  # lower values first
        )
        two_preempted = itertools.product(
            (1, 2, 3),
            itertools.product(priorities, repeat=2),
            itertools.permutations(priorities, 2),
            (False, True),
        )
        # (preempted index, other index) of two requests that share a rid, or None.
        twins = (None, *itertools.product((0, 1), repeat=2))
        answers = set()
        twin_lost = False
        for (limit, others, preempted, low_first), twin in itertools.product(
            [*cases, *two_preempted], twins
        ):
            for num_others in range(min(limit, len(others) + 1)):
                s = _scheduler()
                s.max_queued_requests = limit
                s.enable_priority_scheduling = True
                s.schedule_low_priority_values_first = low_first
                aborted = []

                def abort(req, *, message):
                    aborted.append(req)
                    if req.owner_list is s.waiting_queue:
                        move([req], s.running_reqs)

                s._abort_unavailable = abort
                admitted = _queued_req("admitted", 2)
                queue = [admitted] + [
                    _queued_req(f"other{i}", p)
                    for i, p in enumerate(others[:num_others])
                ]
                move(queue, s.waiting_queue)
                victims = [
                    _queued_req(f"victim{i}", p) for i, p in enumerate(preempted)
                ]
                if twin is not None:
                    victims[twin[0] % len(victims)].rid = f"other{twin[1]}"
                fits = s.can_requeue_preempted(victims, [admitted])
                move([admitted], s.running_reqs)

                for victim in victims:
                    if not s._abort_on_queued_limit(victim):
                        move([victim], s.waiting_queue)
                        # Queued after the others, so a tie evicts it first.
                        victim.time_stats.wait_queue_entry_time = 1.0

                kept = not any(req in victims for req in aborted)
                case = (limit, others[:num_others], preempted, low_first, twin)
                if twin is None:
                    self.assertEqual(fits, kept, case)
                else:
                    # Which preempted request evicts which depends on their order.
                    self.assertFalse(fits and not kept, case)
                    twin_lost |= not kept and len(aborted) > 1
                answers.add((fits, len(aborted) > 0))
        # Refused, queued into free slots, and queued over an outranked request.
        self.assertEqual(answers, {(False, True), (True, False), (True, True)})
        self.assertTrue(twin_lost)

    def test_a_dllm_pass_that_admits_nothing_still_requeues(self):
        """Preempted requests are released already, so a pass that admits no one
        must still queue them."""
        adder = SimpleNamespace(can_run_list=[])
        s = MagicMock(enable_priority_preemption=True)
        s._should_skip_prefill.return_value = False
        s._create_dllm_prefill_adder.return_value = adder

        batch = SchedulerDllmMixin.get_new_batch_dllm(s, ScheduleBatch(reqs=[]), [])

        self.assertIsNone(batch)
        s._update_state_for_batch.assert_called_once_with(adder)

    def test_a_dllm_pass_requeues_once_its_batch_holds_its_memory(self):
        """As the causal pass: queueing a preempted request may start a
        prefetch, so it follows the batch's own allocation."""
        adder = SimpleNamespace(can_run_list=[SimpleNamespace(time_stats=Mock())])
        s = MagicMock(enable_priority_preemption=True)
        s._should_skip_prefill.return_value = False
        s._create_dllm_prefill_adder.return_value = adder

        batch = SchedulerDllmMixin.get_new_batch_dllm(s, ScheduleBatch(reqs=[]), [])

        self.assertIs(batch, s._create_dllm_batch.return_value)
        calls = [name for name, _, _ in s.mock_calls]
        self.assertLess(
            calls.index("_create_dllm_batch"), calls.index("_update_state_for_batch")
        )
        s._update_state_for_batch.assert_called_once_with(adder)


class TestPriorityPreemptionUnderUnifiedMemory(CustomTestCase):
    """Priority preemption follows priority scheduling whether or not unified
    memory is on, and --disable-priority-preemption turns it off."""

    def _preemption(self, **fields):
        override = get_context().override_server_args(
            enable_priority_scheduling=True, **fields
        )
        override.install()
        self.addCleanup(override.restore)
        s = Scheduler.__new__(Scheduler)
        s.schedule_policy = "fcfs"
        s.tree_cache = MagicMock()
        s.enable_hierarchical_cache = False
        s.enable_priority_scheduling = True
        s.schedule_low_priority_values_first = False
        s.chunked_prefill_size = None
        s.metrics_reporter = SimpleNamespace(enable_metrics=False)
        s.dllm_config = None
        Scheduler.init_schedule_policy(s)
        return s.enable_priority_preemption

    def test_on_with_unified_memory(self):
        self.assertTrue(self._preemption(enable_unified_memory=True))

    def test_on_without_it(self):
        self.assertTrue(self._preemption(enable_unified_memory=False))

    def test_off_when_disabled_with_unified_memory(self):
        self.assertFalse(
            self._preemption(
                enable_unified_memory=True, disable_priority_preemption=True
            )
        )


if __name__ == "__main__":
    unittest.main()
