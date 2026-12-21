import unittest
from array import array
from functools import partial
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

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
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.sampling.sampling_params import SamplingParams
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
            init_next_round_input=Mock(),
            kv=SimpleNamespace(holds_mamba=False),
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
                return AddReqResult.NO_TOKEN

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

        new_batch, _ = s._get_new_batch_prefill_raw(None, running_batch)

        self.assertIsNone(new_batch)
        self.assertEqual(list(s.waiting_queue), [waiting, victim])
        self.assertEqual(list(s.running_reqs), [other])

    def test_pp_agreed_rejected_grammar_retires_before_queue_admission(self):
        """PP-agreed rejected grammar requests retire before _add_request_to_queue
        so they neither consume an empty waiting slot nor evict a waiting
        priority request, while PP1-only failures on PP0-admitted requests
        still take _add_request_to_queue in lockstep with PP0."""
        aborted_reason = FINISH_ABORT(
            "Grammar compilation queue is full",
            HTTPStatus.SERVICE_UNAVAILABLE,
            "ServiceUnavailableError",
        )
        rejected_req = SimpleNamespace(
            rid="pp_agreed_rejected",
            finished_reason=None,
            to_finish=aborted_reason,
            time_stats=SimpleNamespace(trace_ctx=SimpleNamespace(abort=Mock())),
        )
        pp1_local_err_req = SimpleNamespace(
            rid="pp1_local_error",
            finished_reason=None,
            to_finish=FINISH_ABORT("pp1 boom", HTTPStatus.BAD_REQUEST),
            time_stats=SimpleNamespace(trace_ctx=SimpleNamespace(abort=Mock())),
        )
        retirer = SimpleNamespace(abort=Mock())
        queued = []
        s = SimpleNamespace(
            chunked_req=None,
            prefill_admission_no_token=False,
            grammar_manager=SimpleNamespace(
                has_waiting_grammars=lambda: True,
                get_ready_grammar_requests=lambda: [rejected_req, pp1_local_err_req],
                should_retire_rejected=lambda r: r is rejected_req,
            ),
            _flush_linker_ingress_batch=Mock(),
            request_retirer=retirer,
            _retire_rejected_grammar_request=lambda r: (
                Scheduler._retire_rejected_grammar_request(s, r)
            ),
            _add_request_to_queue=lambda r: queued.append(r),
            enable_priority_preemption=False,
            is_hybrid_swa=False,
            waiting_queue=[],
        )
        running_batch = SimpleNamespace(batch_is_full=False, is_empty=lambda: True)

        new_batch, _ = Scheduler._get_new_batch_prefill_raw(s, None, running_batch)

        self.assertIsNone(new_batch)
        retirer.abort.assert_called_once_with(
            rejected_req,
            reason=aborted_reason,
            finished_reason=aborted_reason.to_json(),
        )
        self.assertEqual(queued, [pp1_local_err_req])

    def test_cached_invalid_grammar_retry_retires_without_evicting_priority_waiter(
        self,
    ):
        """A high-priority retry hitting a cached InvalidGrammarObject must
        retire before _add_request_to_queue so a valid lower-priority waiter
        is not evicted when waiting_queue is at max_queued_requests=1."""
        from sglang.srt.constrained.base_grammar_backend import (
            BaseGrammarBackend,
            InvalidGrammarObject,
        )
        from sglang.srt.constrained.grammar_manager import GrammarManager

        backend = BaseGrammarBackend(max_workers=1)
        self.addCleanup(backend.executor.shutdown, wait=True)
        backend.set_cache(("json", "{"), InvalidGrammarObject("invalid json schema"))

        tp = SimpleNamespace(
            cpu_group=object(), world_size=1, first_rank=0, is_first_rank=True
        )
        parallel = SimpleNamespace(
            attn_dp_enabled=False,
            attn_cp_size=1,
            pp_rank=0,
            pp_size=1,
            pp_async_batch_depth=0,
        )
        sched_for_gm = SimpleNamespace(
            server_args=None,
            dp_tp_group=tp,
            dp_tp_cpu_group=tp.cpu_group,
            attn_cp_group=None,
            pp_group=None,
        )
        from unittest.mock import patch

        with (
            patch(
                "sglang.srt.constrained.grammar_manager.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.constrained.grammar_manager.get_serving",
                return_value=SimpleNamespace(skip_tokenizer_init=True),
            ),
        ):
            gm = GrammarManager(sched_for_gm)
        gm.grammar_backend = backend

        valid_waiter = SimpleNamespace(
            rid="valid_prio_1",
            priority=1,
            time_stats=SimpleNamespace(wait_queue_entry_time=1.0),
        )
        retry_req = SimpleNamespace(
            rid="invalid_prio_10",
            priority=10,
            origin_input_ids=[1, 2],
            require_reasoning=False,
            sampling_params=SimpleNamespace(
                json_schema="{",
                regex=None,
                ebnf=None,
                structural_tag=None,
                custom_params=None,
            ),
            grammar=None,
            grammar_key=None,
            finished_reason=None,
            to_finish=None,
            time_stats=SimpleNamespace(trace_ctx=SimpleNamespace(abort=Mock())),
        )
        retry_req.set_finish_with_abort = (
            lambda msg, status_code=HTTPStatus.BAD_REQUEST, err_type="BadRequestError": (
                setattr(
                    retry_req, "to_finish", FINISH_ABORT(msg, status_code, err_type)
                )
            )
        )

        retirer = SimpleNamespace(abort=Mock())
        s = SimpleNamespace(
            invariant_checker=SimpleNamespace(expect_output=Mock()),
            grammar_manager=gm,
            _flush_linker_ingress_batch=Mock(),
            request_retirer=retirer,
            _retire_rejected_grammar_request=lambda r: (
                Scheduler._retire_rejected_grammar_request(s, r)
            ),
            _add_request_to_queue=Mock(),
            waiting_queue=[valid_waiter],
        )

        Scheduler._finish_generate_request(s, retry_req)

        s._add_request_to_queue.assert_not_called()
        retirer.abort.assert_called_once()
        abort_reason = retirer.abort.call_args.kwargs["reason"]
        self.assertEqual(abort_reason.status_code, HTTPStatus.BAD_REQUEST)
        self.assertIn("invalid json schema", abort_reason.message)
        self.assertEqual(s.waiting_queue, [valid_waiter])


if __name__ == "__main__":
    unittest.main()
