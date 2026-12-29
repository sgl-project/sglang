# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A decode step that skipped for the SCALA page quarantine decodes before
prefill admission runs again, and that wait cannot outlive the batch.

The end-to-end cases run the scheduler's own event loops, admission, retraction
and result processing over real pools; the stand-in replaces the model forward,
request intake and the idle housekeeping."""

import unittest
from array import array
from collections import Counter
from contextlib import contextmanager
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator.base import retire_scala_pages
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
from sglang.srt.scala.membership import MembershipLedger
from sglang.srt.scala.tree_cache import ScalaUnifiedRadixCache
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.scala.scheduler import DecodeScheduler
from sglang.test.scheduler_test_utils import make_inflight_steps
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE = 8
SAMPLED_TOKEN = 7
STOP_TOKEN = 9


def _allocator(*, scala, num_pages=6, page_size=PAGE):
    allocator_cls = (
        ScalaPagedTokenToKVPoolAllocator if scala else PagedTokenToKVPoolAllocator
    )
    allocator = allocator_cls(
        size=num_pages * page_size,
        page_size=page_size,
        dtype=torch.float16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )
    # A CPU pool: no Triton allocation kernels, no fused decode write.
    allocator.use_triton_kernels = False
    allocator.supports_fused_decode_write = False
    if scala:
        allocator.scala_ledger = MembershipLedger(
            page_size=page_size, track_request_slots=False
        )
    return allocator


def _req(rid, prompt, *, max_new_tokens, stop_token_ids=None):
    params = SamplingParams(
        temperature=0, max_new_tokens=max_new_tokens, stop_token_ids=stop_token_ids
    )
    params.normalize(None)
    return Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", prompt),
        sampling_params=params,
    )


class _Sampling:
    penalizer_orchestrator = SimpleNamespace(is_required=False)
    facts = SamplingFacts()

    def filter_batch(self, *args, **kwargs):
        pass

    def merge_batch(self, *args, **kwargs):
        pass

    def refresh_top_k_flags(self, *args, **kwargs):
        pass


class _LoopScheduler:
    """An aggregated scheduler without a model: `Scheduler`'s loops and
    scheduling methods, bound unmodified, over real pools, policy, adder and
    result processor. Requests arrive by loop iteration."""

    gc_controller = None
    scala_prefill_graph = None
    sort_running_longest_kv_first = Scheduler.sort_running_longest_kv_first
    event_loop_overlap = Scheduler.event_loop_overlap
    event_loop_normal = Scheduler.event_loop_normal
    should_process_last_batch_early = Scheduler.should_process_last_batch_early
    get_next_batch_to_run = Scheduler.get_next_batch_to_run
    get_new_batch_prefill = Scheduler.get_new_batch_prefill
    _get_new_batch_prefill_raw = Scheduler._get_new_batch_prefill_raw
    _count_waiting_held_rows = Scheduler._count_waiting_held_rows
    _holds_or_borrows_req_row = Scheduler._holds_or_borrows_req_row
    update_running_batch = Scheduler.update_running_batch
    _try_update_running_batch = Scheduler._try_update_running_batch
    _resolve_decode_pressure = Scheduler._resolve_decode_pressure
    _finish_running_batch = Scheduler._finish_running_batch
    _reqs_finishing_inflight = Scheduler._reqs_finishing_inflight

    def tick_elastic_scale(self):
        pass

    def _elastic_scale_down_in_transition(self):
        return False

    get_max_running_requests = Scheduler.get_max_running_requests
    get_admission_cap = Scheduler.get_admission_cap
    get_num_allocatable_reqs = Scheduler.get_num_allocatable_reqs
    _prepare_prefill_admission = Scheduler._prepare_prefill_admission
    _create_prefill_adder = Scheduler._create_prefill_adder
    _scan_waiting_queue = Scheduler._scan_waiting_queue
    _compatible_prefill_candidate = Scheduler._compatible_prefill_candidate
    _has_prefill_slot = Scheduler._has_prefill_slot
    _finish_prefill_batch = Scheduler._finish_prefill_batch
    _build_prefill_batch = Scheduler._build_prefill_batch
    _mix_prefill_with_running = Scheduler._mix_prefill_with_running
    _should_defer_prefill = Scheduler._should_defer_prefill
    _arm_prefill_decode_interval = Scheduler._arm_prefill_decode_interval
    process_pending_chunked_abort = Scheduler.process_pending_chunked_abort
    stash_chunked_request = Scheduler.stash_chunked_request
    still_in_batch = Scheduler.still_in_batch
    _on_step_launch = Scheduler._on_step_launch
    _on_step_processed = Scheduler._on_step_processed
    chunked_req = Scheduler.chunked_req
    _add_request_to_queue = Scheduler._add_request_to_queue
    _flush_linker_ingress_batch = Scheduler._flush_linker_ingress_batch
    _uses_pp_linker_boundary = Scheduler._uses_pp_linker_boundary
    _set_or_validate_priority = Scheduler._set_or_validate_priority
    _abort_on_queued_limit = Scheduler._abort_on_queued_limit
    _prefetch_kvcache = Scheduler._prefetch_kvcache

    def __init__(
        self,
        *,
        scala,
        overlap,
        num_pages=6,
        radix=True,
        arrivals=None,
        scripted_tokens=None,
        on_loop_top=None,
        max_iters=60,
    ):
        rows = 16
        set_global_server_args_for_scheduler(
            ServerArgs(model_path="dummy", page_size=PAGE, pp_max_micro_batch_size=rows)
        )
        self.token_to_kv_pool_allocator = _allocator(scala=scala, num_pages=num_pages)
        self.req_to_token_pool = ReqToTokenPool(
            size=rows, row_width=4096, device="cpu", enable_memory_saver=False
        )
        cache_cls = ScalaUnifiedRadixCache if scala else UnifiedRadixCache
        self.tree_cache = cache_cls(
            CacheInitParams(
                disable=not radix,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                page_size=PAGE,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        self.page_size = PAGE
        self.model_config = SimpleNamespace(
            is_encoder_decoder=False,
            vocab_size=1024,
            token_id_vocab_size=1024,
            hf_text_config=SimpleNamespace(),
            self_opened_think_start_ids=None,
            think_end_ids=None,
        )
        self.spec_algorithm = SimpleNamespace(
            is_none=lambda: True, supports_grammar_overlap=lambda: True
        )
        self.output_streamer = MagicMock()
        self.sampling_params_pool = SamplingParamsPool(
            num_rows=self.req_to_token_pool.req_to_token.shape[0],
            vocab_size=1024,
            device="cpu",
        )
        self.request_retirer = RequestRetirer(
            tree_cache=self.tree_cache,
            beam_coordinator=MagicMock(),
            hisparse_coordinator=None,
            uocr_runtime=None,
            sampling_params_pool=self.sampling_params_pool,
            send_abort_output=lambda *args, **kwargs: None,
            stream_output=lambda *args, **kwargs: None,
        )

        # Request lists, policy and ratio, as Scheduler builds them.
        self.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        self.waiting_queue = IndexedReqList(
            ListKind.WAITING, track_predicate=Scheduler._may_hold_or_borrow_req_row
        )
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.enable_priority_scheduling = False
        self.enable_priority_preemption = False
        self.abort_on_priority_when_disabled = False
        self.schedule_low_priority_values_first = False
        self.schedule_planner = SchedulePlanner(
            "fcfs", self.tree_cache, False, False, False
        )
        self.schedule_planner.on_bounded_lpm_state_change = lambda active: (
            self.waiting_queue.set_on_leave(
                self.schedule_planner.retire_waiting_members if active else None
            )
        )
        self.decode_token_estimator = DecodeTokenEstimator.from_config()

        # What the bound methods read, every optional feature off.
        self.scheduler_stage_metrics = None
        self.dllm_config = None
        self._pending_chunked_abort_req = None
        self._process_hicache_events = lambda **kwargs: None
        self.enable_hisparse = False
        self.hisparse_coordinator = None
        self._prefill_decode_interval_remaining = 0
        self.prefill_decode_interval = 0
        self.prefill_decode_interval_min_bs = 0
        self.prefill_delayer = None
        self.require_mlp_sync = False
        self.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch, need_sync=False: batch,
            maybe_convert_decode_to_extend=lambda batch: batch,
        )
        self.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req=None: batch
        )
        self.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        self.is_hybrid_swa = False
        self.min_free_slots_delayer = None
        self.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0,
            pending_member_rows_of=lambda reqs: 0,
            commit_decode=lambda reqs, tick: None,
        )
        self.uocr_runtime = None
        self._ack_waiting_health_checks = lambda: None
        self.processed_tokens_counter = 0
        self.disagg_prefill_bootstrap_queue = None
        self.disagg_prefill_transfer_queue = None
        self.chunked_prefill_size = None
        self.dynamic_chunk_sizer = None
        self.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=object(), prefill_aware_swa=False, live_scale=None
            )
        )
        self.max_prefill_tokens = 16384
        self.is_mixed_chunk = False
        self.priority_scheduling_preemption_threshold = 0
        self.max_prefill_bs = 0
        self.max_running_requests = rows
        self.max_queued_requests = None
        self.enable_lora = False
        self.enable_hicache_storage = False
        self.enable_lmcache = False
        self.enable_unified_cache_external_linker = False
        self._linker_ingress_pending = []
        self.enable_hierarchical_cache = False
        self.truncation_align_size = None
        self.disaggregation_mode = DisaggregationMode.NULL
        self._maybe_log_schedule_decision = lambda **kwargs: None
        self.invariant_checker = MagicMock()
        self.enable_overlap = overlap
        self.enable_skip_finishing_decode = overlap
        self.device = "cpu"
        self.load_inquirer = SimpleNamespace(
            _get_num_pending_tokens=lambda chunk_deduct=0: 0
        )
        self.metrics_reporter = MagicMock()
        self.metrics_reporter.enable_metrics = False
        self.metrics_reporter.num_generated_tokens = 0
        self.metrics_reporter.forward_ct_decode = 0
        self.forward_ct = 0
        self._sched_idled = False
        self.scripted_scheduler_hook = None
        self.profiler_manager = MagicMock()
        self.decode_offload_manager = None
        self.running_batch = ScheduleBatch(reqs=[], batch_is_full=False)
        self.last_batch = None
        self.inflight_steps = InflightSteps()
        self.cur_batch_for_debug = None
        self.is_generation = True
        self.enable_unified_memory = False
        self.pause_state = SimpleNamespace(paused=False)
        self.gracefully_exit = False

        self.batch_result_processor = SchedulerBatchResultProcessor(
            is_generation=True,
            model_config=self.model_config,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            hisparse_coordinator=self.hisparse_coordinator,
            req_to_token_pool=self.req_to_token_pool,
            kv_weight_version_tracker=None,
            decode_offload_manager=self.decode_offload_manager,
            metrics_collector=MagicMock(),
            metrics_reporter=self.metrics_reporter,
            tp_worker=self.tp_worker,
            spec_worker=None,
            logprob_result_processor=None,
            output_streamer=self.output_streamer,
            beam_coordinator=self.beam_coordinator,
            request_retirer=self.request_retirer,
            abort_request=MagicMock(),
            still_in_batch=self.still_in_batch,
            prefill_launched_reqs=self.prefill_launched_reqs,
        )

        # The stand-in's own state.
        self.arrivals = dict(arrivals or {})  # iteration -> requests
        # (rid, n) -> the token the request's n-th forward samples.
        self.scripted_tokens = dict(scripted_tokens or {})
        self.on_loop_top = on_loop_top
        self.max_iters = max_iters
        self.iteration = 0
        self.done_at = None
        self.all_reqs = []
        self.forwards = Counter()  # rid -> forwards launched
        self.launches = []  # (iteration, forward_ct, mode name, rids)
        # Per loop top: (the running batch's latch, its unfinished requests).
        self.loop_tops = []

    # ---- stand-ins the event loops call ----

    def increment_scheduler_iterations(self):
        """Loop top: observe the latch, then stop when done or out of passes."""
        self.iteration += 1
        self.loop_tops.append(
            (
                self.running_batch.scala_decode_waits,
                sum(not req.finished() for req in self.running_batch.reqs),
            )
        )
        if self.on_loop_top is not None:
            self.on_loop_top(self)
        finished = self.all_reqs and all(req.finished() for req in self.all_reqs)
        arrivals_left = any(i >= self.iteration for i in self.arrivals)
        if finished and not self.inflight_steps and not arrivals_left:
            self.done_at = self.iteration - 1
            self.gracefully_exit = True
        elif self.iteration > self.max_iters:
            self.gracefully_exit = True

    def ingest_requests(self, stop_at_pause=False):
        for req in self.arrivals.pop(self.iteration, ()):
            self.all_reqs.append(req)
            self._add_request_to_queue(req)
        return []

    def run_batch(self, batch):
        """The model forward: every row samples SAMPLED_TOKEN unless scripted."""
        launch = self._on_step_launch(batch)
        self.launches.append(
            (
                self.iteration,
                self.forward_ct,
                batch.forward_mode.name,
                tuple(req.rid for req in batch.reqs),
            )
        )
        tokens = []
        for req in batch.reqs:
            self.forwards[req.rid] += 1
            tokens.append(
                self.scripted_tokens.get(
                    (req.rid, self.forwards[req.rid]), SAMPLED_TOKEN
                )
            )
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.tensor(tokens, dtype=torch.int64),
            forward_launch=launch,
        )

    def _apply_war_barrier(self):
        pass

    def launch_batch_sample_if_needed(self, batch_result, batch):
        pass

    def process_batch_result(self, batch, result):
        """`Scheduler.process_batch_result` without publishing and metrics."""
        if batch.forward_mode.is_decode():
            self.batch_result_processor.process_batch_result_decode(batch, result)
        else:
            self.batch_result_processor.process_batch_result_prefill(batch, result)
        self._on_step_processed(batch, result)

    def on_idle(self):
        """`Scheduler.on_idle`: its SCALA retirement and the idle ratio reset."""
        retire_scala_pages(self.token_to_kv_pool_allocator, has_inflight_consumer=False)
        if (
            self.running_batch.is_empty()
            and not len(self.waiting_queue)
            and not self.inflight_steps
        ):
            self.decode_token_estimator.on_idle()

    # ---- driving and reading ----

    @contextmanager
    def model_free(self):
        """Batch preparation without a sampler, on the torch row writer."""
        with (
            patch("sglang.srt.mem_cache.allocation.support_triton", return_value=False),
            patch(
                "sglang.srt.managers.schedule_batch.SamplingBatchInfo",
                return_value=_Sampling(),
            ),
            patch(
                "sglang.srt.managers.scheduler.PrefillStats.from_adder",
                return_value=None,
            ),
        ):
            yield

    def run(self):
        with self.model_free():
            if self.enable_overlap:
                self.event_loop_overlap()
            else:
                self.event_loop_normal()
        return self

    def launches_of(self, mode, rid=None):
        return [
            launch
            for launch in self.launches
            if launch[2] == mode and (rid is None or rid in launch[3])
        ]

    def longest_wait(self):
        """The most consecutive passes that began with the latch set on a batch
        that still had requests to decode, the passes whose admission it shut."""
        longest = current = 0
        for latched, unfinished in self.loop_tops:
            current = current + 1 if latched and unfinished else 0
            longest = max(longest, current)
        return longest

    def describe(self):
        reqs = self.all_reqs
        return (
            f"done_at={self.done_at}, "
            f"outputs={[(req.rid, len(req.output_ids)) for req in reqs]}, "
            f"retractions={[(req.rid, req.retraction_count) for req in reqs]}, "
            f"prefill forwards={len(self.launches_of('EXTEND'))}, "
            f"loop tops={self.loop_tops}"
        )


def _long_reqs(*, stop_token_ids=None):
    """Three requests that reach a page boundary in the same decode step."""
    return [
        _req(
            f"s{i}",
            range(100 * i + 1, 100 * i + 8),
            max_new_tokens=5,
            stop_token_ids=stop_token_ids,
        )
        for i in range(3)
    ]


def _short_req(rid, *, max_new_tokens=3):
    """A request that holds one page and stays inside it."""
    first = {"f": 700, "q": 800, "r": 900}[rid]
    return _req(rid, range(first, first + 3), max_new_tokens=max_new_tokens)


# What upstream's tests hand to the hooks where a real scheduler has its
# allocator. None of them is SCALA.
def _non_scala_allocators():
    return (
        SimpleNamespace(scala_ledger=object(), available_size=lambda: 0),
        MagicMock(),
        _allocator(scala=False),
    )


class TestDecodeWaitField(CustomTestCase):
    def test_field_is_keyword_only_and_off_by_default(self):
        field = ScheduleBatch.__dataclass_fields__["scala_decode_waits"]
        self.assertTrue(field.kw_only)
        self.assertIs(ScheduleBatch(reqs=[]).scala_decode_waits, False)


def _decode_batch(*, fits, covered=(), latched=False):
    """A two-request running batch with scripted memory checks: `fits` is the
    decode fit check, `covered` the successive answers to whether the SCALA
    quarantine covers the shortfall."""
    reqs = [
        SimpleNamespace(
            rid=f"r{i}",
            origin_input_ids=[1],
            output_ids=[2],
            sampling_params=SimpleNamespace(max_new_tokens=3),
        )
        for i in range(2)
    ]
    batch = ScheduleBatch(reqs=reqs, batch_is_full=True, scala_decode_waits=latched)
    batch.filter_batch = Mock()
    batch.check_decode_mem = Mock(return_value=fits)
    batch.needs_decode_mem_scala_retire = Mock(side_effect=list(covered))
    batch.prepare_for_decode = Mock()

    def retract(_request_retirer):
        victim = batch.reqs[-1]
        batch.reqs = batch.reqs[:-1]
        return [victim], []

    batch.retract_decode = Mock(side_effect=retract)
    return batch


def _update_running_batch(allocator, batch, *, finishing=()):
    scheduler = DecodeScheduler(allocator)
    scheduler._reqs_finishing_inflight = lambda batch: list(finishing)
    with (
        patch("sglang.srt.managers.scheduler.TEST_RETRACT", False),
        patch(
            "sglang.srt.managers.scheduler.retract_decode",
            side_effect=lambda batch, request_retirer: batch.retract_decode(
                request_retirer
            ),
        ),
    ):
        return scheduler.update_running_batch(batch)


class TestDecodeWaitLatch(CustomTestCase):
    def test_pd_overlap_settles_before_retraction_then_waits_for_the_freed_page(self):
        self.enterContext(
            get_context().override_server_args(
                disaggregation_mode="decode",
                disaggregation_decode_retraction_backup="cpu_tensor",
                disable_radix_cache=True,
            )
        )
        allocator = _allocator(scala=True, num_pages=2)
        scheduler = DecodeScheduler(allocator)
        scheduler.scheduler_stage_metrics = None
        scheduler.get_new_prebuilt_batch = lambda batch: None
        scheduler.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch: batch
        )
        # Both requests have filled their first page with a step still in flight.
        reqs = _long_reqs()[:2]
        rows = {}
        for req in reqs:
            rows[req.rid] = allocator.alloc(PAGE)
            req.kv.set_row_len(PAGE)
            allocator.scala_ledger.import_pd_decode_preallocation(
                req, allocator, fill_len=PAGE
            )
            req.output_ids.append(SAMPLED_TOKEN)
        running = ScheduleBatch(
            reqs=reqs,
            token_to_kv_pool_allocator=allocator,
            model_config=SimpleNamespace(is_encoder_decoder=False),
            device="cpu",
            req_pool_indices=torch.arange(2),
            req_pool_indices_cpu=torch.arange(2),
            seq_lens=torch.full((2,), PAGE),
            orig_seq_lens=torch.full((2,), PAGE),
            batch_is_full=True,
            forward_iter=1,
        )
        running.prepare_for_decode = Mock()
        running.add_inflight_step()
        scheduler.inflight_steps = make_inflight_steps((running.copy(), 42))

        def commit(previous, token):
            for req in previous.reqs:
                req.output_ids.append(token)
            previous.drop_inflight_step()

        def retract(req, *, evict_for_req_count, offload_kv):
            self.assertTrue(offload_kv)
            self.assertEqual(req.inflight_steps, 0)
            self.assertEqual(list(req.output_ids), [SAMPLED_TOKEN, 42])
            allocator.free(rows[req.rid], host_page_ids=req.kv.scala_kv_pages)
            return True

        scheduler.process_batch_result = commit
        scheduler.request_retirer.retract.side_effect = retract
        select = scheduler.get_next_disagg_decode_batch_to_run
        with patch("sglang.srt.disaggregation.decode.set_schedule_time_batch") as stamp:
            plan = select(running, overlap=True)
            self.assertFalse(scheduler.inflight_steps)
            self.assertIsNone(plan.batch_to_run)
            self.assertIs(plan.running_batch, running)
            self.assertTrue(running.scala_decode_waits)
            self.assertFalse(running.batch_is_full)
            self.assertEqual(running.batch_size(), 1)
            self.assertEqual(allocator.scala_quarantined_size, PAGE)
            self.assertEqual(allocator.available_size(), 0)
            running.prepare_for_decode.assert_not_called()
            stamp.assert_not_called()

            allocator.retire_scala_pages(has_inflight_consumer=False)
            plan = select(running, overlap=True)
            self.assertIs(plan.batch_to_run, running)
            self.assertFalse(running.scala_decode_waits)
            scheduler.request_retirer.retract.assert_called_once()
            running.prepare_for_decode.assert_called_once_with()
            stamp.assert_called_once_with(running)

    def test_both_scala_skips_set_the_latch(self):
        cases = [
            # the quarantine covers the need: before retracting, after it
            ("before retracting", [True], 0),
            ("after retracting", [False, True], 1),
        ]
        for name, covered, retractions in cases:
            with self.subTest(name):
                batch = _decode_batch(fits=False, covered=covered)

                self.assertIsNone(_update_running_batch(_allocator(scala=True), batch))

                self.assertEqual(batch.retract_decode.call_count, retractions)
                batch.prepare_for_decode.assert_not_called()
                self.assertIs(batch.scala_decode_waits, True)

    def test_latch_clears_when_the_decode_step_proceeds(self):
        cases = [
            ("the step fits", True, []),
            ("a retraction makes room", False, [False, False]),
        ]
        for name, fits, covered in cases:
            with self.subTest(name):
                batch = _decode_batch(fits=fits, covered=covered, latched=True)

                self.assertIs(
                    _update_running_batch(_allocator(scala=True), batch), batch
                )

                batch.prepare_for_decode.assert_called_once_with()
                self.assertIs(batch.scala_decode_waits, False)

    def test_latch_survives_a_pass_that_does_not_decode(self):
        """Upstream's own skip, for requests finishing in flight, leaves the
        step waiting: the pages it waits for must not go to a prefill."""
        batch = _decode_batch(fits=False, latched=True)

        self.assertIsNone(
            _update_running_batch(
                _allocator(scala=True), batch, finishing=[SimpleNamespace(rid="f")]
            )
        )

        batch.prepare_for_decode.assert_not_called()
        self.assertIs(batch.scala_decode_waits, True)

    def test_latch_is_never_set_without_a_scala_allocator(self):
        for allocator in _non_scala_allocators():
            with self.subTest(allocator=type(allocator).__name__):
                batch = _decode_batch(fits=False)
                batch.needs_decode_mem_scala_retire = Mock(
                    side_effect=AssertionError("SCALA predicate reached")
                )

                self.assertIs(_update_running_batch(allocator, batch), batch)

                batch.retract_decode.assert_called_once()
                batch.prepare_for_decode.assert_called_once_with()
                self.assertIs(batch.scala_decode_waits, False)


class TestAdmissionBehindTheLatch(CustomTestCase):
    def setUp(self):
        self.addCleanup(reset_context)

    def test_shut_admission_always_comes_with_a_decode_attempt(self):
        """Only a decode attempt clears the latch, so it may shut admission
        only in a pass that makes one: an empty or prefill-only running batch
        is never decoded and must not be held."""

        def running_batch(*, empty=False, prefill_only=False, latched=True):
            reqs = [] if empty else [_req("x", [1, 2, 3], max_new_tokens=4)]
            return ScheduleBatch(
                reqs=reqs, is_prefill_only=prefill_only, scala_decode_waits=latched
            )

        cases = [
            # name, SCALA pool, running batch, admission is shut
            ("waiting batch", True, running_batch(), True),
            ("emptied batch", True, running_batch(empty=True), False),
            ("prefill-only batch", True, running_batch(prefill_only=True), False),
            ("no wait", True, running_batch(latched=False), False),
            ("upstream pool", False, running_batch(), False),
        ]
        for name, scala, batch, shut in cases:
            with self.subTest(name):
                sched = _LoopScheduler(scala=scala, overlap=False)
                waiting = _short_req("q")
                sched._add_request_to_queue(waiting)
                sched.update_running_batch = Mock(return_value=None)

                with sched.model_free():
                    plan = sched.get_next_batch_to_run(
                        running_batch=batch, last_batch=None
                    )

                if shut:
                    self.assertIsNone(plan.batch_to_run)
                    self.assertIs(waiting.owner_list, sched.waiting_queue)
                    sched.update_running_batch.assert_called_once_with(batch)
                else:
                    self.assertEqual([req.rid for req in plan.batch_to_run.reqs], ["q"])
                    sched.update_running_batch.assert_not_called()

    def _admission_pass(self, allocator, running_batch):
        """`Scheduler._get_new_batch_prefill_raw` up to its first delayer, which
        ends the pass here: it is asked only if the SCALA check let the pass
        through."""
        delayer = SimpleNamespace(should_delay=Mock(return_value=True))
        scheduler = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
            enable_priority_preemption=False,
            is_hybrid_swa=False,
            waiting_queue=[object()],
            _count_waiting_held_rows=lambda: 0,
            chunked_req=None,
            min_free_slots_delayer=delayer,
            get_num_allocatable_reqs=lambda running_bs, running_batch, num_held_rows: 1,
        )
        scheduler._prepare_prefill_admission = MethodType(
            Scheduler._prepare_prefill_admission, scheduler
        )
        result = Scheduler._get_new_batch_prefill_raw(scheduler, None, running_batch)
        self.assertEqual(result, (None, running_batch))
        return delayer.should_delay.called

    def test_admission_requires_both_a_latch_and_a_scala_allocator(self):
        latched = ScheduleBatch(reqs=[object()], scala_decode_waits=True)
        self.assertFalse(self._admission_pass(_allocator(scala=True), latched))

        spec_mock = Mock(spec=PagedTokenToKVPoolAllocator, scala_ledger=None)
        for allocator in (None, spec_mock, *_non_scala_allocators()):
            with self.subTest(allocator=type(allocator).__name__):
                self.assertTrue(self._admission_pass(allocator, latched))

        unlatched = ScheduleBatch(reqs=[object()])
        self.assertTrue(self._admission_pass(_allocator(scala=True), unlatched))


class TestDecodeBubbleLoops(CustomTestCase):
    """Six pages of eight tokens. s0..s2 (7-token prompts) hold three pages and
    need three more for the decode step that crosses their page boundary; a
    short request holds a fourth page."""

    def setUp(self):
        self.addCleanup(reset_context)

    def _retracted_newcomer(self, *, scala, overlap, radix=True):
        """r is admitted the pass before the boundary step, which leaves that
        step one page short: r is retracted and its page is quarantined."""
        running, short = _long_reqs(), _short_req("r")
        sched = _LoopScheduler(
            scala=scala, overlap=overlap, radix=radix, arrivals={1: running, 4: [short]}
        ).run()
        return sched, running, short

    def test_overlap_loop_decodes_after_the_bubble(self):
        """The retracted request must not be prefilled again before the step
        that waited for its page: in the overlap loop that prefill is merged
        unprocessed, is retracted again, and the scheduler cycles forever."""
        for radix in (True, False):
            with self.subTest(radix=radix):
                sched, running, short = self._retracted_newcomer(
                    scala=True, overlap=True, radix=radix
                )

                self.assertEqual(short.retraction_count, 1, sched.describe())
                self.assertIsNotNone(sched.done_at, sched.describe())
                self.assertEqual([len(req.output_ids) for req in running], [5, 5, 5])
                self.assertEqual(len(short.output_ids), 3)
                # Once before its retraction, once after the survivors are done.
                short_prefills = sched.launches_of("EXTEND", "r")
                self.assertEqual(len(short_prefills), 2, sched.describe())
                last_survivor_decode = sched.launches_of("DECODE", "s0")[-1]
                self.assertGreater(short_prefills[1][1], last_survivor_decode[1])
                # The wait ends with the step it was for.
                self.assertEqual(sched.longest_wait(), 1, sched.describe())

    def test_normal_loop_does_not_readmit_the_retracted_request_first(self):
        """Without overlap the re-admitted request commits a token per cycle, so
        the cycle ends, at the price of a second retraction and a repeated
        prefill."""
        sched, running, short = self._retracted_newcomer(scala=True, overlap=False)

        self.assertIsNotNone(sched.done_at, sched.describe())
        self.assertEqual([req.retraction_count for req in running], [0, 0, 0])
        self.assertEqual(short.retraction_count, 1)
        self.assertEqual(len(sched.launches_of("EXTEND")), 4, sched.describe())
        self.assertEqual(sched.longest_wait(), 1, sched.describe())

    def test_upstream_pool_never_waits(self):
        """The upstream allocator decodes in the pass that retracts: the same
        scenario sets no latch, and its counts are what SCALA has to match."""
        for overlap in (True, False):
            with self.subTest(overlap=overlap):
                sched, running, short = self._retracted_newcomer(
                    scala=False, overlap=overlap
                )

                self.assertIsNotNone(sched.done_at, sched.describe())
                self.assertEqual([req.retraction_count for req in running], [0, 0, 0])
                self.assertEqual(short.retraction_count, 1)
                self.assertEqual(len(sched.launches_of("EXTEND")), 4)
                self.assertFalse(any(latched for latched, _ in sched.loop_tops))

    def _finisher_frees_the_page(self, *, running, later, scripted_tokens=None):
        """f finishes on its prefill result while a decode step is in flight,
        so its page is still quarantined when the boundary step is scheduled:
        that step skips without retracting anyone."""
        arrivals = {1: running, 3: [_short_req("f", max_new_tokens=1)]}
        arrivals.update(later)
        return _LoopScheduler(
            scala=True, overlap=True, arrivals=arrivals, scripted_tokens=scripted_tokens
        ).run()

    def test_skip_without_retraction_holds_a_new_arrival_back(self):
        """A request that arrives while the step waits must not take the page
        the quarantine is about to return: the step would retract it for that
        page, and in the overlap loop again on every second pass."""
        running, newcomer = _long_reqs(), _short_req("q")
        sched = self._finisher_frees_the_page(running=running, later={6: [newcomer]})

        self.assertIsNotNone(sched.done_at, sched.describe())
        self.assertEqual(sched.longest_wait(), 1, sched.describe())
        self.assertEqual(
            [req.retraction_count for req in sched.all_reqs],
            [0, 0, 0, 0, 0],
            sched.describe(),
        )
        self.assertEqual(len(sched.launches_of("EXTEND")), 4, sched.describe())
        self.assertEqual(len(newcomer.output_ids), 3)

    def test_wait_holds_until_a_late_retirement(self):
        """A result processed before scheduling leaves the retracted page in
        the quarantine for one more pass; admission stays shut for both."""
        with envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.override(True):
            sched, running, short = self._retracted_newcomer(scala=True, overlap=True)

        self.assertIsNotNone(sched.done_at, sched.describe())
        self.assertEqual(sched.longest_wait(), 2, sched.describe())
        self.assertEqual([req.retraction_count for req in running], [0, 0, 0])
        self.assertEqual(short.retraction_count, 1)
        self.assertEqual(len(sched.launches_of("EXTEND")), 4, sched.describe())

    def test_batch_that_finishes_while_waiting_does_not_shut_admission(self):
        """Nothing decodes an empty batch, so nothing would clear its latch:
        a request that arrives after idle passes is admitted at once."""
        running = _long_reqs(stop_token_ids=[STOP_TOKEN])
        # The step in flight while the next one waits stops every survivor.
        stops = {(req.rid, 2): STOP_TOKEN for req in running}
        newcomer = _short_req("q")
        sched = self._finisher_frees_the_page(
            running=running, later={8: [newcomer]}, scripted_tokens=stops
        )

        self.assertEqual([len(req.output_ids) for req in running], [2, 2, 2])
        # The batch emptied with the latch set, and idled that way.
        self.assertGreaterEqual(sched.loop_tops.count((True, 0)), 2, sched.describe())
        self.assertEqual(sched.longest_wait(), 0, sched.describe())
        self.assertEqual(
            [launch[0] for launch in sched.launches_of("EXTEND", "q")], [8]
        )
        self.assertIsNotNone(sched.done_at, sched.describe())
        self.assertEqual(len(newcomer.output_ids), 3)

    def test_aborted_batch_still_decodes_and_ends_the_wait(self):
        """An abort finishes a running request at its next decode commit, so a
        waiting batch that is aborted whole still takes its step."""
        aborted = []

        def abort_the_waiting_batch(sched):
            if sched.running_batch.scala_decode_waits and not aborted:
                aborted.extend(sched.running_batch.reqs)
                for req in aborted:
                    # As Scheduler.abort_request does for a running request.
                    req.request_finish(FINISH_ABORT())

        running, short = _long_reqs(), _short_req("r")
        sched = _LoopScheduler(
            scala=True,
            overlap=True,
            arrivals={1: running, 4: [short]},
            on_loop_top=abort_the_waiting_batch,
        ).run()

        self.assertEqual([req.rid for req in aborted], ["s0", "s1", "s2"])
        self.assertIsNotNone(sched.done_at, sched.describe())
        for req in running:
            self.assertIsInstance(req.finished_reason, FINISH_ABORT)
        self.assertEqual(sched.longest_wait(), 1, sched.describe())
        self.assertEqual(len(sched.launches_of("EXTEND", "r")), 2, sched.describe())
        self.assertEqual(len(short.output_ids), 3)


if __name__ == "__main__":
    unittest.main()
