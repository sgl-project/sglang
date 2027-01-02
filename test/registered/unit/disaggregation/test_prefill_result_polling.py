"""CPU coverage for continuous input polling and coordinated prefill completion."""

import itertools
import multiprocessing
import tempfile
import unittest
from array import array
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
import torch.distributed as dist

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import (
    ReqToMetadataIdxAllocator,
    TransferBackend,
)
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
    ShutdownReq,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler import Scheduler, _dispatch_event_loop_once
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_pp_mixin import (
    _PP_PD_EARLY_SEND_STATE_TYPES,
    SchedulerPPMixin,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, leaving_retirer
from sglang.test.test_utils import CustomTestCase, published_topology, run_in_child
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=94, suite="base-a-test-cpu")


class _StopLoop(Exception):
    pass


class _Event:
    def __init__(self, ready=False, ready_after_queries=None):
        self.ready = ready
        # Finish the copy on the Nth query: a wait that takes no input never
        # reaches `ingest_requests`, where `ready_at` advances.
        self.ready_after_queries = ready_after_queries
        self.queries = 0
        self.synchronizations = 0
        self.blocking_synchronizations = 0

    def query(self):
        self.queries += 1
        if self.ready_after_queries is not None:
            self.ready = self.ready or self.queries >= self.ready_after_queries
        return self.ready

    def synchronize(self):
        self.synchronizations += 1
        if not self.ready:
            self.blocking_synchronizations += 1
        self.ready = True


def _batch(forward_iter, reqs=None):
    if reqs is None:
        reqs = [Req(str(forward_iter), "", [1, 2, 3, 4], SamplingParams())]
    return ScheduleBatch(
        reqs=reqs,
        forward_iter=forward_iter,
        forward_mode=ForwardMode.EXTEND,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )


def _result(event=None):
    return GenerationBatchResult(
        next_token_ids=torch.tensor([11]),
        copy_done=event if event is not None else _Event(),
    )


def _input(batch):
    return TokenizedGenerateReqInput(
        rid=str(batch.forward_iter),
        input_text="",
        input_ids=array("q", [1, 2, 3, 4]),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )


def _sending(reqs=()):
    sending = IndexedReqList(ListKind.PD_SENDING)
    move(reqs, sending)
    return sending


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    """Run real scheduling and result handling with controlled intake and GPU events."""

    chunked_req = Scheduler.chunked_req
    pause_generation = Scheduler.pause_generation
    _retract_batches = Scheduler._retract_batches
    _publish_paused_state = Scheduler._publish_paused_state
    continue_generation = Scheduler.continue_generation
    increment_scheduler_iterations = Scheduler.increment_scheduler_iterations
    _on_step_processed = Scheduler._on_step_processed
    _release_mm_inputs = Scheduler._release_mm_inputs

    def __init__(
        self,
        arrivals,
        results,
        ready_at,
        pause_at=None,
        resume_at=None,
        pause_mode="in_place",
    ):
        self.arrivals = arrivals
        self.batches = {b.forward_iter: b for b in arrivals if b is not None}
        self.results = results
        self.copy_events = {name: result.copy_done for name, result in results.items()}
        self.ready_at = ready_at
        self.ready_batches = deque()
        self.request_receiver = SimpleNamespace(recv_requests=self.recv_requests)
        self._incoming_requests = []
        self.pause_at = pause_at
        self.resume_at = resume_at
        self.pause_mode = pause_mode
        self.paused_states = []
        self.iteration = -1
        self.actions = []
        self.admission_attempts = []
        self.chunk_processes = Counter()
        self.result_processes = Counter()
        self.depths = []
        self.scheduler_stage_metrics = None
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.MOONCAKE
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.is_generation = True
        self.dllm_config = None
        self.tp_cpu_group = None
        self.tp_size = 1
        self.attn_cp_cpu_group = None
        self.attn_tp_cpu_group = None
        self.last_batch = None
        self.inflight_steps = InflightSteps()
        self.deferred_responses = DeferredResponses(
            output_streamer=None,
            request_retirer=None,
            send_abort=None,
        )
        self.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        self.decode_offload_manager = None
        self.hisparse_coordinator = None
        self.running_batch = ScheduleBatch(reqs=[])
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.invariant_checker = Mock()
        self.uocr_runtime = None
        self.waiting_queue = IndexedReqList(ListKind.WAITING)
        self.cur_batch_for_debug = None
        self.pause_state = PauseState()
        self.kv_release_gate = None
        self.mm_feature_receive_budget = None
        self.gracefully_exit = False
        self.enable_staging = False
        self.enable_hierarchical_cache = False
        self.enable_hicache_storage = False
        self.enable_overlap_mlx = False
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            move_bootstrapped=lambda dst: [], readiness_pacer=None
        )
        self.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req: batch
        )
        self.tree_cache = Mock(spec=["flush_pending_backups", "finish"])
        self.batch_result_processor = Mock(
            spec=[
                "snapshot_auxiliary_output_starts",
                "move_logprobs_to_cpu",
                "_maybe_collect_customized_info",
            ]
        )
        self.metrics_reporter = Mock(
            spec=[
                "report_prefill_stats",
                "log_batch_result_stats",
                "update_device_timer",
                "record_scheduler_active",
            ]
        )
        self.metrics_reporter.current_scheduler_metrics_enabled = False
        self.kv_events_publisher = Mock(spec=["publish_kv_events"])
        self.publish_load_snapshot = Mock()
        self.load_publisher = Mock(spec=["publish_load_stat"])
        self.load_inquirer = SimpleNamespace(get_loads=Mock())
        self.enable_fpm = False
        self._record_gang_step = Mock()
        self._record_step_counters = Mock()
        self._maybe_clear_mm_inputs = Mock()
        self.maybe_send_health_check_signal = Mock()
        self.disagg_prefill_transfer_queue = _sending()
        self.send_kv = Mock()
        self.process_pending_chunked_abort = Mock()
        self.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch: batch,
            shutdown_vote_pending=lambda: False,
        )

    def _process_hicache_events(self, should_retry_storage_prefetch=True):
        self.actions.append((self.iteration, "hicache", should_retry_storage_prefetch))

    def _poll_timeout_aborts(self):
        return []

    def ingest_requests(self, stop_at_pause=False):
        # GPU completion and incoming traffic advance even when intake is held.
        self.iteration += 1
        if self.iteration == len(self.arrivals):
            raise _StopLoop
        self.depths.append(len(self.inflight_steps))
        for name, iteration in self.ready_at.items():
            event = self.copy_events[name]
            event.ready = event.ready or self.iteration >= iteration
        self._incoming_requests.extend(self._inputs_for_step())
        return Scheduler.ingest_requests(self, stop_at_pause=stop_at_pause)

    def recv_requests(self, local_reqs=None):
        self.actions.append((self.iteration, "receive", None))
        if self.tp_cpu_group is not None:
            # A completion decision must never reorder the next intake collective.
            tick = torch.tensor([self.iteration])
            dist.broadcast(tick, src=0, group=self.tp_cpu_group)
            assert tick.item() == self.iteration
        inputs = self._incoming_requests
        self._incoming_requests = []
        return inputs + (local_reqs or [])

    def _inputs_for_step(self):
        inputs = []
        if self.iteration == self.pause_at:
            inputs.append(PauseGenerationReqInput(mode=self.pause_mode))
        if self.iteration == self.resume_at:
            inputs.append(ContinueGenerationReqInput(torch_empty_cache=False))
        if (batch := self.arrivals[self.iteration]) is not None:
            inputs.append(_input(batch))
        return inputs

    def process_input_requests(self, recv_reqs):
        for req in recv_reqs:
            name = (
                req.rid
                if isinstance(req, TokenizedGenerateReqInput)
                else type(req).__name__
            )
            self.actions.append((self.iteration, "dispatch", name))
            if isinstance(req, TokenizedGenerateReqInput):
                self.ready_batches.append(self.batches[int(req.rid)])
            elif isinstance(req, PauseGenerationReqInput):
                assert len(self.inflight_steps) <= 1, "Pause bypassed a result wait"
                self.pause_generation(req)
            elif isinstance(req, ContinueGenerationReqInput):
                self.continue_generation(req)
            elif isinstance(req, ShutdownReq):
                Scheduler.handle_shutdown(self, req)
            else:
                raise AssertionError(f"Unexpected input: {req}")

    def _record_scheduler_state_for_paused_engine(self):
        self.actions.append((self.iteration, "pause", None))
        self.paused_states.append((self.last_batch, tuple(self.inflight_steps)))

    def process_prefill_chunk(self, last_batch, running_batch):
        if last_batch is not None:
            self.chunk_processes[last_batch.forward_iter] += 1
        SchedulerDisaggregationPrefillMixin.process_prefill_chunk(
            self, last_batch=last_batch, running_batch=running_batch
        )

    def get_new_batch_prefill(self, running_batch):
        self.admission_attempts.append(self.iteration)
        batch = self.ready_batches.popleft() if self.ready_batches else None
        if batch is not None:
            self.actions.append((self.iteration, "prepare_batch", batch.forward_iter))
            # The request between two chunks stays in chunked_reqs.
            move(
                (
                    req
                    for req in batch.reqs
                    if req is not batch.chunked_req and req is not self.chunked_req
                ),
                self.prefill_launched_reqs,
            )
        return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

    def run_batch(self, batch):
        assert len(self.inflight_steps) < 2, (
            "Overwrote a live forward's keep-alive slot"
        )
        self.actions.append((self.iteration, "launch", batch.forward_iter))
        batch.add_inflight_step()
        return self.results[batch.forward_iter]

    war_barrier_is_coarse = True

    def _war_barrier_is_coarse(self):
        return self.war_barrier_is_coarse

    def _apply_war_barrier(self):
        self.actions.append((self.iteration, "barrier", None))

    def process_batch_result(self, batch, result):
        assert all(step.result is not result for step in self.inflight_steps)
        self.result_processes[batch.forward_iter] += 1
        self.actions.append((self.iteration, "process_result", batch.forward_iter))
        Scheduler.process_batch_result(self, batch, result)
        event = self.copy_events[batch.forward_iter]
        assert event.ready
        self.actions.append((self.iteration, "result", batch.forward_iter))

    def process_disagg_prefill_transfer_queue(self):
        self.actions.append((self.iteration, "inflight", None))

    def on_idle(self):
        self.actions.append((self.iteration, "idle", None))


def _run_loop(scheduler, enabled=True, **topology):
    with (
        published_topology(**topology),
        envs.SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING.override(enabled),
        patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"),
    ):
        scheduler.tp_size = get_parallel().tp_size
        scheduler.dp_tp_group = SimpleNamespace(
            world_size=(
                get_parallel().attn_tp_size
                if get_parallel().attn_dp_enabled
                else get_parallel().tp_size
            )
        )
        if not get_parallel().attn_dp_enabled:
            scheduler.dp_tp_cpu_group = scheduler.tp_cpu_group
        try:
            _dispatch_event_loop_once(scheduler)
        except _StopLoop:
            return
        if scheduler.gracefully_exit:
            return
    raise AssertionError("Scheduler exited before all arrivals were polled")


@contextmanager
def _single_rank_gloo_group():
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _make_unified_tree():
    req_pool = ReqToTokenPool(
        size=8, row_width=16, device="cpu", enable_memory_saver=False
    )
    allocator = TokenToKVPoolAllocator(
        size=32,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=MHATokenToKVPool(
            size=32,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        ),
        need_sort=False,
    )
    tree = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
        )
    )
    return req_pool, allocator, tree


class _RecordingKVSender(CommonKVSender):
    supports_host_tensor_indices = True

    def __init__(self, rid, kv_mgr, recorded, poll_fn=None):
        self.rid = rid
        self.kv_mgr = kv_mgr
        self._recorded = recorded
        self._poll_fn = poll_fn
        self._next_send_wait_event = None

    def poll(self):
        return self._poll_fn() if self._poll_fn is not None else KVPoll.Transferring

    def send(self, kv_indices, state_indices=None, **kwargs):
        wait_event = self._next_send_wait_event
        self._next_send_wait_event = None
        self._recorded.append(
            (self.rid, kv_indices, kwargs.get("indices_event"), wait_event)
        )


def _make_stream_req(
    rid,
    token_ids,
    req_pool,
    allocator,
    tree,
    sender,
    *,
    prefix_len=0,
    pending_bootstrap=False,
):
    req = Req(rid, "", array("q", token_ids), SamplingParams())
    req.refresh_fill_ids()
    req_pool.alloc([req])
    slots = allocator.alloc(len(token_ids))
    req_pool.write((req.kv.req_pool_idx, slice(0, len(token_ids))), slots)
    req.kv.set_row_len(len(token_ids))
    req.last_node = tree.root_node_handle(req.extra_key)
    req.lock = tree.lock(req.last_node)
    req.extend_end = len(token_ids)
    req.prefix_len = prefix_len
    req.start_send_idx = 0
    req.disagg_decode_prefix_len = 0
    req.pending_bootstrap = pending_bootstrap
    req.bootstrap_host = "10.0.0.1"
    req.metadata_buffer_index = 0
    req.disagg_kv_sender = sender
    return req, slots


_REAL_POLL_TRANSFERS = (
    SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue
)


class _StreamOverlapScheduler(_Scheduler):
    active_worker = Scheduler.active_worker
    _war_barrier_is_coarse = SchedulerDisaggregationPrefillMixin._war_barrier_is_coarse
    _apply_war_barrier = Scheduler._apply_war_barrier
    wait_for_launched_forward = Scheduler.wait_for_launched_forward

    def __init__(
        self,
        arrivals,
        results,
        ready_at,
        *,
        order,
        req_pool,
        allocator,
        tree,
        kv_mgr,
        coarse=True,
        war_enabled=True,
        on_before_launch=None,
        on_launch=None,
    ):
        super().__init__(arrivals, results, ready_at)
        del self.send_kv
        self.device = "cpu"
        self.device_module = order
        self.disagg_prefill_early_sent_rids = set()
        self.schedule_stream = order.current_stream()
        self.forward_stream = order.Stream()
        self._fwd_to_sched_event = order.Event()
        self._war_barrier_enabled = war_enabled
        self._coarse = coarse
        self._on_before_launch = on_before_launch
        self._on_launch = on_launch
        self.tp_worker = SimpleNamespace(
            last_shared_read_runner=SimpleNamespace(shared_read_done_event=None)
        )
        self.spec_worker = None
        self.req_to_token_pool = req_pool
        self.token_to_kv_pool_allocator = allocator
        self.tree_cache = tree
        self.disagg_metadata_buffers = SimpleNamespace(
            set_buf=lambda req: None,
            set_kv_checksum=lambda req, digest, sig: None,
        )
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            queue=[],
            kv_manager=kv_mgr,
            kv_checksum_signature=0,
            move_bootstrapped=lambda dst: [],
            readiness_pacer=None,
        )
        self.prefill_admission_no_token = False
        self.kv_checksum_computer = None
        self.output_streamer = SimpleNamespace(
            stream_output=lambda *args, **kwargs: None
        )

    def run_batch(self, batch):
        if self._on_before_launch is not None:
            self._on_before_launch(batch)
        res = super().run_batch(batch)
        if not self._coarse:
            read_done = self.device_module.Event()
            read_done.record(self.forward_stream)
            self.tp_worker.last_shared_read_runner.shared_read_done_event = read_done
        if self._on_launch is not None:
            self._on_launch(batch)
        self.forward_stream.after = batch.forward_iter
        return res


def _run_stream_loop(scheduler, extra_ctx=nullcontext()):
    with (
        published_topology(),
        envs.SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING.override(False),
        envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(True),
        envs.SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING.override(False),
        envs.SGLANG_FORCE_COARSE_WAR_BARRIER.override(False),
        extra_ctx,
    ):
        scheduler.tp_size = 1
        scheduler.dp_tp_group = SimpleNamespace(world_size=1)
        try:
            _dispatch_event_loop_once(scheduler)
        except _StopLoop:
            pass


def _dummy_kv_mgr():
    return SimpleNamespace(
        is_mla_backend=False,
        is_hybrid_mla_backend=False,
        kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
        kv_shard_size=1,
        enable_all_cp_ranks_for_transfer=False,
        is_dummy_cp_rank=False,
        prepare_send_state_indices=lambda s: s,
    )


class TestPrefillResultPolling(CustomTestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_empty_polls_and_arrival_bursts_preserve_storage_retry_pacing(self):
        class CapacityBlockedScheduler(_Scheduler):
            _process_hicache_events = Scheduler._process_hicache_events
            _process_storage_prefetch_retries = (
                Scheduler._process_storage_prefetch_retries
            )
            _retry_storage_prefetch = Scheduler._retry_storage_prefetch

            def _prefetch_kvcache(self, req, storage_hit_end):
                self.reissues.append(self.iteration)
                self.tree_cache.storage_prefetch_retries.poll_miss(req.rid)

            def get_new_batch_prefill(self, running_batch):
                if self.iteration > 0 and not self.result_processes[1]:
                    self.admission_attempts.append(self.iteration)
                    self.schedule_planner.calc_priority(
                        self.waiting_queue, running_batch.reqs
                    )
                    return NextBatchPlan(batch_to_run=None, running_batch=running_batch)
                return super().get_new_batch_prefill(running_batch)

        for arrivals_during_wait in (False, True):
            with self.subTest(arrivals_during_wait=arrivals_during_wait):
                arrivals = [_batch(1)] + [None] * 13
                if arrivals_during_wait:
                    arrivals[2:12] = [_batch(i) for i in range(2, 12)]
                scheduler = CapacityBlockedScheduler(arrivals, {1: _result()}, {1: 13})
                scheduler.enable_hierarchical_cache = True
                scheduler.enable_hicache_storage = True
                scheduler.reissues = []
                retries = StoragePrefetchRetries()
                radix_cache = RadixCache.create_simulated()
                matched_at = []

                def match_prefix(params):
                    matched_at.append(scheduler.iteration)
                    return radix_cache.match_prefix(params)

                scheduler.tree_cache = SimpleNamespace(
                    buffer_pipeline=None,
                    check_hicache_events=Mock(),
                    flush_pending_backups=Mock(),
                    storage_prefetch_retries=retries,
                    supports_fast_match_prefix=lambda: True,
                    window_reprefill_tail_tokens=lambda req=None: 0,
                    match_prefix=match_prefix,
                )
                scheduler.schedule_planner = SchedulePlanner(
                    "fcfs", scheduler.tree_cache, False, False, False
                )
                scheduler.ngram_embedding_manager.prepare_for_forward = Mock(
                    side_effect=lambda batch, chunked_req: batch
                )
                head, paced = (_batch(i).reqs[0] for i in (90, 91))
                for req in (head, paced):
                    req.origin_input_ids = array("q", req.origin_input_ids)
                    req.pending_bootstrap = False
                    req.disagg_kv_sender = SimpleNamespace(
                        poll=lambda: KVPoll.WaitingForInput
                    )
                move([head, paced], scheduler.waiting_queue)
                retries.poll_miss(paced.rid)

                with _single_rank_gloo_group():
                    _run_loop(scheduler, hicache_storage_prefetch_retry_poll_interval=2)

                attempts = list(range(12)) if arrivals_during_wait else [0, 1]
                self.assertEqual(scheduler.admission_attempts, attempts)
                self.assertEqual(
                    matched_at, [step for step in attempts[1:] for _ in range(2)]
                )
                self.assertEqual(
                    scheduler.ngram_embedding_manager.prepare_for_forward.call_count,
                    len(attempts),
                )
                # Empty polls still receive inputs and query completion after a miss.
                self.assertEqual(scheduler.copy_events[1].queries, 13)
                self.assertEqual(
                    [
                        step
                        for step, action, _ in scheduler.actions
                        if action == "receive"
                    ],
                    list(range(14)),
                )
                self.assertEqual(scheduler.reissues, [])
                self.assertEqual(paced.storage_prefetch_retry_attempts, 0)
                self.assertIn((13, "result", 1), scheduler.actions)
                # The next outer admission still gets the retry due at step three.
                self.assertEqual(
                    retries.pop_ready([head, paced], 2, 8), [(paced, None)]
                )

    def test_shutdown_during_intake_stops_new_batches_in_both_modes(self):
        class StoppingScheduler(_Scheduler):
            def _inputs_for_step(self):
                inputs = super()._inputs_for_step()
                if self.iteration == shutdown_at:
                    inputs.insert(0, ShutdownReq())
                return inputs

        for enabled in (False, True):
            for shutdown_at in (0, 1, 2):
                with self.subTest(enabled=enabled, shutdown_at=shutdown_at):
                    scheduler = StoppingScheduler(
                        [_batch(1), _batch(2), _batch(3), None],
                        {name: _result(_Event(ready=True)) for name in (1, 2, 3)},
                        {},
                    )
                    _run_loop(scheduler, enabled=enabled)

                    self.assertTrue(scheduler.gracefully_exit)
                    self.assertEqual(
                        scheduler.admission_attempts, list(range(shutdown_at))
                    )
                    self.assertEqual(
                        [a[2] for a in scheduler.actions if a[1] == "launch"],
                        list(range(1, shutdown_at + 1)),
                    )
                    self.assertEqual(
                        scheduler.result_processes,
                        {name: 1 for name in range(1, shutdown_at + 1)},
                    )
                    self.assertFalse(scheduler.inflight_steps)

    def test_transfers_are_polled_during_result_waits_only_when_enabled(self):
        for poll_transfers, expected in (
            (False, [0, 4, 5]),
            (True, [0, 1, 2, 3, 4, 5]),
        ):
            with self.subTest(poll_transfers=poll_transfers):
                scheduler = _Scheduler([_batch(1)] + [None] * 5, {1: _result()}, {1: 4})
                with envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                    poll_transfers
                ):
                    _run_loop(scheduler)

                polls = [
                    i for i, action, _ in scheduler.actions if action == "inflight"
                ]
                self.assertEqual(polls, expected)
                self.assertEqual(scheduler.result_processes, {1: 1})

    def test_blocking_result_wait_polls_transfers_until_copy_finishes(self):
        class TransferScheduler(_Scheduler):
            def process_disagg_prefill_transfer_queue(self):
                super().process_disagg_prefill_transfer_queue()
                waits = [a for a in self.actions if a == (1, "inflight", None)]
                if len(waits) == 3:
                    self.copy_events[1].ready = True

        cases = (
            (False, [FakeReq(rid="transferring")], 1, 0),
            (True, [], 1, 0),
            (True, [FakeReq(rid="transferring")], 0, 3),
        )
        for poll_transfers, inflight, blocking_syncs, wait_polls in cases:
            with self.subTest(poll_transfers=poll_transfers, inflight=inflight):
                scheduler = TransferScheduler(
                    [_batch(1)] + [None] * 3, {1: _result()}, {1: 4}
                )
                scheduler.disagg_prefill_transfer_queue = _sending(inflight)
                with envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                    poll_transfers
                ):
                    _run_loop(scheduler, enabled=False)

                event = scheduler.copy_events[1]
                self.assertEqual(event.blocking_synchronizations, blocking_syncs)
                trace = [a for a in scheduler.actions if a[0] == 1]
                self.assertEqual(
                    trace[-3:],
                    [(1, "process_result", 1), (1, "result", 1), (1, "inflight", None)],
                )
                self.assertEqual(trace.count((1, "inflight", None)), wait_polls + 1)
                self.assertEqual(scheduler.result_processes, {1: 1})

    def test_transfer_polling_waits_keep_pause_and_shutdown_ordering(self):
        # A transfer stays in flight throughout. The continuous loop polls it on
        # every waiting pass and holds a pause until the pending result finishes;
        # a shutdown ends the wait through the blocking path. The regular loop's
        # wait takes no input, so pause and shutdown land on the next pass.
        class EventScheduler(_Scheduler):
            def _inputs_for_step(self):
                inputs = super()._inputs_for_step()
                if self.shutdown_at == self.iteration:
                    inputs.insert(0, ShutdownReq())
                return inputs

        for continuous, event in (
            (continuous, event)
            for continuous in (True, False)
            for event in ("in_place", "retract", "shutdown")
        ):
            with self.subTest(continuous=continuous, event=event):
                pause = event != "shutdown"
                # The regular loop's wait never reaches intake, so its copies
                # finish while polled.
                queries = None if continuous else 3
                scheduler = EventScheduler(
                    [_batch(1), None, None, _batch(3)] + [None] * 6,
                    {
                        name: _result(_Event(ready_after_queries=queries))
                        for name in (1, 3)
                    },
                    {1: 4, 3: 8},
                    pause_at=2 if pause else None,
                    resume_at=6 if pause else None,
                    pause_mode=event if pause else "in_place",
                )
                scheduler.shutdown_at = None if pause else 2
                scheduler.disagg_prefill_transfer_queue = _sending(
                    [FakeReq(rid="transferring")]
                )
                with envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                    True
                ):
                    _run_loop(scheduler, enabled=continuous)

                actions = scheduler.actions
                first_result = actions.index(
                    next(a for a in actions if a[1:] == ("result", 1))
                )
                polls_before_result = [
                    a[0] for a in actions[:first_result] if a[1] == "inflight"
                ]
                if continuous:
                    self.assertEqual(
                        polls_before_result, [0, 1, 2, 3] if pause else [0, 1]
                    )
                else:
                    # Two polls inside pass 1's wait, with no intake between them.
                    self.assertEqual(polls_before_result, [0, 1, 1])
                    self.assertEqual(actions[first_result], (1, "result", 1))
                if pause:
                    self.assertEqual(scheduler.result_processes, {1: 1, 3: 1})
                    pause_dispatch = (
                        5 if continuous else 2,
                        "dispatch",
                        "PauseGenerationReqInput",
                    )
                    self.assertGreater(actions.index(pause_dispatch), first_result)
                    launches = [a for a in actions if a[1] == "launch"]
                    self.assertEqual(launches, [(0, "launch", 1), (6, "launch", 3)])
                    for name, event_ in scheduler.copy_events.items():
                        self.assertEqual(event_.blocking_synchronizations, 0, name)
                else:
                    self.assertTrue(scheduler.gracefully_exit)
                    self.assertEqual(scheduler.result_processes, {1: 1})
                    self.assertEqual(
                        [a for a in actions if a[1] == "launch"], [(0, "launch", 1)]
                    )
                    # Only the continuous loop is still waiting when shutdown lands.
                    self.assertEqual(
                        scheduler.copy_events[1].blocking_synchronizations,
                        int(continuous),
                    )

    def test_transfer_retirement_frees_metadata_once_at_the_first_successful_poll(self):
        # The prior request's transfer finishes at iteration 3 while batch 1's
        # result is pending until 5. Without transfer polling it retires after that
        # result; with it, during the wait. Either way it is released exactly once,
        # and a failed admission still retries only after the result.
        for poll_transfers, retired_at in ((False, 5), (True, 3)):
            with self.subTest(poll_transfers=poll_transfers):
                second = _batch(2)

                class MetadataBlockedScheduler(_Scheduler):
                    process_disagg_prefill_transfer_queue = SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue

                    def run_batch(self, batch):
                        result = super().run_batch(batch)
                        if batch.forward_iter == 1:
                            self.ready_batches.append(second)
                            move(second.reqs, self.waiting_queue)
                        return result

                    def get_new_batch_prefill(self, running_batch):
                        if self.iteration > 0 and second in self.ready_batches:
                            index = self.req_to_metadata_buffer_idx_allocator.alloc()
                            if index is None:
                                self.admission_attempts.append(self.iteration)
                                return NextBatchPlan(
                                    batch_to_run=None, running_batch=running_batch
                                )
                            second.reqs[0].metadata_buffer_index = index
                        return super().get_new_batch_prefill(running_batch)

                first = _batch(1)
                scheduler = MetadataBlockedScheduler(
                    [first] + [None] * 7,
                    {1: _result(), 2: _result()},
                    {1: 5, 2: 6},
                )
                allocator = ReqToMetadataIdxAllocator(2)
                scheduler.req_to_metadata_buffer_idx_allocator = allocator
                scheduler.output_streamer = SimpleNamespace(stream_output=Mock())
                prior = _batch(0).reqs[0]
                prior.metadata_buffer_index = allocator.alloc()
                prior.pending_bootstrap = False
                prior.bootstrap_host = FAKE_BOOTSTRAP_HOST
                prior.disagg_kv_sender = SimpleNamespace(
                    poll=lambda: (
                        KVPoll.Success
                        if scheduler.iteration >= 3
                        else KVPoll.Transferring
                    ),
                    clear=Mock(),
                )
                scheduler.disagg_prefill_transfer_queue = _sending([prior])
                first.reqs[0].metadata_buffer_index = allocator.alloc()
                for req in (first.reqs[0], second.reqs[0]):
                    req.pending_bootstrap = False
                    req.disagg_kv_sender = SimpleNamespace(
                        poll=lambda: KVPoll.Transferring
                    )
                released = []
                scheduler.request_retirer = leaving_retirer()
                release = scheduler.request_retirer.release
                leave = release.side_effect
                release.side_effect = lambda req, **kwargs: (
                    leave(req),
                    released.append(scheduler.iteration),
                )
                with (
                    _single_rank_gloo_group(),
                    envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                        poll_transfers
                    ),
                ):
                    _run_loop(scheduler)

                release.assert_called_once_with(prior, checkpoint=True)
                self.assertEqual(released, [retired_at])
                self.assertEqual(prior.metadata_buffer_index, -1)
                self.assertEqual(second.reqs[0].metadata_buffer_index, 0)
                self.assertIn((5, "result", 1), scheduler.actions)
                self.assertIn((6, "launch", 2), scheduler.actions)
                self.assertEqual(scheduler.admission_attempts[:3], [0, 1, 6])
                self.assertEqual(scheduler.copy_events[1].blocking_synchronizations, 0)
                self.assertEqual(scheduler.result_processes, {1: 1, 2: 1})

    def test_coarse_war_barrier_follows_previous_result_processing(self):
        steps = ("launch", "process_result", "inflight", "barrier")
        for coarse, polling, ready_at, expected in (
            # A whole-forward barrier waits until the previous result is processed.
            (True, False, 1, ["launch", "process_result", "inflight", "barrier"]),
            (True, True, 1, ["launch", "process_result", "inflight", "barrier"]),
            # Polling for an unfinished result still applies it before intake.
            (True, True, 2, ["launch", "barrier"]),
            # Transfer polling retires finished transfers before the barrier.
            (True, "transfers", 2, ["launch", "inflight", "barrier"]),
            # A read-done barrier keeps its place right after the launch.
            (False, False, 1, ["launch", "barrier", "process_result", "inflight"]),
            (False, True, 2, ["launch", "barrier"]),
        ):
            with self.subTest(coarse=coarse, polling=polling, ready_at=ready_at):
                scheduler = _Scheduler(
                    [_batch(1), _batch(2)] + [None] * 4,
                    {name: _result() for name in (1, 2)},
                    {1: ready_at, 2: ready_at + 1},
                )
                scheduler.war_barrier_is_coarse = coarse
                scheduler.disagg_prefill_transfer_queue = _sending(
                    [FakeReq(rid="transferring")]
                )
                with envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(
                    polling == "transfers"
                ):
                    _run_loop(scheduler, enabled=bool(polling))
                # Step 1 launches batch 2 while batch 1's result is pending.
                self.assertEqual(
                    [a[1] for a in scheduler.actions if a[0] == 1 and a[1] in steps],
                    expected,
                )

    def test_transfer_only_polling_defers_coarse_war_barrier_past_result_processing(
        self,
    ):
        """Defer coarse WAR barriers during transfer-only result waits;
        HiCache pumping and unified memory keep immediate ordering."""
        steps = ("launch", "process_result", "inflight", "hicache", "barrier")

        class _TransferPollScheduler(_Scheduler):
            def __init__(self, *args, empty_queue_on_first_poll=False, **kwargs):
                super().__init__(*args, **kwargs)
                self._empty_on_first = empty_queue_on_first_poll
                self._wait_polls = 0

            def process_disagg_prefill_transfer_queue(self):
                super().process_disagg_prefill_transfer_queue()
                if self.iteration != 1:
                    return
                self._wait_polls += 1
                if self._empty_on_first and self._wait_polls == 1:
                    self.disagg_prefill_transfer_queue = _sending()

            def _process_hicache_events(self, should_retry_storage_prefetch=True):
                if not should_retry_storage_prefetch:
                    self.actions.append((self.iteration, "hicache", None))

        def _run_case(
            queries,
            *,
            empty_mid_wait=False,
            pump_hicache=False,
            unified_memory=False,
        ):
            scheduler = _TransferPollScheduler(
                [_batch(1), _batch(2)] + [None] * 4,
                {
                    1: _result(_Event(ready_after_queries=queries)),
                    2: _result(_Event(ready=True)),
                },
                {1: 4, 2: 2},
                empty_queue_on_first_poll=empty_mid_wait,
            )
            scheduler.disagg_prefill_transfer_queue = _sending(
                [FakeReq(rid="transferring")]
            )
            if pump_hicache:
                scheduler.enable_hierarchical_cache = True
                scheduler.enable_hicache_storage = True
                _, _, scheduler.tree_cache = _make_unified_tree()
            with (
                envs.SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING.override(True),
                envs.SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING.override(
                    pump_hicache
                ),
            ):
                _run_loop(
                    scheduler, enabled=False, enable_unified_memory=unified_memory
                )
            return scheduler, [
                a[1] for a in scheduler.actions if a[0] == 1 and a[1] in steps
            ]

        for empty_mid_wait in (False, True):
            with self.subTest(case="transfer_only", empty_mid_wait=empty_mid_wait):
                sched, step1 = _run_case(3, empty_mid_wait=empty_mid_wait)
                polls = ["inflight"] if empty_mid_wait else ["inflight", "inflight"]
                self.assertEqual(
                    step1,
                    ["launch", *polls, "process_result", "inflight", "barrier"],
                )
                self.assertEqual(
                    sched.copy_events[1].blocking_synchronizations,
                    1 if empty_mid_wait else 0,
                )
                self.assertEqual(sched.result_processes, {1: 1, 2: 1})

        with self.subTest(case="pump_hicache"):
            _, step1 = _run_case(2, pump_hicache=True)
            self.assertEqual(
                step1,
                [
                    "launch",
                    "inflight",
                    "barrier",
                    "hicache",
                    "process_result",
                    "inflight",
                ],
            )

        with self.subTest(case="unified_memory"):
            _, step1 = _run_case(2, unified_memory=True)
            self.assertEqual(
                step1,
                ["launch", "barrier", "inflight", "process_result", "inflight"],
            )

    def test_hicache_load_back_fences_rebound_send_on_launch(self):
        """Rebound send_kv stays ahead of batch N+1 during transfer-only polling,
        except when batch N+1 launches a HiCache L2 load-back."""
        for hicache, consumer_idx, coarse, war_enabled, ready_queries in (
            (False, -1, True, True, 2),
            (False, 0, True, True, 2),
            (True, 0, True, True, 1),
            (True, 0, True, True, 2),
            (True, 0, False, True, 1),
            (True, 0, False, False, 1),
        ):
            with self.subTest(
                hicache=hicache,
                consumer_idx=consumer_idx,
                coarse=coarse,
                war_enabled=war_enabled,
                ready_queries=ready_queries,
            ):
                load_back = hicache and consumer_idx >= 0
                req_pool, allocator, tree = _make_unified_tree()
                kv_mgr, recorded, poll_after = _dummy_kv_mgr(), [], []
                req_a, _ = _make_stream_req(
                    "A",
                    [10, 11, 12, 13],
                    req_pool,
                    allocator,
                    tree,
                    _RecordingKVSender("A", kv_mgr, recorded),
                )
                req_b, slots_b = _make_stream_req(
                    "B",
                    [10, 11, 12, 13, 14],
                    req_pool,
                    allocator,
                    tree,
                    _RecordingKVSender("B", kv_mgr, recorded),
                    prefix_len=4,
                )
                b1, b2 = _batch(1, [req_a]), _batch(2, [req_b])
                b2.hicache_consumer_index = consumer_idx

                def _publish_b_prefix(batch):
                    if batch.forward_iter != 2:
                        return
                    ins = tree.insert(
                        InsertParams(
                            key=RadixKey(token_ids=array("q", [10, 11, 12, 13])),
                            value=slots_b[:4].clone(),
                        )
                    )
                    tree.unlock(req_b.lock)
                    req_b.last_node = ins.last_device_node
                    req_b.lock = tree.lock(req_b.last_node)
                    req_b.kv.protect_prefix(4)

                class _ProbeScheduler(_StreamOverlapScheduler):
                    def process_disagg_prefill_transfer_queue(self):
                        if self.iteration == 1 and not poll_after:
                            poll_after.append(self.schedule_stream.after)
                        super().process_disagg_prefill_transfer_queue()

                ev1 = _Event(ready_after_queries=ready_queries)
                scheduler = _ProbeScheduler(
                    [b1, b2] + [None] * 4,
                    {1: _result(ev1), 2: _result(_Event(ready=True))},
                    {1: 4, 2: 2},
                    order=_StreamOrder(),
                    req_pool=req_pool,
                    allocator=allocator,
                    tree=tree,
                    kv_mgr=kv_mgr,
                    coarse=coarse,
                    war_enabled=war_enabled,
                    on_before_launch=None if load_back else _publish_b_prefix,
                    on_launch=_publish_b_prefix if load_back else None,
                )
                scheduler.enable_hierarchical_cache = hicache
                scheduler.disagg_prefill_transfer_queue = _sending(
                    [FakeReq(rid="transferring")]
                )
                _run_stream_loop(scheduler)

                sends_a = [(p, ev) for rid, p, ev, _ in recorded if rid == "A"]
                self.assertEqual(len(sends_a), 1)
                sent_pages, idx_event = sends_a[0]
                self.assertIsNotNone(idx_event)
                self.assertEqual(ev1.blocking_synchronizations, 0)
                self.assertEqual(ev1.queries, ready_queries)
                self.assertEqual(sent_pages.tolist(), slots_b[:4].tolist())
                if war_enabled:
                    runner = scheduler.tp_worker.last_shared_read_runner
                    self.assertIsNone(runner.shared_read_done_event)
                if load_back:
                    self.assertGreaterEqual(idx_event.after, 2)
                    if ready_queries > 1:
                        self.assertGreaterEqual(poll_after[0], 2)
                else:
                    self.assertLess(idx_event.after, 2)
                    self.assertLess(poll_after[0], 2)

    def test_wait_poll_rebound_parked_send_waits_for_inflight_forward(self):
        """Rebound parked sends wait on forward_stream during result waits;
        private parked sends skip the wait, and checksums fence schedule_stream."""
        for use_checksum in (False, True):
            with self.subTest(use_checksum=use_checksum):
                req_pool, allocator, tree = _make_unified_tree()
                kv_mgr, recorded, checksum_after = _dummy_kv_mgr(), [], {}
                req_b1, chunk_slots = _make_stream_req(
                    "b1",
                    [10, 11, 12, 13, 14],
                    req_pool,
                    allocator,
                    tree,
                    _RecordingKVSender("b1", kv_mgr, recorded),
                )

                def _publish_chunk(batch):
                    if batch.forward_iter != 1:
                        return
                    ins = tree.insert(
                        InsertParams(
                            key=RadixKey(token_ids=array("q", [10, 11, 12, 13])),
                            value=chunk_slots[:4].clone(),
                        )
                    )
                    tree.unlock(req_b1.lock)
                    req_b1.last_node = ins.last_device_node
                    req_b1.lock = tree.lock(req_b1.last_node)
                    req_b1.kv.protect_prefix(4)

                class _ParkedPollScheduler(_StreamOverlapScheduler):
                    process_disagg_prefill_transfer_queue = _REAL_POLL_TRANSFERS

                ev1 = _Event(ready_after_queries=2)
                scheduler = _ParkedPollScheduler(
                    [_batch(1, [req_b1]), None, None, None],
                    {1: _result(ev1)},
                    {1: 4},
                    order=_StreamOrder(),
                    req_pool=req_pool,
                    allocator=allocator,
                    tree=tree,
                    kv_mgr=kv_mgr,
                    coarse=False,
                    on_launch=_publish_chunk,
                )

                def _parked_poll():
                    return (
                        KVPoll.WaitingForInput
                        if scheduler.iteration >= 1
                        else KVPoll.Bootstrapping
                    )

                def _finalize(req):
                    req.pending_bootstrap = False
                    return True

                def _record_checksum(page_indices, state_indices):
                    checksum_after[tuple(page_indices.tolist())] = (
                        scheduler.schedule_stream.after
                    )
                    return 0

                scheduler.disagg_prefill_bootstrap_queue.finalize_bootstrap = _finalize
                if use_checksum:
                    scheduler.kv_checksum_computer = SimpleNamespace(
                        compute=_record_checksum
                    )
                req_private, private_slots = _make_stream_req(
                    "private",
                    [20, 21, 22, 23],
                    req_pool,
                    allocator,
                    tree,
                    _RecordingKVSender("private", kv_mgr, recorded, _parked_poll),
                    pending_bootstrap=True,
                )
                req_rebound, _ = _make_stream_req(
                    "rebound",
                    [10, 11, 12, 13],
                    req_pool,
                    allocator,
                    tree,
                    _RecordingKVSender("rebound", kv_mgr, recorded, _parked_poll),
                    pending_bootstrap=True,
                )
                scheduler.disagg_prefill_transfer_queue = _sending(
                    [req_private, req_rebound]
                )
                _run_stream_loop(
                    scheduler,
                    patch(
                        "sglang.srt.disaggregation.utils._all_reduce_polls",
                        side_effect=lambda polls, group: polls,
                    ),
                )

                by_rid = {rid: (p, ie, we) for rid, p, ie, we in recorded}
                rebound_pages, rebound_idx_ev, rebound_wait = by_rid["rebound"]
                private_pages, _, private_wait = by_rid["private"]
                self.assertEqual(ev1.queries, 2)
                self.assertEqual(rebound_pages.tolist(), chunk_slots[:4].tolist())
                self.assertIsNotNone(rebound_wait)
                self.assertGreaterEqual(rebound_wait.after, 1)
                self.assertEqual(private_pages.tolist(), private_slots.tolist())
                self.assertIsNone(private_wait)
                if use_checksum:
                    self.assertEqual(checksum_after[tuple(private_slots.tolist())], 0)
                    self.assertGreaterEqual(
                        checksum_after[tuple(chunk_slots[:4].tolist())], 1
                    )
                else:
                    self.assertEqual(rebound_idx_ev.after, 0)

    def test_chunk_handoffs_across_polling_and_retract_pause(self):
        for enabled, pause_at, blocking_ends in (
            (True, None, ()),
            (False, 1, (4,)),
            (True, 1, (4,)),
            (True, 2, (8,)),
            (True, 4, (12,)),
        ):
            with self.subTest(enabled=enabled, pause_at=pause_at):
                req = Req("chunked", "", list(range(12)), SamplingParams())
                req.metadata_buffer_index = 1
                req.pending_bootstrap = False
                batches = [_batch(end, [req]) for end in (4, 8, 12)]
                results = {
                    b.forward_iter: GenerationBatchResult(
                        next_token_ids=torch.tensor([11]), copy_done=_Event()
                    )
                    for b in batches
                }
                checkpoint_ends = []

                class ChunkScheduler(_Scheduler):
                    def run_batch(self, batch):
                        end = int(batch.forward_iter)
                        req.extend_end = end
                        dst = (
                            self.chunked_reqs
                            if end < 12
                            else self.prefill_launched_reqs
                        )
                        if req.owner_list is not dst:
                            move([req], dst)
                        batch.chunked_req = self.chunked_req
                        batch.chunked_req = req if end < 12 else None
                        return super().run_batch(batch)

                    def checkpoint_disagg_prefill(self, req):
                        checkpoint_ends.append(req.extend_end)
                        super().checkpoint_disagg_prefill(req)

                if pause_at == 1:
                    arrivals = [batches[0], None, None, batches[1], batches[2]]
                    ready_at = {4: 20, 8: 7, 12: 8}
                elif pause_at == 2:
                    arrivals = [batches[0], batches[1], None, None, batches[2]]
                    ready_at = {4: 3, 8: 20, 12: 8}
                elif pause_at == 4:
                    # The second pending result is the request's final chunk.
                    arrivals = [batches[0], batches[1], None, batches[2], None]
                    ready_at = {4: 1, 8: 5, 12: 20}
                else:
                    arrivals = [batches[0], None, batches[1], None, batches[2]]
                    ready_at = {4: 4, 8: 6, 12: 8}
                scheduler = ChunkScheduler(
                    arrivals + [None] * 5,
                    results,
                    ready_at,
                    pause_at=pause_at,
                    resume_at=pause_at + 2 if pause_at is not None else None,
                    pause_mode="retract",
                )
                _run_loop(scheduler, enabled=enabled)

                self.assertEqual(
                    scheduler.send_kv.call_args_list,
                    [
                        call(req, end_idx=4),
                        call(req, end_idx=8),
                        call(req),
                    ],
                )
                # Pause must not take a cache snapshot that resume repeats.
                self.assertEqual(checkpoint_ends, [4, 8, 12])
                self.assertEqual(req.inflight_steps, 0)
                self.assertEqual(list(req.output_ids), [11])
                self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [req])
                self.assertEqual(scheduler.result_processes, {4: 1, 8: 1, 12: 1})
                for end, event in scheduler.copy_events.items():
                    self.assertEqual(event.synchronizations, 1)
                    self.assertEqual(
                        event.blocking_synchronizations,
                        int(not enabled or end in blocking_ends),
                    )

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_retract_resume_requeues_optimistic_chunk_after_result_finishes(self):
        for depth, yield_before_pause in ((1, False), (2, False), (2, True)):
            with self.subTest(depth=depth, yield_before_pause=yield_before_pause):
                req = Req("optimistic", "", list(range(12)), SamplingParams())
                req.metadata_buffer_index = 1
                req.pending_bootstrap = True
                req.kv.req_pool_idx = 1
                req.kv.kv_allocated_len = 8
                req.disagg_kv_sender = SimpleNamespace(
                    poll=lambda: KVPoll.Bootstrapping
                )
                chunk_count = 1 if yield_before_pause else depth
                chunks = [_batch(end, [req]) for end in (4, 8)[:chunk_count]]
                other = _batch(100)
                other.reqs[0].disagg_kv_sender = SimpleNamespace(
                    poll=lambda: KVPoll.WaitingForInput
                )

                class OptimisticScheduler(_Scheduler):
                    def run_batch(self, batch):
                        if req in batch.reqs:
                            req.extend_end = batch.forward_iter
                            if req.owner_list is not self.chunked_reqs:
                                move([req], self.chunked_reqs)
                            batch.chunked_req = req
                        return super().run_batch(batch)

                    def process_input_requests(self, inputs):
                        super().process_input_requests(inputs)
                        if any(
                            isinstance(item, TokenizedGenerateReqInput)
                            and item.rid == "100"
                            for item in inputs
                        ):
                            move(other.reqs, self.waiting_queue)

                pause_at = 2 if yield_before_pause else (1 if depth == 1 else 3)
                ready_at = {**{batch.forward_iter: 20 for batch in chunks}, 100: 7}
                if depth == 2:
                    ready_at[4] = pause_at + 1
                scheduler = OptimisticScheduler(
                    chunks + [other] + [None] * 8,
                    {batch.forward_iter: _result() for batch in [*chunks, other]},
                    ready_at,
                    pause_at=pause_at,
                    resume_at=pause_at + 2,
                    pause_mode="retract",
                )
                scheduler.processed_tokens_counter = 0
                scheduler.metrics_reporter.enable_metrics = False
                release_steps = []

                def release(req, tree_cache, checkpoint):
                    # Only the step being processed still carries it.
                    self.assertLessEqual(req.inflight_steps, 1)
                    release_steps.append(scheduler.iteration)
                    req.kv.req_pool_idx = None
                    req.kv.mark_kv_released()

                with (
                    _single_rank_gloo_group(),
                    patch(
                        "sglang.srt.disaggregation.prefill.release_kv_cache",
                        side_effect=release,
                    ) as release_kv,
                ):
                    _run_loop(scheduler, optimistic_prefill_attempts=2)

                release_kv.assert_called_once_with(
                    req, scheduler.tree_cache, checkpoint=False
                )
                self.assertEqual(
                    release_steps, [3 if depth == 1 or yield_before_pause else 5]
                )
                self.assertEqual(list(scheduler.waiting_queue), [req])
                self.assertEqual(req.prefill_attempt_count, 1)
                self.assertEqual(req.inflight_steps, 0)
                self.assertEqual(list(req.output_ids), [])
                self.assertIsNone(scheduler.chunked_req)
                self.assertEqual(
                    scheduler.result_processes,
                    {b.forward_iter: 1 for b in [*chunks, other]},
                )
                scheduler.send_kv.assert_called_once_with(other.reqs[0])

    def _run_ranks(self, worker, world_size, *args):
        context = multiprocessing.get_context("fork")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            processes = [
                context.Process(
                    target=run_in_child, args=(worker, rank, rendezvous, *args)
                )
                for rank in range(world_size)
            ]
            try:
                for process in processes:
                    process.start()
                for process in processes:
                    process.join(timeout=60)
                self.assertEqual([p.exitcode for p in processes], [0] * world_size)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)


class _ForwardLaunched(Exception):
    pass


class _EarlySendScheduler(SchedulerDisaggregationPrefillMixin):
    """Just enough Scheduler state for run_batch to reach the forward launch,
    and for process_prefill_chunk to send a chunk."""

    _on_step_launch = Scheduler._on_step_launch

    def __init__(self):
        self.scheduler_stage_metrics = None
        self.metrics_reporter = SimpleNamespace(record_scheduler_active=Mock())
        self.invariant_checker = Mock()
        self.forward_ct = 0
        self._sched_idled = False
        self.gc_controller = None
        self.processed_tokens_counter = 0
        self.scripted_scheduler_hook = None
        self.profiler_manager = SimpleNamespace(_profile_batch_predicate=Mock())
        self.forward_sleep_time = None
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.MOONCAKE
        self.enable_staging = False
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=64)
        # The wait event each send saw on its sender when it was issued.
        self.send_wait_events = []
        self.send_kv = Mock(
            side_effect=lambda req, **kwargs: self.send_wait_events.append(
                getattr(
                    getattr(req, "disagg_kv_sender", None),
                    "_next_send_wait_event",
                    None,
                )
            )
        )

    @property
    def is_generation(self):
        raise _ForwardLaunched


class _Request(SimpleNamespace):
    # Requests are tracked by identity.
    __hash__ = object.__hash__


class TestCachedPrefixEarlySend(CustomTestCase):
    def test_batch_that_starts_a_hicache_load_back_does_not_early_send(self):
        """A request can match pages whose HiCache load-back was submitted in the same
        build; early-sending them would read KV the H2D has not written yet (#44070)."""
        for consumer_index, expect_send in ((-1, True), (0, False)):
            scheduler = _EarlySendScheduler()
            req = _Request(
                prefix_len=128,
                host_hit_length=0,
                start_send_idx=0,
                pending_bootstrap=False,
                early_send_prefix_end=None,
                pp_linker_verdict_pending=False,
            )
            batch = SimpleNamespace(
                reqs=[req],
                add_inflight_step=Mock(),
                hicache_consumer_index=consumer_index,
                pp_linker_load=False,
                extend_num_tokens=32,
                forward_mode=SimpleNamespace(
                    is_prebuilt=lambda: False, is_extend=lambda: True
                ),
                chunked_req=None,
            )
            with self.subTest(consumer_index=consumer_index):
                with (
                    published_topology(disable_overlap_schedule=True),
                    envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
                ):
                    with self.assertRaises(_ForwardLaunched):
                        Scheduler.run_batch(scheduler, batch)
                if expect_send:
                    scheduler.send_kv.assert_called_once_with(req, end_idx=128)
                else:
                    scheduler.send_kv.assert_not_called()


class _ForwardEvent:
    """A launched forward's event: ready once the test says the forward ended."""

    def __init__(self):
        self.ready = False

    def record(self, stream=None):
        pass

    def query(self):
        return self.ready

    def synchronize(self):
        self.ready = True


class _PPEarlySendScheduler(SchedulerDisaggregationPrefillMixin, SchedulerPPMixin):
    def __init__(self, is_last_rank):
        self.pp_group = SimpleNamespace(is_last_rank=is_last_rank)
        self.model_config = SimpleNamespace(num_hidden_layers=8)
        self.forward_stream_ctx = nullcontext()
        self.device_module = SimpleNamespace(
            Event=_ForwardEvent, current_stream=lambda: None
        )
        self.disagg_prefill_early_sent_rids = set()
        self.disagg_prefill_early_send_pending = deque()
        self.disagg_prefill_early_send_stats = {"early": 0, "deferred": 0}
        self.sent = []

        def send(req, end_idx, **kwargs):
            # The forward's event rides on the sender to the transfer worker,
            # which consumes it with the first chunk.
            sender = req.disagg_kv_sender
            wait_event = sender._next_send_wait_event
            sender._next_send_wait_event = None
            self.sent.append((req.rid, end_idx, kwargs, wait_event))

        self._send_kv = send


def _early_req(
    rid, room, status=KVPoll.WaitingForInput, pulls_every_stage=True, **overrides
):
    kv_mgr = SimpleNamespace(
        request_status={room: status},
        decode_pulls_last_pp_stage=lambda bootstrap_room, layers: pulls_every_stage,
        kv_shard_size=1,
        enable_all_cp_ranks_for_transfer=False,
    )
    fields = dict(
        rid=rid,
        bootstrap_room=room,
        origin_input_ids=[1] * 8,
        extend_end=8,
        pending_bootstrap=False,
        metadata_buffer_index=0,
        discard_output_reason=None,
        to_finish=None,
        finished_reason=None,
        return_logprob=False,
        return_sampling_mask=False,
        grammar=None,
        bootstrap_host="10.0.0.1",
        disagg_kv_sender=SimpleNamespace(
            kv_mgr=kv_mgr,
            bootstrap_room=room,
            supports_host_tensor_indices=True,
            _next_send_wait_event=None,
        ),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _launched(reqs, forward_iter, chunked_req=None):
    return SimpleNamespace(
        reqs=reqs, forward_iter=forward_iter, chunked_req=chunked_req
    )


def _sampled(*token_ids, customized_info=None):
    return SimpleNamespace(
        next_token_ids=torch.tensor(token_ids),
        logits_output=SimpleNamespace(
            customized_info=customized_info, auxiliary_device_output=None
        ),
        forward_auxiliary_output=None,
        auxiliary_host_output=None,
    )


class TestPPPrefillEarlySend(CustomTestCase):
    def test_stage_sends_last_chunk_at_its_forward_and_leaves_aux_to_last_stage(self):
        self.enterContext(published_topology(pp_size=2))
        done = _early_req("done", 1)
        chunked = _early_req("chunked", 2, extend_end=4)
        logprob = _early_req("logprob", 3, return_logprob=True)
        aborted = _early_req("aborted", 4, to_finish=FINISH_ABORT("abort"))
        batch = _launched([done, chunked, logprob, aborted], 5, chunked_req=chunked)
        launch_event = _ForwardEvent()

        # A stage before the last sends now, fenced on its forward, without aux.
        stage = _PPEarlySendScheduler(is_last_rank=False)
        stage._pp_pd_early_send_last_chunks(batch, None, launch_event)
        no_aux = dict(first_output_id=None, send_aux=False)
        self.assertEqual(
            stage.sent, [("done", len(done.origin_input_ids), no_aux, launch_event)]
        )
        self.assertEqual(stage.disagg_prefill_early_sent_rids, {"done"})

        # The last stage waits for its forward's first token, then sends it as aux.
        last = _PPEarlySendScheduler(is_last_rank=True)
        last._pp_pd_early_send_last_chunks(batch, _sampled(7, 8, 9, 10), launch_event)
        last._pp_pd_flush_early_sends()
        self.assertEqual(last.sent, [])
        ((_, ready, _, _),) = last.disagg_prefill_early_send_pending
        ready.ready = True
        last._pp_pd_flush_early_sends()
        self.assertEqual(
            last.sent,
            [
                (
                    "done",
                    len(done.origin_input_ids),
                    dict(first_output_id=7, send_aux=True),
                    None,
                )
            ],
        )
        self.assertFalse(last.disagg_prefill_early_send_pending)

        # Customized info only exists with the result: that batch keeps its path.
        last = _PPEarlySendScheduler(is_last_rank=True)
        last._pp_pd_early_send_last_chunks(
            batch, _sampled(7, 8, 9, 10, customized_info={"k": [1]}), launch_event
        )
        self.assertFalse(last.disagg_prefill_early_send_pending)

        # Before a micro-batch's result its sends are forced out; an abort that
        # arrived since launch leaves the request to the result path.
        last = _PPEarlySendScheduler(is_last_rank=True)
        late = _early_req("late", 5)
        last._pp_pd_early_send_last_chunks(
            _launched([done, late], 6), _sampled(3, 4), launch_event
        )
        late.to_finish = FINISH_ABORT("abort")
        last._pp_pd_flush_early_sends(block_upto_forward_iter=5)
        self.assertEqual(last.sent, [])
        last._pp_pd_flush_early_sends(block_upto_forward_iter=6)
        self.assertEqual([s[0] for s in last.sent], ["done"])
        self.assertEqual(last.sent[0][2], dict(first_output_id=3, send_aux=True))

    def test_last_stage_keeps_auxiliary_output_on_the_result_path(self):
        self.enterContext(published_topology(pp_size=2))
        batch = _launched([_early_req("done", 1)], 5)
        for location in ("sampling", "forward", "host"):
            with self.subTest(location=location):
                result = _sampled(7)
                if location == "sampling":
                    result.logits_output.auxiliary_device_output = object()
                elif location == "forward":
                    result.forward_auxiliary_output = object()
                else:
                    result.auxiliary_host_output = object()
                last = _PPEarlySendScheduler(is_last_rank=True)
                last._pp_pd_early_send_last_chunks(batch, result, _ForwardEvent())
                self.assertFalse(last.disagg_prefill_early_send_pending)
                self.assertEqual(last.sent, [])

    def test_stage_keeps_the_aux_for_a_decode_that_runs_pp(self):
        # A decode rank that never pulls the last stage reads its aux from this
        # stage, so the request keeps the result path, which sends the aux.
        self.enterContext(published_topology(pp_size=2))
        matched = _early_req("matched", 1, pulls_every_stage=False)
        stage = _PPEarlySendScheduler(is_last_rank=False)
        stage._pp_pd_early_send_last_chunks(
            _launched([matched], 1), None, _ForwardEvent()
        )
        self.assertEqual(stage.sent, [])
        self.assertEqual(stage.disagg_prefill_early_sent_rids, set())

        def manager(*peer_layers, num_dst_ptrs=None):
            infos = {}
            for layers in peer_layers:
                peer = Mock()
                peer.layout.kv_layer_ids = layers
                peer.keys.kv = [0] * (
                    2 * len(layers) if num_dst_ptrs is None else num_dst_ptrs
                )
                infos[peer] = SimpleNamespace(is_dummy=False)
            return SimpleNamespace(is_mla_backend=False, transfer_infos={7: infos})

        # Prefill PP4 over 8 layers: this is stage 0 (0, 1); the last stage has 6, 7.
        def pulls(*peer_layers, room=7):
            return MooncakeKVManager.decode_pulls_last_pp_stage(
                manager(*peer_layers), room, range(6, 8)
            )

        # Decode without PP holds every layer: it pulls every prefill stage.
        self.assertTrue(pulls(list(range(8))))
        # A PP-matched decode rank holds only this stage's layers.
        self.assertFalse(pulls(list(range(8)), [0, 1]))
        # Decode PP2: its first rank spans stages 0 and 1 but not the last one.
        self.assertFalse(pulls(list(range(4))))
        # An unknown room keeps the aux here.
        self.assertFalse(pulls(list(range(8)), room=8))

        # Positional pairing (no layer ids): decode PP is 1 or matches prefill's,
        # so only a peer with exactly every layer's K and V pointers pulls the last
        # stage; any other count keeps the aux here (fails closed).
        def positional(num_dst_ptrs):
            peer = manager([], num_dst_ptrs=num_dst_ptrs)
            return MooncakeKVManager.decode_pulls_last_pp_stage(peer, 7, range(6, 8))

        self.assertTrue(positional(2 * 8))
        self.assertFalse(positional(2 * 2))  # a PP-matched rank's layers
        self.assertFalse(positional(3 * 8))  # an extra pointer per layer
        self.assertFalse(positional(2 * 8 + 2))  # draft entries appended

    def test_stage_asks_about_the_models_last_stage(self):
        # Layers 5 and 7 read layer 3's KV, so the model's last stage holds 3-7.
        self.enterContext(published_topology(pp_size=2))
        asked = []
        req = _early_req("done", 1)
        req.disagg_kv_sender.kv_mgr.decode_pulls_last_pp_stage = (
            lambda bootstrap_room, layers: asked.append(layers)
        )
        stage = _PPEarlySendScheduler(is_last_rank=False)
        stage._pp_kv_source_layers = [0, 1, 2, 3, 4, 3, 6, 3]
        stage._pp_pd_early_send_last_chunks(_launched([req], 1), None, _ForwardEvent())
        self.assertEqual(asked, [range(3, 8)])

    def test_stage_layout_must_show_which_layers_a_decode_pulls(self):
        # A stage's own registration, read as decode's is above: the first of
        # four stages over 8 layers holds layers 0 and 1.
        def shows(num_ptrs, layer_ids=(), is_mla=False):
            stage = SimpleNamespace(
                is_mla_backend=is_mla,
                kv_args=SimpleNamespace(
                    kv_data_ptrs=[0] * num_ptrs, kv_layer_ids=list(layer_ids)
                ),
            )
            return MooncakeKVManager.kv_layout_shows_pulled_layers(stage, range(0, 2))

        self.assertTrue(shows(2 * 2))  # K and V of each of its layers
        self.assertTrue(shows(2, is_mla=True))  # one region per layer
        # Paired by layer id, whatever the count (here with draft entries).
        self.assertTrue(shows(2 * 2 + 2, layer_ids=[0, 1, 0, 1, 8, 8]))
        self.assertTrue(shows(2 * 2, layer_ids=[0, 0, 1, 1], is_mla=True))
        self.assertFalse(shows(2 * 2 + 2))  # draft entries appended
        self.assertFalse(shows(3 * 2))  # an extra pointer per layer
        self.assertFalse(shows(2 * 2, is_mla=True))  # compressed MLA's buffer groups
        self.assertFalse(shows(1))  # one page envelope
        self.assertFalse(shows(0))

    def test_gate_needs_the_flag_and_a_verified_layout(self):
        self.enterContext(
            published_topology(
                pp_size=2,
                disaggregation_transfer_backend="mooncake",
                disaggregation_decode_allocation_policy="early",
            )
        )

        def enabled(is_mla=False, is_hybrid_mla=False, state_types=(), tree_cache=None):
            stage = _PPEarlySendScheduler(is_last_rank=False)
            stage.tree_cache = (
                UnifiedRadixCache.__new__(UnifiedRadixCache)
                if tree_cache is None
                else tree_cache
            )
            stage.disagg_prefill_bootstrap_queue = SimpleNamespace(
                kv_manager=SimpleNamespace(
                    is_mla_backend=is_mla,
                    is_hybrid_mla_backend=is_hybrid_mla,
                    kv_args=SimpleNamespace(state_types=list(state_types)),
                )
            )
            stage.kv_checksum_computer = None
            stage.enable_staging = False
            stage.enable_unified_cache_external_linker = False
            stage.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
            return stage._pp_pd_early_send_enabled()

        self.assertTrue(enabled())  # on by default
        with envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.override(False):
            self.assertFalse(enabled())

        # FlexKV subclasses RadixCache; cache plugins may use another base.
        class FlexKVLikeCache(RadixCache):
            pass

        for cache in (
            RadixCache.__new__(RadixCache),
            FlexKVLikeCache.__new__(FlexKVLikeCache),
            Mock(),
        ):
            with self.subTest(cache_type=type(cache).__name__):
                self.assertFalse(enabled(tree_cache=cache))
        self.assertTrue(enabled(is_mla=True))
        # Layouts no token-exact check covered keep the result path: MLA KV beside
        # Mamba state, and of the transferred state all but Mamba's.
        self.assertFalse(enabled(is_hybrid_mla=True, state_types=[StateType.MAMBA]))
        self.assertEqual(_PP_PD_EARLY_SEND_STATE_TYPES, {StateType.MAMBA})
        for state_types, expected in (
            ([StateType.MAMBA], True),
            ([StateType.SWA], False),
            ([StateType.DSA], False),
            ([StateType.MAMBA, StateType.SWA], False),
            ([StateType.MAMBA, StateType.DSA], False),
        ):
            with self.subTest(state_types=state_types):
                self.assertEqual(enabled(state_types=state_types), expected)

    def test_flush_before_a_result_waits_only_for_that_results_forward(self):
        # The result of forward 5 is next: its sends must go out first, while the
        # later forward 6 stays queued on the GPU instead of being waited for.
        self.enterContext(published_topology(pp_size=4))
        last = _PPEarlySendScheduler(is_last_rank=True)
        for rid, forward_iter, token in (("older", 5, 3), ("newer", 6, 4)):
            last._pp_pd_early_send_last_chunks(
                _launched([_early_req(rid, forward_iter)], forward_iter),
                _sampled(token),
                _ForwardEvent(),
            )
        (_, older, _, _), (_, newer, _, _) = last.disagg_prefill_early_send_pending
        last._pp_pd_flush_early_sends(block_upto_forward_iter=5)
        self.assertTrue(older.ready)
        self.assertFalse(newer.ready)
        self.assertEqual([s[0] for s in last.sent], ["older"])
        self.assertEqual(len(last.disagg_prefill_early_send_pending), 1)

    def test_sender_without_host_indices_keeps_the_result_path(self):
        # CP all-rank transfer or KV sharding reads the indices on the scheduler,
        # which an early send right after launch would block on.
        self.enterContext(published_topology(pp_size=2))
        stage = _PPEarlySendScheduler(is_last_rank=False)
        for field, value in (
            ("enable_all_cp_ranks_for_transfer", True),
            ("kv_shard_size", 2),
        ):
            with self.subTest(field=field):
                req = _early_req("r", 1)
                setattr(req.disagg_kv_sender.kv_mgr, field, value)
                batch = _launched([req], 1)
                self.assertFalse(stage._pp_pd_early_send_eligible(batch, req))


class TestIntermediateChunkSend(CustomTestCase):
    def test_pp_chunk_send_waits_on_its_own_microbatch_forward(self):
        """Under PP the loop sends a chunk before it processes the result of
        the microbatch that computed it, so that forward may still be writing
        the KV; overlap defers the send to result processing instead."""
        for pp_size, waits in ((1, False), (2, True)):
            scheduler = _EarlySendScheduler()
            scheduler.launch_event = object()
            req = _Request(
                prefix_len=0, extend_end=128, disagg_kv_sender=SimpleNamespace()
            )
            scheduler.chunked_req = req
            scheduler.checkpoint_disagg_prefill = Mock()
            scheduler.check_bootstrap = lambda req: True
            with (
                self.subTest(pp_size=pp_size),
                published_topology(pp_size=pp_size, disable_overlap_schedule=True),
            ):
                scheduler.process_prefill_chunk(
                    last_batch=None,
                    running_batch=SimpleNamespace(batch_is_full=True),
                )
                scheduler.send_kv.assert_called_once_with(req)
                (wait_event,) = scheduler.send_wait_events
                if waits:
                    # The loop's event for its newest launch, at or after this chunk's.
                    self.assertIs(wait_event, scheduler.launch_event)
                else:
                    self.assertIsNone(wait_event)


class _OrderedStream:
    """A GPU stream. `after` is the newest forward its queued work runs behind."""

    def __init__(self, order):
        self.order = order
        self.after = 0

    def wait_event(self, event):
        self.after = max(self.after, event.after)

    def wait_stream(self, stream):
        self.after = max(self.after, stream.after)

    def __enter__(self):
        self.order.streams.append(self)

    def __exit__(self, *exc):
        self.order.streams.pop()


class _OrderedEvent:
    """A GPU event. `after` is the newest forward it completes behind."""

    def __init__(self, order):
        self.order = order
        self.after = 0

    def record(self, stream=None):
        self.after = (stream or self.order.current_stream()).after

    def query(self):
        return self.after <= self.order.ended

    def synchronize(self):
        self.order.ended = max(self.order.ended, self.after)


class _StreamOrder:
    """Stands in for the device module of one PP stage. Forwards end in launch
    order, and no earlier than something waits for them: `ended` is the newest
    one a host wait has covered."""

    def __init__(self):
        self.ended = 0
        self.streams = [_OrderedStream(self)]

    def Stream(self, **kwargs):
        return _OrderedStream(self)

    def Event(self, **kwargs):
        return _OrderedEvent(self)

    def current_stream(self):
        return self.streams[-1]


class _PPPrefillStage(SchedulerDisaggregationPrefillMixin, SchedulerPPMixin):
    """The last stage of a PP prefill pipeline: the real loop, checkpoints and
    sends over a real radix tree. The model forward, the other stages and the
    transfer engine are stand-ins, which record the forward that writes each KV
    slot and the forwards each send is ordered behind. ``local_result``: the
    first stage instead, with SGLANG_ENABLE_PP_PD_LOCAL_RESULT voted on."""

    chunked_req = Scheduler.chunked_req
    active_worker = Scheduler.active_worker
    _apply_war_barrier = Scheduler._apply_war_barrier

    def __init__(
        self,
        arrivals,
        chunk_tokens,
        read_done_fastpath,
        paused=(),
        bootstrapped_at=None,
        local_result=False,
    ):
        # Iteration -> (rid, input ids) of the request that arrives in it.
        self.arrivals = dict(arrivals)
        self.chunk_tokens = chunk_tokens
        self.read_done_fastpath = read_done_fastpath
        self._canary_managers = ()
        # Iterations the engine is paused in, so that they launch nothing.
        self.paused = paused
        # Rid -> iteration its bootstrap completes in; the others arrive bootstrapped.
        self.bootstrapped_at = bootstrapped_at or {}
        self.iteration = -1
        self.forward_ct = 0
        self.launched_earlier = 0
        self.writers = {}
        # (rid, slot, forward that writes the slot, newest forward the send is
        # ordered behind, newest forward launched in an earlier iteration)
        self.reads = []
        # (rid, forward of the event the send waits for), one per send.
        self.waits = []
        # Rid -> newest forward launched before the iteration of its last result.
        self.launched_before_result = {}
        # (rid, aux index) of each request's last send.
        self.last_sends = []

        self.device = "cpu"
        self.device_module = order = _StreamOrder()
        self.schedule_stream = order.current_stream()
        self.forward_stream = self.forward_stream_ctx = order.Stream()
        self.copy_stream = self.copy_stream_ctx = order.Stream()
        self._fwd_to_sched_event = order.Event()
        self._war_barrier_enabled = True
        self.tp_worker = SimpleNamespace(
            last_shared_read_runner=SimpleNamespace(shared_read_done_event=None)
        )
        self.spec_worker = None

        self.req_to_token_pool = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            size=128,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=MHATokenToKVPool(
                size=128,
                page_size=1,
                dtype=torch.bfloat16,
                head_num=1,
                head_dim=8,
                layer_num=1,
                device="cpu",
                enable_memory_saver=False,
            ),
            need_sort=False,
        )
        self.tree_cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                page_size=1,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )

        self.pp_group = SimpleNamespace(
            is_first_rank=local_result, is_last_rank=not local_result, cpu_group=None
        )
        self.attn_tp_group = None
        # This stage's outputs come back to it around the ring of stages.
        self.output_ring = deque()
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.MOONCAKE
        self.enable_staging = False
        self.enable_unified_cache_external_linker = False
        self.kv_checksum_computer = None
        # MLA KV beside no state. The early send admits it; the tests turn it off.
        self.kv_manager = SimpleNamespace(
            is_mla_backend=True,
            is_hybrid_mla_backend=False,
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[]),
            kv_shard_size=1,
            enable_all_cp_ranks_for_transfer=False,
            is_dummy_cp_rank=False,
            prepare_send_state_indices=lambda state_indices: state_indices,
            add_transfer_request=self.add_transfer_request,
            deferred_bootstrap=None,
            # Every room has a decode, and it pulls the last stage.
            transfer_infos={},
            decode_pulls_last_pp_stage=lambda room, last_stage_layers: True,
        )
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            queue=[],
            pp_rank=0,
            pp_size=1,
            pp_poll_send_window=None,
            admit_room_waiters=lambda: None,
            move_bootstrapped=lambda dst, polls=None: [],
            finalize_bootstrap=self.finalize_bootstrap,
            kv_manager=self.kv_manager,
            readiness_pacer=None,
        )
        self.attn_cp_cpu_group = None
        self.attn_tp_cpu_group = None
        self.scheduler_stage_metrics = None
        self.disagg_metadata_buffers = SimpleNamespace(set_buf=lambda req: None)
        self.disagg_prefill_transfer_queue = _sending()
        self.waiting_queue = IndexedReqList(ListKind.WAITING)
        self.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.pause_state = PauseState()
        self.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch: batch
        )
        self.future_map = Mock()
        self.batch_result_processor = Mock()
        self.metrics_reporter = Mock()
        self.invariant_checker = Mock()
        self.maybe_send_health_check_signal = Mock()
        self.process_pending_chunked_abort = Mock()
        self._process_hicache_events = Mock()
        self.process_disagg_prefill_transfer_queue = Mock()
        self.on_idle = Mock()
        self._pp_pd_local_result_enabled = lambda: local_result
        # The PD prefill loop reads hf_config for the stage split.
        self.model_config = SimpleNamespace(
            num_hidden_layers=8, hf_config=SimpleNamespace()
        )
        if local_result:
            self.flush_wrapper = SimpleNamespace(prepare_pp_probe=lambda vote: False)
            self.checkpoint_manager = SimpleNamespace(pp_step=lambda all_ranks: None)
            self._pp_send_reqs_to_next_stage = lambda recv_reqs: []
            self._pp_send_capacity_digest = Mock()
            self._pp_send_proxy_to_next_stage = Mock()

    def run(self):
        def all_stages_vote_alike(votes, vote, group=None):
            votes[:] = [vote] * len(votes)

        def consensus_polls(sections, *args, local_result=None):
            return [
                [
                    KVPoll.WaitingForInput
                    if self.bootstrapped_at[sender.bootstrap_room] <= self.iteration
                    else KVPoll.Bootstrapping
                    for sender in section
                ]
                for section in sections
            ]

        with (
            patch("torch.distributed.all_gather_object", all_stages_vote_alike),
            patch(
                "sglang.srt.disaggregation.prefill"
                ".poll_and_all_reduce_prefill_pp_sections",
                consensus_polls,
            ),
        ):
            try:
                self.event_loop_pp_disagg_prefill()
            except _StopLoop:
                pass

    def increment_scheduler_iterations(self):
        pass

    def ingest_requests(self, stop_at_pause=False):
        self.iteration += 1
        self.launched_earlier = self.forward_ct
        if self.iteration in self.paused:
            self.pause_state.pause()
        else:
            self.pause_state.resume()
        if not (
            self.arrivals
            or self.chunked_req is not None
            or any(mb is not None for mb in self.mbs)
        ):
            raise _StopLoop
        return []

    def _pp_recv_typed_dict(self, expected_kind="default", all_gather_group=None):
        return (self.output_ring.popleft() if expected_kind == "output" else {}), None

    def _pp_send_dict_to_next_stage(
        self, tensor_dict, async_send=True, msg_type="default", ready_event=None
    ):
        self.output_ring.append(tensor_dict)
        return []

    def _admit(self, rid, input_ids):
        req = Req(
            rid,
            None,
            array("q", input_ids),
            SamplingParams(max_new_tokens=1),
            bootstrap_host="10.0.0.1",
        )
        self.req_to_token_pool.alloc([req])
        req.init_next_round_input(tree_cache=self.tree_cache)
        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(0, req.prefix_len)),
            self.tree_cache.path_device_indices(req.last_node),
        )
        req.lock = self.tree_cache.lock(req.last_node)
        req.metadata_buffer_index = 0
        req.pending_bootstrap = rid in self.bootstrapped_at
        req.disagg_pp_local_result = not req.pending_bootstrap
        sender = req.disagg_kv_sender = object.__new__(CommonKVSender)
        sender.kv_mgr = self.kv_manager
        sender.bootstrap_room = rid
        self.kv_manager.transfer_infos[rid] = {}
        sender.supports_host_tensor_indices = True
        sender.conclude_state = None
        sender.curr_idx = 0
        sender.num_kv_indices = len(input_ids)
        sender.aux_index = 0
        sender._transfer_start_time = None
        sender._next_send_wait_event = None
        sender.trace_ctx = Mock()
        sender._record_transfer_indices = Mock()
        return req

    def finalize_bootstrap(self, req):
        req.pending_bootstrap = False
        # As the real one: a parked sender keeps its wait event across init.
        req.disagg_kv_sender.init(len(req.origin_input_ids), req.metadata_buffer_index)
        return True

    def get_new_batch_prefill(self, running_batch):
        """One request per batch, up to chunk_tokens of it: matched against the
        real tree when it arrives, and given real slots."""
        req = self.chunked_req
        if req is not None:
            req.init_next_round_input()
        elif self.arrivals and min(self.arrivals) <= self.iteration:
            req = self._admit(*self.arrivals.pop(min(self.arrivals)))
        else:
            return NextBatchPlan(batch_to_run=None, running_batch=running_batch)
        input_len = len(req.origin_input_ids)
        end = min(input_len, req.prefix_len + self.chunk_tokens)
        self.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(req.prefix_len, end)),
            self.token_to_kv_pool_allocator.alloc(end - req.prefix_len),
        )
        req.kv.set_row_len(end)
        req.extend_end = end
        still_chunking = end < input_len
        dst = self.chunked_reqs if still_chunking else self.prefill_launched_reqs
        if req.owner_list is not dst:
            move([req], dst)
        batch = ScheduleBatch(
            reqs=[req],
            forward_mode=ForwardMode.EXTEND,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            chunked_req=req if still_chunking else None,
        )
        return NextBatchPlan(batch_to_run=batch, running_batch=running_batch)

    def run_batch(self, batch, pp_proxy_tensors=None):
        self.forward_ct += 1
        batch.forward_iter = self.forward_ct
        batch.add_inflight_step()
        if self.read_done_fastpath:
            # As maybe_publish_prefill_shared_read_done: recorded behind the
            # forward's shared reads, ahead of its KV writes.
            read_done = self.device_module.Event()
            read_done.record()
            self.tp_worker.last_shared_read_runner.shared_read_done_event = read_done
        self.forward_stream.after = self.forward_ct
        (req,) = batch.reqs
        row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        for slot in row[req.prefix_len : req.extend_end].tolist():
            self.writers[slot] = self.forward_ct
        return GenerationBatchResult(next_token_ids=torch.tensor([11]))

    def process_batch_result(self, batch, result):
        for req in batch.reqs:
            self.launched_before_result[req.rid] = self.launched_earlier
        self.process_batch_result_disagg_prefill(batch, result)
        batch.drop_inflight_step()

    def add_transfer_request(
        self,
        room,
        kv_indices,
        index_slice,
        is_last_chunk,
        *args,
        wait_event,
        indices_event,
        **kwargs,
    ):
        self.waits.append((room, wait_event.after if wait_event else 0))
        if is_last_chunk:
            self.last_sends.append((room, kwargs["aux_index"]))
        # The transfer worker synchronizes on both events before it reads.
        ordered_after = max(
            self.device_module.ended, wait_event.after if wait_event else 0
        )
        ordered_after = max(ordered_after, indices_event.after)
        for slot in kv_indices.tolist():
            self.reads.append(
                (room, slot, self.writers[slot], ordered_after, self.launched_earlier)
            )


class TestPPResultSend(CustomTestCase):
    # (pp_size, pp_async_batch_depth): the loop is their sum deep, and a result
    # is processed that many iterations less one after its launch.
    LOOPS = ((2, 0), (3, 0), (4, 0), (2, 1))

    def _check_shared_prefix_sends(
        self,
        pp_size,
        async_batch_depth,
        read_done_fastpath,
        parked=None,
        local_result=False,
    ):
        """Run `whole` and `chunked`, which compute the same uncached prefix in
        different microbatches. ``parked``: whole's result is processed before
        its bootstrap completes, so whole is sent an iteration later, off the
        result path; "idle" pauses the result's iteration, so that it launches
        nothing, and "busy" lets it launch. "write_through": the cache publishes
        whole only when its bootstrap completes, after chunked's first chunk.
        "write_back_at_bootstrap": the same, and the cache is no longer
        write-through from the iteration that bootstrap completes in.
        ``local_result``: on the first stage, off the output ring."""
        loop_size = pp_size + async_batch_depth
        write_through = parked in ("write_through", "write_back_at_bootstrap")
        shared = list(range(1, 9))
        # Its first chunk is checkpointed right before whole's result, or, for a
        # write-through cache, launched in the iteration of that result.
        chunked_arrival = loop_size - 1 if write_through else max(1, loop_size - 2)
        arrivals = {
            0: ("whole", shared + list(range(100, 104))),
            chunked_arrival: ("chunked", shared + list(range(200, 216))),
        }
        # Unrelated requests fill the iterations in between: in a deeper loop the
        # forward launched right after whole's is not the newest before its result.
        for iteration in range(1, chunked_arrival):
            arrivals[iteration] = (f"other{iteration}", [300 + iteration])
        topology = dict(
            pp_size=pp_size,
            pp_async_batch_depth=async_batch_depth,
            page_size=1,
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
        )
        stage_kwargs = dict(
            chunk_tokens=12,
            read_done_fastpath=read_done_fastpath,
            local_result=local_result,
        )
        if parked:
            topology.update(disaggregation_decode_allocation_policy="prefill_complete")
            stage_kwargs.update(bootstrapped_at={"whole": loop_size})
        if parked == "idle":
            stage_kwargs.update(paused={loop_size - 1})
        if write_through:
            # The chunk is checkpointed in an iteration that launches nothing.
            stage_kwargs.update(
                paused={loop_size}, bootstrapped_at={"whole": loop_size + 1}
            )

        def uses_write_through(cache):
            if parked == "write_back_at_bootstrap" and stage.iteration > loop_size:
                return False
            return write_through

        with (
            published_topology(**topology),
            # The sends under test are the result path's, not the early send's.
            envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.override(False),
            patch(
                "sglang.srt.disaggregation.prefill._uses_write_through_cache",
                uses_write_through,
            ),
        ):
            stage = _PPPrefillStage(arrivals, **stage_kwargs)
            stage.run()
        slots = {"whole": set(), "chunked": set()}
        for rid, slot, *_ in stage.reads:
            slots.setdefault(rid, set()).add(slot)
        # One of the two rows was rebound to the other's prefix slots.
        self.assertEqual(len(slots["whole"] & slots["chunked"]), len(shared))
        whole_writers = {writer for rid, _, writer, *_ in stage.reads if rid == "whole"}
        launched = stage.launched_before_result["whole"]
        # Every iteration before the one of whole's result launched a forward.
        self.assertEqual(launched, loop_size - 1)
        if write_through:
            # It was whole's, at its first checkpoint: onto slots written by a
            # forward launched from the iteration of its result on.
            self.assertGreater(max(whole_writers), launched)
        elif loop_size >= 3:
            # It was whole's, at its result: onto slots written by the newest
            # forward launched before that iteration, which is not its own.
            self.assertEqual(max(whole_writers), launched)
            self.assertGreater(len(whole_writers), 1)
        self.assertEqual(
            {
                (rid, writer, ordered_after)
                for rid, _, writer, ordered_after, _ in stage.reads
                if writer > ordered_after
            },
            set(),
            "a send reads KV of a forward it is not ordered behind: "
            "(request, that forward, newest forward the send waits for)",
        )
        self.assertEqual(
            {
                (rid, ordered_after, launched_earlier)
                for rid, *_, ordered_after, launched_earlier in stage.reads
                if ordered_after > launched_earlier
            },
            set(),
            "a send waits for a forward launched in its own iteration: (request, "
            "newest forward the send waits for, newest forward launched earlier)",
        )
        # Only the last stage sends decode's aux.
        self.assertEqual(
            sorted(stage.last_sends),
            sorted((rid, None if local_result else 0) for rid in slots),
        )
        return stage

    def _check_send_matrix(self, *, parked=None):
        for (pp_size, depth), read_done_fastpath in itertools.product(
            self.LOOPS, (True, False)
        ):
            with self.subTest(
                pp_size=pp_size,
                async_batch_depth=depth,
                read_done_fastpath=read_done_fastpath,
            ):
                self._check_shared_prefix_sends(
                    pp_size, depth, read_done_fastpath, parked=parked
                )

    def test_sends_follow_the_forwards_that_wrote_their_kv(self):
        """From a loop three iterations deep up, the chunked request's first chunk
        enters the tree before the other's result is processed, so that result's
        checkpoint rebinds its row to slots that a forward launched after its own
        writes."""
        self._check_send_matrix()

    def test_parked_send_follows_the_forwards_that_wrote_its_kv(self):
        """A parked request is sent when its bootstrap completes, at the start of
        an iteration: after one that launched nothing, the WAR barrier has not
        ordered the scheduler behind the newest forward."""
        self._check_send_matrix(parked="idle")

    def test_parked_send_waits_for_no_forward_launched_after_its_result(self):
        """The result's checkpoint is the last to rebind a parked request's row,
        so its send needs no forward that the loop launched from that iteration
        on, while the request waited for its bootstrap."""
        for (pp_size, depth), read_done_fastpath in itertools.product(
            self.LOOPS, (True, False)
        ):
            with self.subTest(
                pp_size=pp_size,
                async_batch_depth=depth,
                read_done_fastpath=read_done_fastpath,
            ):
                stage = self._check_shared_prefix_sends(
                    pp_size, depth, read_done_fastpath, parked="busy"
                )
                launched = stage.launched_before_result["whole"]
                self.assertEqual(
                    {
                        launched_earlier
                        for rid, *_, launched_earlier in stage.reads
                        if rid == "whole" and launched_earlier <= launched
                    },
                    set(),
                    f"no forward was launched between whole's result, after forward "
                    f"{launched}, and its send: newest forward launched before the send",
                )
                self.assertEqual(
                    {
                        waited_for
                        for rid, waited_for in stage.waits
                        if rid == "whole" and waited_for > launched
                    },
                    set(),
                    f"whole's send waits for a forward launched after forward "
                    f"{launched}, the newest one launched before its result",
                )

    def test_parked_send_follows_a_checkpoint_at_bootstrap_completion(self):
        """A write-through cache publishes a parked request only when its bootstrap
        completes. That checkpoint, not the result's, rebinds its row, and the
        slots may be of a chunk launched after the result was processed."""
        self._check_send_matrix(parked="write_through")

    def test_parked_send_follows_a_checkpoint_after_the_write_policy_changed(self):
        """A request parked behind a write-through cache is first published when its
        bootstrap completes, also if the cache is write-back by then. The send's
        event follows what that checkpoint did, not the write policy at the time."""
        self._check_send_matrix(parked="write_back_at_bootstrap")

    def test_local_result_sends_follow_the_forwards_that_wrote_their_kv(self):
        """A bootstrapped request's local result sends without aux, ordered after
        the forwards that wrote its KV. Parked requests keep the ring."""
        for (pp_size, depth), read_done_fastpath in itertools.product(
            self.LOOPS, (True, False)
        ):
            with self.subTest(
                pp_size=pp_size,
                async_batch_depth=depth,
                read_done_fastpath=read_done_fastpath,
            ):
                self._check_shared_prefix_sends(
                    pp_size, depth, read_done_fastpath, None, local_result=True
                )


if __name__ == "__main__":
    unittest.main()
