"""CPU coverage for continuous input polling and coordinated prefill completion."""

import multiprocessing
import tempfile
import unittest
from array import array
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from datetime import timedelta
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
from sglang.srt.disaggregation.prefill import (
    PREFILL_TRANSFER_POLL_INTERVAL_S,
    PREFILL_TRANSFER_POLL_LAYER_STRIDE,
    SchedulerDisaggregationPrefillMixin,
    _decoder_layers,
    _LaunchTimeTransferPolls,
)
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
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.managers.scheduler import Scheduler, _dispatch_event_loop_once
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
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
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, leaving_retirer
from sglang.test.test_utils import CustomTestCase, published_topology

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
        self.records = 0

    def record(self):
        self.records += 1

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
        self.result_queue = deque()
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
        self.gracefully_exit = False
        self.enable_staging = False
        self.enable_hierarchical_cache = False
        self.enable_hicache_storage = False
        self.enable_overlap_mlx = False
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            move_bootstrapped=lambda dst: []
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
        self._record_step_counters = Mock()
        self._maybe_clear_mm_inputs = Mock()
        self.maybe_send_health_check_signal = Mock()
        self.disagg_prefill_transfer_queue = _sending()
        self.send_kv = Mock()
        self.process_pending_chunked_abort = Mock()
        # No decoder layer list: the normal loop's launch-time polls hook nothing.
        self.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=torch.nn.Module())
        )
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
        self.depths.append(len(self.result_queue))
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
                assert len(self.result_queue) <= 1, "Pause bypassed a result wait"
                self.pause_generation(req)
            elif isinstance(req, ContinueGenerationReqInput):
                self.continue_generation(req)
            elif isinstance(req, ShutdownReq):
                Scheduler.handle_shutdown(self, req)
            else:
                raise AssertionError(f"Unexpected input: {req}")

    def _record_scheduler_state_for_paused_engine(self):
        self.actions.append((self.iteration, "pause", None))
        self.paused_states.append((self.last_batch, tuple(self.result_queue)))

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
        assert len(self.result_queue) < 2, "Overwrote a live forward's keep-alive slot"
        self.actions.append((self.iteration, "launch", batch.forward_iter))
        batch.add_inflight_step()
        return self.results[batch.forward_iter]

    war_barrier_is_coarse = True

    def _war_barrier_is_coarse(self):
        return self.war_barrier_is_coarse

    def _apply_war_barrier(self):
        self.actions.append((self.iteration, "barrier", None))

    def process_batch_result(self, batch, result):
        assert all(pending is not result for _, pending in self.result_queue)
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


def _normal_loop_rank_worker(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        rank_groups = [dist.new_group([r]) for r in range(2)]

        class TransferScheduler(_Scheduler):
            def process_disagg_prefill_transfer_queue(self):
                self.actions.append((self.iteration, "inflight", None))
                return SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue(
                    self
                )

        # The forward finishes after 2 queries on rank 0 and 5 on rank 1.
        first = _batch(1)
        first.reqs[0].pending_bootstrap = False
        first.reqs[0].disagg_kv_sender = SimpleNamespace(
            poll=lambda: KVPoll.Transferring
        )
        scheduler = TransferScheduler(
            [first, None, None],
            {1: _result(_Event(ready_after_queries=(2, 5)[rank]))},
            {},
        )
        scheduler.tp_cpu_group = dist.group.WORLD
        scheduler.attn_tp_cpu_group = dist.group.WORLD
        scheduler.attn_cp_cpu_group = rank_groups[rank]
        allocator = ReqToMetadataIdxAllocator(2)
        scheduler.req_to_metadata_buffer_idx_allocator = allocator
        scheduler.output_streamer = SimpleNamespace(stream_output=Mock())
        scheduler.request_retirer = leaving_retirer()
        released = []
        leave = scheduler.request_retirer.release.side_effect
        scheduler.request_retirer.release.side_effect = lambda req, **kwargs: (
            leave(req),
            released.append(list(scheduler.actions)),
        )
        # A prior request's KV is in flight: rank 0 reports Success at once,
        # rank 1 from its third poll.
        poll = Mock(return_value=KVPoll.Success)
        if rank == 1:
            poll.side_effect = [KVPoll.Transferring] * 2 + [KVPoll.Success] * 8
        prior = _batch(0).reqs[0]
        prior.metadata_buffer_index = allocator.alloc()
        prior.pending_bootstrap = False
        prior.bootstrap_host = FAKE_BOOTSTRAP_HOST
        prior.disagg_kv_sender = SimpleNamespace(poll=poll, clear=Mock())
        scheduler.disagg_prefill_transfer_queue = _sending([prior])
        with patch("sglang.srt.disaggregation.prefill.time.sleep"):
            _run_loop(
                scheduler,
                enabled=False,
                tp_size=2,
                disable_overlap_schedule=True,
                ranks={"world_rank": rank},
            )

        # Both ranks poll the transfer through the forward in lockstep and
        # release it at the first poll that reduces to Success on both (the
        # third), before the forward's result, then stop polling: the queue
        # is empty. Rank 1's forward is still running, so its result blocks.
        assert len(released) == 1, released
        assert released[0][-1] == (0, "inflight", None), released
        assert released[0].count((0, "inflight", None)) == 3, released
        assert (0, "process_result", 1) not in released[0], released
        event = scheduler.copy_events[1]
        trace = [a for a in scheduler.actions if a[0] == 0]
        wait = trace[: trace.index((0, "process_result", 1))]
        outcome = [
            wait.count((0, "inflight", None)),
            event.queries,
            event.blocking_synchronizations,
            poll.call_count,
            prior.metadata_buffer_index,
        ]
        assert outcome == [3, 3, rank, 3, -1], outcome
        # Batch 1's request entered the queue after its result and is polled
        # once per step from then on.
        assert len(scheduler.disagg_prefill_transfer_queue) == 1
        assert trace[-1] == (0, "inflight", None), trace
    finally:
        dist.destroy_process_group()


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
                    self.policy.calc_priority(self.waiting_queue, running_batch)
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
                scheduler.policy = SchedulePolicy(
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
                    self.assertFalse(scheduler.result_queue)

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

    def _run_normal_loop(self, scheduler, **topology):
        intervals = []
        with patch(
            "sglang.srt.disaggregation.prefill.time.sleep",
            side_effect=intervals.append,
        ):
            _run_loop(
                scheduler, enabled=False, disable_overlap_schedule=True, **topology
            )
        return intervals

    def test_normal_loop_retires_transfers_while_the_forward_runs(self):
        # The step used to block in the result processing and poll transfers
        # only after it; it now polls them until the forward ends.
        scheduler = _Scheduler(
            [_batch(1), None], {1: _result(_Event(ready_after_queries=3))}, {}
        )
        scheduler.disagg_prefill_transfer_queue = _sending(
            [FakeReq(rid="transferring")]
        )
        intervals = self._run_normal_loop(scheduler)

        steps = ("launch", "inflight", "process_result", "result")
        trace = [a[1] for a in scheduler.actions if a[0] == 0 and a[1] in steps]
        self.assertEqual(
            trace,
            ["launch", "inflight", "inflight", "process_result", "result", "inflight"],
        )
        event = scheduler.copy_events[1]
        self.assertEqual(event.queries, 3)
        self.assertEqual(event.blocking_synchronizations, 0)
        self.assertEqual(intervals, [PREFILL_TRANSFER_POLL_INTERVAL_S] * 2)
        self.assertEqual(scheduler.result_processes, {1: 1})

    def test_normal_loop_blocks_on_results_without_a_safe_transfer_wait(self):
        # Attention-CP peers sit outside the readiness reduce under attention DP.
        for inflight, topology in (
            ([], {}),
            (
                [FakeReq(rid="transferring")],
                {"tp_size": 4, "attn_dp_size": 2, "attn_cp_size": 2},
            ),
        ):
            with self.subTest(inflight=bool(inflight), topology=topology):
                scheduler = _Scheduler([_batch(1), None], {1: _result()}, {})
                scheduler.disagg_prefill_transfer_queue = _sending(inflight)
                intervals = self._run_normal_loop(scheduler, **topology)

                steps = ("launch", "inflight", "process_result", "result")
                trace = [a[1] for a in scheduler.actions if a[0] == 0 and a[1] in steps]
                self.assertEqual(
                    trace, ["launch", "process_result", "result", "inflight"]
                )
                event = scheduler.copy_events[1]
                self.assertEqual(event.queries, 0)
                self.assertEqual(event.blocking_synchronizations, 1)
                self.assertEqual(intervals, [])

    def test_normal_loop_stops_polling_once_the_transfer_queue_drains(self):
        class DrainingScheduler(_Scheduler):
            def process_disagg_prefill_transfer_queue(self):
                super().process_disagg_prefill_transfer_queue()
                if self.actions.count((0, "inflight", None)) == 2:
                    self.disagg_prefill_transfer_queue = _sending()

        scheduler = DrainingScheduler([_batch(1), None], {1: _result()}, {})
        scheduler.disagg_prefill_transfer_queue = _sending(
            [FakeReq(rid="transferring")]
        )
        intervals = self._run_normal_loop(scheduler)

        trace = [a for a in scheduler.actions if a[0] == 0]
        wait = trace[: trace.index((0, "process_result", 1))]
        self.assertEqual(wait.count((0, "inflight", None)), 2)
        event = scheduler.copy_events[1]
        self.assertEqual(event.queries, 2)
        self.assertEqual(event.blocking_synchronizations, 1)
        self.assertEqual(intervals, [PREFILL_TRANSFER_POLL_INTERVAL_S] * 2)

    def test_normal_loop_waits_on_the_result_copy_or_a_recorded_event(self):
        scheduler = _Scheduler([], {}, {})
        recorded = _Event()
        scheduler.device_module = SimpleNamespace(Event=lambda: recorded)
        copy = _Event()
        self.assertIs(scheduler._forward_done_event(_result(copy)), copy)
        # No copy to wait on: an event recorded after the forward's launch.
        bare = GenerationBatchResult(next_token_ids=torch.tensor([11]))
        self.assertIs(scheduler._forward_done_event(bare), recorded)
        self.assertEqual(recorded.records, 1)

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_normal_loop_ranks_poll_in_lockstep_and_release_after_success(self):
        self._run_ranks(_normal_loop_rank_worker, 2)

    def test_launch_polls_hook_every_strided_decoder_layer(self):
        stride = PREFILL_TRANSFER_POLL_LAYER_STRIDE
        layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(2 * stride + 1))
        causal_lm = SimpleNamespace(model=SimpleNamespace(layers=layers))
        polled = []
        polls = _LaunchTimeTransferPolls(poll=lambda: polled.append(True))
        polls.install(model=causal_lm)
        # Installed once per loop.
        polls.install(model=causal_lm)
        x = torch.zeros(1)
        with polls.launching(transfers_in_flight=True):
            for index, layer in enumerate(layers):
                layer(x)
                self.assertEqual(len(polled), (index + 1) // stride)
        polls.remove()
        self.assertFalse(any(layer._forward_pre_hooks for layer in layers))
        # A multimodal wrapper keeps the decoder stack under its language model,
        # Qwen3-Omni under its thinker; a model with no decoder stack gets no
        # polls, with a warning.
        wrapper = SimpleNamespace(language_model=causal_lm)
        self.assertIs(_decoder_layers(wrapper), layers)
        omni = type("Qwen3OmniMoeForConditionalGeneration", (), {})()
        omni.thinker = causal_lm
        self.assertIs(_decoder_layers(omni), layers)
        self.assertIsNone(_decoder_layers(torch.nn.Module()))
        bare = _LaunchTimeTransferPolls(poll=lambda: polled.append(True))
        with self.assertLogs("sglang.srt.disaggregation.prefill", "WARNING"):
            bare.install(model=torch.nn.Module())
        bare.remove()

    def test_normal_loop_polls_from_layers_only_while_launching_with_transfers(self):
        stride = PREFILL_TRANSFER_POLL_LAYER_STRIDE
        layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(2 * stride + 1))

        def run_layers():
            x = torch.zeros(1)
            for layer in layers:
                layer(x)

        class LaunchScheduler(_Scheduler):
            def run_batch(self, batch):
                run_layers()
                return super().run_batch(batch)

            def process_batch_result(self, batch, result):
                # A forward outside the launch does not poll.
                run_layers()
                super().process_batch_result(batch, result)

            def stream_transferred_outputs(self):
                self.actions.append((self.iteration, "launch_poll", None))
                return []

        for inflight in ([], [FakeReq(rid="transferring")]):
            with self.subTest(inflight=bool(inflight)):
                scheduler = LaunchScheduler(
                    [_batch(1), None], {1: _result(_Event(ready=True))}, {}
                )
                scheduler.tp_worker.model_runner.model = SimpleNamespace(
                    model=SimpleNamespace(layers=layers)
                )
                scheduler.disagg_prefill_transfer_queue = _sending(inflight)
                self._run_normal_loop(scheduler)

                polls = [a for a in scheduler.actions if a[1] == "launch_poll"]
                self.assertEqual(
                    polls, [(0, "launch_poll", None)] * (2 * len(inflight))
                )
                # The loop removes its hooks on exit (a PD role switch re-enters it).
                self.assertFalse(any(layer._forward_pre_hooks for layer in layers))

    def test_launch_poll_streams_concluded_transfers_and_retirement_skips_them(self):
        class TransferScheduler(_Scheduler):
            process_disagg_prefill_transfer_queue = SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue

        scheduler = TransferScheduler([], {}, {})
        allocator = ReqToMetadataIdxAllocator(4)
        scheduler.req_to_metadata_buffer_idx_allocator = allocator

        def stream_output(reqs, return_logprob, skip_req):
            # As the real streamer, fill a missing finished_len.
            for req in reqs:
                if req.finished_len is None:
                    req.finished_len = len(req.output_ids)

        scheduler.output_streamer = SimpleNamespace(
            stream_output=Mock(side_effect=stream_output)
        )
        scheduler.request_retirer = leaving_retirer()
        release = scheduler.request_retirer.release
        leave = release.side_effect
        lens_at_release = {}
        release.side_effect = lambda req, **kwargs: (
            lens_at_release.setdefault(req.rid, req.finished_len),
            leave(req),
        )
        reqs = {}
        polls = {
            "done": KVPoll.Success,
            "sending": KVPoll.Transferring,
            "logprob": KVPoll.Success,
        }
        for rid, state in polls.items():
            req = Req(rid, "", [1, 2, 3, 4], SamplingParams())
            req.metadata_buffer_index = allocator.alloc()
            req.pending_bootstrap = False
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            req.disagg_kv_sender = SimpleNamespace(
                poll=Mock(return_value=state), clear=Mock()
            )
            req.return_logprob = rid == "logprob"
            reqs[rid] = req
        scheduler.disagg_prefill_transfer_queue = _sending(list(reqs.values()))
        stream = scheduler.output_streamer.stream_output
        done = reqs["done"]
        # Its streamed time stats print the transfer metrics, so they are
        # observed before the stream and not again at the release.
        done.bootstrap_host = "10.0.0.1"
        done.disagg_kv_sender.get_transfer_metric = Mock(return_value=None)
        observe = Mock(
            side_effect=lambda metric: self.assertEqual(stream.call_count, 0)
        )
        done.time_stats.compute_and_observe_kv_transfer_metrics = observe
        with _single_rank_gloo_group(), published_topology():
            streamed = scheduler.stream_transferred_outputs()
            # Streamed during the launch, but nothing is released: the pages,
            # metadata buffer and queue slot stay until the forward is done.
            self.assertEqual(streamed, [done])
            stream.assert_called_once_with([done], False, None)
            self.assertTrue(done.finished())
            self.assertIsNone(done.finished_len)
            release.assert_not_called()
            self.assertEqual(len(scheduler.disagg_prefill_transfer_queue), 3)
            self.assertNotEqual(done.metadata_buffer_index, -1)
            # A second launch-time poll does not stream it again.
            self.assertEqual(scheduler.stream_transferred_outputs(), [])
            self.assertEqual(stream.call_count, 1)
            observe.assert_called_once_with(None)

            retired = scheduler.process_disagg_prefill_transfer_queue()
        observe.assert_called_once_with(None)
        # The queue's poll retires both concluded transfers and streams only
        # the one whose output was not sent yet.
        self.assertEqual({req.rid for req in retired}, {"done", "logprob"})
        self.assertEqual(stream.call_count, 2)
        self.assertEqual(stream.call_args.args[0], [reqs["logprob"]])
        # Both releases see finished_len as it was before any stream.
        self.assertEqual(lens_at_release, {"done": None, "logprob": None})
        self.assertEqual(done.metadata_buffer_index, -1)
        self.assertEqual(
            [req.rid for req in scheduler.disagg_prefill_transfer_queue], ["sending"]
        )

    def _run_ranks(self, worker, world_size, *args):
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = str(Path(directory) / "rendezvous")
            processes = [
                context.Process(target=worker, args=(rank, rendezvous, *args))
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

        def manager(*peer_layers):
            infos = {
                f"s{i}": SimpleNamespace(is_dummy=False, mooncake_session_id=f"s{i}")
                for i in range(len(peer_layers))
            }
            return SimpleNamespace(
                is_mla_backend=False,
                transfer_infos={7: infos},
                decode_kv_args_table={
                    f"s{i}": SimpleNamespace(
                        dst_kv_layer_ids=layers, dst_kv_ptrs=[0] * 2 * len(layers)
                    )
                    for i, layers in enumerate(peer_layers)
                },
            )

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
            peer = manager([])
            peer.decode_kv_args_table["s0"].dst_kv_ptrs = [0] * num_dst_ptrs
            return MooncakeKVManager.decode_pulls_last_pp_stage(peer, 7, range(6, 8))

        self.assertTrue(positional(2 * 8))
        self.assertFalse(positional(2 * 2))  # a PP-matched rank's layers
        self.assertFalse(positional(3 * 8))  # an extra pointer per layer
        self.assertFalse(positional(2 * 8 + 2))  # draft entries appended

    def test_gate_needs_the_flag_and_a_verified_layout(self):
        self.enterContext(
            published_topology(
                pp_size=2,
                disaggregation_transfer_backend="mooncake",
                disaggregation_decode_allocation_policy="early",
            )
        )

        def enabled(is_mla=False, state_types=(), tree_cache=None):
            stage = _PPEarlySendScheduler(is_last_rank=False)
            stage.tree_cache = (
                UnifiedRadixCache.__new__(UnifiedRadixCache)
                if tree_cache is None
                else tree_cache
            )
            stage.disagg_prefill_bootstrap_queue = SimpleNamespace(
                kv_manager=SimpleNamespace(
                    is_mla_backend=is_mla,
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
        # Layouts no token-exact check covered keep the result path.
        self.assertFalse(enabled(is_mla=True))
        for state_type in (StateType.SWA, StateType.DSA, StateType.MAMBA):
            with self.subTest(state_type=state_type):
                self.assertEqual(
                    enabled(state_types=[state_type]),
                    state_type in _PP_PD_EARLY_SEND_STATE_TYPES,
                )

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

    def test_sender_leaves_the_aux_index_out_only_when_told(self):
        for send_aux, aux_index in ((True, 9), (False, None)):
            with self.subTest(send_aux=send_aux):
                sender = object.__new__(CommonKVSender)
                sender.conclude_state = None
                sender.bootstrap_room = 7
                sender.aux_index = 9
                sender._transfer_start_time = None
                sender._next_send_wait_event = None
                sender.trace_ctx = Mock()
                sender._record_transfer_indices = Mock()
                sender._prepare_send_indices = Mock(
                    return_value=([1], slice(0, 1), True, False)
                )
                sender.kv_mgr = Mock()
                sender.kv_mgr.prepare_send_state_indices.side_effect = lambda s: s
                CommonKVSender.send(sender, [1], send_aux=send_aux)
                kwargs = sender.kv_mgr.add_transfer_request.call_args.kwargs
                self.assertEqual(kwargs["aux_index"], aux_index)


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


if __name__ == "__main__":
    unittest.main()
