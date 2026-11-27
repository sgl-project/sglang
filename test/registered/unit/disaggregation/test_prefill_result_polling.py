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
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.prefill import (
    PREFILL_TRANSFER_POLL_INTERVAL_S,
    PREFILL_TRANSFER_POLL_LAYER_STRIDE,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import ReqToMetadataIdxAllocator
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
    ShutdownReq,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.schedule_batch import NextBatchPlan, Req, ScheduleBatch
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

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


class _StopLoop(Exception):
    pass


class _Event:
    def __init__(self, ready=False, recorded=True, ready_after_queries=None):
        self.ready = ready
        self.recorded = recorded
        # Finish the copy on the Nth query: a wait that takes no input never
        # reaches `ingest_requests`, where `ready_at` advances.
        self.ready_after_queries = ready_after_queries
        self.queries = 0
        self.synchronizations = 0
        self.blocking_synchronizations = 0
        self.records = 0

    def record(self):
        self.recorded = True
        self.records += 1

    def query(self):
        assert self.recorded, "Polled a copy before submission"
        self.queries += 1
        if self.ready_after_queries is not None:
            self.ready = self.ready or self.queries >= self.ready_after_queries
        return self.ready

    def synchronize(self):
        assert self.recorded, "Waited for a copy before submission"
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


def _result(event=None, delayed=False):
    result = GenerationBatchResult(
        next_token_ids=torch.tensor([11]),
        copy_done=event if event is not None else _Event(),
    )
    if delayed:
        result.delay_sample_func = lambda: result
    return result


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
    launch_batch_sample_if_needed = Scheduler.launch_batch_sample_if_needed
    _copy_result_to_cpu = Scheduler._copy_result_to_cpu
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
            disaggregation_mode=DisaggregationMode.NULL,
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
        self.enable_overlap = True
        self.enable_async_d2h_copy = False
        self.enable_overlap_mlx = False
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            move_bootstrapped=lambda dst: []
        )
        self.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req: batch
        )
        self.forward_stream_ctx = nullcontext()
        self.copy_stream_ctx = nullcontext()
        self.forward_stream = Mock(spec=["wait_stream"])
        self.copy_stream = Mock(spec=["wait_stream"])
        self.schedule_stream = object()
        self._relay_forward_payload = Mock()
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
        self.send_kv_chunk = Mock()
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
        result = self.results[batch.forward_iter]
        if result.delay_sample_func is not None:

            def sample():
                self.actions.append((self.iteration, "sample", batch.forward_iter))
                return result

            result.delay_sample_func = sample
        return result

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
        assert event.ready and event.recorded
        assert result.delay_sample_func is None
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


def _rank_consensus_worker(rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        scheduler = _Scheduler(
            [_batch(1), None, _batch(2)] + [None] * 6,
            {name: _result() for name in (1, 2)},
            {1: (2, 5)[rank], 2: (7, 6)[rank]},
        )
        scheduler.tp_cpu_group = dist.group.WORLD
        _run_loop(scheduler, tp_size=2, ranks={"world_rank": rank})
        finished = [a for a in scheduler.actions if a[1] == "result"]
        assert finished == [(5, "result", 1), (7, "result", 2)], finished
        assert max(scheduler.depths) == 2
        for event in scheduler.copy_events.values():
            assert event.synchronizations == 1
            assert event.blocking_synchronizations == 0

        for depth in (1, 2):
            for mode in ("in_place", "retract"):
                arrivals = [
                    _batch(1),
                    _batch(2) if depth == 2 else None,
                    None,
                    _batch(3),
                ]
                names = (1, 2, 3) if depth == 2 else (1, 3)
                scheduler = _Scheduler(
                    arrivals + [None] * 8,
                    {
                        name: _result(_Event(recorded=False), delayed=True)
                        for name in names
                    },
                    {
                        1: (3, 5)[rank],
                        3: (10, 9)[rank],
                        **({2: (8, 7)[rank]} if depth == 2 else {}),
                    },
                    pause_at=2,
                    resume_at=7,
                    pause_mode=mode,
                )
                scheduler.tp_cpu_group = dist.group.WORLD
                _run_loop(scheduler, tp_size=2, ranks={"world_rank": rank})
                assert (5, "result", 1) in scheduler.actions
                assert (6, "dispatch", "PauseGenerationReqInput") in scheduler.actions
                assert (6, "dispatch", "3") in scheduler.actions
                assert (7, "launch", 3) in scheduler.actions
                assert not set(range(2, 7)).intersection(scheduler.admission_attempts)
                assert all(
                    (step, "receive", None) in scheduler.actions for step in range(3, 7)
                )
                assert scheduler.result_processes == {name: 1 for name in names}
                assert [a[2] for a in scheduler.actions if a[1] == "result"] == list(
                    names
                )
                assert not scheduler.pause_state.holds_inputs()
                for name, event in scheduler.copy_events.items():
                    assert event.synchronizations == 1
                    assert event.blocking_synchronizations == int(
                        name == 2 and mode == "retract"
                    )
                    assert event.records == 1

        # Transfer polling adds a TP-wide collective to every waiting pass. The
        # ranks see their copies finish at different times, yet must leave each
        # wait on the same pass, or the next collective pairs with the wrong call.
        class PollingScheduler(_Scheduler):
            def process_disagg_prefill_transfer_queue(self):
                super().process_disagg_prefill_transfer_queue()
                tick = torch.tensor([self.iteration, self.polls])
                ticks = [torch.zeros_like(tick) for _ in range(2)]
                dist.all_gather(ticks, tick, group=self.tp_cpu_group)
                assert ticks[0].tolist() == ticks[1].tolist(), ticks
                self.polls += 1

        for continuous in (True, False):
            # The regular loop's wait takes no input, so its copies finish while
            # polled: after 2 queries on rank 0 and 4 on rank 1.
            queries = None if continuous else (2, 4)[rank]
            scheduler = PollingScheduler(
                [_batch(1), None, _batch(2)] + [None] * 6,
                {name: _result(_Event(ready_after_queries=queries)) for name in (1, 2)},
                {1: (2, 5)[rank], 2: (7, 6)[rank]},
            )
            scheduler.polls = 0
            scheduler.tp_cpu_group = dist.group.WORLD
            scheduler.disagg_prefill_transfer_queue = _sending(
                [FakeReq(rid="transferring")]
            )
            _run_loop(
                scheduler,
                enabled=continuous,
                tp_size=2,
                ranks={"world_rank": rank},
            )
            finished = [a for a in scheduler.actions if a[1] == "result"]
            assert [a[2] for a in finished] == [1, 2], finished
            if continuous:
                assert finished == [(5, "result", 1), (7, "result", 2)], finished
            assert scheduler.result_processes == {1: 1, 2: 1}
            for event in scheduler.copy_events.values():
                assert event.blocking_synchronizations == 0
            receives = sum(1 for a in scheduler.actions if a[1] == "receive")
            # Each pass polls once; only the regular loop's wait polls more.
            assert (scheduler.polls > receives) == (not continuous), scheduler.polls

        # An unsubmitted copy on either rank is a lifecycle error on every rank.
        with published_topology(tp_size=2, ranks={"world_rank": rank}):
            batch_result_completion_status = torch.empty(1, dtype=torch.int32)
            for missing_event in (True, False):
                result = _result()
                if rank == 0:
                    if missing_event:
                        result.copy_done = None
                    else:
                        result.delay_sample_func = lambda: None
                        result.copy_done.recorded = False
                scheduler.result_queue = deque([(_batch(99), result)])
                try:
                    scheduler.is_disagg_prefill_batch_result_ready(
                        result, batch_result_completion_status
                    )
                except RuntimeError as error:
                    assert "must be submitted" in str(error)
                else:
                    raise AssertionError("An unsubmitted copy was polled")
    finally:
        dist.destroy_process_group()


def _hicache_scheduler(scheduler, storage):
    scheduler.enable_hierarchical_cache = True
    scheduler.enable_hicache_storage = storage
    scheduler.tree_cache = Mock(spec=UnifiedRadixCache, buffer_pipeline=None)


def _attention_dp_worker(rank, rendezvous, attn_tp_size):
    world_size = 2 * attn_tp_size
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=20),
    )
    try:
        # Every rank creates both attention-TP groups, in the same order.
        shard_groups = [
            dist.new_group(list(range(start, start + attn_tp_size)))
            for start in (0, attn_tp_size)
        ]
        shard = rank // attn_tp_size
        topology = dict(
            tp_size=world_size,
            attn_dp_size=2,
            ranks={"world_rank": rank},
        )
        # Copies finish after the slowest rank of the shard: 3 queries vs 6.
        queries = {1: (3, 6), 2: (2, 3, 5, 6)}[attn_tp_size][rank]
        # First only shard 0 has a transfer to retire, so shard 1 blocks; then both
        # pump HiCache until all ranks in their shard finish the copy: 2 vs 5 passes.
        for hicache in (False, True):
            scheduler = _Scheduler(
                [_batch(1)] + [None] * 3,
                {1: _result(_Event(ready_after_queries=queries))},
                {},
            )
            scheduler.tp_cpu_group = dist.group.WORLD
            scheduler.dp_tp_cpu_group = shard_groups[shard]
            _hicache_scheduler(scheduler, storage=hicache)
            if not hicache and shard == 0:
                scheduler.disagg_prefill_transfer_queue = _sending(
                    [FakeReq(rid="transferring")]
                )
            with envs.SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING.override(
                hicache
            ):
                _run_loop(scheduler, enabled=False, **topology)
            blocked = scheduler.copy_events[1].blocking_synchronizations
            assert blocked == (shard == 1 and not hicache), blocked
            pumps = scheduler.actions.count((1, "hicache", False))
            assert pumps == ((2, 5)[shard] if hicache else 0), pumps
    finally:
        dist.destroy_process_group()


def _attention_cp_worker(rank, rendezvous, attn_dp_size):
    world_size = 2 * attn_dp_size
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=20),
    )
    try:
        # Each attention-DP shard is one attention-CP pair with attention TP 1.
        cp_groups = [dist.new_group([r, r + 1]) for r in range(0, world_size, 2)]
        rank_groups = [dist.new_group([r]) for r in range(world_size)]
        shard, cp_rank = divmod(rank, 2)

        class CpScheduler(_Scheduler):
            process_disagg_prefill_transfer_queue = SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue

        # The copy finishes after 2 queries on CP rank 0 and 4 on CP rank 1.
        first = _batch(1)
        first.reqs[0].pending_bootstrap = False
        first.reqs[0].disagg_kv_sender = SimpleNamespace(
            poll=lambda: KVPoll.Transferring
        )
        scheduler = CpScheduler(
            [first] + [None] * 3,
            {1: _result(_Event(ready_after_queries=(2, 4)[cp_rank]))},
            {},
        )
        scheduler.tp_cpu_group = dist.group.WORLD
        scheduler.attn_cp_cpu_group = cp_groups[shard]
        scheduler.attn_tp_cpu_group = rank_groups[rank]
        if attn_dp_size > 1:
            scheduler.dp_tp_cpu_group = rank_groups[rank]
        allocator = ReqToMetadataIdxAllocator(2)
        scheduler.req_to_metadata_buffer_idx_allocator = allocator
        scheduler.output_streamer = SimpleNamespace(stream_output=Mock())
        scheduler.request_retirer = leaving_retirer()
        released = []
        leave = scheduler.request_retirer.release.side_effect
        scheduler.request_retirer.release.side_effect = lambda req, **kwargs: (
            leave(req),
            released.append(scheduler.iteration),
        )
        # Only shard 0 has a transfer. CP rank 0 reports Success at once, CP rank 1
        # from its sixth poll: the step after the wait ends.
        poll = Mock(return_value=KVPoll.Success)
        if cp_rank == 1:
            poll.side_effect = [KVPoll.Transferring] * 5 + [KVPoll.Success] * 5
        if shard == 0:
            req = _batch(0).reqs[0]
            req.metadata_buffer_index = allocator.alloc()
            req.pending_bootstrap = False
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            req.disagg_kv_sender = SimpleNamespace(poll=poll, clear=Mock())
            scheduler.disagg_prefill_transfer_queue = _sending([req])
        topology = dict(
            tp_size=world_size,
            attn_cp_size=2,
            attn_dp_size=attn_dp_size,
            ranks={"world_rank": rank},
        )
        _run_loop(scheduler, enabled=False, **topology)

        # Shard 0's CP ranks poll through step 1's wait together until the slower
        # copy is done (4 queries), and release at the sixth poll, not before:
        # polls at steps 0, 1 (3 in the wait, 1 after the result) and 2.
        event = scheduler.copy_events[1]
        outcome = torch.tensor(
            [
                event.queries,
                event.blocking_synchronizations,
                poll.call_count,
                *(released or [-1]),
            ]
        )
        outcomes = [torch.zeros_like(outcome) for _ in range(2)]
        dist.all_gather(outcomes, outcome, group=cp_groups[shard])
        expected = [4, 0, 6, 2] if shard == 0 else [0, 1, 0, -1]
        assert [o.tolist() for o in outcomes] == [expected] * 2, outcomes
    finally:
        dist.destroy_process_group()


def _regular_loop_rank_worker(rank, rendezvous):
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
        scheduler.enable_overlap = False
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
            _run_loop(scheduler, enabled=False, tp_size=2, ranks={"world_rank": rank})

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
                        {
                            name: _result(
                                _Event(ready=True, recorded=False), delayed=True
                            )
                            for name in (1, 2, 3)
                        },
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

    def test_only_disabled_and_unsupported_modes_keep_blocking_results(self):
        for mode in (
            "disabled",
            "independent_dp",
            "attention_dp",
            "cp",
            "speculation",
            "embedding",
            "dllm",
        ):
            with self.subTest(mode=mode):
                scheduler = _Scheduler([_batch(1), None, None], {1: _result()}, {1: 2})
                topology = {}
                if mode == "independent_dp":
                    topology = {"dp_size": 2}
                elif mode == "attention_dp":
                    topology = {"attn_dp_size": 2, "tp_size": 2}
                elif mode == "cp":
                    topology = {"attn_cp_size": 2, "tp_size": 2}
                elif mode == "speculation":
                    scheduler.spec_algorithm = SpeculativeAlgorithm.EAGLE
                elif mode == "embedding":
                    scheduler.is_generation = False
                elif mode == "dllm":
                    scheduler.dllm_config = object()
                _run_loop(scheduler, enabled=mode != "disabled", **topology)
                blocking = mode != "independent_dp"
                self.assertIn((1 if blocking else 2, "result", 1), scheduler.actions)
                self.assertEqual(scheduler.copy_events[1].queries == 0, blocking)
                self.assertEqual(
                    scheduler.copy_events[1].blocking_synchronizations, int(blocking)
                )

    def test_transfers_are_polled_during_result_waits(self):
        scheduler = _Scheduler([_batch(1)] + [None] * 5, {1: _result()}, {1: 4})
        _run_loop(scheduler)

        polls = [i for i, action, _ in scheduler.actions if action == "inflight"]
        self.assertEqual(polls, [0, 1, 2, 3, 4, 5])
        self.assertEqual(scheduler.result_processes, {1: 1})

    def test_blocking_result_wait_polls_transfers_until_copy_finishes(self):
        class TransferScheduler(_Scheduler):
            def process_disagg_prefill_transfer_queue(self):
                super().process_disagg_prefill_transfer_queue()
                waits = [a for a in self.actions if a == (1, "inflight", None)]
                if len(waits) == 3:
                    self.copy_events[1].ready = True

        cases = (
            ([], 1, 0),
            ([FakeReq(rid="transferring")], 0, 3),
        )
        for inflight, blocking_syncs, wait_polls in cases:
            with self.subTest(inflight=inflight):
                scheduler = TransferScheduler(
                    [_batch(1)] + [None] * 3, {1: _result()}, {1: 4}
                )
                scheduler.disagg_prefill_transfer_queue = _sending(inflight)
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

    def test_transfer_wait_polling_runs_in_every_overlap_prefill_loop(self):
        # The wait's collectives stay within one attention-DP shard, attention-CP
        # peers included, so no topology or speculative algorithm blocks instead.
        # Attention CP needs real peers: see the Gloo test below.
        for mode in ("plain", "independent_dp", "attention_dp", "eagle", "dflash"):
            with self.subTest(mode=mode):
                scheduler = _Scheduler(
                    [_batch(1)] + [None] * 3,
                    {1: _result(_Event(ready_after_queries=3))},
                    {1: 4},
                )
                scheduler.disagg_prefill_transfer_queue = _sending(
                    [FakeReq(rid="transferring")]
                )
                topology = {}
                if mode == "independent_dp":
                    topology = {"dp_size": 2}
                elif mode == "attention_dp":
                    topology = {"attn_dp_size": 2, "tp_size": 2}
                elif mode == "eagle":
                    scheduler.spec_algorithm = SpeculativeAlgorithm.EAGLE
                elif mode == "dflash":
                    scheduler.spec_algorithm = SpeculativeAlgorithm.DFLASH
                with self.assertNoLogs("sglang.srt.disaggregation.prefill", "WARNING"):
                    _run_loop(scheduler, enabled=False, **topology)

                self.assertEqual(scheduler.copy_events[1].blocking_synchronizations, 0)
                # Two unfinished polls retire transfers before the result.
                self.assertEqual(scheduler.actions.count((1, "inflight", None)), 3)
                self.assertEqual(scheduler.result_processes, {1: 1})

    def test_result_wait_pumps_hicache_events_with_its_flag_and_l3_storage(self):
        # No transfer is in flight, so only a HiCache pump makes the wait poll.
        for flag, storage, pumps in (
            (False, True, 0),
            (True, False, 0),
            (True, True, 2),
        ):
            with self.subTest(flag=flag, storage=storage):
                scheduler = _Scheduler(
                    [_batch(1)] + [None] * 3,
                    {1: _result(_Event(ready_after_queries=3))},
                    {1: 4},
                )
                _hicache_scheduler(scheduler, storage)
                with envs.SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING.override(
                    flag
                ):
                    _run_loop(scheduler, enabled=False)

                event = scheduler.copy_events[1]
                self.assertEqual(event.blocking_synchronizations, int(not pumps))
                # Batch creation retries storage prefetches; the wait does not.
                self.assertEqual(scheduler.actions.count((1, "hicache", False)), pumps)

    def test_delayed_sample_is_submitted_after_predecessor_before_query(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                # Batch 1's transfer is in flight while batch 2's result is pending,
                # so that wait polls the copy even without input polling: the wait
                # takes no input, so the copy finishes on its second query.
                queries = None if enabled else 2
                scheduler = _Scheduler(
                    [_batch(1), _batch(2)] + [None] * 5,
                    {
                        1: _result(_Event(recorded=False), delayed=True),
                        2: _result(
                            _Event(recorded=False, ready_after_queries=queries),
                            delayed=True,
                        ),
                    },
                    {1: 4, 2: 5},
                )
                _run_loop(scheduler, enabled=enabled)
                first_done, second_done = (4, 5) if enabled else (1, 2)
                self.assertIn((0, "sample", 1), scheduler.actions)
                self.assertLess(
                    scheduler.actions.index((first_done, "result", 1)),
                    scheduler.actions.index((first_done, "sample", 2)),
                )
                self.assertIn((second_done, "result", 2), scheduler.actions)
                for name, result in scheduler.results.items():
                    event = scheduler.copy_events[name]
                    self.assertEqual(event.records, 1)
                    self.assertIsNone(result.delay_sample_func)
                    self.assertEqual(event.synchronizations, 1)
                    self.assertEqual(
                        event.blocking_synchronizations, int(not enabled and name == 1)
                    )

    def test_transfer_retirement_frees_metadata_once_at_the_first_successful_poll(self):
        # Batch 1's result is pending until iteration 5. The prior request's
        # transfer finishes at 3, during the wait, or at 5, with the result. It is
        # released exactly once at that first successful poll and never earlier,
        # and a failed admission still retries only after the result.
        for retired_at in (3, 5):
            with self.subTest(retired_at=retired_at):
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
                        if scheduler.iteration >= retired_at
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
                with _single_rank_gloo_group():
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

    def test_waiting_and_paused_tp1_passes_allow_worker_progress(self):
        scheduler = _Scheduler(
            [_batch(1)] + [None] * 9,
            {1: _result()},
            {1: 5},
            pause_at=3,
            resume_at=8,
        )
        parked_passes = []

        def park(interval_s):
            self.assertGreater(interval_s, 0)
            self.assertLessEqual(interval_s, 0.001)
            parked_passes.append(scheduler.iteration)

        with patch("sglang.srt.disaggregation.prefill.time.sleep", side_effect=park):
            _run_loop(scheduler)

        # Copy waits 1..4 and paused passes 6..7 must let workers reacquire the GIL.
        self.assertEqual(parked_passes, [1, 2, 3, 4, 6, 7])

    def test_dispatch_clears_polling_state_outside_prefill_overlap(self):
        scheduler = _Scheduler([], {}, {})
        for mode, pp_size, overlap, loop in (
            (DisaggregationMode.PREFILL, 2, True, "event_loop_pp_disagg_prefill"),
            (DisaggregationMode.PREFILL, 1, False, "event_loop_normal_disagg_prefill"),
            (DisaggregationMode.DECODE, 1, True, "event_loop_overlap_disagg_decode"),
        ):
            with self.subTest(mode=mode, pp_size=pp_size, overlap=overlap):
                scheduler.disaggregation_mode = mode
                scheduler.enable_overlap = overlap
                scheduler.enable_continuous_input_polling = True
                with (
                    published_topology(pp_size=pp_size),
                    patch.object(scheduler, loop, create=True) as run_loop,
                    patch.object(
                        scheduler, "_is_continuous_input_polling_enabled"
                    ) as check_support,
                ):
                    _dispatch_event_loop_once(scheduler)
                run_loop.assert_called_once_with()
                check_support.assert_not_called()
                self.assertFalse(scheduler.enable_continuous_input_polling)

    def test_coarse_war_barrier_follows_previous_result_processing(self):
        steps = ("launch", "process_result", "inflight", "barrier")
        for coarse, polling, ready_at, expected in (
            # A whole-forward barrier waits until the previous result is processed.
            (True, False, 1, ["launch", "process_result", "inflight", "barrier"]),
            (True, True, 1, ["launch", "process_result", "inflight", "barrier"]),
            # Polling for an unfinished result retires finished transfers, then
            # applies it before intake.
            (True, True, 2, ["launch", "inflight", "barrier"]),
            # A read-done barrier keeps its place right after the launch.
            (False, False, 1, ["launch", "barrier", "process_result", "inflight"]),
            (False, True, 2, ["launch", "barrier", "inflight"]),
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
                _run_loop(scheduler, enabled=polling)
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
                    scheduler.send_kv_chunk.call_args_list,
                    [
                        call(req, last_chunk=False, end_idx=4),
                        call(req, last_chunk=False, end_idx=8),
                        call(req, last_chunk=True),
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
                scheduler.send_kv_chunk.assert_called_once_with(
                    other.reqs[0], last_chunk=True
                )

    def _run_regular_loop(self, scheduler):
        scheduler.enable_overlap = False
        intervals = []
        with patch(
            "sglang.srt.disaggregation.prefill.time.sleep",
            side_effect=intervals.append,
        ):
            _run_loop(scheduler, enabled=False)
        return intervals

    def test_regular_loop_retires_transfers_while_the_forward_runs(self):
        # Without overlap the step used to block in the result processing and
        # poll transfers only after it; now it polls them until the forward ends.
        scheduler = _Scheduler(
            [_batch(1), None], {1: _result(_Event(ready_after_queries=3))}, {}
        )
        scheduler.disagg_prefill_transfer_queue = _sending(
            [FakeReq(rid="transferring")]
        )
        intervals = self._run_regular_loop(scheduler)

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

    def test_regular_loop_blocks_on_results_without_transfers_in_flight(self):
        scheduler = _Scheduler([_batch(1), None], {1: _result()}, {})
        intervals = self._run_regular_loop(scheduler)

        steps = ("launch", "inflight", "process_result", "result")
        trace = [a[1] for a in scheduler.actions if a[0] == 0 and a[1] in steps]
        self.assertEqual(trace, ["launch", "process_result", "result", "inflight"])
        event = scheduler.copy_events[1]
        self.assertEqual(event.queries, 0)
        self.assertEqual(event.blocking_synchronizations, 1)
        self.assertEqual(intervals, [])

    def test_regular_loop_stops_polling_once_the_transfer_queue_drains(self):
        class DrainingScheduler(_Scheduler):
            def process_disagg_prefill_transfer_queue(self):
                super().process_disagg_prefill_transfer_queue()
                if self.actions.count((0, "inflight", None)) == 2:
                    self.disagg_prefill_transfer_queue = _sending()

        scheduler = DrainingScheduler([_batch(1), None], {1: _result()}, {})
        scheduler.disagg_prefill_transfer_queue = _sending(
            [FakeReq(rid="transferring")]
        )
        intervals = self._run_regular_loop(scheduler)

        trace = [a for a in scheduler.actions if a[0] == 0]
        wait = trace[: trace.index((0, "process_result", 1))]
        self.assertEqual(wait.count((0, "inflight", None)), 2)
        event = scheduler.copy_events[1]
        self.assertEqual(event.queries, 2)
        self.assertEqual(event.blocking_synchronizations, 1)
        self.assertEqual(intervals, [PREFILL_TRANSFER_POLL_INTERVAL_S] * 2)

    def test_regular_loop_wait_event_follows_the_result_submission(self):
        scheduler = _Scheduler([], {}, {})
        recorded = _Event(recorded=False)
        scheduler.device_module = SimpleNamespace(Event=lambda: recorded)
        copy = _Event()
        self.assertIs(scheduler._forward_done_event(_result(copy)), copy)
        # Delayed sampling has not submitted the copy: nothing to wait on, so
        # the step keeps its blocking result processing.
        self.assertIsNone(scheduler._forward_done_event(_result(delayed=True)))
        # No copy to wait on: an event recorded after the forward's launch.
        bare = GenerationBatchResult(next_token_ids=torch.tensor([11]))
        self.assertIs(scheduler._forward_done_event(bare), recorded)
        self.assertEqual(recorded.records, 1)

        queue = _sending([FakeReq(rid="transferring")])
        scheduler.disagg_prefill_transfer_queue = queue
        status = torch.empty(1, dtype=torch.int32)
        with published_topology():
            scheduler.dp_tp_group = SimpleNamespace(world_size=1)
            scheduler._retire_transfers_during_forward(
                _result(delayed=True), status
            )
        self.assertEqual(scheduler.actions, [])

    def test_layer_polls_register_on_every_strided_decoder_layer(self):
        stride = PREFILL_TRANSFER_POLL_LAYER_STRIDE
        layers = torch.nn.ModuleList(torch.nn.Identity() for _ in range(2 * stride + 1))
        scheduler = _Scheduler([], {}, {})
        scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
        )
        scheduler.layer_transfer_polls_active = False
        self.assertEqual(scheduler._install_layer_transfer_polls(), 2)
        # Installed once per scheduler.
        self.assertEqual(scheduler._install_layer_transfer_polls(), 2)
        polled = []
        scheduler.stream_transferred_outputs = lambda: polled.append(True)
        x = torch.zeros(1)
        for layer in layers:
            layer(x)
        self.assertEqual(polled, [])
        scheduler.layer_transfer_polls_active = True
        for index, layer in enumerate(layers):
            layer(x)
            self.assertEqual(len(polled), (index + 1) // stride)
        # A multimodal wrapper keeps the decoder stack under its language model.
        wrapped = _Scheduler([], {}, {})
        wrapped.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model=SimpleNamespace(
                    language_model=SimpleNamespace(
                        model=SimpleNamespace(layers=torch.nn.ModuleList(
                            torch.nn.Identity() for _ in range(stride)
                        ))
                    )
                )
            )
        )
        self.assertEqual(wrapped._install_layer_transfer_polls(), 1)
        # A model without a decoder layer list gets no polls.
        bare = _Scheduler([], {}, {})
        bare.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(model=object()))
        self.assertEqual(bare._install_layer_transfer_polls(), 0)

    def test_regular_loop_activates_layer_polls_only_while_launching_with_transfers(self):
        class LaunchScheduler(_Scheduler):
            def run_batch(self, batch):
                self.actions.append((self.iteration, "polls_active", self.layer_transfer_polls_active))
                return super().run_batch(batch)

        for inflight in ([], [FakeReq(rid="transferring")]):
            with self.subTest(inflight=bool(inflight)):
                scheduler = LaunchScheduler(
                    [_batch(1), None], {1: _result(_Event(ready=True))}, {}
                )
                scheduler.disagg_prefill_transfer_queue = _sending(inflight)
                self._run_regular_loop(scheduler)
                self.assertIn((0, "polls_active", bool(inflight)), scheduler.actions)
                self.assertFalse(scheduler.layer_transfer_polls_active)

    def test_launch_poll_streams_concluded_transfers_and_retirement_skips_them(self):
        class TransferScheduler(_Scheduler):
            process_disagg_prefill_transfer_queue = SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue

        scheduler = TransferScheduler([], {}, {})
        allocator = ReqToMetadataIdxAllocator(4)
        scheduler.req_to_metadata_buffer_idx_allocator = allocator
        scheduler.output_streamer = SimpleNamespace(stream_output=Mock())
        scheduler.request_retirer = leaving_retirer()
        reqs = {}
        polls = {"done": KVPoll.Success, "sending": KVPoll.Transferring, "logprob": KVPoll.Success}
        for rid, state in polls.items():
            req = Req(rid, "", [1, 2, 3, 4], SamplingParams())
            req.metadata_buffer_index = allocator.alloc()
            req.pending_bootstrap = False
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
            req.disagg_kv_sender = SimpleNamespace(poll=Mock(return_value=state), clear=Mock())
            req.return_logprob = rid == "logprob"
            reqs[rid] = req
        scheduler.disagg_prefill_transfer_queue = _sending(list(reqs.values()))
        stream = scheduler.output_streamer.stream_output
        release = scheduler.request_retirer.release
        done = reqs["done"]
        len_before = done.finished_len
        with _single_rank_gloo_group(), published_topology():
            streamed = scheduler.stream_transferred_outputs()
            # Streamed during the launch, but nothing is released: the pages,
            # metadata buffer and queue slot stay until the forward is done.
            self.assertEqual(streamed, [done])
            stream.assert_called_once_with([done], False, None)
            self.assertTrue(done.finished())
            self.assertEqual(done.finished_len, len_before)
            release.assert_not_called()
            self.assertEqual(len(scheduler.disagg_prefill_transfer_queue), 3)
            self.assertNotEqual(done.metadata_buffer_index, -1)
            # A second launch-time poll does not stream it again.
            self.assertEqual(scheduler.stream_transferred_outputs(), [])
            self.assertEqual(stream.call_count, 1)

            retired = scheduler.process_disagg_prefill_transfer_queue()
        # The regular poll retires both concluded transfers and streams only the
        # one whose output was not sent yet.
        self.assertEqual({req.rid for req in retired}, {"done", "logprob"})
        self.assertEqual(stream.call_count, 2)
        self.assertEqual(stream.call_args.args[0], [reqs["logprob"]])
        self.assertEqual(
            sorted(c.args[0].rid for c in release.call_args_list), ["done", "logprob"]
        )
        self.assertEqual(done.metadata_buffer_index, -1)
        self.assertEqual([req.rid for req in scheduler.disagg_prefill_transfer_queue], ["sending"])

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_regular_loop_ranks_poll_in_lockstep_and_release_after_success(self):
        self._run_ranks(_regular_loop_rank_worker, 2)

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_ranks_agree_on_fifo_completion_and_copy_submission(self):
        self._run_ranks(_rank_consensus_worker, 2)

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_attention_dp_shards_leave_result_waits_independently(self):
        for attn_tp_size in (1, 2):
            with self.subTest(attn_tp_size=attn_tp_size):
                self._run_ranks(_attention_dp_worker, 2 * attn_tp_size, attn_tp_size)

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_attention_cp_peers_agree_on_transfer_waits_and_releases(self):
        # Attention CP without and with attention DP: under DP the CP peers sit
        # outside the readiness group, so readiness is also reduced across them.
        for attn_dp_size in (1, 2):
            with self.subTest(attn_dp_size=attn_dp_size):
                self._run_ranks(_attention_cp_worker, 2 * attn_dp_size, attn_dp_size)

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
    """Just enough Scheduler state for run_batch to reach the forward launch."""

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
        self.enable_staging = False
        self.enable_overlap = False
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=64)
        self.send_kv_chunk = Mock()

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
            )
            batch = SimpleNamespace(
                reqs=[req],
                add_inflight_step=Mock(),
                hicache_consumer_index=consumer_index,
                extend_num_tokens=32,
                forward_mode=SimpleNamespace(
                    is_prebuilt=lambda: False, is_extend=lambda: True
                ),
                chunked_req=None,
            )
            with self.subTest(consumer_index=consumer_index):
                with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
                    with self.assertRaises(_ForwardLaunched):
                        Scheduler.run_batch(scheduler, batch)
                if expect_send:
                    scheduler.send_kv_chunk.assert_called_once_with(
                        req, last_chunk=False, end_idx=128
                    )
                else:
                    scheduler.send_kv_chunk.assert_not_called()


if __name__ == "__main__":
    unittest.main()
