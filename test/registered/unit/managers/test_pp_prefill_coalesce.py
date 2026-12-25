"""A burst consumes one PP slot even when the next stage has yet to receive it."""

import sys
import threading
import unittest
from array import array
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE, HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import pp_sync_polls
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.parallel_state import P2PWork
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    CheckpointState,
    FlushCacheReqInput,
    PauseGenerationReqInput,
    ReleaseMemoryOccupationReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.prefill_delayer import PrefillDelayer
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.kv_release_gate import KVReleaseGate
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.pool_stats_observer import PoolStats
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.managers.scheduler_input_blocker import colocated_batch_gen_enabled
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata, SchedulerPPMixin
from sglang.srt.mem_cache import storage
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestOutcome, InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.pure_swa_radix_cache import PureSWARadixCache
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.registry import _RADIX_CACHE_REGISTRY
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


# Run a whole slot on each stage in turn; waiting for a later stage
# before returning to the loop would block this schedule.
class _Link:
    def __init__(self, rank, size, channels):
        self.rank, self.size, self.channels = rank, size, channels
        self.is_first_rank, self.is_last_rank = rank == 0, rank == size - 1
        self.cpu_group = None
        self.commands = []

    def send_object(self, obj, dst, async_send, tag):
        assert async_send and dst == self.rank + 1 < self.size
        if tag == P2PTag.PREFILL_COALESCE_PP_SYNC:
            self.commands.append(obj)
        self.channels[dst, tag].append(obj)
        return [self]

    def wait(self):
        raise AssertionError("waited for the next stage inside the slot")

    def recv_object(self, src, tag):
        assert src == self.rank - 1
        return self.channels[self.rank, tag].popleft()


def _input(rid, length):
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text=None,
        input_ids=range(length),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=None,
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )


def _noop(*args, **kwargs):
    pass


class _SlotDone(Exception):
    pass


class _Stage(SchedulerPPMixin, SchedulerDisaggregationPrefillMixin):
    """Exercise the real loop, request relay, delayer, planner entry and ring write."""

    get_new_batch_prefill = Scheduler.get_new_batch_prefill
    increment_scheduler_iterations = _process_hicache_events = _noop
    spec_algorithm = SpeculativeAlgorithm.NONE
    token_to_kv_pool_allocator = None
    device = "cpu"
    process_prefill_chunk = process_pending_chunked_abort = _apply_war_barrier = _noop
    process_disagg_prefill_transfer_queue = _noop
    signal_prefill_start_decode_readiness = _noop
    _pp_pd_early_send_enabled = _pp_pd_local_result_enabled = _noop
    enable_unified_cache_external_linker = enable_staging = False
    prefill_admission_no_token = False
    kv_release_gate = chunked_req = _pending_chunked_abort_req = None
    page_size = 16

    def __init__(self, link, frames, previous=0, done=False):
        self.pp_group = link
        self.frames = frames
        self.model_config = SimpleNamespace(hf_config=None)
        self.prefill_delayer = PrefillDelayer(4, None, chunk_tokens=100)
        self.previous = previous
        self.done = done
        self.outputs = []
        self.bootstrap_pending = True
        self.waiting_queue, self.disagg_prefill_transfer_queue = [], []
        self.pause_state = PauseState()
        self.weight_updater = SimpleNamespace(offload_tags=set())
        self.flush_wrapper = SimpleNamespace(_pending=None, prepare_pp_probe=_noop)
        self.checkpoint_manager = SimpleNamespace(
            state=CheckpointState.RUNNING, pp_step=_noop
        )
        self.dp_attn_adapter = SimpleNamespace(
            maybe_prepare_mlp_sync_batch=lambda batch: batch
        )
        self.tree_cache = RadixCache.create_simulated()
        self.pool_stats_observer = SimpleNamespace(
            get_pool_stats=lambda: PoolStats(25, 0.25, 75, 0)
        )
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            room_waiters=[],
            queue=[],
            pp_poll_send_window=PPSyncSendWindow(link.size),
            req_to_metadata_buffer_idx_allocator=SimpleNamespace(
                available_size=lambda: 10
            ),
        )
        self.invariant_checker = self

    def init_pp_loop_state(self):
        super().init_pp_loop_state()
        if previous := self.previous:
            self.mbs[-1] = SimpleNamespace(
                reqs=[self._request(_input("previous", previous))],
                forward_mode=ForwardMode.EXTEND,
                extend_num_tokens=previous,
            )
            self.launch_event = SimpleNamespace(query=lambda: self.done)
            if self.pp_group.is_first_rank:
                self.pp_outputs = SimpleNamespace(tensors={"prior": previous})

    def run(self, phase, batch):
        raise _SlotDone

    def get_num_allocatable_reqs(self, running):
        return 10

    def _pp_send_pyobj_to_next_stage(self, data, async_send, requests):
        return self.pp_group.send_object(
            data, self.pp_group.rank + 1, async_send, "requests"
        )

    def _request(self, req):
        return Req(req.rid, "", array("q", req.input_ids), SamplingParams())

    def ingest_requests(self, stop_at_pause):
        frame = (
            self.frames.popleft()
            if self.pp_group.is_first_rank
            else self.pp_group.recv_object(self.pp_group.rank - 1, "requests")
        )
        for req in self.pause_state.take_inputs(frame, stop_at_pause=stop_at_pause):
            self._dispatch(req)
        return frame

    def _dispatch(self, req):
        if isinstance(req, TokenizedGenerateReqInput):
            self.disagg_prefill_bootstrap_queue.queue.append(self._request(req))

    def process_bootstrapped_queue(self):
        queue = self.disagg_prefill_bootstrap_queue
        group = self.pp_group
        # Let a cold handshake stay pending through the first poll.
        ready = not (
            self.bootstrap_pending and queue.queue and queue.queue[0].rid == "cold"
        )
        self.bootstrap_pending = False
        rids, ready = pp_sync_polls(
            [[r.rid for r in queue.queue], ready] if group.is_first_rank else None,
            group,
            group.rank,
            group.size,
            queue.pp_poll_send_window,
            P2PTag.DISAGG_BOOTSTRAP_PP_SYNC,
        )
        assert rids == [r.rid for r in queue.queue]
        if ready:
            self.waiting_queue.extend(queue.queue)
            queue.queue.clear()

    def _get_new_batch_prefill_raw(self, prefill_delayer_single_pass, running_batch):
        assert prefill_delayer_single_pass is None, "second negotiation at admission"
        batch = SimpleNamespace(reqs=self.waiting_queue) if self.waiting_queue else None
        return batch, running_batch


class _SingleSlot(_Stage):
    _pp_recv_proxy_tensors = _pp_send_proxy_to_next_stage = _noop
    _pp_process_batch_result = _noop

    def _pp_coalesce_pending_tokens(self):
        before = [
            (
                vars(r).copy(),
                r.kv.cache_protected_len,
                dict(r.matched_window_host_hit_lengths),
            )
            for r in self.waiting_queue
        ]
        tokens = super()._pp_coalesce_pending_tokens()
        for r, (state, protected, windows) in zip(
            self.waiting_queue, before, strict=True
        ):
            assert vars(r) == state
            assert r.kv.cache_protected_len == protected
            assert r.matched_window_host_hit_lengths == windows
        return tokens

    def _pp_launch_batch(self, *args):
        return None, None

    def _pp_send_dict_to_next_stage(self, tensors, **kwargs):
        self.outputs.append((len(self.frames), tensors))
        return [self.pp_group]

    def _pp_send_recv_and_preprocess_output_tensors(
        self, first, next_mb, mbs, meta, queue, outputs
    ):
        sends = (
            []
            if self.pp_group.is_last_rank
            else self._pp_send_output_to_next_stage(first, mbs, queue, outputs)
        )
        return None, None, SimpleNamespace(synchronize=_noop), sends


class _Delivery:
    """An async send completes only once the destination receives it."""

    def __init__(self, value):
        self.value = value
        self.received = threading.Event()

    def wait(self):
        assert self.received.wait(timeout=5), "unmatched PP send"


class _RingLink(_Link):
    def send_object(self, obj, dst, async_send, tag):
        assert async_send and dst == (self.rank + 1) % self.size
        if tag == P2PTag.PREFILL_COALESCE_PP_SYNC:
            self.commands.append(obj)
        delivery = _Delivery(obj)
        self.channels[dst, tag].put(delivery)
        return [P2PWork(delivery, None)]

    def recv_object(self, src, tag):
        assert src == (self.rank - 1) % self.size
        delivery = self.channels[self.rank, tag].get(timeout=5)
        delivery.received.set()
        return delivery.value

    def send_tensor_dict(self, tensor_dict, all_gather_group, async_send):
        return self.send_object(
            dict(tensor_dict), (self.rank + 1) % self.size, async_send, "tensors"
        )

    def recv_tensor_dict(self, all_gather_group):
        return self.recv_object((self.rank - 1) % self.size, "tensors")


class _RingStage(_Stage):
    """Use the production proxy and output ring. Only the forward runs on fake streams."""

    attn_tp_group = schedule_stream = None
    copy_stream_ctx = nullcontext()
    copy_stream = SimpleNamespace(wait_stream=_noop, wait_event=_noop)
    tp_worker = SimpleNamespace(model_runner=SimpleNamespace(sampling_observer=None))
    future_map = SimpleNamespace(stash=_noop)
    on_idle = _noop
    extra_turns = 0

    def __init__(self, link, frames, count):
        super().__init__(link, frames)
        self.count, self.turn = count, 0
        self.retired = []
        self.device_module = SimpleNamespace(
            current_stream=lambda: self.copy_stream,
            Event=lambda: SimpleNamespace(record=_noop, synchronize=self._sync_result),
        )
        self.synced = 0

    def _sync_result(self):
        self.synced += 1

    def _get_new_batch_prefill_raw(self, *args, **kwargs):
        batch, running = super()._get_new_batch_prefill_raw(*args, **kwargs)
        if batch:
            self.waiting_queue = []
            batch.forward_mode = ForwardMode.EXTEND
            batch.extend_num_tokens = sum(len(r.origin_input_ids) for r in batch.reqs)
            batch.spec_algorithm = self.spec_algorithm
            batch.return_logprob = False
            batch.req_pool_indices = None
        return batch, running

    def _pp_launch_batch(self, mb_id, batch, proxy, metadata, queue):
        assert mb_id == self.turn % self.pp_loop_size
        ids = [int(r.rid) for r in batch.reqs]
        assert ids == [2 * self.turn, 2 * self.turn + 1]
        if not self.pp_group.is_first_rank:
            assert proxy.tensors["ids"].tolist() == ids
        event = SimpleNamespace(query=lambda: self.turn >= self.count)
        metadata[mb_id] = PPBatchMetadata(can_run_cuda_graph=False, forward_done=event)
        if self.pp_group.is_last_rank:
            queue.append((event, PPProxyTensors({"next_token_ids": torch.tensor(ids)})))
        return SimpleNamespace(
            can_run_cuda_graph=False,
            pp_hidden_states_proxy_tensors=PPProxyTensors({"ids": torch.tensor(ids)}),
        ), event

    def process_batch_result(self, batch, result):
        assert self.synced == len(self.retired) + 1
        assert self.turn == len(self.retired) + self.pp_loop_size - 1
        assert result.next_token_ids.tolist() == [int(r.rid) for r in batch.reqs]
        self.retired.append(result.next_token_ids.tolist())

    def run(self, phase, batch):
        assert (batch is not None) == (self.turn < self.count)
        self.turn += 1
        if self.turn == self.count + self.pp_loop_size + self.extra_turns:
            raise _SlotDone


class _ControlRingStage(_RingStage):
    """Receive a control frame just after the final batch leaves the ring."""

    extra_turns = 1
    _pp_microbatches_drained = Scheduler._pp_microbatches_drained
    is_fully_idle = Scheduler.is_fully_idle
    _tokenized_requests = staticmethod(Scheduler._tokenized_requests)
    _flush_linker_ingress_batch = _rust_control_ack = _noop
    request_receiver = SimpleNamespace(has_pending=lambda: False)
    disaggregation_mode = DisaggregationMode.PREFILL
    enable_hierarchical_cache = enable_lmcache = False
    uocr_runtime = attn_tp_cpu_group = attn_cp_cpu_group = None

    def __init__(self, link, frames, count):
        super().__init__(link, frames, count)
        self.return_health_check_ipcs = []
        self.weight_updater = SchedulerWeightUpdaterManager(
            tp_worker=self.tp_worker,
            draft_worker=None,
            memory_saver_adapter=SimpleNamespace(pause=_noop),
            flush_cache=_noop,
            is_fully_idle=self.is_fully_idle,
        )
        self.kv_release_gate = KVReleaseGate(
            offload_tags=self.weight_updater.offload_tags
        )
        queue = self.disagg_prefill_bootstrap_queue
        queue.scheduler = self
        queue.scheduler_stage_metrics = None
        queue.pp_size, queue.pp_rank = link.size, link.rank
        queue.admit_room_waiters = _noop
        queue.can_prefill_before_bootstrap = lambda req: False

    def request_lists(self):
        return {}

    def _dispatch(self, req):
        if self.turn < self.count:
            return super()._dispatch(req)
        self.handles = len(self.send_output_work)
        self.drained = self._pp_microbatches_drained()
        if isinstance(req, ReleaseMemoryOccupationReqInput):
            self.released = self.weight_updater.release_memory_occupation(req).success
        else:
            Scheduler._process_input_request(self, req)

    def _request_dispatcher(self, req):
        health = self._request(req)
        health.disagg_kv_sender = SimpleNamespace(
            poll_pp_consensus=lambda: KVPoll.Bootstrapping
        )
        self.disagg_prefill_bootstrap_queue.queue.append(health)

    def process_bootstrapped_queue(self):
        if self.turn < self.count:
            return super().process_bootstrapped_queue()
        # Empty queues skip the poll. Divergent dispatch strands a downstream receive.
        PrefillBootstrapQueue.move_bootstrapped(
            self.disagg_prefill_bootstrap_queue, self.waiting_queue
        )


class TestPPCoalesce(CustomTestCase):
    @contextmanager
    def _topology(self, size, enabled=True, **config):
        with (
            published_topology(
                pp_size=size,
                disaggregation_mode="prefill",
                disable_overlap_schedule=True,
                prefill_delayer_mode="coalesce",
                enable_prefill_delayer=enabled,
                **config,
            ),
            patch(
                "torch.distributed.all_gather_object",
                lambda votes, vote, group: votes.__setitem__(
                    slice(None), [vote] * size
                ),
            ),
            patch(
                "sglang.srt.managers.prefill_delayer.all_gather_single",
                lambda output, local, group: output.view(-1, local.numel()).copy_(
                    local
                ),
            ),
        ):
            yield

    def _slot(self, size, frames, *, previous=0, done=False, cache=None, **config):
        channels = defaultdict(deque)
        channels[0, "requests"].extend(frames)
        stages = []
        with self._topology(size, **config):
            for rank in range(size):
                with get_parallel().override(
                    pp_rank=rank, tp_group=SimpleNamespace(cpu_group=None)
                ):
                    link = _Link(rank, size, channels)
                    stage = _SingleSlot(
                        link, channels[rank, "requests"], previous, done
                    )
                    if cache is not None and rank == 0:
                        stage.tree_cache = cache
                    with self.assertRaises(_SlotDone):
                        stage.event_loop_pp_disagg_prefill()
                    stages.append(stage)
        self.assertFalse(any(queue for (rank, tag), queue in channels.items() if rank))
        return stages

    def test_ring_wraps_and_retires_every_output(self):
        """No slot may be skipped, overwritten, or retired ahead of its output."""
        for size in (2, 4):
            for depth in range(3):
                with (
                    self.subTest(size=size, depth=depth),
                    self._topology(size, pp_async_batch_depth=depth),
                ):
                    self._run_ring(size, depth)

    def test_retirement_agrees_on_health_and_release(self):
        """A stage-local output send must not change a shared ingress decision."""
        for size in (2, 3, 4):
            for depth in range(3):
                for enabled in (True, False):
                    with (
                        self.subTest(size=size, depth=depth, enabled=enabled),
                        self._topology(
                            size, enabled=enabled, pp_async_batch_depth=depth
                        ),
                    ):
                        self._check_retirement_controls(size, depth, enabled)

    def _check_retirement_controls(self, size, depth, enabled):
        health = _input(HEALTH_CHECK_RID_PREFIX + "_probe", 1)
        release = ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
        updater = "sglang.srt.managers.scheduler_components.weight_updater"
        with (
            patch(
                "sglang.srt.disaggregation.utils.all_reduce_attn_tp_cp",
                lambda values, *args: values,
            ),
            patch(f"{updater}.control_request_all_gather_object", lambda idle: [idle]),
            patch(f"{updater}.control_request_barrier", _noop),
            patch(
                "torch.get_device_module",
                return_value=SimpleNamespace(synchronize=_noop),
            ),
        ):
            for req in (health, release):
                stages = self._run_ring(size, depth, req, enabled)
                self.assertEqual(stages[0].handles, 1)
                self.assertEqual(stages[-1].handles, 0)
                for stage in stages:
                    self.assertTrue(stage.drained)
                    if req is health:
                        self.assertFalse(stage.return_health_check_ipcs)
                        queue = stage.disagg_prefill_bootstrap_queue.queue
                        self.assertEqual([r.rid for r in queue], [health.rid])
                    else:
                        self.assertTrue(stage.released)
                        self.assertTrue(stage.kv_release_gate.closed)
                        self.assertFalse(
                            list(stage.kv_release_gate.admit([_input("next", 1)]))
                        )

    def _run_ring(self, size, depth, control=None, enabled=True):
        count = 1 if control else 13
        width = size + depth
        tags = (
            "requests",
            "tensors",
            P2PTag.DISAGG_BOOTSTRAP_PP_SYNC,
            P2PTag.PREFILL_COALESCE_PP_SYNC,
        )
        channels = {(rank, tag): Queue() for rank in range(size) for tag in tags}
        if control:
            frames = deque([[_input("0", 50), _input("1", 50)]])
        else:
            frames = deque([_input(str(i), 50)] for i in range(2 * count))
        frames.extend([[] for _ in range(width)])
        if control:
            frames.append([control])

        local = threading.local()

        def run(stage):
            local.parallel = SimpleNamespace(
                pp_size=size,
                pp_rank=stage.pp_group.rank,
                pp_async_batch_depth=depth,
                attn_tp_rank=0,
                attn_cp_rank=0,
                attn_dp_enabled=False,
            )
            try:
                stage.event_loop_pp_disagg_prefill()
            except _SlotDone:
                return
            raise AssertionError("PP loop exited before drain")

        with (
            get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)),
            patch(
                "sglang.srt.managers.scheduler_pp_mixin.get_parallel",
                lambda: local.parallel,
            ),
            ThreadPoolExecutor(max_workers=size) as pool,
        ):
            cls = _ControlRingStage if control else _RingStage
            stages = [
                cls(_RingLink(i, size, channels), frames, count) for i in range(size)
            ]
            for stage in stages:
                stage.pp_group.world_size = size
                if not enabled:
                    stage.prefill_delayer = None
            list(pool.map(run, stages))

        self.assertFalse(frames)
        self.assertTrue(all(q.empty() for q in channels.values()))
        expected = [[i, i + 1] for i in range(0, count * 2, 2)]
        commands = [
            [i % width, tick, tick == 1] for i in range(count) for tick in range(2)
        ]
        for stage in stages:
            self.assertEqual(stage.retired, expected)
            self.assertFalse(any(stage.mbs))
            self.assertFalse(stage.last_rank_comm_queue)
            self.assertFalse(any(stage._pp_tensor_dict_inbox.values()))
            if not control and not stage.pp_group.is_last_rank:
                self.assertEqual(stage.pp_group.commands[: 2 * count], commands)
        return stages

    def test_burst_fills_one_slot_across_slow_stages(self):
        """More polls than ring slots must neither drain a send nor skip a stage."""
        frames = [[_input(str(i), 20)] for i in range(5)]
        for size in (2, 3):
            for stage in self._slot(size, frames, previous=96):
                self.assertEqual([r.rid for r in stage.mbs[0].reqs], list("01234"))
                if not stage.pp_group.is_last_rank:
                    self.assertEqual(
                        stage.pp_group.commands,
                        [[0, tick, tick == 4] for tick in range(5)],
                    )
                if stage.pp_group.is_first_rank:
                    self.assertEqual(stage.outputs, [(4, {"prior": 96})])
                    self.assertEqual(len(stage.send_output_work), 1)

    def test_one_page_short_or_completed_forward_cannot_hide_a_wait(self):
        for previous, done in ((84, False), (96, True)):
            for stage in self._slot(
                3, [[_input("a", 1)]], previous=previous, done=done
            ):
                self.assertEqual([r.rid for r in stage.mbs[0].reqs], ["a"])

    def test_shadow_can_receive_the_first_arrival_unless_kv_is_high(self):
        frames = [[], [_input("a", 100)]]
        for stage in self._slot(3, frames, previous=96, pp_async_batch_depth=1):
            self.assertEqual([r.rid for r in stage.mbs[0].reqs], ["a"])
        stages = self._slot(
            3, frames, previous=96, prefill_delayer_kv_high_watermark=0.25
        )
        self.assertEqual(len(stages[0].frames), 1)

    def test_control_ends_the_slot_before_the_next_frame(self):
        for control in (
            AbortReq(rid="other"),
            FlushCacheReqInput(),
            PauseGenerationReqInput(mode="retract"),
        ):
            stages = self._slot(
                2, [[_input("a", 1)], [control], [_input("b", 99)]], previous=96
            )
            self.assertEqual(len(stages[0].frames), 1)
            for stage in stages:
                if isinstance(control, PauseGenerationReqInput):
                    self.assertIsNone(stage.mbs[0])
                    self.assertTrue(stage.pause_state.holds_inputs())
                else:
                    self.assertEqual([r.rid for r in stage.mbs[0].reqs], ["a"])

    def test_hold_preserves_request_and_tree(self):
        """Reading a partial hit cannot split the node, touch its LRU, or update a request."""
        with self._topology(2):
            cache = RadixCache.create_simulated(page_size=16)
            cache.insert(InsertParams(key=RadixKey(array("q", range(128)))))
            root = cache.root_node
            (child,) = root.children.values()
            access = (root.last_access_time, child.last_access_time)
        frames = [[_input("warm", 96)], [], [_input("next", 90)]]
        frames[-1][0].input_ids = range(100, 190)
        for stage in self._slot(3, frames, cache=cache):
            self.assertEqual([r.rid for r in stage.mbs[0].reqs], ["warm", "next"])
        self.assertEqual(list(root.children.values()), [child])
        self.assertEqual((root.last_access_time, child.last_access_time), access)
        self.assertEqual(cache.protected_size(), 0)

    def test_estimate_matches_admission(self):
        """The raw prefix cap comes before page rounding, including logprob limits."""
        with (
            self._topology(2),
            get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)),
        ):
            stage = _SingleSlot(_Link(0, 2, {}), [])
            for length, limit, override, work in (
                (96, -1, False, 16),
                (96, 49, False, 48),
                (100, -1, True, 100),
            ):
                cache = stage.tree_cache = RadixCache.create_simulated(page_size=16)
                cache.insert(InsertParams(key=RadixKey(array("q", range(128)))))
                # Add a branch so a hit also has to traverse a complete node.
                cache.insert(
                    InsertParams(
                        key=RadixKey(array("q", [*range(32), *range(200, 232)]))
                    )
                )
                req = stage._request(_input("warm", length))
                req.return_logprob = limit >= 0
                req.logprob_start_len = limit
                if override:
                    req.positional_embed_overrides = object()
                stage.waiting_queue = [req]
                self.assertEqual(stage._pp_coalesce_pending_tokens(), work)
                req.init_next_round_input(cache)
                self.assertEqual(length - req.prefix_len, work)
            req.positional_embed_overrides = None
            req.input_embeds = [[1.0]] * length
            self.assertEqual(stage._pp_coalesce_pending_tokens(), length)

    def test_warm_unified_cache_releases_on_full_prompt(self):
        """A warm unified cache counts the full prompt until admission."""
        with self._topology(2):
            cache = UnifiedRadixCache(
                CacheInitParams(
                    False,
                    None,
                    SimpleNamespace(page_size=16, device="cpu"),
                    16,
                    tree_core_backend="python",
                    tree_slots=tree_slots_of((ComponentType.FULL,)),
                )
            )
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", range(96))), value=torch.arange(96)
                )
            )

        frames = [[_input("warm", 96)], [_input("next", 90)]]
        first = self._slot(2, frames, cache=cache)[0]
        self.assertEqual(first.pp_group.commands, [[0, 0, True]])
        self.assertEqual(first._pp_coalesce_pending_tokens(), 96)
        (req,) = first.mbs[0].reqs
        with self._topology(2):
            req.init_next_round_input(cache)
        self.assertEqual(req.prefix_len, 80)
        self.assertEqual(len(req.get_extend_ids()), 16)

    def test_hybrid_holds_do_not_enter_the_tree(self):
        """An unsupported cache cannot supply stale hits or execute cache actions."""
        with self._topology(2):
            params = CacheInitParams(
                False,
                SimpleNamespace(holds_state_slots=True, device="cpu"),
                SimpleNamespace(has_window_pool=True, page_size=1, device="cpu"),
                1,
                sliding_window_size=16,
                tree_core_backend="python",
                tree_slots=tree_slots_of(
                    (ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
                    window=16,
                    checkpoint_interval=16,
                ),
            )
            caches = [PureSWARadixCache(params), UnifiedRadixCache(params)]
        for cache in caches:
            with patch.object(
                cache, "match_prefix", side_effect=AssertionError("unexpected lookup")
            ):
                self._check_uncached_holds(cache)

    def _check_uncached_holds(self, cache):
        frames = [[_input("first", 48)], [], [], [_input("second", 48)]]
        stage = self._slot(2, frames, cache=cache)[0]
        self.assertEqual([r.rid for r in stage.mbs[0].reqs], ["first", "second"])
        # Ignore any stale ranking metadata on unsupported backends.
        stage.waiting_queue[0].num_matched_prefix_tokens = 32
        self.assertEqual(stage._pp_coalesce_pending_tokens(), 96)
        return stage.mbs[0].reqs

    def test_flexkv_tasks_belong_only_to_admission(self):
        """Repeated holds cannot orphan a lookup when a request is cancelled or admitted."""
        # Only the optional service and device streams are simulated.
        modules = {
            f"flexkv.{name}": MagicMock()
            for name in (
                "common.request",
                "common.storage",
                "integration.config",
                "kvmanager",
                "server.client",
                "transfer.layerwise",
                "transfer_manager",
            )
        }
        # The import registers a factory and binds storage.flexkv.
        with (
            patch.dict(_RADIX_CACHE_REGISTRY),
            patch.object(storage, "flexkv", None, create=True),
            patch.dict(sys.modules, modules),
        ):
            from sglang.srt.mem_cache.storage.flexkv import (
                flexkv_radix_cache as backend,
            )
            from sglang.srt.mem_cache.storage.flexkv.flexkv_connector import (
                FlexKVConnector,
            )

        tasks = set()

        def lookup(token_ids, token_mask):
            task = len(tasks) + 1
            tasks.add(task)
            return task, token_mask

        class Connector:
            enable_layerwise = False
            page_size = 16
            _sync_ctx = SimpleNamespace(is_sync_leader=True, needs_sync=False)
            kv_manager = SimpleNamespace(
                get_match=lookup, cancel=tasks.difference_update
            )
            _pending_lookups = {}
            _ongoing_prefetches = {}
            lookup_kv = FlexKVConnector.lookup_kv
            _as_numpy_mask = staticmethod(FlexKVConnector._as_numpy_mask)
            release_pending = FlexKVConnector.release_pending
            cancel_prefetch = FlexKVConnector.cancel_prefetch

        connector = Connector()
        allocator = SimpleNamespace(page_size=16, device="cpu", get_kvcache=_noop)
        with (
            self._topology(2),
            patch.object(backend, "FlexKVConnector", return_value=connector),
            patch.object(torch.cuda, "Stream"),
        ):
            cache = backend.FlexKVRadixCache(
                CacheInitParams(False, None, allocator, 16),
                model_config=None,
                server_args=None,
                tp_rank=0,
                tp_size=1,
                dp_rank=None,
                pp_rank=0,
                attn_cp_rank=0,
            )
            cancelled, admitted = self._check_uncached_holds(cache)
            self.assertFalse(tasks)
            self.assertFalse(cache._load_markers)
            cache.finish(cancelled.cache_request_handle, CacheRequestOutcome.ABORT)
            admitted.init_next_round_input(cache)
            self.assertEqual(tasks, {1})
            self.assertEqual(
                connector._pending_lookups, {admitted.cache_request_handle: 1}
            )
            cache.finish(admitted.cache_request_handle, CacheRequestOutcome.ABORT)
            self.assertFalse(tasks)
            self.assertFalse(cache._load_markers)
            self.assertFalse(connector._pending_lookups)

    def test_health_releases_without_a_world_barrier(self):
        """A late environment change cannot put the receiver behind a WORLD poll."""
        with (
            published_topology(
                pp_size=2, disaggregation_mode="prefill", enable_prefill_delayer=True
            ),
            envs.SGLANG_ENABLE_COLOCATED_BATCH_GEN.override(True),
        ):
            self.assertFalse(colocated_batch_gen_enabled())
        frames = [[_input(HEALTH_CHECK_RID_PREFIX + "_probe", 1)], [_input("b", 99)]]
        self.assertEqual(len(self._slot(2, frames)[0].frames), 1)

    def test_bootstrap_alone_can_fill_the_current_slot(self):
        for stage in self._slot(3, [[_input("cold", 100)], []]):
            self.assertEqual([r.rid for r in stage.mbs[0].reqs], ["cold"])

    def test_bootstrap_hold_counts_toward_ttft(self):
        """Completing a handshake cannot restart the slot's hold budget."""
        frames = [[_input("cold", 1)], [], [_input("late", 99)]]
        stages = self._slot(3, frames, prefill_delayer_ttft_ticks=1)
        self.assertEqual(len(stages[0].frames), 1)
        for stage in stages:
            self.assertEqual([r.rid for r in stage.mbs[0].reqs], ["cold"])

    def test_stall_and_ttft_release_without_an_empty_turn(self):
        for config in (
            dict(prefill_delayer_stall_ticks=2),
            dict(prefill_delayer_ttft_ticks=2),
        ):
            stages = self._slot(
                3, [[_input("a", 1)], [], [], [_input("b", 99)]], **config
            )
            self.assertEqual(len(stages[0].frames), 1)
            for stage in stages:
                self.assertEqual([r.rid for r in stage.mbs[0].reqs], ["a"])


if __name__ == "__main__":
    unittest.main()
