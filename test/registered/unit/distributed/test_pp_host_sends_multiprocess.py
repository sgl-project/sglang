"""PP host sends and the torch profiler stop, on real gloo ranks (CPU).

A gloo send started under the torch profiler opens a RecordFunction that ends in
wait(); waited after profiler.stop(), that write lands in freed host memory. PP
loops keep async CPU-group sends un-waited for rounds, and a stop cannot wait them
without the next stage's progress, so these sends open no RecordFunction.
"""

import os
import tempfile
import unittest
from collections import deque
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.disaggregation.utils import pp_sync_polls
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.profile_utils import _ProfilerTorch
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.process_group import point_to_point_pyobj
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

POLL_TAG = P2PTag.DISAGG_BOOTSTRAP_PP_SYNC


def _init(rank, world, tmp):
    # A stage blocked on a peer that never sends fails once this timeout passes.
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(os.path.join(tmp, "store"), world),
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=30),
    )
    return [dist.new_group([r], backend="gloo") for r in range(world)][rank]


def _coordinator(rank, ranks, cpu_group):
    group = object.__new__(GroupCoordinator)
    group.__dict__.update(
        rank=rank,
        rank_in_group=ranks.index(rank),
        ranks=ranks,
        world_size=len(ranks),
        cpu_group=cpu_group,
        device_group=cpu_group,
    )
    return group


def _profiler(rank, tmp, own):
    return _ProfilerTorch(
        with_stack=False,
        record_shapes=False,
        activities=["CPU"],
        output_dir=tmp,
        output_prefix=f"rank{rank}",
        output_suffix="",
        profile_id="t",
        cpu_group=own,
        first_rank_in_node=True,
    )


def _gloo_sends(profiler):
    return [e for e in profiler.torch_profiler.events() if e.name == "gloo:send"]


def _poll_relay_worker(rank, tmp):
    """Rank 0 profiles main's PD poll relay with 63 rounds of sends un-waited, and
    stops the profiler halfway; the relay then keeps going on both ranks."""
    with published_topology(role="scheduler", ranks={"world_rank": rank}, pp_size=2):
        own = _init(rank, 2, tmp)
        group = _coordinator(rank, [0, 1], dist.group.WORLD)
        profiler = _profiler(rank, tmp, own)
        window = PPSyncSendWindow(rounds=64)
        if rank == 0:
            profiler.start()
        for i in range(160):
            polls = [i % 5] * 16 if rank == 0 else None
            assert (
                pp_sync_polls(polls, group, rank, 2, window, POLL_TAG) == [i % 5] * 16
            )
            if i == 80 and rank == 0:
                # The control: a plain gloo send under the profiler is recorded.
                dist.isend(torch.zeros(1), 1, tag=1).wait()
                profiler.stop()
                # 81 rounds of relay sends ran under the profiler, 63 un-waited.
                assert len(_gloo_sends(profiler)) == 1, _gloo_sends(profiler)
            elif i == 80:
                dist.recv(torch.zeros(1), 0, tag=1)
        for _ in range(64):
            window.begin_round()
        dist.barrier()
        dist.destroy_process_group()


# The PD prefill loop: main's event_loop_pp_disagg_prefill on gloo ranks, with
# scheduling, the forward and the PD queues scripted alike on every stage.
LOOP_ITERATIONS = 40
PROFILE_START = 2
# Per pp_size: (pp_async_batch_depth, each stage's stop iteration, stop inside the
# iteration's launch, where the step predicate runs, or else at the iteration end).
LOOP_SCENARIOS = {
    2: ((0, (12, 15), False), (0, (9, 9), True), (1, (12, 15), False)),
    3: ((0, (10, 14, 12), False), (0, (13, 11, 9), True)),
}


class _LoopDone(Exception):
    pass


class _Event:
    def record(self, stream=None):
        pass

    def synchronize(self):
        pass

    def query(self):
        return True


class _Stream:
    def wait_stream(self, stream):
        pass

    def wait_event(self, event):
        pass


def _prefill_stage(rank, pp, tmp, own, stop_at, in_launch):
    """A scheduler whose real PD prefill loop runs on this rank's gloo groups. Every
    batch rides the output ring; the release polls run while a batch is in flight."""
    world = _coordinator(rank, list(range(pp)), dist.group.WORLD)
    pp_group = _coordinator(rank, list(range(pp)), dist.new_group(list(range(pp))))
    get_parallel().override_permanently(world_group=world)
    waiting, in_flight, stops, windows = deque(), set(), [], {}
    profiler = _profiler(rank, tmp, own)

    sched = Scheduler.__new__(Scheduler)
    sched.round = -1
    sched.launches = 0
    sched.world_group = world
    sched.pp_group = pp_group
    sched.tp_group = sched.attn_tp_group = _coordinator(rank, [rank], own)
    sched.token_to_kv_pool_allocator = None
    sched.spec_algorithm = SimpleNamespace(is_none=lambda: True)
    sched.device_module = SimpleNamespace(
        Event=_Event,
        Stream=_Stream,
        current_stream=_Stream,
        stream=lambda stream: nullcontext(),
    )
    sched.schedule_stream = sched.copy_stream = sched.forward_stream = _Stream()
    sched.copy_stream_ctx = sched.forward_stream_ctx = nullcontext()
    sched.forward_ct = 0
    sched.enable_staging = False
    sched.enable_unified_cache_external_linker = False
    sched.pause_state = PauseState()
    sched.disagg_prefill_transfer_queue = []
    sched.dp_attn_adapter = SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda b: b)
    sched.on_idle = lambda: None
    sched._pp_pd_early_send_enabled = lambda: False
    sched.flush_wrapper = SimpleNamespace(prepare_pp_probe=lambda vote: False)
    sched.checkpoint_manager = SimpleNamespace(pp_step=lambda all_ranks: None)
    sched.process_pending_chunked_abort = lambda: None
    sched.process_prefill_chunk = lambda last_batch, running_batch, hold_chunk: None
    sched._process_hicache_events = lambda: None
    sched._apply_war_barrier = lambda: None

    def stop_profiler():
        window = sched.pp_transfer_poll_send_window
        unwaited = sum(len(works) for works in window._outstanding)
        profiler.stop()
        stops.append((sched.round, unwaited, len(_gloo_sends(profiler))))

    init_pp_loop_state = sched.init_pp_loop_state

    def init_loop_state():
        init_pp_loop_state()
        windows["bootstrap"] = PPSyncSendWindow(sched.pp_loop_size)

    sched.init_pp_loop_state = init_loop_state

    def begin_iteration():
        sched.round += 1
        if sched.round == LOOP_ITERATIONS:
            raise _LoopDone
        if sched.round == PROFILE_START:
            profiler.start()

    sched.increment_scheduler_iterations = begin_iteration

    def ingest_requests(stop_at_pause=False):
        if rank == 0:
            r = sched.round
            received = [(f"r{r}", 1 + r % 3)] if 1 <= r <= 24 else []
        else:
            received = point_to_point_pyobj([], rank, world.cpu_group, rank - 1, rank)
        waiting.extend(dict(rid=rid, chunks=chunks, done=0) for rid, chunks in received)
        return received

    sched.ingest_requests = ingest_requests

    def process_bootstrapped_queue():
        if waiting:
            polls = [sched.round % 5] * 3 if rank == 0 else None
            tag = P2PTag.DISAGG_BOOTSTRAP_PP_SYNC
            pp_sync_polls(polls, pp_group, rank, pp, windows["bootstrap"], tag)

    def process_transfer_queue():
        if in_flight:
            window = sched.pp_transfer_poll_send_window
            polls = [sched.round, len(in_flight)] if rank == 0 else None
            tag = P2PTag.DISAGG_TRANSFER_PP_SYNC
            pp_sync_polls(polls, pp_group, rank, pp, window, tag)

    sched.process_bootstrapped_queue = process_bootstrapped_queue
    sched.process_disagg_prefill_transfer_queue = process_transfer_queue

    def get_new_batch_prefill(running_batch):
        ready = [req for req in waiting if req["rid"] not in in_flight]
        batch = None
        if ready:
            req = ready[0]
            sched.launches += 1
            in_flight.add(req["rid"])
            batch = SimpleNamespace(
                seq=sched.launches,
                model_req=req,
                reqs=[SimpleNamespace(rid=req["rid"], grammar=None)],
                forward_mode=ForwardMode.EXTEND,
                return_logprob=False,
                contains_last_prefill_chunk=req["done"] + 1 == req["chunks"],
                pp_linker_load=False,
                chunked_req=None,
                spec_info=None,
                forward_iter=sched.launches,
            )
        return SimpleNamespace(batch_to_run=batch, running_batch=running_batch)

    sched.get_new_batch_prefill = get_new_batch_prefill

    def launch_batch(mb_id, batch, proxy, mb_metadata, last_rank_comm_queue):
        if in_launch and sched.round == stop_at:
            stop_profiler()
        if proxy is not None:
            assert proxy.tensors["hidden_states"].tolist() == [batch.seq, rank - 1]
        hidden = torch.tensor([batch.seq, rank])
        result = GenerationBatchResult(
            pp_hidden_states_proxy_tensors=PPProxyTensors({"hidden_states": hidden}),
            can_run_cuda_graph=False,
        )
        event = _Event()
        mb_metadata[mb_id] = PPBatchMetadata(
            can_run_cuda_graph=False, forward_done=event
        )
        if pp_group.is_last_rank:
            tokens = torch.tensor([batch.seq * 100])
            last_rank_comm_queue.append(
                (event, PPProxyTensors({"next_token_ids": tokens}))
            )
        return result, event

    sched._pp_launch_batch = launch_batch
    sched._pp_prep_batch_result = lambda batch, metadata, outputs: (
        GenerationBatchResult(next_token_ids=outputs.tensors["next_token_ids"])
    )

    def process_batch_result(batch, result):
        # The last stage's token, through every stage of the ring.
        assert result.next_token_ids.tolist() == [batch.seq * 100]
        req = batch.model_req
        in_flight.discard(req["rid"])
        req["done"] += 1
        if req["done"] == req["chunks"]:
            waiting.remove(req)

    sched._pp_process_batch_result = process_batch_result
    sched.invariant_checker = SimpleNamespace(
        run=lambda phase, batch: (
            stop_profiler() if not in_launch and sched.round == stop_at else None
        )
    )

    try:
        sched.event_loop_pp_disagg_prefill()
    except _LoopDone:
        pass
    for window in (windows["bootstrap"], sched.pp_transfer_poll_send_window):
        for _ in range(sched.pp_loop_size):
            window.begin_round()
    for work in sched.send_req_work + sched.send_proxy_work + sched.send_output_work:
        work.wait()
    assert not waiting and sched.launches > 30
    return stops


def _prefill_loop_worker(rank, tmp, pp):
    own = _init(rank, pp, tmp)
    for depth, stop_at, in_launch in LOOP_SCENARIOS[pp]:
        with published_topology(
            role="scheduler",
            ranks={"world_rank": rank},
            pp_size=pp,
            pp_async_batch_depth=depth,
        ):
            stops = _prefill_stage(rank, pp, tmp, own, stop_at[rank], in_launch)
        ((at, unwaited, gloo_sends),) = stops
        assert at == stop_at[rank]
        # The stop ran with this stage's release polls to the next stage un-waited.
        assert unwaited > 0 or rank == pp - 1, unwaited
        assert gloo_sends == 0, gloo_sends
        dist.barrier()
    dist.destroy_process_group()


class TestProfilerStopOnGlooRanks(CustomTestCase):
    def test_poll_relay_sends_open_no_record_function(self):
        """Main's poll relay keeps pp_size + depth rounds of gloo sends un-waited.
        None of them may open a RecordFunction under the profiler, or its end lands
        after the stop; a plain gloo send under the same profiler is recorded."""
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_poll_relay_worker, args=(tmp,), nprocs=2, join=True)

    def test_pd_prefill_loop_stops_the_profiler_with_release_polls_in_flight(self):
        """A stage stops its profiler at its own iteration, with release polls to
        the next stage un-waited. The next stage receives those polls only after the
        output ring's message that this stage forwards in its next iteration, so the
        stop must not wait them: every stage completes the loop."""
        for pp in LOOP_SCENARIOS:
            with self.subTest(pp=pp), tempfile.TemporaryDirectory() as tmp:
                mp.spawn(_prefill_loop_worker, args=(tmp, pp), nprocs=pp, join=True)


if __name__ == "__main__":
    unittest.main()
