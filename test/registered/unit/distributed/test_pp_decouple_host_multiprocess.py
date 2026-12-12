"""The decoupled PD prefill host loop (SGLANG_ENABLE_PP_PD_DECOUPLE_HOST) on real gloo
ranks (CPU).

One process per stage runs the real ``event_loop_pp_disagg_prefill`` with its real
sends, receives, votes and output ring; scheduling, the forward and result handling
are scripted, so every stage derives its batches from the request stream alone.
Each stage logs what it did in every iteration: the switch must change when a stage
does it, never what it does.
"""

import os
import pickle
import random
import tempfile
import time
import unittest
from collections import deque
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.disaggregation.utils import pp_sync_polls
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.io_struct import (
    AbortReq,
    CheckpointReqType,
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.profile_utils import _ProfilerTorch
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=110, suite="base-a-test-cpu")

ITERATIONS = 112
# Each stage's torch profiler starts here and stops a few iterations later, all of
# them with batches in flight: see `end_iteration` below.
PROFILE_AT = 50
GROUP_TIMEOUT = timedelta(seconds=60)
# A run takes well under a minute; a blocked stage fails at the group timeout.
RUN_DEADLINE = 240


class _Done(Exception):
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


def _requests():
    """Stage 0's input by iteration; every cross-stage message class is in it."""
    script = {
        # Three chunks, the last with a second request; then a ring-bound one.
        2: [("gen", "a", 3, "local"), ("gen", "b", 1, "local")],
        3: [("gen", "c", 2, "ring")],
        # A chunked request aborted part-way.
        6: [("gen", "d", 4, "local")],
        9: [AbortReq(rid="d")],
        # A pause held behind unprocessed micro-batches, with inputs after it.
        14: [("gen", "e", 2, "ring"), ("gen", "f", 2, "local")],
        15: [PauseGenerationReqInput(mode="in_place"), ("gen", "g", 1, "local")],
        24: [ContinueGenerationReqInput()],
        # Verdict requests on an idle pipeline: passed, refused by the last stage,
        # refused by the first.
        40: [ReleaseMemoryOccupationReqInput(rid="release-ok")],
        42: [ReleaseMemoryOccupationReqInput(rid="release-refused")],
        44: [ReleaseMemoryOccupationReqInput(rid="release-busy")],
        # A steady stream, so stages run several micro-batches apart.
        **{
            50 + i: [("gen", f"s{i}", 1 + i % 3, "ring" if i % 4 == 0 else "local")]
            for i in range(16)
        },
    }
    # Flush probes: on a busy pipeline (no probe sent) and on an idle one; a
    # checkpoint step while idle.
    return script, {4, 36, 46}, {38}


class _Model:
    """Scripted scheduling state, a function of the request stream alone."""

    def __init__(self):
        self.waiting = deque()
        self.in_flight = set()
        self.pending_aborts = []
        self.seq = 0

    def idle(self):
        return not self.waiting

    def apply_aborts(self):
        """The requests aborted with no chunk in flight; one with a launched chunk
        leaves once that chunk is processed."""
        for rid in self.pending_aborts:
            for req in self.waiting:
                if req["rid"] == rid:
                    req["aborted"] = True
        self.pending_aborts = []
        dropped = [
            req
            for req in self.waiting
            if req["aborted"] and req["rid"] not in self.in_flight
        ]
        for req in dropped:
            self.waiting.remove(req)
        return [req["rid"] for req in dropped]

    def next_batch(self):
        ready = [req for req in self.waiting if req["rid"] not in self.in_flight]
        if not ready:
            return None
        reqs = ready[:1]
        last = reqs[0]["done"] + 1 == reqs[0]["chunks"]
        if last and len(ready) > 1 and ready[1]["done"] + 1 == ready[1]["chunks"]:
            # Two last chunks of one kind share a batch.
            if ready[1]["kind"] == reqs[0]["kind"]:
                reqs = ready[:2]
        self.seq += 1
        self.in_flight.update(req["rid"] for req in reqs)
        return SimpleNamespace(
            seq=self.seq,
            model_reqs=reqs,
            reqs=[
                SimpleNamespace(
                    rid=req["rid"],
                    grammar=None,
                    return_sampling_mask=False,
                    bootstrap_host="decode",
                    external_cache_hit_length=0,
                    pp_external_boundary_frozen=False,
                )
                for req in reqs
            ],
            forward_mode=ForwardMode.EXTEND,
            prefix_lens=[16 * req["done"] for req in reqs],
            extend_lens=[16] * len(reqs),
            return_logprob=reqs[0]["kind"] == "ring",
            contains_last_prefill_chunk=last,
            pp_linker_load=False,
            chunked_req=None,
            spec_info=None,
            forward_iter=self.seq,
        )

    def finish(self, batch):
        finished = []
        for req in batch.model_reqs:
            self.in_flight.discard(req["rid"])
            req["done"] += 1
            if req["aborted"] or req["done"] == req["chunks"]:
                self.waiting.remove(req)
                finished.append((req["rid"], "aborted" if req["aborted"] else "done"))
        return finished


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


def _make_stage(
    rank,
    pp,
    tmp,
    *,
    digest,
    timeout=GROUP_TIMEOUT,
    stall=None,
    corrupt_layout_at=None,
    profile_at=PROFILE_AT,
):
    """A scheduler whose PD prefill loop runs for real on this rank's gloo groups."""
    world = _coordinator(rank, list(range(pp)), dist.group.WORLD)
    # The request relay rides the world group, tensor dicts and polls the PP group.
    # A new group does not take the world group's timeout: torch's is 30 minutes.
    pp_group = _coordinator(
        rank, list(range(pp)), dist.new_group(list(range(pp)), timeout=timeout)
    )
    own = [dist.new_group([r], timeout=timeout) for r in range(pp)][rank]
    get_parallel().override_permanently(world_group=world)

    script, flush_at, checkpoint_at = _requests()
    model = _Model()
    log = []
    jitter = random.Random(1000 + rank)
    sched = Scheduler.__new__(Scheduler)
    sched.round = -1

    def record(*event):
        log.append((sched.round, *event))

    sched.log = log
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
    sched.enable_hierarchical_cache = False
    sched.enable_lmcache = False
    sched.pause_state = PauseState()
    sched.disagg_prefill_transfer_queue = []
    sched.dp_attn_adapter = SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda b: b)
    sched.on_idle = lambda: None
    sched._pp_pd_early_send_enabled = lambda: False
    sched._pp_pd_local_result_enabled = lambda: True
    sched.request_receiver = SchedulerRequestReceiver(
        recv_from_tokenizer=None,
        recv_skipper=None,
        input_blocker=None,
        mm_receiver=None,
        model_config=None,
        max_recv_per_poll=-1,
        request_retirer=None,
        get_last_batch=lambda: None,
        rust_server_mode=False,
        get_pp_relay_receiver=lambda: sched._pp_relay_receiver,
    )

    init_pp_loop_state = sched.init_pp_loop_state

    def init_loop_state():
        init_pp_loop_state()
        sched.bootstrap_poll_window = PPSyncSendWindow(sched.pp_loop_size)
        if digest:
            # Stands in for the unified-memory allocator the stages compare.
            sched._pp_checked_allocator = SimpleNamespace(
                stage_counts=lambda: (sched.round, len(model.waiting), model.seq),
                stage_capacity=SimpleNamespace(take_digest=lambda c: repr(c).encode()),
            )

    sched.init_pp_loop_state = init_loop_state

    def begin_iteration():
        sched.round += 1
        if sched.round == ITERATIONS:
            raise _Done
        with open(os.path.join(tmp, f"round{rank}"), "w") as f:
            f.write(str(sched.round))
        if stall is not None:
            stall(sched)
        # Each stage is slow in its own stretch, so the lead between stages moves.
        slow = (sched.round // 12) % pp == rank
        time.sleep(jitter.uniform(0, 0.004 if slow else 0.0005))

    sched.increment_scheduler_iterations = begin_iteration

    def dispatch(req):
        if isinstance(req, tuple):
            _, rid, chunks, kind = req
            model.waiting.append(
                dict(rid=rid, chunks=chunks, kind=kind, done=0, aborted=False)
            )
        elif isinstance(req, AbortReq):
            model.pending_aborts.append(req.rid)
        elif isinstance(req, PauseGenerationReqInput):
            sched.pause_state.pause()
            record("paused")
        elif isinstance(req, ContinueGenerationReqInput):
            sched.pause_state.resume()
            record("resumed")
        elif isinstance(req, ReleaseMemoryOccupationReqInput):
            refused = (req.rid == "release-busy" and rank == 0) or (
                req.rid == "release-refused" and rank == pp - 1
            )
            sched._pp_pass_verdict(
                ReleaseMemoryOccupationReqOutput(
                    success=not refused, message=f"stage {rank}"
                ),
                req,
            )

    def ingest_requests(stop_at_pause=False):
        if rank == 0:
            received = list(script.get(sched.round, ()))
        else:
            received = sched.request_receiver._pull_raw_reqs()
        record("requests", repr(received))
        for req in sched.pause_state.take_inputs(received, stop_at_pause=stop_at_pause):
            dispatch(req)
        return received

    sched.ingest_requests = ingest_requests
    send_reqs = sched._pp_send_reqs_to_next_stage

    def send_reqs_to_next_stage(recv_reqs):
        record("relayed", repr(recv_reqs))
        return send_reqs(recv_reqs)

    sched._pp_send_reqs_to_next_stage = send_reqs_to_next_stage
    sched.send_control_output = lambda output, req: record(
        "verdict", req.rid, output.success, output.message
    )
    sched.flush_wrapper = SimpleNamespace(
        prepare_pp_probe=lambda vote: (
            sched.round in flush_at and bool(vote(float("inf"))[0])
        ),
        finish_pp_probe=lambda success: record("flush answered", success),
    )
    sched.is_fully_idle = lambda ignore_waiting=False: model.idle()
    sched.flush_cache = lambda pp_all_idle=False: record("flushed") or True

    def run_checkpoint_step(step, all_stages):
        record("checkpoint", step.name, all_stages(True), all_stages(True))

    sched.checkpoint_manager = SimpleNamespace(
        pp_step=lambda all_ranks: (
            CheckpointReqType.PREPARE if sched.round in checkpoint_at else None
        ),
        run_pp_step=run_checkpoint_step,
    )

    recv_pyobj = sched._pp_recv_pyobj_from_prev_stage

    def recv_pyobj_from_prev_stage(tag=0):
        data = recv_pyobj(tag)
        record("pyobj", tag, repr(data))
        return data

    sched._pp_recv_pyobj_from_prev_stage = recv_pyobj_from_prev_stage

    def sync_polls(window, tag, polls):
        return pp_sync_polls(
            polls if rank == 0 else None, pp_group, rank, pp, window, tag
        )

    def process_bootstrapped_queue():
        # Like the real queue: one poll sync per iteration it is not empty in.
        if model.waiting:
            polls = [(sched.round * 7 + i) % 5 for i in range(3)]
            window, tag = sched.bootstrap_poll_window, P2PTag.DISAGG_BOOTSTRAP_PP_SYNC
            record("bootstrap polls", sync_polls(window, tag, polls))

    def process_transfer_queue():
        if model.in_flight:
            window = sched.pp_transfer_poll_send_window
            polls = [sched.round, len(model.in_flight)]
            record(
                "release polls",
                sync_polls(window, P2PTag.DISAGG_TRANSFER_PP_SYNC, polls),
            )

    sched.process_bootstrapped_queue = process_bootstrapped_queue
    sched.process_disagg_prefill_transfer_queue = process_transfer_queue

    def process_pending_chunked_abort():
        dropped = model.apply_aborts()
        if dropped:
            record("dropped", dropped)

    sched.process_pending_chunked_abort = process_pending_chunked_abort
    sched.process_prefill_chunk = lambda last_batch, running_batch, hold_chunk: None
    sched._process_hicache_events = lambda: None
    sched._apply_war_barrier = lambda: record("war barrier")

    def get_new_batch_prefill(running_batch):
        batch = model.next_batch()
        if batch is not None and sched.round == corrupt_layout_at:
            batch.extend_lens[0] += 1
        return SimpleNamespace(batch_to_run=batch, running_batch=running_batch)

    sched.get_new_batch_prefill = get_new_batch_prefill

    def launch_batch(mb_id, batch, proxy, mb_metadata, last_rank_comm_queue):
        layout = sched._pp_check_batch_layout(batch, proxy)
        # The proxy carries its batch's launch number through every stage.
        seen = proxy.tensors["hidden_states"].tolist() if proxy is not None else None
        hidden = torch.tensor([batch.seq, rank + (seen[1] if seen else 0)])
        result = GenerationBatchResult(
            pp_hidden_states_proxy_tensors=PPProxyTensors({"hidden_states": hidden}),
            # Alternates the proxy send's forward fence.
            can_run_cuda_graph=batch.seq % 2 == 0,
        )
        sched._pp_attach_proxy_metadata(result, layout)
        record(
            "launch", batch.seq, [r.rid for r in batch.reqs], batch.prefix_lens, seen
        )
        event = _Event()
        mb_metadata[mb_id] = PPBatchMetadata(
            can_run_cuda_graph=result.can_run_cuda_graph,
            forward_done=event,
            pd_local_result=sched._pp_pd_local_result(batch),
        )
        if pp_group.is_last_rank:
            tokens = torch.tensor([batch.seq * 100 + i for i in range(len(batch.reqs))])
            last_rank_comm_queue.append(
                (event, PPProxyTensors({"next_token_ids": tokens}))
            )
        return result, event

    sched._pp_launch_batch = launch_batch
    sched._pp_prep_batch_result = lambda batch, metadata, outputs: (
        GenerationBatchResult(next_token_ids=outputs.tensors["next_token_ids"])
    )

    def process_batch_result(batch, result):
        tokens = None if result.skipped_output_comm else result.next_token_ids.tolist()
        record("result", batch.seq, tokens, model.finish(batch))

    sched._pp_process_batch_result = process_batch_result

    # Each stage starts a torch profiler and stops it at the end of its own
    # iteration, with the iteration's and the windows' sends un-waited and the
    # threads' receives posted. A gloo send in the trace would end its
    # RecordFunction after the stop, in freed memory.
    profiler = _ProfilerTorch(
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

    def end_iteration(phase, batch):
        if sched.round == profile_at:
            profiler.start()
        if sched.round == profile_at + 2 + 2 * rank:
            parked = sched._pp_host_send_window
            if parked is not None and not pp_group.is_last_rank:
                # Decoupled: every round the window holds has sends un-waited.
                assert all(parked._outstanding), parked._outstanding
            profiler.stop()
            events = profiler.torch_profiler.events()
            record("profiler stopped", sum(e.name == "gloo:send" for e in events))

    sched.invariant_checker = SimpleNamespace(run=end_iteration)
    return sched


def _drain(sched, pp):
    """End the run: flush every window and take the threads off their channels."""
    depth = sched.pp_loop_size
    fillers = []
    if sched._pp_dict_receiver is not None:
        # A thread stops only between receives: fill its look-ahead.
        for _ in range(depth):
            fillers += sched.pp_group.send_tensor_dict({"end": 1}, async_send=True)
            if not sched.pp_group.is_last_rank:
                fillers += sched._pp_send_pyobj_to_next_stage(["end"], async_send=True)
        for receiver in (sched._pp_dict_receiver, sched._pp_relay_receiver):
            if receiver is not None:
                _wait_until(lambda: receiver._queue.qsize() == depth)
                receiver.close()
                receiver._thread.join(timeout=30)
                assert not receiver._thread.is_alive()
    windows = [sched.bootstrap_poll_window, sched.pp_transfer_poll_send_window]
    if sched._pp_host_send_window is not None:
        windows.append(sched._pp_host_send_window)
    for window in windows:
        for _ in range(depth):
            window.begin_round()
    for work in (
        fillers
        + sched.send_req_work
        + sched._pp_capacity_send_work
        + sched.send_proxy_work
        + sched.send_output_work
    ):
        work.wait()


def _wait_until(predicate, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.001)


def _stage_worker(rank, tmp, pp, depth, modes, options):
    timeout = options.get("timeout", GROUP_TIMEOUT)
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(os.path.join(tmp, "store"), pp),
        rank=rank,
        world_size=pp,
        timeout=timeout,
    )
    stall = None
    if options.get("stall") and rank == 1:

        def stall(sched):
            # Hold this stage until the previous one stops making progress.
            if sched.round == options["stall"]:
                sched.log.append((sched.round, "lead", _stalled_lead(tmp, sched.round)))

    elif options.get("sleep") and rank == pp - 1:

        def stall(sched):
            # Alive but stuck, for much longer than the group's timeout.
            if sched.round == options["sleep"]:
                with open(os.path.join(tmp, "stuck"), "w") as f:
                    f.write(str(time.time()))
                time.sleep(5 * timeout.total_seconds())

    elif options.get("idle_nap") and rank == 0:
        first_round, last_round, nap = options["idle_nap"]

        def stall(sched):
            # Healthy, and slow while no request arrives.
            if first_round <= sched.round <= last_round:
                time.sleep(nap)

    for decouple in modes:
        with (
            published_topology(
                role="scheduler",
                ranks={"world_rank": rank},
                pp_size=pp,
                pp_async_batch_depth=depth,
            ),
            envs.SGLANG_ENABLE_PP_PD_DECOUPLE_HOST.override(decouple),
            envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.override(True),
            patch.object(
                scheduler_pp_mixin, "attn_cp_tp_broadcast_pyobj", lambda data: data
            ),
        ):
            sched = _make_stage(
                rank,
                pp,
                tmp,
                digest=options.get("digest", False),
                timeout=timeout,
                stall=stall,
                corrupt_layout_at=options.get("corrupt_layout_at", {}).get(rank),
                profile_at=options.get("profile_at", PROFILE_AT),
            )
            try:
                sched.event_loop_pp_disagg_prefill()
            except _Done:
                pass
            except Exception as exc:
                # The first failure ends the run: with a stuck stage, leave the
                # others the time to reach their own.
                with open(os.path.join(tmp, f"raised{rank}"), "w") as f:
                    f.write(f"{time.time()} {type(exc).__name__}: {exc}")
                if options.get("sleep"):
                    time.sleep(3)
                raise
            assert (sched._pp_dict_receiver is not None) == decouple
            assert (sched._pp_host_send_window is not None) == decouple
            assert (sched._pp_relay_receiver is not None) == (decouple and rank > 0)
            _drain(sched, pp)
            with open(os.path.join(tmp, f"log{rank}-{int(decouple)}"), "wb") as f:
                pickle.dump(sched.log, f)
            dist.barrier()
    dist.destroy_process_group()


def _stalled_lead(tmp, own_round):
    """How many iterations the first stage gets ahead of this one before it blocks."""

    def first_stage_round():
        with open(os.path.join(tmp, "round0")) as f:
            return int(f.read() or -1)

    seen, since = first_stage_round(), time.monotonic()
    while time.monotonic() - since < 2:
        time.sleep(0.01)
        now = first_stage_round()
        if now != seen:
            seen, since = now, time.monotonic()
    return seen - own_round


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        return None


def _spawn_stages(tmp, pp, depth, modes, options):
    """Run the stages to their end. One that fails raises here; ones still running
    at the deadline are killed and each stage's last iteration is reported."""
    context = mp.spawn(
        _stage_worker, args=(tmp, pp, depth, modes, options), nprocs=pp, join=False
    )
    deadline = time.monotonic() + RUN_DEADLINE
    while not context.join(timeout=1):
        if time.monotonic() > deadline:
            for process in context.processes:
                process.kill()
            rounds = [_read(os.path.join(tmp, f"round{rank}")) for rank in range(pp)]
            raise AssertionError(
                f"stages still running after {RUN_DEADLINE} s; the last iteration "
                f"each stage began: {rounds}"
            )


def _run_stages(pp, depth, modes=(False, True), **options):
    """Each stage's log, per mode: lockstep (False) first, then decoupled (True)."""
    with tempfile.TemporaryDirectory() as tmp:
        _spawn_stages(tmp, pp, depth, modes, options)
        logs = {}
        for decouple in modes:
            logs[decouple] = []
            for rank in range(pp):
                with open(os.path.join(tmp, f"log{rank}-{int(decouple)}"), "rb") as f:
                    logs[decouple].append(pickle.load(f))
        return logs


def _events(log, kind):
    return [event for event in log if event[1] == kind]


class TestDecoupledHostLoopOnGlooRanks(CustomTestCase):
    def _check_run(self, pp, depth, digest, **options):
        logs = _run_stages(pp, depth, digest=digest, **options)
        lockstep, decoupled = logs[False], logs[True]
        for rank in range(pp):
            # Same events in the same iterations and order, whatever the timing.
            self.assertEqual(decoupled[rank], lockstep[rank], f"stage {rank}")
        first = decoupled[0]
        for rank in range(1, pp):
            # A stage takes in what the previous one relayed in that iteration:
            # the first stage's input plus its flush and checkpoint probes.
            self.assertEqual(
                [e[::2] for e in _events(decoupled[rank], "requests")],
                [e[::2] for e in _events(decoupled[rank - 1], "relayed")],
            )
            for kind in ("bootstrap polls", "release polls"):
                self.assertEqual(_events(decoupled[rank], kind), _events(first, kind))
            for kind in ("launch", "result"):
                # (iteration, launch number): every stage runs and retires the
                # same batch in the same iteration.
                self.assertEqual(
                    [e[:3] for e in _events(decoupled[rank], kind)],
                    [e[:3] for e in _events(first, kind)],
                )
            for kind in (
                "paused",
                "resumed",
                "dropped",
                "flushed",
                "checkpoint",
                "war barrier",
            ):
                self.assertEqual(_events(decoupled[rank], kind), _events(first, kind))
        return decoupled

    def _check_script_ran(self, logs, pp, digest):
        first, last = logs[0], logs[-1]
        launches = _events(first, "launch")
        self.assertGreater(len(launches), 30)
        for rank, log in enumerate(logs):
            for _, _, seq, _, _, seen in _events(log, "launch"):
                # The proxy a stage ran with is its own batch's, through every stage.
                self.assertEqual(seen, [seq, sum(range(rank))] if rank else None)
            # The stop ran in an iteration that launched a batch, and the trace
            # holds none of the stage's gloo sends.
            stopped_at = PROFILE_AT + 2 + 2 * rank
            self.assertEqual(
                _events(log, "profiler stopped"), [(stopped_at, "profiler stopped", 0)]
            )
            self.assertIn(stopped_at, [e[0] for e in _events(log, "launch")])
        results = {e[2]: e for e in _events(last, "result")}
        ring = [e for e in _events(first, "result") if e[3] is not None]
        # Ring-bound results reach the first stage with the last stage's tokens;
        # the others stay on each stage.
        self.assertGreater(len(ring), 5)
        self.assertLess(len(ring), len(results))
        # The split is the script's: tokens come back for the ring-bound requests'
        # batches and for no other.
        ring_rids = {
            req[1]
            for reqs in _requests()[0].values()
            for req in reqs
            if isinstance(req, tuple) and req[3] == "ring"
        }
        self.assertEqual(
            {e[2] for e in ring},
            {e[2] for e in launches if ring_rids & set(e[3])},
        )
        for event in ring:
            self.assertEqual(event[3], results[event[2]][3])
            self.assertEqual(event[3][0], event[2] * 100)
        finished = dict(pair for e in _events(first, "result") for pair in e[4])
        finished.update(
            (rid, "aborted") for e in _events(first, "dropped") for rid in e[2]
        )
        self.assertEqual(finished["d"], "aborted")
        self.assertEqual({finished[rid] for rid in "abcefg"}, {"done"})
        # The pause waited for the launched micro-batches, and held "g" behind it.
        (paused,), (resumed,) = _events(first, "paused"), _events(first, "resumed")
        self.assertGreater(paused[0], 15)
        self.assertEqual(resumed[0], 24)
        g_launch = next(e for e in launches if "g" in e[3])
        self.assertGreaterEqual(g_launch[0], resumed[0])
        self.assertFalse([e for e in launches if paused[0] <= e[0] < resumed[0]])
        self.assertEqual(
            [e[2:] for e in _events(first, "verdict")],
            [
                ("release-ok", True, f"stage {pp - 1}"),
                ("release-refused", False, f"stage {pp - 1}"),
                ("release-busy", False, "stage 0"),
            ],
        )
        # The busy probe at iteration 4 is not sent; the idle ones flush everywhere.
        self.assertEqual([e[0] for e in _events(last, "flushed")], [36, 46])
        self.assertEqual(
            _events(first, "flush answered"),
            [(36, "flush answered", True), (46, "flush answered", True)],
        )
        self.assertEqual(
            _events(last, "checkpoint"), [(38, "checkpoint", "PREPARE", True, True)]
        )
        digests = [e for e in _events(last, "pyobj") if e[2] == 0]
        self.assertEqual(len(digests), ITERATIONS if digest else 0)

    def test_every_message_class_keeps_its_iteration_and_order(self):
        """Request relay, capacity digest, verdicts, flush and checkpoint votes,
        pause, chunked abort, PD polls, proxies and the output ring: each stage
        logs the same events with the switch on as off, for 2 to 4 stages."""
        for pp, depth, digest in ((2, 0, True), (3, 1, False), (4, 0, True)):
            with self.subTest(pp=pp, depth=depth, digest=digest):
                logs = self._check_run(pp, depth, digest)
                self._check_script_ran(logs, pp, digest)

    def test_a_full_send_window_blocks_and_loses_nothing(self):
        """With the second stage held, the first runs ahead by the request window
        plus the receive-ahead depth, then blocks; in lockstep it stays one
        iteration ahead. Every stage's log is the same either way."""
        # Held where the script is over: only the request relay flows.
        pp, depth, stall = 3, 0, 100
        logs = _run_stages(pp, depth, stall=stall)
        lockstep, decoupled = logs[False], logs[True]
        ((_, _, lockstep_lead),) = _events(lockstep[1], "lead")
        ((_, _, decoupled_lead),) = _events(decoupled[1], "lead")
        self.assertEqual(lockstep_lead, 1)
        # Its relay thread holds `loop_size` iterations, the window as many, and
        # the first stage blocks opening the iteration after those.
        loop_size = pp + depth
        self.assertEqual(decoupled_lead, 2 * loop_size + 1)
        for rank in range(pp):
            self.assertEqual(
                [e for e in decoupled[rank] if e[1] != "lead"],
                [e for e in lockstep[rank] if e[1] != "lead"],
            )

    def test_a_stage_that_schedules_another_batch_fails_the_layout_check(self):
        """No handshake aligns the stages any more: a stage whose batch differs
        from the first stage's must stop before it runs the proxy."""
        with self.assertRaises(mp.ProcessRaisedException) as ctx:
            _run_stages(3, 0, modes=(True,), corrupt_layout_at={1: 52})
        self.assertIn("PP batch layout mismatch", str(ctx.exception))

    def test_an_idle_pipeline_outlasts_the_group_timeout(self):
        """No batch is launched for more than twice the group's timeout while the
        first stage is slow. A pop is called only where a message is due, so no
        stage raises and each logs what it logs in lockstep."""
        # The first stage launches a batch at iteration 28 and the next at 50: 21
        # iterations of probes and verdict requests in between, 10.5 s with the naps.
        self._check_run(
            3, 0, False, timeout=timedelta(seconds=4), idle_nap=(26, 49, 0.5)
        )

    def test_a_stage_waiting_on_a_stuck_stage_fails_at_the_group_timeout(self):
        """The last stage is alive but stuck while a ring-bound batch is in
        flight. The first stage raises once it has waited the group's timeout for
        that batch's output from the thread, as its blocking receive does in
        lockstep."""
        timeout = timedelta(seconds=8)
        # On PP2 the first stage sits next to the stuck one, which stops taking its
        # proxies: only stuck at 55 is the ring output due before its sends block.
        for pp, depth, stuck_at in ((2, 0, 55), (3, 1, 59)):
            with self.subTest(pp=pp, depth=depth), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(mp.ProcessRaisedException):
                    _spawn_stages(
                        tmp, pp, depth, (True,), dict(timeout=timeout, sleep=stuck_at)
                    )
                raised = _read(os.path.join(tmp, "raised0"))
                self.assertIsNotNone(raised, "the first stage did not fail")
                raised_at, error = raised.split(" ", 1)
                self.assertIn("TimeoutError", error)
                self.assertIn("pp0-dict-recv", error)
                # After the group's timeout, long before the stuck stage moves.
                waited = float(raised_at) - float(_read(os.path.join(tmp, "stuck")))
                self.assertGreater(waited, timeout.total_seconds() - 1)
                self.assertLess(waited, 2.5 * timeout.total_seconds())


if __name__ == "__main__":
    unittest.main()
