"""Route by unprocessed prefill work, reserving raw inputs until scheduler intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import msgspec

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    num_input_tokens,
    sock_send,
    tokenized_requests,
)
from sglang.srt.managers.load_snapshot import (
    IntakeCounter,
    LoadSnapshot,
    ZmqShmLoadSnapshotReader,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.mem_cache.common import prefill_load_tokens
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel
from sglang.srt.utils.log_utils import print_warning_once

if TYPE_CHECKING:
    from sglang.srt.managers.data_parallel_controller import DataParallelController
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler


class PrefillLoadSnapshot(LoadSnapshot):
    # Sequence, cumulative intake (requests, raw tokens), remaining (work, requests).
    # The frontend decodes LoadSnapshot and skips this field.
    prefill_lb: tuple[int, int, int, int, int] | None = None


def _validate_config() -> None:
    if envs.SGLANG_RUST_SERVER.get():
        raise ValueError("prefill_tokens cannot route SGLANG_RUST_SERVER requests")
    if get_exec().moe.elastic_ep_backend is not None:
        raise ValueError("prefill_tokens requires fixed ranks without elastic EP")
    if get_parallel().pp_size != 1:
        raise ValueError("prefill_tokens requires --pp-size 1")
    disagg = get_disagg()
    if disagg.disaggregation_mode == "decode" or disagg.enable_pd_role_switch:
        raise ValueError("prefill_tokens does not support PD decode or role switching")
    if envs.SGLANG_USE_MLX.get():
        raise ValueError("prefill_tokens does not support MLX scheduling")


def _count(counter: IntakeCounter, obj) -> None:
    for req in tokenized_requests(obj):
        if not is_health_check_generate_req(req):
            counter.add(num_input_tokens(req))


class PrefillTokensBudget:
    """One cumulative ledger per rank for the lifetime of a fixed DP group."""

    def __init__(self, controller: DataParallelController):
        self.controller = controller
        self.sent = [IntakeCounter() for _ in range(controller.launch_dp_size)]
        self.last_seq = [0] * controller.launch_dp_size
        self.reports = [(0, 0, 0, 0)] * controller.launch_dp_size
        self.cursor = 0

    def refresh(self) -> None:
        # Cumulative receipts make rereading the same snapshot safe during a burst.
        self.update_budget(self.controller.load_snapshot_reader.read_all())

    def update_budget(self, loads: list[LoadSnapshot]) -> None:
        for load in loads:
            rank = load.dp_rank
            report = getattr(load, "prefill_lb", None)
            if report is None or not 0 <= rank < len(self.sent):
                continue
            seq, reqs, tokens, work, live = report
            if seq <= self.last_seq[rank]:
                continue
            # Never reconsider an impossible receipt after a later send makes
            # its counts look plausible. Keep the last valid load in that case.
            self.last_seq[rank] = seq
            last_reqs, last_tokens, _, _ = self.reports[rank]
            sent = self.sent[rank]
            if not (
                last_reqs <= reqs <= sent.reqs
                and last_tokens <= tokens <= sent.tokens
                and (reqs != last_reqs or tokens == last_tokens)
                and (reqs != sent.reqs or tokens == sent.tokens)
                and work >= 0
                and live >= 0
            ):
                print_warning_once(
                    f"Ignoring inconsistent prefill_tokens report for DP rank {rank}"
                )
                continue
            self.reports[rank] = reqs, tokens, work, live

    def score(self, rank: int) -> tuple[int, int, int]:
        reqs, tokens, work, live = self.reports[rank]
        sent = self.sent[rank]
        return (
            work + max(0, sent.tokens - tokens),
            live + max(0, sent.reqs - reqs),
            (rank - self.cursor) % len(self.sent),
        )

    def dispatch(self, req) -> None:
        controller = self.controller
        if controller.maybe_external_dp_rank_routing(req):
            rank = req.routed_dp_rank
        else:
            candidates = controller._routable_workers()
            if not candidates:
                from sglang.srt.managers.data_parallel_controller import (
                    DPRoutingUnavailable,
                )

                raise DPRoutingUnavailable(
                    "No active DP workers are available for routing."
                )
            rank = min(candidates, key=self.score)
            sock_send(controller.workers[rank], req)
            self.cursor = (rank + 1) % len(self.sent)
        _count(self.sent[rank], req)


def bind_controller(controller: DataParallelController) -> None:
    _validate_config()
    # Preserve the extension through both halves of ZMQ -> SHM -> controller.
    reader = controller.load_snapshot_reader
    reader.decode_snapshot = msgspec.msgpack.Decoder(PrefillLoadSnapshot).decode
    if isinstance(reader, ZmqShmLoadSnapshotReader):
        reader._shm_reader.decode_snapshot = reader.decode_snapshot

    budget = PrefillTokensBudget(controller)
    controller.dp_budget = budget
    controller.dispatching = budget.dispatch
    controller.refresh_load_budget = budget.refresh
    controller.refresh_load_budget_on_dispatch = True
    # Use the health-aware batch handler for embedding envelopes too.
    controller.dispatch_batch_embedding = controller.dispatch_batch_generate


@dataclass(kw_only=True, slots=True, frozen=True)
class _PrefillRequestReceiver(SchedulerRequestReceiver):
    intake: IntakeCounter = field(default_factory=IntakeCounter)

    def _count_received(self, recv_reqs: list) -> None:
        # Keep the frontend's pinned-only counter and count all controller traffic
        # at the same raw boundary, before blockers, MM processing or rejection.
        super(_PrefillRequestReceiver, self)._count_received(recv_reqs)
        for obj in recv_reqs:
            _count(self.intake, obj)


def _step_tokens(batch: ScheduleBatch) -> int:
    # Decode converted to extend clears its stats. Mixed stats precede the merge.
    stats = batch.prefill_stats
    if stats is None or batch.forward_mode not in (
        ForwardMode.EXTEND,
        ForwardMode.MIXED,
    ):
        return 0
    return stats.log_input_tokens + stats.log_replay_tokens


def _outstanding(
    scheduler: Scheduler, load: LoadSnapshot, popped: ScheduleBatch | None
) -> tuple[int, int]:
    work = load.num_waiting_uncached_tokens
    chunk = scheduler.chunked_req
    if chunk is not None:
        # Replace the public chunk estimate with only its unallocated tail.
        held = max(chunk.prefix_len, chunk.kv.kv_allocated_len)
        work -= max(0, chunk.seqlen - chunk.prefix_len)
        work += max(0, chunk.seqlen - held)

    if popped is not None:
        work += _step_tokens(popped)
    work += sum(_step_tokens(step.batch) for step in scheduler.inflight_steps)

    lists = scheduler.request_lists()
    # Room waiters have not entered bootstrap yet. Match its cache estimate.
    for req in lists.get(ListKind.PD_ROOM_WAITERS, ()):
        get_span = scheduler.load_inquirer.get_waiting_storage_span
        span = get_span(req.cache_request_handle) if get_span else None
        matched = req.num_matched_prefix_tokens
        if span is not None or matched:
            work += prefill_load_tokens(req.seqlen, matched, span)
        else:
            work += int(req.seqlen * (1.0 - load.recent_cache_hit_rate))

    # Batches can share rows across launches. Each live request has one owner
    # even after a merge or filtering a request finishing in flight.
    live = sum(len(queue) for kind, queue in lists.items() if kind != ListKind.DEFERRED)
    return work, live


def bind_scheduler(scheduler: Scheduler) -> type[SchedulerRequestReceiver]:
    """Install feedback once on the scheduler's publishing I/O rank."""
    _validate_config()
    if scheduler.uocr_runtime is not None or scheduler.dllm_config is not None:
        raise ValueError("prefill_tokens does not support Unlimited-OCR or dLLM")
    writer = scheduler.load_snapshot_writer
    if writer is None:
        raise RuntimeError("prefill_tokens requires a working load snapshot writer")

    process = scheduler.process_batch_result
    write = writer.write
    popped = None
    seq = 0

    def process_batch_result(batch, result):
        # Both overlap loops pop the oldest step before publishing its snapshot.
        nonlocal popped
        popped = batch
        try:
            return process(batch, result)
        finally:
            popped = None

    def write_snapshot(load: LoadSnapshot) -> None:
        nonlocal seq
        seq += 1
        intake = scheduler.request_receiver.intake
        work, live = _outstanding(scheduler, load, popped)
        write(
            PrefillLoadSnapshot(
                *msgspec.structs.astuple(load),
                prefill_lb=(seq, intake.reqs, intake.tokens, work, live),
            )
        )

    scheduler.process_batch_result = process_batch_result
    writer.write = write_snapshot
    return _PrefillRequestReceiver
