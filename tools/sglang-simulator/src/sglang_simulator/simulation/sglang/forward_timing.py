"""Model-runner timing carried by each native forward result."""

import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
from sglang_simulator.simulation.manager import StateManager
from sglang_simulator.simulation.types import SimulationMode
from sglang_simulator.time_predictor.base import ScheduleBatch, ScheduleRequest

# Metadata key carried inside native PPProxyTensors / PP output tensor dicts.
# Non-tensor entries ride inside parallel_state.send_tensor_dict's metadata list
# with zero activation-tensor allocation.
SIM_PP_TIMING_KEY = "__sglang_sim_pp_timing__"


class ForwardTimingCoordinator:
    # Distributed implementations designate the worker that owns prediction cost.
    is_root: bool = True

    def shared_compute_start(self, local_start: float) -> float:
        return local_start

    def shared_step_deadlines(
        self, base_ready_at: float, ready_at: float
    ) -> tuple[float, float]:
        return base_ready_at, ready_at

    def gather_batches(self, batch: ScheduleBatch) -> tuple[ScheduleBatch, ...]:
        return (batch,)

    def share_duration(self, duration, error):
        if error is not None:
            raise error
        return duration


class AttentionDPTimingCoordinator(ForwardTimingCoordinator):
    def __init__(self, parallel):
        self.tp_group = parallel.tp_group
        self.is_representative = (
            parallel.attn_tp_rank == 0 and parallel.attn_cp_rank == 0
        )
        self.attn_dp_rank = parallel.attn_dp_rank

        # Resolve representatives once, using global process ranks from this TP
        # domain (which can start at a nonzero global rank).
        attn_dp_ranks_by_tp_rank = self.tp_group.all_gather_object(
            self.attn_dp_rank if self.is_representative else None
        )
        representatives = sorted(
            (attn_dp_rank, global_rank)
            for attn_dp_rank, global_rank in zip(
                attn_dp_ranks_by_tp_rank, self.tp_group.ranks, strict=True
            )
            if attn_dp_rank is not None
        )
        if [rank for rank, _ in representatives] != list(range(parallel.attn_dp_size)):
            raise ValueError(f"Invalid attention-DP representatives: {representatives}")
        self.root_global_rank = representatives[0][1]
        self.root_tp_rank = self.tp_group.ranks.index(self.root_global_rank)
        self.is_root = self.tp_group.rank_in_group == self.root_tp_rank
        self.attn_dp_size = len(representatives)
        self.representative_group = None
        if self.is_representative:
            self.representative_group = dist.new_group(
                ranks=[global_rank for _, global_rank in representatives],
                backend="gloo",
                use_local_synchronization=True,
            )

    def gather_batches(self, batch):
        gathered_batches = [None] * self.attn_dp_size if self.is_root else None
        if self.is_representative:
            dist.gather_object(
                (self.attn_dp_rank, batch),
                gathered_batches,
                dst=self.root_global_rank,
                group=self.representative_group,
            )
        if gathered_batches is None:
            return ()
        return tuple(batch for _, batch in sorted(gathered_batches))

    def share_duration(self, duration, error):
        message = f"{type(error).__name__}: {error}" if error is not None else None
        duration, message = self.tp_group.broadcast_object(
            (duration, message), src=self.root_tp_rank
        )
        if message is not None:
            raise ValueError(
                f"Attention-DP latency prediction failed: {message}"
            ) from error
        return duration

    def shared_compute_start(self, local_start: float) -> float:
        # BLOCKING deadlines use Unix time. Hosts are assumed to be NTP-synchronized.
        latest = torch.tensor(local_start, dtype=torch.float64, device="cpu")
        dist.all_reduce(latest, op=dist.ReduceOp.MAX, group=self.tp_group.cpu_group)
        return latest.item()

    def shared_step_deadlines(
        self, base_ready_at: float, ready_at: float
    ) -> tuple[float, float]:
        # BLOCKING deadlines use Unix time. Hosts are assumed to be NTP-synchronized.
        # Reduce both no-load and with-load completion times in one collective so
        # asymmetric L2 load-back across Attention-DP ranks never diverges and
        # cross-rank launch skew is not misattributed as visible load latency.
        deadlines = torch.tensor(
            [base_ready_at, ready_at], dtype=torch.float64, device="cpu"
        )
        dist.all_reduce(deadlines, op=dist.ReduceOp.MAX, group=self.tp_group.cpu_group)
        return deadlines[0].item(), deadlines[1].item()


@dataclass
class ForwardTiming:
    batch: ScheduleBatch
    duration: float
    ready_at: float
    prediction_cost: float
    mode: SimulationMode
    load_duration: float
    visible_load: float
    stage_durations: tuple[float, ...] = ()
    comm_duration: float = 0.0
    stage_predictor_metrics: tuple[dict, ...] = ()
    native_event: object = None
    blocked_wall: float = 0.0
    blocked_load_wall: float = 0.0
    ignore_cpu_overhead: bool = False
    synchronized: bool = False

    def record(self, *args, **kwargs):
        # An async D2H worker may still be recording the native copy event.
        if self.native_event is not None:
            self.native_event.record(*args, **kwargs)

    def synchronize(self):
        if self.native_event is not None:
            self.native_event.synchronize()
        if self.synchronized:
            return
        self.synchronized = True
        if self.mode == SimulationMode.OFFLINE:
            now = offline_time(self.ignore_cpu_overhead)
            StateManager.step_global_clock(max(self.ready_at - now, 0.0))
        else:
            delay = self.ready_at - time.time()
            if delay > 0:
                start = time.perf_counter()
                time.sleep(delay)
                self.blocked_wall += time.perf_counter() - start
                self.blocked_load_wall += min(
                    self.visible_load, max(delay - self.duration, 0.0)
                )

    def query(self):
        now = (
            offline_time(self.ignore_cpu_overhead)
            if self.mode == SimulationMode.OFFLINE
            else time.time()
        )
        return now >= self.ready_at and (
            self.native_event is None or self.native_event.query()
        )

    def to_pp_payload(self) -> dict:
        # BLOCKING deadlines already use Unix wall-clock time (matching
        # AttentionDPTimingCoordinator), so ready_at transfers directly across nodes.
        payload = {
            "reqs": self.batch.request_info(),
            "prefill": self.batch.prefill,
            "prefill_count": self.batch.prefill_count,
            "duration": self.duration,
            "ready_at": self.ready_at,
            "prediction_cost": self.prediction_cost,
            "load_duration": self.load_duration,
            "visible_load": self.visible_load,
            "stage_durations": list(self.stage_durations),
            "comm_duration": self.comm_duration,
        }
        if self.stage_predictor_metrics:
            payload["stage_predictor_metrics"] = [
                dict(m) for m in self.stage_predictor_metrics
            ]
        return payload

    @classmethod
    def from_pp_payload(cls, payload: dict, *, mode: SimulationMode) -> "ForwardTiming":
        reqs = [
            ScheduleRequest(int(ext), int(past))
            for ext, past in payload.get("reqs", ())
        ]
        return cls(
            batch=ScheduleBatch(
                reqs,
                prefill=payload.get("prefill"),
                prefill_count=payload.get("prefill_count"),
            ),
            duration=float(payload["duration"]),
            ready_at=float(payload["ready_at"]),
            prediction_cost=float(payload["prediction_cost"]),
            mode=mode,
            load_duration=float(payload["load_duration"]),
            visible_load=float(payload["visible_load"]),
            stage_durations=tuple(float(d) for d in payload.get("stage_durations", ())),
            comm_duration=float(payload.get("comm_duration", 0.0)),
            stage_predictor_metrics=tuple(
                dict(m) for m in payload.get("stage_predictor_metrics", ())
            ),
        )


def offline_time(ignore_cpu_overhead=False):
    if ignore_cpu_overhead:
        return StateManager.get_global_clock()
    last = StateManager.get_last_real_time_ts()
    elapsed = StateManager.elapsed_without_prediction(time.time()) if last else 0.0
    return StateManager.get_global_clock() + elapsed


def compute_pipelined_step_timing(
    now: float,
    prev_ready_at: float,
    upstream_ready_at: float,
    stage_duration: float,
    load_duration: float,
    load_layers: int,
    *,
    load_start: Optional[float] = None,
    backup_duration: float = 0.0,
    sync_deadlines_fn=None,
) -> tuple[float, float]:
    """Compute (ready_at, visible_load) for a forward with optional L2 load.

    When KV load-back transfers layer-by-layer (load_layers > 1), layer 0
    compute waits only for layer 0 H2D (plus any prior in-flight forward or
    upstream PP activations), and the final layer completes after both the
    compute chain and the final H2D layer plus one compute layer. Single-shot
    all-layer transfers or whole-transfer restores (load_layers <= 1) stay
    fully serialized before compute.

    ``load_start`` gives the earliest time H2D can begin (defaults to ``now``).
    When the H2D stream is fenced behind an in-flight forward (e.g. overlap
    scheduling with ``load_fence_stream = forward_stream``), passing
    ``load_start = max(now, prev_ready_at)`` defers H2D past the prior forward
    while still allowing overlap with this step's forward and any PP upstream
    activation wait.

    When ``sync_deadlines_fn`` is provided (e.g. Attention-DP in BLOCKING mode
    with a shared ``stage_duration``), both the no-load baseline and with-load
    completion time are reduced in a single unconditional collective call.
    """
    load = max(float(load_duration), 0.0)
    backup = max(float(backup_duration), 0.0)
    # Fenced write-back D2H reads prior-forward KV and must complete before
    # evicted device slots can be overwritten by H2D load-back or forward.
    backup_ready_at = (
        max(now, prev_ready_at) + backup if backup > 0 else prev_ready_at
    )
    effective_prev_ready_at = max(prev_ready_at, backup_ready_at)
    h2d_start = now if load_start is None else max(float(load_start), now)
    if backup > 0:
        h2d_start = max(h2d_start, backup_ready_at)
    base_ready_at = (
        max(now, effective_prev_ready_at, upstream_ready_at) + stage_duration
    )
    if load > 0 and load_layers > 1:
        first_layer_load = load / load_layers
        compute_start = max(
            effective_prev_ready_at, h2d_start + first_layer_load, upstream_ready_at
        )
        ready_at = max(
            compute_start + stage_duration,
            h2d_start + load + stage_duration / load_layers,
        )
    else:
        compute_start = max(
            effective_prev_ready_at, h2d_start + load, upstream_ready_at
        )
        ready_at = compute_start + stage_duration

    if sync_deadlines_fn is not None:
        base_ready_at, ready_at = sync_deadlines_fn(base_ready_at, ready_at)

    visible_load = max(ready_at - base_ready_at, 0.0)
    return ready_at, visible_load
