"""Model-runner timing carried by each native forward result."""

import math
import time
from dataclasses import dataclass

from sglang_simulator.simulation.manager import StateManager
from sglang_simulator.simulation.types import SimulationMode
from sglang_simulator.time_predictor import ScheduleBatch, ScheduleRequest


@dataclass
class ForwardTiming:
    batch: ScheduleBatch
    duration: float
    ready_at: float
    prediction_cost: float
    mode: SimulationMode
    load_duration: float
    visible_load: float
    native_event: object = None
    blocked_wall: float = 0.0
    blocked_load_wall: float = 0.0
    ignore_cpu_overhead: bool = False

    def record(self, *args, **kwargs):
        # An async D2H worker may still be recording the native copy event.
        if self.native_event is not None:
            self.native_event.record(*args, **kwargs)

    def synchronize(self):
        if self.native_event is not None:
            self.native_event.synchronize()
        if self.mode == SimulationMode.OFFLINE:
            now = _offline_time(self.ignore_cpu_overhead)
            StateManager.step_global_clock(max(self.ready_at - now, 0.0))
        else:
            now = time.monotonic()
            delay = self.ready_at - now
            if delay > 0:
                time.sleep(delay)
                self.blocked_wall += time.monotonic() - now
                self.blocked_load_wall += min(
                    self.visible_load, max(delay - self.duration, 0.0)
                )

    def query(self):
        now = (
            _offline_time(self.ignore_cpu_overhead)
            if self.mode == SimulationMode.OFFLINE
            else time.monotonic()
        )
        return now >= self.ready_at and (
            self.native_event is None or self.native_event.query()
        )


def _offline_time(ignore_cpu_overhead):
    if ignore_cpu_overhead:
        return StateManager.get_global_clock()
    last = StateManager.get_last_real_time_ts()
    elapsed = StateManager.elapsed_without_prediction(time.time()) if last else 0.0
    return StateManager.get_global_clock() + elapsed


class ForwardClock:
    def __init__(self, predictor, mode, *, ignore_cpu_overhead=False):
        self.predictor = predictor
        self.mode = mode
        self.ignore_cpu_overhead = ignore_cpu_overhead
        self.ready_at = 0.0

    def launch(self, batch):
        # A blocking prediction consumes part of this device deadline in real time.
        if self.mode == SimulationMode.BLOCKING:
            launch_time = time.monotonic()
        start = time.perf_counter()
        if batch.forward_mode.is_extend():
            lengths, prefixes = batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu
            if lengths is None or prefixes is None:
                lengths, prefixes = (
                    batch.extend_seq_lens.cpu(),
                    batch.extend_prefix_lens.cpu(),
                )
            reqs = [
                ScheduleRequest(int(n), int(prefix))
                for n, prefix in zip(lengths, prefixes, strict=True)
            ]
        elif batch.forward_mode.is_decode():
            lengths = batch.seq_lens_cpu
            if lengths is None:
                lengths = batch.seq_lens.cpu()
            reqs = [ScheduleRequest(1, int(n) - 1) for n in lengths]
        else:
            reqs = []
        features = ScheduleBatch(reqs)
        duration = float(self.predictor.predict_infer_time(features)) if reqs else 0.0
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"Predictor returned invalid latency for {features}")
        cost = time.perf_counter() - start
        StateManager.record_prediction_time(cost)
        if self.mode == SimulationMode.BLOCKING:
            now = launch_time
        else:
            now = _offline_time(self.ignore_cpu_overhead)
        # Transfers for this batch can run while an earlier forward is in flight.
        # Its compute waits for both that forward and its own inputs.
        load = StateManager.pop_hicache_l2_load_dur()
        load_ready_at = now + load
        visible_load_start = max(now, self.ready_at)
        self.ready_at = max(self.ready_at, load_ready_at) + duration
        return ForwardTiming(
            batch=features,
            duration=duration,
            ready_at=self.ready_at,
            prediction_cost=cost,
            ignore_cpu_overhead=self.ignore_cpu_overhead,
            mode=self.mode,
            load_duration=load,
            visible_load=max(load_ready_at - visible_load_start, 0.0),
        )
