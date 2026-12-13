"""The scheduler's host and GPU-wait time per step over a window of a run, read from the
server's /metrics.

The server reports ``sglang:scheduler_stage_seconds_total{category="wait_gpu"}`` when it runs
with ``--enable-metrics`` and ``SGLANG_ENABLE_METRICS_GPU_WAIT``; every other category except
``idle`` is host work. Stage seconds reach /metrics about once a second and the decode pass
counter at every step, so the step time comes from the pass counter and the split from the
stage shares over the same window. (``scheduler_iterations_total`` also counts the loop's idle
turns, so it is no step count.)
"""

import threading
import time
from collections import defaultdict
from typing import Dict, FrozenSet, List, Optional, Tuple

import msgspec
import requests
from prometheus_client.parser import text_string_to_metric_families

from sglang.benchmark.stream_metrics import SteadyStateWindow
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_IDLE,
    SCHEDULER_STAGE_WAIT_GPU,
)

_STAGE_SECONDS = "sglang:scheduler_stage_seconds_total"
# Counts every forward pass, labelled by mode: decode_cuda_graph, decode_none, prefill_*.
_CUDA_GRAPH_PASSES = "sglang:cuda_graph_passes_total"
_PER_STAGE_LABELS = ("category", "forward_overlap")
_INTERVAL_S = 0.25

# One scheduler's counters are keyed by its labels (dp rank, tp rank, ...).
_SchedulerKey = FrozenSet[Tuple[str, str]]


class SchedulerStepTime(msgspec.Struct, frozen=True):
    host_ms: float
    gpu_wait_ms: float


class _Sample(msgspec.Struct, frozen=True):
    time: float
    decode_steps: Dict[_SchedulerKey, float]
    stage_seconds: Dict[_SchedulerKey, Dict[str, float]]


def _read_sample(session: requests.Session, url: str) -> Optional[_Sample]:
    response = session.get(url + "/metrics", timeout=2)
    if response.status_code != 200:
        return None
    now = time.perf_counter()
    # Parse only the two counters: the full exposition is large, and this runs next to
    # the threads timing the streamed chunks.
    text = "\n".join(
        line
        for line in response.text.splitlines()
        if line.startswith((_STAGE_SECONDS, _CUDA_GRAPH_PASSES))
    )
    decode_steps: Dict[_SchedulerKey, float] = defaultdict(float)
    stage_seconds: Dict[_SchedulerKey, Dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == _CUDA_GRAPH_PASSES:
                labels = {k: v for k, v in sample.labels.items() if k != "mode"}
                if sample.labels["mode"].startswith("decode"):
                    decode_steps[frozenset(labels.items())] += sample.value
            elif sample.name == _STAGE_SECONDS:
                labels = {
                    k: v for k, v in sample.labels.items() if k not in _PER_STAGE_LABELS
                }
                category = sample.labels["category"]
                stage_seconds[frozenset(labels.items())][category] += sample.value
    return _Sample(
        now, dict(decode_steps), {k: dict(v) for k, v in stage_seconds.items()}
    )


class SchedulerTimeSampler:
    """Reads /metrics every `_INTERVAL_S` from a background thread while in use, if the
    server reports GPU wait; otherwise reads it once. The `wait_gpu` series appears with
    the first wait the server records, so a run warmed up beforehand finds it."""

    def __init__(self, url: str, trust_env: bool = True):
        self.url = url
        self.trust_env = trust_env
        self.samples: List[_Sample] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "SchedulerTimeSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        with requests.Session() as session:
            session.trust_env = self.trust_env
            try:
                first = _read_sample(session, self.url)
            except requests.RequestException:
                return
            if first is None or not any(
                SCHEDULER_STAGE_WAIT_GPU in stages
                for stages in first.stage_seconds.values()
            ):
                return
            self.samples.append(first)
            while not self._stop.wait(_INTERVAL_S):
                try:
                    sample = _read_sample(session, self.url)
                except requests.RequestException:
                    continue  # A slow scrape under load: try again next tick.
                if sample is not None:
                    self.samples.append(sample)

    def step_time(
        self, window: Optional[SteadyStateWindow]
    ) -> Optional[SchedulerStepTime]:
        """Mean over the schedulers of their per-step split within `window`; None
        without a window, when fewer than two samples fall inside it, or when no GPU
        wait was recorded there."""
        if window is None:
            return None
        inside = [s for s in self.samples if window.start <= s.time <= window.end]
        if len(inside) < 2:
            return None
        first, last = inside[0], inside[-1]
        splits: List[Tuple[float, float]] = []
        for scheduler, stages in last.stage_seconds.items():
            before = first.stage_seconds.get(scheduler, {})
            delta = {k: v - before.get(k, 0.0) for k, v in stages.items()}
            wall = sum(delta.values())
            steps = last.decode_steps.get(scheduler, 0.0) - first.decode_steps.get(
                scheduler, 0.0
            )
            wait = delta.get(SCHEDULER_STAGE_WAIT_GPU, 0.0)
            if wall <= 0 or steps <= 0 or wait <= 0:
                continue
            step_ms = (last.time - first.time) / steps * 1e3
            host = wall - wait - delta.get(SCHEDULER_STAGE_IDLE, 0.0)
            splits.append((host / wall * step_ms, wait / wall * step_ms))
        if not splits:
            return None
        return SchedulerStepTime(
            host_ms=sum(h for h, _ in splits) / len(splits),
            gpu_wait_ms=sum(w for _, w in splits) / len(splits),
        )
