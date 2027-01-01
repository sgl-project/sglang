from __future__ import annotations

import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from sglang.srt.utils.device import get_available_gpu_memory

GRAPH_MEMORY_USAGE_KEYS = (
    "prefill",
    "decode",
    "target_verify",
    "draft_prefill",
    "draft_decode",
    "draft_extend",
)


def empty_graph_memory_usage() -> dict[str, float]:
    return dict.fromkeys(GRAPH_MEMORY_USAGE_KEYS, 0.0)


def merge_graph_memory_usage(
    *usages: Mapping[str, float] | None,
) -> dict[str, float]:
    """Sum graph-capture memory by phase and keep a stable base schema."""
    merged = empty_graph_memory_usage()
    for usage in usages:
        if usage is None:
            continue
        for phase, value in usage.items():
            merged[phase] = merged.get(phase, 0.0) + value
    return merged


def merge_graph_time_usage(
    *usages: Mapping[str, float] | None,
) -> dict[str, float]:
    return merge_graph_memory_usage(*usages)


def empty_graph_time_usage() -> dict[str, float]:
    return empty_graph_memory_usage()


@dataclass(frozen=True, slots=True)
class GraphCaptureUsage:
    phase: str
    memory_gb: float = 0.0
    time_s: float = 0.0


@dataclass(slots=True)
class GraphCaptureMeasurement:
    before_mem_gb: float
    usage: GraphCaptureUsage
    after_mem_gb: float = 0.0


@contextmanager
def measure_graph_capture(
    phase: str,
    device: str,
    gpu_id: int,
) -> Iterator[GraphCaptureMeasurement]:
    tic = time.perf_counter()
    before_mem_gb = get_available_gpu_memory(device, gpu_id)
    measurement = GraphCaptureMeasurement(
        before_mem_gb=before_mem_gb,
        usage=GraphCaptureUsage(phase=phase),
    )
    yield measurement
    after_mem_gb = get_available_gpu_memory(device, gpu_id)
    measurement.after_mem_gb = after_mem_gb
    measurement.usage = GraphCaptureUsage(
        phase=phase,
        memory_gb=before_mem_gb - after_mem_gb,
        time_s=time.perf_counter() - tic,
    )


def _iter_unique_graph_usages(
    runners: Iterable[object],
) -> Iterator[GraphCaptureUsage]:
    seen: set[int] = set()
    for runner in runners:
        if runner is None or id(runner) in seen:
            continue
        seen.add(id(runner))
        usage = getattr(runner, "capture_usage", None)
        if isinstance(usage, GraphCaptureUsage):
            yield usage


def summarize_graph_memory_usage(runners: Iterable[object]) -> dict[str, float]:
    usage = empty_graph_memory_usage()
    for entry in _iter_unique_graph_usages(runners):
        usage[entry.phase] = usage.get(entry.phase, 0.0) + entry.memory_gb
    return usage


def summarize_graph_time_usage(runners: Iterable[object]) -> dict[str, float]:
    usage = empty_graph_time_usage()
    for entry in _iter_unique_graph_usages(runners):
        usage[entry.phase] = usage.get(entry.phase, 0.0) + entry.time_s
    return usage
