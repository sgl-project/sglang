from __future__ import annotations

import time
from collections.abc import Hashable, Iterator, Mapping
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


class GraphUsageLedger:
    __slots__ = ("_entries",)

    def __init__(self) -> None:
        self._entries: dict[Hashable, GraphCaptureUsage] = {}

    def record(self, slot: Hashable, usage: GraphCaptureUsage) -> None:
        self._entries[slot] = usage

    def clear(self, slot: Hashable) -> None:
        self._entries.pop(slot, None)

    def memory_usage(self) -> dict[str, float]:
        usage = empty_graph_memory_usage()
        for entry in self._entries.values():
            usage[entry.phase] = usage.get(entry.phase, 0.0) + entry.memory_gb
        return usage

    def time_usage(self) -> dict[str, float]:
        usage = empty_graph_time_usage()
        for entry in self._entries.values():
            usage[entry.phase] = usage.get(entry.phase, 0.0) + entry.time_s
        return usage
