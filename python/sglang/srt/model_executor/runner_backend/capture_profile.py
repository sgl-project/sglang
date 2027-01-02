"""Graph-capture scheduling and artifacts for the shared profiling session."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.observability.profiling_session import (
    MemoryProfile,
    ProfilingSession,
    TorchProfile,
    get_torch_profiler_activities,
    resolve_torch_activities,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CaptureProfileOptions:
    runner_name: str
    per_shape: bool
    get_trace_tag: Callable[[], Optional[str]]


@dataclass(frozen=True)
class GraphCaptureProfileConfig:
    supports_per_shape: bool = True
    export_trace: bool = True
    qualify_runner_name: bool = False
    snapshot: str | None = None
    snapshot_in_trace_dir: bool = False
    device_time_key: str | None = None
    cpu_time_key: str = "cpu_time_total"
    row_limit: int | None = 10


class GraphCaptureProfile(ProfilingSession):
    def __init__(self, options, platform):
        self.config = config = platform.get_graph_capture_profile_config()
        parallel = get_parallel()
        rank = parallel.tp_rank
        runner_name = options.runner_name
        if config.qualify_runner_name:
            # Replicas can share an output directory and have the same TP rank.
            runner_name += f"-DP-{parallel.dp_rank or 0}"
            if parallel.pp_size > 1:
                runner_name += f"-PP-{parallel.pp_rank}"
        trace_dir = Path(envs.SGLANG_TORCH_PROFILER_DIR.get()) / "graph_capture_profile"
        self.snapshot_path = None
        self.per_shape = options.per_shape and config.supports_per_shape

        def on_trace_ready(prof):
            tag = options.get_trace_tag()
            if tag is None:
                logger.warning(
                    "%s: capture trace flushed with no shape tag; skipping export",
                    runner_name,
                )
                return
            trace_path = trace_dir / f"{runner_name}_{tag}_rank{rank}.json.gz"
            platform.export_torch_profiler_trace(prof, str(trace_path))
            logger.info("Saved trace for %s to %s", tag, trace_path)

        kwargs = {"record_shapes": True}
        if self.per_shape:
            # The graph backend steps over two dummy runs and one capture.
            kwargs.update(
                schedule=torch.profiler.schedule(wait=2, warmup=0, active=1, repeat=0),
                with_stack=True,
                with_flops=True,
                profile_memory=True,
                on_trace_ready=on_trace_ready,
            )
        self.trace_path = (
            trace_dir / f"cuda_graph_capture-{runner_name}-TP-{rank}.json.gz"
            if config.export_trace and envs.SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE.get()
            else None
        )

        activities = resolve_torch_activities(
            get_torch_profiler_activities(platform), None
        )
        self.torch = TorchProfile(
            platform,
            activities,
            output_dir=str(trace_dir),
            graph_capture=True,
            **kwargs,
        )
        inners = [self.torch]
        if config.snapshot is not None:
            history = platform.memory_history()
            if history is not None:
                snapshot = config.snapshot.format(runner_name=runner_name, tp_rank=rank)
                self.snapshot_path = (
                    trace_dir / snapshot
                    if config.snapshot_in_trace_dir
                    else Path(snapshot)
                )
                inners.append(MemoryProfile(history, self.snapshot_path))
        super().__init__(inners)

    def step(self):
        if self.per_shape:
            self.torch.torch_profiler.step()

    def finish(self):
        config = self.config
        profiler = self.torch.torch_profiler
        if config.device_time_key is not None:
            averages = profiler.key_averages(group_by_input_shape=True)
            table_kwargs = {"row_limit": config.row_limit} if config.row_limit else {}
            device = config.device_time_key.removeprefix("self_").split("_", 1)[0]
            logger.info(
                "Sorted by %s Time:\n%s\n\nSorted by CPU Time:\n%s",
                device.upper(),
                averages.table(sort_by=config.device_time_key, **table_kwargs),
                averages.table(sort_by=config.cpu_time_key, **table_kwargs),
            )
        if self.snapshot_path is not None:
            logger.info("Memory usage is saved to %s", self.snapshot_path)
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            self.torch.platform.export_torch_profiler_trace(
                profiler, str(self.trace_path)
            )
            logger.info("Graph capture trace saved to %s", self.trace_path)


def create_capture_profile(options: CaptureProfileOptions) -> GraphCaptureProfile:
    from sglang.srt.platforms import current_platform

    return GraphCaptureProfile(options, current_platform)
