# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo
import dataclasses
import json
import logging
import os
import subprocess
import sys
import threading
import time
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from dateutil.tz import UTC

import sglang
import sglang.multimodal_gen.envs as envs
from sglang.multimodal_gen.runtime.managers.request_cancel_error import (
    RequestCancelledError,
)
from sglang.multimodal_gen.runtime.managers.scheduler_components import request_watchdog
from sglang.multimodal_gen.runtime.observability.metrics import get_metrics
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import (
    CYAN,
    RESET,
    _SGLDiffusionLogger,
    get_is_main_process,
    init_logger,
)

logger = init_logger(__name__)


@dataclasses.dataclass
class MemorySnapshot:
    allocated_mb: float  # current allocated memory
    reserved_mb: float  # current reserved memory (actual VRAM)
    peak_allocated_mb: float  # peak allocated since last reset
    peak_reserved_mb: float  # peak reserved since last reset
    # Peak anonymous host memory (RssAnon) sampled by the worker. Anonymous,
    # not RSS: file-backed pages the kernel can drop are not a budget cost.
    # 0.0 where no sampler ran (non-Linux, or an old record).
    peak_host_anon_mb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allocated_mb": round(self.allocated_mb, 2),
            "reserved_mb": round(self.reserved_mb, 2),
            "peak_allocated_mb": round(self.peak_allocated_mb, 2),
            "peak_reserved_mb": round(self.peak_reserved_mb, 2),
            "peak_host_anon_mb": round(self.peak_host_anon_mb, 2),
        }


@dataclasses.dataclass(eq=False)
class RequestMetrics:
    """Performance metrics for a single request, including timings and memory snapshots."""

    def __init__(self, request_id: str):
        self.request_id = request_id
        self.stages: Dict[str, float] = {}
        self.denoising_stages: set[str] = set()
        self.steps: list[float] = []
        # Warmup only: step durations keyed by the stage that is running,
        # which sets active_stage_name.
        self.steps_by_stage: Dict[str, list[float]] = {}
        self.active_stage_name: str | None = None
        self.total_duration_ms: float = 0.0
        self.suppress_stage_breakdown: bool = False
        # A warmup that collects auto-residency metrics times its stages even
        # without perf_dump_path or stage logging.
        self.auto_residency_calibration: bool = False
        # Set on the first request after a failed request-based warmup: its
        # timing includes first-use cost the warmup was meant to absorb.
        self.warmup_failed: bool = False
        # memory tracking: {checkpoint_name: MemorySnapshot}
        self.memory_snapshots: Dict[str, MemorySnapshot] = {}
        self.cache_stats: dict[str, dict[str, dict[str, int]]] = {}

    @property
    def total_duration_s(self) -> float:
        return self.total_duration_ms / 1000.0

    def record_stage(self, stage_name: str, duration_s: float):
        """Records the duration of a pipeline stage"""
        if self.suppress_stage_breakdown:
            return
        self.stages[stage_name] = duration_s * 1000  # Store as milliseconds

    def record_step(self, duration_s: float):
        """Records the duration of a denoising step in execution order."""
        if self.suppress_stage_breakdown:
            return
        duration_ms = duration_s * 1000
        self.steps.append(duration_ms)
        if self.active_stage_name is not None:
            self.steps_by_stage.setdefault(self.active_stage_name, []).append(
                duration_ms
            )

    def record_memory_snapshot(self, checkpoint_name: str, snapshot: MemorySnapshot):
        if self.suppress_stage_breakdown:
            return
        self.memory_snapshots[checkpoint_name] = snapshot

    def record_cache_stats(
        self, name: str, request: dict[str, int], cumulative: dict[str, int]
    ) -> None:
        """Accumulate request-local work and retain the latest cache snapshot."""
        if self.suppress_stage_breakdown:
            return
        previous = self.cache_stats.get(name, {}).get("request", {})
        combined = dict(previous)
        for key, value in request.items():
            combined[key] = combined.get(key, 0) + value
        self.cache_stats[name] = {
            "request": combined,
            "cumulative": dict(cumulative),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the metrics data to a dictionary."""
        return {
            "request_id": self.request_id,
            "cache_stats": deepcopy(self.cache_stats),
            "stages": self.stages,
            "denoising_stages": sorted(self.denoising_stages),
            "steps": self.steps,
            "total_duration_ms": self.total_duration_ms,
            "warmup_failed": self.warmup_failed,
            "memory_snapshots": {
                name: snapshot.to_dict()
                for name, snapshot in self.memory_snapshots.items()
            },
        }


def get_diffusion_perf_log_dir() -> str:
    """
    Determines the directory for performance logs.
    """
    log_dir = os.environ.get("SGLANG_PERF_LOG_DIR")
    if log_dir:
        return os.path.abspath(log_dir)
    if log_dir is None:
        sglang_path = Path(sglang.__file__).resolve()
        target_path = (sglang_path.parent / "../../.cache/logs").resolve()
        return str(target_path)
    return ""


@lru_cache(maxsize=1)
def get_git_commit_hash() -> str:
    try:
        commit_hash = os.environ.get("SGLANG_GIT_COMMIT")
        if not commit_hash:
            commit_hash = (
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    cwd=os.path.dirname(os.path.abspath(sglang.__file__)),
                )
                .strip()
                .decode("utf-8")
            )
        return commit_hash
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "N/A"


class _HostAnonSampler:
    """Tracks this process's peak anonymous host memory (RssAnon).

    The kernel keeps a high-water mark for RSS (VmHWM) but none for the
    anonymous share, and the anonymous share is the budget cost: file-backed
    pages are droppable and come back on their own. A 1 s sampling thread is
    enough resolution for weight-sized (GiB, seconds-long) growth.
    """

    def __init__(self) -> None:
        self._peak_kb = 0
        self._started = False
        self._lock = threading.Lock()

    def _read_kb(self) -> int:
        try:
            with open("/proc/self/status") as handle:
                for line in handle:
                    if line.startswith("RssAnon:"):
                        return int(line.split()[1])
        except OSError:
            pass
        return 0

    def _run(self) -> None:
        while True:
            value = self._read_kb()
            if value > self._peak_kb:
                self._peak_kb = value
            time.sleep(1.0)

    def _ensure_started(self) -> None:
        if self._started:
            return
        with self._lock:
            if self._started:
                return
            self._started = True
            if self._read_kb() == 0:
                return  # no /proc on this platform; peak stays 0
            threading.Thread(
                target=self._run, name="host-anon-sampler", daemon=True
            ).start()

    def peak_mb(self) -> float:
        self._ensure_started()
        return max(self._peak_kb, self._read_kb()) / 1024.0


_host_anon_sampler = _HostAnonSampler()


def capture_memory_snapshot() -> MemorySnapshot:
    if not torch.get_device_module().is_available():
        return MemorySnapshot(
            allocated_mb=0.0,
            reserved_mb=0.0,
            peak_allocated_mb=0.0,
            peak_reserved_mb=0.0,
            peak_host_anon_mb=_host_anon_sampler.peak_mb(),
        )

    if current_platform.is_mps():
        allocated = torch.mps.current_allocated_memory()
        reserved = torch.mps.driver_allocated_memory()
        return MemorySnapshot(
            allocated_mb=allocated / (1024**2),
            reserved_mb=reserved / (1024**2),
            peak_allocated_mb=allocated / (1024**2),
            peak_reserved_mb=reserved / (1024**2),
            peak_host_anon_mb=_host_anon_sampler.peak_mb(),
        )

    allocated = torch.get_device_module().memory_allocated()
    reserved = torch.get_device_module().memory_reserved()
    peak_allocated = torch.get_device_module().max_memory_allocated()
    peak_reserved = torch.get_device_module().max_memory_reserved()

    return MemorySnapshot(
        allocated_mb=allocated / (1024**2),
        reserved_mb=reserved / (1024**2),
        peak_allocated_mb=peak_allocated / (1024**2),
        peak_reserved_mb=peak_reserved / (1024**2),
        peak_host_anon_mb=_host_anon_sampler.peak_mb(),
    )


@dataclasses.dataclass
class RequestPerfRecord:
    request_id: str

    timestamp: str
    commit_hash: str
    tag: str

    stages: list[dict]
    steps: list[float]
    total_duration_ms: float
    memory_snapshots: dict[str, dict] = dataclasses.field(default_factory=dict)
    cache_stats: dict[str, dict[str, dict[str, int]]] = dataclasses.field(
        default_factory=dict
    )

    def __init__(
        self,
        request_id,
        commit_hash,
        tag,
        stages,
        steps,
        total_duration_ms,
        memory_snapshots=None,
        timestamp=None,
        cache_stats=None,
    ):
        self.request_id = request_id
        if timestamp is not None:
            self.timestamp = timestamp
        else:
            self.timestamp = datetime.now(UTC).isoformat()

        self.commit_hash = commit_hash
        self.tag = tag
        self.stages = stages
        self.steps = steps
        self.total_duration_ms = total_duration_ms
        self.memory_snapshots = memory_snapshots or {}
        self.cache_stats = deepcopy(cache_stats) if cache_stats is not None else {}


class StageProfiler:
    """
    A unified context manager, records performance metrics (usually of a single Stage or a step) into a provided RequestMetrics object (usually from a Req).
    """

    def __init__(
        self,
        stage_name: str,
        logger: _SGLDiffusionLogger,
        metrics: Optional["RequestMetrics"],
        log_stage_start_end: bool = False,
        perf_dump_path_provided: bool = False,
        capture_memory: bool = False,
        record_as_step: bool = False,
    ):
        self.stage_name = stage_name
        self.prometheus = get_metrics()
        self.metrics = metrics
        self.logger = logger
        self.start_time = 0.0
        self.log_timing = (
            perf_dump_path_provided
            or envs.SGLANG_DIFFUSION_STAGE_LOGGING
            or (metrics is not None and metrics.auto_residency_calibration)
        )
        self.log_stage_start_end = log_stage_start_end
        self.capture_memory = capture_memory
        self.record_as_step = record_as_step

    def _should_record_as_step(self) -> bool:
        return self.record_as_step or self.stage_name.startswith("denoising_step_")

    def _maybe_sync_device(self):
        """Drain the device queue when SGLANG_DIFFUSION_SYNC_STAGE_PROFILING=1.

        Called at BOTH the timing start and end, for stage records as well as
        step records. Historically only step records synced, so a stage that
        merely launches kernels (e.g. DenoisingStage's tail) leaked its queued
        GPU work into whichever later stage blocked first — DecodingStage
        readings came out 2-3x too high. The entry sync attributes queued work
        to the stage that launched it; the exit sync includes this stage's own
        queued work. Opt-in diagnostics only: the flag defaults off.
        Auto-residency calibration warmups always sync: planning needs the
        device time of each stage, not its launch time.
        """
        if (
            os.environ.get("SGLANG_DIFFUSION_SYNC_STAGE_PROFILING", "0") == "1"
            or (self.metrics is not None and self.metrics.auto_residency_calibration)
        ) and torch.get_device_module().is_available():
            torch.get_device_module().synchronize()

    def __enter__(self):
        if (reporter := request_watchdog.execution_reporter) is not None:
            reporter.enter_region(self.stage_name, self._should_record_as_step())
        if self.log_stage_start_end:
            msg = f"[{self.stage_name}] started..."
            if self.logger.isEnabledFor(logging.DEBUG):
                # This debug-only memory log runs at every stage boundary in CI.
                # Keep it observational; cache cleanup is handled at explicit
                # failure and component-release points.
                available_memory = current_platform.get_available_gpu_memory(
                    empty_cache=False
                )
                msg += f" ({round(available_memory, 2)} GB left)"
            self.logger.info(msg)

        if (
            (self.log_timing and self.metrics)
            or self.log_stage_start_end
            or self.prometheus is not None
        ):
            self._maybe_sync_device()
            self.start_time = time.perf_counter()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not (
            (self.log_timing and self.metrics)
            or self.log_stage_start_end
            or self.prometheus is not None
        ):
            return False

        self._maybe_sync_device()
        execution_time_s = time.perf_counter() - self.start_time

        if exc_type:
            # each rank stops a cancelled request; the worker logs it once
            if issubclass(exc_type, RequestCancelledError):
                return False
            self.logger.error(
                "[%s] Error during execution after %.4f ms: %s",
                self.stage_name,
                execution_time_s * 1000,
                exc_val,
                exc_info=True,
            )
            return False

        if self.log_stage_start_end:
            self.logger.info(
                f"[{self.stage_name}] finished in {execution_time_s:.4f} seconds",
            )

        if self.prometheus is not None:
            self.prometheus.observe_stage(self.stage_name, execution_time_s)

        if self.log_timing and self.metrics:
            if self._should_record_as_step():
                self.metrics.record_step(execution_time_s)
            else:
                self.metrics.record_stage(self.stage_name, execution_time_s)

            # capture memory snapshot after stage if requested
            if self.capture_memory and torch.get_device_module().is_available():
                snapshot = capture_memory_snapshot()
                self.metrics.record_memory_snapshot(
                    f"after_{self.stage_name}", snapshot
                )

        return False


class PerformanceLogger:
    """
    A global utility class for logging performance metrics for all request, categorized by request-id.

    Serves both as a runtime logger (stream to file) and a dump utility.

    Notice that RequestMetrics stores the performance metrics of a single request
    """

    @classmethod
    def dump_benchmark_report(
        cls,
        file_path: str,
        metrics: "RequestMetrics",
        meta: Optional[Dict[str, Any]] = None,
        tag: str = "benchmark_dump",
    ):
        """
        Static method to dump a standardized benchmark report to a file.
        Eliminates duplicate logic in CLI/Client code.
        """
        formatted_steps = [
            {"name": name, "duration_ms": duration_ms}
            for name, duration_ms in metrics.stages.items()
        ]

        denoise_steps_ms = [
            {"step": idx, "duration_ms": duration_ms}
            for idx, duration_ms in enumerate(metrics.steps)
        ]

        memory_checkpoints = {
            name: snapshot.to_dict()
            for name, snapshot in metrics.memory_snapshots.items()
        }

        report = {
            "timestamp": datetime.now(UTC).isoformat(),
            "request_id": metrics.request_id,
            "commit_hash": get_git_commit_hash(),
            "tag": tag,
            "total_duration_ms": metrics.total_duration_ms,
            "steps": formatted_steps,
            "denoise_steps_ms": denoise_steps_ms,
            "memory_checkpoints": memory_checkpoints,
            "cache_stats": deepcopy(metrics.cache_stats),
            "meta": meta or {},
        }

        try:
            abs_path = os.path.abspath(file_path)
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)
            # readers poll for this file: never let them see a partial write
            tmp_path = f"{abs_path}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            os.replace(tmp_path, abs_path)
            logger.info(f"Metrics dumped to: {CYAN}{abs_path}{RESET}")
        except IOError as e:
            logger.error(f"Failed to dump metrics to {abs_path}: {e}")

    @classmethod
    def log_request_summary(
        cls,
        metrics: "RequestMetrics",
        tag: str = "pipeline_stage_metrics",
    ):
        """logs the stage metrics and total duration for a completed request
        to the performance_log file.

        Note that this accords to the time spent internally in server, postprocess is not included
        """
        formatted_stages = [
            {
                "name": name,
                "execution_time_ms": duration_ms,
                "is_denoising": name in metrics.denoising_stages,
            }
            for name, duration_ms in metrics.stages.items()
        ]

        memory_checkpoints = {
            name: snapshot.to_dict()
            for name, snapshot in metrics.memory_snapshots.items()
        }

        record = RequestPerfRecord(
            metrics.request_id,
            commit_hash=get_git_commit_hash(),
            tag=tag,
            stages=formatted_stages,
            steps=metrics.steps,
            total_duration_ms=metrics.total_duration_ms,
            memory_snapshots=memory_checkpoints,
            cache_stats=metrics.cache_stats,
        )

        try:
            if get_is_main_process():
                log_dir = get_diffusion_perf_log_dir()
                if not log_dir:
                    # An empty SGLANG_PERF_LOG_DIR disables the performance log.
                    return
                if not os.path.exists(log_dir):
                    os.makedirs(log_dir, exist_ok=True)

                log_file = os.path.join(log_dir, "performance.log")

                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dataclasses.asdict(record)) + "\n")

        except (OSError, PermissionError) as e:
            print(f"WARNING: Failed to log performance record: {e}", file=sys.stderr)
