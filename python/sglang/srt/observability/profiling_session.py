"""Shared profiling lifecycle for serving steps and graph capture."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from sglang.srt.platforms.interface import SRTPlatform

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VendorProfileContext:
    output_dir: str
    cpu_group: Any
    tp_rank: int
    first_rank_in_node: bool


@dataclass
class NativeProfile:
    """An external profiler window that brackets the other collectors."""

    resume: Callable[[], None]
    pause: Callable[[], None]
    cpu_group: Any
    validate: Callable[[], None] | None = None

    def start(self):
        self.resume()

    def stop(self, *, export):
        self.pause()

    def group_error(self, error):
        from sglang.srt.observability.roctx_profiler import gather_group_error

        return gather_group_error(error, self.cpu_group)


class ProfilingSession:
    def __init__(self, inners, *, native=None):
        self.inners = inners
        self.native = native
        self._started = []

    def validate(self):
        if self.native is not None and self.native.validate is not None:
            self.native.validate()

    def start(self):
        try:
            if self.native is not None:
                for inner in (self.native, *self.inners):
                    self._start_coordinated(inner)
                return
            for inner in self.inners:
                inner.start()
                self._started.append(inner)
        except BaseException:
            self._abort()
            raise

    def _start_coordinated(self, inner):
        error = None
        try:
            inner.start()
        except Exception as exc:
            error = exc
        else:
            self._started.append(inner)

        message = None if error is None else str(error) or type(error).__name__
        group_error = self.native.group_error(message)
        if group_error is not None:
            if error is not None and group_error == message:
                raise error
            raise RuntimeError(group_error)

    def stop(self, *, export: bool = True):
        started, self._started = self._started, []
        if export and started and started[0] is self.native:
            started.append(started.pop(0))
        first_error = None
        for inner in started if export else reversed(started):
            try:
                if inner is self.native and export:
                    self._stop_native(inner)
                else:
                    inner.stop(export=export and first_error is None)
            except BaseException as error:
                if first_error is None:
                    first_error = error
                else:
                    logger.exception("Additional error while stopping profiling")
        if first_error is not None:
            raise first_error

    def _stop_native(self, native):
        error = None
        try:
            native.stop(export=True)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        if group_error := native.group_error(error):
            raise RuntimeError(group_error)

    def _abort(self):
        try:
            self.stop(export=False)
        except BaseException:
            logger.exception("Failed to clean up an interrupted profiling session")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.stop()
        else:
            self._abort()


class TorchProfile:
    def __init__(
        self,
        platform,
        activities,
        *,
        output_dir,
        trace_path=None,
        graph_capture=False,
        cpu_group=None,
        **options,
    ):
        self.platform = platform
        self.trace_path = trace_path
        self.graph_capture = graph_capture
        self.cpu_group = cpu_group
        self.activities = activities
        self.output_dir = output_dir
        self.options = options
        self.torch_profiler = None

    def start(self):
        if (
            self.trace_path is not None
            or self.options.get("on_trace_ready") is not None
        ):
            Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        self._export_trace = True
        options = self.options
        if (on_trace_ready := options.get("on_trace_ready")) is not None:
            # A scheduled profiler can flush its current cycle from stop().
            def export_completed_cycle(profiler):
                if self._export_trace:
                    on_trace_ready(profiler)

            options = {**options, "on_trace_ready": export_completed_cycle}
        self.torch_profiler = self.platform.create_torch_profiler(
            activities=self.activities,
            output_dir=self.output_dir,
            graph_capture=self.graph_capture,
            **options,
        )
        try:
            self.torch_profiler.start()
        except BaseException:
            try:
                self.stop(export=False)
            except BaseException:
                logger.exception(
                    "Failed to clean up a partially started Torch profiler"
                )
            finally:
                self.torch_profiler = None
            raise

    def stop(self, *, export):
        self._export_trace = export
        self.platform.stop_torch_profiler(
            self.torch_profiler, graph_capture=self.graph_capture, export=export
        )
        if export and self.trace_path is not None:
            self.platform.export_torch_profiler_trace(
                self.torch_profiler, self.trace_path
            )
        if export and not self.graph_capture:
            torch.distributed.barrier(self.cpu_group)


class MemoryProfile:
    def __init__(self, history, snapshot_path):
        self.history = history
        self.snapshot_path = snapshot_path

    def start(self):
        self.dump_snapshot = self.history.__enter__()

    def stop(self, *, export):
        try:
            if export:
                path = Path(self.snapshot_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                self.dump_snapshot(str(path))
        finally:
            self.history.__exit__(None, None, None)


def get_torch_profiler_activities(
    platform: SRTPlatform,
) -> dict[str, torch.profiler.ProfilerActivity]:
    activities = {"CPU": torch.profiler.ProfilerActivity.CPU}
    try:
        name = platform.get_torch_profiler_activity_str()
        activity = platform.get_torch_profiler_activity()
    except NotImplementedError:
        return activities
    activities[name] = activity
    # Clients use "GPU" to request the platform's accelerator activity.
    activities["GPU"] = activity
    return activities


def resolve_torch_activities(activity_map, requested):
    if requested is None:
        requested = ["CPU", "GPU"] if "GPU" in activity_map else ["CPU"]
    return list(dict.fromkeys(activity_map[name] for name in requested))
