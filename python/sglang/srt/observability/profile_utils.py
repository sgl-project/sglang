import logging
import os
import time
from abc import ABC
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import ProfileReqOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.step_span_utils import (
    build_detailed_annotation_suffix,
    detailed_annotations_enabled,
    set_detailed_annotations_enabled,
)
from sglang.srt.observability.profile_analysis_npu import NPUTraceHandler
from sglang.srt.observability.roctx_profiler import (
    roctx_profiler_pause,
    roctx_profiler_resume,
    start_native_profiler,
    stop_native_profiler,
    validate_native_profiler_activities,
)
from sglang.srt.observability.stage_op_profiler import (
    begin_profile_trace_session,
    end_profile_trace_session,
    flush_profile_trace_metadata,
    profile_recording_enabled,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_device, get_parallel
from sglang.srt.utils import is_hip, is_npu
from sglang.srt.utils.common import is_mlu

_is_mlu = is_mlu()
_is_npu = is_npu()
if _is_npu:
    NPUTraceHandler.apply_patches("srt")

logger = logging.getLogger(__name__)

TRACE_FORMAT_CHROME = "chrome"
TRACE_FORMAT_PERFETTO = "perfetto"
SUPPORTED_TRACE_FORMATS: Tuple[str, ...] = (
    TRACE_FORMAT_CHROME,
    TRACE_FORMAT_PERFETTO,
)


def resolve_trace_format(trace_format: Optional[str] = None) -> str:
    """Resolve and validate the requested trace format ('chrome' or 'perfetto')."""
    raw = trace_format
    if raw is None or not raw.strip():
        raw = envs.SGLANG_PROFILE_FORMAT.get()
    fmt = (raw or TRACE_FORMAT_CHROME).strip().lower()
    if fmt not in SUPPORTED_TRACE_FORMATS:
        raise ValueError(
            f"Unsupported trace_format {trace_format!r}; "
            f"expected one of {SUPPORTED_TRACE_FORMATS}."
        )
    return fmt


def _has_torch_profiler_activity(activities: List[str]) -> bool:
    torch_activities = {"CPU", "GPU", "XPU", "MLU"}
    if current_platform.is_out_of_tree():
        torch_activities.add(current_platform.get_torch_profiler_activity_str())
    return any(a in torch_activities for a in activities)


def ensure_trace_format_supported(
    trace_format: str,
    profiler_obj: Any = None,
    *,
    activities: Optional[List[str]] = None,
    is_npu_backend: bool = False,
) -> None:
    """Verify the active backend and installed PyTorch support ``trace_format``."""
    if trace_format != TRACE_FORMAT_PERFETTO:
        return
    if is_npu_backend:
        raise ValueError(
            "trace_format='perfetto' is not supported with the Ascend NPU profiler."
        )
    if activities is not None:
        if "RPD" in activities:
            raise ValueError(
                "trace_format='perfetto' is not supported with RPD activity."
            )
        if not _has_torch_profiler_activity(activities):
            raise ValueError(
                "trace_format='perfetto' requires at least one torch.profiler "
                "activity (e.g. CPU or GPU)."
            )
    target = profiler_obj if profiler_obj is not None else torch.profiler.profile
    if not hasattr(target, "export_perfetto_trace"):
        raise RuntimeError(
            "trace_format='perfetto' requires a PyTorch build with "
            "torch.profiler.profile.export_perfetto_trace()."
        )


def export_torch_profiler_trace(
    prof: Any,
    output_dir: str | Path,
    stem: str,
    trace_format: str = TRACE_FORMAT_CHROME,
    *,
    chrome_ext: str = ".trace.json.gz",
) -> str:
    """Export a stopped ``torch.profiler.profile`` session in the chosen format."""
    if trace_format == TRACE_FORMAT_PERFETTO:
        ensure_trace_format_supported(trace_format, prof)
        path = os.path.join(output_dir, f"{stem}.pftrace")
        prof.export_perfetto_trace(path)
        return path
    path = os.path.join(output_dir, f"{stem}{chrome_ext}")
    prof.export_chrome_trace(path)
    return path


# Single source of truth for the CUDA-graph capture trace output directory,
# shared by both the original single-trace export and the per-batch-size
# (SGLANG_GRAPH_BATCH_CAPTURE) traces so they land in the same place.
GRAPH_CAPTURE_PROFILE_DIRNAME = "graph_capture_profile"


def graph_capture_profile_dir() -> str:
    """``<SGLANG_TORCH_PROFILER_DIR>/graph_capture_profile`` — the one directory
    both capture-trace modes write to. Change the location here only."""
    return os.path.join(
        envs.SGLANG_TORCH_PROFILER_DIR.get(), GRAPH_CAPTURE_PROFILE_DIRNAME
    )


def export_cuda_graph_capture_trace(prof_context, *, runner_name: str):
    """Persist a CUDA-graph capture profiler trace to disk.

    Opt-in via ``SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE`` (no-op otherwise). The
    capture profiler must have run with ``record_shapes=True`` so the trace can
    be inspected offline as a per-kernel shape/identity record. The file lands in
    ``graph_capture_profile_dir()`` and is namespaced by runner class and TP rank
    so concurrent capture passes (e.g. EAGLE3 target/draft/draft-extend) and
    ranks don't overwrite each other.
    """
    if not envs.SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE.get():
        return
    tp_rank = get_parallel().tp_rank
    output_dir = graph_capture_profile_dir()
    os.makedirs(output_dir, exist_ok=True)
    trace_format = resolve_trace_format()
    path = export_torch_profiler_trace(
        prof_context,
        output_dir,
        f"cuda_graph_capture-{runner_name}-TP-{tp_rank}",
        trace_format,
        chrome_ext=".json.gz",
    )
    logger.info(f"CUDA graph capture trace saved to: {path}")


class ProfileManager:
    def __init__(self, cpu_group):
        self.stage_based_trigger = _StageBasedTrigger(
            on_start=self._do_start,
            on_stop=self._do_stop,
        )
        self.cpu_group = cpu_group
        self.first_rank_in_node = get_device().gpu_id == get_device().base_gpu_id
        self.profiler_kwargs = None
        self.profiler = None
        self.detailed_annotations = False

    def step(self, forward_mode: ForwardMode):
        stage = _get_stage_from_forward_mode(forward_mode)
        if stage is None:
            return

        self.stage_based_trigger.step(stage=stage)

    def configure(
        self,
        *,
        output_dir: Optional[str],
        start_step: Optional[int],
        num_steps: Optional[int],
        activities: Optional[List[str]],
        with_stack: Optional[bool],
        record_shapes: Optional[bool],
        profile_by_stage: bool,
        profile_id: str,
        merge_profiles: bool,
        profile_prefix: str,
        profile_stages: Optional[List[str]] = None,
        detailed_annotations: bool = False,
        trace_format: Optional[str] = None,
    ):
        if output_dir is None:
            output_dir = envs.SGLANG_TORCH_PROFILER_DIR.get()
        if activities is None:
            activities = ["CPU", "GPU"]

        if err := validate_native_profiler_activities(activities, self.cpu_group):
            return ProfileReqOutput(success=False, message=err)

        try:
            resolved_format = resolve_trace_format(trace_format)
            ensure_trace_format_supported(
                resolved_format,
                activities=activities,
                is_npu_backend=_is_npu,
            )
        except (ValueError, RuntimeError) as e:
            return ProfileReqOutput(success=False, message=str(e))

        self.detailed_annotations = detailed_annotations
        # not supported yet
        assert start_step is None
        assert profile_by_stage, (
            "only support profile_by_stage=true now"
        )  # `false` can be easily supported
        assert not merge_profiles
        self.profiler_kwargs = dict(
            activities=activities,
            with_stack=with_stack,
            record_shapes=record_shapes,
            output_dir=output_dir,
            output_prefix=profile_prefix,
            profile_id=profile_id,
            trace_format=resolved_format,
        )

        self.stage_based_trigger.configure(
            num_steps=num_steps,
            interesting_stages=profile_stages or ["prefill", "decode"],
        )

        return ProfileReqOutput(success=True, message="Succeeded")

    def manual_start(self):
        raise NotImplementedError("manually start is only supported yet")

    def manual_stop(self):
        raise NotImplementedError("manually stop is only supported yet")

    def _do_start(self, stage: Optional[str] = None):
        logger.info(
            f"Profiling starts{f' for {stage}' if stage else ''}. "
            f"Traces will be saved to: {self.profiler_kwargs['output_dir']} "
            f"(with profile id: {self.profiler_kwargs['profile_id']})",
        )

        assert self.profiler is None
        # Fold the per-phase c_/g_ aggregates into the step span while this
        # stage's profile is active (v2 auto-start path; reset in _do_stop).
        set_detailed_annotations_enabled(self.detailed_annotations)
        profiler = _ProfilerBase.create(
            **self.profiler_kwargs,
            cpu_group=self.cpu_group,
            first_rank_in_node=self.first_rank_in_node,
            output_suffix=f"-{stage}" if stage else "",
        )
        try:
            profiler.start()
        except Exception:
            set_detailed_annotations_enabled(False)
            raise
        self.profiler = profiler

    def _do_stop(self):
        logger.info("Stop profiling...")
        try:
            self.profiler.stop()
        finally:
            self.profiler = None
            # Clear the detailed step-span toggle here too: the v2 trigger auto-stop
            # goes through _do_stop (not SchedulerProfilerManager._stop_profile), so
            # this guarantees the flag resets on every stop path.
            set_detailed_annotations_enabled(False)
        logger.info(
            f"Profiling done. Traces are saved to: {self.profiler_kwargs['output_dir']}"
        )


def _get_stage_from_forward_mode(forward_mode: ForwardMode):
    if forward_mode.is_prefill():
        return "prefill"
    elif forward_mode.is_decode():
        return "decode"
    elif forward_mode.is_idle():
        return None
    else:
        raise RuntimeError(f"unsupported profile stage: {forward_mode=}")


# ======================================== Stage related ==========================================


class _StageBasedTrigger:
    @dataclass
    class _StageConfig:
        target_count: int

    @dataclass
    class _RunningState:
        curr_stage: str
        curr_count: int

    def __init__(self, on_start: Callable, on_stop: Callable):
        self.on_start = on_start
        self.on_stop = on_stop

        self.running_state: Optional[_StageBasedTrigger._RunningState] = None
        # When a stage is in the dict, it means it is being or should be executed
        self.stage_configs: Dict[str, _StageBasedTrigger._StageConfig] = {}

    def configure(self, num_steps: int, interesting_stages: List[str]):
        assert self.running_state is None
        self.stage_configs = {
            stage: self._StageConfig(target_count=num_steps)
            for stage in interesting_stages
        }

    def step(self, stage: str):
        # Incr counter
        if (s := self.running_state) is not None:
            s.curr_count += 1

        # Maybe stop
        if ((s := self.running_state) is not None) and (
            (s.curr_count > self.stage_configs[s.curr_stage].target_count)
            or (stage != s.curr_stage)
        ):
            del self.stage_configs[s.curr_stage]
            self.running_state = None
            self.on_stop()

        # Maybe start
        if (self.running_state is None) and (stage in self.stage_configs):
            self.running_state = self._RunningState(
                curr_stage=stage,
                curr_count=0,
            )
            self.on_start(stage=stage)

        # Sanity check
        assert (self.running_state is not None) == (stage in self.stage_configs)
        if (s := self.running_state) is not None:
            assert s.curr_stage == stage


# ======================================== Concrete profilers ==========================================


class _ProfilerBase(ABC):
    @staticmethod
    def create(
        activities,
        with_stack,
        record_shapes,
        trace_format: str = TRACE_FORMAT_CHROME,
        **kwargs,
    ):
        inners = []
        # Start native hardware profilers first so a startup failure does not leave
        # torch.profiler or memory history recording enabled, and pause them before
        # exporting chrome traces / memory snapshots on stop.
        if "ROCPROF" in activities:
            inners.append(_ProfilerRocprof(**kwargs))
        if "CUDA_PROFILER" in activities and not ("ROCPROF" in activities and is_hip()):
            inners.append(_ProfilerCudart(**kwargs))
        if current_platform.is_out_of_tree():
            if current_platform.get_torch_profiler_activity_str() in activities:
                inners.append(
                    _ProfilerTorch(
                        **kwargs,
                        activities=activities,
                        with_stack=with_stack,
                        record_shapes=record_shapes,
                        trace_format=trace_format,
                    )
                )
        if (
            "CPU" in activities
            or "GPU" in activities
            or (current_platform.is_mlu() and "MLU" in activities)
        ):
            inners.append(
                _ProfilerTorch(
                    **kwargs,
                    activities=activities,
                    with_stack=with_stack,
                    record_shapes=record_shapes,
                    trace_format=trace_format,
                )
            )
        if "MEM" in activities:
            inners.append(_ProfilerMemory(**kwargs))
        if "RPD" in activities:  # for ROCM
            inners.append(_ProfilerRPD(**kwargs))

        return _ProfilerList(inners)

    def start(self):
        raise NotImplementedError

    def stop(self):
        raise NotImplementedError


class _ProfilerList(_ProfilerBase):
    def __init__(self, inners: List[_ProfilerBase]):
        self.inners = inners

    def start(self):
        for inner in self.inners:
            inner.start()

    def stop(self):
        first_error: Optional[Exception] = None
        for inner in self.inners:
            try:
                inner.stop()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                else:
                    logger.warning(
                        "Failed to stop %s", type(inner).__name__, exc_info=True
                    )
        if first_error is not None:
            raise first_error


class _ProfilerConcreteBase(_ProfilerBase):
    def __init__(
        self,
        output_dir: str,
        output_prefix: str,
        output_suffix: str,
        profile_id: str,
        cpu_group,
        first_rank_in_node: bool,
    ):
        self.output_dir = output_dir
        self.output_prefix = output_prefix
        self.output_suffix = output_suffix
        self.profile_id = profile_id
        self.cpu_group = cpu_group
        self.first_rank_in_node = first_rank_in_node


class _ProfilerTorch(_ProfilerConcreteBase):
    def __init__(
        self,
        with_stack: bool,
        record_shapes: bool,
        activities,
        trace_format: str = TRACE_FORMAT_CHROME,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.with_stack = with_stack
        self.record_shapes = record_shapes
        self.activities = activities
        self.trace_format = trace_format

    def start(self):
        activity_map = {
            "CPU": torch.profiler.ProfilerActivity.CPU,
            "GPU": torch.profiler.ProfilerActivity.CUDA,
        }

        if current_platform.is_out_of_tree():
            activity_map[current_platform.get_torch_profiler_activity_str()] = (
                current_platform.get_torch_profiler_activity()
            )

        if hasattr(torch.profiler.ProfilerActivity, "MLU"):
            activity_map["MLU"] = torch.profiler.ProfilerActivity.MLU

        torchprof_activities = [
            activity_map[a] for a in self.activities if a in activity_map
        ]

        self.torch_profiler = torch.profiler.profile(
            activities=torchprof_activities,
            with_stack=self.with_stack if self.with_stack is not None else True,
            record_shapes=(
                self.record_shapes if self.record_shapes is not None else False
            ),
            on_trace_ready=(
                NPUTraceHandler.get_on_trace_ready(self.output_dir) if _is_npu else None
            ),
        )
        self.torch_profiler.start()
        begin_profile_trace_session()

    def stop(self):
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        if _is_npu:
            end_profile_trace_session()
            NPUTraceHandler.stop_capture(self.torch_profiler)
        else:
            flush_profile_trace_metadata(self.torch_profiler)
            self.torch_profiler.stop()
            # Build filename with only non-zero ranks to maintain backward compatibility
            filename_parts = [self.profile_id, f"TP-{get_parallel().tp_rank}"]

            # Only add other ranks if parallelism is enabled (size > 1)
            if get_parallel().num_dp_ranks > 1:
                filename_parts.append(f"DP-{get_parallel().dp_rank}")
            if get_parallel().pp_size > 1:
                filename_parts.append(f"PP-{get_parallel().pp_rank}")
            if get_parallel().moe_ep_size > 1:
                filename_parts.append(f"EP-{get_parallel().moe_ep_rank}")

            stem = (
                (self.output_prefix + "-" if self.output_prefix else "")
                + "-".join(filename_parts)
                + self.output_suffix
            )
            export_torch_profiler_trace(
                self.torch_profiler,
                self.output_dir,
                stem,
                self.trace_format,
            )
        torch.distributed.barrier(self.cpu_group)

        # TODO: migrate `_merge_profile_traces`


class _ProfilerMemory(_ProfilerConcreteBase):
    def start(self):
        if _is_mlu:
            torch.mlu.memory._record_memory_history(
                max_entries=envs.SGLANG_MEM_PROFILE_MAX_ENTRIES.get()
            )
        else:
            torch.cuda.memory._record_memory_history(
                max_entries=envs.SGLANG_MEM_PROFILE_MAX_ENTRIES.get()
            )

    def stop(self):
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        memory_profile_path = os.path.join(
            self.output_dir,
            (self.output_prefix + "-" if self.output_prefix else "")
            + str(time.time())
            + f"-TP-{get_parallel().tp_rank}-memory"
            + self.output_suffix
            + ".pickle",
        )
        if _is_mlu:
            torch.mlu.memory._dump_snapshot(memory_profile_path)
            torch.mlu.memory._record_memory_history(enabled=None)
        else:
            torch.cuda.memory._dump_snapshot(memory_profile_path)
            torch.cuda.memory._record_memory_history(enabled=None)


class _ProfilerCudart(_ProfilerConcreteBase):
    def start(self):
        start_native_profiler(first_rank_in_node=self.first_rank_in_node)

    def stop(self):
        stop_native_profiler(first_rank_in_node=self.first_rank_in_node)


class _ProfilerRocprof(_ProfilerConcreteBase):
    def start(self):
        logger.info("Call roctxProfilerResume(0)")
        roctx_profiler_resume(0)

    def stop(self):
        logger.info("Call roctxProfilerPause(0)")
        roctx_profiler_pause(0)


class _ProfilerRPD(_ProfilerConcreteBase):
    def start(self):
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        from rpdTracerControl import rpdTracerControl

        rpdTracerControl.skipCreate()

        self.rpd_profile_path = os.path.join(
            self.output_dir,
            "rpd-"
            + str(time.time())
            + f"-TP-{get_parallel().tp_rank}"
            + ".trace.json.gz",
        )

        if get_parallel().tp_rank == 0:
            import sqlite3

            from rocpd.schema import RocpdSchema

            if os.path.exists("trace.rpd"):
                os.unlink("trace.rpd")
            schema = RocpdSchema()
            connection = sqlite3.connect("trace.rpd")
            schema.writeSchema(connection)
            connection.commit()
            del connection
        torch.distributed.barrier(self.cpu_group)

        self.rpd_profiler = rpdTracerControl()
        self.rpd_profiler.setPythonTrace(True)
        self.rpd_profiler.start()
        self.rpd_profiler.rangePush("", "rpd profile range", "")

    def stop(self):
        self.rpd_profiler.rangePop()
        self.rpd_profiler.stop()
        self.rpd_profiler.flush()

        torch.distributed.barrier(self.cpu_group)
        if get_parallel().tp_rank == 0:
            from sglang.srt.utils.rpd_utils import rpd_to_chrome_trace

            rpd_to_chrome_trace("trace.rpd", self.rpd_profile_path)


def build_step_span_name(
    forward_batch: ForwardBatch,
    detailed_annotations: bool | None = None,
    *,
    is_draft_worker: bool = False,
    forward_id: int | None = None,
) -> str:
    """Build the profile-trace span name for one forward step.

    Detailed annotations are folded into the label (via
    build_detailed_annotation_suffix) when enabled. detailed_annotations
    defaults to the process-wide toggle (detailed_annotations_enabled, set
    by the profiler manager); pass an explicit bool to override (e.g. in tests).

    The target-verify step is labeled ``VERIFY``; every step a draft model
    runner emits is labeled ``DRAFT`` (some draft paths borrow the TARGET_VERIFY
    mode, so the mode name alone cannot tell the two models apart).
    When detailed annotations are enabled, ``forward_id`` binds the span to
    the expert-distribution recorder's forward ID for this model runner.
    """
    if detailed_annotations is None:
        detailed_annotations = detailed_annotations_enabled()

    mode = forward_batch.forward_mode
    bs = forward_batch.batch_size
    if is_draft_worker:
        stage = "DRAFT"
    elif mode == ForwardMode.TARGET_VERIFY:
        stage = "VERIFY"
    else:
        stage = mode.name
    if mode == ForwardMode.EXTEND:
        ext_toks = forward_batch.extend_num_tokens or 0
        base = f"step[{stage} bs={bs} toks={ext_toks}"
    else:
        base = f"step[{stage} bs={bs}"

    if detailed_annotations:
        suffix = build_detailed_annotation_suffix(forward_batch)
        if suffix:
            base = f"{base} {suffix}"
        if forward_id is not None:
            base = f"{base} forward_id={forward_id}"
    elif forward_id is not None and profile_recording_enabled():
        base = f"{base} forward_id={forward_id}"
    return f"{base}]"
