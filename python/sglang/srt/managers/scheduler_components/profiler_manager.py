from __future__ import annotations

import gc
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
)

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.managers.io_struct import ProfileReq, ProfileReqOutput, ProfileReqType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.step_span_utils import (
    emit_staged_seq_lens,
    set_detailed_annotations_enabled,
)
from sglang.srt.observability.profile_analysis_npu import NPUTraceHandler
from sglang.srt.observability.profile_utils import ProfileManager
from sglang.srt.observability.roctx_profiler import (
    gather_group_error,
    roctx_profiler_pause,
    roctx_profiler_resume,
    start_native_profiler,
    stop_native_profiler,
    uses_roctx_profiler,
    validate_native_profiler_activities,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_device, get_parallel
from sglang.srt.utils import is_hip, is_mps, is_npu
from sglang.srt.utils.common import is_mlu
from sglang.srt.utils.profile_merger import ProfileMerger

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

_is_mlu = is_mlu()
_is_npu = is_npu()
_is_mps = is_mps()
if _is_npu:
    import torch_npu

    NPUTraceHandler.apply_patches("srt")
elif _is_mps:
    from sglang.srt.hardware_backend.mlx.profiler import apply_metal_profiler_patches

    apply_metal_profiler_patches()

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class SchedulerProfilerManager:
    get_forward_ct: Callable[[], int]
    # Taken at construction: a batch can stop profiling while a scoped
    # override has moved the TP group.
    dp_tp_cpu_group: Any = field(init=False)

    def __post_init__(self) -> None:
        self.dp_tp_cpu_group = get_dp_tp_group().cpu_group
        # The by-stage decode window on numbered attention-DP steps: the
        # gathered hold of the last step, and the step id the window ends on.
        self._dp_decode_hold: Optional[tuple[int, bool]] = None
        self._dp_decode_end_step_id: Optional[int] = None
        if envs.SGLANG_PROFILE_V2.get():
            self._profile_manager = ProfileManager(
                cpu_group=self.dp_tp_cpu_group,
            )
            return

        self.torch_profiler = None
        self.torch_profiler_output_dir: Optional[Path] = None
        self.profiler_activities: Optional[List[str]] = None
        self.profile_id: Optional[str] = None

        self.profiler_start_forward_ct: Optional[int] = None
        self.profiler_target_forward_ct: Optional[int] = None

        self.profiler_prefill_ct: Optional[int] = None
        self.profiler_decode_ct: Optional[int] = None
        self.profiler_target_prefill_ct: Optional[int] = None
        self.profiler_target_decode_ct: Optional[int] = None

        self.profile_by_stage: bool = False
        self.profile_in_progress: bool = False
        self.merge_profiles = False
        self.detailed_annotations: bool = False
        self.profiler_kwargs: Optional[Dict[str, Any]] = None

        # For ROCM
        self.rpd_profiler = None
        self._native_profiler_active: Optional[str] = None

    def _init_profile(
        self,
        output_dir: Optional[str],
        start_step: Optional[int],
        num_steps: Optional[int],
        activities: Optional[List[str]],
        with_stack: Optional[bool],
        record_shapes: Optional[bool],
        profile_by_stage: bool,
        profile_id: str,
        merge_profiles: bool = False,
        profile_prefix: str = "",
        detailed_annotations: bool = False,
        profile_stages: Optional[List[str]] = None,
        profiler_kwargs: Optional[Dict[str, Any]] = None,
    ) -> ProfileReqOutput:
        if uses_roctx_profiler(activities) and get_parallel().pp_size > 1:
            return ProfileReqOutput(
                success=False,
                message="ROCTx profiling requires pipeline parallel size 1.",
            )

        if profiler_kwargs is not None and not isinstance(profiler_kwargs, dict):
            return ProfileReqOutput(
                success=False,
                message=f"profiler_kwargs must be a dict, got {type(profiler_kwargs).__name__}.",
            )

        if envs.SGLANG_PROFILE_V2.get():
            if profiler_kwargs:
                # ProfileManager (V2) does not wire experimental_config or OOT
                # startup errors; reject explicitly rather than ignoring options.
                return ProfileReqOutput(
                    success=False,
                    message="profiler_kwargs is not supported with SGLANG_PROFILE_V2.",
                )
            res = self._profile_manager.configure(
                output_dir=output_dir,
                start_step=start_step,
                num_steps=num_steps,
                activities=activities,
                with_stack=with_stack,
                record_shapes=record_shapes,
                profile_by_stage=profile_by_stage,
                profile_id=profile_id,
                merge_profiles=merge_profiles,
                profile_prefix=profile_prefix,
                profile_stages=profile_stages,
                detailed_annotations=detailed_annotations,
            )
            if res.success:
                self.detailed_annotations = detailed_annotations
            return res

        if self.profile_in_progress:
            return ProfileReqOutput(
                success=False,
                message="Profiling is already in progress. Call /stop_profile first.",
            )

        if output_dir is None:
            output_dir = envs.SGLANG_TORCH_PROFILER_DIR.get()
        if activities is None:
            activities = ["CPU", "GPU"]
        resolved_output_dir = Path(output_dir).expanduser()

        if err := validate_native_profiler_activities(activities, self.dp_tp_cpu_group):
            return ProfileReqOutput(success=False, message=err)

        if profiler_kwargs is not None:
            if (
                not self._is_oot_torch_profiler()
                or "RPD" in activities
                or not self._resolve_torch_profiler_activities(activities)
            ):
                if profiler_kwargs:
                    return ProfileReqOutput(
                        success=False,
                        message=(
                            "profiler_kwargs is only supported on out-of-tree "
                            "platforms using torch.profiler."
                        ),
                    )
            else:
                try:
                    self._get_oot_experimental_config(
                        profiler_kwargs=profiler_kwargs,
                        activities=activities,
                        output_dir=resolved_output_dir,
                        profile_id=profile_id,
                        profile_prefix=profile_prefix,
                    )
                except Exception as e:
                    logger.error("Invalid profiler configuration: %s", e)
                    return ProfileReqOutput(success=False, message=str(e))

        self.profile_by_stage = profile_by_stage
        # A window stopped early must not hold this rank out of the next start.
        self._dp_decode_end_step_id = None
        self.merge_profiles = merge_profiles
        self.torch_profiler_output_dir = resolved_output_dir
        self.torch_profiler_with_stack = with_stack
        self.torch_profiler_record_shapes = record_shapes
        self.profiler_activities = activities
        self.profile_id = profile_id
        self.profile_prefix = profile_prefix
        self.detailed_annotations = detailed_annotations
        self.profiler_kwargs = profiler_kwargs

        if start_step:
            self.profiler_start_forward_ct = max(start_step, self.get_forward_ct() + 1)

        if num_steps:
            if self.profile_by_stage:
                self.profiler_prefill_ct = 0
                self.profiler_decode_ct = 0
                self.profiler_target_prefill_ct = num_steps
                self.profiler_target_decode_ct = num_steps
            elif start_step:
                self.profiler_target_forward_ct = (
                    self.profiler_start_forward_ct + num_steps
                )
            else:
                self.profiler_target_forward_ct = self.get_forward_ct() + num_steps + 1
            # The caller will be notified when reaching profiler_target_forward_ct
        else:
            self.profiler_target_forward_ct = None

        return ProfileReqOutput(success=True, message="Succeeded")

    def _apply_detailed_annotations(self, enabled: bool) -> None:
        # Toggle the process-wide flag read by build_step_span_name; folds the
        # per-phase sq/sqsq/sqsk/sk aggregates (context c_ / generation g_)
        # into the step span while a detailed-annotation profile is active.
        set_detailed_annotations_enabled(enabled)

    @staticmethod
    def _resolve_torch_profiler_activities(
        activities: List[str],
    ) -> List[torch.profiler.ProfilerActivity]:
        activity_map = {
            "CPU": torch.profiler.ProfilerActivity.CPU,
            "GPU": torch.profiler.ProfilerActivity.CUDA,
        }
        if current_platform.is_out_of_tree():
            activity_str = current_platform.get_torch_profiler_activity_str()
            if hasattr(torch.profiler.ProfilerActivity, activity_str):
                activity_map[activity_str] = (
                    current_platform.get_torch_profiler_activity()
                )
        if hasattr(torch.profiler.ProfilerActivity, "XPU"):
            activity_map["XPU"] = torch.profiler.ProfilerActivity.XPU
        if hasattr(torch.profiler.ProfilerActivity, "MLU"):
            activity_map["MLU"] = torch.profiler.ProfilerActivity.MLU
        return [activity_map[a] for a in activities if a in activity_map]

    @staticmethod
    def _is_oot_torch_profiler() -> bool:
        return not _is_npu and current_platform.is_out_of_tree()

    def _get_oot_experimental_config(
        self,
        *,
        profiler_kwargs: Optional[Dict[str, Any]],
        activities: List[str],
        output_dir: Path,
        profile_id: Optional[str],
        profile_prefix: str,
        stage: Optional[ForwardMode] = None,
    ) -> Any:
        if not self._is_oot_torch_profiler():
            return None
        return current_platform.get_torch_profiler_experimental_config(
            profiler_kwargs=(
                dict(profiler_kwargs) if profiler_kwargs is not None else None
            ),
            with_cpu="CPU" in activities,
            output_dir=str(output_dir),
            profile_id=profile_id,
            profile_prefix=profile_prefix,
            stage=stage.name if stage else None,
        )

    def _start_profile(
        self, stage: Optional[ForwardMode] = None
    ) -> ProfileReqOutput | None:
        if envs.SGLANG_PROFILE_V2.get():
            self._apply_detailed_annotations(self.detailed_annotations)
            return self._profile_manager.manual_start()

        stage_str = f" for {stage.name}" if stage else ""
        logger.info(
            f"Profiling starts{stage_str}. Traces will be saved to: {self.torch_profiler_output_dir} (with profile id: {self.profile_id})",
        )

        activities = self.profiler_activities
        with_stack = self.torch_profiler_with_stack
        record_shapes = self.torch_profiler_record_shapes

        torchprof_activities = self._resolve_torch_profiler_activities(activities)

        use_rocprof = "ROCPROF" in activities
        use_cuda_profiler = "CUDA_PROFILER" in activities and not (
            use_rocprof and is_hip()
        )
        first_rank = get_device().gpu_id == get_device().base_gpu_id

        # Start native hardware profiler first and agree across the TP/DP group before
        # starting torch.profiler or memory history, so a failure on any rank never
        # leaves other ranks half-started or wedged on the stop barrier.
        native_started: Optional[str] = None
        native_error: Optional[str] = None
        if use_rocprof:
            try:
                roctx_profiler_resume(0)
                native_started = "rocprof"
            except RuntimeError as e:
                native_error = str(e)
        elif use_cuda_profiler:
            try:
                start_native_profiler(first_rank_in_node=first_rank)
                native_started = "cuda_profiler"
            except RuntimeError as e:
                native_error = str(e)

        if use_rocprof or use_cuda_profiler:
            group_error = gather_group_error(native_error, self.dp_tp_cpu_group)
            if group_error is not None:
                if native_started == "rocprof":
                    try:
                        roctx_profiler_pause(0)
                    except RuntimeError:
                        logger.warning(
                            "Failed to unwind ROCTx profiler after group startup error",
                            exc_info=True,
                        )
                elif native_started == "cuda_profiler":
                    try:
                        stop_native_profiler(first_rank_in_node=first_rank)
                    except RuntimeError:
                        logger.warning(
                            "Failed to unwind native profiler after group startup error",
                            exc_info=True,
                        )
                self._native_profiler_active = None
                self.profile_in_progress = False
                self.profiler_start_forward_ct = None
                self.profiler_target_forward_ct = None
                logger.error("Failed to start native profiler: %s", group_error)
                return ProfileReqOutput(success=False, message=group_error)
            self._native_profiler_active = native_started
            self.profile_in_progress = True

        if "RPD" in activities:  # for ROCM
            from rpdTracerControl import rpdTracerControl

            rpdTracerControl.skipCreate()

            self.rpd_profile_path = os.path.join(
                self.torch_profiler_output_dir,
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
            torch.distributed.barrier(self.dp_tp_cpu_group)

            self.rpd_profiler = rpdTracerControl()
            self.rpd_profiler.setPythonTrace(True)
            self.rpd_profiler.start()
            self.rpd_profiler.rangePush("", "rpd profile range", "")
            self.profile_in_progress = True
        elif torchprof_activities:
            try:
                oot_experimental_config = self._get_oot_experimental_config(
                    profiler_kwargs=self.profiler_kwargs,
                    activities=activities,
                    output_dir=self.torch_profiler_output_dir,
                    profile_id=self.profile_id,
                    profile_prefix=self.profile_prefix,
                    stage=stage,
                )
                profiler = torch.profiler.profile(
                    activities=torchprof_activities,
                    with_stack=with_stack if with_stack is not None else True,
                    record_shapes=record_shapes if record_shapes is not None else False,
                    on_trace_ready=(
                        NPUTraceHandler.get_on_trace_ready(
                            str(self.torch_profiler_output_dir)
                        )
                        if _is_npu
                        else None
                    ),
                    experimental_config=(
                        oot_experimental_config
                        if not _is_npu
                        else torch_npu.profiler._ExperimentalConfig(
                            export_type=torch_npu.profiler.ExportType.Text,
                            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                            msprof_tx=False,
                            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                            l2_cache=False,
                            op_attr=False,
                            data_simplification=False,
                            record_op_args=False,
                            gc_detect_threshold=None,
                        )
                    ),
                )
                profiler.start()
            except Exception as e:
                torch_error = str(e) or type(e).__name__
            else:
                self.torch_profiler = profiler
                torch_error = None

            if self._native_profiler_active is not None:
                torch_error = gather_group_error(torch_error, self.dp_tp_cpu_group)
            if torch_error is not None:
                # Roll back locally because a failed rank has no trace to export.
                if self.torch_profiler is not None:
                    try:
                        self.torch_profiler.stop()
                    except Exception:
                        logger.warning(
                            "Failed to unwind Torch profiler after startup error",
                            exc_info=True,
                        )
                    self.torch_profiler = None
                if err := self._unwind_native_profiler(first_rank=first_rank):
                    logger.warning("Failed to unwind native profiler: %s", err)
                self.profile_in_progress = False
                self.profiler_start_forward_ct = None
                self.profiler_target_forward_ct = None
                self.profile_by_stage = False
                logger.error("Failed to start Torch profiler: %s", torch_error)
                return ProfileReqOutput(success=False, message=torch_error)
            self.profile_in_progress = True

        if "MEM" in activities:
            if _is_mlu:
                torch.mlu.memory._record_memory_history(
                    max_entries=envs.SGLANG_MEM_PROFILE_MAX_ENTRIES.get()
                )
            else:
                torch.cuda.memory._record_memory_history(
                    max_entries=envs.SGLANG_MEM_PROFILE_MAX_ENTRIES.get()
                )
            self.profile_in_progress = True

        self._apply_detailed_annotations(self.detailed_annotations)
        return ProfileReqOutput(success=True, message="Succeeded")

    def _unwind_native_profiler(self, *, first_rank: bool) -> Optional[str]:
        active = self._native_profiler_active
        self._native_profiler_active = None
        if active == "rocprof":
            try:
                roctx_profiler_pause(0)
            except RuntimeError as e:
                return str(e)
        elif active == "cuda_profiler":
            try:
                stop_native_profiler(first_rank_in_node=first_rank)
            except RuntimeError as e:
                return str(e)
        return None

    def _merge_profile_traces(self) -> str:
        if not self.merge_profiles:
            return ""

        if get_parallel().tp_rank != 0:
            return ""
        if get_parallel().num_dp_ranks > 1 and get_parallel().dp_rank != 0:
            return ""
        if get_parallel().pp_size > 1 and get_parallel().pp_rank != 0:
            return ""
        if get_parallel().moe_ep_size > 1 and get_parallel().moe_ep_rank != 0:
            return ""

        try:
            logger.info("Starting profile merge...")
            merger = ProfileMerger(self.torch_profiler_output_dir, self.profile_id)
            merged_path = merger.merge_chrome_traces()

            summary = merger.get_merge_summary()
            merge_message = (
                f" Merged trace: {merged_path} "
                f"(Events: {summary.get('total_events', '?')}, "
                f"Files: {summary.get('total_files', '?')})"
            )

            logger.info(f"Profile merge completed: {merged_path}")
        except Exception as e:
            logger.error(f"Failed to merge profiles: {e}", exc_info=True)
            return f" Merge failed: {e!s}"
        else:
            return merge_message

    def _stop_profile(
        self, stage: Optional[ForwardMode] = None
    ) -> ProfileReqOutput | None:
        if envs.SGLANG_PROFILE_V2.get():
            self._apply_detailed_annotations(False)
            return self._profile_manager.manual_stop()

        if not self.profile_in_progress:
            return ProfileReqOutput(
                success=False,
                message="Profiling is not in progress. Call /start_profile first.",
            )

        self.torch_profiler_output_dir.mkdir(parents=True, exist_ok=True)

        if self.profile_prefix:
            stage_prefix = self.profile_prefix + "-"
        else:
            stage_prefix = ""

        stage_suffix = f"-{stage.name}" if stage else ""
        logger.info("Stop profiling" + stage_suffix + "...")
        if self.torch_profiler is not None:
            if _is_npu:
                NPUTraceHandler.stop_capture(self.torch_profiler)
            else:
                emit_staged_seq_lens(wait=True)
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

                filename = (
                    stage_prefix
                    + "-".join(filename_parts)
                    + stage_suffix
                    + ".trace.json.gz"
                )

                self.torch_profiler.export_chrome_trace(
                    os.path.join(self.torch_profiler_output_dir, filename)
                )
            torch.distributed.barrier(self.dp_tp_cpu_group)

        if self.rpd_profiler is not None:
            self.rpd_profiler.rangePop()
            self.rpd_profiler.stop()
            self.rpd_profiler.flush()

            torch.distributed.barrier(self.dp_tp_cpu_group)
            if get_parallel().tp_rank == 0:
                from sglang.srt.utils.rpd_utils import rpd_to_chrome_trace

                rpd_to_chrome_trace("trace.rpd", self.rpd_profile_path)
            self.rpd_profiler = None
            self.rpd_profile_path = None

        if self.profiler_activities is not None and "MEM" in self.profiler_activities:
            memory_profile_path = os.path.join(
                self.torch_profiler_output_dir,
                stage_prefix
                + str(time.time())
                + f"-TP-{get_parallel().tp_rank}-memory"
                + stage_suffix
                + ".pickle",
            )
            if _is_mlu:
                torch.mlu.memory._dump_snapshot(memory_profile_path)
                torch.mlu.memory._record_memory_history(enabled=None)
            else:
                torch.cuda.memory._dump_snapshot(memory_profile_path)
                torch.cuda.memory._record_memory_history(enabled=None)

        had_native = self._native_profiler_active is not None
        native_stop_error = self._unwind_native_profiler(
            first_rank=(get_device().gpu_id == get_device().base_gpu_id)
        )
        if had_native:
            native_stop_error = gather_group_error(
                native_stop_error, self.dp_tp_cpu_group
            )

        merge_message = self._merge_profile_traces()

        if native_stop_error is not None:
            logger.error("Failed to stop native profiler: %s", native_stop_error)
        else:
            logger.info(
                "Profiling done. Traces are saved to: %s%s",
                self.torch_profiler_output_dir,
                merge_message,
            )

        if self.torch_profiler is not None:
            self.torch_profiler = None
            gc.collect()

        self.profile_in_progress = False
        self.profiler_start_forward_ct = None

        self._apply_detailed_annotations(False)
        if native_stop_error is not None:
            return ProfileReqOutput(success=False, message=native_stop_error)
        return ProfileReqOutput(success=True, message=f"Succeeded.{merge_message}")

    def dp_decode_hold_callbacks(self) -> dict:
        """SchedulerDPAttnAdapter callbacks that start a by-stage decode window
        on the same attention-DP step on every rank; none under v2."""
        if envs.SGLANG_PROFILE_V2.get():
            return {}
        return dict(
            get_profiler_decode_hold=self._holds_dp_decode_start,
            on_profiler_decode_hold=self._on_dp_decode_hold,
        )

    def _holds_dp_decode_start(self, batch: Optional[ScheduleBatch]) -> bool:
        min_bs = envs.SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS.get()
        if batch is None or batch.forward_mode.is_idle():
            # An idle rank holds only when every rank must reach min_bs.
            ready = min_bs <= 0
        else:
            ready = batch.forward_mode.is_decode() and batch.batch_size() >= min_bs
        return not (self.profile_by_stage and self.profiler_decode_ct == 0 and ready)

    def _on_dp_decode_hold(self, step_id: int, any_hold: bool) -> None:
        self._dp_decode_hold = (step_id, any_hold)

    def _step_dp_decode_window(self, step_id: int) -> None:
        """Starts the decode window on the first step no rank holds, and
        stops it num_steps numbered steps later, on every rank alike."""
        if self._dp_decode_hold is None or self._dp_decode_hold[0] != step_id:
            raise RuntimeError(f"no profiler hold gathered for DP step {step_id}")
        if self._dp_decode_end_step_id is not None:
            if step_id >= self._dp_decode_end_step_id:
                self._dp_decode_end_step_id = None
                if self.profile_in_progress:
                    self._stop_profile(stage=ForwardMode.DECODE)
        elif self.profiler_decode_ct == 0 and not self._dp_decode_hold[1]:
            if self.profile_in_progress:
                # force trace flush (a prefill capture must not absorb decode steps)
                self._stop_profile(stage=ForwardMode.EXTEND)
            self.profiler_decode_ct = 1
            self._dp_decode_end_step_id = step_id + self.profiler_target_decode_ct
            self._start_profile(ForwardMode.DECODE)
            # Every rank starts before any launches a captured step.
            torch.distributed.barrier(get_parallel().tp_group.cpu_group)

    def _profile_batch_predicate(self, batch: ScheduleBatch):
        if envs.SGLANG_PROFILE_V2.get():
            self._profile_manager.step(forward_mode=batch.forward_mode)
            return

        if self.profile_by_stage:
            if batch.dp_step_id is not None:
                self._step_dp_decode_window(batch.dp_step_id)
            if batch.forward_mode.is_prefill():
                if self.profiler_prefill_ct == 0:
                    self._start_profile(batch.forward_mode)
                self.profiler_prefill_ct += 1
                if self.profiler_prefill_ct > self.profiler_target_prefill_ct:
                    if self.profile_in_progress:
                        self._stop_profile(stage=ForwardMode.EXTEND)
            elif batch.forward_mode.is_decode():
                if batch.dp_step_id is not None:
                    return  # _step_dp_decode_window runs the window
                if self.profiler_decode_ct == 0:
                    if self.profile_in_progress:
                        # force trace flush (a prefill capture must not absorb decode steps)
                        self._stop_profile(stage=ForwardMode.EXTEND)
                    min_bs = envs.SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS.get()
                    if min_bs > 0 and batch.batch_size() < min_bs:
                        # Wait for full admission before capturing the decode stage
                        return
                    self._start_profile(batch.forward_mode)
                self.profiler_decode_ct += 1
                if self.profiler_decode_ct > self.profiler_target_decode_ct:
                    if self.profile_in_progress:
                        self._stop_profile(stage=ForwardMode.DECODE)
            elif batch.forward_mode.is_idle() or batch.forward_mode.is_prebuilt():
                # PREBUILT is the disaggregated-decode placeholder for requests
                # whose KV just arrived; it never enters a model forward.
                pass
            else:
                raise RuntimeError(f"unsupported profile stage: {batch.forward_mode}")
        else:
            # Check profiler
            if (
                self.profiler_target_forward_ct
                and self.profiler_target_forward_ct <= self.get_forward_ct()
            ):
                self._stop_profile()
            if (
                self.profiler_start_forward_ct
                and self.profiler_start_forward_ct == self.get_forward_ct()
            ):
                self._start_profile()

    def _profile(self, recv_req: ProfileReq):
        if recv_req.req_type == ProfileReqType.START_PROFILE:
            if recv_req.profile_by_stage or recv_req.start_step:
                return self._init_profile(
                    recv_req.output_dir,
                    recv_req.start_step,
                    recv_req.num_steps,
                    recv_req.activities,
                    recv_req.with_stack,
                    recv_req.record_shapes,
                    recv_req.profile_by_stage,
                    recv_req.profile_id,
                    recv_req.merge_profiles,
                    recv_req.profile_prefix,
                    recv_req.detailed_annotations,
                    recv_req.profile_stages,
                    profiler_kwargs=recv_req.profiler_kwargs,
                )
            else:
                init_output = self._init_profile(
                    recv_req.output_dir,
                    recv_req.start_step,
                    recv_req.num_steps,
                    recv_req.activities,
                    recv_req.with_stack,
                    recv_req.record_shapes,
                    recv_req.profile_by_stage,
                    recv_req.profile_id,
                    recv_req.merge_profiles,
                    recv_req.profile_prefix,
                    recv_req.detailed_annotations,
                    recv_req.profile_stages,
                    profiler_kwargs=recv_req.profiler_kwargs,
                )
                if not init_output.success:
                    return init_output
                return self._start_profile()
        else:
            return self._stop_profile()
