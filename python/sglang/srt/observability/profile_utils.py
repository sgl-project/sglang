from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import msgspec

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import ProfileReq, ProfileReqOutput, ProfileReqType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.step_span_utils import (
    build_detailed_annotation_suffix,
    detailed_annotations_enabled,
    emit_staged_seq_lens,
    set_detailed_annotations_enabled,
    stage_generation_seq_lens,
)
from sglang.srt.observability.profiling_session import (
    MemoryProfile,
    NativeProfile,
    ProfilingSession,
    TorchProfile,
    VendorProfileContext,
    get_torch_profiler_activities,
    resolve_torch_activities,
)
from sglang.srt.observability.roctx_profiler import gather_group_error
from sglang.srt.runtime_context import get_device, get_parallel
from sglang.srt.utils.profile_merger import ProfileMerger

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


class ProfileManager:
    def __init__(self, cpu_group, get_forward_ct: Callable[[], int]):
        self.cpu_group = cpu_group
        self.get_forward_ct = get_forward_ct
        self.request: ProfileReq | None = None
        self.profiler: ProfilingSession | None = None
        self.start_step = 0
        self.stop_step: int | None = None
        self.pending_stages: set[str] = set()
        self.active_stage: str | None = None
        self.stage_steps = 0
        self._dp_decode_hold: tuple[int, bool] | None = None
        self._dp_decode_stop_step: int | None = None

    def handle_request(self, request: ProfileReq) -> ProfileReqOutput:
        if request.req_type == ProfileReqType.STOP_PROFILE:
            if self.profiler is None:
                return ProfileReqOutput(
                    success=False,
                    message="Profiling is not in progress. Call /start_profile first.",
                )
            self.pending_stages.clear()
            return self._stop()

        if self.profiler is not None:
            return ProfileReqOutput(
                success=False,
                message="Profiling is already in progress. Call /stop_profile first.",
            )

        request = msgspec.structs.replace(
            request,
            output_dir=request.output_dir or envs.SGLANG_TORCH_PROFILER_DIR.get(),
            profile_id=request.profile_id or str(time.time()),
        )
        stages = set(request.profile_stages or ("prefill", "decode"))
        if request.profile_by_stage and (unsupported := stages - {"prefill", "decode"}):
            return ProfileReqOutput(
                success=False,
                message=f"Unsupported profile stages: {', '.join(sorted(unsupported))}",
            )

        try:
            session = self._create_session(request)
            session.validate()
        except ValueError as error:
            return ProfileReqOutput(success=False, message=str(error))

        next_step = self.get_forward_ct() + 1
        self.request = request
        self.start_step = max(next_step, request.start_step or next_step)
        self.stop_step = None
        self.pending_stages.clear()
        if request.profile_by_stage:
            self.pending_stages = stages
        else:
            if request.num_steps:
                self.stop_step = self.start_step + request.num_steps
            if not request.start_step:
                return self._start(session)
        return ProfileReqOutput(success=True, message="Succeeded")

    def dp_decode_hold_callbacks(self) -> dict:
        return dict(
            get_profiler_decode_hold=self._holds_dp_decode_start,
            on_profiler_decode_hold=self._on_dp_decode_hold,
        )

    def _holds_dp_decode_start(self, batch: ScheduleBatch | None) -> bool:
        if (
            self.request is None
            or not self.request.profile_by_stage
            or not self.request.num_steps
            or "decode" not in self.pending_stages
            or self.get_forward_ct() + 1 < self.start_step
        ):
            return True
        minimum = envs.SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS.get()
        if batch is None or batch.forward_mode.is_idle():
            return minimum > 0
        return not (batch.forward_mode.is_decode() and batch.batch_size() >= minimum)

    def _on_dp_decode_hold(self, step_id: int, any_hold: bool) -> None:
        self._dp_decode_hold = (step_id, any_hold)

    def _step_dp_decode_window(self, step_id: int):
        if self._dp_decode_stop_step is not None:
            if step_id >= self._dp_decode_stop_step:
                self._stop()
            return
        if "decode" not in self.pending_stages:
            return
        if self._dp_decode_hold is None or self._dp_decode_hold[0] != step_id:
            raise RuntimeError(f"No profiler hold gathered for DP step {step_id}")
        if self._dp_decode_hold[1]:
            return

        if self.profiler is not None:
            self._stop()
        stop_step = step_id + self.request.num_steps
        self.pending_stages.remove("decode")
        result = self._start(self._create_session(self.request, "decode"))
        # Wait for every rank to start before any rank launches the captured step.
        error = gather_group_error(
            None if result.success else result.message,
            get_parallel().tp_group.cpu_group,
        )
        if error is not None:
            logger.error("Could not start attention-DP profiling: %s", error)
            if self.profiler is not None:
                try:
                    self.profiler.stop(export=False)
                finally:
                    self._clear_capture()
            return
        self.active_stage = "decode"
        self._dp_decode_stop_step = stop_step

    def step(
        self,
        forward_mode: ForwardMode,
        batch_size: Callable[[], int],
        *,
        dp_step_id: int | None = None,
    ):
        request = self.request
        if request is None or self.get_forward_ct() < self.start_step:
            return
        if request.profile_by_stage:
            sync_decode = dp_step_id is not None and bool(request.num_steps)
            if sync_decode:
                self._step_dp_decode_window(dp_step_id)
            if self.request is None or self._dp_decode_stop_step is not None:
                return
            self._step_by_stage(forward_mode, batch_size, sync_decode=sync_decode)
        elif self.profiler is None:
            self._start_on_step()
        elif self.stop_step is not None and self.get_forward_ct() >= self.stop_step:
            self._stop()

    def _step_by_stage(
        self,
        forward_mode: ForwardMode,
        batch_size: Callable[[], int],
        *,
        sync_decode: bool,
    ):
        if forward_mode.is_idle() or forward_mode.is_prebuilt():
            return
        if forward_mode.is_prefill():
            stage = "prefill"
        elif forward_mode.is_decode():
            stage = "decode"
        else:
            raise RuntimeError(f"Unsupported profile stage: {forward_mode}")

        if self.active_stage is not None:
            limit = self.request.num_steps
            if self.active_stage == stage and (not limit or self.stage_steps < limit):
                self.stage_steps += 1
                return
            # Keep a bounded decode capture open across intervening prefills.
            # Only decode forwards count toward its step budget.
            if self.active_stage == "decode" and limit and self.stage_steps < limit:
                return
            self._stop()

        if stage not in self.pending_stages or (stage == "decode" and sync_decode):
            return
        if stage == "decode":
            minimum = envs.SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS.get()
            if minimum > 0 and batch_size() < minimum:
                return

        self.pending_stages.remove(stage)
        if self._start_on_step(stage):
            self.active_stage = stage
            self.stage_steps = 1

    def _create_session(
        self, request: ProfileReq, stage: str | None = None
    ) -> ProfilingSession:
        device = get_device()
        return create_serving_profile(
            activities=request.activities,
            with_stack=request.with_stack,
            record_shapes=request.record_shapes,
            output_dir=request.output_dir,
            output_prefix=request.profile_prefix,
            output_suffix=f"-{stage}" if stage else "",
            profile_id=request.profile_id,
            cpu_group=self.cpu_group,
            first_rank_in_node=device.gpu_id == device.base_gpu_id,
        )

    def _start_on_step(self, stage: str | None = None) -> bool:
        result = self._start(self._create_session(self.request, stage))
        if not result.success:
            logger.error("Could not start profiling: %s", result.message)
        return result.success

    def _start(self, session: ProfilingSession) -> ProfileReqOutput:
        logger.info(
            "Starting profile %s in %s",
            self.request.profile_id,
            self.request.output_dir,
        )
        set_detailed_annotations_enabled(self.request.detailed_annotations)
        try:
            session.start()
        except Exception as error:
            return ProfileReqOutput(
                success=False, message=str(error) or type(error).__name__
            )
        else:
            self.profiler = session
            return ProfileReqOutput(success=True, message="Succeeded")
        finally:
            if self.profiler is None:
                self._clear_capture()

    def _stop(self) -> ProfileReqOutput:
        request = self.request
        try:
            emit_staged_seq_lens(wait=True)
            self.profiler.stop()
        except RuntimeError as error:
            logger.error("Failed to stop profiling: %s", error)
            return ProfileReqOutput(success=False, message=str(error))
        finally:
            self._clear_capture()

        merge_message = self._merge_traces(request) if request.merge_profiles else ""
        logger.info(
            "Profiling done. Traces are saved to %s%s",
            request.output_dir,
            merge_message,
        )
        return ProfileReqOutput(success=True, message=f"Succeeded.{merge_message}")

    def _clear_capture(self):
        self.profiler = None
        self.active_stage = None
        self._dp_decode_stop_step = None
        set_detailed_annotations_enabled(False)
        if not self.pending_stages:
            self.request = None

    @staticmethod
    def _merge_traces(request: ProfileReq) -> str:
        parallel = get_parallel()
        if (
            parallel.tp_rank != 0
            or (parallel.num_dp_ranks > 1 and parallel.dp_rank != 0)
            or (parallel.pp_size > 1 and parallel.pp_rank != 0)
            or (parallel.moe_ep_size > 1 and parallel.moe_ep_rank != 0)
        ):
            return ""

        try:
            merger = ProfileMerger(
                str(Path(request.output_dir).expanduser()),
                request.profile_id,
                profile_prefix=request.profile_prefix,
            )
            path = merger.merge_chrome_traces()
            summary = merger.get_merge_summary()
            return (
                f" Merged trace: {path} "
                f"(Events: {summary.get('total_events', '?')}, "
                f"Files: {summary.get('total_files', '?')})"
            )
        except Exception as error:
            logger.exception("Failed to merge profile traces")
            return f" Merge failed: {error}"


def create_serving_profile(
    *,
    activities,
    with_stack,
    record_shapes,
    output_dir,
    output_prefix,
    output_suffix,
    profile_id,
    cpu_group,
    first_rank_in_node,
):
    from sglang.srt.platforms import current_platform

    platform = current_platform
    activity_map = get_torch_profiler_activities(platform)
    parallel = get_parallel()
    output_dir = Path(output_dir).expanduser()
    prefix = f"{output_prefix}-" if output_prefix else ""
    parts = [profile_id, f"TP-{parallel.tp_rank}"]
    if parallel.num_dp_ranks > 1:
        parts.append(f"DP-{parallel.dp_rank}")
    if parallel.pp_size > 1:
        parts.append(f"PP-{parallel.pp_rank}")
    if parallel.moe_ep_size > 1:
        parts.append(f"EP-{parallel.moe_ep_rank}")

    context = VendorProfileContext(
        output_dir=str(output_dir),
        cpu_group=cpu_group,
        tp_rank=parallel.tp_rank,
        first_rank_in_node=first_rank_in_node,
    )
    vendor_activities = dict.fromkeys(
        name for name in activities or () if name not in activity_map and name != "MEM"
    )
    vendor_profilers = []
    native = None
    for name in vendor_activities:
        profiler = platform.get_vendor_profiler(name, context)
        if profiler is None:
            raise ValueError(f"Unsupported profiling activity: {name}")
        if isinstance(profiler, NativeProfile):
            # A platform can give its native window more than one activity name.
            native = profiler
        else:
            vendor_profilers.append(profiler)

    inners = []
    torch_activities = resolve_torch_activities(
        activity_map,
        None
        if activities is None
        else [name for name in activities if name in activity_map],
    )
    if torch_activities and not any(
        getattr(profiler, "replaces_torch_profiler", False)
        for profiler in vendor_profilers
    ):
        stem = prefix + "-".join(parts) + output_suffix
        inners.append(
            TorchProfile(
                platform,
                torch_activities,
                output_dir=str(output_dir),
                trace_path=str(output_dir / f"{stem}.trace.json.gz"),
                cpu_group=cpu_group,
                with_stack=True if with_stack is None else with_stack,
                record_shapes=False if record_shapes is None else record_shapes,
            )
        )

    if "MEM" in (activities or ()):
        history = platform.memory_history(
            max_entries=envs.SGLANG_MEM_PROFILE_MAX_ENTRIES.get()
        )
        if history is None:
            raise ValueError("MEM profiling is unsupported on the active platform")
        memory_path = output_dir / (
            f"{prefix}{time.time()}-TP-{parallel.tp_rank}-memory{output_suffix}.pickle"
        )
        inners.append(MemoryProfile(history, memory_path))

    inners.extend(vendor_profilers)
    return ProfilingSession(inners, native=native)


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
        emit_staged_seq_lens()
        suffix = build_detailed_annotation_suffix(forward_batch)
        if suffix:
            base = f"{base} {suffix}"
        elif forward_id is not None:
            # No host length mirror: a later step_lens span carries the sums.
            stage_generation_seq_lens(forward_batch, stage, forward_id)
        if forward_id is not None:
            base = f"{base} forward_id={forward_id}"
    return f"{base}]"
