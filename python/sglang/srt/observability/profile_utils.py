from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import ProfileReqOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.step_span_utils import (
    build_detailed_annotation_suffix,
    detailed_annotations_enabled,
    set_detailed_annotations_enabled,
)
from sglang.srt.observability.profiling_session import (
    MemoryProfile,
    ProfilingSession,
    TorchProfile,
    VendorProfileContext,
    resolve_torch_activities,
)
from sglang.srt.runtime_context import get_device, get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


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
    ):
        # not supported yet
        assert start_step is None
        assert profile_by_stage, (
            "only support profile_by_stage=true now"
        )  # `false` can be easily supported
        assert not merge_profiles

        if output_dir is None:
            output_dir = envs.SGLANG_TORCH_PROFILER_DIR.get()

        profiler_kwargs = dict(
            activities=activities,
            with_stack=with_stack,
            record_shapes=record_shapes,
            output_dir=output_dir,
            output_prefix=profile_prefix,
            profile_id=profile_id,
        )

        try:
            # Session construction checks support without starting any profiler.
            create_serving_profile(
                **profiler_kwargs,
                cpu_group=self.cpu_group,
                first_rank_in_node=self.first_rank_in_node,
                output_suffix="",
            )
        except ValueError as error:
            return ProfileReqOutput(success=False, message=str(error))

        self.stage_based_trigger.configure(
            num_steps=num_steps,
            interesting_stages=profile_stages or ["prefill", "decode"],
        )

        self.profiler_kwargs = profiler_kwargs
        self.detailed_annotations = detailed_annotations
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
        try:
            profiler = create_serving_profile(
                **self.profiler_kwargs,
                cpu_group=self.cpu_group,
                first_rank_in_node=self.first_rank_in_node,
                output_suffix=f"-{stage}" if stage else "",
            )
            profiler.start()
        except BaseException:
            set_detailed_annotations_enabled(False)
            raise
        self.profiler = profiler

    def _do_stop(self):
        logger.info("Stop profiling...")
        try:
            self.profiler.stop()
        finally:
            self.profiler = None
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
            try:
                self.on_start(stage=stage)
            except BaseException:
                self.running_state = None
                del self.stage_configs[stage]
                raise

        # Sanity check
        assert (self.running_state is not None) == (stage in self.stage_configs)
        if (s := self.running_state) is not None:
            assert s.curr_stage == stage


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
    activity_map = platform.get_torch_profiler_activities()
    parallel = get_parallel()
    output_dir = Path(output_dir)
    prefix = f"{output_prefix}-" if output_prefix else ""
    parts = [profile_id, f"TP-{parallel.tp_rank}"]
    if parallel.num_dp_ranks > 1:
        parts.append(f"DP-{parallel.dp_rank}")
    if parallel.pp_size > 1:
        parts.append(f"PP-{parallel.pp_rank}")
    if parallel.moe_ep_size > 1:
        parts.append(f"EP-{parallel.moe_ep_rank}")

    inners = []
    torch_activities = resolve_torch_activities(
        activity_map,
        None
        if activities is None
        else [name for name in activities if name in activity_map],
    )
    activities = activities or ()
    if torch_activities:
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

    if "MEM" in activities:
        history = platform.memory_history(
            max_entries=envs.SGLANG_MEM_PROFILE_MAX_ENTRIES.get()
        )
        if history is None:
            raise ValueError("MEM profiling is unsupported on the active platform")
        memory_path = output_dir / (
            f"{prefix}{time.time()}-TP-{parallel.tp_rank}-memory{output_suffix}.pickle"
        )
        inners.append(MemoryProfile(history, memory_path))

    context = VendorProfileContext(
        output_dir=str(output_dir),
        cpu_group=cpu_group,
        tp_rank=parallel.tp_rank,
        first_rank_in_node=first_rank_in_node,
    )
    vendor_activities = dict.fromkeys(
        name for name in activities if name not in activity_map and name != "MEM"
    )
    for name in vendor_activities:
        profiler = platform.get_vendor_profiler(name, context)
        if profiler is None:
            raise ValueError(f"Unsupported profiling activity: {name}")
        inners.append(profiler)
    return ProfilingSession(inners)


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
    return f"{base}]"
