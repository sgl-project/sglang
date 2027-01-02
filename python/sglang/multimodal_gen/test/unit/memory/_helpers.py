# SPDX-License-Identifier: Apache-2.0
"""Shared fake device/stream and residency test helpers for memory-manager unit tests."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch.nn as nn

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
    manager as layerwise_offload_mod,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.orchestrator import (
    AutoResidencyController,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    GIB_BYTES,
    DefaultWorkload,
    RankResidencyReport,
    ResidencyTarget,
    WarmupMemoryRecord,
)


class _FakeStream:
    def wait_stream(self, _stream) -> None:
        return None

    def wait_event(self, _event) -> None:
        return None


class _FakeEvent:
    def record(self, _stream) -> None:
        return None

    def synchronize(self) -> None:
        return None


class _FakeDeviceModule:
    @staticmethod
    def synchronize():
        pass

    @staticmethod
    def empty_cache():
        pass

    Stream = _FakeStream
    Event = _FakeEvent

    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def current_stream() -> _FakeStream:
        return _FakeStream()

    @staticmethod
    def stream(_stream):
        return nullcontext()


def _patch_fake_device(monkeypatch) -> None:
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")


def make_fake_device_module(
    *,
    free_bytes: int = 20 * GIB_BYTES,
    total_bytes: int = 24 * GIB_BYTES,
    reserved_bytes: int = 2 * GIB_BYTES,
    allocated_bytes: int = 10 * GIB_BYTES,
    max_allocated_bytes: int | Callable[[], int] = 14 * GIB_BYTES,
    max_reserved_bytes: int | Callable[[], int] | None = None,
) -> SimpleNamespace:
    max_alloc_fn = (
        max_allocated_bytes
        if callable(max_allocated_bytes)
        else (lambda: max_allocated_bytes)
    )
    max_res_fn = (
        max_reserved_bytes
        if callable(max_reserved_bytes)
        else (
            (lambda: max_reserved_bytes)
            if max_reserved_bytes is not None
            else (lambda: reserved_bytes)
        )
    )
    return SimpleNamespace(
        empty_cache=Mock(),
        synchronize=Mock(),
        reset_peak_memory_stats=Mock(),
        max_memory_allocated=max_alloc_fn,
        max_memory_reserved=max_res_fn,
        memory_allocated=lambda: allocated_bytes,
        memory_reserved=lambda: reserved_bytes,
        mem_get_info=lambda: (free_bytes, total_bytes),
    )


@contextmanager
def patch_shared_memory_pool_platform(shared: bool):
    """Override device_shares_host_memory on every bound current_platform instance.

    Using patch.object on each unique instance overrides any shadowed instance
    attribute left by earlier tests on pytest <9.2, covers modules whose
    current_platform binding diverged, and leaves instance __dict__ clean on exit.
    """
    from sglang.multimodal_gen.runtime import platforms as platforms_mod
    from sglang.multimodal_gen.runtime.managers import gpu_worker as gpu_worker_mod
    from sglang.multimodal_gen.runtime.managers.memory_managers.budget import (
        host as host_memory_budget_mod,
    )
    from sglang.multimodal_gen.runtime.managers.memory_managers.residency import (
        targets as targets_mod,
    )
    from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_mod
    from sglang.multimodal_gen.runtime.server_args import server_args as server_args_mod

    seen: set[int] = set()
    with ExitStack() as stack:
        for module in (
            platforms_mod,
            gpu_worker_mod,
            targets_mod,
            host_memory_budget_mod,
            layerwise_offload_mod,
            server_args_mod,
            auto_tune_mod,
        ):
            plat = module.current_platform
            if id(plat) in seen:
                continue
            seen.add(id(plat))
            stack.enter_context(
                patch.object(plat, "device_shares_host_memory", return_value=shared)
            )
        yield


def patch_cuda_auto_residency_gate(
    monkeypatch, *, is_cuda: bool = True, **env: str
) -> None:
    """Exercise auto_residency_args_skip_reason on CPU CI without leaking platform state."""
    from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_mod

    monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
    monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    # Scope the CUDA patch to auto_tune so lazy imports stay on the real platform.
    monkeypatch.setattr(
        auto_tune_mod, "current_platform", SimpleNamespace(is_cuda=lambda: is_cuda)
    )


def make_warmup_record(
    *,
    width: int = 832,
    height: int = 480,
    num_frames: int = 17,
    baseline_bytes: int | None = None,
    baseline_gib: float = 10.0,
    peak_bytes: int | None = None,
    peak_gib: float = 12.0,
    peak_reserved_bytes: int | None = None,
    peak_reserved_gib: float | None = None,
    default_reserved_to_peak: bool = False,
    succeeded: bool = True,
    num_inference_steps: int = 1,
    total_duration_ms: float = 0.0,
    stage_duration_ms: dict[str, float] | None = None,
    step_duration_ms: tuple[float, ...] = (),
    step_duration_ms_by_stage: dict[str, tuple[float, ...]] | None = None,
    phase_peak_allocated_bytes: dict[str, int] | None = None,
    phase_active_components: dict[str, tuple[str, ...]] | None = None,
    phase_used_components: dict[str, tuple[str, ...]] | None = None,
    phase_prefetched_components: dict[str, tuple[str, ...]] | None = None,
    phase_full_weight_transition_components: dict[str, tuple[str, ...]] | None = None,
    layerwise_layer_uses: dict[str, dict[str, tuple[int, ...]]] | None = None,
    layerwise_layer_uses_by_stage: (
        dict[str, dict[str, dict[str, tuple[int, ...]]]] | None
    ) = None,
) -> WarmupMemoryRecord:
    resolved_baseline = (
        baseline_bytes if baseline_bytes is not None else int(baseline_gib * GIB_BYTES)
    )
    resolved_peak = peak_bytes if peak_bytes is not None else int(peak_gib * GIB_BYTES)
    if peak_reserved_bytes is not None:
        resolved_reserved = peak_reserved_bytes
    elif peak_reserved_gib is not None:
        resolved_reserved = int(peak_reserved_gib * GIB_BYTES)
    elif default_reserved_to_peak:
        resolved_reserved = resolved_peak
    else:
        resolved_reserved = 0
    return WarmupMemoryRecord(
        width=width,
        height=height,
        num_frames=num_frames,
        baseline_allocated_bytes=resolved_baseline,
        peak_allocated_bytes=resolved_peak,
        succeeded=succeeded,
        peak_reserved_bytes=resolved_reserved,
        phase_peak_allocated_bytes=phase_peak_allocated_bytes or {},
        phase_active_components=phase_active_components or {},
        phase_used_components=phase_used_components or {},
        phase_prefetched_components=phase_prefetched_components or {},
        phase_full_weight_transition_components=(
            phase_full_weight_transition_components or {}
        ),
        layerwise_layer_uses=layerwise_layer_uses or {},
        layerwise_layer_uses_by_stage=layerwise_layer_uses_by_stage or {},
        num_inference_steps=num_inference_steps,
        total_duration_ms=total_duration_ms,
        stage_duration_ms=stage_duration_ms or {},
        step_duration_ms=step_duration_ms,
        step_duration_ms_by_stage=step_duration_ms_by_stage or {},
    )


class StubResidencyServerArgs:
    """Minimal ServerArgs double implementing the residency mode contract."""

    def __init__(
        self,
        host_pin_budget: HostPinBudget | None = None,
        *,
        modes: dict[str, str] | None = None,
        performance_mode: str = "auto",
        warmup_resolutions: list[str] | None = None,
        pipeline_config: PipelineConfig | None = None,
        pipeline_class_name: str | None = None,
    ) -> None:
        self._configured = dict(modes or {})
        self.auto_modes: dict[str, str] = {}
        self._host_pin_budget = host_pin_budget
        self.performance_mode = performance_mode
        self.warmup_resolutions = warmup_resolutions
        self.pipeline_config = (
            pipeline_config if pipeline_config is not None else PipelineConfig()
        )
        self.pipeline_class_name = pipeline_class_name

    def residency_mode(self, component_name: str) -> str:
        if component_name in self.auto_modes:
            return self.auto_modes[component_name]
        return self._configured.get(component_name, COMPONENT_OFFLOAD)

    def auto_residency_mode(self, component_name: str) -> str | None:
        return self.auto_modes.get(component_name)

    def set_auto_residency_mode(self, component_name: str, mode: str) -> None:
        self.auto_modes[component_name] = mode

    def clear_auto_residency_mode(self, component_name: str) -> None:
        self.auto_modes.pop(component_name, None)

    def host_pin_budget(self) -> HostPinBudget | None:
        return self._host_pin_budget


def make_residency_controller(
    *,
    modules: dict[str, object] | None = None,
    modes: dict[str, str] | None = None,
    reports: list[RankResidencyReport] | None = None,
    rank: int = 0,
    is_output_rank: bool | None = None,
    all_gather=None,
    ensure_h2d_bandwidth=None,
    workload: DefaultWorkload | None = None,
    resolve_cache_key=None,
    cache_root=None,
    world_size: int = 1,
    seen_records: list[list[WarmupMemoryRecord]] | None = None,
) -> tuple[AutoResidencyController, StubResidencyServerArgs, list[list[str]]]:
    server_args = StubResidencyServerArgs(
        host_pin_budget=HostPinBudget(available_bytes=0, reserve_bytes=0),
        modes=modes,
    )
    resolved_modules = (
        {"vae": nn.Linear(4, 4, bias=False)} if modules is None else modules
    )
    report_iter = iter(reports or [])
    invalidated: list[list[str]] = []
    default_workload = workload or DefaultWorkload(64, 64, 1, 10)

    def build_report(**kwargs):
        if seen_records is not None:
            seen_records.append(list(kwargs["records"]))
        return next(report_iter)

    controller = AutoResidencyController(
        rank=rank,
        is_output_rank=(rank == 0) if is_output_rank is None else is_output_rank,
        server_args=server_args,
        get_modules=lambda: resolved_modules,
        build_report=build_report,
        all_gather=all_gather or (lambda value: [value]),
        invalidate_strategies=lambda names: invalidated.append(list(names)),
        ensure_h2d_bandwidth=ensure_h2d_bandwidth,
        resolve_workload=lambda _args: default_workload,
        resolve_cache_key=resolve_cache_key,
        cache_root=cache_root,
        world_size=world_size,
    )
    return controller, server_args, invalidated


def make_warmup_server_args(
    *,
    task_type: ModelTaskType = ModelTaskType.T2V,
    calibrate_explicit: bool = False,
    scheduler_endpoints: list[str] | None = None,
) -> SimpleNamespace:
    pipeline_config = PipelineConfig(
        task_type=task_type,
        calibrate_auto_residency_with_explicit_warmup_resolutions=calibrate_explicit,
    )
    pipeline_config.adjust_num_frames = lambda value, **_kwargs: value
    return SimpleNamespace(
        performance_mode="auto",
        warmup_mode="server",
        warmup_steps=1,
        warmup_num_frames=None,
        warmup_resolutions=None,
        warmup_sampling_params=None,
        disagg_role=RoleType.MONOLITHIC,
        backend="sglang",
        enable_cfg_parallel=False,
        enable_torch_compile=False,
        enable_breakable_cuda_graph=False,
        batching_max_size=1,
        ltx2_two_stage_device_mode=None,
        pipeline_class_name=None,
        num_gpus=1,
        dp_size=1,
        scheduler_endpoints=scheduler_endpoints or ["replica-0"],
        scheduler_rpc_timeout=None,
        pipeline_config=pipeline_config,
        is_arg_explicitly_set=lambda _name: False,
    )


def make_vae_promotion_report(*, include_savings: bool = True) -> RankResidencyReport:
    candidate = ResidencyTarget(
        component_name="vae",
        residency_mode=COMPONENT_OFFLOAD,
        target_resident_weight_bytes=64,
        h2d_bytes_per_request=10 * GIB_BYTES,
        permanent_residency=True,
        target_residency_mode=RESIDENT,
        target_device_weight_bytes=64,
    )
    current = ResidencyTarget(
        component_name="vae",
        residency_mode=COMPONENT_OFFLOAD,
        target_resident_weight_bytes=0,
        h2d_bytes_per_request=0,
        target_residency_mode=COMPONENT_OFFLOAD,
        current_placement=True,
    )
    savings = (
        {
            current.option_key(): 0,
            candidate.option_key(): 1_000_000_000,
        }
        if include_savings
        else {}
    )
    return RankResidencyReport(
        rank=0,
        budget_bytes=30 * GIB_BYTES,
        estimated_peak_bytes=10 * GIB_BYTES,
        target_workload_measured=True,
        estimated_request_duration_ns=10_000_000_000 if include_savings else 0,
        candidate_latency_savings_ns=savings,
        candidates=[current, candidate],
    )
