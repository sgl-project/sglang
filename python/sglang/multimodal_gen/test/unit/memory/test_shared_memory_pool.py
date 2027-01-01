# SPDX-License-Identifier: Apache-2.0
"""Invariants for unified-memory shared-pool residency planning and RC-9 sizing."""

from __future__ import annotations

import os
from unittest.mock import patch

import torch

from sglang.multimodal_gen.configs.pipeline_configs import minimax_h3 as video_config
from sglang.multimodal_gen.configs.pipeline_configs import (
    minimax_h3_image as image_config,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3_image import (
    MiniMaxH3ImagePipelineConfig,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget import (
    host as host_memory_budget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency import (
    targets as targets_mod,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.planner import (
    plan_auto_residency,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    LAYERWISE_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.targets import (
    _layerwise_streamed_mapped_bytes,
    _layerwise_transfer_work_bytes,
    collect_residency_targets,
    shared_pool_device_budget_bytes,
    shared_pool_mapped_stream_cost_multiplier,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    DISK_MISS_COST_MULTIPLIER,
    GIB_BYTES,
    PAGEABLE_H2D_COST_MULTIPLIER,
    RankResidencyReport,
    ResidencyTarget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.workload import (
    estimate_candidate_latency_savings_ns,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.platforms.interface import Platform, PlatformEnum
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_module
from sglang.multimodal_gen.runtime.server_args import server_args as args_module
from sglang.multimodal_gen.runtime.server_args.auto_tune import (
    SHARED_POOL_CPU_ALLOCATOR_DEFAULTS,
    apply_shared_pool_cpu_allocator_defaults,
)


class _PoolManager:
    def __init__(
        self, layer_bytes: dict[int, int], mapped_bytes: dict[int, int] | None = None
    ) -> None:
        self.enabled = True
        self._configured = True
        self.num_layers = len(layer_bytes)
        self._layer_bytes = dict(layer_bytes)
        self._mapped_bytes = dict(layer_bytes if mapped_bytes is None else mapped_bytes)
        self.resident_layers = 0
        self.prefetch_size = 1
        self.residency_policy = "leading"
        self.pin_cpu_memory = False
        self.layers_attr_str = "layers"

    def resident_weight_bytes(self, resident_layers=None, residency_policy=None) -> int:
        del residency_policy
        count = self.resident_layers if resident_layers is None else resident_layers
        return sum(self._layer_bytes[i] for i in range(min(count, self.num_layers)))

    def peak_managed_device_weight_bytes(
        self, resident_layers=None, residency_policy=None
    ) -> int:
        del residency_policy
        count = self.resident_layers if resident_layers is None else resident_layers
        return self.resident_weight_bytes(min(count + 2, self.num_layers))

    def layer_weight_bytes(self) -> dict[int, int]:
        return dict(self._layer_bytes)

    def layer_host_store_bytes(self) -> dict[int, int]:
        return {}

    def mapped_layer_bytes(self) -> dict[int, int]:
        return dict(self._mapped_bytes)

    def pinned_host_weight_bytes(self) -> int:
        return 0

    def pinnable_layer_indices(self) -> tuple[int, ...]:
        return ()

    def pinned_layer_indices(self) -> tuple[int, ...]:
        return ()

    def iter_cpu_weights(self):
        return ()


class _PoolModule(LayerwiseOffloadableModuleMixin, torch.nn.Module):
    def __init__(self, layer_bytes: dict[int, int], full_bytes: int) -> None:
        torch.nn.Module.__init__(self)
        self.layerwise_offload_managers = [_PoolManager(layer_bytes)]
        self.full_weight_bytes = full_bytes


class _GB10Platform(Platform):
    _enum = PlatformEnum.CUDA
    device_name = "NVIDIA GB10"
    device_type = "cuda"

    def __init__(self, *, available_gib: float, shared_memory: bool) -> None:
        self._available_gib = available_gib
        self._shared_memory = shared_memory

    def get_device_total_memory(self, device_id: int = 0) -> int:
        del device_id
        return 128 * GIB_BYTES

    def get_available_gpu_memory(self, *args, **kwargs) -> float:
        del args, kwargs
        return self._available_gib

    def device_shares_host_memory(self) -> bool:
        return self._shared_memory


def _permanent_report(*, rank: int = 0, released_cache: int) -> RankResidencyReport:
    net = 57 * GIB_BYTES - released_cache
    streamed = ResidencyTarget(
        component_name="transformer",
        residency_mode=LAYERWISE_OFFLOAD,
        target_residency_mode=LAYERWISE_OFFLOAD,
        target_resident_weight_bytes=0,
        h2d_bytes_per_request=0,
        target_layerwise_resident_layers=(0,),
        target_layerwise_pinned_layers=((),),
        current_placement=True,
    )
    permanent = ResidencyTarget(
        component_name="transformer",
        residency_mode=LAYERWISE_OFFLOAD,
        target_residency_mode=RESIDENT,
        target_resident_weight_bytes=57 * GIB_BYTES,
        target_device_weight_bytes=57 * GIB_BYTES,
        h2d_bytes_per_request=1000 * GIB_BYTES,
        target_layerwise_resident_layers=(50,),
        target_layerwise_pinned_layers=((),),
        permanent_residency=True,
        device_transition_delta_bytes=net,
        active_device_delta_bytes=net,
        inactive_device_delta_bytes=net,
        present_device_delta_bytes=net,
        released_cache_bytes=released_cache,
    )
    phases = {"encode": ("text_encoder",), "denoise": ("transformer",)}
    return RankResidencyReport(
        rank=rank,
        budget_bytes=43 * GIB_BYTES,
        estimated_peak_bytes=9 * GIB_BYTES,
        estimated_peak_bytes_by_phase={
            "encode": 3 * GIB_BYTES,
            "denoise": 9 * GIB_BYTES,
        },
        active_components_by_phase=phases,
        used_components_by_phase=phases,
        host_shares_device_pool=True,
        candidates=[streamed, permanent],
        estimated_request_duration_ns=300 * 10**9,
        candidate_latency_savings_ns={
            streamed.option_key(): 0,
            permanent.option_key(): 250 * 10**9,
        },
    )


def test_permanent_residency_credits_released_cache_across_phases_and_ranks():
    """Shared-pool permanent promotion credits released page cache in every
    phase (including absent phases) and takes conservative min across ranks."""
    credited = plan_auto_residency(
        reports=[_permanent_report(released_cache=50 * GIB_BYTES)]
    )
    assert [c.target_residency_mode for c in credited.changes] == [RESIDENT]
    assert credited.changes[0].released_cache_bytes == 50 * GIB_BYTES
    assert (
        plan_auto_residency(reports=[_permanent_report(released_cache=0)]).changes == []
    )

    consensus = plan_auto_residency(
        reports=[
            _permanent_report(rank=0, released_cache=50 * GIB_BYTES),
            _permanent_report(rank=1, released_cache=45 * GIB_BYTES),
        ]
    )
    assert [c.target_residency_mode for c in consensus.changes] == [RESIDENT]
    assert consensus.changes[0].released_cache_bytes == 45 * GIB_BYTES


def test_mapped_stream_pricing_and_gb10_dit_promotion_on_cache_miss(monkeypatch):
    """Shared-pool pricing drops the PCIe pageable penalty, charges zero on
    page-cache hits, applies DISK_MISS_COST_MULTIPLIER on cache misses, and
    promotes the DiT under a tight GB10 budget without selecting coarse offload."""
    mgr = _PoolManager({0: 10, 1: 10, 2: 10, 3: 10}, {0: 10, 1: 10, 2: 4, 3: 0})
    common = dict(
        managers=[mgr],
        resident_layers=(0,),
        pinned_layers=((),),
        uses_per_streamed_layer=20,
        pageable_cost_multiplier=PAGEABLE_H2D_COST_MULTIPLIER,
    )
    assert _layerwise_transfer_work_bytes(**common) == 20 * 3 * 40
    assert _layerwise_transfer_work_bytes(**common, shared_memory_pool=True) == 20 * (
        6 + 10
    )
    assert (
        _layerwise_transfer_work_bytes(
            **common,
            shared_memory_pool=True,
            mapped_stream_cost_multiplier=DISK_MISS_COST_MULTIPLIER,
        )
        == 20 * (6 + 10) + 20 * DISK_MISS_COST_MULTIPLIER * 24
    )
    assert (
        _layerwise_streamed_mapped_bytes(
            managers=[mgr], resident_layers=(0,), layer_uses=((20, 20, 1, 1),)
        )
        == 20
    )
    assert (
        shared_pool_device_budget_bytes(
            available_host_bytes=93 * GIB_BYTES,
            reserved_device_bytes=0,
            streamed_mapped_bytes=50 * GIB_BYTES,
        )
        == 43 * GIB_BYTES
    )
    assert (
        shared_pool_mapped_stream_cost_multiplier(
            mapped_total_bytes=99 * GIB_BYTES,
            available_host_bytes=93 * GIB_BYTES,
            estimated_peak_bytes=10 * GIB_BYTES,
            allocated_device_bytes=2 * GIB_BYTES,
        )[0]
        == DISK_MISS_COST_MULTIPLIER
    )
    assert (
        shared_pool_mapped_stream_cost_multiplier(
            mapped_total_bytes=50 * GIB_BYTES,
            available_host_bytes=93 * GIB_BYTES,
            estimated_peak_bytes=10 * GIB_BYTES,
            allocated_device_bytes=2 * GIB_BYTES,
        )[0]
        == 0
    )

    monkeypatch.setattr(
        targets_mod, "_module_weight_bytes", lambda module: module.full_weight_bytes
    )
    modules = {
        "text_encoder": _PoolModule(
            {i: 45 * GIB_BYTES // 30 for i in range(30)}, 45 * GIB_BYTES
        ),
        "transformer": _PoolModule(
            {i: 50 * GIB_BYTES // 50 for i in range(50)}, 57 * GIB_BYTES
        ),
        "video_vae": _PoolModule(
            {i: 4 * GIB_BYTES // 8 for i in range(8)}, 4 * GIB_BYTES
        ),
    }
    request_ns = 291 * 10**9
    candidates = collect_residency_targets(
        modules=modules,
        residency_mode_of=lambda _: LAYERWISE_OFFLOAD,
        explicit_residency_mode_of=lambda _: None,
        custom_strategy_names=(),
        num_inference_steps=50,
        allow_host_pin_reallocation=False,
        pin_cpu_memory=False,
        used_components=set(modules),
        request_duration_ns=request_ns,
        shared_memory_pool=True,
        mapped_stream_cost_multiplier=DISK_MISS_COST_MULTIPLIER,
    )
    savings = estimate_candidate_latency_savings_ns(
        candidates=candidates,
        request_duration_ns=request_ns,
        stage_duration_ns={
            "encode": 46 * 10**9,
            "denoise": 200 * 10**9,
            "decode": 42 * 10**9,
        },
        component_stages={
            "text_encoder": ("encode",),
            "transformer": ("denoise",),
            "video_vae": ("decode",),
        },
    )
    phases = {
        "encode": ("text_encoder",),
        "denoise": ("transformer",),
        "decode": ("video_vae",),
    }
    plan = plan_auto_residency(
        reports=[
            RankResidencyReport(
                rank=0,
                budget_bytes=int(43.1 * GIB_BYTES),
                estimated_peak_bytes=int(9.4 * GIB_BYTES),
                estimated_peak_bytes_by_phase={
                    "encode": 3 * GIB_BYTES,
                    "denoise": int(9.4 * GIB_BYTES),
                    "decode": 7 * GIB_BYTES,
                },
                active_components_by_phase=phases,
                used_components_by_phase=phases,
                host_shares_device_pool=True,
                device_transition_allocated_bytes=11 * GIB_BYTES,
                host_transition_headroom_bytes=80 * GIB_BYTES,
                estimated_request_duration_ns=request_ns,
                candidate_latency_savings_ns=savings,
                candidates=candidates,
            )
        ]
    )
    chosen = {c.component_name: c.target_residency_mode for c in plan.changes}
    assert chosen.get("transformer") == RESIDENT
    assert "text_encoder" not in chosen


def test_shared_pool_stage_resident_cap_and_discrete_invariance(monkeypatch):
    """Shared-pool stage residency is limited to small (<=16 GiB), heavily
    reused (>=4 uses) components; discrete GPUs retain the full frontier."""
    monkeypatch.setattr(
        targets_mod, "_module_weight_bytes", lambda module: module.full_weight_bytes
    )
    modules = {
        "transformer": _PoolModule(
            {i: 2 * GIB_BYTES for i in range(10)}, 20 * GIB_BYTES
        ),
        "video_vae": _PoolModule({i: GIB_BYTES // 2 for i in range(8)}, 4 * GIB_BYTES),
        "audio_vae": _PoolModule({i: GIB_BYTES // 2 for i in range(8)}, 4 * GIB_BYTES),
    }
    layer_uses = {
        "transformer": {"layers": (50,) * 10},
        "video_vae": {"layers": (16,) * 8},
        "audio_vae": {"layers": (2,) * 8},
    }

    def _stage_layouts(*, shared: bool) -> dict[str, set[tuple[int, ...]]]:
        targets = collect_residency_targets(
            modules=modules,
            residency_mode_of=lambda _: LAYERWISE_OFFLOAD,
            explicit_residency_mode_of=lambda _: None,
            custom_strategy_names=(),
            num_inference_steps=50,
            allow_host_pin_reallocation=False,
            pin_cpu_memory=False,
            used_components=set(modules),
            layerwise_layer_uses=layer_uses,
            shared_memory_pool=shared,
        )
        layouts: dict[str, set[tuple[int, ...]]] = {}
        for t in targets:
            if (
                t.target_mode() == LAYERWISE_OFFLOAD
                and t.target_layerwise_resident_layers is not None
            ):
                layouts.setdefault(t.component_name, set()).add(
                    t.target_layerwise_resident_layers
                )
        return layouts

    shared_layouts = _stage_layouts(shared=True)
    assert shared_layouts == {
        "transformer": {(0,)},
        "audio_vae": {(0,)},
        "video_vae": {(0,), (8,)},
    }
    assert len(_stage_layouts(shared=False)["transformer"]) > 2


def test_shared_pool_host_pins_zero_budget_and_charged_to_device_phases(monkeypatch):
    """HostPinBudget.for_local_worker grants zero bytes on a shared pool and
    host pins count against device phases when host_shares_device_pool is True."""
    monkeypatch.setattr(
        type(current_platform),
        "device_shares_host_memory",
        classmethod(lambda cls: True),
    )
    assert host_memory_budget.HostPinBudget.for_local_worker(2).spendable_bytes == 0

    monkeypatch.setattr(
        type(current_platform),
        "device_shares_host_memory",
        classmethod(lambda cls: False),
    )
    monkeypatch.setattr(
        host_memory_budget, "host_memory_available_bytes", lambda: 64 * GIB_BYTES
    )
    assert host_memory_budget.HostPinBudget.for_local_worker(2).spendable_bytes > 0

    pageable = ResidencyTarget(
        component_name="transformer",
        residency_mode=LAYERWISE_OFFLOAD,
        target_residency_mode=LAYERWISE_OFFLOAD,
        target_resident_weight_bytes=5 * GIB_BYTES,
        h2d_bytes_per_request=10 * GIB_BYTES,
        target_layerwise_resident_layers=(5,),
        target_layerwise_pinned_layers=((),),
        target_device_weight_bytes=5 * GIB_BYTES,
        current_placement=True,
    )
    pinned = ResidencyTarget(
        component_name="transformer",
        residency_mode=LAYERWISE_OFFLOAD,
        target_residency_mode=LAYERWISE_OFFLOAD,
        target_resident_weight_bytes=5 * GIB_BYTES,
        h2d_bytes_per_request=11 * GIB_BYTES,
        target_layerwise_resident_layers=(5,),
        target_layerwise_pinned_layers=((0,),),
        pinned_host_delta_bytes=2 * GIB_BYTES,
        target_device_weight_bytes=5 * GIB_BYTES,
        target_pinned_host_bytes=2 * GIB_BYTES,
    )

    def _report(*, shared: bool) -> RankResidencyReport:
        return RankResidencyReport(
            rank=0,
            budget_bytes=100 * GIB_BYTES,
            estimated_peak_bytes=89 * GIB_BYTES,
            host_pin_capacity_bytes=10 * GIB_BYTES,
            host_shares_device_pool=shared,
            candidates=[pageable, pinned],
            estimated_request_duration_ns=10**9,
            candidate_latency_savings_ns={
                pageable.option_key(): 100_000_000,
                pinned.option_key(): 110_000_000,
            },
        )

    assert plan_auto_residency(reports=[_report(shared=False)]).changes == [pinned]
    assert plan_auto_residency(reports=[_report(shared=True)]).changes == []


def test_rc9_unified_memory_fits_all_resident_gb10_and_discrete_invariance(tmp_path):
    """RC-9: Unified-memory auto and speed size total weights (net of online
    AdaLN savings) consistently against available shared memory; discrete GPUs
    keep the 2x auto threshold."""
    h3_sizes = {
        "transformer": (int(61.73 * GIB_BYTES) // 2, int(61.73 * GIB_BYTES)),
        "text_encoder": (int(48.0 * GIB_BYTES) // 2, int(48.0 * GIB_BYTES)),
        "video_vae": (int(1.5 * GIB_BYTES) // 4, int(1.5 * GIB_BYTES)),
    }

    def _resolve(config, *, available_gib: float, shared: bool, mode: str, **kwargs):
        platform = _GB10Platform(available_gib=available_gib, shared_memory=shared)
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(args_module, "current_platform", platform),
            patch.object(auto_tune_module, "current_platform", platform),
            patch.object(video_config, "current_platform", platform),
            patch.object(image_config, "current_platform", platform),
            patch.object(
                image_config.torch.cuda, "get_device_name", lambda _i=0: "NVIDIA GB10"
            ),
            patch.object(
                auto_tune_module,
                "checkpoint_component_sizes",
                lambda *_a, **_kw: h3_sizes,
            ),
            patch.object(
                auto_tune_module,
                "dit_parameter_count",
                lambda *_a, **_kw: h3_sizes["transformer"][0],
            ),
        ):
            args = ServerArgs(
                model_path=str(tmp_path / "minimax-h3"),
                pipeline_config=config,
                performance_mode=mode,
                log_level="error",
                output_path=str(tmp_path / "outputs"),
                input_save_path=str(tmp_path / "inputs"),
                **kwargs,
            )
            return args, {
                n: args.residency_mode(n)
                for n in ("transformer", "text_encoder", "video_vae")
            }

    for mode in ("auto", "speed"):
        args, modes = _resolve(
            MiniMaxH3PipelineConfig(), available_gib=114.0, shared=True, mode=mode
        )
        assert args.minimax_h3_adaln_online is True
        assert set(modes.values()) == {RESIDENT}

        _, no_adaln = _resolve(
            MiniMaxH3PipelineConfig(),
            available_gib=114.0,
            shared=True,
            mode=mode,
            minimax_h3_adaln_online=False,
        )
        assert no_adaln["transformer"] == LAYERWISE_OFFLOAD
        assert no_adaln["text_encoder"] == LAYERWISE_OFFLOAD

        _, tight = _resolve(
            MiniMaxH3PipelineConfig(), available_gib=100.0, shared=True, mode=mode
        )
        assert tight["transformer"] == LAYERWISE_OFFLOAD
        assert tight["text_encoder"] == LAYERWISE_OFFLOAD

        _, img_fit = _resolve(
            MiniMaxH3ImagePipelineConfig(), available_gib=109.0, shared=True, mode=mode
        )
        assert (
            img_fit["transformer"] == RESIDENT and img_fit["text_encoder"] == RESIDENT
        )

        _, img_tight = _resolve(
            MiniMaxH3ImagePipelineConfig(), available_gib=105.0, shared=True, mode=mode
        )
        assert img_tight["text_encoder"] != RESIDENT

    _, discrete = _resolve(
        MiniMaxH3PipelineConfig(), available_gib=114.0, shared=False, mode="auto"
    )
    assert discrete["text_encoder"] == LAYERWISE_OFFLOAD


def test_shared_pool_cpu_allocator_defaults_preserve_explicit_env():
    """Shared-pool mimalloc defaults fill unset keys without overriding explicit
    caller values."""
    environ = {"MIMALLOC_PURGE_DELAY": "50"}
    assert apply_shared_pool_cpu_allocator_defaults(environ) == [
        "MIMALLOC_ALLOW_LARGE_OS_PAGES"
    ]
    assert environ == {
        "MIMALLOC_PURGE_DELAY": "50",
        "MIMALLOC_ALLOW_LARGE_OS_PAGES": SHARED_POOL_CPU_ALLOCATOR_DEFAULTS[
            "MIMALLOC_ALLOW_LARGE_OS_PAGES"
        ],
    }
    assert apply_shared_pool_cpu_allocator_defaults(environ) == []
