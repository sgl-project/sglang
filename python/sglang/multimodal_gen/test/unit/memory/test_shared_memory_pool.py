# SPDX-License-Identifier: Apache-2.0
"""Invariants for unified-memory shared-pool residency planning and startup sizing."""

from __future__ import annotations

import os
import threading
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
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
from sglang.multimodal_gen.runtime import platforms as platforms_mod
from sglang.multimodal_gen.runtime.loader import utils as loader_utils_mod
from sglang.multimodal_gen.runtime.managers import gpu_worker as gpu_worker_mod
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.managers.memory_managers.budget import (
    host as host_memory_budget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
    manager as layerwise_manager_mod,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
    mapped as mapped_weights_mod,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
    LayerwiseOffloadManager,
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
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
    SNAPSHOT_OFFLOAD,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.runtime import (
    plan_peak_vram_savings_bytes,
    prepare_runtime_report,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.targets import (
    _layerwise_streamed_mapped_bytes,
    _layerwise_transfer_work_bytes,
    collect_residency_targets,
    resolve_pending_layerwise_mapped_weights,
    shared_pool_device_budget_bytes,
    shared_pool_mapped_stream_cost_multiplier,
    shared_pool_reserve_streamed_cache,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    DISK_MISS_COST_MULTIPLIER,
    GIB_BYTES,
    PAGEABLE_H2D_COST_MULTIPLIER,
    DefaultWorkload,
    RankResidencyReport,
    ResidencyTarget,
    WarmupMemoryRecord,
)
from sglang.multimodal_gen.runtime.platforms.interface import Platform, PlatformEnum
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_module
from sglang.multimodal_gen.runtime.server_args import server_args as args_module
from sglang.multimodal_gen.runtime.server_args.auto_tune import (
    SHARED_POOL_CPU_ALLOCATOR_DEFAULTS,
    apply_shared_pool_cpu_allocator_defaults,
)
from sglang.multimodal_gen.test.unit.memory._helpers import _patch_fake_device


class _PoolManager:
    def __init__(
        self,
        layer_bytes: dict[int, int],
        mapped_bytes: dict[int, int] | None = None,
        *,
        direct_read: bool = False,
        resident_layers: int = 0,
    ) -> None:
        self.enabled = True
        self._configured = True
        self.num_layers = len(layer_bytes)
        self._layer_bytes = dict(layer_bytes)
        self._mapped_bytes = dict(layer_bytes if mapped_bytes is None else mapped_bytes)
        self.direct_read = direct_read
        self.resident_layers = resident_layers
        self.prefetch_size = 1
        self.residency_policy = "leading"
        self.pin_cpu_memory = False
        self.layers_attr_str = "layers"
        self.pin_budget = HostPinBudget(available_bytes=0, reserve_bytes=0)

    def offloaded_weight_bytes(self) -> int:
        return sum(self._layer_bytes.values())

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

    def cache_backed_mapped_layer_bytes(self) -> dict[int, int]:
        return {} if self.direct_read else dict(self._mapped_bytes)

    def direct_read_mapped_layer_bytes(self) -> dict[int, int]:
        return dict(self._mapped_bytes) if self.direct_read else {}

    def pinned_host_weight_bytes(self) -> int:
        return 0

    def pinnable_layer_indices(self) -> tuple[int, ...]:
        return ()

    def pinned_layer_indices(self) -> tuple[int, ...]:
        return ()

    def iter_cpu_weights(self):
        return ()


class _PoolModule(LayerwiseOffloadableModuleMixin, torch.nn.Module):
    def __init__(
        self,
        layer_bytes: dict[int, int],
        full_bytes: int,
        *,
        direct_read: bool = False,
        resident_layers: int = 0,
    ) -> None:
        torch.nn.Module.__init__(self)
        self.layerwise_offload_managers = [
            _PoolManager(
                layer_bytes,
                direct_read=direct_read,
                resident_layers=resident_layers,
            )
        ]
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


def _set_vma(
    vma_rows: list[tuple[int, int, bool]], start: int, end: int, backed: bool
) -> None:
    """Replace any overlapping fake /proc/self/maps rows with [start, end)."""
    vma_rows[:] = [row for row in vma_rows if row[1] <= start or row[0] >= end]
    vma_rows.append((start, end, backed))


def _make_mapped_offload_manager(
    monkeypatch,
    *,
    num_layers: int,
    vma_rows: list[tuple[int, int, bool]] | None = None,
    read_count: list[int] | None = None,
) -> tuple[LayerwiseOffloadManager, int, list[tuple[int, int, bool]], list[int]]:
    """Build a real LayerwiseOffloadManager backed by a controllable VMA table."""
    _patch_fake_device(monkeypatch)
    monkeypatch.setattr(
        layerwise_manager_mod, "host_copies_are_redundant", lambda: True
    )
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList(
        [torch.nn.Linear(8, 8, bias=False) for _ in range(num_layers)]
    )
    block_bytes = 8 * 8 * 4
    rows = [] if vma_rows is None else vma_rows
    for block in model.blocks:
        ptr = block.weight.untyped_storage().data_ptr()
        _set_vma(rows, ptr, ptr + block_bytes, True)
    reads = [0] if read_count is None else read_count

    def _fake_read_process_mappings():
        reads[0] += 1
        sorted_rows = sorted(rows)
        return (
            [r[0] for r in sorted_rows],
            [r[1] for r in sorted_rows],
            [r[2] for r in sorted_rows],
        )

    monkeypatch.setattr(
        loader_utils_mod, "_read_process_mappings", _fake_read_process_mappings
    )
    mgr = LayerwiseOffloadManager(
        model=model,
        layers_attr_str="blocks",
        num_layers=num_layers,
        enabled=True,
        pin_cpu_memory=False,
        pin_budget=HostPinBudget(available_bytes=0, reserve_bytes=0),
        prefetch_size=1,
    )
    return mgr, block_bytes, rows, reads


def _shared_pool_worker(
    modules: dict[str, object],
    *,
    residency_mode=None,
) -> GPUWorker:
    worker = GPUWorker.__new__(GPUWorker)
    worker.rank = 0
    worker.is_output_rank = True
    worker._auto_residency_reference_request_duration_ns = None
    worker._auto_residency_reference_probe_duration_ns = None
    worker._auto_residency_reference_peak_bytes = None
    worker._auto_residency_reference_phase_peaks = {}
    worker._auto_residency_reference_stage_duration_ns = {}
    worker._auto_residency_reference_component_stages = {}
    worker._auto_residency_repeated_components = set()
    worker._auto_residency_h2d_bandwidth = None
    worker._cached_default_workload = None
    worker._cached_default_workload_failed = False
    worker.pipeline = SimpleNamespace(
        modules=modules,
        stages=[],
        _stage_name_mapping={},
        component_residency_strategies={},
    )
    mode_fn = (
        (lambda _name: LAYERWISE_OFFLOAD) if residency_mode is None else residency_mode
    )
    pin_budget = HostPinBudget(available_bytes=0, reserve_bytes=0)
    worker.server_args = SimpleNamespace(
        num_gpus=1,
        nnodes=1,
        node_local_gpu_worker_count=1,
        node_rank=0,
        residency_mode=mode_fn,
        configured_residency_mode=mode_fn,
        explicit_residency_mode=lambda _name: None,
        component_residency_requirement=lambda _name: None,
        auto_residency_mode=lambda _name: None,
        ltx2_two_stage_device_mode=None,
        layerwise_tuning_for=lambda _name, *, dit_group: (
            0.0,
            0.0,
            "leading",
            "stage",
        ),
        is_layerwise_residency_policy_explicit=lambda _name, *, dit_group: False,
        pin_cpu_memory=False,
        host_pin_budget=lambda: pin_budget,
        component_quantizations=(),
        quantization=None,
        direct_gpu_weight_loading=False,
        nunchaku_config=None,
    )
    return worker


@contextmanager
def _shared_memory_pool_platform(shared: bool):
    """Override device_shares_host_memory on every bound current_platform instance.

    Using patch.object on each unique instance overrides any shadowed instance
    attribute left by earlier tests on pytest <9.2, covers modules whose
    current_platform binding diverged, and leaves instance __dict__ clean on exit.
    """
    seen: set[int] = set()
    with ExitStack() as stack:
        for module in (
            platforms_mod,
            gpu_worker_mod,
            targets_mod,
            host_memory_budget,
            layerwise_manager_mod,
            args_module,
            auto_tune_module,
        ):
            plat = module.current_platform
            if id(plat) in seen:
                continue
            seen.add(id(plat))
            stack.enter_context(
                patch.object(plat, "device_shares_host_memory", return_value=shared)
            )
        yield


@contextmanager
def _patch_shared_pool_worker_env(
    monkeypatch,
    *,
    available_host_bytes: int,
    reserved_device_bytes: int = 0,
    allocated_device_bytes: int = 2 * GIB_BYTES,
):
    device_module = SimpleNamespace(
        memory_reserved=lambda: reserved_device_bytes,
        memory_allocated=lambda: allocated_device_bytes,
        mem_get_info=lambda: (available_host_bytes, 128 * GIB_BYTES),
    )
    monkeypatch.setattr(
        gpu_worker_mod.torch, "get_device_module", lambda: device_module
    )
    monkeypatch.setattr(
        gpu_worker_mod,
        "physical_host_memory_available_bytes",
        lambda: available_host_bytes,
    )
    monkeypatch.setattr(
        gpu_worker_mod,
        "host_memory_available_bytes",
        lambda: available_host_bytes,
    )
    monkeypatch.setattr(
        gpu_worker_mod,
        "peek_global_component_residency_manager",
        lambda: None,
    )
    monkeypatch.setattr(
        gpu_worker_mod,
        "get_global_component_residency_manager",
        lambda *_a, **_kw: SimpleNamespace(component_use_dtypes=lambda *_a, **_kw: {}),
    )
    monkeypatch.setattr(
        targets_mod, "_module_weight_bytes", lambda module: module.full_weight_bytes
    )
    with _shared_memory_pool_platform(True):
        yield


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


def test_worker_report_reconciles_cache_reservation_credit_and_gb10_promotion(
    monkeypatch,
):
    """GPUWorker._build_auto_residency_report derives one per-component cache
    reservation map from observed layer uses (including repeated non-DiT video
    VAEs), deducts that exact sum from budget_bytes, credits the exact same
    bytes on promotion, and promotes the DiT under cache-miss pricing."""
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
            reserved_device_bytes=2 * GIB_BYTES,
        )
        == 95 * GIB_BYTES
    )
    assert shared_pool_reserve_streamed_cache(
        physical_budget_bytes=93 * GIB_BYTES,
        desirable_cache_bytes_by_component={"transformer": 50 * GIB_BYTES},
    ) == (43 * GIB_BYTES, {"transformer": 50 * GIB_BYTES})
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

    with _patch_shared_pool_worker_env(
        monkeypatch,
        available_host_bytes=93 * GIB_BYTES,
        reserved_device_bytes=0,
        allocated_device_bytes=2 * GIB_BYTES,
    ):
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
        phases = {
            "encode": ("text_encoder",),
            "denoise": ("transformer",),
            "decode": ("video_vae",),
        }
        workload = DefaultWorkload(
            width=1344, height=768, num_frames=124, num_inference_steps=50
        )
        record = WarmupMemoryRecord(
            width=1344,
            height=768,
            num_frames=124,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=int(9.4 * GIB_BYTES),
            peak_reserved_bytes=int(9.4 * GIB_BYTES),
            succeeded=True,
            phase_peak_allocated_bytes={
                "encode": 3 * GIB_BYTES,
                "denoise": int(9.4 * GIB_BYTES),
                "decode": 7 * GIB_BYTES,
            },
            phase_active_components=phases,
            phase_used_components=phases,
            layerwise_layer_uses={
                "text_encoder": {"layers": (1,) * 30},
                "transformer": {"layers": (50,) * 50},
                "video_vae": {"layers": (16,) * 8},
            },
            num_inference_steps=50,
            total_duration_ms=291_000.0,
            stage_duration_ms={
                "encode": 46_000.0,
                "denoise": 200_000.0,
                "decode": 42_000.0,
            },
        )
        worker = _shared_pool_worker(modules)
        report = worker._build_auto_residency_report(
            workload=workload, records=[record]
        )

        # Worker reserves BOTH the 50 GiB repeated DiT and the 4 GiB repeated video VAE.
        assert report.budget_bytes == (93 - 50 - 4) * GIB_BYTES
        permanent_by_name = {
            c.component_name: c
            for c in report.candidates
            if c.permanent_residency and c.target_mode() == RESIDENT
        }
        assert permanent_by_name["transformer"].released_cache_bytes == 50 * GIB_BYTES
        assert permanent_by_name["video_vae"].released_cache_bytes == 4 * GIB_BYTES
        assert permanent_by_name["text_encoder"].released_cache_bytes == 0

        plan = plan_auto_residency(
            reports=[
                msgspec.structs.replace(
                    report,
                    peak_allocation_limit_bytes=None,
                    phase_allocation_limit_bytes={},
                )
            ]
        )
        chosen = {c.component_name: c.target_residency_mode for c in plan.changes}
        assert chosen.get("transformer") == RESIDENT
        assert "text_encoder" not in chosen

        # Even with the worker's frozen initial allocation limit intact, a fully
        # mapped component whose released cache covers its weight promotes with zero
        # net allocation growth directly from the unmodified worker report.
        zero_growth_modules = dict(modules)
        zero_growth_modules["transformer"] = _PoolModule(
            {i: 50 * GIB_BYTES // 50 for i in range(50)}, 50 * GIB_BYTES
        )
        zero_growth_report = _shared_pool_worker(
            zero_growth_modules
        )._build_auto_residency_report(workload=workload, records=[record])
        zero_growth_plan = plan_auto_residency(reports=[zero_growth_report])
        zero_growth_chosen = {
            c.component_name: c.target_residency_mode for c in zero_growth_plan.changes
        }
        assert zero_growth_chosen.get("transformer") == RESIDENT
        assert "text_encoder" not in zero_growth_chosen

        # Without layer-use measurements, reservation and credit fall back identically
        # to the DiT predicate (0 reserved and 0 credited for the non-DiT video VAE).
        unmeasured_record = WarmupMemoryRecord(
            width=1344,
            height=768,
            num_frames=124,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=int(9.4 * GIB_BYTES),
            peak_reserved_bytes=int(9.4 * GIB_BYTES),
            succeeded=True,
            phase_peak_allocated_bytes=record.phase_peak_allocated_bytes,
            phase_active_components=phases,
            phase_used_components=phases,
            num_inference_steps=50,
        )
        unmeasured_report = _shared_pool_worker(modules)._build_auto_residency_report(
            workload=workload, records=[unmeasured_record]
        )
        assert unmeasured_report.budget_bytes == (93 - 50) * GIB_BYTES
        unmeasured_perm = {
            c.component_name: c
            for c in unmeasured_report.candidates
            if c.permanent_residency and c.target_mode() == RESIDENT
        }
        assert unmeasured_perm["transformer"].released_cache_bytes == 50 * GIB_BYTES
        assert unmeasured_perm["video_vae"].released_cache_bytes == 0


def test_shared_pool_direct_read_vs_page_cache_fallback(monkeypatch):
    """Active O_DIRECT mapped layers bypass page-cache reservations and credits
    and always pay disk I/O cost even when total mappings fit in RAM; falling
    back to page-cache mode restores cache reservation, credits, and hit pricing."""
    # 1. Real LayerwiseOffloadManager effective direct-read mode, runtime fallback,
    #    and dirty-store invalidation after a partial refit crosses the 8 GiB floor.
    mgr, block_bytes, _, _ = _make_mapped_offload_manager(monkeypatch, num_layers=3)
    assert mgr.mapped_layer_bytes() == {0: block_bytes, 1: block_bytes, 2: block_bytes}
    # Active O_DIRECT courier -> direct-read bucket, empty cache-backed bucket.
    mgr._mapped_courier = SimpleNamespace(
        direct_read=True,
        _direct_read_always=True,
        _broken=False,
        _ready=threading.Condition(),
        _results={},
    )
    assert mgr.mapped_layers_use_direct_read() is True
    assert mgr.direct_read_mapped_layer_bytes() == {
        0: block_bytes,
        1: block_bytes,
        2: block_bytes,
    }
    assert mgr.cache_backed_mapped_layer_bytes() == {}
    # Runtime O_DIRECT failure sets courier.direct_read = False -> page-cache fallback.
    mgr._mapped_courier.direct_read = False
    assert mgr.mapped_layers_use_direct_read() is False
    assert mgr.direct_read_mapped_layer_bytes() == {}
    assert mgr.cache_backed_mapped_layer_bytes() == {
        0: block_bytes,
        1: block_bytes,
        2: block_bytes,
    }
    # Partial refit crossing the direct-read size floor (10 GiB -> 6 GiB scaled
    # to 3 blocks -> 2 blocks against a 2.5-block floor) must immediately flip
    # mapped_layers_use_direct_read() to False even while the old O_DIRECT
    # courier is still attached before the next prefetch resets it.
    monkeypatch.setattr(layerwise_manager_mod.os, "O_DIRECT", 0x4000, raising=False)
    monkeypatch.setenv("SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ", "0")
    monkeypatch.setattr(
        mapped_weights_mod, "MAPPED_DIRECT_READ_MIN_BYTES", int(2.5 * block_bytes)
    )
    mgr._mapped_courier.direct_read = True
    assert mgr.mapped_layers_use_direct_read() is True
    assert mgr.update_cpu_weights({"blocks.0.weight": torch.full((8, 8), 5.0)}) == {
        "blocks.0.weight"
    }
    assert mgr._mapped_store_dirty is True
    assert mgr._mapped_courier is not None and mgr._mapped_courier.direct_read is True
    assert mgr.mapped_layers_use_direct_read() is False
    assert mgr.direct_read_mapped_layer_bytes() == {}
    assert mgr.cache_backed_mapped_layer_bytes() == {1: block_bytes, 2: block_bytes}
    # Pre-courier eligibility respects MAPPED_DIRECT_READ_MIN_BYTES and env disable.
    mgr._mapped_courier = None
    mgr._mapped_store_dirty = False
    monkeypatch.setattr(
        mapped_weights_mod, "MAPPED_DIRECT_READ_MIN_BYTES", 2 * block_bytes
    )
    assert mgr.mapped_layers_use_direct_read() is True
    monkeypatch.setenv("SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ", "1")
    assert mgr.mapped_layers_use_direct_read() is False

    # 2. Worker-level report with 50 GiB DiT + 4 GiB VAE fitting inside 93 GiB RAM.
    with _patch_shared_pool_worker_env(
        monkeypatch,
        available_host_bytes=93 * GIB_BYTES,
        reserved_device_bytes=0,
        allocated_device_bytes=2 * GIB_BYTES,
    ):
        workload = DefaultWorkload(
            width=1344, height=768, num_frames=124, num_inference_steps=50
        )
        phases = {"denoise": ("transformer",), "decode": ("video_vae",)}
        record = WarmupMemoryRecord(
            width=1344,
            height=768,
            num_frames=124,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=10 * GIB_BYTES,
            peak_reserved_bytes=10 * GIB_BYTES,
            succeeded=True,
            phase_peak_allocated_bytes={
                "denoise": 10 * GIB_BYTES,
                "decode": 6 * GIB_BYTES,
            },
            phase_active_components=phases,
            phase_used_components=phases,
            layerwise_layer_uses={
                "transformer": {"layers": (50,) * 50},
                "video_vae": {"layers": (16,) * 8},
            },
            num_inference_steps=50,
            total_duration_ms=250_000.0,
            stage_duration_ms={"denoise": 200_000.0, "decode": 40_000.0},
        )

        # Active O_DIRECT on the 50 GiB DiT, cache-backed on the 4 GiB VAE.
        direct_modules = {
            "transformer": _PoolModule(
                {i: GIB_BYTES for i in range(50)}, 50 * GIB_BYTES, direct_read=True
            ),
            "video_vae": _PoolModule(
                {i: GIB_BYTES // 2 for i in range(8)},
                4 * GIB_BYTES,
                direct_read=False,
            ),
        }
        direct_report = _shared_pool_worker(
            direct_modules
        )._build_auto_residency_report(workload=workload, records=[record])
        # Only the 4 GiB cache-backed VAE is reserved; 50 GiB O_DIRECT DiT is NOT reserved.
        assert direct_report.budget_bytes == (93 - 4) * GIB_BYTES
        direct_dit = next(
            c
            for c in direct_report.candidates
            if c.component_name == "transformer" and c.permanent_residency
        )
        assert direct_dit.released_cache_bytes == 0
        assert (
            direct_dit.h2d_bytes_per_request
            == 50 * DISK_MISS_COST_MULTIPLIER * 50 * GIB_BYTES
        )
        direct_plan = plan_auto_residency(
            reports=[
                msgspec.structs.replace(
                    direct_report,
                    peak_allocation_limit_bytes=None,
                    phase_allocation_limit_bytes={},
                )
            ]
        )
        assert any(
            c.component_name == "transformer" and c.target_mode() == RESIDENT
            for c in direct_plan.changes
        )

        # Fallback to page-cache mode: 54 GiB fits in 85 GiB cache capacity -> 0x hit,
        # both 50 GiB DiT and 4 GiB VAE reserved and credited identically.
        fallback_modules = {
            "transformer": _PoolModule(
                {i: GIB_BYTES for i in range(50)}, 50 * GIB_BYTES, direct_read=False
            ),
            "video_vae": _PoolModule(
                {i: GIB_BYTES // 2 for i in range(8)},
                4 * GIB_BYTES,
                direct_read=False,
            ),
        }
        fallback_report = _shared_pool_worker(
            fallback_modules
        )._build_auto_residency_report(workload=workload, records=[record])
        assert fallback_report.budget_bytes == (93 - 54) * GIB_BYTES
        fallback_dit = next(
            c
            for c in fallback_report.candidates
            if c.component_name == "transformer" and c.permanent_residency
        )
        assert fallback_dit.released_cache_bytes == 50 * GIB_BYTES
        # Page-cache hit: streamed mapped cost is 0 (coarse offload is 1x H2D + 1x D2H).
        assert fallback_dit.h2d_bytes_per_request == 2 * 50 * GIB_BYTES


def test_shared_pool_oversized_mapping_recovery_keeps_disk_streaming_feasible(
    monkeypatch,
):
    """When a cache-backed streamed mapping exceeds available RAM (50 GiB DiT
    on a 44 GiB shared pool), the worker keeps the physical allocation budget
    non-zero, caps released_cache_bytes at actual reservation (0), and leaves
    disk-backed streaming placements feasible during OOM recovery."""
    with _patch_shared_pool_worker_env(
        monkeypatch,
        available_host_bytes=44 * GIB_BYTES,
        reserved_device_bytes=0,
        allocated_device_bytes=2 * GIB_BYTES,
    ):
        workload = DefaultWorkload(
            width=1344, height=768, num_frames=124, num_inference_steps=50
        )
        phases = {"denoise": ("transformer",)}

        # 1. Pure disk-backed streaming (50 GiB mapped DiT > 44 GiB physical pool).
        streamed_modules = {
            "transformer": _PoolModule(
                {i: GIB_BYTES for i in range(50)},
                50 * GIB_BYTES,
                direct_read=False,
                resident_layers=0,
            )
        }
        streamed_record = WarmupMemoryRecord(
            width=1344,
            height=768,
            num_frames=124,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=12 * GIB_BYTES,
            peak_reserved_bytes=12 * GIB_BYTES,
            succeeded=True,
            phase_peak_allocated_bytes={"denoise": 12 * GIB_BYTES},
            phase_active_components=phases,
            phase_used_components=phases,
            layerwise_layer_uses={"transformer": {"layers": (50,) * 50}},
            num_inference_steps=50,
        )
        report = _shared_pool_worker(streamed_modules)._build_auto_residency_report(
            workload=workload, records=[streamed_record]
        )
        assert report.budget_bytes == 44 * GIB_BYTES
        perm_dit = next(
            c
            for c in report.candidates
            if c.component_name == "transformer" and c.permanent_residency
        )
        assert perm_dit.released_cache_bytes == 0
        assert (
            perm_dit.h2d_bytes_per_request
            == 50 * DISK_MISS_COST_MULTIPLIER * 50 * GIB_BYTES
        )
        plan = plan_auto_residency(reports=[report])
        assert plan.skip_reason is None
        assert plan.changes == []

        # 2. Recovery from OOM when 20 layers were held resident (peak 36 GiB, OOM at
        #    45 GiB on 44 GiB pool): demoting to 0 resident layers (disk-backed
        #    streaming) remains feasible and frees 20 GiB.
        partial_modules = {
            "transformer": _PoolModule(
                {i: GIB_BYTES for i in range(50)},
                50 * GIB_BYTES,
                direct_read=False,
                resident_layers=20,
            )
        }
        partial_record = WarmupMemoryRecord(
            width=1344,
            height=768,
            num_frames=124,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=32 * GIB_BYTES,
            peak_reserved_bytes=32 * GIB_BYTES,
            succeeded=True,
            phase_peak_allocated_bytes={"denoise": 32 * GIB_BYTES},
            phase_active_components=phases,
            phase_used_components=phases,
            layerwise_layer_uses={"transformer": {"layers": (50,) * 50}},
            num_inference_steps=50,
        )
        raw_recovery = _shared_pool_worker(
            partial_modules
        )._build_auto_residency_report(
            workload=workload,
            records=[partial_record],
            minimum_device_need_bytes=45 * GIB_BYTES,
        )
        assert raw_recovery.budget_bytes == 44 * GIB_BYTES
        recovery_report = prepare_runtime_report(
            raw_recovery,
            calibrated_residents=frozenset(),
            measured_need_bytes=45 * GIB_BYTES,
            required_savings_bytes=6 * GIB_BYTES,
            constrained_phases=frozenset({"denoise"}),
        )
        recovery_plan = plan_auto_residency(reports=[recovery_report])
        assert recovery_plan.skip_reason is None
        assert len(recovery_plan.changes) == 1
        assert recovery_plan.changes[0].target_mode() == LAYERWISE_OFFLOAD
        assert recovery_plan.changes[0].target_layerwise_resident_layers == (0,)
        assert (
            plan_peak_vram_savings_bytes(
                recovery_report,
                recovery_plan,
                constrained_phases=frozenset({"denoise"}),
            )
            >= 6 * GIB_BYTES
        )

        # 3. Optional cache reservation must also protect measured allocator
        #    headroom (peak_reserved - peak_allocated = 5 GiB). With 44 GiB pool,
        #    36 GiB measured need, 4 GiB VRAM reserve, and 5 GiB allocator overhead,
        #    a 4 GiB VAE cache fits only before the allocator correction; reserving
        #    it would shrink budget to 40 GiB and reject a feasible 2 GiB demotion.
        alloc_modules = {
            "transformer": _PoolModule(
                {i: GIB_BYTES for i in range(10)},
                10 * GIB_BYTES,
                direct_read=True,
                resident_layers=2,
            ),
            "video_vae": _PoolModule(
                {i: GIB_BYTES // 2 for i in range(8)},
                4 * GIB_BYTES,
                direct_read=False,
                resident_layers=0,
            ),
        }
        alloc_phases = {"denoise": ("transformer",), "decode": ("video_vae",)}
        alloc_record = WarmupMemoryRecord(
            width=1344,
            height=768,
            num_frames=124,
            baseline_allocated_bytes=2 * GIB_BYTES,
            peak_allocated_bytes=30 * GIB_BYTES,
            peak_reserved_bytes=35 * GIB_BYTES,
            succeeded=True,
            phase_peak_allocated_bytes={
                "denoise": 30 * GIB_BYTES,
                "decode": 6 * GIB_BYTES,
            },
            phase_active_components=alloc_phases,
            phase_used_components=alloc_phases,
            layerwise_layer_uses={
                "transformer": {"layers": (50,) * 10},
                "video_vae": {"layers": (16,) * 8},
            },
            num_inference_steps=50,
        )
        raw_alloc = _shared_pool_worker(alloc_modules)._build_auto_residency_report(
            workload=workload,
            records=[alloc_record],
            minimum_device_need_bytes=36 * GIB_BYTES,
        )
        assert raw_alloc.planning_headroom_correction_bytes == 5 * GIB_BYTES
        assert raw_alloc.budget_bytes == 44 * GIB_BYTES
        vae_perm = next(
            c
            for c in raw_alloc.candidates
            if c.component_name == "video_vae" and c.permanent_residency
        )
        assert vae_perm.released_cache_bytes == 0
        alloc_recovery = prepare_runtime_report(
            raw_alloc,
            calibrated_residents=frozenset(),
            measured_need_bytes=36 * GIB_BYTES,
            required_savings_bytes=1 * GIB_BYTES,
            constrained_phases=frozenset({"denoise"}),
        )
        alloc_plan = plan_auto_residency(reports=[alloc_recovery])
        assert alloc_plan.skip_reason is None
        assert len(alloc_plan.changes) == 1
        assert alloc_plan.changes[0].component_name == "transformer"
        assert alloc_plan.changes[0].target_layerwise_resident_layers == (0,)
        assert (
            plan_peak_vram_savings_bytes(
                alloc_recovery,
                alloc_plan,
                constrained_phases=frozenset({"denoise"}),
            )
            >= 1 * GIB_BYTES
        )


def test_shared_pool_demoting_resident_without_managers_reports_no_fake_savings(
    monkeypatch,
):
    """Demoting a resident component with no layerwise managers (e.g. a newly
    all-resident Z-Image-Turbo encoder) to pageable CPU or unconfigured
    layerwise offload leaves anonymous weights in the same physical pool and
    must not report fake physical pool savings under denoise pressure."""

    class _ResidentEncoder(LayerwiseOffloadableModuleMixin, torch.nn.Module):
        layer_names = ["layers"]

        def __init__(self, weight_bytes: int) -> None:
            torch.nn.Module.__init__(self)
            self.layerwise_offload_managers = []
            self.layers = torch.nn.ModuleList(
                [torch.nn.Linear(16, 16, bias=False) for _ in range(4)]
            )
            self.full_weight_bytes = weight_bytes

    encoder_bytes = int(7.5 * GIB_BYTES)
    encoder = _ResidentEncoder(encoder_bytes)
    monkeypatch.setattr(
        targets_mod, "_module_weight_bytes", lambda _module: encoder_bytes
    )
    monkeypatch.setattr(
        targets_mod,
        "estimate_layer_weight_bytes",
        lambda layers: {i: encoder_bytes // len(layers) for i in range(len(layers))},
    )

    def _collect(shared: bool) -> list[ResidencyTarget]:
        return collect_residency_targets(
            modules={"text_encoder": encoder},
            residency_mode_of=lambda _: RESIDENT,
            explicit_residency_mode_of=lambda _: None,
            custom_strategy_names=(),
            num_inference_steps=8,
            allow_host_pin_reallocation=False,
            layerwise_tuning_of=lambda _name, _dit: (1.0, 0.0, "leading", "stage"),
            pin_cpu_memory=False,
            used_components={"text_encoder"},
            shared_memory_pool=shared,
        )

    shared_targets = _collect(shared=True)
    coarse = next(t for t in shared_targets if t.target_mode() == COMPONENT_OFFLOAD)
    assert coarse.device_transition_delta_bytes == 0
    assert coarse.inactive_device_delta_bytes == 0
    assert coarse.present_device_delta_bytes == 0
    assert coarse.active_device_delta_bytes == 0

    virtual_lw = [t for t in shared_targets if t.target_mode() == LAYERWISE_OFFLOAD]
    assert virtual_lw
    for target in virtual_lw:
        assert (
            target.device_transition_delta_bytes + target.pinned_host_delta_bytes >= 0
        )
        assert target.inactive_device_delta_bytes + target.pinned_host_delta_bytes >= 0
        assert target.present_device_delta_bytes + target.pinned_host_delta_bytes >= 0
        assert target.active_device_delta_bytes + target.pinned_host_delta_bytes >= 0

    def _solve_under_denoise_pressure(shared: bool):
        raw = RankResidencyReport(
            rank=0,
            budget_bytes=28 * GIB_BYTES,
            estimated_peak_bytes=26 * GIB_BYTES,
            estimated_peak_bytes_by_phase={
                "encode": 18 * GIB_BYTES,
                "denoise": 26 * GIB_BYTES,
            },
            active_components_by_phase={
                "encode": ("text_encoder",),
                "denoise": ("text_encoder", "transformer"),
            },
            used_components_by_phase={
                "encode": ("text_encoder",),
                "denoise": ("transformer",),
            },
            host_shares_device_pool=shared,
            host_transition_headroom_bytes=32 * GIB_BYTES,
            candidates=_collect(shared=shared),
        )
        runtime_report = prepare_runtime_report(
            raw,
            calibrated_residents=frozenset({"text_encoder"}),
            measured_need_bytes=30 * GIB_BYTES,
            required_savings_bytes=5 * GIB_BYTES,
            constrained_phases=frozenset({"denoise"}),
        )
        plan = plan_auto_residency(reports=[runtime_report])
        savings = (
            plan_peak_vram_savings_bytes(
                runtime_report, plan, constrained_phases=frozenset({"denoise"})
            )
            if plan.skip_reason is None
            else 0
        )
        return plan, savings

    shared_plan, shared_savings = _solve_under_denoise_pressure(shared=True)
    assert shared_plan.skip_reason is not None or not shared_plan.changes
    assert shared_savings == 0

    discrete_plan, discrete_savings = _solve_under_denoise_pressure(shared=False)
    assert discrete_plan.skip_reason is None
    assert len(discrete_plan.changes) == 1
    assert discrete_plan.changes[0].target_mode() in (
        COMPONENT_OFFLOAD,
        SNAPSHOT_OFFLOAD,
    )
    assert discrete_savings == encoder_bytes


def test_refitting_mapped_weights_drops_file_backed_accounting(monkeypatch):
    """Refitting mapped weights defers /proc/self/maps classification to lazy
    query time: zero map reads during update_cpu_weights, one shared snapshot
    across managers at query time, accurate cross-manager and anonymous->GPU->disk
    VA reuse, and preserved async courier streaming after full anonymous refit."""
    mgr, block_bytes, vma_rows, read_count = _make_mapped_offload_manager(
        monkeypatch, num_layers=2
    )
    reads_after_init = read_count[0]
    assert mgr.mapped_layer_bytes() == {0: block_bytes, 1: block_bytes}
    assert read_count[0] == reads_after_init

    # Anonymous CPU replacement performs zero /proc/self/maps reads during the
    # update and resolves lazily once at query time.
    anon = torch.full((8, 8), 2.0)
    anon_ptr = anon.untyped_storage().data_ptr()
    _set_vma(vma_rows, anon_ptr, anon_ptr + block_bytes, False)
    assert mgr.update_cpu_weights({"blocks.0.weight": anon}) == {"blocks.0.weight"}
    assert read_count[0] == reads_after_init
    assert mgr.mapped_layer_bytes() == {1: block_bytes}
    assert read_count[0] == reads_after_init + 1
    assert mgr.mapped_layer_bytes() == {1: block_bytes}
    assert read_count[0] == reads_after_init + 1

    # Non-CPU update allocates a manager-owned host buffer and drops layer 1
    # with zero /proc/self/maps reads.
    class _FakeGpuWeight:
        def __init__(self, data: torch.Tensor) -> None:
            self._data = data
            self.shape = data.shape
            self.dtype = data.dtype
            self.device = SimpleNamespace(type="cuda")

        def detach(self):
            return self

        def is_contiguous(self) -> bool:
            return True

    reads_before_gpu = read_count[0]
    gpu_src = torch.full((8, 8), 3.0)
    monkeypatch.setattr(mgr, "_issue_host_copy", lambda dst, src: dst.copy_(src._data))
    assert mgr.update_cpu_weights({"blocks.1.weight": _FakeGpuWeight(gpu_src)}) == {
        "blocks.1.weight"
    }
    assert mgr.cpu_weight_is_writable("blocks.1.weight")
    assert mgr.mapped_layer_bytes() == {}
    assert read_count[0] == reads_before_gpu
    assert mgr._file_backed_mapped_bytes == 0
    assert mgr.cache_backed_mapped_layer_bytes() == {}
    assert mgr.direct_read_mapped_layer_bytes() == {}

    # Even after the last file-backed mapping is replaced by anonymous/owned
    # tensors, nonblocking prefetch still ships asynchronously through the
    # courier thread (with direct_read disabled).
    try:
        mgr.release_layer(0, force=True)
        mgr.prefetch_layer(0, non_blocking=True)
        assert mgr._mapped_courier is not None
        assert mgr._mapped_courier.direct_read is False
        assert 0 in mgr._courier_inflight
        mgr._collect_mapped_layer(0)
        assert torch.equal(mgr.model.blocks[0].weight.data, anon)
    finally:
        if mgr._mapped_courier is not None:
            mgr._mapped_courier.close()
            mgr._mapped_courier = None

    # Cross-manager VA reuse (e.g., FLUX transformer_blocks + single_transformer_blocks):
    # mgr_a releases a file-backed VMA via GPU refit; kernel hands that exact VA
    # to an anonymous CPU tensor updated into mgr_b without an intervening prefetch.
    shared_vmas: list[tuple[int, int, bool]] = []
    shared_reads = [0]
    mgr_a, fresh_bytes, _, _ = _make_mapped_offload_manager(
        monkeypatch, num_layers=1, vma_rows=shared_vmas, read_count=shared_reads
    )
    mgr_b, _, _, _ = _make_mapped_offload_manager(
        monkeypatch, num_layers=1, vma_rows=shared_vmas, read_count=shared_reads
    )
    old_start, old_end, _ = shared_vmas[0]
    reused_anon = mgr_a._mapped_cpu_weights[0]["blocks.0.weight"].view(8, 8)
    monkeypatch.setattr(
        mgr_a, "_issue_host_copy", lambda dst, src: dst.copy_(src._data)
    )
    reads_before_cross = shared_reads[0]
    assert mgr_a.update_cpu_weights(
        {"blocks.0.weight": _FakeGpuWeight(torch.full((8, 8), 4.0))}
    ) == {"blocks.0.weight"}
    # Kernel unmaps mgr_a's released shard VMA and reuses that VA for an
    # anonymous CPU allocation passed to mgr_b (no prefetch on either manager).
    _set_vma(shared_vmas, old_start, old_end, False)
    assert mgr_b.update_cpu_weights({"blocks.0.weight": reused_anon}) == {
        "blocks.0.weight"
    }
    assert shared_reads[0] == reads_before_cross

    class _MultiManagerModule(LayerwiseOffloadableModuleMixin, torch.nn.Module):
        def __init__(self, managers) -> None:
            torch.nn.Module.__init__(self)
            self.layerwise_offload_managers = list(managers)

    resolve_pending_layerwise_mapped_weights(
        {"transformer": _MultiManagerModule([mgr_a, mgr_b])}
    )
    assert shared_reads[0] == reads_before_cross + 1
    assert mgr_a.mapped_layer_bytes() == {}
    assert mgr_b.mapped_layer_bytes() == {}
    assert mgr_b._file_backed_mapped_bytes == 0
    assert shared_reads[0] == reads_before_cross + 1

    # Anonymous -> GPU -> disk VA reuse WITHOUT an intervening prefetch:
    # 1) Anonymous CPU refit resolves as anonymous at VA [arena_start, arena_end).
    # 2) GPU refit replaces and frees it (_mapped_store_dirty remains True).
    # 3) Disk refit maps a new file-backed shard at that EXACT SAME VA.
    # Lazy query-time resolution must classify the new shard as file-backed!
    monkeypatch.setattr(
        mgr_b, "_issue_host_copy", lambda dst, src: dst.copy_(src._data)
    )
    reusable_buf = torch.full((8, 8), 5.0)
    reusable_ptr = reusable_buf.untyped_storage().data_ptr()
    _set_vma(shared_vmas, reusable_ptr, reusable_ptr + fresh_bytes, False)
    assert mgr_b.update_cpu_weights({"blocks.0.weight": reusable_buf}) == {
        "blocks.0.weight"
    }
    assert mgr_b.mapped_layer_bytes() == {}
    assert mgr_b.update_cpu_weights(
        {"blocks.0.weight": _FakeGpuWeight(torch.full((8, 8), 6.0))}
    ) == {"blocks.0.weight"}
    assert mgr_b._mapped_store_dirty is True
    # Kernel maps a new checkpoint shard into the freed VA with no prefetch.
    _set_vma(shared_vmas, reusable_ptr, reusable_ptr + fresh_bytes, True)
    reads_before_disk = shared_reads[0]
    assert mgr_b.update_cpu_weights({"blocks.0.weight": reusable_buf}) == {
        "blocks.0.weight"
    }
    assert shared_reads[0] == reads_before_disk
    assert mgr_b.mapped_layer_bytes() == {0: fresh_bytes}
    assert shared_reads[0] == reads_before_disk + 1
    assert mgr_b._file_backed_mapped_bytes == fresh_bytes

    # Streaming 20-parameter CPU refit performs zero /proc/self/maps reads
    # during updates and at most one fresh read at query time.
    arena = torch.full((20, 8, 8), 7.0)
    arena_ptr = arena.untyped_storage().data_ptr()
    _set_vma(shared_vmas, arena_ptr, arena_ptr + arena.numel() * 4, False)
    reads_before_stream = shared_reads[0]
    for i in range(20):
        assert mgr_b.update_cpu_weights({"blocks.0.weight": arena[i]}) == {
            "blocks.0.weight"
        }
    assert shared_reads[0] == reads_before_stream
    assert mgr_b.mapped_layer_bytes() == {}
    assert shared_reads[0] == reads_before_stream + 1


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


def test_shared_pool_host_pins_zero_budget_and_charged_to_device_phases(
    monkeypatch, tmp_path
):
    """HostPinBudget and ServerArgs.host_pin_budget() grant zero bytes on a
    shared pool, and host pins count against device phases when
    host_shares_device_pool is True."""
    with _shared_memory_pool_platform(True):
        shared_budget = HostPinBudget(node_local_ranks=2)
        assert shared_budget.spendable_bytes == 0
        assert shared_budget.planning_capacity_bytes == 0
        shared_args = ServerArgs(
            model_path=str(tmp_path / "dummy"),
            pipeline_config=MiniMaxH3PipelineConfig(),
            performance_mode="manual",
            log_level="error",
            output_path=str(tmp_path / "outputs"),
            input_save_path=str(tmp_path / "inputs"),
        )
        assert shared_args.host_pin_budget().spendable_bytes == 0
        assert shared_args.host_pin_budget().planning_capacity_bytes == 0

    with _shared_memory_pool_platform(False):
        monkeypatch.setattr(
            host_memory_budget, "host_memory_available_bytes", lambda: 64 * GIB_BYTES
        )
        discrete_budget = HostPinBudget(node_local_ranks=2)
        assert discrete_budget.spendable_bytes > 0
        assert discrete_budget.planning_capacity_bytes > 0
        discrete_args = ServerArgs(
            model_path=str(tmp_path / "dummy"),
            pipeline_config=MiniMaxH3PipelineConfig(),
            performance_mode="manual",
            log_level="error",
            output_path=str(tmp_path / "outputs"),
            input_save_path=str(tmp_path / "inputs"),
        )
        assert discrete_args.host_pin_budget().spendable_bytes > 0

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
    """Unified-memory auto and speed size total weights (net of online AdaLN
    savings) against cgroup-bounded available shared memory; discrete GPUs
    keep the 2x auto threshold."""
    h3_sizes = {
        "transformer": (int(61.73 * GIB_BYTES) // 2, int(61.73 * GIB_BYTES)),
        "text_encoder": (int(48.0 * GIB_BYTES) // 2, int(48.0 * GIB_BYTES)),
        "video_vae": (int(1.5 * GIB_BYTES) // 4, int(1.5 * GIB_BYTES)),
    }

    def _resolve(
        config,
        *,
        available_gib: float,
        shared: bool,
        mode: str,
        cgroup_available_gib: float | None = None,
        **kwargs,
    ):
        platform = _GB10Platform(available_gib=available_gib, shared_memory=shared)
        cgroup_cap = (
            None
            if cgroup_available_gib is None
            else (int(cgroup_available_gib * GIB_BYTES), 0)
        )
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(args_module, "current_platform", platform),
            patch.object(auto_tune_module, "current_platform", platform),
            patch.object(video_config, "current_platform", platform),
            patch.object(image_config, "current_platform", platform),
            patch.object(
                host_memory_budget.psutil,
                "virtual_memory",
                lambda: SimpleNamespace(available=int(available_gib * GIB_BYTES)),
            ),
            patch.object(
                host_memory_budget,
                "cgroup_memory_limit_bytes",
                lambda *a, **kw: cgroup_cap,
            ),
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

        # Host reports 114 GiB while container cgroup allows only 80 GiB:
        # neither all-resident startup nor fallback thresholds may exceed 80 GiB.
        _, cgroup_capped = _resolve(
            MiniMaxH3PipelineConfig(),
            available_gib=114.0,
            cgroup_available_gib=80.0,
            shared=True,
            mode=mode,
        )
        assert cgroup_capped["transformer"] == LAYERWISE_OFFLOAD
        assert cgroup_capped["text_encoder"] == LAYERWISE_OFFLOAD

        _, img_cgroup_capped = _resolve(
            MiniMaxH3ImagePipelineConfig(),
            available_gib=114.0,
            cgroup_available_gib=80.0,
            shared=True,
            mode=mode,
        )
        assert img_cgroup_capped["text_encoder"] != RESIDENT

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
