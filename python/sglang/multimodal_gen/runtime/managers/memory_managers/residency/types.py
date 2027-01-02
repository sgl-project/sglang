# SPDX-License-Identifier: Apache-2.0
"""Workload records, placement budgets and plan types shared by the residency passes."""

from __future__ import annotations

import msgspec

from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
    SNAPSHOT_OFFLOAD,
)

GIB_BYTES = 1024**3

# Activation memory rarely scales perfectly linearly with workload units;
# pad the extrapolated activation part before checking the budget.
ACTIVATION_EXTRAPOLATION_MARGIN = 1.2
# A target-shape measurement plus the mandatory post-placement warmup justifies
# a tighter reserve than an extrapolated estimate. Both retain an absolute
# floor for allocator slack, shape variance, and CUDA graph or compile pools.
MEASURED_VRAM_RESERVE_FRACTION = 0.05
EXTRAPOLATED_VRAM_RESERVE_FRACTION = 0.10
MIN_VRAM_RESERVE_BYTES = 4 * GIB_BYTES
# A failed or not-yet-run target workload still needs a useful activation
# allowance on small cards. Three GiB covered the measured image-model decode
# and denoise gap without applying the datacenter-card 4 GiB floor verbatim.
MIN_UNCALIBRATED_VRAM_RESERVE_BYTES = 3 * GIB_BYTES
# The absolute floor is sized for datacenter cards, where either fraction can
# dominate. On a 12 GiB card a flat 4 GiB would fence off a third of the device,
# so cap the floor as a share of what is actually there.
MAX_VRAM_RESERVE_FRACTION = 0.20
MAX_MEASURED_VRAM_RESERVE_FRACTION = 0.10

# The transfer model ranks feasible placements; the post-adjustment warmup is
# the authority on whether a selected placement actually helped. Do not apply
# a request-duration-relative utility tolerance here: on long video requests it
# can hide an entire encoder transfer and leave useful VRAM idle.
ESTIMATED_PINNED_H2D_BYTES_PER_SECOND = 24 * GIB_BYTES
# Pageable CUDA copies first stage through an internal pinned buffer and do not
# overlap layer compute like the explicit pinned path. H200 measurements put
# their effective layer-streaming cost near 3x the pinned path.
PAGEABLE_H2D_COST_MULTIPLIER = 3
# Mapped layer streamed from an overflowing page cache falls back to drive
# reads (~1 GiB/s vs 24 GiB/s assumed for pinned H2D).
DISK_MISS_COST_MULTIPLIER = 24
# Shared-pool stage-resident sets re-arm from their mapping on every request;
# offer them only for small, heavily reused components.
SHARED_POOL_STAGE_RESIDENT_MAX_BYTES = 16 * GIB_BYTES
SHARED_POOL_STAGE_RESIDENT_MIN_USES = 4
# Minimum exposed share of a pinned streamed layer's H2D time even when layer
# compute exceeds H2D, accounting for PCIe/HBM contention, event sync, and hooks.
OVERLAPPED_LAYER_RESIDUAL_FRACTION = 0.20
AUTO_PLACEMENT_LATENCY_TOLERANCE_NS = 0
# Allow normal measurement noise, but undo a round whose same-shape probe wall
# time is materially slower than the original layout.
MIN_POST_ADJUSTMENT_REGRESSION_NS = 5_000_000_000
POST_ADJUSTMENT_REGRESSION_FRACTION = 0.15

# Layerwise residency is a startup-time search, not an exhaustive knapsack
# benchmark. Large heterogeneous models can otherwise create millions of
# measured resident/HostPin combinations and miss the server startup timeout
# before the optimizer runs. Keep a deterministic, resource-safe sampling of
# the frontier; every retained state still uses its exact byte accounting.
MAX_LAYERWISE_RESIDENT_TARGETS = 64
MAX_LAYERWISE_POLICY_TARGETS = 64
MAX_LAYERWISE_PIN_TARGETS = 64
MAX_LAYERWISE_COMPONENT_TARGETS = 4096

PLACEMENT_STATUS_CACHE_HIT = "cache_hit"
PLACEMENT_STATUS_CACHE_MISS = "cache_miss"
PLACEMENT_STATUS_SKIPPED = "skipped"
PLACEMENT_STATUS_ADJUSTED = "adjusted"
PLACEMENT_STATUS_VALIDATED = "validated"
PLACEMENT_STATUS_ROLLED_BACK = "rolled_back"
PLACEMENT_STATUS_ROLLBACK_FAILED = "rollback_failed"


class AutoResidencyRollbackError(RuntimeError):
    """An adjustment failed and undoing its applied part also failed.

    The rank is in a mixed residency state that only a restart fixes; callers
    must abort startup instead of continuing on a half-rolled-back replica.
    """


def describe_error(error: BaseException) -> str:
    """Never-empty error text (str(AssertionError()) is "" and would be
    dropped by any truthiness filter)."""
    text = str(error)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


class H2DBandwidth(msgspec.Struct, frozen=True):
    """Host-to-device copy rates for the transfer model.

    The defaults are the constants above, used until a measurement from
    ``measure_h2d_bandwidth`` is passed in.
    """

    pinned_bytes_per_second: float = ESTIMATED_PINNED_H2D_BYTES_PER_SECOND
    pageable_bytes_per_second: float = (
        ESTIMATED_PINNED_H2D_BYTES_PER_SECOND / PAGEABLE_H2D_COST_MULTIPLIER
    )

    def pageable_cost_multiplier(self) -> float:
        """Pinned-copy work of one pageable byte."""
        return self.pinned_bytes_per_second / self.pageable_bytes_per_second

    def transfer_ns(self, pinned_equivalent_bytes: float) -> int:
        return int(
            pinned_equivalent_bytes / self.pinned_bytes_per_second * 1_000_000_000
        )


DEFAULT_H2D_BANDWIDTH = H2DBandwidth()


class WarmupMemoryRecord(msgspec.Struct, frozen=True):
    """Per-rank memory measurement of one server warmup forward."""

    width: int
    height: int
    num_frames: int
    baseline_allocated_bytes: int
    peak_allocated_bytes: int
    succeeded: bool
    baseline_reserved_bytes: int = 0
    peak_reserved_bytes: int = 0
    phase_peak_allocated_bytes: dict[str, int] = {}
    phase_active_components: dict[str, tuple[str, ...]] = {}
    phase_used_components: dict[str, tuple[str, ...]] = {}
    phase_prefetched_components: dict[str, tuple[str, ...]] = {}
    phase_full_weight_transition_components: dict[str, tuple[str, ...]] = {}
    layerwise_layer_uses: dict[str, dict[str, tuple[int, ...]]] = {}
    layerwise_layer_uses_by_stage: dict[str, dict[str, dict[str, tuple[int, ...]]]] = {}
    num_inference_steps: int = 1
    total_duration_ms: float = 0.0
    stage_duration_ms: dict[str, float] = {}
    step_duration_ms: tuple[float, ...] = ()
    step_duration_ms_by_stage: dict[str, tuple[float, ...]] = {}
    stage_iterations: dict[str, tuple[int, int]] = {}

    def workload_units(self) -> int:
        return max(1, self.width) * max(1, self.height) * max(1, self.num_frames)


class ResidencyTarget(msgspec.Struct, frozen=True):
    """One complete target state for an auto-managed component."""

    component_name: str
    residency_mode: str
    target_resident_weight_bytes: int
    # Estimated per-request host-to-device traffic this target removes.
    h2d_bytes_per_request: int
    # Layerwise candidates jointly choose stage-scoped GPU residency and host
    # pinning. None is used by ordinary component placement.
    target_layerwise_resident_layers: tuple[int, ...] | None = None
    target_layerwise_residency_policies: tuple[str, ...] | None = None
    target_layerwise_pinned_layers: tuple[tuple[int, ...], ...] | None = None
    pinned_host_delta_bytes: int = 0
    host_unpin_scratch_bytes: int = 0
    host_pin_scratch_bytes: int = 0
    host_materialize_scratch_bytes: int = 0
    # Signed device-memory delta while applying the placement before the
    # validation warmup. Layerwise -> resident materializes every managed
    # layer immediately; a demotion can release those bytes first and fund a
    # later materialization in the same transaction.
    device_transition_delta_bytes: int = 0
    permanent_residency: bool = False
    # Device-memory delta relative to the measured placement. A component
    # already loaded for its own phase has a different delta from phases where
    # it is absent; keeping both avoids adding the same weights twice.
    active_device_delta_bytes: int = 0
    # Delta when the component is already present because of async prefetch,
    # but is not the semantic owner of this phase.
    present_device_delta_bytes: int = 0
    # Delta for a prefetched component while another component owns the phase.
    # The ordinary strategies use their active footprint during prefetch, so
    # None reuses active_device_delta_bytes.
    concurrent_prefetch_device_delta_bytes: int | None = None
    inactive_device_delta_bytes: int = 0
    # None preserves the historical derived target for hand-built callers:
    # partial layerwise targets remain layerwise, every other option is
    # resident. Generated complete-state frontiers set this explicitly.
    target_residency_mode: str | None = None
    current_placement: bool = False
    target_device_weight_bytes: int = 0
    target_pinned_host_bytes: int = 0
    # Page cache returned to a shared host/device pool when this target stops
    # streaming its layers from the checkpoint mapping.
    released_cache_bytes: int = 0
    # Overlappable pinned streamed-layer traffic (prefetch_size >= 1, uses > 1),
    # excluding the cold first-layer load, plus total managed layer calls.
    overlappable_streamed_bytes: int = 0
    overlappable_streamed_transfers: int = 0
    total_managed_layer_calls: int = 0
    unclamped_h2d_bytes_per_request: int | None = None

    def target_mode(self) -> str:
        if self.target_residency_mode is not None:
            return self.target_residency_mode
        if (
            self.target_layerwise_resident_layers is not None
            and not self.permanent_residency
        ):
            return LAYERWISE_OFFLOAD
        return RESIDENT

    def concurrent_prefetch_delta(self) -> int:
        if self.concurrent_prefetch_device_delta_bytes is not None:
            return self.concurrent_prefetch_device_delta_bytes
        return self.active_device_delta_bytes

    def option_key(self) -> str:
        target_mode = self.target_mode()
        if target_mode == COMPONENT_OFFLOAD:
            return f"{self.component_name}:component-offload"
        if target_mode == SNAPSHOT_OFFLOAD:
            return f"{self.component_name}:snapshot-offload"
        if self.target_layerwise_resident_layers is None:
            return f"{self.component_name}:resident"
        layer_counts = ",".join(
            str(count) for count in self.target_layerwise_resident_layers
        )
        policies = (
            ":policies=" + ",".join(self.target_layerwise_residency_policies)
            if self.target_layerwise_residency_policies is not None
            else ""
        )
        pinned = "|".join(
            ",".join(str(index) for index in indices) or "-"
            for indices in self.target_layerwise_pinned_layers or ()
        )
        permanence = "permanent" if self.permanent_residency else "stage"
        return (
            f"{self.component_name}:{permanence}:layers={layer_counts}"
            f"{policies}:pins={pinned}"
        )


class DefaultWorkload(msgspec.Struct, frozen=True):
    """The model-default request shape the planner is calibrated for."""

    width: int | None
    height: int | None
    num_frames: int
    num_inference_steps: int

    def workload_units(self) -> int | None:
        if self.width is None or self.height is None:
            return None
        return max(1, self.width) * max(1, self.height) * max(1, self.num_frames)

    def describe(self) -> str:
        if self.width is None or self.height is None:
            return "model-default"
        return f"{self.width}x{self.height}x{self.num_frames}f"


class RankResidencyReport(msgspec.Struct, frozen=True):
    """One rank's inputs to the replica-wide placement decision."""

    rank: int
    budget_bytes: int
    estimated_peak_bytes: int | None
    # Conservative margin learned from a failed candidate. It constrains only
    # future growth: the current placement was measured against the physical
    # budget and must not become retroactively infeasible after a rollback.
    planning_headroom_correction_bytes: int = 0
    # Allocation ceilings fixed by the first successful calibration, kept
    # apart from the card budget so a later probe cannot raise them.
    peak_allocation_limit_bytes: int | None = None
    phase_allocation_limit_bytes: dict[str, int] = {}
    target_workload_measured: bool = False
    observed_reserved_bytes: int = 0
    estimated_peak_bytes_by_phase: dict[str, int] = {}
    active_components_by_phase: dict[str, tuple[str, ...]] = {}
    used_components_by_phase: dict[str, tuple[str, ...]] = {}
    prefetched_components_by_phase: dict[str, tuple[str, ...]] = {}
    full_weight_transition_components_by_phase: dict[str, tuple[str, ...]] = {}
    current_device_weight_bytes_by_component: dict[str, int] = {}
    current_active_weight_bytes_by_component: dict[str, int] = {}
    node_rank: int = 0
    # Host and device share one physical pool (GB10, Jetson): pinned host
    # bytes reduce the pool available to every device phase.
    host_shares_device_pool: bool = False
    pinned_host_bytes: int = 0
    host_pin_capacity_bytes: int = 0
    host_transition_headroom_bytes: int = 0
    device_transition_allocated_bytes: int = 0
    estimated_request_duration_ns: int = 0
    measured_request_duration_ns: int = 0
    # Wall time of this round's full-shape probe and of the first probe at the
    # same shape. The regression check compares these directly so noise on a
    # short step sample is not amplified by the target step count.
    probe_duration_ns: int = 0
    reference_probe_duration_ns: int = 0
    candidate_latency_savings_ns: dict[str, int] = {}
    candidates: list[ResidencyTarget] = []
    # The current placement could not execute the default workload. Its phase
    # budgets are intentionally allowed to be negative so the joint solver
    # must select a lower-memory complete target state instead of treating the
    # measured zero-delta placement as feasible.
    warmup_oom: bool = False
    require_feasible_placement: bool = False
    # Free VRAM shrank after startup: enforce the live budget on measured
    # phases without adding synthetic full-weight phases for observed components.
    enforce_measured_budget: bool = False
    skip_reason: str | None = None


class AutoResidencyPlan(msgspec.Struct, frozen=True):
    """Deterministic placement changes shared by every rank."""

    estimated_peak_bytes: int = 0
    reserve_bytes: int = 0
    budget_bytes: int = 0
    resource_budget_bytes: dict[str, int] = {}
    resource_delta_bytes: dict[str, int] = {}
    host_pin_target_bytes_by_rank: dict[int, int] = {}
    changes: list[ResidencyTarget] = []
    recovering_from_oom: bool = False
    skip_reason: str | None = None
    current_placement_reserve_shortfall_bytes: int = 0


class AppliedResidencyChange(msgspec.Struct, frozen=True):
    component_name: str
    residency_mode: str
    # Keep the exact object modified by the transaction. Lazy stage-owned
    # components are not guaranteed to remain discoverable by name after a
    # failed request, but rollback must still restore that same module.
    module_ref: object | None = None
    previous_layerwise_resident_layers: tuple[int, ...] | None = None
    previous_layerwise_residency_policies: tuple[str, ...] | None = None
    previous_layerwise_pinned_layers: tuple[tuple[int, ...], ...] | None = None
    previous_layerwise_offload_enabled: bool = True
    previous_layerwise_configured: bool = True
    previous_auto_residency_mode: str | None = None
    previous_host_pin_budget_state: tuple[int, int] | None = None
    pinned_host_changed: bool = False
    applied_device_delta_bytes: int = 0
    previous_snapshot_pinned: bool = False
    target_residency_mode: str | None = None


def residency_device_growth_bytes(candidate: ResidencyTarget) -> int:
    """Largest modeled accelerator increase while realizing one target."""
    return max(
        candidate.device_transition_delta_bytes,
        candidate.active_device_delta_bytes,
        candidate.present_device_delta_bytes,
        candidate.inactive_device_delta_bytes,
    )
