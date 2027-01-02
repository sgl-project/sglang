# SPDX-License-Identifier: Apache-2.0
"""Build residency candidates from loaded components and their layerwise policies."""

from __future__ import annotations

from itertools import chain, product
from typing import Callable, Collection, Iterable, Mapping, Sequence

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.loader.utils import MappedRegions
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    tensor_storage_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    RESIDENCY_POLICIES,
    is_dit_component_name,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
    LayerwiseOffloadManager,
    _host_resident_tables,
    compute_streamed_layers,
    estimate_layer_weight_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
    iter_materialized_weights,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    COMPONENT_RESIDENCY_MODES,
    LAYERWISE_OFFLOAD,
    RESIDENT,
    SNAPSHOT_OFFLOAD,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    component_uses_mapped_snapshot,
    is_fsdp_managed_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    DEFAULT_H2D_BANDWIDTH,
    DISK_MISS_COST_MULTIPLIER,
    MAX_LAYERWISE_COMPONENT_TARGETS,
    MAX_LAYERWISE_PIN_TARGETS,
    MAX_LAYERWISE_POLICY_TARGETS,
    MAX_LAYERWISE_RESIDENT_TARGETS,
    SHARED_POOL_STAGE_RESIDENT_MAX_BYTES,
    SHARED_POOL_STAGE_RESIDENT_MIN_USES,
    H2DBandwidth,
    ResidencyTarget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    pinned_cpu_weight_bytes,
    weight_snapshot,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _supports_snapshot_offload() -> bool:
    """Snapshot offload keeps a CPU copy alongside the GPU copy: discrete CUDA only."""
    return (
        current_platform.is_cuda() and not current_platform.device_shares_host_memory()
    )


def _module_weight_bytes(module: nn.Module) -> int:
    """Full weight+buffer footprint, reading through layerwise CPU buffers."""
    return tensor_storage_bytes(
        chain(
            (tensor for _, tensor in iter_materialized_weights(module)),
            module.buffers(),
        )
    )


def _module_parameter_weight_bytes(module: nn.Module) -> int:
    """Parameter storage bytes pinned by ``capture_weight_snapshot``."""
    return tensor_storage_bytes(
        tensor for _, tensor in iter_materialized_weights(module)
    )


def _host_resident_table_weight_bytes(module: nn.Module) -> int:
    """Declared vocab tables currently kept on CPU instead of the accelerator."""
    return tensor_storage_bytes(
        table.weight
        for table in _host_resident_tables(module)
        if table.weight.device.type == "cpu"
    )


def _observed_component_avoids_writeback(
    module: nn.Module,
    *,
    weight_bytes: int,
    mixed_dtype: bool,
    use_dtypes: Collection[torch.dtype | None] | None,
) -> bool:
    """Whether an observed ``COMPONENT_OFFLOAD`` module skips D2H writeback."""
    if weight_snapshot(module) is not None:
        return True
    if mixed_dtype:
        return False
    target_dtype: torch.dtype | None = None
    if use_dtypes:
        if len(use_dtypes) > 1:
            return False
        target_dtype = next(iter(use_dtypes))
    return component_uses_mapped_snapshot(
        module, target_dtype=target_dtype, weight_bytes=weight_bytes
    )


def _host_to_device_transfer_work(
    weight_bytes: int,
    *,
    param_weight_bytes: int,
    pinned_bytes: int,
    pageable_cost_multiplier: float,
) -> int:
    """One-way H2D transfer work, pricing pinned vs pageable host bytes."""
    if param_weight_bytes > 0 and pinned_bytes >= param_weight_bytes:
        return weight_bytes
    if pinned_bytes > 0:
        covered = min(pinned_bytes, weight_bytes)
        return covered + round(pageable_cost_multiplier * (weight_bytes - covered))
    return round(pageable_cost_multiplier * weight_bytes)


def _component_offload_transfer_work(
    weight_bytes: int,
    *,
    param_weight_bytes: int = 0,
    pinned_bytes: int = 0,
    avoids_writeback: bool = False,
    component_used: bool,
    pageable_cost_multiplier: float,
) -> int:
    """H2D copy plus D2H writeback on ``finish_use`` unless a snapshot avoids D2H."""
    if not component_used or weight_bytes <= 0:
        return 0
    h2d_work = _host_to_device_transfer_work(
        weight_bytes,
        param_weight_bytes=param_weight_bytes,
        pinned_bytes=pinned_bytes,
        pageable_cost_multiplier=pageable_cost_multiplier,
    )
    d2h_work = 0 if avoids_writeback else weight_bytes
    return h2d_work + d2h_work


def _snapshot_offload_transfer_work(
    weight_bytes: int,
    *,
    param_weight_bytes: int,
    pinned_bytes: int,
    component_used: bool,
    pageable_cost_multiplier: float,
) -> int:
    """One-way H2D copy with zero D2H; pinned bytes avoid the pageable penalty."""
    if not component_used or weight_bytes <= 0:
        return 0
    return _host_to_device_transfer_work(
        weight_bytes,
        param_weight_bytes=param_weight_bytes,
        pinned_bytes=pinned_bytes,
        pageable_cost_multiplier=pageable_cost_multiplier,
    )


def _adjust_non_streaming_layerwise_work(
    transfer_work: int,
    *,
    full_weight_bytes: int,
    maximum_transfer_work: int,
    has_repeated_streamed: bool,
    allow_snapshot_offload: bool,
    component_used: bool,
) -> int:
    """Prevent hooked single-load layerwise from beating whole-module snapshot."""
    if (
        allow_snapshot_offload
        and component_used
        and not has_repeated_streamed
        and full_weight_bytes > 0
        and transfer_work <= full_weight_bytes
    ):
        hook_overhead = max(1, full_weight_bytes // 1000)
        return min(maximum_transfer_work, full_weight_bytes + hook_overhead)
    return transfer_work


def component_runtime_weight_bytes(modules: Mapping[str, object]) -> dict[str, int]:
    """Persistent plus streamed-window weight bytes during a component use."""
    runtime_bytes: dict[str, int] = {}
    for name, module in modules.items():
        if not isinstance(module, nn.Module):
            continue
        full_bytes = _module_weight_bytes(module)
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            runtime_bytes[name] = full_bytes
            continue
        managers = [
            manager for manager in module.layerwise_offload_managers if manager.enabled
        ]
        if not managers:
            runtime_bytes[name] = full_bytes
            continue
        managed_bytes = sum(manager.offloaded_weight_bytes() for manager in managers)
        managed_peak = sum(
            manager.peak_managed_device_weight_bytes() for manager in managers
        )
        host_resident_bytes = _host_resident_table_weight_bytes(module)
        runtime_bytes[name] = (
            max(0, full_bytes - managed_bytes - host_resident_bytes) + managed_peak
        )
    return runtime_bytes


def component_current_device_weight_bytes(
    modules: Mapping[str, object],
) -> dict[str, int]:
    """Physical component storage currently resident on the local accelerator."""
    result: dict[str, int] = {}
    for name, module in modules.items():
        if not isinstance(module, nn.Module):
            continue
        result[name] = tensor_storage_bytes(
            tensor
            for tensor in chain(module.parameters(), module.buffers())
            if current_platform.is_device_type(tensor.device.type)
        )
    return result


def layerwise_pinned_host_bytes(
    modules: Mapping[str, object], *, pin_budget=None
) -> int:
    """Pinned layer-store and snapshot bytes in this process, without alias double counts."""
    seen_managers: set[int] = set()
    total = 0
    for module in modules.values():
        if isinstance(module, LayerwiseOffloadableModuleMixin) and (
            module.layerwise_offload_managers
        ):
            for manager in module.layerwise_offload_managers:
                manager_id = id(manager)
                if manager_id in seen_managers:
                    continue
                seen_managers.add(manager_id)
                total += manager.pinned_host_weight_bytes()
        elif isinstance(module, nn.Module):
            total += pinned_cpu_weight_bytes(module)
    if pin_budget is not None:
        total = max(total, pin_budget.committed_bytes)
    return total


def layerwise_host_pin_capacity_bytes(
    modules: Mapping[str, object], *, pin_budget=None
) -> int:
    """This process's non-overlapping share of the HostPin planner budget."""
    seen_budgets: set[int] = set()
    total = 0
    for module in modules.values():
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            continue
        for manager in module.layerwise_offload_managers:
            budget = manager.pin_budget
            budget_id = id(budget)
            if budget_id in seen_budgets:
                continue
            seen_budgets.add(budget_id)
            total += budget.planning_capacity_bytes
    if pin_budget is not None and id(pin_budget) not in seen_budgets:
        total += pin_budget.planning_capacity_bytes
    return total


def _layerwise_offloaded_bytes(module: LayerwiseOffloadableModuleMixin) -> int:
    return sum(
        sum(manager.layer_weight_bytes().values())
        for manager in module.layerwise_offload_managers
        if manager.enabled
    )


def component_resident_size_bytes(module: nn.Module, residency_mode: str) -> int:
    """GPU weight bytes used by a resident version of this component."""
    if residency_mode == LAYERWISE_OFFLOAD:
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            return 0
        return _layerwise_offloaded_bytes(module)
    return _module_weight_bytes(module)


def _resolve_layerwise_policies(
    managers: Sequence,
    residency_policies: tuple[str, ...] | None,
) -> tuple[str, ...]:
    policies = residency_policies or tuple(
        manager.residency_policy for manager in managers
    )
    if len(policies) != len(managers):
        raise ValueError("layerwise residency-policy group count changed")
    return policies


def _layerwise_transfer_work_summary(
    *,
    managers: Sequence,
    resident_layers: tuple[int, ...],
    residency_policies: tuple[str, ...] | None = None,
    pinned_layers: tuple[tuple[int, ...], ...],
    uses_per_streamed_layer: int,
    layer_uses: tuple[tuple[int, ...], ...] | None = None,
    pageable_cost_multiplier: float,
    shared_memory_pool: bool = False,
    mapped_stream_cost_multiplier: int = 0,
) -> tuple[int, int, int, int, bool]:
    """Transfer work plus overlap metadata for one layerwise placement.

    Pageable bytes count ``pageable_cost_multiplier`` times on discrete GPUs
    because the CUDA driver stages them through an internal pinned buffer and
    the copy cannot run ahead of compute. Pinned repeatedly streamed layers
    with async prefetch record their overlappable traffic (excluding the cold
    first-layer load) so ``workload.py`` can discount time hidden behind
    measured stage compute. On a shared host/device pool, direct-read
    (O_DIRECT) mapped bytes always pay disk-read cost
    (``DISK_MISS_COST_MULTIPLIER``), while cache-backed mapped bytes move at
    memory speed on a page-cache hit (multiplier 0) and pay
    ``DISK_MISS_COST_MULTIPLIER`` once the cycle overflows the cache.
    """
    policies = _resolve_layerwise_policies(managers, residency_policies)
    resolved_uses = _resolve_layerwise_uses(
        managers=managers,
        layer_uses=layer_uses,
        fallback_uses=uses_per_streamed_layer,
    )
    effective_pageable_multiplier = (
        1.0 if shared_memory_pool else pageable_cost_multiplier
    )
    pinned_total = pageable_total = mapped_total = 0
    overlappable_bytes = overlappable_transfers = total_calls = 0
    has_repeated_streamed = False
    for manager, resident_count, policy, pinned_indices, manager_uses in zip(
        managers, resident_layers, policies, pinned_layers, resolved_uses
    ):
        streamed = set(
            compute_streamed_layers(
                num_layers=manager.num_layers,
                resident_layers=resident_count,
                policy=policy,
            )
        )
        pinned = set(pinned_indices)
        can_prefetch_overlap = manager.prefetch_size >= 1
        cold_streamed_charged = False
        cache_backed = (
            manager.cache_backed_mapped_layer_bytes() if shared_memory_pool else {}
        )
        direct_read = (
            manager.direct_read_mapped_layer_bytes() if shared_memory_pool else {}
        )
        for layer_idx, weight_bytes in manager.layer_weight_bytes().items():
            observed_uses = manager_uses[layer_idx]
            total_calls += observed_uses
            is_streamed = layer_idx in streamed
            uses = observed_uses if is_streamed else min(1, observed_uses)
            if is_streamed and observed_uses > 1:
                has_repeated_streamed = True
            cache_backed_bytes = (
                cache_backed.get(layer_idx, 0) if shared_memory_pool else 0
            )
            direct_read_bytes = (
                direct_read.get(layer_idx, 0) if shared_memory_pool else 0
            )
            mapped_bytes = cache_backed_bytes + direct_read_bytes
            unmapped_bytes = max(0, weight_bytes - mapped_bytes)
            if layer_idx in pinned:
                pinned_total += uses * unmapped_bytes
                if (
                    is_streamed
                    and can_prefetch_overlap
                    and observed_uses > 1
                    and unmapped_bytes > 0
                ):
                    if not cold_streamed_charged:
                        cold_streamed_charged = True
                        overlapped_uses = uses - 1
                    else:
                        overlapped_uses = uses
                    overlappable_bytes += overlapped_uses * unmapped_bytes
                    overlappable_transfers += overlapped_uses
            else:
                pageable_total += uses * unmapped_bytes
            if direct_read_bytes:
                mapped_total += uses * DISK_MISS_COST_MULTIPLIER * direct_read_bytes
            if cache_backed_bytes and mapped_stream_cost_multiplier:
                mapped_total += (
                    uses * mapped_stream_cost_multiplier * cache_backed_bytes
                )
    transfer_work = (
        pinned_total
        + round(effective_pageable_multiplier * pageable_total)
        + mapped_total
    )
    return (
        transfer_work,
        overlappable_bytes,
        overlappable_transfers,
        total_calls,
        has_repeated_streamed,
    )


def _layerwise_transfer_work_bytes(
    *,
    managers: Sequence,
    resident_layers: tuple[int, ...],
    residency_policies: tuple[str, ...] | None = None,
    pinned_layers: tuple[tuple[int, ...], ...],
    uses_per_streamed_layer: int,
    layer_uses: tuple[tuple[int, ...], ...] | None = None,
    pageable_cost_multiplier: float,
    shared_memory_pool: bool = False,
    mapped_stream_cost_multiplier: int = 0,
) -> int:
    """Relative transfer work for one request under a layerwise placement."""
    return _layerwise_transfer_work_summary(
        managers=managers,
        resident_layers=resident_layers,
        residency_policies=residency_policies,
        pinned_layers=pinned_layers,
        uses_per_streamed_layer=uses_per_streamed_layer,
        layer_uses=layer_uses,
        pageable_cost_multiplier=pageable_cost_multiplier,
        shared_memory_pool=shared_memory_pool,
        mapped_stream_cost_multiplier=mapped_stream_cost_multiplier,
    )[0]


def _layerwise_streamed_mapped_bytes(
    *,
    managers: Sequence,
    resident_layers: tuple[int, ...],
    residency_policies: tuple[str, ...] | None = None,
    layer_uses: tuple[tuple[int, ...], ...] | None = None,
    repeated: bool = True,
) -> int:
    """Cache-backed mapped bytes of streamed layers re-read across steps.

    Single-use layers (uses <= 1 or ``repeated=False``) and direct-read
    (O_DIRECT) mapped layers are excluded: single-use layers pay one bounded
    sequential read per request, and direct-read layers bypass the page cache.
    """
    policies = _resolve_layerwise_policies(managers, residency_policies)
    resolved_uses = (
        _resolve_layerwise_uses(
            managers=managers, layer_uses=layer_uses, fallback_uses=0
        )
        if layer_uses is not None
        else None
    )
    total = 0
    for group, (manager, resident_count, policy) in enumerate(
        zip(managers, resident_layers, policies)
    ):
        mapped = manager.cache_backed_mapped_layer_bytes()
        if not mapped:
            continue
        for layer_idx in compute_streamed_layers(
            num_layers=manager.num_layers,
            resident_layers=resident_count,
            policy=policy,
        ):
            if resolved_uses is not None:
                if resolved_uses[group][layer_idx] <= 1:
                    continue
            elif not repeated:
                continue
            total += mapped.get(layer_idx, 0)
    return total


def resolve_pending_layerwise_mapped_weights(
    modules: Mapping[str, object],
) -> None:
    """Resolve pending CPU refits across enabled managers with one maps scan."""
    pending: list[LayerwiseOffloadManager] = []
    seen: set[int] = set()
    for module in modules.values():
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            continue
        for manager in module.layerwise_offload_managers:
            if (
                id(manager) in seen
                or not manager.enabled
                or not isinstance(manager, LayerwiseOffloadManager)
            ):
                continue
            seen.add(id(manager))
            if manager.has_pending_file_backed_refits():
                pending.append(manager)
    if not pending:
        return
    regions = MappedRegions()
    for manager in pending:
        manager.resolve_pending_file_backed(regions)


def _sum_enabled_manager_bytes(
    modules: Mapping[str, object],
    getter: Callable[[object], Mapping[int, int]],
) -> int:
    seen: set[int] = set()
    total = 0
    for module in modules.values():
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            continue
        for manager in module.layerwise_offload_managers:
            if id(manager) in seen or not manager.enabled:
                continue
            seen.add(id(manager))
            total += sum(getter(manager).values())
    return total


def layerwise_cache_backed_mapped_bytes(modules: Mapping[str, object]) -> int:
    """Cache-backed mapped bytes across all enabled layerwise managers."""
    return _sum_enabled_manager_bytes(
        modules, lambda manager: manager.cache_backed_mapped_layer_bytes()
    )


def layerwise_direct_read_mapped_bytes(modules: Mapping[str, object]) -> int:
    """Direct-read (O_DIRECT) mapped bytes across all enabled layerwise managers."""
    return _sum_enabled_manager_bytes(
        modules, lambda manager: manager.direct_read_mapped_layer_bytes()
    )


def layerwise_streamed_cache_bytes_by_component(
    modules: Mapping[str, object],
    *,
    layerwise_layer_uses: Mapping[str, Mapping[str, tuple[int, ...]]] | None = None,
) -> dict[str, int]:
    """Per-component desirable page-cache working set for repeated streamed layers.

    Uses measured ``layerwise_layer_uses`` when present for a component, and
    falls back to ``is_dit_component_name(name)`` only when measurements are
    absent. Direct-read (O_DIRECT) mapped layers are excluded.
    """
    seen: set[int] = set()
    working_set: dict[str, int] = {}
    for name in sorted(modules):
        module = modules[name]
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            continue
        managers = []
        for manager in module.layerwise_offload_managers:
            if id(manager) in seen or not manager.enabled:
                continue
            seen.add(id(manager))
            managers.append(manager)
        if not managers:
            continue
        component_layer_uses = (
            layerwise_layer_uses.get(name) if layerwise_layer_uses is not None else None
        )
        repeated = is_dit_component_name(name)
        resolved_uses = _layer_uses_for_managers(
            managers=managers,
            uses_by_layer_name=component_layer_uses,
            fallback_uses=2 if repeated else 0,
        )
        cache_bytes = _layerwise_streamed_mapped_bytes(
            managers=managers,
            resident_layers=tuple(manager.resident_layers for manager in managers),
            residency_policies=tuple(manager.residency_policy for manager in managers),
            layer_uses=resolved_uses,
            repeated=repeated,
        )
        if cache_bytes > 0:
            working_set[name] = cache_bytes
    return working_set


def shared_pool_reserve_streamed_cache(
    *,
    physical_budget_bytes: int,
    desirable_cache_bytes_by_component: Mapping[str, int],
    reserved_device_headroom_bytes: int = 0,
) -> tuple[int, dict[str, int]]:
    """Split a shared pool between physical device budget and cache reservations.

    Reserves a component's repeated streamed working set only when it fits in
    the room above ``reserved_device_headroom_bytes``. An oversized working set
    that cannot stay cached is left unreserved so disk-backed streaming remains
    feasible, and every component's release credit is capped at its reservation.
    """
    physical_budget = max(0, int(physical_budget_bytes))
    cache_room = max(0, physical_budget - max(0, int(reserved_device_headroom_bytes)))
    reserved: dict[str, int] = {}
    remaining = cache_room
    for name, need in sorted(
        desirable_cache_bytes_by_component.items(),
        key=lambda item: (item[1], item[0]),
    ):
        need = max(0, int(need))
        if need > 0 and need <= remaining:
            reserved[name] = need
            remaining -= need
    return physical_budget - sum(reserved.values()), reserved


def shared_pool_device_budget_bytes(
    *,
    available_host_bytes: int,
    reserved_device_bytes: int,
) -> int:
    """Physical spendable pool budget on a shared host/device memory system."""
    return max(0, available_host_bytes + reserved_device_bytes)


def shared_pool_mapped_stream_cost_multiplier(
    *,
    mapped_total_bytes: int,
    available_host_bytes: int,
    estimated_peak_bytes: int,
    allocated_device_bytes: int,
) -> tuple[int, int, int]:
    """Return ``(multiplier, cache_capacity_bytes, device_growth_bytes)``."""
    device_growth = max(0, estimated_peak_bytes - allocated_device_bytes)
    cache_capacity = available_host_bytes - device_growth
    multiplier = (
        DISK_MISS_COST_MULTIPLIER
        if mapped_total_bytes > 0 and mapped_total_bytes > cache_capacity
        else 0
    )
    return multiplier, cache_capacity, device_growth


def _shared_pool_resident_targets(
    targets: Iterable[tuple[int, ...]],
    current_resident_layers: tuple[int, ...] | None,
    keep: Iterable[tuple[int, ...]] = (),
) -> list[tuple[int, ...]]:
    """Restrict stage-resident layouts on a shared pool to anchor, streamed, and kept."""
    keep_list = list(keep)
    kept: list[tuple[int, ...]] = []
    for target in list(targets) + keep_list:
        if target == current_resident_layers or not any(target) or target in keep_list:
            if target not in kept:
                kept.append(target)
    return kept


def _resolve_layerwise_uses(
    *,
    managers: Sequence,
    layer_uses: tuple[tuple[int, ...], ...] | None,
    fallback_uses: int,
) -> tuple[tuple[int, ...], ...]:
    if layer_uses is None:
        return tuple(
            tuple(max(0, fallback_uses) for _ in range(manager.num_layers))
            for manager in managers
        )
    if len(layer_uses) != len(managers):
        raise ValueError("layerwise usage group count changed")
    resolved = []
    for manager, counts in zip(managers, layer_uses):
        if len(counts) != manager.num_layers:
            raise ValueError("layerwise usage layer count changed")
        resolved.append(tuple(max(0, int(count)) for count in counts))
    return tuple(resolved)


def _layer_uses_for_managers(
    *,
    managers: Sequence,
    uses_by_layer_name: Mapping[str, tuple[int, ...]] | None,
    fallback_uses: int,
) -> tuple[tuple[int, ...], ...] | None:
    if uses_by_layer_name is None:
        return None
    return tuple(
        uses_by_layer_name.get(
            manager.layers_attr_str,
            tuple(max(0, fallback_uses) for _ in range(manager.num_layers)),
        )
        for manager in managers
    )


def _layerwise_active_peak_device_bytes(
    *,
    managers: Sequence,
    resident_layers: tuple[int, ...],
    residency_policies: tuple[str, ...] | None = None,
    layer_uses: tuple[tuple[int, ...], ...] | None,
) -> int:
    policies = _resolve_layerwise_policies(managers, residency_policies)
    if layer_uses is None:
        return sum(
            manager.peak_managed_device_weight_bytes(count, policy)
            for manager, count, policy in zip(managers, resident_layers, policies)
        )
    return sum(
        manager.peak_managed_device_weight_bytes(count, policy)
        for manager, count, policy, uses in zip(
            managers, resident_layers, policies, layer_uses
        )
        if any(uses)
    )


def _layerwise_pin_targets(
    *,
    managers: Sequence,
    resident_layers: tuple[int, ...],
    residency_policies: tuple[str, ...] | None = None,
    current_pinned_layers: tuple[tuple[int, ...], ...],
    uses_per_streamed_layer: int,
    layer_uses: tuple[tuple[int, ...], ...] | None = None,
    constrain_host_transitions: bool = True,
    maximum_utility_only: bool = False,
    max_targets: int | None = None,
) -> list[tuple[tuple[int, ...], ...]]:
    """Useful HostPin targets for one resident-layer placement.

    Layers with identical transfer value, host cost and current pin state are
    interchangeable, so they are grouped before subset construction. This
    keeps repeated transformer blocks linear while retaining non-prefix
    packings needed when layer sizes differ. Large heterogeneous frontiers are
    deterministically sampled so startup work remains bounded; retained states
    keep their exact resource costs and transfer utility.
    """
    policies = _resolve_layerwise_policies(managers, residency_policies)
    resolved_uses = _resolve_layerwise_uses(
        managers=managers,
        layer_uses=layer_uses,
        fallback_uses=uses_per_streamed_layer,
    )
    if maximum_utility_only:
        target = []
        for manager, resident_count, policy, manager_uses in zip(
            managers, resident_layers, policies, resolved_uses
        ):
            if not manager.pin_cpu_memory:
                target.append(())
                continue
            streamed = set(
                compute_streamed_layers(
                    num_layers=manager.num_layers,
                    resident_layers=resident_count,
                    policy=policy,
                )
            )
            transfer_bytes = manager.layer_weight_bytes()
            target.append(
                tuple(
                    layer_idx
                    for layer_idx in manager.pinnable_layer_indices()
                    if (
                        manager_uses[layer_idx]
                        if layer_idx in streamed
                        else min(1, manager_uses[layer_idx])
                    )
                    * transfer_bytes.get(layer_idx, 0)
                    > 0
                )
            )
        return [tuple(target)]

    current = [set(indices) for indices in current_pinned_layers]
    current_bytes = 0
    grouped: dict[tuple[int, int, int, bool], list[tuple[int, int]]] = {}
    for manager_index, (manager, resident_count, policy, manager_uses) in enumerate(
        zip(managers, resident_layers, policies, resolved_uses)
    ):
        streamed = set(
            compute_streamed_layers(
                num_layers=manager.num_layers,
                resident_layers=resident_count,
                policy=policy,
            )
        )
        if not manager.pin_cpu_memory:
            continue
        transfer_bytes = manager.layer_weight_bytes()
        host_bytes = manager.layer_host_store_bytes()
        for layer_idx in manager.pinnable_layer_indices():
            observed_uses = manager_uses[layer_idx]
            uses = observed_uses if layer_idx in streamed else min(1, observed_uses)
            layer_host_bytes = host_bytes.get(layer_idx, 0)
            is_current = layer_idx in current[manager_index]
            if is_current:
                current_bytes += layer_host_bytes
            grouped.setdefault(
                (
                    uses,
                    transfer_bytes.get(layer_idx, 0),
                    layer_host_bytes,
                    is_current,
                ),
                [],
            ).append((manager_index, layer_idx))

    # target HostPin bytes, avoided pageable-transfer work, unpin scratch,
    # pin scratch, selected layer indices.
    states = [(0, 0, current_bytes, 0, tuple(() for _ in managers))]

    def dominates(left, right) -> bool:
        return (
            left[0] <= right[0]
            and left[1] >= right[1]
            and left[2] <= right[2]
            and left[3] <= right[3]
        )

    def limit(states):
        if max_targets is None or len(states) <= max_targets:
            return states

        limit_count = max(1, max_targets)
        orderings = (
            sorted(
                states,
                key=lambda item: (item[0], item[2], item[3], -item[1], item[4]),
            ),
            sorted(
                states,
                key=lambda item: (
                    max(item[2], item[3]),
                    item[2] + item[3],
                    item[0],
                    -item[1],
                    item[4],
                ),
            ),
            sorted(
                states,
                key=lambda item: (-item[1], item[0], item[2], item[3], item[4]),
            ),
        )
        selected = []
        selected_targets = set()

        def add(state):
            if state[4] in selected_targets or len(selected) >= limit_count:
                return
            selected.append(state)
            selected_targets.add(state[4])

        for ordering in orderings:
            add(ordering[0])
            add(ordering[-1])

        sample_count = max(2, limit_count)
        for sample_index in range(sample_count):
            for ordering in orderings:
                index = round(sample_index * (len(ordering) - 1) / (sample_count - 1))
                add(ordering[index])
        return selected

    def prune(candidates):
        # Exact multidimensional dominance is quadratic in the frontier size.
        # Pre-limit only after the raw expansion is already much larger than
        # the requested search budget; small frontiers remain fully exact.
        if max_targets is not None and len(candidates) > max_targets * 8:
            candidates = limit(candidates)
        if not constrain_host_transitions:
            # host transition scratch cannot constrain this solve, so the local
            # frontier is exactly pinned bytes versus avoided pageable transfer
            best_by_pinned_bytes = {}
            for state in candidates:
                incumbent = best_by_pinned_bytes.get(state[0])
                if incumbent is None or (
                    -state[1],
                    state[2] + state[3],
                    state[2],
                    state[3],
                    state[4],
                ) < (
                    -incumbent[1],
                    incumbent[2] + incumbent[3],
                    incumbent[2],
                    incumbent[3],
                    incumbent[4],
                ):
                    best_by_pinned_bytes[state[0]] = state
            frontier = []
            best_utility = -1
            for state in sorted(
                best_by_pinned_bytes.values(),
                key=lambda item: (item[0], -item[1], item[4]),
            ):
                if state[1] <= best_utility:
                    continue
                frontier.append(state)
                best_utility = state[1]
            return limit(frontier)

        best_by_cost = {}
        for state in candidates:
            key = state[:4]
            incumbent = best_by_cost.get(key)
            if incumbent is None or state[4] < incumbent[4]:
                best_by_cost[key] = state
        frontier = []
        for state in sorted(
            best_by_cost.values(),
            key=lambda item: (item[0], item[2], item[3], -item[1], item[4]),
        ):
            if any(dominates(existing, state) for existing in frontier):
                continue
            frontier = [
                existing for existing in frontier if not dominates(state, existing)
            ]
            frontier.append(state)
        return limit(frontier)

    for (uses, transfer_bytes, host_bytes, is_current), layers in sorted(
        grouped.items(),
        key=lambda item: (-item[0][0], -item[0][1], item[0][2], item[0][3]),
    ):
        layers.sort()
        choices = []
        selected = [set() for _ in managers]
        for count in range(len(layers) + 1):
            if count:
                manager_index, layer_idx = layers[count - 1]
                selected[manager_index].add(layer_idx)
            choices.append(
                (
                    count * host_bytes,
                    count * uses * transfer_bytes,
                    -count * host_bytes if is_current else 0,
                    0 if is_current else count * host_bytes,
                    tuple(tuple(sorted(indices)) for indices in selected),
                )
            )

        expanded = []
        for state in states:
            for choice in choices:
                expanded.append(
                    (
                        state[0] + choice[0],
                        state[1] + choice[1],
                        state[2] + choice[2],
                        state[3] + choice[3],
                        tuple(
                            tuple(sorted(set(left) | set(right)))
                            for left, right in zip(state[4], choice[4])
                        ),
                    )
                )
        states = prune(expanded)

    return [
        state[4]
        for state in sorted(
            states,
            key=lambda item: (item[0], item[2], item[3], -item[1], item[4]),
        )
    ]


def _layerwise_resident_targets(
    managers: Sequence,
    *,
    layer_uses: tuple[tuple[int, ...], ...] | None = None,
    current_resident_layers: tuple[int, ...] | None = None,
) -> list[tuple[int, ...]]:
    """Useful resident-count tuples for the measured request.

    Measured repeatedly executed groups are independent. Groups used at most
    once remain streamed because stage residency cannot avoid their only load;
    HostPin or whole-component residency represents their useful alternatives.
    Without measurements, retain every state expressible by the public knob.

    ``--layerwise-resident-layers`` accepts either one absolute count or one
    ratio for a component. Those are different paths when a component owns
    layer stacks of unequal length: for stacks of 4 and 8 layers, an absolute
    value of 2 gives ``(2, 2)``, while a ratio of 0.25 gives ``(1, 2)``.
    Enumerate every interval where the rounded ratio result is constant, plus
    every absolute count, so auto placement does not silently omit a state the
    explicit interface can represent.
    """
    layer_counts = tuple(manager.num_layers for manager in managers)

    def limit(
        targets: Collection[tuple[int, ...]],
        required: Sequence[tuple[int, ...]] = (),
    ) -> list[tuple[int, ...]]:
        ordered = sorted(set(targets) | set(required))
        if len(ordered) <= MAX_LAYERWISE_RESIDENT_TARGETS:
            return ordered
        selected = []
        seen = set()

        def add(target):
            if target in seen or len(selected) >= MAX_LAYERWISE_RESIDENT_TARGETS:
                return
            selected.append(target)
            seen.add(target)

        for target in required:
            add(target)
        sample_count = max(2, MAX_LAYERWISE_RESIDENT_TARGETS)
        for index in range(sample_count):
            add(ordered[round(index * (len(ordered) - 1) / (sample_count - 1))])
        for target in ordered:
            add(target)
        return sorted(selected)

    if layer_uses is not None:
        resolved_uses = _resolve_layerwise_uses(
            managers=managers,
            layer_uses=layer_uses,
            fallback_uses=0,
        )
        choices = [
            range(num_layers + 1) if any(count > 1 for count in uses) else (0,)
            for num_layers, uses in zip(layer_counts, resolved_uses)
        ]
        target_count = 1
        for group_choices in choices:
            target_count *= len(group_choices)
        if target_count <= MAX_LAYERWISE_RESIDENT_TARGETS:
            targets = list(product(*choices))
            required = (
                (current_resident_layers,)
                if current_resident_layers is not None
                else ()
            )
            return limit(targets, required)

        repeated = tuple(len(group_choices) > 1 for group_choices in choices)
        targets = {tuple(0 for _ in managers)}
        maximum_count = max(
            (
                num_layers
                for num_layers, active in zip(layer_counts, repeated)
                if active
            ),
            default=0,
        )
        for count in range(1, maximum_count + 1):
            targets.add(
                tuple(
                    min(count, num_layers) if active else 0
                    for num_layers, active in zip(layer_counts, repeated)
                )
            )
        for manager_index, (num_layers, active) in enumerate(
            zip(layer_counts, repeated)
        ):
            if active:
                targets.add(
                    tuple(
                        num_layers if index == manager_index else 0
                        for index in range(len(managers))
                    )
                )
        if current_resident_layers is not None:
            targets.add(current_resident_layers)
        required = [tuple(0 for _ in managers)]
        if current_resident_layers is not None:
            required.append(current_resident_layers)
        required.append(
            tuple(
                num_layers if active else 0
                for num_layers, active in zip(layer_counts, repeated)
            )
        )
        required.extend(
            tuple(
                num_layers if index == manager_index else 0
                for index in range(len(managers))
            )
            for manager_index, (num_layers, active) in enumerate(
                zip(layer_counts, repeated)
            )
            if active
        )
        return limit(targets, required)

    targets = {tuple(0 for _ in managers)}

    for count in range(1, max(layer_counts) + 1):
        targets.add(tuple(min(count, num_layers) for num_layers in layer_counts))

    boundaries = {0.0, 1.0}
    for num_layers in layer_counts:
        boundaries.update(
            (count + 0.5) / num_layers
            for count in range(num_layers)
            if count + 0.5 < num_layers
        )
    ordered_boundaries = sorted(boundaries)
    for lower, upper in zip(ordered_boundaries, ordered_boundaries[1:]):
        ratio = (lower + upper) / 2
        targets.add(
            tuple(max(1, int(round(ratio * num_layers))) for num_layers in layer_counts)
        )

    required = [tuple(0 for _ in managers), layer_counts]
    if current_resident_layers is not None:
        required.insert(1, current_resident_layers)
    return limit(targets, required)


def _layerwise_policy_targets(
    *,
    managers: Sequence,
    resident_layers: tuple[int, ...],
    tune_policy: bool,
) -> list[tuple[str, ...]]:
    """Useful per-group policy choices for one resident-count target."""
    current = tuple(manager.residency_policy for manager in managers)
    if not tune_policy or all(
        count in (0, manager.num_layers)
        for manager, count in zip(managers, resident_layers)
    ):
        return [current]

    choices = tuple(
        (
            RESIDENCY_POLICIES
            if 0 < count < manager.num_layers
            else (manager.residency_policy,)
        )
        for manager, count in zip(managers, resident_layers)
    )
    tunable_indices = tuple(
        index for index, policy_choices in enumerate(choices) if len(policy_choices) > 1
    )
    target_count = 1 << len(tunable_indices)
    if target_count <= MAX_LAYERWISE_POLICY_TARGETS:
        return list(dict.fromkeys([current, *product(*choices)]))

    # A component may own many independently managed layer stacks. Expanding
    # every leading/strided combination is exponential and can consume the
    # whole server-startup timeout before the bounded resident and HostPin
    # frontiers are considered. Sample the binary policy space directly by
    # mask, retaining both extremes and evenly spaced deterministic layouts.
    denominator = MAX_LAYERWISE_POLICY_TARGETS - 1
    masks = {
        (sample_index * (target_count - 1) + denominator // 2) // denominator
        for sample_index in range(MAX_LAYERWISE_POLICY_TARGETS)
    }
    targets = []
    seen = set()

    def add(target: tuple[str, ...]) -> None:
        if target in seen or len(targets) >= MAX_LAYERWISE_POLICY_TARGETS:
            return
        targets.append(target)
        seen.add(target)

    add(current)
    ordered_masks = [0, target_count - 1, *sorted(masks - {0, target_count - 1})]
    for mask in ordered_masks:
        bit_index = 0
        target = []
        for policy_choices in choices:
            if len(policy_choices) == 1:
                target.append(policy_choices[0])
                continue
            target.append(policy_choices[(mask >> bit_index) & 1])
            bit_index += 1
        add(tuple(target))
    return targets


def _policy_affects_layerwise_layout(
    managers: Sequence,
    resident_layers: tuple[int, ...],
) -> bool:
    return any(
        0 < count < manager.num_layers
        for manager, count in zip(managers, resident_layers)
    )


class _EstimatedLayerwiseManager:
    """Size-only layer group used before a real offload manager exists."""

    def __init__(
        self,
        *,
        layers_attr_str: str,
        layer_bytes: dict[int, int],
        prefetch_size: int,
        residency_policy: str,
        pin_cpu_memory: bool,
    ) -> None:
        self.layers_attr_str = layers_attr_str
        self._layer_bytes = layer_bytes
        self.num_layers = len(layer_bytes)
        self.prefetch_size = min(max(1, prefetch_size), self.num_layers)
        self.residency_policy = residency_policy
        self.pin_cpu_memory = pin_cpu_memory
        self.resident_layers = 0

    def layer_weight_bytes(self) -> dict[int, int]:
        return self._layer_bytes

    def layer_host_store_bytes(self) -> dict[int, int]:
        return self._layer_bytes

    def mapped_layer_bytes(self) -> dict[int, int]:
        return {}

    def cache_backed_mapped_layer_bytes(self) -> dict[int, int]:
        return {}

    def direct_read_mapped_layer_bytes(self) -> dict[int, int]:
        return {}

    def pinned_host_weight_bytes(self) -> int:
        return 0

    def pinned_layer_indices(self) -> tuple[int, ...]:
        return ()

    def pinnable_layer_indices(self) -> tuple[int, ...]:
        if not self.pin_cpu_memory:
            return ()
        return tuple(self._layer_bytes)

    def resident_weight_bytes(
        self,
        resident_layers: int | None = None,
        residency_policy: str | None = None,
    ) -> int:
        count = self.resident_layers if resident_layers is None else resident_layers
        policy = self.residency_policy if residency_policy is None else residency_policy
        streamed = set(
            compute_streamed_layers(
                num_layers=self.num_layers,
                resident_layers=count,
                policy=policy,
            )
        )
        return sum(
            weight_bytes
            for layer_index, weight_bytes in self._layer_bytes.items()
            if layer_index not in streamed
        )

    def peak_managed_device_weight_bytes(
        self,
        resident_layers: int | None = None,
        residency_policy: str | None = None,
    ) -> int:
        count = self.resident_layers if resident_layers is None else resident_layers
        policy = self.residency_policy if residency_policy is None else residency_policy
        streamed = compute_streamed_layers(
            num_layers=self.num_layers,
            resident_layers=count,
            policy=policy,
        )
        resident_bytes = self.resident_weight_bytes(count, policy)
        copy_window = min(self.prefetch_size, len(streamed))
        streamed_window_bytes = sum(
            sorted(
                (self._layer_bytes.get(index, 0) for index in streamed),
                reverse=True,
            )[:copy_window]
        )
        return resident_bytes + streamed_window_bytes


def _estimate_unconfigured_layerwise_managers(
    *,
    module: LayerwiseOffloadableModuleMixin,
    prefetch_value: float,
    residency_policy: str,
    pin_cpu_memory: bool,
) -> list[_EstimatedLayerwiseManager]:
    """Read an unloaded module's block sizes without allocating CPU stores."""
    named_modules = dict(module.named_modules())
    estimates = []
    for layer_name in module.layer_names:
        layers = named_modules.get(layer_name)
        if not isinstance(layers, (nn.ModuleList, nn.Sequential)) or not layers:
            continue
        num_layers = len(layers)
        if prefetch_value < 1.0:
            prefetch_size = 1 + int(round(prefetch_value * (num_layers - 1)))
        else:
            prefetch_size = int(prefetch_value)
        estimates.append(
            _EstimatedLayerwiseManager(
                layers_attr_str=layer_name,
                layer_bytes=estimate_layer_weight_bytes(layers),
                prefetch_size=prefetch_size,
                residency_policy=residency_policy,
                pin_cpu_memory=pin_cpu_memory,
            )
        )
    return estimates


def _unconfigured_layerwise_targets(
    *,
    component_name: str,
    module: LayerwiseOffloadableModuleMixin,
    current_mode: str,
    full_weight_bytes: int,
    current_pinned_bytes: int,
    coarse_transfer_work: int,
    num_inference_steps: int,
    prefetch_value: float,
    residency_policy: str,
    pin_cpu_memory: bool,
    allow_host_pin_reallocation: bool,
    allow_snapshot_offload: bool,
    tune_residency_policy: bool,
    component_used: bool,
    layer_uses_by_name: Mapping[str, tuple[int, ...]] | None,
    pageable_cost_multiplier: float,
    shared_memory_pool: bool = False,
    mapped_stream_cost_multiplier: int = 0,
) -> tuple[list[ResidencyTarget], int]:
    """Virtual layerwise frontier for a component still using coarse offload.

    Estimated layer stores expose the complete resident-layer and HostPin
    prefix frontier before managers exist. The selected state configures the
    real managers lazily, and the single validation warmup checks that estimate.
    """
    managers = _estimate_unconfigured_layerwise_managers(
        module=module,
        prefetch_value=prefetch_value,
        residency_policy=residency_policy,
        pin_cpu_memory=pin_cpu_memory,
    )
    if not managers:
        return [], 0
    managed_weight_bytes = sum(
        sum(manager.layer_weight_bytes().values()) for manager in managers
    )
    if managed_weight_bytes <= 0:
        return [], 0
    unmanaged_weight_bytes = max(0, full_weight_bytes - managed_weight_bytes)
    uses_per_request = (
        max(1, num_inference_steps)
        if component_used and is_dit_component_name(component_name)
        else int(component_used)
    )
    layer_uses = _layer_uses_for_managers(
        managers=managers,
        uses_by_layer_name=layer_uses_by_name,
        fallback_uses=uses_per_request,
    )
    empty_pins = tuple(() for _ in managers)
    layerwise_maximum_transfer_work = _layerwise_transfer_work_bytes(
        managers=managers,
        resident_layers=tuple(0 for _ in managers),
        pinned_layers=empty_pins,
        uses_per_streamed_layer=uses_per_request,
        layer_uses=layer_uses,
        pageable_cost_multiplier=pageable_cost_multiplier,
        shared_memory_pool=shared_memory_pool,
        mapped_stream_cost_multiplier=mapped_stream_cost_multiplier,
    )
    maximum_transfer_work = max(layerwise_maximum_transfer_work, coarse_transfer_work)
    coarse_savings = max(0, maximum_transfer_work - coarse_transfer_work)
    current_resident = current_mode == RESIDENT
    current_inactive_bytes = full_weight_bytes if current_resident else 0
    layer_host_store_bytes = [
        weight_bytes
        for manager in managers
        for weight_bytes in manager.layer_host_store_bytes().values()
    ]
    host_materialize_scratch = (
        sum(layer_host_store_bytes)
        if current_resident
        else max(layer_host_store_bytes, default=0)
    )
    resident_layer_targets = _layerwise_resident_targets(
        managers, layer_uses=layer_uses
    )
    if shared_memory_pool:
        resident_layer_targets = _shared_pool_resident_targets(
            resident_layer_targets, None
        )
    policy_frontiers = [
        (
            resident_layers,
            _layerwise_policy_targets(
                managers=managers,
                resident_layers=resident_layers,
                tune_policy=tune_residency_policy,
            ),
        )
        for resident_layers in resident_layer_targets
    ]
    # Same budget as the configured frontier. Every distinct layer size is a
    # separate HostPin group, so a component with uneven layers would
    # otherwise build a pin frontier too large to search at startup.
    max_pin_targets = min(
        MAX_LAYERWISE_PIN_TARGETS,
        max(
            1,
            MAX_LAYERWISE_COMPONENT_TARGETS
            // max(1, sum(len(policies) for _, policies in policy_frontiers)),
        ),
    )
    targets = []
    for resident_layers, policy_frontier in policy_frontiers:
        for policies in policy_frontier:
            resident_bytes = sum(
                manager.resident_weight_bytes(count, policy)
                for manager, count, policy in zip(managers, resident_layers, policies)
            )
            active_managed_bytes = _layerwise_active_peak_device_bytes(
                managers=managers,
                resident_layers=resident_layers,
                residency_policies=policies,
                layer_uses=layer_uses,
            )
            pin_targets = (
                _layerwise_pin_targets(
                    managers=managers,
                    resident_layers=resident_layers,
                    residency_policies=policies,
                    current_pinned_layers=empty_pins,
                    uses_per_streamed_layer=uses_per_request,
                    layer_uses=layer_uses,
                    max_targets=max_pin_targets,
                )
                if allow_host_pin_reallocation
                else [empty_pins]
            )
            for pinned_layers in pin_targets:
                pinned_bytes = sum(
                    sum(
                        manager.layer_host_store_bytes().get(layer_idx, 0)
                        for layer_idx in pinned_indices
                    )
                    for manager, pinned_indices in zip(managers, pinned_layers)
                )
                (
                    transfer_work,
                    overlappable_bytes,
                    overlappable_transfers,
                    total_calls,
                    has_repeated_streamed,
                ) = _layerwise_transfer_work_summary(
                    managers=managers,
                    resident_layers=resident_layers,
                    residency_policies=policies,
                    pinned_layers=pinned_layers,
                    uses_per_streamed_layer=uses_per_request,
                    layer_uses=layer_uses,
                    pageable_cost_multiplier=pageable_cost_multiplier,
                    shared_memory_pool=shared_memory_pool,
                    mapped_stream_cost_multiplier=mapped_stream_cost_multiplier,
                )
                # Unconfigured layerwise targets build anonymous host stores in
                # the same pool on shared-memory systems. Pinned bytes are added
                # across GPU phases by the planner; charge the remaining
                # pageable store bytes here so demoting a resident module cannot
                # claim fake physical pool savings.
                active_pageable_host_delta = (
                    max(0, managed_weight_bytes - pinned_bytes)
                    if shared_memory_pool
                    else 0
                )
                inactive_pageable_host_delta = (
                    max(0, managed_weight_bytes - pinned_bytes)
                    if shared_memory_pool and current_resident
                    else 0
                )
                transfer_work = _adjust_non_streaming_layerwise_work(
                    transfer_work,
                    full_weight_bytes=full_weight_bytes,
                    maximum_transfer_work=maximum_transfer_work,
                    has_repeated_streamed=has_repeated_streamed,
                    allow_snapshot_offload=allow_snapshot_offload,
                    component_used=component_used,
                )
                unclamped_savings = max(0, maximum_transfer_work - transfer_work)
                targets.append(
                    ResidencyTarget(
                        component_name=component_name,
                        residency_mode=current_mode,
                        target_residency_mode=LAYERWISE_OFFLOAD,
                        target_resident_weight_bytes=resident_bytes,
                        # Without measured stage compute time, transfer bytes
                        # alone do not establish that an unmeasured layerwise
                        # path beats the calibrated coarse path. Keep the
                        # unclamped value so workload.py can score verified
                        # compute overlap cleanly.
                        h2d_bytes_per_request=min(coarse_savings, unclamped_savings),
                        target_layerwise_resident_layers=resident_layers,
                        target_layerwise_residency_policies=(
                            policies
                            if tune_residency_policy
                            and _policy_affects_layerwise_layout(
                                managers, resident_layers
                            )
                            else None
                        ),
                        target_layerwise_pinned_layers=pinned_layers,
                        pinned_host_delta_bytes=pinned_bytes - current_pinned_bytes,
                        host_unpin_scratch_bytes=current_pinned_bytes,
                        host_pin_scratch_bytes=pinned_bytes,
                        host_materialize_scratch_bytes=host_materialize_scratch,
                        device_transition_delta_bytes=(
                            unmanaged_weight_bytes
                            - current_inactive_bytes
                            + inactive_pageable_host_delta
                        ),
                        active_device_delta_bytes=(
                            unmanaged_weight_bytes
                            + active_managed_bytes
                            - full_weight_bytes
                            + active_pageable_host_delta
                        ),
                        present_device_delta_bytes=(
                            unmanaged_weight_bytes
                            + active_managed_bytes
                            - full_weight_bytes
                            + active_pageable_host_delta
                        ),
                        inactive_device_delta_bytes=(
                            unmanaged_weight_bytes
                            - current_inactive_bytes
                            + inactive_pageable_host_delta
                        ),
                        target_device_weight_bytes=(
                            unmanaged_weight_bytes + resident_bytes
                        ),
                        target_pinned_host_bytes=pinned_bytes,
                        overlappable_streamed_bytes=overlappable_bytes,
                        overlappable_streamed_transfers=overlappable_transfers,
                        total_managed_layer_calls=total_calls,
                        unclamped_h2d_bytes_per_request=unclamped_savings,
                    )
                )
    return targets, maximum_transfer_work


def _layerwise_host_transition_bytes(
    *,
    managers: Sequence,
    current_pinned_layers: tuple[tuple[int, ...], ...],
    target_pinned_layers: tuple[tuple[int, ...], ...],
) -> tuple[int, int]:
    """Temporary host allocations needed by the release/acquire phases."""
    unpin_bytes = 0
    pin_bytes = 0
    for manager, current_indices, target_indices in zip(
        managers, current_pinned_layers, target_pinned_layers
    ):
        layer_bytes = manager.layer_host_store_bytes()
        current = set(current_indices)
        target = set(target_indices)
        unpin_bytes += sum(layer_bytes.get(index, 0) for index in current - target)
        pin_bytes += sum(layer_bytes.get(index, 0) for index in target - current)
    return unpin_bytes, pin_bytes


def collect_residency_targets(
    *,
    modules: Mapping[str, object],
    residency_mode_of: Callable[[str], str],
    baseline_residency_mode_of: Callable[[str], str] | None = None,
    explicit_residency_mode_of: Callable[[str], str | None],
    custom_strategy_names: Iterable[str],
    num_inference_steps: int,
    allow_host_pin_reallocation: bool = True,
    mixed_dtype_components: Iterable[str] = (),
    component_use_dtypes: Mapping[str, Collection[torch.dtype | None]] | None = None,
    required_resident_components: Iterable[str] = (),
    layerwise_tuning_of: Callable[[str, bool], tuple[float, float, str, str]]
    | None = None,
    layerwise_policy_is_explicit: Callable[[str, bool], bool] | None = None,
    pin_cpu_memory: bool = True,
    used_components: Iterable[str] | None = None,
    layerwise_layer_uses: Mapping[str, Mapping[str, tuple[int, ...]]] | None = None,
    host_transition_headroom_bytes: int | None = None,
    host_pin_headroom_bytes: int | None = None,
    request_duration_ns: int = 0,
    latency_upper_bound_ns_by_component: Mapping[str, int] | None = None,
    h2d_bandwidth: H2DBandwidth = DEFAULT_H2D_BANDWIDTH,
    shared_memory_pool: bool = False,
    mapped_stream_cost_multiplier: int = 0,
    reserved_cache_bytes_by_component: Mapping[str, int] | None = None,
) -> list[ResidencyTarget]:
    """Build bounded target-state frontiers for auto-managed components.

    Every option is expressed relative to the currently measured placement,
    but its transfer utility is absolute within the component's frontier.
    Including the current and lower-memory states lets later calibration rounds
    replace an earlier choice instead of being limited to monotonic upgrades.

    When both host constraints provably cannot bind and the component latency
    cap cannot flatten transfer utility, every pin subset except the unique
    maximum-utility one is dominated under the solver's latency-first ordering.
    Other large layerwise frontiers retain bounded samples across device, host,
    transition-scratch, and transfer-utility tradeoffs.
    """
    pageable_cost_multiplier = (
        1.0 if shared_memory_pool else h2d_bandwidth.pageable_cost_multiplier()
    )
    allow_snapshot_offload = not shared_memory_pool and _supports_snapshot_offload()
    custom_names = set(custom_strategy_names)
    mixed_dtype_names = set(mixed_dtype_components)
    required_resident_names = set(required_resident_components)
    measured_used_names = set(used_components) if used_components is not None else None
    if baseline_residency_mode_of is None:
        baseline_residency_mode_of = residency_mode_of
    constrain_host_transitions = True
    constrain_host_pin = True
    if (
        host_transition_headroom_bytes is not None
        or host_pin_headroom_bytes is not None
    ):
        seen_managers: set[int] = set()
        maximum_unpin_bytes = 0
        maximum_pin_bytes = 0
        for module in modules.values():
            if not isinstance(module, nn.Module):
                continue
            if isinstance(module, LayerwiseOffloadableModuleMixin) and (
                module.layerwise_offload_managers
            ):
                module_pin = 0
                for manager in module.layerwise_offload_managers:
                    manager_id = id(manager)
                    if manager_id in seen_managers:
                        continue
                    seen_managers.add(manager_id)
                    pinned = set(manager.pinned_layer_indices())
                    host_bytes = manager.layer_host_store_bytes()
                    maximum_unpin_bytes += sum(
                        host_bytes.get(layer_idx, 0) for layer_idx in pinned
                    )
                    module_pin += sum(
                        host_bytes.get(layer_idx, 0)
                        for layer_idx in manager.pinnable_layer_indices()
                        if layer_idx not in pinned
                    )
                if (
                    allow_snapshot_offload
                    and pin_cpu_memory
                    and not is_fsdp_managed_module(module)
                ):
                    module_pin = max(module_pin, _module_parameter_weight_bytes(module))
                maximum_pin_bytes += module_pin
            elif allow_snapshot_offload and not is_fsdp_managed_module(module):
                current_pinned = pinned_cpu_weight_bytes(module)
                maximum_unpin_bytes += current_pinned
                if pin_cpu_memory:
                    maximum_pin_bytes += max(
                        0, _module_parameter_weight_bytes(module) - current_pinned
                    )
        if host_transition_headroom_bytes is not None:
            constrain_host_transitions = max(
                maximum_unpin_bytes, maximum_pin_bytes
            ) > max(0, host_transition_headroom_bytes)
        if host_pin_headroom_bytes is not None:
            constrain_host_pin = maximum_pin_bytes > max(0, host_pin_headroom_bytes)
    candidates = []
    for name in sorted(modules):
        module = modules[name]
        if not isinstance(module, nn.Module):
            continue
        if name in custom_names:
            continue
        baseline_mode = baseline_residency_mode_of(name)
        if baseline_mode not in COMPONENT_RESIDENCY_MODES:
            continue
        if explicit_residency_mode_of(name) is not None:
            continue
        if is_fsdp_managed_module(module):
            continue
        component_layer_uses = (
            layerwise_layer_uses.get(name) if layerwise_layer_uses is not None else None
        )
        measured_layer_use = bool(
            component_layer_uses
            and any(
                count for counts in component_layer_uses.values() for count in counts
            )
        )
        current_mode = residency_mode_of(name)
        component_used = (
            measured_used_names is None
            or name in measured_used_names
            or measured_layer_use
        )
        if current_mode == RESIDENT and name in required_resident_names:
            # A runtime feature owns this hard requirement. Unset startup
            # residency is only an initial placement and remains tunable.
            continue

        dit_group = (
            isinstance(module, LayerwiseOffloadableModuleMixin)
            and module.layerwise_offload_dit_group_enabled
        )
        tune_residency_policy = bool(
            layerwise_policy_is_explicit is not None
            and not layerwise_policy_is_explicit(name, dit_group)
        )

        has_layerwise_managers = isinstance(
            module, LayerwiseOffloadableModuleMixin
        ) and bool(module.layerwise_offload_managers)
        if has_layerwise_managers and current_mode in (
            COMPONENT_OFFLOAD,
            SNAPSHOT_OFFLOAD,
        ):
            # Temporary managers used by offload-during-compile do not own the
            # serving placement. Only an effective layerwise mode proves that
            # these managers form the current serving frontier.
            continue
        # A configured manager exposes its measured layerwise frontier. Without
        # managers, the module is still in its ordinary current placement even
        # when the baseline policy requested layerwise offload. Build a virtual
        # frontier from that real state so an initial resident seed can still
        # be demoted after an OOM.
        frontier_mode = (
            LAYERWISE_OFFLOAD if has_layerwise_managers else COMPONENT_OFFLOAD
        )

        if frontier_mode == COMPONENT_OFFLOAD:
            if current_mode not in (COMPONENT_OFFLOAD, SNAPSHOT_OFFLOAD, RESIDENT):
                continue
            if is_layerwise_offloaded_module(module):
                # The module is layerwise-managed despite its configured mode
                # (e.g. the offload_during_compile window). Moving it behind
                # the manager would strand its bookkeeping.
                continue
            weight_bytes = _module_weight_bytes(module)
            if weight_bytes <= 0:
                continue
            param_weight_bytes = _module_parameter_weight_bytes(module)
            current_pinned_bytes = pinned_cpu_weight_bytes(module)
            current_resident = current_mode == RESIDENT
            current_snapshot = current_mode == SNAPSHOT_OFFLOAD
            current_component = current_mode == COMPONENT_OFFLOAD
            # Price an observed component-offload state with its live pinned vs
            # pageable storage and mmap-snapshot path; keep cold/unpinned costs
            # for transitions into component-offload from other placements.
            observed_component_avoids_writeback = (
                current_component
                and _observed_component_avoids_writeback(
                    module,
                    weight_bytes=weight_bytes,
                    mixed_dtype=name in mixed_dtype_names,
                    use_dtypes=(
                        component_use_dtypes.get(name)
                        if component_use_dtypes is not None
                        else None
                    ),
                )
            )
            component_transfer_work = _component_offload_transfer_work(
                weight_bytes,
                param_weight_bytes=param_weight_bytes,
                pinned_bytes=current_pinned_bytes if current_component else 0,
                avoids_writeback=observed_component_avoids_writeback,
                component_used=component_used,
                pageable_cost_multiplier=pageable_cost_multiplier,
            )
            virtual_targets: list[ResidencyTarget] = []
            maximum_transfer_work = 0
            if (
                isinstance(module, LayerwiseOffloadableModuleMixin)
                and layerwise_tuning_of is not None
                and name not in mixed_dtype_names
            ):
                prefetch_value, _, residency_policy, _ = layerwise_tuning_of(
                    name, dit_group
                )
                virtual_targets, maximum_transfer_work = (
                    _unconfigured_layerwise_targets(
                        component_name=name,
                        module=module,
                        current_mode=current_mode,
                        full_weight_bytes=weight_bytes,
                        current_pinned_bytes=current_pinned_bytes,
                        coarse_transfer_work=component_transfer_work,
                        num_inference_steps=num_inference_steps,
                        prefetch_value=prefetch_value,
                        residency_policy=residency_policy,
                        pin_cpu_memory=pin_cpu_memory,
                        allow_host_pin_reallocation=allow_host_pin_reallocation,
                        allow_snapshot_offload=allow_snapshot_offload,
                        tune_residency_policy=tune_residency_policy,
                        component_used=component_used,
                        layer_uses_by_name=component_layer_uses,
                        pageable_cost_multiplier=pageable_cost_multiplier,
                        shared_memory_pool=shared_memory_pool,
                        mapped_stream_cost_multiplier=mapped_stream_cost_multiplier,
                    )
                )
            emit_snapshot_offload = current_snapshot or (
                allow_snapshot_offload
                and (allow_host_pin_reallocation or not pin_cpu_memory)
            )
            if emit_snapshot_offload or maximum_transfer_work > 0:
                maximum_transfer_work = max(
                    maximum_transfer_work, component_transfer_work
                )
            resident_pinned_bytes = (
                0 if allow_host_pin_reallocation else current_pinned_bytes
            )
            # Keeping an already-pinned component-offload state is a no-op in
            # apply, so it retains its live pinned host footprint instead of
            # crediting unreleased pins to competing components.
            component_target_pinned_bytes = (
                current_pinned_bytes if current_component else 0
            )
            # Moving a resident module to pageable CPU leaves its anonymous
            # weights in the same physical pool on unified-memory devices.
            retained_host_bytes = (
                weight_bytes if shared_memory_pool and current_resident else 0
            )
            candidates.extend(
                [
                    ResidencyTarget(
                        component_name=name,
                        residency_mode=current_mode,
                        target_residency_mode=COMPONENT_OFFLOAD,
                        target_resident_weight_bytes=0,
                        h2d_bytes_per_request=max(
                            0, maximum_transfer_work - component_transfer_work
                        ),
                        pinned_host_delta_bytes=(
                            component_target_pinned_bytes - current_pinned_bytes
                        ),
                        host_unpin_scratch_bytes=(
                            0 if current_component else current_pinned_bytes
                        ),
                        host_materialize_scratch_bytes=(
                            weight_bytes if current_resident else 0
                        ),
                        device_transition_delta_bytes=(
                            (-weight_bytes + retained_host_bytes)
                            if current_resident
                            else 0
                        ),
                        active_device_delta_bytes=0,
                        inactive_device_delta_bytes=(
                            (-weight_bytes + retained_host_bytes)
                            if current_resident
                            else 0
                        ),
                        present_device_delta_bytes=(
                            (-weight_bytes + retained_host_bytes)
                            if current_resident
                            else 0
                        ),
                        current_placement=current_component,
                        target_device_weight_bytes=0,
                        target_pinned_host_bytes=component_target_pinned_bytes,
                    ),
                    ResidencyTarget(
                        component_name=name,
                        residency_mode=current_mode,
                        target_residency_mode=RESIDENT,
                        target_resident_weight_bytes=weight_bytes,
                        h2d_bytes_per_request=(
                            maximum_transfer_work
                            or (weight_bytes if component_used else 0)
                        ),
                        pinned_host_delta_bytes=(
                            resident_pinned_bytes - current_pinned_bytes
                        ),
                        host_unpin_scratch_bytes=max(
                            0, current_pinned_bytes - resident_pinned_bytes
                        ),
                        permanent_residency=True,
                        device_transition_delta_bytes=(
                            0 if current_resident else weight_bytes
                        ),
                        active_device_delta_bytes=0,
                        inactive_device_delta_bytes=(
                            0 if current_resident else weight_bytes
                        ),
                        present_device_delta_bytes=0,
                        current_placement=current_resident,
                        target_device_weight_bytes=weight_bytes,
                        target_pinned_host_bytes=resident_pinned_bytes,
                    ),
                ]
            )
            if emit_snapshot_offload:
                snapshot_pin_bytes = (
                    current_pinned_bytes
                    if current_snapshot
                    else (
                        param_weight_bytes
                        if pin_cpu_memory and allow_snapshot_offload
                        else 0
                    )
                )
                snapshot_transfer_work = _snapshot_offload_transfer_work(
                    weight_bytes,
                    param_weight_bytes=param_weight_bytes,
                    pinned_bytes=snapshot_pin_bytes,
                    component_used=component_used,
                    pageable_cost_multiplier=pageable_cost_multiplier,
                )
                candidates.append(
                    ResidencyTarget(
                        component_name=name,
                        residency_mode=current_mode,
                        target_residency_mode=SNAPSHOT_OFFLOAD,
                        target_resident_weight_bytes=0,
                        h2d_bytes_per_request=max(
                            0, maximum_transfer_work - snapshot_transfer_work
                        ),
                        pinned_host_delta_bytes=(
                            snapshot_pin_bytes - current_pinned_bytes
                        ),
                        host_unpin_scratch_bytes=max(
                            0, current_pinned_bytes - snapshot_pin_bytes
                        ),
                        host_pin_scratch_bytes=max(
                            0, snapshot_pin_bytes - current_pinned_bytes
                        ),
                        host_materialize_scratch_bytes=(
                            weight_bytes if current_resident else 0
                        ),
                        device_transition_delta_bytes=(
                            -weight_bytes if current_resident else 0
                        ),
                        active_device_delta_bytes=0,
                        inactive_device_delta_bytes=(
                            -weight_bytes if current_resident else 0
                        ),
                        present_device_delta_bytes=(
                            -weight_bytes if current_resident else 0
                        ),
                        current_placement=current_snapshot,
                        target_device_weight_bytes=0,
                        target_pinned_host_bytes=snapshot_pin_bytes,
                    )
                )
            candidates.extend(virtual_targets)
            continue

        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            continue
        managers = list(module.layerwise_offload_managers)
        if not managers:
            continue
        enabled = {manager.enabled for manager in managers}
        if len(enabled) != 1:
            logger.warning(
                "Skipping auto residency for %s: layerwise groups disagree on "
                "whether offload is enabled",
                name,
            )
            continue
        current_permanent = not enabled.pop()
        if current_permanent != (current_mode == RESIDENT):
            # The module is layerwise-managed despite its configured mode
            # or is hard-required resident by a different owner.
            continue
        managed_weight_bytes = sum(
            sum(manager.layer_weight_bytes().values()) for manager in managers
        )
        if managed_weight_bytes <= 0:
            continue
        # A layerwise DiT re-streams its layers once per denoise forward;
        # every other offloaded component transfers once per request.
        uses_per_request = (
            max(1, num_inference_steps)
            if component_used and is_dit_component_name(name)
            else int(component_used)
        )
        layer_uses = _layer_uses_for_managers(
            managers=managers,
            uses_by_layer_name=component_layer_uses,
            fallback_uses=uses_per_request,
        )
        current_resident_layers = tuple(manager.resident_layers for manager in managers)
        current_residency_policies = tuple(
            manager.residency_policy for manager in managers
        )
        current_pinned_layers = tuple(
            manager.pinned_layer_indices() for manager in managers
        )
        current_peak_device_bytes = (
            managed_weight_bytes
            if current_permanent
            else _layerwise_active_peak_device_bytes(
                managers=managers,
                resident_layers=current_resident_layers,
                residency_policies=current_residency_policies,
                layer_uses=layer_uses,
            )
        )
        current_inactive_device_bytes = managed_weight_bytes if current_permanent else 0
        current_pinned_bytes = sum(
            manager.pinned_host_weight_bytes() for manager in managers
        )
        # Page cache actually reserved in the worker budget for this component's
        # streamed cache-backed layers on a shared pool; credited when a
        # permanent placement stops streaming them.
        if current_permanent or not shared_memory_pool:
            current_cache_bytes = 0
        elif reserved_cache_bytes_by_component is not None:
            current_cache_bytes = max(
                0, int(reserved_cache_bytes_by_component.get(name, 0))
            )
        else:
            current_cache_bytes = _layerwise_streamed_mapped_bytes(
                managers=managers,
                resident_layers=current_resident_layers,
                residency_policies=current_residency_policies,
                layer_uses=layer_uses,
                repeated=is_dit_component_name(name),
            )
        layerwise_maximum_transfer_work = _layerwise_transfer_work_bytes(
            managers=managers,
            resident_layers=tuple(0 for _ in managers),
            pinned_layers=tuple(() for _ in managers),
            uses_per_streamed_layer=uses_per_request,
            layer_uses=layer_uses,
            pageable_cost_multiplier=pageable_cost_multiplier,
            shared_memory_pool=shared_memory_pool,
            mapped_stream_cost_multiplier=mapped_stream_cost_multiplier,
        )
        full_weight_bytes = max(_module_weight_bytes(module), managed_weight_bytes)
        param_weight_bytes = max(
            _module_parameter_weight_bytes(module), managed_weight_bytes
        )
        unmanaged_weight_bytes = max(0, full_weight_bytes - managed_weight_bytes)
        host_resident_bytes = (
            0
            if current_permanent
            else min(unmanaged_weight_bytes, _host_resident_table_weight_bytes(module))
        )
        component_transfer_work = _component_offload_transfer_work(
            full_weight_bytes,
            component_used=component_used,
            pageable_cost_multiplier=pageable_cost_multiplier,
        )
        maximum_transfer_work = max(
            layerwise_maximum_transfer_work, component_transfer_work
        )
        latency_upper_bound_ns = request_duration_ns
        if latency_upper_bound_ns_by_component is not None:
            latency_upper_bound_ns = latency_upper_bound_ns_by_component.get(
                name, latency_upper_bound_ns
            )
        pin_utility_cannot_saturate = (
            latency_upper_bound_ns > 0
            and h2d_bandwidth.transfer_ns(maximum_transfer_work)
            <= latency_upper_bound_ns
        )

        empty_resident_layers = tuple(0 for _ in managers)
        empty_pinned_layers = tuple(() for _ in managers)
        unpin_scratch, _ = _layerwise_host_transition_bytes(
            managers=managers,
            current_pinned_layers=current_pinned_layers,
            target_pinned_layers=empty_pinned_layers,
        )
        if name not in mixed_dtype_names:
            # Coarse offload keeps a full anonymous host copy in the shared pool.
            offload_pool_delta = (
                full_weight_bytes - current_cache_bytes if shared_memory_pool else 0
            )
            candidates.append(
                ResidencyTarget(
                    component_name=name,
                    residency_mode=frontier_mode,
                    target_residency_mode=COMPONENT_OFFLOAD,
                    target_resident_weight_bytes=0,
                    h2d_bytes_per_request=max(
                        0, maximum_transfer_work - component_transfer_work
                    ),
                    target_layerwise_resident_layers=empty_resident_layers,
                    target_layerwise_pinned_layers=empty_pinned_layers,
                    pinned_host_delta_bytes=-current_pinned_bytes,
                    host_unpin_scratch_bytes=unpin_scratch,
                    device_transition_delta_bytes=(
                        (-full_weight_bytes + offload_pool_delta)
                        if current_permanent
                        else offload_pool_delta
                    ),
                    active_device_delta_bytes=(
                        managed_weight_bytes
                        - current_peak_device_bytes
                        + host_resident_bytes
                        + offload_pool_delta
                    ),
                    present_device_delta_bytes=(
                        managed_weight_bytes
                        - current_peak_device_bytes
                        + host_resident_bytes
                        + offload_pool_delta
                    ),
                    inactive_device_delta_bytes=(
                        -current_inactive_device_bytes + offload_pool_delta
                    ),
                    target_device_weight_bytes=0,
                    target_pinned_host_bytes=0,
                )
            )
            if allow_snapshot_offload and (
                allow_host_pin_reallocation or not pin_cpu_memory
            ):
                snapshot_pin_bytes = param_weight_bytes if pin_cpu_memory else 0
                snapshot_transfer_work = _snapshot_offload_transfer_work(
                    full_weight_bytes,
                    param_weight_bytes=param_weight_bytes,
                    pinned_bytes=snapshot_pin_bytes,
                    component_used=component_used,
                    pageable_cost_multiplier=pageable_cost_multiplier,
                )
                candidates.append(
                    ResidencyTarget(
                        component_name=name,
                        residency_mode=frontier_mode,
                        target_residency_mode=SNAPSHOT_OFFLOAD,
                        target_resident_weight_bytes=0,
                        h2d_bytes_per_request=max(
                            0, maximum_transfer_work - snapshot_transfer_work
                        ),
                        target_layerwise_resident_layers=empty_resident_layers,
                        target_layerwise_pinned_layers=empty_pinned_layers,
                        pinned_host_delta_bytes=(
                            snapshot_pin_bytes - current_pinned_bytes
                        ),
                        host_unpin_scratch_bytes=unpin_scratch,
                        host_pin_scratch_bytes=snapshot_pin_bytes,
                        device_transition_delta_bytes=(
                            -full_weight_bytes if current_permanent else 0
                        ),
                        active_device_delta_bytes=(
                            managed_weight_bytes
                            - current_peak_device_bytes
                            + host_resident_bytes
                        ),
                        present_device_delta_bytes=(
                            managed_weight_bytes
                            - current_peak_device_bytes
                            + host_resident_bytes
                        ),
                        inactive_device_delta_bytes=-current_inactive_device_bytes,
                        target_device_weight_bytes=0,
                        target_pinned_host_bytes=snapshot_pin_bytes,
                    )
                )

        resident_layer_targets = _layerwise_resident_targets(
            managers,
            layer_uses=layer_uses,
            current_resident_layers=current_resident_layers,
        )
        if shared_memory_pool:
            max_layer_uses = max(
                (max(counts) for counts in (layer_uses or ()) if counts),
                default=0,
            )
            keep_full = (
                [tuple(manager.num_layers for manager in managers)]
                if max_layer_uses >= SHARED_POOL_STAGE_RESIDENT_MIN_USES
                and managed_weight_bytes <= SHARED_POOL_STAGE_RESIDENT_MAX_BYTES
                else []
            )
            resident_layer_targets = _shared_pool_resident_targets(
                resident_layer_targets, current_resident_layers, keep=keep_full
            )
        layerwise_layouts = [
            (target_resident_layers, target_policies)
            for target_resident_layers in resident_layer_targets
            for target_policies in _layerwise_policy_targets(
                managers=managers,
                resident_layers=target_resident_layers,
                tune_policy=tune_residency_policy,
            )
        ]
        max_pin_targets = min(
            MAX_LAYERWISE_PIN_TARGETS,
            max(1, MAX_LAYERWISE_COMPONENT_TARGETS // len(layerwise_layouts)),
        )
        for target_resident_layers, target_policies in layerwise_layouts:
            target_resident_bytes = sum(
                manager.resident_weight_bytes(count, policy)
                for manager, count, policy in zip(
                    managers, target_resident_layers, target_policies
                )
            )
            target_peak_device_bytes = _layerwise_active_peak_device_bytes(
                managers=managers,
                resident_layers=target_resident_layers,
                residency_policies=target_policies,
                layer_uses=layer_uses,
            )
            pin_targets = (
                _layerwise_pin_targets(
                    managers=managers,
                    resident_layers=target_resident_layers,
                    residency_policies=target_policies,
                    current_pinned_layers=current_pinned_layers,
                    uses_per_streamed_layer=uses_per_request,
                    layer_uses=layer_uses,
                    constrain_host_transitions=constrain_host_transitions,
                    maximum_utility_only=(
                        not constrain_host_transitions
                        and not constrain_host_pin
                        and pin_utility_cannot_saturate
                    ),
                    max_targets=max_pin_targets,
                )
                if allow_host_pin_reallocation
                else [current_pinned_layers]
            )
            if (
                target_resident_layers == current_resident_layers
                and target_policies == current_residency_policies
                and current_pinned_layers not in pin_targets
            ):
                # relative utility is anchored to the measured placement;
                # keep that exact state when every other pin subset folds
                # into its maximum-utility representative
                pin_targets.append(current_pinned_layers)
            for target_pinned_layers in pin_targets:
                target_pinned_bytes = sum(
                    sum(
                        manager.layer_host_store_bytes().get(layer_idx, 0)
                        for layer_idx in pinned_indices
                    )
                    for manager, pinned_indices in zip(managers, target_pinned_layers)
                )
                (
                    target_transfer_work,
                    overlappable_bytes,
                    overlappable_transfers,
                    total_calls,
                    has_repeated_streamed,
                ) = _layerwise_transfer_work_summary(
                    managers=managers,
                    resident_layers=target_resident_layers,
                    residency_policies=target_policies,
                    pinned_layers=target_pinned_layers,
                    uses_per_streamed_layer=uses_per_request,
                    layer_uses=layer_uses,
                    pageable_cost_multiplier=pageable_cost_multiplier,
                    shared_memory_pool=shared_memory_pool,
                    mapped_stream_cost_multiplier=mapped_stream_cost_multiplier,
                )
                target_transfer_work = _adjust_non_streaming_layerwise_work(
                    target_transfer_work,
                    full_weight_bytes=full_weight_bytes,
                    maximum_transfer_work=maximum_transfer_work,
                    has_repeated_streamed=has_repeated_streamed,
                    allow_snapshot_offload=allow_snapshot_offload,
                    component_used=component_used,
                )
                unpin_scratch, pin_scratch = _layerwise_host_transition_bytes(
                    managers=managers,
                    current_pinned_layers=current_pinned_layers,
                    target_pinned_layers=target_pinned_layers,
                )
                candidates.append(
                    ResidencyTarget(
                        component_name=name,
                        residency_mode=frontier_mode,
                        target_residency_mode=LAYERWISE_OFFLOAD,
                        target_resident_weight_bytes=target_resident_bytes,
                        h2d_bytes_per_request=(
                            maximum_transfer_work - target_transfer_work
                        ),
                        target_layerwise_resident_layers=target_resident_layers,
                        target_layerwise_residency_policies=(
                            target_policies
                            if tune_residency_policy
                            and _policy_affects_layerwise_layout(
                                managers, target_resident_layers
                            )
                            else None
                        ),
                        target_layerwise_pinned_layers=target_pinned_layers,
                        pinned_host_delta_bytes=(
                            target_pinned_bytes - current_pinned_bytes
                        ),
                        host_unpin_scratch_bytes=unpin_scratch,
                        host_pin_scratch_bytes=pin_scratch,
                        device_transition_delta_bytes=(
                            -managed_weight_bytes if current_permanent else 0
                        ),
                        active_device_delta_bytes=(
                            target_peak_device_bytes - current_peak_device_bytes
                        ),
                        inactive_device_delta_bytes=(-current_inactive_device_bytes),
                        present_device_delta_bytes=(-current_inactive_device_bytes),
                        current_placement=(
                            not current_permanent
                            and target_resident_layers == current_resident_layers
                            and target_policies == current_residency_policies
                            and target_pinned_layers == current_pinned_layers
                        ),
                        target_device_weight_bytes=(
                            unmanaged_weight_bytes
                            - host_resident_bytes
                            + target_resident_bytes
                        ),
                        target_pinned_host_bytes=target_pinned_bytes,
                        overlappable_streamed_bytes=overlappable_bytes,
                        overlappable_streamed_transfers=overlappable_transfers,
                        total_managed_layer_calls=total_calls,
                    )
                )

        # Layerwise stores have one fixed dtype, while both coarse strategies
        # cast at every declared use. A mixed-dtype component may be tuned within
        # its current strategy family, but crossing that boundary would change
        # its numerical path.
        if name in mixed_dtype_names:
            continue

        full_resident_layers = tuple(manager.num_layers for manager in managers)
        # Fully resident layers never read their host stores, so their pins can
        # be released and reused. Every worker plans against its non-overlapping
        # HostPin and transition-headroom share before repacking concurrently.
        permanent_pin_targets = [current_pinned_layers]
        if allow_host_pin_reallocation:
            permanent_pin_targets.append(tuple(() for _ in managers))
        for permanent_pins in dict.fromkeys(permanent_pin_targets):
            permanent_pinned_bytes = sum(
                sum(
                    manager.layer_host_store_bytes().get(layer_idx, 0)
                    for layer_idx in pinned_indices
                )
                for manager, pinned_indices in zip(managers, permanent_pins)
            )
            unpin_scratch, pin_scratch = _layerwise_host_transition_bytes(
                managers=managers,
                current_pinned_layers=current_pinned_layers,
                target_pinned_layers=permanent_pins,
            )
            released_cache_bytes = current_cache_bytes if shared_memory_pool else 0
            candidates.append(
                ResidencyTarget(
                    component_name=name,
                    residency_mode=frontier_mode,
                    target_residency_mode=RESIDENT,
                    target_resident_weight_bytes=managed_weight_bytes,
                    h2d_bytes_per_request=maximum_transfer_work,
                    target_layerwise_resident_layers=full_resident_layers,
                    target_layerwise_pinned_layers=permanent_pins,
                    pinned_host_delta_bytes=(
                        permanent_pinned_bytes - current_pinned_bytes
                    ),
                    host_unpin_scratch_bytes=unpin_scratch,
                    host_pin_scratch_bytes=pin_scratch,
                    # Layer-by-layer materialization releases mapped pages as
                    # each device layer lands, so shared-pool transition costs net.
                    device_transition_delta_bytes=(
                        0
                        if current_permanent
                        else full_weight_bytes - released_cache_bytes
                    ),
                    permanent_residency=True,
                    active_device_delta_bytes=(
                        managed_weight_bytes
                        - current_peak_device_bytes
                        + host_resident_bytes
                        - released_cache_bytes
                    ),
                    # Stage-scoped resident layers are released after the use,
                    # so the complete managed footprint is new elsewhere.
                    inactive_device_delta_bytes=(
                        managed_weight_bytes
                        - current_inactive_device_bytes
                        + host_resident_bytes
                        - released_cache_bytes
                    ),
                    present_device_delta_bytes=(
                        managed_weight_bytes
                        - current_inactive_device_bytes
                        + host_resident_bytes
                        - released_cache_bytes
                    ),
                    current_placement=(
                        current_permanent and permanent_pins == current_pinned_layers
                    ),
                    target_device_weight_bytes=full_weight_bytes,
                    target_pinned_host_bytes=permanent_pinned_bytes,
                    released_cache_bytes=released_cache_bytes,
                )
            )
    return candidates
