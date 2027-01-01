# SPDX-License-Identifier: Apache-2.0
"""Apply placement changes and retain enough state to commit or roll them back."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HOST_COPY_RESERVE_BYTES,
    host_memory_available_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
    release_unused_pinned_memory,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
    RESIDENT,
    SNAPSHOT_OFFLOAD,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    is_fsdp_managed_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    GIB_BYTES,
    AppliedResidencyChange,
    AutoResidencyPlan,
    AutoResidencyRollbackError,
    ResidencyTarget,
    describe_error,
    residency_device_growth_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    capture_weight_snapshot,
    clear_weight_snapshot,
    pinned_cpu_weight_bytes,
    prepare_snapshot_offload,
    release_pinned_cpu_weights,
    restore_weight_snapshot,
    weight_snapshot,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.server_args import ServerArgs


def apply_residency_changes(
    *,
    plan: AutoResidencyPlan,
    modules: Mapping[str, object],
    server_args: ServerArgs,
    rank: int | None = None,
) -> list[AppliedResidencyChange]:
    """Apply complete target states transactionally on this rank.

    Component-offload targets move back to CPU immediately; resident targets
    materialize on the local device before validation. Layerwise targets may
    change resident counts and HostPin placement or disable the streaming
    hooks entirely. Because targets can move in either direction, a later
    calibration round can replace an earlier placement.

    Raises on failure after undoing the changes already applied, so a
    caller observing an exception knows this rank is back on the original
    strategy -- unless the undo itself fails, which raises
    ``AutoResidencyRollbackError`` (the rank is in a mixed state and startup
    must abort).
    """
    applied: list[AppliedResidencyChange] = []
    previous_host_pin_budget_state = None
    try:
        ordered_changes = sorted(plan.changes, key=_apply_order_key)
        resident_only = bool(ordered_changes) and all(
            candidate.target_mode() == RESIDENT for candidate in ordered_changes
        )
        if rank is not None and rank in plan.host_pin_target_bytes_by_rank:
            previous_host_pin_budget_state = (
                server_args.host_pin_budget().set_spendable_capacity(
                    plan.host_pin_target_bytes_by_rank[rank]
                )
            )
        snapshots: dict[str, AppliedResidencyChange] = {}
        for candidate in ordered_changes:
            if candidate.component_name in snapshots:
                raise RuntimeError(
                    f"multiple placement options selected for "
                    f"{candidate.component_name!r}"
                )
            snapshots[candidate.component_name] = _snapshot_before_change(
                candidate,
                module=modules.get(candidate.component_name),
                server_args=server_args,
                previous_host_pin_budget_state=previous_host_pin_budget_state,
            )
        pinning_changes = [
            candidate
            for candidate in ordered_changes
            if _is_layerwise_transition(candidate)
            and snapshots[candidate.component_name].previous_layerwise_configured
            and not (resident_only and candidate.target_mode() == RESIDENT)
            and candidate.target_layerwise_pinned_layers
            != snapshots[candidate.component_name].previous_layerwise_pinned_layers
        ]
        coarse_pin_releases = [
            candidate
            for candidate in ordered_changes
            if _needs_coarse_pin_release(
                candidate,
                module=snapshots[candidate.component_name].module_ref,
                resident_only=resident_only,
            )
        ]
        _check_host_transition_headroom(ordered_changes)
        # Release every old allowance and flush cached pinned blocks before any
        # new pin, so a handoff between components never oversubscribes HostPin.
        for candidate in pinning_changes:
            snapshot = snapshots[candidate.component_name]
            applied.append(snapshot)
            module = snapshot.module_ref
            assert isinstance(module, LayerwiseOffloadableModuleMixin)
            module.release_layerwise_pins_outside(
                candidate.target_layerwise_pinned_layers or ()
            )
        for candidate in coarse_pin_releases:
            snapshot = snapshots[candidate.component_name]
            applied.append(snapshot)
            module = snapshot.module_ref
            assert isinstance(module, nn.Module)
            release_pinned_cpu_weights(module)
        if pinning_changes or coarse_pin_releases:
            release_unused_pinned_memory()
        unpinned_first = {
            candidate.component_name
            for candidate in (*pinning_changes, *coarse_pin_releases)
        }
        for candidate in ordered_changes:
            snapshot = snapshots[candidate.component_name]
            if candidate.component_name not in unpinned_first:
                applied.append(snapshot)
            if _is_layerwise_transition(candidate):
                _apply_layerwise_target(
                    candidate,
                    module=snapshot.module_ref,
                    configure=not snapshot.previous_layerwise_configured,
                    keep_pins=resident_only,
                    server_args=server_args,
                )
            else:
                _apply_component_target(
                    candidate,
                    module=snapshot.module_ref,
                    keep_snapshot=resident_only,
                    server_args=server_args,
                )
    except Exception as apply_error:
        try:
            rollback_residency_changes(
                applied=applied, modules=modules, server_args=server_args
            )
            if previous_host_pin_budget_state is not None and not applied:
                server_args.host_pin_budget().restore_capacity(
                    previous_host_pin_budget_state
                )
        except Exception as rollback_error:
            raise AutoResidencyRollbackError(
                f"residency adjustment failed ({describe_error(apply_error)}) and rollback "
                f"failed ({describe_error(rollback_error)})"
            ) from apply_error
        raise
    return applied


def _apply_order_key(candidate: ResidencyTarget) -> tuple:
    # device-freeing changes first, so later ones materialize into freed memory
    return (
        candidate.device_transition_delta_bytes,
        max(candidate.active_device_delta_bytes, candidate.inactive_device_delta_bytes),
        candidate.pinned_host_delta_bytes,
        candidate.option_key(),
    )


def _is_layerwise_transition(candidate: ResidencyTarget) -> bool:
    return LAYERWISE_OFFLOAD in (candidate.residency_mode, candidate.target_mode())


def _needs_coarse_pin_release(
    candidate: ResidencyTarget, *, module: object, resident_only: bool
) -> bool:
    if resident_only and candidate.target_mode() == RESIDENT:
        return False
    if (
        candidate.residency_mode == SNAPSHOT_OFFLOAD
        and candidate.target_mode() != SNAPSHOT_OFFLOAD
    ):
        return True
    return (
        candidate.residency_mode == COMPONENT_OFFLOAD
        and (
            candidate.target_mode() != SNAPSHOT_OFFLOAD
            or candidate.target_pinned_host_bytes == 0
        )
        and isinstance(module, nn.Module)
        and pinned_cpu_weight_bytes(module) > 0
    )


def _snapshot_before_change(
    candidate: ResidencyTarget,
    *,
    module: object,
    server_args: ServerArgs,
    previous_host_pin_budget_state: tuple[int, int] | None,
) -> AppliedResidencyChange:
    """Check one target against its module and record what rollback restores."""
    name = candidate.component_name
    if not isinstance(module, nn.Module):
        raise RuntimeError(f"residency target {name!r} is missing")
    layerwise_transition = _is_layerwise_transition(candidate)
    if layerwise_transition and not isinstance(module, LayerwiseOffloadableModuleMixin):
        raise RuntimeError(
            f"residency target {name!r} lost its "
            "layerwise offload capability between planning and apply"
        )
    if candidate.target_mode() == SNAPSHOT_OFFLOAD and is_fsdp_managed_module(module):
        raise RuntimeError(
            f"residency target {name!r} is FSDP-managed and cannot use snapshot-offload"
        )
    if candidate.residency_mode in (COMPONENT_OFFLOAD, SNAPSHOT_OFFLOAD) and (
        is_layerwise_offloaded_module(module)
    ):
        raise RuntimeError(
            f"residency target {name!r} became "
            "layerwise-managed between planning and apply"
        )
    previous_snapshot_pinned = (
        candidate.residency_mode == SNAPSHOT_OFFLOAD
        and pinned_cpu_weight_bytes(module) > 0
    )
    common = dict(
        component_name=name,
        residency_mode=candidate.residency_mode,
        module_ref=module,
        previous_auto_residency_mode=server_args.auto_residency_mode(name),
        previous_host_pin_budget_state=previous_host_pin_budget_state,
        applied_device_delta_bytes=residency_device_growth_bytes(candidate),
        previous_snapshot_pinned=previous_snapshot_pinned,
        target_residency_mode=candidate.target_mode(),
    )
    if not layerwise_transition:
        return AppliedResidencyChange(**common)
    configured = bool(module.layerwise_offload_managers)
    managers = module.layerwise_offload_managers if configured else ()
    enabled = {manager.enabled for manager in managers} if configured else {False}
    if len(enabled) != 1:
        raise RuntimeError(
            f"placement target {name!r} has mixed layerwise manager states"
        )
    if candidate.target_layerwise_pinned_layers is None:
        raise RuntimeError(
            f"layerwise placement {candidate.option_key()!r} has no host pin target"
        )
    previous_pinned = module.layerwise_pinned_layers() if configured else ()
    return AppliedResidencyChange(
        **common,
        previous_layerwise_resident_layers=tuple(
            manager.resident_layers for manager in managers
        ),
        previous_layerwise_residency_policies=(
            module.layerwise_residency_policies() if configured else ()
        ),
        previous_layerwise_pinned_layers=previous_pinned,
        previous_layerwise_offload_enabled=enabled.pop(),
        previous_layerwise_configured=configured,
        pinned_host_changed=(
            candidate.target_layerwise_pinned_layers != previous_pinned
            if configured
            else any(candidate.target_layerwise_pinned_layers)
        ),
    )


def _check_host_transition_headroom(changes: Sequence[ResidencyTarget]) -> None:
    changes = [
        candidate
        for candidate in changes
        if candidate.host_unpin_scratch_bytes
        or candidate.host_pin_scratch_bytes
        or candidate.host_materialize_scratch_bytes
    ]
    if not changes:
        return
    host_headroom = max(0, host_memory_available_bytes() - HOST_COPY_RESERVE_BYTES)
    required_host_headroom = max(
        sum(candidate.host_unpin_scratch_bytes for candidate in changes),
        sum(candidate.host_pin_scratch_bytes for candidate in changes),
        sum(candidate.host_materialize_scratch_bytes for candidate in changes),
    )
    if required_host_headroom > host_headroom:
        raise MemoryError(
            "host memory changed after planning: placement transition needs "
            f"{required_host_headroom / GIB_BYTES:.2f} GiB "
            f"but {host_headroom / GIB_BYTES:.2f} GiB is available"
        )


def _apply_layerwise_target(
    candidate: ResidencyTarget,
    *,
    module: object,
    configure: bool,
    keep_pins: bool,
    server_args: ServerArgs,
) -> None:
    name = candidate.component_name
    target_mode = candidate.target_mode()
    assert isinstance(module, LayerwiseOffloadableModuleMixin)
    if configure:
        module.configure_layerwise_offload(
            server_args,
            pin_budget=server_args.host_pin_budget(),
            component_name=name,
            pin_during_initialization=False,
        )
        if not module.layerwise_offload_managers:
            raise RuntimeError(
                f"residency target {name!r} did not configure any layerwise groups"
            )
    # A resident-only round keeps the host stores pinned until commit, so a
    # failed validation can stream again without re-pinning.
    if not (keep_pins and target_mode == RESIDENT):
        module.set_layerwise_pinned_layers(
            candidate.target_layerwise_pinned_layers or ()
        )
    if target_mode == COMPONENT_OFFLOAD:
        module.remove_layerwise_offload(to_cpu=True)
        server_args.set_auto_residency_mode(name, COMPONENT_OFFLOAD)
        return
    if target_mode == SNAPSHOT_OFFLOAD:
        module.remove_layerwise_offload(to_cpu=True)
        server_args.set_auto_residency_mode(name, SNAPSHOT_OFFLOAD)
        _prepare_snapshot_target(candidate, module=module, server_args=server_args)
        return
    if target_mode == RESIDENT:
        server_args.set_auto_residency_mode(name, RESIDENT)
        if is_layerwise_offloaded_module(module):
            module.restore_non_layer_weights()
            module.disable_offload()
        return
    if not is_layerwise_offloaded_module(module):
        module.enable_offload()
    server_args.set_auto_residency_mode(name, LAYERWISE_OFFLOAD)
    if candidate.target_layerwise_resident_layers is None:
        raise RuntimeError(
            f"layerwise placement {candidate.option_key()!r} has no "
            "resident-layer target"
        )
    module.set_layerwise_residency_layout(
        candidate.target_layerwise_resident_layers,
        candidate.target_layerwise_residency_policies
        or module.layerwise_residency_policies(),
    )


def _prepare_snapshot_target(
    candidate: ResidencyTarget, *, module: nn.Module, server_args: ServerArgs
) -> None:
    pin_budget = (
        server_args.host_pin_budget()
        if candidate.target_pinned_host_bytes > 0
        and current_platform.is_cuda()
        and torch.cuda.is_available()
        else None
    )
    prepare_snapshot_offload(
        module,
        pin_budget=pin_budget,
        component_name=candidate.component_name,
    )


def _apply_component_target(
    candidate: ResidencyTarget,
    *,
    module: object,
    keep_snapshot: bool,
    server_args: ServerArgs,
) -> None:
    name = candidate.component_name
    target_mode = candidate.target_mode()
    assert isinstance(module, nn.Module)
    if target_mode == RESIDENT:
        cleared = False
        if (
            candidate.residency_mode == SNAPSHOT_OFFLOAD
            and keep_snapshot
            and weight_snapshot(module) is None
        ):
            # Keep pinned CPU weights until commit so rollback avoids D2H and re-pinning.
            capture_weight_snapshot(module)
        elif not keep_snapshot:
            cleared = clear_weight_snapshot(module)
        server_args.set_auto_residency_mode(name, RESIDENT)
        if not is_fsdp_managed_module(module):
            module.to(current_platform.get_local_torch_device(), non_blocking=True)
        if cleared:
            release_unused_pinned_memory()
    elif target_mode == COMPONENT_OFFLOAD:
        release_pinned_cpu_weights(module)
        server_args.set_auto_residency_mode(name, COMPONENT_OFFLOAD)
        module.to("cpu")
    elif target_mode == SNAPSHOT_OFFLOAD:
        server_args.set_auto_residency_mode(name, SNAPSHOT_OFFLOAD)
        _prepare_snapshot_target(candidate, module=module, server_args=server_args)
    else:
        raise RuntimeError(f"unsupported target mode {target_mode!r} for {name!r}")


def commit_residency_changes(
    *,
    applied: Iterable[AppliedResidencyChange],
    modules: Mapping[str, object],
    server_args: ServerArgs,
) -> None:
    """Release rollback-only stores after post-adjustment validation succeeds."""
    released_snapshot = False
    for adjustment in applied:
        if server_args.residency_mode(adjustment.component_name) != RESIDENT:
            continue
        if adjustment.previous_layerwise_resident_layers is not None:
            module = _adjusted_module(adjustment, modules)
            if not isinstance(module, LayerwiseOffloadableModuleMixin):
                raise RuntimeError(
                    f"residency target {adjustment.component_name!r} lost its "
                    "layerwise offload capability before commit"
                )
            module.finalize_resident_layerwise_placement()
        elif adjustment.residency_mode == SNAPSHOT_OFFLOAD:
            module = _adjusted_module(adjustment, modules)
            if isinstance(module, nn.Module) and clear_weight_snapshot(module):
                released_snapshot = True
    if released_snapshot:
        release_unused_pinned_memory()


def rollback_residency_changes(
    *,
    applied: Iterable[AppliedResidencyChange],
    modules: Mapping[str, object],
    server_args: ServerArgs,
) -> None:
    """Restore the exact placement that preceded a target-state change.

    Every change is undone even when one of them fails; the collected
    failures are re-raised at the end so one broken component cannot leave
    the later (earlier-applied) ones adjusted.
    """
    applied = list(applied)
    errors: list[str] = []
    previous_host_pin_budget_states = {
        adjustment.previous_host_pin_budget_state
        for adjustment in applied
        if adjustment.previous_host_pin_budget_state is not None
    }
    if len(previous_host_pin_budget_states) > 1:
        errors.append("host pin capacity history is inconsistent")
    elif previous_host_pin_budget_states:
        try:
            server_args.host_pin_budget().restore_capacity(
                previous_host_pin_budget_states.pop()
            )
        except Exception as e:
            errors.append(f"host pin capacity: {describe_error(e)}")
    # As in apply: every new owner unpins before an old owner pins again.
    # Formerly resident snapshot targets move straight from pinned host storage
    # back to the device once VRAM is free, avoiding a second pageable host copy.
    pinning_changes = [
        adjustment
        for adjustment in applied
        if adjustment.pinned_host_changed
        and adjustment.previous_layerwise_pinned_layers is not None
    ]
    resident_snapshot_restores = [
        adjustment
        for adjustment in reversed(applied)
        if _is_resident_snapshot_restore(adjustment)
    ]
    snapshot_unpins = [
        adjustment
        for adjustment in applied
        if adjustment.target_residency_mode == SNAPSHOT_OFFLOAD
        and adjustment.residency_mode != SNAPSHOT_OFFLOAD
        and not _is_resident_snapshot_restore(adjustment)
    ]
    for adjustment in pinning_changes:
        try:
            module = _adjusted_module(adjustment, modules)
            if not isinstance(module, LayerwiseOffloadableModuleMixin):
                raise RuntimeError("lost layerwise offload capability")
            if not module.layerwise_offload_managers:
                continue
            previous_pins = adjustment.previous_layerwise_pinned_layers
            if not adjustment.previous_layerwise_configured:
                # Lazy groups had no pins before apply. Release them before
                # another component reclaims the same shared pin budget.
                previous_pins = tuple(() for _ in module.layerwise_offload_managers)
            module.release_layerwise_pins_outside(previous_pins)
        except Exception as e:
            errors.append(f"{adjustment.component_name}: {describe_error(e)}")
    for adjustment in snapshot_unpins:
        try:
            module = _adjusted_module(adjustment, modules)
            if isinstance(module, nn.Module):
                release_pinned_cpu_weights(module)
        except Exception as e:
            errors.append(f"{adjustment.component_name}: {describe_error(e)}")
    if pinning_changes or snapshot_unpins:
        release_unused_pinned_memory()
    # Undo device growth first so restoring resident weights cannot OOM.
    reverse_apply_order = list(reversed(applied))
    resident_restore_names = {
        adjustment.component_name for adjustment in resident_snapshot_restores
    }
    release_first = [
        adjustment
        for adjustment in reverse_apply_order
        if adjustment.applied_device_delta_bytes > 0
        and adjustment.component_name not in resident_restore_names
    ]
    remaining = [
        adjustment
        for adjustment in reverse_apply_order
        if adjustment.applied_device_delta_bytes <= 0
        and adjustment.component_name not in resident_restore_names
    ]
    defer_repins = bool(resident_snapshot_restores)
    deferred_repins: list[tuple[AppliedResidencyChange, object]] = []

    def _restore_batch(
        batch: Sequence[AppliedResidencyChange], *, allow_repin: bool
    ) -> None:
        for adjustment in batch:
            try:
                module = _adjusted_module(adjustment, modules)
                if adjustment.previous_layerwise_resident_layers is not None:
                    needs_repin = _rollback_layerwise_change(
                        adjustment,
                        module=module,
                        server_args=server_args,
                        restore_pins=allow_repin,
                    )
                else:
                    needs_repin = _rollback_component_change(
                        adjustment,
                        module=module,
                        server_args=server_args,
                        allow_repin=allow_repin,
                    )
                if needs_repin:
                    deferred_repins.append((adjustment, module))
            except Exception as e:
                errors.append(f"{adjustment.component_name}: {describe_error(e)}")

    _restore_batch(release_first, allow_repin=not defer_repins)
    if release_first and torch.get_device_module().is_available():
        torch.get_device_module().empty_cache()

    if resident_snapshot_restores:
        _restore_batch(resident_snapshot_restores, allow_repin=True)
        if not current_platform.is_cpu() and torch.get_device_module().is_available():
            torch.get_device_module().synchronize()
        release_unused_pinned_memory()

    for adjustment, module in deferred_repins:
        try:
            if adjustment.previous_layerwise_resident_layers is not None:
                _finish_deferred_layerwise_repin(
                    adjustment, module=module, server_args=server_args
                )
            elif isinstance(module, nn.Module):
                _repin_snapshot_if_needed(
                    adjustment, module=module, server_args=server_args
                )
        except Exception as e:
            errors.append(f"{adjustment.component_name}: {describe_error(e)}")

    _restore_batch(remaining, allow_repin=True)

    if torch.get_device_module().is_available():
        torch.get_device_module().empty_cache()
    if errors:
        raise RuntimeError("; ".join(errors))


def _is_resident_snapshot_restore(adjustment: AppliedResidencyChange) -> bool:
    return (
        adjustment.target_residency_mode == SNAPSHOT_OFFLOAD
        and adjustment.residency_mode == RESIDENT
        and adjustment.previous_layerwise_resident_layers is None
    )


def _rollback_component_change(
    adjustment: AppliedResidencyChange,
    *,
    module: object,
    server_args: ServerArgs,
    allow_repin: bool,
) -> bool:
    """Restore a non-layerwise module; return True when pin re-acquisition is deferred."""
    _restore_auto_residency_mode(adjustment, server_args=server_args)
    restored_mode = server_args.residency_mode(adjustment.component_name)
    # A layerwise manager owns this placement (e.g. the
    # offload_during_compile window); moving it would strand its state.
    if not isinstance(module, nn.Module) or is_layerwise_offloaded_module(module):
        return False
    if restored_mode == RESIDENT:
        clear_weight_snapshot(module)
        if not is_fsdp_managed_module(module):
            module.to(
                current_platform.get_local_torch_device(),
                non_blocking=True,
            )
        return False
    if restored_mode == SNAPSHOT_OFFLOAD:
        if not restore_weight_snapshot(module):
            module.to("cpu")
        if allow_repin:
            _repin_snapshot_if_needed(
                adjustment, module=module, server_args=server_args
            )
            return False
        return adjustment.previous_snapshot_pinned
    release_pinned_cpu_weights(module)
    module.to("cpu")
    return False


def _adjusted_module(
    adjustment: AppliedResidencyChange, modules: Mapping[str, object]
) -> object:
    if adjustment.module_ref is not None:
        return adjustment.module_ref
    return modules.get(adjustment.component_name)


def _restore_auto_residency_mode(
    adjustment: AppliedResidencyChange, *, server_args: ServerArgs
) -> None:
    if adjustment.previous_auto_residency_mode is None:
        server_args.clear_auto_residency_mode(adjustment.component_name)
    else:
        server_args.set_auto_residency_mode(
            adjustment.component_name, adjustment.previous_auto_residency_mode
        )


def _repin_snapshot_if_needed(
    adjustment: AppliedResidencyChange,
    *,
    module: nn.Module,
    server_args: ServerArgs,
) -> None:
    if (
        adjustment.previous_snapshot_pinned
        and pinned_cpu_weight_bytes(module) == 0
        and current_platform.is_cuda()
        and torch.cuda.is_available()
    ):
        prepare_snapshot_offload(
            module,
            pin_budget=server_args.host_pin_budget(),
            component_name=adjustment.component_name,
        )


def _rollback_layerwise_change(
    adjustment: AppliedResidencyChange,
    *,
    module: object,
    server_args: ServerArgs,
    restore_pins: bool = True,
) -> bool:
    """Restore a layerwise module; return True when pin re-acquisition is deferred."""
    if not isinstance(module, LayerwiseOffloadableModuleMixin):
        raise RuntimeError("lost layerwise offload capability")
    name = adjustment.component_name
    if not adjustment.previous_layerwise_configured:
        _restore_auto_residency_mode(adjustment, server_args=server_args)
        restored_mode = server_args.residency_mode(name)
        module.remove_layerwise_offload(to_cpu=restored_mode != RESIDENT)
        if restored_mode == SNAPSHOT_OFFLOAD:
            if restore_pins:
                _repin_snapshot_if_needed(
                    adjustment, module=module, server_args=server_args
                )
            elif adjustment.previous_snapshot_pinned:
                return True
        return False
    currently_enabled = {
        manager.enabled for manager in module.layerwise_offload_managers
    }
    if not currently_enabled:
        # an offload target was applied, which removed the managers
        module.configure_layerwise_offload(
            server_args,
            pin_budget=server_args.host_pin_budget(),
            component_name=name,
            pin_during_initialization=False,
        )
        currently_enabled = {
            manager.enabled for manager in module.layerwise_offload_managers
        }
    if len(currently_enabled) != 1:
        raise RuntimeError("layerwise managers have mixed enabled states")
    current_enabled = currently_enabled.pop()
    previous_enabled = adjustment.previous_layerwise_offload_enabled
    if previous_enabled and not current_enabled:
        module.enable_offload()
    elif not previous_enabled and current_enabled:
        module.disable_offload()
    _restore_auto_residency_mode(adjustment, server_args=server_args)
    module.restore_layerwise_residency_layout(
        adjustment.previous_layerwise_resident_layers,
        adjustment.previous_layerwise_residency_policies
        or module.layerwise_residency_policies(),
    )
    if adjustment.previous_layerwise_pinned_layers is None:
        raise RuntimeError("lost previous layerwise host placement")
    if not restore_pins:
        return True
    module.restore_layerwise_pinned_layers(adjustment.previous_layerwise_pinned_layers)
    return False


def _finish_deferred_layerwise_repin(
    adjustment: AppliedResidencyChange, *, module: object, server_args: ServerArgs
) -> None:
    if not isinstance(module, LayerwiseOffloadableModuleMixin):
        raise RuntimeError("lost layerwise offload capability")
    if not adjustment.previous_layerwise_configured:
        _repin_snapshot_if_needed(adjustment, module=module, server_args=server_args)
        return
    if adjustment.previous_layerwise_pinned_layers is None:
        raise RuntimeError("lost previous layerwise host placement")
    module.restore_layerwise_pinned_layers(adjustment.previous_layerwise_pinned_layers)
