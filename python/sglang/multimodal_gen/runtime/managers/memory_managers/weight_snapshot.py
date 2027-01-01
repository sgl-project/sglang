"""CPU weight ownership while a snapshot-offloaded component runs on device."""

from itertools import chain

import torch
from torch import nn

from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
    host_copies_would_not_fit,
    tensor_storage_bytes,
)
from sglang.multimodal_gen.runtime.platforms import current_platform


def weight_snapshot(module: nn.Module) -> dict[str, torch.Tensor] | None:
    return module.__dict__.get("_offload_weight_snapshot")


def pinned_cpu_weight_bytes(module: nn.Module) -> int:
    """Physical pinned CPU parameter storage currently held by ``module``."""
    return tensor_storage_bytes(
        tensor
        for tensor in chain(
            module.parameters(),
            (weight_snapshot(module) or {}).values(),
        )
        if tensor.device.type == "cpu" and tensor.is_pinned()
    )


def clear_weight_snapshot(module: nn.Module, *, to_cpu: bool = False) -> bool:
    """Drop an attached CPU snapshot, optionally restoring CPU parameters."""
    if weight_snapshot(module) is None:
        return False
    if to_cpu:
        return restore_weight_snapshot(module)
    del module._offload_weight_snapshot
    return True


def release_pinned_cpu_weights(module: nn.Module) -> bool:
    """Replace pinned CPU parameter storages with pageable copies, preserving views."""
    released = False
    if weight_snapshot(module) is not None:
        restore_weight_snapshot(module)
        released = True
    parameters = dict(module.named_parameters())
    storage_names: dict[int, list[str]] = {}
    for name, parameter in parameters.items():
        if parameter.device.type != "cpu":
            continue
        storage = parameter.untyped_storage()
        if storage.is_pinned():
            storage_names.setdefault(storage.data_ptr(), []).append(name)
    if not storage_names:
        return released
    with torch.no_grad():
        for names in storage_names.values():
            source = parameters[names[0]].untyped_storage()
            pageable = torch.UntypedStorage(source.nbytes())
            pageable.copy_(source)
            for name in names:
                tensor = parameters[name]
                rebound = torch.empty(0, dtype=tensor.dtype, device="cpu").set_(
                    pageable,
                    tensor.storage_offset(),
                    tensor.shape,
                    tensor.stride(),
                )
                tensor.data = rebound
    return True


def prepare_snapshot_offload(
    module: nn.Module,
    *,
    pin_budget: HostPinBudget | None = None,
    component_name: str = "",
) -> None:
    """Move weights to CPU and optionally pin them for SnapshotOffloadStrategy."""
    if weight_snapshot(module) is not None:
        restore_weight_snapshot(module)
    if pin_budget is not None:
        capture_weight_snapshot(
            module,
            pin_budget=pin_budget,
            component_name=component_name,
        )
        restore_weight_snapshot(module)
        return
    module.to("cpu")


def capture_weight_snapshot(
    module: nn.Module,
    *,
    pin_budget: HostPinBudget | None = None,
    component_name: str = "",
) -> None:
    parameters = dict(module.named_parameters())
    snapshot = {
        name: parameter.detach().to("cpu") for name, parameter in parameters.items()
    }
    if pin_budget is not None:
        # pin each storage once, preserving tied views and releasing the original
        # CPU storage as we go rather than staging another complete model copy
        storage_names: dict[int, list[str]] = {}
        for name, tensor in snapshot.items():
            storage_names.setdefault(tensor.untyped_storage().data_ptr(), []).append(
                name
            )
        for names in storage_names.values():
            storage = snapshot[names[0]].untyped_storage()
            size = storage.nbytes()
            if storage.is_pinned() or not size or size > pin_budget.spendable_bytes:
                continue
            if host_copies_would_not_fit(size):
                continue
            if not pin_budget.request(component_name=component_name, weight_bytes=size):
                continue
            try:
                pinned_storage = storage.pin_memory()
            except Exception:
                pin_budget.release(size)
                raise
            # the lease outlives strategy rebuilds, snapshots and LoRA backups;
            # only the last tensor releasing this storage returns its allowance
            pin_budget.track_storage(pinned_storage)
            for name in names:
                tensor = snapshot[name]
                pinned = torch.empty(0, dtype=tensor.dtype, device="cpu").set_(
                    pinned_storage,
                    tensor.storage_offset(),
                    tensor.shape,
                    tensor.stride(),
                )
                snapshot[name] = pinned
                if parameters[name].device.type == "cpu":
                    parameters[name].data = pinned
    module._offload_weight_snapshot = snapshot


def restore_weight_snapshot(module: nn.Module) -> bool:
    """Restore CPU parameters before offload or mutation, preserving live buffers."""
    snapshot = weight_snapshot(module)
    if snapshot is None:
        return False
    # drain prefetch reads of the host weights before a writer can mutate them
    device_module = torch.get_device_module()
    if not current_platform.is_cpu() and device_module.is_available():
        device_module.synchronize()
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            parameter.data = snapshot[name]
        # buffers may change during forward and must not be restored from a snapshot
        module.to("cpu")
    del module._offload_weight_snapshot
    return True
