# SPDX-License-Identifier: Apache-2.0
"""Read and update live weights backed by layerwise storage."""

import torch

from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
    is_offload_placeholder,
    offload_param_name_aliases,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    is_layerwise_offloaded_module,
)


def refresh_layerwise_targets(module: torch.nn.Module) -> None:
    """Repoint every manager at live Parameters after LoRA wrap."""
    if not is_layerwise_offloaded_module(module):
        return
    for manager in module.layerwise_offload_managers:
        manager.refresh_named_targets()


def bind_layerwise_lora_views(module: torch.nn.Module) -> int:
    """Bind wrapped LoRA base layers to their offload manager CPU views."""
    if not is_layerwise_offloaded_module(module):
        return 0
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    cpu_weights: dict[str, torch.Tensor] = {}
    for manager in module.layerwise_offload_managers:
        if not manager.enabled:
            continue
        for name, tensor in manager.iter_cpu_weights():
            cpu_weights[name] = tensor
    if not cpu_weights:
        return 0

    bound = 0
    for name, sub in module.named_modules():
        if not isinstance(sub, BaseLayerWithLoRA):
            continue
        for prefix in (f"{name}.base_layer", name):
            weight = cpu_weights.get(f"{prefix}.weight")
            if weight is not None:
                base = sub.base_layer
                base._offload_root = module
                base._offload_param_prefix = prefix
                base._packed_weight_cpu = weight.detach()
                bound += 1
                break
    return bound


def unbind_layerwise_lora_views(module: torch.nn.Module) -> None:
    """Clear offload CPU views from wrapped LoRA base layers after offload removal."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    for sub in module.modules():
        if not isinstance(sub, BaseLayerWithLoRA):
            continue
        base = sub.base_layer
        for attr in ("_offload_root", "_offload_param_prefix", "_packed_weight_cpu"):
            if attr in vars(base):
                delattr(base, attr)


def has_offload_cpu_view(layer: torch.nn.Module) -> bool:
    """True when ``layer`` has a materialized CPU view backing an offloaded weight."""
    packed = vars(layer).get("_packed_weight_cpu")
    if packed is None or is_offload_placeholder(packed):
        _refresh_packed_from_manager(layer)
        packed = vars(layer).get("_packed_weight_cpu")
    return packed is not None and not is_offload_placeholder(packed)


def _refresh_packed_from_manager(layer: torch.nn.Module) -> None:
    """Re-bind ``_packed_weight_cpu`` after the manager store is replaced."""
    root = getattr(layer, "_offload_root", None)
    prefix = getattr(layer, "_offload_param_prefix", None)
    if root is None or prefix is None:
        return
    name = f"{prefix}.weight"
    for manager in getattr(root, "layerwise_offload_managers", None) or []:
        getter = getattr(manager, "get_cpu_weight", None)
        if not callable(getter):
            continue
        tensor = getter(name)
        if tensor is not None:
            layer._packed_weight_cpu = tensor.detach()
            return


def _release_stale_gpu_layer(layer: torch.nn.Module) -> None:
    """Release a stale GPU copy so the next prefetch reloads from CPU."""
    root = getattr(layer, "_offload_root", None)
    prefix = getattr(layer, "_offload_param_prefix", None)
    if root is None or prefix is None:
        return
    name = f"{prefix}.weight"
    for manager in getattr(root, "layerwise_offload_managers", None) or []:
        match = getattr(manager, "_match_layer_idx", None)
        if not callable(match):
            continue
        layer_idx = match(name)
        if layer_idx is None:
            continue
        gpu_layers = getattr(manager, "_gpu_layers", None)
        if gpu_layers and layer_idx in gpu_layers:
            manager.release_layer(layer_idx, force=True)


def copy_into_packed_view(dest: torch.Tensor | None, src: torch.Tensor) -> bool:
    """Copy ``src`` into an offload CPU view. Refuse dtype/shape casts."""
    if dest is None or is_offload_placeholder(dest):
        return False
    src = src.detach()
    if dest.shape != src.shape or dest.dtype != src.dtype:
        return False
    dest.copy_(src)
    return True


def write_offload_params(
    layer: torch.nn.Module, tensors: dict[str, torch.Tensor]
) -> bool:
    """Write weights into layerwise CPU buffers, not GPU placeholders."""
    root = getattr(layer, "_offload_root", None)
    prefix = getattr(layer, "_offload_param_prefix", None)
    if root is None or prefix is None:
        return False
    managers = getattr(root, "layerwise_offload_managers", None)
    if not managers:
        return False
    named = {f"{prefix}.{key}": value for key, value in tensors.items()}
    owned: dict[str, object] = {}
    for manager in managers:
        if not getattr(manager, "enabled", False):
            continue
        for name in named:
            if name in owned:
                continue
            has = getattr(manager, "has_cpu_weight", None)
            if callable(has) and has(name):
                owned[name] = manager
    if not owned:
        return False
    missing: list[str] = []
    for name, value in named.items():
        manager = owned.get(name)
        if manager is None:
            continue
        updated = manager.update_cpu_weights({name: value}) or set()
        if name not in updated:
            missing.append(name)
    if missing:
        raise RuntimeError(
            f"layerwise LoRA writeback missed {missing} (prefix={prefix})"
        )
    _refresh_packed_from_manager(layer)
    return True


def write_dense_weight(layer: torch.nn.Module, weight: torch.Tensor) -> None:
    """Write into the manager/view store. Do not replace the Parameter object."""
    dest = layer.weight
    if hasattr(dest, "to_local"):
        dest = dest.to_local()
    if write_offload_params(layer, {"weight": weight}):
        _release_stale_gpu_layer(layer)
        return
    packed_view = getattr(layer, "_packed_weight_cpu", None)
    if copy_into_packed_view(packed_view, weight):
        _release_stale_gpu_layer(layer)
        return
    if is_offload_placeholder(dest):
        raise RuntimeError(
            "layerwise LoRA writeback has no manager CPU view for a (1,) "
            "placeholder; convert_to_lora_layers must bind the offload root "
            "and _packed_weight_cpu first."
        )
    packed = weight.detach().to(device=dest.device, dtype=dest.dtype)
    if dest.data.is_inference() or dest.dtype != packed.dtype:
        dest.data = packed
    else:
        dest.data.copy_(packed)


def iter_materialized_weights(module: torch.nn.Module):
    """Yield (name, tensor) pairs with materialized weights, even under offload.

    When layerwise offload is active, module.named_parameters() returns
    (1,) placeholders for offloaded layers.  This function reads the
    actual data from the offload manager's CPU buffers and chains it with
    the non-offloaded parameters.
    """
    offload_managers: list = []
    if is_layerwise_offloaded_module(module):
        offload_managers = [m for m in module.layerwise_offload_managers if m.enabled]

    if not offload_managers:
        yield from module.named_parameters()
        return

    # Collect offloaded names and their real tensors from CPU buffers.
    offloaded_names: set[str] = set()
    for manager in offload_managers:
        for name, tensor in manager.iter_cpu_weights():
            offloaded_names.update(offload_param_name_aliases(name))
            yield name, tensor

    # Skip LoRA-wrapped aliases; those live tensors are often (1,) placeholders.
    for name, param in module.named_parameters():
        if name in offloaded_names:
            continue
        if is_offload_placeholder(param):
            continue
        yield name, param
