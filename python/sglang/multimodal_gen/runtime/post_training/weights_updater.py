"""
In-place weight updates for diffusion pipeline modules.

This module provides WeightsUpdater, which swaps model weights at runtime
without restarting the server.  It is the diffusion-engine counterpart of the
LLM engine's ModelRunner.update_weights_from_disk.

Detailed usage of higher level API can be found in

/python/sglang/multimodal_gen/test/single_test_file/test_update_weights_from_disk.py

Key design decisions:

- All-or-nothing with rollback: modules are updated sequentially.  If
  any module fails (shape mismatch, corrupted file, etc.), every module
  that was already updated is rolled back by reloading its weights from
  that module's last successfully-loaded weights directory.  On a full
  successful update, pipeline.model_path is updated to the new model_path;
  target_modules updates keep per-module rollback state for hybrid models.

- Rollback failures propagate: if rollback itself fails, the exception is
  not caught so the caller knows the model is in an inconsistent state.
  This matches the LLM engine behaviour.

- Offload-aware: the diffusion LayerwiseOffloadManager replaces GPU
  parameters with torch.empty((1,)) placeholders while real weights live
  in consolidated pinned CPU buffers.  A naive param.data.copy_() would
  fail with a shape mismatch.  Instead, the updater dynamically detects
  active offload managers and writes new weights directly into their CPU
  buffers via update_cpu_weights(), bypassing the placeholders entirely.
  For any layer that happens to be prefetched on GPU at update time, the
  live GPU tensor is also updated so the change takes effect immediately.
  This requires no extra GPU memory and does not disturb the offload state.

- DTensor-aware: parameters that have been distributed via
  torch.distributed.tensor are updated through distribute_tensor
  so that each shard is correctly placed on the right device mesh.
"""

from __future__ import annotations

import gc
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.distributed.tensor import DTensor, distribute_tensor

from sglang.multimodal_gen.runtime.cache.conditioning import (
    invalidate_conditioning_caches,
)
from sglang.multimodal_gen.runtime.cache.teacache import TeaCacheMixin
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8LinearMethod
from sglang.multimodal_gen.runtime.loader.utils import (
    _list_safetensors_files,
    get_param_names_mapping,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.use_dtype_copies import (
    leave_use_dtype,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    restore_weight_snapshot,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.models.parameter import ModelWeightParameter
from sglang.multimodal_gen.runtime.pipelines.diffusers_pipeline import DiffusersPipeline
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
    LoRAPipeline,
    stack_or_compose_fused_lora,
)
from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import maybe_download_model
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.weight_sync.tensor_bucket import (
    FlattenedTensorBucket,
    FlattenedTensorMetadata,
)

logger = init_logger(__name__)
_DEFAULT_TENSOR_TARGET_MODULE = "transformer"
LORA_MERGE_WEIGHT_UPDATE_MODE = "lora_merge"
_LORA_IPC_TARGET_MODULES = frozenset({"transformer", "transformer_2"})


def _get_lora_layer_dict(
    lora_pipeline: LoRAPipeline, target_module: str
) -> dict[str, object]:
    if target_module == "transformer":
        return lora_pipeline.lora_layers
    if target_module == "transformer_2":
        if not lora_pipeline.lora_layers_transformer_2:
            raise ValueError(
                "transformer_2 is not present or has no LoRA layers in this pipeline"
            )
        return lora_pipeline.lora_layers_transformer_2
    raise ValueError(
        f"Unsupported LoRA IPC target_module={target_module!r}; "
        f"expected one of {sorted(_LORA_IPC_TARGET_MODULES)}"
    )


def _group_lora_ab_tensors(
    named_tensors: list[tuple[str, torch.Tensor]],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Group flattened IPC tensors into {layer_name: (lora_A, lora_B)} pairs."""
    partial: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in named_tensors:
        if ".lora_A" in name:
            layer_name = name.split(".lora_A", 1)[0]
            partial.setdefault(layer_name, {})["A"] = tensor
        elif ".lora_B" in name:
            layer_name = name.split(".lora_B", 1)[0]
            partial.setdefault(layer_name, {})["B"] = tensor

    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for layer_name, ab in partial.items():
        lora_a = ab.get("A")
        lora_b = ab.get("B")
        if lora_a is None or lora_b is None:
            logger.warning(
                "Incomplete LoRA pair for layer %s (has_A=%s has_B=%s); skipping",
                layer_name,
                lora_a is not None,
                lora_b is not None,
            )
            continue
        pairs[layer_name] = (lora_a, lora_b)
    return pairs


def get_updatable_modules(pipeline) -> dict[str, torch.nn.Module]:
    """Return updatable nn.Module components for the given pipeline.

    Works with both the native ComposedPipelineBase backend and the
    DiffusersPipeline wrapper.
    """
    if isinstance(pipeline, DiffusersPipeline):
        diffusers_pipe = pipeline.get_module("diffusers_pipeline")
        if diffusers_pipe is not None and diffusers_pipe.components is not None:
            raw = diffusers_pipe.components
        else:
            raw = {}
    else:
        raw = pipeline.modules
    return {n: m for n, m in raw.items() if isinstance(m, torch.nn.Module)}


def _get_weights_iter(weights_dir: str):
    """Return a (name, tensor) iterator over safetensors in weights_dir."""
    safetensors_files = _list_safetensors_files(weights_dir)
    if not safetensors_files:
        raise FileNotFoundError(f"No safetensors files found in {weights_dir}")
    return safetensors_weights_iterator(safetensors_files)


def _validate_weight_files(
    local_model_path: str,
    modules_to_update: list[tuple[str, torch.nn.Module]],
) -> tuple[dict[str, str], list[str]]:
    """Check that every module has a weights directory with safetensors files.

    Returns:
        (weights_map, missing) where weights_map maps module name to its
        weights directory and missing lists modules without weight files.
    """
    weights_map: dict[str, str] = {}
    missing: list[str] = []
    for module_name, _ in modules_to_update:
        weights_dir = Path(local_model_path) / module_name
        if weights_dir.exists() and _list_safetensors_files(str(weights_dir)):
            weights_map[module_name] = str(weights_dir)
        else:
            missing.append(module_name)
    return weights_map, missing


def _collect_fp8_linear_layers(
    module: torch.nn.Module,
    model_params: dict,
    updated_param_names: set[str],
) -> list[torch.nn.Module]:
    """Return the Fp8LinearMethod layers whose ``weight`` is being updated.

    Only layers whose post-load weight layout can be restored safely (see
    :func:`_restore_fp8_linear_layer`) are returned. Serialized per-tensor
    FP8 layouts raise NotImplementedError here, before anything is mutated,
    so the update fails loudly instead of crashing mid-load or silently
    storing weights in the wrong layout. Block-quantized FP8 layers are left
    untouched (their post-load transform is platform-dependent; see below).
    """
    layers: list[torch.nn.Module] = []
    for prefix, submodule in module.named_modules():
        quant_method = getattr(submodule, "quant_method", None)
        if not isinstance(quant_method, Fp8LinearMethod):
            continue
        weight_name = f"{prefix}.weight" if prefix else "weight"
        if weight_name not in updated_param_names:
            continue
        weight = model_params[weight_name]
        if isinstance(weight, DTensor) or isinstance(weight.data, DTensor):
            raise NotImplementedError(
                f"Cannot hot-reload FP8 weights for layer {prefix or type(submodule).__name__!r}: "
                "DTensor-sharded FP8 linear weights are not supported."
            )
        if quant_method.per_channel_serialized or (
            not quant_method.quant_config.is_checkpoint_fp8_serialized
            and not quant_method.block_quant
        ):
            layers.append(submodule)
        elif quant_method.block_quant:
            # Block-quantized FP8 is left untouched: what
            # process_weights_after_loading does to the weight depends on the
            # platform (Marlin repack, AMX pack, fnuz normalize, ue8m0
            # requant), so there is no single safe restore here. Its updates
            # behave exactly as before this fix; per-platform handling is a
            # follow-up.
            continue
        else:
            raise NotImplementedError(
                f"Cannot hot-reload FP8 weights for layer {prefix or type(submodule).__name__!r}: "
                "serialized per-tensor FP8 weights cannot be restored to the "
                "checkpoint layout (their scales are converted in place by "
                "process_weights_after_loading). Weights were not modified."
            )
    return layers


def _restore_fp8_linear_layer(layer: torch.nn.Module) -> None:
    """Restore an Fp8LinearMethod layer's weight to its checkpoint layout.

    ``Fp8LinearMethod.process_weights_after_loading`` repacks the weight for
    inference (``apply_fp8_linear`` consumes ``[K, N]`` weights), so the
    in-memory weight no longer matches the ``(out_features, in_features)``
    checkpoint layout that the weight loader expects. Rebuild the
    pre-process weight parameter so the loader can fill it; the caller then
    re-runs ``process_weights_after_loading`` to repack the new weights.

    Only the two layouts below are restored here; serialized per-tensor FP8
    is rejected by :func:`_collect_fp8_linear_layers` before this runs, and
    block-quantized FP8 is left untouched there.

    - Rowwise (per-channel serialized) FP8: post-load only transposed
      ``weight.data`` in place, so transposing back restores the checkpoint
      layout. The parameter object (and its ``weight_loader``) is unchanged,
      and the scales are untouched. The transpose is applied only when the
      weight is not already in checkpoint layout (transposed view, or a
      rectangular shape), so restoring twice -- e.g. when a failed update is
      retried or rolled back -- is a no-op instead of undoing itself.
    - Online FP8: post-load replaced the BF16 ``(out, in)`` weight with a
      plain FP8 ``[K, N]`` parameter and recomputed ``weight_scale``. Rebuild
      the BF16 parameter; the old quantized values are fully overwritten by
      the load and ``weight_scale`` is recomputed by post-load afterwards.
      ``Fp8LinearMethod`` never selects the v2 weight loader, so the layer's
      ``weight_loader`` is the one ``create_weights`` used.
    """
    quant_method = layer.quant_method
    weight = layer.weight
    if quant_method.per_channel_serialized:
        if (
            tuple(weight.shape)
            != (
                layer.output_size_per_partition,
                layer.input_size_per_partition,
            )
            or not weight.is_contiguous()
        ):
            weight.data = weight.data.t()
        return
    layer.weight = ModelWeightParameter(
        data=torch.empty(
            layer.output_size_per_partition,
            layer.input_size_per_partition,
            dtype=getattr(layer, "orig_dtype", layer.params_dtype),
            device=weight.device,
        ),
        input_dim=1,
        output_dim=0,
        weight_loader=layer.weight_loader,
    )


def _load_weights_into_module(module: torch.nn.Module, weights_iter) -> None:
    """Load weights into a module, handling offload-managed parameters.

    For offloaded modules, updates CPU buffers directly via
    update_cpu_weights(); non-offloaded parameters use in-place copy.

    The in-place copies below (param.data.copy_, DTensor _local_tensor.copy_,
    and the offload manager's CPU-buffer copies) mutate tensors that were
    created while the pipeline ran under ``torch.inference_mode()`` and are
    therefore "inference tensors".  PyTorch forbids in-place mutation of an
    inference tensor outside an inference-mode context, so wrap the whole
    update in ``torch.inference_mode()`` (matching the offload manager's own
    restore path).  Without this the weight-update API raises
    "Inplace update to inference tensor outside InferenceMode is not allowed"
    and returns an HTTP error.

    FP8 linear layers need extra handling: ``Fp8LinearMethod`` repacks the
    weight for inference in ``process_weights_after_loading`` (transposing
    it to ``[K, N]``), so loading checkpoint-layout weights into the
    repacked parameter either crashes (rectangular layers) or silently
    stores un-transposed weights (square layers). Such layers are restored
    to the checkpoint layout before loading and re-processed afterwards.
    Serialized per-tensor FP8 layouts (and FP8 layers under layerwise
    offload, whose CPU buffers hold the repacked weights) raise before
    anything is mutated; block-quantized FP8 is left untouched (its
    post-load transform is platform-dependent -- see
    :func:`_collect_fp8_linear_layers`).
    """
    with torch.inference_mode():
        # updates must land in the load-dtype originals, not in a use's copies
        leave_use_dtype(module)
        restore_weight_snapshot(module)
        if getattr(module, "weight_updates_use_load_weights", False):
            _update_with_module_loader(module, weights_iter)
            return
        model_params = dict(module.named_parameters())
        entries = list(_iter_module_weight_updates(module, weights_iter, model_params))

        fp8_layers = _collect_fp8_linear_layers(
            module, model_params, {name for name, _, _ in entries}
        )

        offload_managers: list = []
        if is_layerwise_offloaded_module(module):
            offload_managers = [
                m for m in module.layerwise_offload_managers if m.enabled
            ]

        if offload_managers:
            if fp8_layers:
                raise NotImplementedError(
                    "Cannot hot-reload FP8-quantized linear weights while "
                    "layerwise offload is active: the offload CPU buffers hold "
                    "the post-processed (transposed/quantized) weights and the "
                    "updater cannot restore them to the checkpoint layout. "
                    "Weights were not modified."
                )
            if any(shard_id is not None for _, _, shard_id in entries):
                raise NotImplementedError(
                    "Fused-parameter weight updates are not supported for "
                    "layerwise-offloaded modules."
                )
            weight_dict = {n: w for n, w, _ in entries}
            offloaded_names: set[str] = set()
            for manager in offload_managers:
                offloaded_names.update(manager.update_cpu_weights(weight_dict))
            remaining = (
                (n, w) for n, w in weight_dict.items() if n not in offloaded_names
            )
            load_weights_into_model(remaining, model_params)
        else:
            for layer in fp8_layers:
                _restore_fp8_linear_layer(layer)
            if fp8_layers:
                # Restore may have replaced weight Parameter objects; the
                # loader must resolve the new ones.
                model_params = dict(module.named_parameters())
            load_weights_into_model(entries, model_params)
            for layer in fp8_layers:
                layer.quant_method.process_weights_after_loading(layer)


def _update_with_module_loader(module: torch.nn.Module, weights_iter) -> None:
    """Update through the module's own ``load_weights``, so name mapping, fused
    shards, TP partitioning and derived weights such as a copied tied head match
    a fresh load.

    A tensor with a parameter's own name, or a checkpoint name the module's
    ``checkpoint_parameter_name`` resolves to a parameter it fills whole, and
    that parameter's local shape is this rank's value of it, and is copied as
    other modules copy it, converted to the parameter's dtype if both are
    floating point. Every tensor is checked against shape-only parameters
    before anything is written; the parameters are then written a group at a
    time, a group being the parameters some tensors fill together, so at most
    one group's read-only host values are copied.
    """
    entries = list(weights_iter)
    check = _UpdateTargets(module, shape_only=True)
    whole_only = getattr(module, "updates_need_full_tensor", frozenset())
    param_name = getattr(module, "checkpoint_parameter_name", None)
    local: set[int] = set()
    writes: list[tuple[int, set[int]]] = []
    for index, (name, tensor) in enumerate(entries):
        target = (
            name if name in check or param_name is None else param_name(name, check)
        )
        dtype = (
            None
            if target is None or target in whole_only
            else check.local_dtype(target, tensor)
        )
        if dtype is not None:
            if tensor.dtype != dtype and not (
                tensor.dtype.is_floating_point and dtype.is_floating_point
            ):
                raise ValueError(
                    f"Cannot update {name} ({dtype}) from a {tensor.dtype} tensor"
                )
            local.add(index)
            entries[index] = (target, tensor)
            writes.append((index, {check.param_id(target)}))
            continue
        check.read.clear()
        try:
            module.load_weights([(name, tensor)], params=check)
        except KeyError:
            # as for other modules, a tensor with no parameter is skipped
            logger.warning(
                "Skipping weight update for %s: no parameter for %r",
                type(module).__name__,
                name,
            )
            continue
        if check.read:
            writes.append((index, set(check.read)))

    targets = _UpdateTargets(module, shape_only=False)
    for indices in _group_by_parameter(writes):
        if len(indices) == 1 and indices[0] in local:
            targets.write_local(*entries[indices[0]])
            continue
        for index in indices:
            if index in local:
                name, tensor = entries[index]
                targets[name].data.copy_(tensor)
            else:
                module.load_weights([entries[index]], params=targets)
        targets.commit()


def _group_by_parameter(writes: list[tuple[int, set[int]]]) -> list[list[int]]:
    """Entry indices grouped so that entries writing one parameter share a
    group, in the order of each group's first entry."""
    owner: dict[int, int] = {}
    parent = list(range(len(writes)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for position, (_, param_ids) in enumerate(writes):
        for param_id in param_ids:
            other = owner.setdefault(param_id, position)
            parent[root(position)] = root(other)
    groups: dict[int, list[int]] = {}
    for position, (index, _) in enumerate(writes):
        groups.setdefault(root(position), []).append(index)
    return sorted(groups.values(), key=lambda indices: indices[0])


class _UpdateTargets(Mapping):
    """A module's parameters as its ``load_weights`` sees them in an update.

    With ``shape_only`` each parameter is a meta tensor of its real shape, and
    the parameters read are recorded in ``read``. Otherwise a parameter loads
    in place into its value, on the host for one layerwise-offloaded or
    parked, or into a copy where that value is a read-only mapping; ``commit``
    installs the host values.
    """

    def __init__(self, module: torch.nn.Module, *, shape_only: bool):
        self._params = dict(module.named_parameters(remove_duplicate=False))
        self._shape_only = shape_only
        self._managers = (
            [m for m in module.layerwise_offload_managers if m.enabled]
            if is_layerwise_offloaded_module(module)
            else []
        )
        # by identity: a tied parameter is parked under one of its names
        self._parked = {
            id(self._params[name]): host
            for name, host in getattr(module, "_parked_non_layer_weights", {}).items()
            if name in self._params
        }
        self._targets: dict[int, torch.nn.Parameter] = {}
        self._staged: list[tuple] = []
        self.read: set[int] = set()

    def _host_value(self, name: str, param: torch.nn.Parameter):
        return next(
            (
                (m, w)
                for m in self._managers
                if (w := m.get_cpu_weight(name)) is not None
            ),
            (None, self._parked.get(id(param))),
        )

    def param_id(self, name: str) -> int:
        return id(self._params[name])

    def local_dtype(self, name: str, tensor: torch.Tensor) -> torch.dtype | None:
        """The dtype of the parameter named ``name`` if ``tensor`` has its local
        shape, which makes it this rank's value of it; None otherwise."""
        param = self._params.get(name)
        if param is None:
            return None
        _, host = self._host_value(name, param)
        value = param if host is None else host
        return value.dtype if tensor.shape == value.shape else None

    def write_local(self, name: str, tensor: torch.Tensor) -> None:
        """Copy this rank's value of a parameter as other modules' updates do."""
        param = self._params[name]
        manager, host = self._host_value(name, param)
        if manager is not None:
            # it takes its own dtype only, and also refreshes a layer that is
            # resident on the device
            manager.update_cpu_weights({name: tensor.to(host.dtype)})
            return
        if host is not None:
            host.copy_(tensor)
            if param.shape != tensor.shape:
                return
        param.data.copy_(tensor)

    def __getitem__(self, name: str) -> torch.nn.Parameter:
        param = self._params.get(name)
        if param is None:
            raise KeyError(name)
        if self._shape_only:
            self.read.add(id(param))
        target = self._targets.get(id(param))
        if target is not None:
            return target
        manager, host = self._host_value(name, param)
        if not self._shape_only and host is None:
            return param
        from sglang.multimodal_gen.runtime.loader.fsdp_load import _make_param_like

        if self._shape_only:
            value = torch.empty_like(param if host is None else host, device="meta")
        elif manager is None or manager.cpu_weight_is_writable(name):
            value = host
        else:
            value = host.clone()
        target = _make_param_like(param, value)
        self._targets[id(param)] = target
        if not self._shape_only:
            self._staged.append((name, param, target, manager, host))
        return target

    def __contains__(self, name: object) -> bool:
        return name in self._params

    def __iter__(self):
        return iter(self._params)

    def __len__(self) -> int:
        return len(self._params)

    def commit(self) -> None:
        staged, self._staged = self._staged, []
        self._targets.clear()
        for name, param, target, manager, host in staged:
            # usually the host value itself, which copy_ then leaves alone
            value = target.detach()
            if manager is not None:
                # also refreshes a layer that is resident on the device
                if name not in manager.update_cpu_weights({name: value}):
                    raise RuntimeError(f"Offload manager did not update {name}")
                continue
            host.copy_(value)
            if param.shape == value.shape:
                # restored on the device; its host copy is reused at the next park
                param.data.copy_(value)


def _build_module_weight_name_mapper(module: torch.nn.Module):
    """Build a chained regex mapper from mapping dicts exposed by the module."""
    mapping_fns = []
    for attr in ("lora_param_names_mapping", "param_names_mapping"):
        mapping = getattr(module, attr, None)
        if not mapping:
            continue
        mapping_fns.append(get_param_names_mapping(mapping))

    if not mapping_fns:
        return None

    def map_name(name: str) -> tuple[str, Any]:
        mapped_name = name
        merge_index = None
        for mapping_fn in mapping_fns:
            mapped_name, index, _ = mapping_fn(mapped_name)
            if index is not None:
                merge_index = index
        return mapped_name, merge_index

    return map_name


def _strip_param_weight_suffix(param_name: str) -> str:
    if param_name.endswith(".weight"):
        return param_name[: -len(".weight")]
    if param_name.endswith(".bias"):
        return param_name[: -len(".bias")]
    return param_name


def _resolve_lora_ipc_layer_dict_key(
    layer_prefix: str,
    layer_dict: dict,
    module: torch.nn.Module,
) -> tuple[Any | None, str, int | None]:
    """Map training-side LoRA layer prefix to lora_layers key (Layer 2)."""
    layer = layer_dict.get(layer_prefix)
    if layer is not None:
        return layer, layer_prefix, None

    map_name = _build_module_weight_name_mapper(module)
    if map_name is None:
        return None, layer_prefix, None

    mapped_name, merge_index = map_name(f"{layer_prefix}.weight")
    mapped = _strip_param_weight_suffix(mapped_name)
    if mapped != layer_prefix:
        layer = layer_dict.get(mapped)
        if layer is not None:
            return layer, mapped, merge_index

    return None, layer_prefix, None


def _iter_module_weight_updates(
    module: torch.nn.Module,
    weights_iter,
    model_params: dict,
):
    """Yield (mapped_name, weight, shard_id); shard_id is the merge index for
    weights that map into a fused parameter (e.g. q/k/v -> to_qkv), else None.
    """
    map_name = _build_module_weight_name_mapper(module)
    module_name = type(module).__name__

    for name, loaded_weight in weights_iter:
        if name in model_params:
            yield name, loaded_weight, None
            continue

        mapped_name, merge_index = (
            map_name(name) if map_name is not None else (name, None)
        )
        if mapped_name in model_params:
            yield mapped_name, loaded_weight, merge_index
            continue

        logger.warning(
            "Skipping weight update for %s: parameter %r not found after mapping to %r",
            module_name,
            name,
            mapped_name,
        )


def load_weights_into_model(
    weights_iter, model_params: dict, module_name: str | None = None
) -> None:
    """Copy weights into model_params in-place; entries are (name, weight) or
    (name, weight, shard_id), shard_id routing fused parts via weight_loader."""
    for entry in weights_iter:
        name, loaded_weight, *rest = entry
        shard_id = rest[0] if rest else None
        if name not in model_params:
            logger.warning("Skipping weight update: parameter %r not found", name)
            continue
        param = model_params[name]
        weight_loader = getattr(param, "weight_loader", None)
        if callable(weight_loader):
            if shard_id is not None:
                weight_loader(param, loaded_weight.to(param.dtype), shard_id)
            else:
                weight_loader(param, loaded_weight.to(param.dtype))
        else:
            dtensor_param = param if isinstance(param, DTensor) else None
            if dtensor_param is None and isinstance(
                getattr(param, "data", None), DTensor
            ):
                dtensor_param = param.data

            if dtensor_param is not None:
                distributed_weight = distribute_tensor(
                    loaded_weight.to(param.dtype),
                    dtensor_param.device_mesh,
                    dtensor_param.placements,
                )
                dtensor_param._local_tensor.copy_(distributed_weight._local_tensor)
            else:
                if param.shape != loaded_weight.shape:
                    module_prefix = f"{module_name}." if module_name else ""
                    raise ValueError(
                        f"Shape mismatch for {module_prefix}{name}: "
                        f"model={param.shape}, loaded={loaded_weight.shape}"
                    )
                param.data.copy_(loaded_weight.to(param.dtype))


class WeightsUpdater:
    """In-place weight updates for diffusion pipeline modules.

    Args:
        pipeline: A ComposedPipelineBase (or DiffusersPipeline) instance
            whose modules will be updated.
    """

    def __init__(self, pipeline):
        self.pipeline = pipeline
        try:
            self._module_weight_dirs = pipeline._weights_updater_module_weight_dirs
        except AttributeError:
            self._module_weight_dirs = {}
            pipeline._weights_updater_module_weight_dirs = self._module_weight_dirs

    def update_weights_from_disk(
        self,
        model_path: str,
        flush_cache: bool = True,
        target_modules: list[str] | None = None,
    ) -> tuple[bool, str]:
        """Update model weights from disk without restarting the server."""
        invalidate_conditioning_caches()
        logger.info(f"Updating weights from disk: {model_path}")

        try:
            modules_to_update = self._collect_modules(target_modules)
        except ValueError as e:
            logger.error(str(e))
            return False, str(e)

        if not modules_to_update:
            error_msg = (
                f"No matching modules found for update. "
                f"Requested: {target_modules}. "
                f"Available nn.Module(s): {list(get_updatable_modules(self.pipeline).keys())}"
            )
            logger.error(error_msg)
            return False, error_msg

        try:
            local_model_path = maybe_download_model(model_path)
        except Exception as e:
            return False, f"Failed to download model: {e}"

        weights_map, missing = _validate_weight_files(
            local_model_path, modules_to_update
        )
        if missing:
            error_msg = (
                f"Cannot update weights: missing weight files for modules: {missing}. "
                f"No partial updates allowed."
            )
            logger.error(error_msg)
            return False, error_msg

        try:
            for module_name, module in modules_to_update:
                if isinstance(module, BaseDiT):
                    module.validate_weight_update_source(
                        weights_path=weights_map[module_name]
                    )
        except ValueError as e:
            logger.error(str(e))
            return False, str(e)

        logger.info(
            f"Updating {len(weights_map)} modules: "
            + ", ".join(f"{n} <- {p}" for n, p in weights_map.items())
        )

        success, message = self._apply_weights(modules_to_update, weights_map)

        if success:
            for module_name, _ in modules_to_update:
                self._module_weight_dirs[module_name] = weights_map[module_name]
            if target_modules is None:
                self.pipeline.model_path = local_model_path
            for module_name, module in modules_to_update:
                if isinstance(module, BaseDiT):
                    # Weight-derived caches must not survive a weight swap
                    # (regardless of flush_cache, which only governs
                    # optimization caches like TeaCache).
                    module.refresh_weight_derived_caches(
                        weights_path=weights_map[module_name]
                    )

        gc.collect()
        torch.cuda.empty_cache()

        if success and flush_cache:
            for _, module in modules_to_update:
                if isinstance(module, TeaCacheMixin):
                    module.reset_teacache_state()

        logger.info(message)
        return success, message

    def _collect_modules(
        self, target_modules: list[str] | None
    ) -> list[tuple[str, torch.nn.Module]]:
        """Resolve target_modules to (name, module) pairs.

        Raises:
            ValueError: If target_modules contains names not found in the pipeline.
        """
        components = get_updatable_modules(self.pipeline)

        if target_modules is None:
            names = list(components.keys())
        else:
            unknown = [n for n in target_modules if n not in components]
            if unknown:
                raise ValueError(
                    f"Module(s) requested for update not found in pipeline: {unknown}. "
                    f"Available Module(s): {list(components.keys())}"
                )
            names = target_modules

        return [(name, components[name]) for name in names]

    def _apply_weights(
        self,
        modules_to_update: list[tuple[str, torch.nn.Module]],
        weights_map: dict[str, str],
    ) -> tuple[bool, str]:
        """Load weights into each module; rollback on first failure."""
        updated_modules: list[str] = []

        for module_name, module in modules_to_update:
            try:
                weights_iter = _get_weights_iter(weights_map[module_name])
                _load_weights_into_module(module, weights_iter)
                updated_modules.append(module_name)
            except Exception as e:
                rollback_list = updated_modules + [module_name]
                logger.error(
                    f"Weight update failed for module '{module_name}': {e}. "
                    f"Rolling back {len(rollback_list)} module(s) "
                    f"(including partially-loaded '{module_name}'): "
                    f"{rollback_list}.",
                    exc_info=True,
                )
                self._rollback(rollback_list)
                return False, (
                    f"Failed to update module '{module_name}': {e}. "
                    f"All modules rolled back to original weights."
                )

        names = ", ".join(updated_modules)
        return True, f"Updated {len(updated_modules)} modules ({names})."

    def _rollback(self, updated_modules: list[str]) -> None:
        """Restore updated_modules to original weights.

        If rollback itself fails the exception propagates so the caller
        knows the model is in an inconsistent state.
        """
        if not updated_modules:
            return
        original_path: str | None = None
        for name in updated_modules:
            module = self.pipeline.get_module(name)
            if module is None:
                continue
            weights_dir = self._module_weight_dirs.get(name)
            if weights_dir is None:
                if original_path is None:
                    original_path = maybe_download_model(self.pipeline.model_path)
                weights_dir = str(Path(original_path) / name)
            weights_dir = Path(weights_dir)
            if not weights_dir.exists():
                continue
            weights_iter = _get_weights_iter(str(weights_dir))
            _load_weights_into_module(module, weights_iter)

    def update_weights_from_tensor(
        self,
        named_tensors: Any,
        load_format: str | None = None,
        target_modules: list[str] | None = None,
        weight_update_mode: str | None = None,
        lora_alpha: int | None = None,
        lora_rank: int | None = None,
    ) -> tuple[bool, str]:
        invalidate_conditioning_caches()
        if weight_update_mode == LORA_MERGE_WEIGHT_UPDATE_MODE:
            return self._update_lora_from_tensor(
                named_tensors=named_tensors,
                load_format=load_format,
                target_modules=target_modules,
                lora_alpha=lora_alpha,
                lora_rank=lora_rank,
            )

        if target_modules is None:
            target_modules = [_DEFAULT_TENSOR_TARGET_MODULE]
        try:
            modules_to_update = self._collect_modules(target_modules)
        except ValueError as e:
            logger.error(str(e))
            return False, str(e)

        if not modules_to_update:
            error_msg = (
                f"No matching modules found for update. "
                f"Requested: {target_modules}. "
                f"Available nn.Module(s): {list(get_updatable_modules(self.pipeline).keys())}"
            )
            logger.error(error_msg)
            return False, error_msg

        try:
            module_payloads = self._resolve_module_payloads(
                named_tensors=named_tensors,
                modules_to_update=modules_to_update,
            )
        except ValueError as e:
            logger.error(str(e))
            return False, str(e)

        try:
            for _module_name, module in modules_to_update:
                if isinstance(module, BaseDiT):
                    module.validate_weight_update_source(weights_path=None)
        except ValueError as e:
            logger.error(str(e))
            return False, str(e)

        updated_modules: list[str] = []
        for module_name, module in modules_to_update:
            try:
                payload = module_payloads[module_name]
                weights_iter = self._materialize_weights_iter(payload, load_format)
                _load_weights_into_module(module, weights_iter)
                updated_modules.append(module_name)
            except Exception as e:
                error_msg = (
                    f"Failed to update module '{module_name}' from tensor: {e}. "
                    f"The pipeline may be partially updated. "
                    f"Please discard the whole weights and reload from a known-good checkpoint."
                )
                logger.error(error_msg, exc_info=True)
                return False, error_msg

        for module_name, module in modules_to_update:
            if isinstance(module, BaseDiT):
                # Same invariant as the disk path. Any model whose derived
                # state needs an on-disk source rejected this update above, so
                # what reaches here only has caches to drop.
                module.refresh_weight_derived_caches(weights_path=None)

        gc.collect()
        torch.cuda.empty_cache()
        names = ", ".join(updated_modules)
        message = f"Updated {len(updated_modules)} modules from tensor ({names})."
        logger.info(message)
        return True, message

    def _update_lora_from_tensor(
        self,
        named_tensors: Any,
        load_format: str | None,
        target_modules: list[str] | None,
        lora_alpha: int | None,
        lora_rank: int | None,
    ) -> tuple[bool, str]:
        if not isinstance(self.pipeline, LoRAPipeline):
            return (
                False,
                "LoRA merge weight update requires a LoRAPipeline-backed model",
            )

        if target_modules is None:
            target_modules = [_DEFAULT_TENSOR_TARGET_MODULE]
        if len(target_modules) != 1:
            return (
                False,
                "LoRA IPC weight update requires exactly one target module per request",
            )
        target_module = target_modules[0]
        if target_module not in _LORA_IPC_TARGET_MODULES:
            return (
                False,
                f"LoRA IPC weight update supports target_modules in "
                f"{sorted(_LORA_IPC_TARGET_MODULES)}, got {target_module!r}",
            )

        try:
            modules_to_update = self._collect_modules([target_module])
        except ValueError as e:
            logger.error(str(e))
            return False, str(e)

        try:
            module_payloads = self._resolve_module_payloads(
                named_tensors=named_tensors,
                modules_to_update=modules_to_update,
            )
        except ValueError as e:
            logger.error(str(e))
            return False, str(e)

        materialized: list[tuple[str, torch.Tensor]] = []
        for module_name, _module in modules_to_update:
            payload = module_payloads[module_name]
            weights_iter = self._materialize_weights_iter(payload, load_format)
            materialized.extend(list(weights_iter))

        pairs = _group_lora_ab_tensors(materialized)
        if not pairs:
            return False, "No LoRA A/B tensor pairs found in payload"

        dit_module = dict(modules_to_update).get(target_module)
        if dit_module is None:
            return False, f"No DiT module found for LoRA IPC target {target_module!r}"
        if isinstance(dit_module, BaseDiT):
            # Before convert_to_lora_layers() wraps anything: a layer the model
            # cannot host is skipped as "unknown" further down, which would
            # publish success for a partially applied adapter.
            try:
                dit_module.validate_lora_layers(list(pairs))
            except ValueError as e:
                logger.error(str(e))
                return False, str(e)

        lora_pipeline: LoRAPipeline = self.pipeline
        if not lora_pipeline.lora_initialized:
            convert_target = (
                "all"
                if "transformer_2" in get_updatable_modules(lora_pipeline)
                else "transformer"
            )
            # Match disk LoRA loading: wrap all supported Linear layers regardless
            # of lora_target_modules. Training-side HF keys are resolved at write time.
            saved_lora_target_modules = lora_pipeline.lora_target_modules
            lora_pipeline.lora_target_modules = None
            try:
                with lora_pipeline._temporarily_disable_offload(
                    target=convert_target, use_module_names_only=True
                ):
                    lora_pipeline.convert_to_lora_layers()
            finally:
                lora_pipeline.lora_target_modules = saved_lora_target_modules

        try:
            layer_dict = _get_lora_layer_dict(lora_pipeline, target_module)
        except ValueError as e:
            logger.error(str(e))
            return False, str(e)

        updated = 0
        skipped = 0
        unknown_layers: list[str] = []
        # Honor lora_merge_mode: merged and unmerged evaluation differ bitwise.
        merge_mode = lora_pipeline._resolve_lora_merge_mode(None, None)
        merge_weights = lora_pipeline._should_merge_lora_for_layers(
            target_module, layer_dict, merge_mode
        )
        plain_pairs: list[tuple[torch.Tensor, torch.Tensor, Any]] = []
        fused_sections: dict[Any, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
        for layer_name, (lora_a, lora_b) in pairs.items():
            layer, _resolved_key, merge_index = _resolve_lora_ipc_layer_dict_key(
                layer_name, layer_dict, dit_module
            )
            if layer is None:
                logger.warning(
                    "Unknown LoRA layer name %s for target %s; skipping",
                    layer_name,
                    target_module,
                )
                unknown_layers.append(layer_name)
                skipped += 1
                continue
            inferred_rank = int(lora_a.shape[-2])
            if lora_rank is not None and lora_rank != inferred_rank:
                logger.warning(
                    "LoRA rank mismatch for %s: payload=%d request=%d; using payload rank",
                    layer_name,
                    inferred_rank,
                    lora_rank,
                )
            if merge_index is None:
                plain_pairs.append((lora_a, lora_b, layer))
            else:
                # Per-section pairs of one fused layer compose into one adapter.
                fused_sections.setdefault(layer, {})[merge_index] = (lora_a, lora_b)

        with lora_pipeline._temporarily_disable_offload(target=target_module):
            for lora_a, lora_b, layer in plain_pairs:
                inferred_rank = int(lora_a.shape[-2])
                layer.lora_rank = inferred_rank
                layer.lora_alpha = (
                    lora_alpha if lora_alpha is not None else inferred_rank
                )
                layer.set_lora_weights(
                    lora_a, lora_b, merge_weights=merge_weights, clear_existing=True
                )
                updated += 1
            for layer, layer_sections in fused_sections.items():
                indices = sorted(layer_sections)
                lora_a, lora_b, fused_alpha = stack_or_compose_fused_lora(
                    [layer_sections[i][0] for i in indices],
                    [layer_sections[i][1] for i in indices],
                    lora_alpha,
                )
                if fused_alpha is not None:
                    # Composed pairs fold the scale; alpha == rank keeps it neutral.
                    layer.lora_rank = fused_alpha
                    layer.lora_alpha = fused_alpha
                else:
                    inferred_rank = int(lora_a.shape[-2])
                    layer.lora_rank = inferred_rank
                    layer.lora_alpha = (
                        lora_alpha if lora_alpha is not None else inferred_rank
                    )
                layer.set_lora_weights(
                    lora_a, lora_b, merge_weights=merge_weights, clear_existing=True
                )
                updated += len(layer_sections)

            # The synced adapter replaces whatever set_lora applied, so layers
            # omitted from the payload must not keep a stale merged delta.
            if updated:
                synced = {id(layer) for _, _, layer in plain_pairs} | {
                    id(layer) for layer in fused_sections
                }
                for layer in {id(v): v for v in layer_dict.values()}.values():
                    if id(layer) in synced:
                        continue
                    if getattr(layer, "merged", False):
                        layer.unmerge_lora_weights()
                    if hasattr(layer, "disable_lora"):
                        layer.disable_lora = True

        if updated:
            lora_pipeline.is_lora_merged[target_module] = any(
                getattr(layer, "merged", False) for layer in layer_dict.values()
            )
            for state in (
                lora_pipeline.cur_adapter_name,
                lora_pipeline.cur_adapter_path,
                lora_pipeline.cur_adapter_strength,
                lora_pipeline.cur_adapter_config,
            ):
                state.pop(target_module, None)

        gc.collect()
        torch.cuda.empty_cache()

        if updated == 0:
            sample = unknown_layers[:5]
            return (
                False,
                f"No LoRA layers updated for {target_module} ({skipped} unknown layer names"
                f"{f', e.g. {sample}' if sample else ''}); "
                "check training-side layer name mapping",
            )

        message = (
            f"Updated {updated} LoRA layers in {target_module} from IPC tensors "
            f"(skipped {skipped} unknown layers)."
        )
        logger.info(message)
        return True, message

    def _resolve_module_payloads(
        self,
        named_tensors: Any,
        modules_to_update: list[tuple[str, torch.nn.Module]],
    ) -> dict[str, Any]:
        module_names = [name for name, _ in modules_to_update]
        if isinstance(named_tensors, dict):
            missing = [name for name in module_names if name not in named_tensors]
            if missing:
                raise ValueError(
                    f"Missing tensor payload for module(s): {missing}. "
                    f"Provided modules: {list(named_tensors.keys())}"
                )
            return {name: named_tensors[name] for name in module_names}

        if len(module_names) == 1:
            return {module_names[0]: named_tensors}

        raise ValueError(
            "Ambiguous tensor payload for multi-module update. "
            "Provide a dict mapping module_name -> module payload, "
            f"requested modules: {module_names}."
        )

    def _materialize_weights_iter(self, module_payload: Any, load_format: str | None):
        if load_format == "flattened_bucket":
            if not isinstance(module_payload, dict):
                raise ValueError(
                    "flattened_bucket payload must be a dict with "
                    "'flattened_tensor' and 'metadata'."
                )
            flattened_tensor = module_payload.get("flattened_tensor")
            metadata = module_payload.get("metadata")
            if flattened_tensor is None or metadata is None:
                raise ValueError(
                    "flattened_bucket payload missing 'flattened_tensor' or 'metadata'."
                )
            return self._reconstruct_from_flattened_bucket(flattened_tensor, metadata)

        if isinstance(module_payload, (list, tuple)):
            return iter(module_payload)

        raise ValueError(
            f"Unsupported module payload type for load_format={load_format}: "
            f"{type(module_payload).__name__}"
        )

    def _reconstruct_from_flattened_bucket(self, flattened_tensor: Any, metadata: Any):
        if not isinstance(flattened_tensor, torch.Tensor):
            raise ValueError(
                "flattened_bucket 'flattened_tensor' must be a torch.Tensor."
            )
        if not isinstance(metadata, list):
            raise ValueError("flattened_bucket 'metadata' must be a list.")

        converted_metadata: list[FlattenedTensorMetadata] = []
        for meta in metadata:
            converted_metadata.append(
                FlattenedTensorMetadata(
                    name=meta.name,
                    shape=torch.Size(meta.shape),
                    dtype=self._normalize_torch_dtype(meta.dtype),
                    start_idx=int(meta.start_idx),
                    end_idx=int(meta.end_idx),
                    numel=int(meta.numel),
                )
            )

        bucket = FlattenedTensorBucket(
            flattened_tensor=flattened_tensor,
            metadata=converted_metadata,
        )
        return bucket.reconstruct_tensors()

    def _normalize_torch_dtype(self, dtype: Any) -> torch.dtype:
        if isinstance(dtype, torch.dtype):
            return dtype
        if isinstance(dtype, str):
            name = dtype.split(".")[-1]
            normalized = getattr(torch, name, None)
            if isinstance(normalized, torch.dtype):
                return normalized
        raise ValueError(f"Unsupported dtype in flattened_bucket metadata: {dtype!r}")
