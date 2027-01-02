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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.distributed.tensor import DTensor, distribute_tensor

from sglang.multimodal_gen.runtime.cache.conditioning import (
    invalidate_conditioning_caches,
)
from sglang.multimodal_gen.runtime.cache.teacache import TeaCacheMixin
from sglang.multimodal_gen.runtime.layers.quantization.weight_only_fp8 import (
    is_promoted_fp8_linear,
    is_weight_only_fp8_linear,
    requires_paired_fp8_weight_update,
    slice_loaded_fp8_tensor,
    update_promoted_fp8_weight_in_place,
    validate_loaded_fp8_tensor,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    _list_safetensors_files,
    get_param_names_mapping,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.loader.weights.hub import maybe_download_model
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.use_dtype_copies import (
    leave_use_dtype,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    restore_weight_snapshot,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.models.encoders.base import TextEncoder
from sglang.multimodal_gen.runtime.observability.profiler import maybe_record_function
from sglang.multimodal_gen.runtime.pipelines.diffusers_pipeline import DiffusersPipeline
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
    LoRAPipeline,
    stack_or_compose_fused_lora,
)
from sglang.multimodal_gen.runtime.post_training.weight_wire import (
    SharedBroadcastSession,
    SharedCudaWeight,
    agree_shared_plan,
)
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


def _validate_weight_update_source(
    module: torch.nn.Module, *, weights_path: str | None
) -> None:
    if isinstance(module, (BaseDiT, TextEncoder)):
        module.validate_weight_update_source(weights_path=weights_path)


def _weight_only_fp8_linears(module: torch.nn.Module) -> dict[str, torch.nn.Module]:
    """Map every weight-only FP8 linear's weight parameter name to its module."""
    linears: dict[str, torch.nn.Module] = {}
    for prefix, sub in module.named_modules():
        if is_weight_only_fp8_linear(sub):
            weight_name = f"{prefix}.weight" if prefix else "weight"
            linears[weight_name] = sub
    return linears


def _validate_fp8_scale_pairing(
    fp8_linears: dict[str, torch.nn.Module],
    written_names: set[str],
) -> None:
    """Reject scale-only updates without paired weights consistently across ranks."""
    for weight_name, sub in fp8_linears.items():
        if not requires_paired_fp8_weight_update(sub):
            continue
        scale_name = f"{weight_name[: -len('weight')]}weight_scale"
        if scale_name in written_names and weight_name not in written_names:
            raise ValueError(
                f"Cannot update {scale_name} without {weight_name} when FP8 "
                "dequantization cache promotion is active; send both weight "
                "and weight_scale or set "
                "SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0"
            )


def _weight_only_fp8_param_map(
    fp8_linears: dict[str, torch.nn.Module],
) -> dict[str, tuple[torch.nn.Module, str]]:
    """Map every weight-only FP8 linear parameter (weight, scale, bias) to ``(module, kind)``."""
    param_map: dict[str, tuple[torch.nn.Module, str]] = {}
    for weight_name, sub in fp8_linears.items():
        prefix = weight_name[: -len("weight")]
        param_map[weight_name] = (sub, "weight")
        param_map[f"{prefix}weight_scale"] = (sub, "weight_scale")
        if sub.bias is not None:
            param_map[f"{prefix}bias"] = (sub, "bias")
    return param_map


def _probe_tensor(weight: Any) -> torch.Tensor:
    if isinstance(weight, SharedCudaWeight):
        return weight.meta_tensor()
    return weight


def _materialize_weight(
    weight: Any, session: SharedBroadcastSession | None = None
) -> torch.Tensor:
    if session is not None:
        return session.materialize(weight)
    if isinstance(weight, SharedCudaWeight):
        return weight.materialize()
    return weight


def _find_shared_group(value: Any):
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, SharedCudaWeight):
            return item.group
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return None


def _shared_handle_ids(handles: Sequence[SharedCudaWeight]) -> tuple[int, ...]:
    return tuple(handle.handle_id for handle in handles)


def _agree_or_fail_shared_plan(
    shared_group,
    plan_error: str | None,
    handles: Sequence[SharedCudaWeight],
) -> tuple[SharedBroadcastSession | None, str | None]:
    if shared_group is None:
        return None, plan_error
    try:
        session = agree_shared_plan(
            shared_group,
            failed=plan_error is not None,
            handle_ids=_shared_handle_ids(handles) if plan_error is None else (),
        )
    except Exception as e:
        error_msg = plan_error or str(e)
        logger.error(error_msg)
        return None, error_msg
    return session, plan_error


def _validate_plain_param_shape(
    name: str, param: torch.nn.Parameter, loaded_shape: torch.Size
) -> None:
    if (
        not callable(getattr(param, "weight_loader", None))
        and not isinstance(param, DTensor)
        and not isinstance(getattr(param, "data", None), DTensor)
        and param.shape != loaded_shape
    ):
        raise ValueError(
            f"Shape mismatch for {name}: model={param.shape}, loaded={loaded_shape}"
        )


def _write_offloaded_entry(
    name: str,
    loaded_weight: torch.Tensor,
    offload_managers: list,
    model_params: dict[str, torch.nn.Parameter],
) -> None:
    single = {name: loaded_weight}
    handled = False
    for manager in offload_managers:
        updated = manager.update_cpu_weights(single)
        if updated and name in updated:
            handled = True
    if not handled:
        load_weights_into_model(((name, loaded_weight),), model_params)


def _partition_lora_pairs(
    pairs: dict[str, tuple[Any, Any]],
    layer_dict: dict[str, object],
    dit_module: torch.nn.Module,
    target_module: str,
    *,
    lora_rank: int | None = None,
    log_warnings: bool = True,
) -> tuple[
    list[tuple[Any, Any, Any]], dict[Any, dict[int, tuple[Any, Any]]], int, list[str]
]:
    skipped = 0
    unknown_layers: list[str] = []
    plain_pairs: list[tuple[Any, Any, Any]] = []
    fused_sections: dict[Any, dict[int, tuple[Any, Any]]] = {}
    for layer_name, (lora_a, lora_b) in pairs.items():
        layer, _resolved_key, merge_index = _resolve_lora_ipc_layer_dict_key(
            layer_name, layer_dict, dit_module
        )
        if layer is None:
            if log_warnings:
                logger.warning(
                    "Unknown LoRA layer name %s for target %s; skipping",
                    layer_name,
                    target_module,
                )
            unknown_layers.append(layer_name)
            skipped += 1
            continue
        if log_warnings and lora_rank is not None:
            inferred_rank = int(lora_a.shape[-2])
            if lora_rank != inferred_rank:
                logger.warning(
                    "LoRA rank mismatch for %s: payload=%d request=%d; using payload rank",
                    layer_name,
                    inferred_rank,
                    lora_rank,
                )
        if merge_index is None:
            plain_pairs.append((lora_a, lora_b, layer))
        else:
            fused_sections.setdefault(layer, {})[merge_index] = (lora_a, lora_b)
    return plain_pairs, fused_sections, skipped, unknown_layers


def _own_ipc_lora_tensor(raw: Any, tensor: torch.Tensor) -> torch.Tensor:
    """Copy borrowed IPC LoRA factors into worker-owned storage before replying."""
    if isinstance(raw, SharedCudaWeight):
        if raw.group.rank_in_group != 0:
            return tensor
        if raw._tensor is not None and tensor.data_ptr() != raw._tensor.data_ptr():
            return tensor
    with torch.inference_mode(False), torch.no_grad():
        return tensor.detach().clone()


def _apply_lora_pairs(
    plain_pairs: list[tuple[Any, Any, Any]],
    fused_sections: dict[Any, dict[int, tuple[Any, Any]]],
    layer_dict: dict[str, object],
    *,
    lora_alpha: int | None,
    merge_weights: bool,
    session: SharedBroadcastSession | None,
) -> int:
    updated = 0
    for raw_a, raw_b, layer in plain_pairs:
        lora_a = _own_ipc_lora_tensor(raw_a, _materialize_weight(raw_a, session))
        lora_b = _own_ipc_lora_tensor(raw_b, _materialize_weight(raw_b, session))
        inferred_rank = int(lora_a.shape[-2])
        layer.lora_rank = inferred_rank
        layer.lora_alpha = lora_alpha if lora_alpha is not None else inferred_rank
        layer.set_lora_weights(
            lora_a, lora_b, merge_weights=merge_weights, clear_existing=True
        )
        del lora_a, lora_b
        updated += 1
    for layer, layer_sections in fused_sections.items():
        indices = sorted(layer_sections)
        a_list = [_materialize_weight(layer_sections[i][0], session) for i in indices]
        b_list = [_materialize_weight(layer_sections[i][1], session) for i in indices]
        lora_a, lora_b, fused_alpha = stack_or_compose_fused_lora(
            a_list, b_list, lora_alpha
        )
        del a_list, b_list
        if fused_alpha is not None:
            # Composed pairs fold the scale; alpha == rank keeps it neutral.
            layer.lora_rank = fused_alpha
            layer.lora_alpha = fused_alpha
        else:
            inferred_rank = int(lora_a.shape[-2])
            layer.lora_rank = inferred_rank
            layer.lora_alpha = lora_alpha if lora_alpha is not None else inferred_rank
        layer.set_lora_weights(
            lora_a, lora_b, merge_weights=merge_weights, clear_existing=True
        )
        del lora_a, lora_b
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
    return updated


def _normalize_torch_dtype(dtype: Any) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        name = dtype.split(".")[-1]
        normalized = getattr(torch, name, None)
        if isinstance(normalized, torch.dtype):
            return normalized
    raise ValueError(f"Unsupported dtype in flattened_bucket metadata: {dtype!r}")


@dataclass
class _GenericFp8Plan:
    regular_entries: list[tuple[str, Any, Any]]
    promoted_weight_updates: list[tuple[str, Any]]
    model_params: dict[str, torch.nn.Parameter]
    offload_managers: list
    fp8_param_map: dict[str, tuple[torch.nn.Module, str]]
    offloaded_meta: dict[str, tuple[torch.Size, torch.dtype]]
    promoted_fp8: dict[str, torch.nn.Module]
    handles: list[SharedCudaWeight]


@dataclass
class _GenericStreamPlan:
    entries: list[tuple[str, Any, Any]]
    model_params: dict[str, torch.nn.Parameter]
    offload_managers: list
    handles: list[SharedCudaWeight]


@dataclass
class _ModuleLoaderPlan:
    module: torch.nn.Module
    entries: list[tuple[str, Any]]
    local: set[int]
    groups: list[list[int]]
    promoted_weight_entries: dict[str, int]
    resident_promoted_fp8: dict[str, torch.nn.Module]
    handles: list[SharedCudaWeight]


@dataclass
class _FlattenedBucketPlan:
    module: torch.nn.Module
    flattened_tensor: Any
    metadata: list[FlattenedTensorMetadata]
    handles: list[SharedCudaWeight]


def _write_offloaded_fp8_or_regular(
    name: str,
    tensor: torch.Tensor,
    offload_managers: list,
    fp8_param_map: dict[str, tuple[torch.nn.Module, str]],
    offloaded_meta: dict[str, tuple[torch.Size, torch.dtype]],
) -> bool:
    local_shape, host_dtype = offloaded_meta[name]
    local_tensor = tensor
    if name in fp8_param_map:
        sub, kind = fp8_param_map[name]
        local_tensor = slice_loaded_fp8_tensor(sub, kind, tensor, local_shape).to(
            host_dtype
        )
    updated = False
    for manager in offload_managers:
        if name in (manager.update_cpu_weights({name: local_tensor}) or ()):
            updated = True
    del local_tensor
    return updated


def _plan_generic_fp8_updates(
    entries: list[tuple[str, Any, Any]],
    model_params: dict[str, torch.nn.Parameter],
    offload_managers: list,
    fp8_linears: dict[str, torch.nn.Module],
) -> _GenericFp8Plan:
    """Validate and plan updates for modules containing weight-only FP8 linears."""
    if offload_managers and any(shard_id is not None for _, _, shard_id in entries):
        raise NotImplementedError(
            "Fused-parameter weight updates are not supported for "
            "layerwise-offloaded modules."
        )

    fp8_param_map = _weight_only_fp8_param_map(fp8_linears)
    offloaded_meta: dict[str, tuple[torch.Size, torch.dtype]] = {}
    if offload_managers:
        for name in set(fp8_param_map) | {n for n, _, _ in entries}:
            for manager in offload_managers:
                host = manager.get_cpu_weight(name)
                if host is not None:
                    offloaded_meta[name] = (host.shape, host.dtype)
                    break

    promoted_fp8 = {
        weight_name: sub
        for weight_name, sub in fp8_linears.items()
        if is_promoted_fp8_linear(sub)
        and (
            weight_name not in offloaded_meta
            or sub.weight.shape == offloaded_meta[weight_name][0]
        )
    }

    # validate the full batch before mutating any live parameter or host buffer
    _validate_fp8_scale_pairing(fp8_linears, {n for n, _, _ in entries})
    for name, raw_weight, shard_id in entries:
        tensor = _probe_tensor(raw_weight)
        if name in fp8_param_map:
            if shard_id is not None:
                raise ValueError(
                    f"Fused shard updates are not supported for weight-only FP8 "
                    f"parameter {name}"
                )
            sub, kind = fp8_param_map[name]
            local_shape = (
                offloaded_meta[name][0]
                if name in offloaded_meta
                else model_params[name].shape
            )
            validate_loaded_fp8_tensor(sub, kind, tensor, local_shape=local_shape)
        elif name in offloaded_meta:
            host_shape, _ = offloaded_meta[name]
            if not isinstance(tensor, DTensor) and tuple(tensor.shape) != tuple(
                host_shape
            ):
                raise ValueError(
                    f"Shape mismatch for {name}: "
                    f"expected={tuple(host_shape)}, loaded={tuple(tensor.shape)}"
                )
        elif not offload_managers and name in model_params:
            _validate_plain_param_shape(name, model_params[name], tensor.shape)

    promoted_by_name: dict[str, Any] = {}
    regular_entries: list[tuple[str, Any, Any]] = []
    for name, raw_weight, shard_id in entries:
        if name in promoted_fp8:
            promoted_by_name[name] = raw_weight
        else:
            regular_entries.append((name, raw_weight, shard_id))
    promoted_weight_updates = list(promoted_by_name.items())
    handles = [
        raw for _, raw, _ in regular_entries if isinstance(raw, SharedCudaWeight)
    ] + [raw for _, raw in promoted_weight_updates if isinstance(raw, SharedCudaWeight)]
    return _GenericFp8Plan(
        regular_entries=regular_entries,
        promoted_weight_updates=promoted_weight_updates,
        model_params=model_params,
        offload_managers=offload_managers,
        fp8_param_map=fp8_param_map,
        offloaded_meta=offloaded_meta,
        promoted_fp8=promoted_fp8,
        handles=handles,
    )


def _execute_generic_fp8_plan(
    plan: _GenericFp8Plan,
    *,
    session: SharedBroadcastSession | None = None,
) -> None:
    # write scales, biases, and non-promoted weights first, streaming one tensor
    # at a time so peer ranks only hold one materialized tensor at once
    if plan.offload_managers:
        for name, raw_weight, shard_id in plan.regular_entries:
            tensor = _materialize_weight(raw_weight, session)
            handled = False
            if name in plan.offloaded_meta:
                handled = _write_offloaded_fp8_or_regular(
                    name,
                    tensor,
                    plan.offload_managers,
                    plan.fp8_param_map,
                    plan.offloaded_meta,
                )
            if not handled:
                load_weights_into_model(((name, tensor, shard_id),), plan.model_params)
            del tensor
    else:
        load_weights_into_model(
            (
                (name, _materialize_weight(raw_weight, session), shard_id)
                for name, raw_weight, shard_id in plan.regular_entries
            ),
            plan.model_params,
        )

    for weight_name, raw_weight in plan.promoted_weight_updates:
        loaded_weight = _materialize_weight(raw_weight, session)
        sub = plan.promoted_fp8[weight_name]
        scale_override = None
        if weight_name in plan.offloaded_meta:
            _write_offloaded_fp8_or_regular(
                weight_name,
                loaded_weight,
                plan.offload_managers,
                plan.fp8_param_map,
                plan.offloaded_meta,
            )
            scale_name = f"{weight_name[: -len('weight')]}weight_scale"
            for manager in plan.offload_managers:
                host_scale = manager.get_cpu_weight(scale_name)
                if host_scale is not None:
                    scale_override = host_scale
                    break
        update_promoted_fp8_weight_in_place(sub, loaded_weight, scale=scale_override)
        del loaded_weight


def _apply_generic_fp8_updates(
    entries: list[tuple[str, Any, Any]],
    model_params: dict[str, torch.nn.Parameter],
    offload_managers: list,
    fp8_linears: dict[str, torch.nn.Module],
) -> None:
    """Validate and apply updates for modules containing weight-only FP8 linears."""
    plan = _plan_generic_fp8_updates(
        entries, model_params, offload_managers, fp8_linears
    )
    _execute_generic_fp8_plan(plan)


def _plan_generic_module_update(
    module: torch.nn.Module,
    entries: Sequence[tuple[str, Any]],
) -> _GenericFp8Plan | _GenericStreamPlan:
    model_params = dict(module.named_parameters())
    mapped = list(_iter_module_weight_updates(module, entries, model_params))
    offload_managers: list = []
    if is_layerwise_offloaded_module(module):
        offload_managers = [m for m in module.layerwise_offload_managers if m.enabled]

    fp8_linears = _weight_only_fp8_linears(module)
    if fp8_linears:
        return _plan_generic_fp8_updates(
            mapped, model_params, offload_managers, fp8_linears
        )

    if offload_managers:
        # Check every mapped shard before copying any parameter so a rejected
        # fused shard never leaves earlier offloaded parameters mutated.
        if any(shard_id is not None for _, _, shard_id in mapped):
            raise NotImplementedError(
                "Fused-parameter weight updates are not supported for "
                "layerwise-offloaded modules."
            )
    else:
        for name, raw_weight, shard_id in mapped:
            if shard_id is None:
                _validate_plain_param_shape(name, model_params[name], raw_weight.shape)

    handles = [raw for _, raw, _ in mapped if isinstance(raw, SharedCudaWeight)]
    return _GenericStreamPlan(
        entries=mapped,
        model_params=model_params,
        offload_managers=offload_managers,
        handles=handles,
    )


def _execute_generic_stream_plan(
    plan: _GenericStreamPlan,
    *,
    session: SharedBroadcastSession | None = None,
) -> None:
    if plan.offload_managers:
        for name, raw_weight, shard_id in plan.entries:
            if shard_id is not None:
                raise NotImplementedError(
                    "Fused-parameter weight updates are not supported for "
                    "layerwise-offloaded modules."
                )
            loaded_weight = _materialize_weight(raw_weight, session)
            _write_offloaded_entry(
                name, loaded_weight, plan.offload_managers, plan.model_params
            )
            del loaded_weight
    else:
        load_weights_into_model(
            (
                (name, _materialize_weight(raw_weight, session), shard_id)
                for name, raw_weight, shard_id in plan.entries
            ),
            plan.model_params,
        )


def _plan_module_weight_update_from_entries(
    module: torch.nn.Module,
    entries: Sequence[tuple[str, Any]],
    *,
    weights_path: str | None = None,
) -> _ModuleLoaderPlan | _GenericFp8Plan | _GenericStreamPlan:
    if getattr(module, "weight_updates_use_load_weights", False):
        return _plan_module_loader_update(module, entries, weights_path=weights_path)
    return _plan_generic_module_update(module, entries)


def _execute_module_plan(
    plan: _ModuleLoaderPlan
    | _GenericFp8Plan
    | _GenericStreamPlan
    | _FlattenedBucketPlan,
    *,
    session: SharedBroadcastSession | None = None,
) -> None:
    if isinstance(plan, _FlattenedBucketPlan):
        flattened_tensor = _materialize_weight(plan.flattened_tensor, session)
        bucket = FlattenedTensorBucket(
            flattened_tensor=flattened_tensor,
            metadata=plan.metadata,
        )
        entries = bucket.reconstruct_tensors()
        del flattened_tensor
        sub_plan = _plan_module_weight_update_from_entries(plan.module, entries)
        _execute_module_plan(sub_plan)
        return
    if isinstance(plan, _ModuleLoaderPlan):
        _execute_module_loader_plan(plan, session=session)
        return
    if isinstance(plan, _GenericFp8Plan):
        _execute_generic_fp8_plan(plan, session=session)
        return
    _execute_generic_stream_plan(plan, session=session)


def _load_weights_into_module(
    module: torch.nn.Module,
    weights_iter,
    *,
    weights_path: str | None = None,
) -> None:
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
    """
    _validate_weight_update_source(module, weights_path=weights_path)
    with torch.inference_mode():
        # updates must land in the load-dtype originals, not in a use's copies
        leave_use_dtype(module)
        restore_weight_snapshot(module)
        if getattr(module, "weight_updates_use_load_weights", False):
            _update_with_module_loader(module, weights_iter, weights_path=weights_path)
            return
        if isinstance(weights_iter, Sequence):
            plan = _plan_generic_module_update(module, weights_iter)
            _execute_module_plan(plan)
            return

        model_params = dict(module.named_parameters())
        weights_iter = _iter_module_weight_updates(module, weights_iter, model_params)

        offload_managers: list = []
        if is_layerwise_offloaded_module(module):
            offload_managers = [
                m for m in module.layerwise_offload_managers if m.enabled
            ]

        fp8_linears = _weight_only_fp8_linears(module)
        if fp8_linears:
            _apply_generic_fp8_updates(
                list(weights_iter),
                model_params,
                offload_managers,
                fp8_linears,
            )
            return

        if offload_managers:
            # Stream one parameter at a time so layerwise-offloaded models do
            # not hold all incoming weights on GPU simultaneously.
            for name, raw_weight, shard_id in weights_iter:
                if shard_id is not None:
                    raise NotImplementedError(
                        "Fused-parameter weight updates are not supported for "
                        "layerwise-offloaded modules."
                    )
                loaded_weight = _materialize_weight(raw_weight)
                _write_offloaded_entry(
                    name, loaded_weight, offload_managers, model_params
                )
                del loaded_weight
        else:
            load_weights_into_model(
                (
                    (name, _materialize_weight(raw_weight), shard_id)
                    for name, raw_weight, shard_id in weights_iter
                ),
                model_params,
            )


def _plan_module_loader_update(
    module: torch.nn.Module,
    weights_iter,
    *,
    weights_path: str | None = None,
) -> _ModuleLoaderPlan:
    """Validate and group module-loader updates while keeping shared handles lazy."""
    _validate_weight_update_source(module, weights_path=weights_path)
    entries = list(weights_iter)
    fp8_linears = _weight_only_fp8_linears(module)
    fp8_param_map = _weight_only_fp8_param_map(fp8_linears)
    check = _UpdateTargets(
        module,
        shape_only=True,
        promoted_fp8={
            w: sub for w, sub in fp8_linears.items() if is_promoted_fp8_linear(sub)
        },
    )
    whole_only = getattr(module, "updates_need_full_tensor", frozenset())
    param_name = getattr(module, "checkpoint_parameter_name", None)
    local: set[int] = set()
    writes: list[tuple[int, set[int]]] = []
    promoted_weight_entries: dict[str, int] = {}
    for index, (name, raw_weight) in enumerate(entries):
        tensor = _probe_tensor(raw_weight)
        target = (
            name if name in check or param_name is None else param_name(name, check)
        )
        if target is not None and target in fp8_param_map:
            sub, kind = fp8_param_map[target]
            validate_loaded_fp8_tensor(
                sub, kind, tensor, local_shape=check.local_shape(target)
            )
            if kind == "weight" and target in check.promoted_fp8:
                entries[index] = (target, raw_weight)
                promoted_weight_entries[target] = index
                continue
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
            entries[index] = (target, raw_weight)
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

    if fp8_linears:
        written_ids = {pid for _, param_ids in writes for pid in param_ids}
        written_names = check.names_for_ids(written_ids) | set(promoted_weight_entries)
        _validate_fp8_scale_pairing(fp8_linears, written_names)
    resident_promoted_fp8 = check.promoted_fp8
    del check

    groups = _group_by_parameter(writes)
    handles = [
        entries[idx][1]
        for indices in groups
        for idx in indices
        if isinstance(entries[idx][1], SharedCudaWeight)
    ] + [
        entries[idx][1]
        for idx in promoted_weight_entries.values()
        if isinstance(entries[idx][1], SharedCudaWeight)
    ]
    return _ModuleLoaderPlan(
        module=module,
        entries=entries,
        local=local,
        groups=groups,
        promoted_weight_entries=promoted_weight_entries,
        resident_promoted_fp8=resident_promoted_fp8,
        handles=handles,
    )


def _execute_module_loader_plan(
    plan: _ModuleLoaderPlan,
    *,
    session: SharedBroadcastSession | None = None,
) -> None:
    targets = _UpdateTargets(plan.module, shape_only=False)
    for indices in plan.groups:
        if len(indices) == 1 and indices[0] in plan.local:
            name, raw_weight = plan.entries[indices[0]]
            tensor = _materialize_weight(raw_weight, session)
            targets.write_local(name, tensor)
            del tensor
            continue
        for index in indices:
            name, raw_weight = plan.entries[index]
            tensor = _materialize_weight(raw_weight, session)
            if index in plan.local:
                targets[name].data.copy_(tensor)
            else:
                plan.module.load_weights([(name, tensor)], params=targets)
            del tensor
        targets.commit()
    del targets

    # rebuild promoted FP8 weights in place one layer at a time against updated scales
    for weight_name, entry_index in plan.promoted_weight_entries.items():
        _, raw_weight = plan.entries[entry_index]
        tensor = _materialize_weight(raw_weight, session)
        update_promoted_fp8_weight_in_place(
            plan.resident_promoted_fp8[weight_name], tensor
        )
        del tensor


def _update_with_module_loader(
    module: torch.nn.Module,
    weights_iter,
    *,
    weights_path: str | None = None,
) -> None:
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
    plan = _plan_module_loader_update(module, weights_iter, weights_path=weights_path)
    _execute_module_loader_plan(plan)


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

    def __init__(
        self,
        module: torch.nn.Module,
        *,
        shape_only: bool,
        promoted_fp8: dict[str, torch.nn.Module] | None = None,
    ):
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
        self.promoted_fp8: dict[str, torch.nn.Module] = {}
        if promoted_fp8:
            for name, sub in promoted_fp8.items():
                param = self._params.get(name)
                if param is not None and self._host_value(name, param)[1] is None:
                    self.promoted_fp8[name] = sub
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

    def names_for_ids(self, param_ids: set[int]) -> set[str]:
        return {name for name, param in self._params.items() if id(param) in param_ids}

    def local_shape(self, name: str) -> torch.Size | None:
        param = self._params.get(name)
        if param is None:
            return None
        _, host = self._host_value(name, param)
        return (param if host is None else host).shape

    def local_dtype(self, name: str, tensor: torch.Tensor) -> torch.dtype | None:
        """The dtype of the parameter named ``name`` if ``tensor`` has its local
        shape, which makes it this rank's value of it; None otherwise."""
        param = self._params.get(name)
        if param is None:
            return None
        _, host = self._host_value(name, param)
        value = param if host is None else host
        if tensor.shape != value.shape:
            return None
        return value.dtype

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
            del loaded_weight
            continue

        mapped_name, merge_index = (
            map_name(name) if map_name is not None else (name, None)
        )
        if mapped_name in model_params:
            yield mapped_name, loaded_weight, merge_index
            del loaded_weight
            continue

        del loaded_weight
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
        del entry, loaded_weight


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

    @maybe_record_function("WEIGHT UPDATE disk")
    def update_weights_from_disk(
        self,
        model_path: str,
        flush_cache: bool = True,
        target_modules: list[str] | None = None,
    ) -> tuple[bool, str]:
        """Update model weights from disk without restarting the server."""
        with maybe_record_function("WEIGHT UPDATE invalidate conditioning caches"):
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
            with maybe_record_function("WEIGHT UPDATE resolve checkpoint"):
                local_model_path = maybe_download_model(model_path)
        except Exception as e:
            return False, f"Failed to download model: {e}"

        with maybe_record_function("WEIGHT UPDATE validate checkpoint"):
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
                    _validate_weight_update_source(
                        module, weights_path=weights_map[module_name]
                    )
            except (ValueError, NotImplementedError) as e:
                logger.error(str(e))
                return False, str(e)

        logger.info(
            f"Updating {len(weights_map)} modules: "
            + ", ".join(f"{n} <- {p}" for n, p in weights_map.items())
        )

        success, message = self._apply_weights(modules_to_update, weights_map)

        with maybe_record_function("WEIGHT UPDATE cleanup"):
            if success:
                for module_name, _ in modules_to_update:
                    self._module_weight_dirs[module_name] = weights_map[module_name]
                if target_modules is None:
                    self.pipeline.model_path = local_model_path
                with maybe_record_function(
                    "WEIGHT UPDATE refresh weight-derived caches"
                ):
                    for module_name, module in modules_to_update:
                        if isinstance(module, BaseDiT):
                            # Weight-derived caches must not survive a weight swap
                            # (regardless of flush_cache, which only governs
                            # optimization caches like TeaCache).
                            module.refresh_weight_derived_caches(
                                weights_path=weights_map[module_name]
                            )

            with maybe_record_function("WEIGHT UPDATE collect Python garbage"):
                gc.collect()
            with maybe_record_function("WEIGHT UPDATE empty CUDA cache"):
                torch.cuda.empty_cache()

            if success and flush_cache:
                with maybe_record_function("WEIGHT UPDATE reset TeaCache"):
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
                with maybe_record_function(f"WEIGHT UPDATE load {module_name}"):
                    weights_iter = _get_weights_iter(weights_map[module_name])
                    _load_weights_into_module(
                        module, weights_iter, weights_path=weights_map[module_name]
                    )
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
                with maybe_record_function("WEIGHT UPDATE rollback"):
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
            _load_weights_into_module(
                module, weights_iter, weights_path=str(weights_dir)
            )

    def update_weights_from_tensor(
        self,
        named_tensors: Any,
        load_format: str | None = None,
        target_modules: list[str] | None = None,
        weight_update_mode: str | None = None,
        lora_alpha: int | None = None,
        lora_rank: int | None = None,
        shared_group=None,
    ) -> tuple[bool, str]:
        invalidate_conditioning_caches()
        if shared_group is None:
            shared_group = _find_shared_group(named_tensors)
        if weight_update_mode == LORA_MERGE_WEIGHT_UPDATE_MODE:
            return self._update_lora_from_tensor(
                named_tensors=named_tensors,
                load_format=load_format,
                target_modules=target_modules,
                lora_alpha=lora_alpha,
                lora_rank=lora_rank,
                shared_group=shared_group,
            )

        if target_modules is None:
            target_modules = [_DEFAULT_TENSOR_TARGET_MODULE]

        module_plans: list[tuple[str, torch.nn.Module, Any]] = []
        plan_error: str | None = None
        try:
            modules_to_update = self._collect_modules(target_modules)
            if not modules_to_update:
                raise ValueError(
                    f"No matching modules found for update. "
                    f"Requested: {target_modules}. "
                    f"Available nn.Module(s): {list(get_updatable_modules(self.pipeline).keys())}"
                )
            module_payloads = self._resolve_module_payloads(
                named_tensors=named_tensors,
                modules_to_update=modules_to_update,
            )
            for _module_name, module in modules_to_update:
                _validate_weight_update_source(module, weights_path=None)

            # Plan and validate every module lazily before any rank broadcasts.
            with torch.inference_mode():
                for module_name, module in modules_to_update:
                    leave_use_dtype(module)
                    restore_weight_snapshot(module)
                    plan = self._plan_module_payload(
                        module, module_payloads[module_name], load_format
                    )
                    module_plans.append((module_name, module, plan))
        except Exception as e:
            plan_error = str(e)
            logger.error(plan_error)

        all_handles = (
            [h for _, _, plan in module_plans for h in plan.handles]
            if plan_error is None
            else []
        )
        session, error_msg = _agree_or_fail_shared_plan(
            shared_group, plan_error, all_handles
        )
        if error_msg is not None:
            return False, error_msg

        updated_modules: list[str] = []
        with torch.inference_mode():
            for module_name, _module, plan in module_plans:
                try:
                    _execute_module_plan(plan, session=session)
                    updated_modules.append(module_name)
                except Exception as e:
                    if session is not None:
                        session.abort_if_pending()
                    error_msg = (
                        f"Failed to update module '{module_name}' from tensor: {e}. "
                        f"The pipeline may be partially updated. "
                        f"Please discard the whole weights and reload from a known-good checkpoint."
                    )
                    logger.error(error_msg, exc_info=True)
                    return False, error_msg

        for _module_name, module, _plan in module_plans:
            if isinstance(module, BaseDiT):
                # Same invariant as the disk path. Any model whose derived
                # state needs an on-disk source rejected this update above, so
                # what reaches here only has caches to drop.
                module.refresh_weight_derived_caches(weights_path=None)

        # This path copies into existing parameters. Collect short-lived
        # cycles from the update, leaving older generations to automatic GC.
        gc.collect(0)
        torch.cuda.empty_cache()
        names = ", ".join(updated_modules)
        message = f"Updated {len(updated_modules)} modules from tensor ({names})."
        logger.info(message)
        return True, message

    def _plan_lora_update(
        self,
        *,
        named_tensors: Any,
        load_format: str | None,
        target_modules: list[str] | None,
        lora_rank: int | None,
    ):
        if not isinstance(self.pipeline, LoRAPipeline):
            raise ValueError(
                "LoRA merge weight update requires a LoRAPipeline-backed model"
            )

        if target_modules is None:
            target_modules = [_DEFAULT_TENSOR_TARGET_MODULE]
        if len(target_modules) != 1:
            raise ValueError(
                "LoRA IPC weight update requires exactly one target module per request"
            )
        target_module = target_modules[0]
        if target_module not in _LORA_IPC_TARGET_MODULES:
            raise ValueError(
                f"LoRA IPC weight update supports target_modules in "
                f"{sorted(_LORA_IPC_TARGET_MODULES)}, got {target_module!r}"
            )

        modules_to_update = self._collect_modules([target_module])
        module_payloads = self._resolve_module_payloads(
            named_tensors=named_tensors,
            modules_to_update=modules_to_update,
        )
        payload = module_payloads[target_module]
        bucket_plan = None
        if load_format == "flattened_bucket":
            flattened_tensor, converted_metadata = self._parse_flattened_bucket(payload)
            raw_entries = [
                (meta.name, torch.empty(meta.shape, device="meta", dtype=meta.dtype))
                for meta in converted_metadata
            ]
            bucket_plan = (flattened_tensor, converted_metadata)
        elif isinstance(payload, (list, tuple)):
            raw_entries = list(payload)
        else:
            raise ValueError(
                f"Unsupported module payload type for load_format={load_format}: "
                f"{type(payload).__name__}"
            )

        pairs = _group_lora_ab_tensors(raw_entries)
        if not pairs:
            raise ValueError("No LoRA A/B tensor pairs found in payload")

        dit_module = dict(modules_to_update).get(target_module)
        if dit_module is None:
            raise ValueError(
                f"No DiT module found for LoRA IPC target {target_module!r}"
            )
        if isinstance(dit_module, BaseDiT):
            # Before convert_to_lora_layers() wraps anything: a layer the model
            # cannot host is skipped as "unknown" further down, which would
            # publish success for a partially applied adapter.
            dit_module.validate_lora_layers(list(pairs))

        lora_pipeline: LoRAPipeline = self.pipeline
        if not lora_pipeline.lora_initialized:
            # Match disk LoRA loading: wrap all supported Linear layers regardless
            # of lora_target_modules. Training-side HF keys are resolved at write time.
            # Layerwise keeps manager views; do not disable offload or load_all.
            saved_lora_target_modules = lora_pipeline.lora_target_modules
            lora_pipeline.lora_target_modules = None
            try:
                lora_pipeline.convert_to_lora_layers()
            finally:
                lora_pipeline.lora_target_modules = saved_lora_target_modules

        layer_dict = _get_lora_layer_dict(lora_pipeline, target_module)
        plain_pairs, fused_sections, skipped, unknown_layers = _partition_lora_pairs(
            pairs,
            layer_dict,
            dit_module,
            target_module,
            lora_rank=lora_rank,
            log_warnings=True,
        )

        if not plain_pairs and not fused_sections:
            sample = unknown_layers[:5]
            raise ValueError(
                f"No LoRA layers updated for {target_module} ({skipped} unknown layer names"
                f"{f', e.g. {sample}' if sample else ''}); "
                "check training-side layer name mapping"
            )

        if bucket_plan is not None:
            handles = (
                [bucket_plan[0]] if isinstance(bucket_plan[0], SharedCudaWeight) else []
            )
        else:
            handles = []
            for lora_a, lora_b, _ in plain_pairs:
                if isinstance(lora_a, SharedCudaWeight):
                    handles.append(lora_a)
                if isinstance(lora_b, SharedCudaWeight):
                    handles.append(lora_b)
            for layer_sections in fused_sections.values():
                for i in sorted(layer_sections):
                    lora_a, lora_b = layer_sections[i]
                    if isinstance(lora_a, SharedCudaWeight):
                        handles.append(lora_a)
                    if isinstance(lora_b, SharedCudaWeight):
                        handles.append(lora_b)

        return (
            lora_pipeline,
            dit_module,
            target_module,
            layer_dict,
            bucket_plan,
            plain_pairs,
            fused_sections,
            skipped,
            handles,
        )

    def _update_lora_from_tensor(
        self,
        named_tensors: Any,
        load_format: str | None,
        target_modules: list[str] | None,
        lora_alpha: int | None,
        lora_rank: int | None,
        shared_group=None,
    ) -> tuple[bool, str]:
        plan = None
        plan_error: str | None = None
        try:
            plan = self._plan_lora_update(
                named_tensors=named_tensors,
                load_format=load_format,
                target_modules=target_modules,
                lora_rank=lora_rank,
            )
        except Exception as e:
            plan_error = str(e)
            logger.error(plan_error)

        handles = plan[-1] if plan is not None else []
        session, error_msg = _agree_or_fail_shared_plan(
            shared_group, plan_error, handles
        )
        if error_msg is not None:
            return False, error_msg

        (
            lora_pipeline,
            dit_module,
            target_module,
            layer_dict,
            bucket_plan,
            plain_pairs,
            fused_sections,
            skipped,
            _handles,
        ) = plan

        try:
            if bucket_plan is not None:
                flattened_tensor = _materialize_weight(bucket_plan[0], session)
                bucket = FlattenedTensorBucket(
                    flattened_tensor=flattened_tensor,
                    metadata=bucket_plan[1],
                )
                reconstructed_pairs = _group_lora_ab_tensors(
                    list(bucket.reconstruct_tensors())
                )
                del flattened_tensor
                plain_pairs, fused_sections, _, _ = _partition_lora_pairs(
                    reconstructed_pairs,
                    layer_dict,
                    dit_module,
                    target_module,
                    log_warnings=False,
                )

            # Honor lora_merge_mode: merged and unmerged evaluation differ bitwise.
            merge_mode = lora_pipeline._resolve_lora_merge_mode(None, None)
            merge_weights = lora_pipeline._should_merge_lora_for_layers(
                target_module, layer_dict, merge_mode
            )
            with lora_pipeline._weight_update_context([(target_module, layer_dict)]):
                updated = _apply_lora_pairs(
                    plain_pairs,
                    fused_sections,
                    layer_dict,
                    lora_alpha=lora_alpha,
                    merge_weights=merge_weights,
                    session=session,
                )
            from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
                finish_offload_writeback,
            )

            finish_offload_writeback()
        except Exception as e:
            if session is not None:
                session.abort_if_pending()
            logger.error(
                "Failed to update LoRA layers from tensor: %s", e, exc_info=True
            )
            return False, str(e)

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

        del plan, bucket_plan, plain_pairs, fused_sections
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.ipc_collect()
            torch.cuda.empty_cache()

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

    def _parse_flattened_bucket(
        self, module_payload: Any
    ) -> tuple[Any, list[FlattenedTensorMetadata]]:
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
        if not isinstance(flattened_tensor, (torch.Tensor, SharedCudaWeight)):
            raise ValueError(
                "flattened_bucket 'flattened_tensor' must be a torch.Tensor."
            )
        if not isinstance(metadata, list):
            raise ValueError("flattened_bucket 'metadata' must be a list.")

        converted_metadata = [
            FlattenedTensorMetadata(
                name=meta.name,
                shape=torch.Size(meta.shape),
                dtype=_normalize_torch_dtype(meta.dtype),
                start_idx=int(meta.start_idx),
                end_idx=int(meta.end_idx),
                numel=int(meta.numel),
            )
            for meta in metadata
        ]
        return flattened_tensor, converted_metadata

    def _plan_module_payload(
        self,
        module: torch.nn.Module,
        module_payload: Any,
        load_format: str | None,
    ):
        if load_format == "flattened_bucket":
            flattened_tensor, converted_metadata = self._parse_flattened_bucket(
                module_payload
            )
            meta_entries = [
                (meta.name, torch.empty(meta.shape, device="meta", dtype=meta.dtype))
                for meta in converted_metadata
            ]
            # Validate shard rules, shapes, and FP8 pairing before broadcasting.
            _plan_module_weight_update_from_entries(module, meta_entries)
            handles = (
                [flattened_tensor]
                if isinstance(flattened_tensor, SharedCudaWeight)
                else []
            )
            return _FlattenedBucketPlan(
                module=module,
                flattened_tensor=flattened_tensor,
                metadata=converted_metadata,
                handles=handles,
            )

        if isinstance(module_payload, (list, tuple)):
            return _plan_module_weight_update_from_entries(module, module_payload)

        raise ValueError(
            f"Unsupported module payload type for load_format={load_format}: "
            f"{type(module_payload).__name__}"
        )
