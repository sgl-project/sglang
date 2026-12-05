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

import contextlib
import gc
import hashlib
import itertools
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import safetensors.torch as safetensors_torch
import torch
from safetensors import safe_open
from torch.distributed.tensor import DTensor, distribute_tensor

from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.multimodal_gen.runtime.cache.conditioning import (
    invalidate_conditioning_caches,
)
from sglang.multimodal_gen.runtime.cache.teacache import TeaCacheMixin
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    MergedReplicatedLinear,
    ParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_fp8 import (
    ModelOptFp8LinearMethod as FlatModelOptFp8LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
    ModelOptFp8LinearMethod as HfModelOptFp8LinearMethod,
)
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    _compute_shard_fingerprints,
    _compute_shard_stats,
    _list_safetensors_files,
    get_param_names_mapping,
)
from sglang.multimodal_gen.runtime.loader.weight_readers import FALLBACK_READER
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    _raise_if_duplicate_safetensors_keys,
    default_weight_loader,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    restore_weight_snapshot,
    weight_snapshot,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.models.parameter import (
    BlockQuantScaleParameter,
    PackedColumnParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
    _ColumnvLLMParameter,
)
from sglang.multimodal_gen.runtime.pipelines.diffusers_pipeline import DiffusersPipeline
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
    LoRAPipeline,
    stack_or_compose_fused_lora,
)
from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import maybe_download_model
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.layers.quantization.fp8_utils import normalize_e4m3fn_to_e4m3fnuz
from sglang.srt.layers.quantization.utils import convert_to_channelwise
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding as SrtVocabParallelEmbedding,
)
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader as srt_default_weight_loader,
)
from sglang.srt.weight_sync.tensor_bucket import (
    FlattenedTensorBucket,
    FlattenedTensorMetadata,
)

logger = init_logger(__name__)
_DEFAULT_TENSOR_TARGET_MODULE = "transformer"
LORA_MERGE_WEIGHT_UPDATE_MODE = "lora_merge"
_LORA_IPC_TARGET_MODULES = frozenset({"transformer", "transformer_2"})
_MODELOPT_FP8_LINEAR_METHODS = (
    FlatModelOptFp8LinearMethod,
    HfModelOptFp8LinearMethod,
)
_VOCAB_PARALLEL_EMBEDDING_TYPES = (
    VocabParallelEmbedding,
    SrtVocabParallelEmbedding,
)
_PACKED_MM_PARAMETER_TYPES = (PackedColumnParameter, PackedvLLMParameter)
_SCALE_MM_PARAMETER_TYPES = (PerTensorScaleParameter, BlockQuantScaleParameter)
_SRT_LINEAR_BASE_SPEC = ("sglang.srt.layers.linear", "LinearBase")
_STEP_MIXED_FP8_SPEC = (
    "sglang.multimodal_gen.runtime.layers.quantization.modelopt_fp8_step_precision",
    "StepMixedPrecisionFp8LinearMethod",
)
_PI05_FP8_LINEAR_SPEC = (
    "sglang.multimodal_gen.runtime.vla.pi05_quantization",
    "Pi05Fp8Linear",
)
_PI05_POLICY_SPEC = (
    "sglang.multimodal_gen.runtime.models.vlas.pi05_policy",
    "Pi05PolicyModel",
)
_SRT_COLUMN_PARAM_SPEC = ("sglang.srt.layers.parameter", "_ColumnvLLMParameter")
_SRT_ROW_PARAM_SPEC = ("sglang.srt.layers.parameter", "RowvLLMParameter")
_SRT_PACKED_PARAM_SPECS = (
    ("sglang.srt.layers.parameter", "PackedColumnParameter"),
    ("sglang.srt.layers.parameter", "PackedvLLMParameter"),
)
_SRT_SCALE_PARAM_SPECS = (
    ("sglang.srt.layers.parameter", "PerTensorScaleParameter"),
    ("sglang.srt.layers.parameter", "BlockQuantScaleParameter"),
)
_DEFAULT_WEIGHT_LOADERS = (default_weight_loader, srt_default_weight_loader)
_MISSING = object()
_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = dict(safetensors_torch._TYPES)


def _is_loaded_cls_instance(obj: Any, mod_name: str, cls_name: str) -> bool:
    if obj is None:
        return False
    mod = sys.modules.get(mod_name)
    if mod is None:
        return False
    cls = mod.__dict__.get(cls_name)
    return isinstance(cls, type) and isinstance(obj, cls)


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


def _has_component_weight_artifacts(sub_dir: Path) -> bool:
    if not sub_dir.is_dir():
        return False
    return any(sub_dir.glob("*.safetensors")) or any(
        sub_dir.glob("*.safetensors.index.json")
    )


def _iter_validated_safetensors_weights(safetensors_files: list[str]):
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    return FALLBACK_READER().iter_weights(
        safetensors_files,
        device="cpu",
        to_cpu=True,
        key_filter=None,
        clone_tensors=True,
        show_progress=enable_tqdm,
    )


def _validate_weight_files(
    local_model_path: str,
    modules_to_update: list[tuple[str, torch.nn.Module]],
    *,
    is_single_module_pipeline: bool,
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
        if _has_component_weight_artifacts(weights_dir):
            if _list_safetensors_files(str(weights_dir)):
                weights_map[module_name] = str(weights_dir)
            else:
                missing.append(module_name)
        elif is_single_module_pipeline and _list_safetensors_files(local_model_path):
            weights_map[module_name] = local_model_path
        else:
            missing.append(module_name)
    return weights_map, missing


class _WeightSpec:
    __slots__ = ("shape", "dtype", "layout", "_scalar_loader")

    def __init__(
        self,
        shape: torch.Size,
        dtype: torch.dtype,
        scalar_loader: Any = None,
        layout: torch.layout = torch.strided,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.layout = layout
        self._scalar_loader = scalar_loader

    def load_scalar(self) -> torch.Tensor | None:
        if self._scalar_loader is None:
            return None
        return self._scalar_loader()


def _get_persistent_buffers(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    persistent: dict[str, torch.Tensor] = {}
    for prefix, submod in module.named_modules():
        non_persistent = submod._non_persistent_buffers_set
        for buf_name, buf in submod._buffers.items():
            if buf is None or buf_name in non_persistent:
                continue
            full_name = f"{prefix}.{buf_name}" if prefix else buf_name
            persistent[full_name] = buf
    return persistent


def _get_offloaded_tensor_info(
    offload_managers: list[Any], name: str
) -> dict[str, Any] | None:
    for manager in offload_managers:
        layer_idx = manager._match_layer_idx(name)
        if layer_idx is None:
            continue
        if manager._synchronous_mps:
            cpu_tensor = manager._mps_cpu_weights.get(layer_idx, {}).get(name)
            if cpu_tensor is not None:
                return {
                    "shape": torch.Size(cpu_tensor.shape),
                    "dtype": cpu_tensor.dtype,
                    "stride": cpu_tensor.stride(),
                    "preserve_strides": not cpu_tensor.is_contiguous(),
                    "synchronous_mps": True,
                }
        else:
            meta_layer = manager._weight_metadata.get(layer_idx)
            if meta_layer is not None and name in meta_layer:
                meta = meta_layer[name]
                return {
                    "shape": torch.Size(meta["shape"]),
                    "dtype": meta["dtype"],
                    "stride": meta.get("stride"),
                    "preserve_strides": bool(meta.get("preserve_strides", False)),
                    "synchronous_mps": False,
                }
    return None


def _resolve_owning_submodule(
    module: torch.nn.Module | None, param_name: str
) -> tuple[torch.nn.Module | None, str, str]:
    parent_path, _, attr_name = param_name.rpartition(".")
    if module is None:
        return None, parent_path, attr_name
    if not parent_path:
        return module, "", attr_name
    try:
        return module.get_submodule(parent_path), parent_path, attr_name
    except AttributeError:
        return None, parent_path, attr_name


def _get_finalized_modelopt_fp8_method(
    submod: torch.nn.Module | None,
    parent_path: str = "",
    offload_managers: list[Any] | tuple[Any, ...] = (),
):
    if not (
        isinstance(submod, LinearBase)
        or _is_loaded_cls_instance(submod, *_SRT_LINEAR_BASE_SPEC)
    ):
        return None
    qm = submod.quant_method
    if _is_loaded_cls_instance(qm, *_STEP_MIXED_FP8_SPEC):
        qm = qm.base_method
    if not isinstance(qm, _MODELOPT_FP8_LINEAR_METHODS):
        return None
    in_part = submod.__dict__.get("input_size_per_partition")
    out_part = submod.__dict__.get("output_size_per_partition")
    if in_part is None or out_part is None:
        return None
    weight = submod._parameters.get("weight", submod.__dict__.get("weight"))
    if (
        isinstance(weight, torch.Tensor)
        and getattr(weight, "weight_loader", None) is None
    ):
        return qm
    weight_key = f"{parent_path}.weight" if parent_path else "weight"
    in_scale_key = f"{parent_path}.input_scale" if parent_path else "input_scale"
    w_off = (
        _get_offloaded_tensor_info(list(offload_managers), weight_key)
        if offload_managers
        else None
    )
    is_off = (
        _get_offloaded_tensor_info(list(offload_managers), in_scale_key)
        if offload_managers
        else None
    )
    eff_w_shape = (
        w_off["shape"]
        if w_off is not None
        else (weight.shape if isinstance(weight, torch.Tensor) else None)
    )
    eff_w_stride = (
        w_off["stride"]
        if w_off is not None
        else (weight.stride() if isinstance(weight, torch.Tensor) else None)
    )
    eff_preserve = bool(w_off["preserve_strides"]) if w_off is not None else False
    if eff_w_shape is not None and tuple(eff_w_shape) == (in_part, out_part):
        if (
            in_part != out_part
            or eff_preserve
            or (in_part > 1 and eff_w_stride is not None and eff_w_stride[0] == 1)
        ):
            return qm
    input_scale = submod._parameters.get(
        "input_scale",
        submod._buffers.get("input_scale", submod.__dict__.get("input_scale")),
    )
    eff_is_shape = (
        is_off["shape"]
        if is_off is not None
        else (input_scale.shape if isinstance(input_scale, torch.Tensor) else None)
    )
    if eff_is_shape is not None and len(eff_is_shape) == 0:
        return qm
    return None


def _is_pi05_fp8_projection(
    module: torch.nn.Module | None,
    submod: torch.nn.Module | None,
    parent_path: str,
) -> bool:
    if _is_loaded_cls_instance(submod, *_PI05_FP8_LINEAR_SPEC) or (
        submod is not None and type(submod).__name__ == "Pi05Fp8Linear"
    ):
        return True
    if module is None:
        return False
    fp8_names = module.__dict__.get("_fp8_projection_names")
    if not fp8_names:
        return False
    return parent_path.removeprefix("core_model.") in fp8_names


def _convert_finalized_fp8_tensor(
    *,
    submod: torch.nn.Module,
    qm: Any,
    attr_name: str,
    target_dtype: torch.dtype,
    target_shape: torch.Size,
    target_device: torch.device,
    loaded_weight: torch.Tensor,
) -> torch.Tensor:
    use_fnuz = bool(is_fp8_fnuz()) and (
        target_dtype == torch.float8_e4m3fnuz
        or isinstance(qm, HfModelOptFp8LinearMethod)
    )
    if attr_name == "weight":
        weight = loaded_weight.to(device=target_device)
        if use_fnuz:
            weight, _, _ = normalize_e4m3fn_to_e4m3fnuz(
                weight=weight.clone(),
                weight_scale=torch.ones((), device=target_device, dtype=torch.float32),
            )
        return weight.to(device=target_device, dtype=target_dtype).contiguous().t()
    scalar_scale = loaded_weight.to(device=target_device, dtype=torch.float32).reshape(
        ()
    )
    if use_fnuz:
        scalar_scale = scalar_scale * 2.0
    if (
        attr_name == "weight_scale"
        and qm.cutlass_fp8_supported
        and len(target_shape) > 0
    ):
        return (
            convert_to_channelwise(scalar_scale, submod.logical_widths)
            .to(device=target_device, dtype=target_dtype)
            .reshape(target_shape)
        )
    return scalar_scale.to(device=target_device, dtype=target_dtype).reshape(
        target_shape
    )


def _validate_finalized_fp8_param(
    *,
    module: torch.nn.Module | None,
    submod: torch.nn.Module,
    qm: Any,
    parent_path: str,
    attr_name: str,
    full_label: str,
    loaded_shape: torch.Size,
    loaded_dtype: torch.dtype,
    shard_id: Any,
    target_dtype: torch.dtype,
    target_shape: torch.Size,
    scalar_loader: Any = None,
) -> None:
    is_pi05 = _is_pi05_fp8_projection(module, submod, parent_path)
    if shard_id is not None:
        if is_pi05:
            raise ValueError("Pi0.5 FP8 requires fused E4M3 checkpoint weights")
        raise ValueError(
            f"Finalized ModelOpt FP8 layer {full_label} requires fused checkpoint weights"
        )
    if attr_name == "weight":
        if loaded_dtype != torch.float8_e4m3fn:
            if is_pi05:
                raise ValueError("Pi0.5 FP8 requires fused E4M3 checkpoint weights")
            raise ValueError(
                f"Finalized ModelOpt FP8 weight {full_label} requires float8_e4m3fn, "
                f"got {loaded_dtype}"
            )
        expected_shape = torch.Size(
            (submod.output_size_per_partition, submod.input_size_per_partition)
        )
        if tuple(loaded_shape) != tuple(expected_shape):
            raise ValueError(
                f"Shape mismatch for {full_label}: "
                f"model={expected_shape}, loaded={torch.Size(loaded_shape)}"
            )
        return
    if attr_name in ("weight_scale", "input_scale"):
        if torch.Size(loaded_shape).numel() != 1 or not loaded_dtype.is_floating_point:
            raise ValueError(
                f"Invalid per-tensor FP8 {attr_name} for {full_label}: "
                f"shape={torch.Size(loaded_shape)}, dtype={loaded_dtype}"
            )
        if scalar_loader is not None:
            scale_tensor = scalar_loader()
            if (
                scale_tensor is None
                or scale_tensor.numel() != 1
                or not bool(
                    (torch.isfinite(scale_tensor) & (scale_tensor > 0)).all().item()
                )
            ):
                raise ValueError(f"Invalid per-tensor FP8 {attr_name} for {full_label}")
            converted = _convert_finalized_fp8_tensor(
                submod=submod,
                qm=qm,
                attr_name=attr_name,
                target_dtype=target_dtype,
                target_shape=target_shape,
                target_device=torch.device("cpu"),
                loaded_weight=scale_tensor.detach().cpu(),
            )
            if converted.numel() == 0 or not bool(
                (torch.isfinite(converted) & (converted > 0)).all().item()
            ):
                raise ValueError(
                    f"Invalid per-tensor FP8 {attr_name} for {full_label}: "
                    f"out of range for {target_dtype}"
                )


def _apply_finalized_fp8_param(
    submod: torch.nn.Module,
    qm: Any,
    attr_name: str,
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
) -> None:
    converted = _convert_finalized_fp8_tensor(
        submod=submod,
        qm=qm,
        attr_name=attr_name,
        target_dtype=param.dtype,
        target_shape=param.shape,
        target_device=param.device,
        loaded_weight=loaded_weight,
    )
    if attr_name == "weight" and param.data.stride(0) != 1 and param.shape[0] > 1:
        param.data = converted
    else:
        param.data.copy_(converted)


def _param_output_dim(param: torch.Tensor) -> int | None:
    if isinstance(param, _ColumnvLLMParameter) or _is_loaded_cls_instance(
        param, *_SRT_COLUMN_PARAM_SPEC
    ):
        return param.output_dim
    return param.__dict__.get("output_dim")


def _param_input_dim(param: torch.Tensor) -> int | None:
    if isinstance(param, RowvLLMParameter) or _is_loaded_cls_instance(
        param, *_SRT_ROW_PARAM_SPEC
    ):
        return param.input_dim
    return param.__dict__.get("input_dim")


def _is_packed_param(param: torch.Tensor) -> bool:
    return isinstance(param, _PACKED_MM_PARAMETER_TYPES) or any(
        _is_loaded_cls_instance(param, m, c) for m, c in _SRT_PACKED_PARAM_SPECS
    )


def _is_scale_param(param: torch.Tensor) -> bool:
    return isinstance(param, _SCALE_MM_PARAMETER_TYPES) or any(
        _is_loaded_cls_instance(param, m, c) for m, c in _SRT_SCALE_PARAM_SPECS
    )


def _param_packed_dim_and_factor(
    param: torch.Tensor,
) -> tuple[int | None, Any]:
    if _is_packed_param(param):
        return param.packed_dim, param.packed_factor
    p_dict = param.__dict__
    return p_dict.get("packed_dim"), (
        p_dict.get("packed_factor") or p_dict.get("pack_factor", 1)
    )


def _adjust_packed_dim(param: torch.Tensor, size: int, dim: int) -> int:
    if _is_packed_param(param) and param.packed_dim == dim:
        return round(size // param.packed_factor)
    return size


def _validate_param_update(
    *,
    module: torch.nn.Module,
    model_params: dict[str, torch.nn.Parameter],
    persistent_buffers: dict[str, torch.Tensor],
    offload_managers: list[Any],
    snapshot: dict[str, torch.Tensor] | None,
    name: str,
    loaded_shape: torch.Size,
    loaded_dtype: torch.dtype,
    shard_id: Any,
    loaded_layout: torch.layout = torch.strided,
    scalar_loader: Any = None,
    module_name: str | None = None,
) -> None:
    module_prefix = f"{module_name}." if module_name else ""
    full_label = f"{module_prefix}{name}"
    if loaded_layout != torch.strided:
        raise ValueError(f"Unsupported tensor layout {loaded_layout} for {full_label}")
    off_info = (
        _get_offloaded_tensor_info(offload_managers, name) if offload_managers else None
    )

    if name not in model_params:
        buf = persistent_buffers[name]
        if offload_managers:
            if shard_id is not None:
                raise NotImplementedError(
                    "Fused-parameter weight updates are not supported for "
                    "layerwise-offloaded modules."
                )
            if off_info is not None:
                if tuple(off_info["shape"]) != tuple(loaded_shape):
                    raise ValueError(
                        f"Shape mismatch for {name}: "
                        f"expected={tuple(off_info['shape'])}, "
                        f"loaded={tuple(loaded_shape)}"
                    )
                if (
                    not off_info["synchronous_mps"]
                    and loaded_dtype != off_info["dtype"]
                ):
                    raise ValueError(
                        f"Dtype mismatch for {name}: "
                        f"buffer={off_info['dtype']}, incoming={loaded_dtype}. "
                        "Casting would silently corrupt offloaded weights."
                    )
                return
        if shard_id is not None:
            raise ValueError(
                f"Unexpected shard_id={shard_id!r} for buffer {full_label}"
            )
        ref_buf = snapshot[name] if snapshot is not None and name in snapshot else buf
        dtensor_buf = buf if isinstance(buf, DTensor) else None
        expected_buf_shape = (
            dtensor_buf.shape if dtensor_buf is not None else ref_buf.shape
        )
        if tuple(expected_buf_shape) != tuple(loaded_shape):
            raise ValueError(
                f"Shape mismatch for {full_label}: "
                f"model={expected_buf_shape}, loaded={torch.Size(loaded_shape)}"
            )
        return

    param = model_params[name]
    submod, parent_path, attr_name = _resolve_owning_submodule(module, name)
    target_shape = off_info["shape"] if off_info is not None else param.shape
    target_dtype = off_info["dtype"] if off_info is not None else param.dtype
    qm = _get_finalized_modelopt_fp8_method(submod, parent_path, offload_managers)
    if qm is not None and attr_name in ("weight", "weight_scale", "input_scale"):
        assert submod is not None
        _validate_finalized_fp8_param(
            module=module,
            submod=submod,
            qm=qm,
            parent_path=parent_path,
            attr_name=attr_name,
            full_label=full_label,
            loaded_shape=loaded_shape,
            loaded_dtype=loaded_dtype,
            shard_id=shard_id,
            target_dtype=target_dtype,
            target_shape=target_shape,
            scalar_loader=scalar_loader,
        )
        return
    elif _is_pi05_fp8_projection(module, submod, parent_path) and attr_name in (
        "weight",
        "weight_scale",
        "input_scale",
    ):
        if shard_id is not None or (
            attr_name == "weight" and loaded_dtype != torch.float8_e4m3fn
        ):
            raise ValueError("Pi0.5 FP8 requires fused E4M3 checkpoint weights")

    if offload_managers:
        if shard_id is not None:
            raise NotImplementedError(
                "Fused-parameter weight updates are not supported for "
                "layerwise-offloaded modules."
            )
        if off_info is not None:
            if tuple(off_info["shape"]) != tuple(loaded_shape):
                raise ValueError(
                    f"Shape mismatch for {name}: "
                    f"expected={tuple(off_info['shape'])}, "
                    f"loaded={tuple(loaded_shape)}"
                )
            if not off_info["synchronous_mps"] and loaded_dtype != off_info["dtype"]:
                raise ValueError(
                    f"Dtype mismatch for {name}: "
                    f"buffer={off_info['dtype']}, incoming={loaded_dtype}. "
                    "Casting would silently corrupt offloaded weights."
                )
            return

    ref_tensor = snapshot[name] if snapshot is not None and name in snapshot else param
    weight_loader = getattr(param, "weight_loader", None)
    if callable(weight_loader) and weight_loader not in _DEFAULT_WEIGHT_LOADERS:
        if isinstance(submod, _VOCAB_PARALLEL_EMBEDDING_TYPES):
            if shard_id is not None:
                raise ValueError(f"Unexpected shard_id={shard_id!r} for {full_label}")
            if param.__dict__.get("is_gguf_weight_type"):
                return
            out_dim = _param_output_dim(param)
            packed_dim, packed_factor = _param_packed_dim_and_factor(param)
            if out_dim is None:
                norm_shape = (
                    (1,)
                    if len(loaded_shape) == 0 and ref_tensor.shape == (1,)
                    else tuple(loaded_shape)
                )
                if norm_shape != tuple(ref_tensor.shape):
                    raise ValueError(
                        f"Shape mismatch for {full_label}: "
                        f"model={ref_tensor.shape}, loaded={torch.Size(loaded_shape)}"
                    )
                return
            expected = list(ref_tensor.shape)
            if len(loaded_shape) != len(expected):
                raise ValueError(
                    f"Shape mismatch for {full_label}: "
                    f"model={torch.Size(expected)}, loaded={torch.Size(loaded_shape)}"
                )
            if packed_dim is not None and packed_dim == out_dim:
                expected[out_dim] = submod.org_vocab_size // packed_factor
            else:
                presharded = (
                    bool(submod.use_presharded_weights)
                    if isinstance(submod, SrtVocabParallelEmbedding)
                    else False
                )
                expected[out_dim] = submod.org_vocab_size // (
                    submod.tp_size if presharded else 1
                )
            if tuple(loaded_shape) != tuple(expected):
                raise ValueError(
                    f"Shape mismatch for {full_label}: "
                    f"model={torch.Size(expected)}, loaded={torch.Size(loaded_shape)}"
                )
            return
        if not isinstance(submod, ParallelLinear):
            return
        out_dim = _param_output_dim(param)
        is_sharded = bool(param.__dict__.get("is_sharded_weight", False))
        is_scale = _is_scale_param(param)
        expected = list(ref_tensor.shape)
        if isinstance(submod, QKVParallelLinear):
            if shard_id is not None and shard_id not in ("q", "k", "v"):
                raise ValueError(f"Invalid QKV shard id for {full_label}: {shard_id!r}")
            if out_dim is not None and not is_scale:
                if shard_id is None:
                    raw = (
                        submod.total_num_heads + 2 * submod.total_num_kv_heads
                    ) * submod.head_size
                else:
                    h = submod.num_heads if is_sharded else submod.total_num_heads
                    kvh = (
                        submod.num_kv_heads if is_sharded else submod.total_num_kv_heads
                    )
                    raw = (h if shard_id == "q" else kvh) * submod.head_size
                expected[out_dim] = _adjust_packed_dim(param, raw, out_dim)
                if tuple(loaded_shape) != tuple(expected):
                    raise ValueError(
                        f"Shape mismatch for {full_label}: "
                        f"model={torch.Size(expected)}, loaded={torch.Size(loaded_shape)}"
                    )
        elif isinstance(submod, MergedColumnParallelLinear):
            if shard_id is not None and (
                not isinstance(shard_id, int)
                or not (0 <= shard_id < len(submod.output_sizes))
            ):
                raise ValueError(
                    f"Invalid merged shard id for {full_label}: {shard_id!r}"
                )
            if out_dim is not None and not is_scale:
                if shard_id is None:
                    raw = sum(submod.output_sizes)
                else:
                    raw = submod.output_sizes[shard_id] // (
                        submod.tp_size if is_sharded else 1
                    )
                expected[out_dim] = _adjust_packed_dim(param, raw, out_dim)
                if tuple(loaded_shape) != tuple(expected):
                    raise ValueError(
                        f"Shape mismatch for {full_label}: "
                        f"model={torch.Size(expected)}, loaded={torch.Size(loaded_shape)}"
                    )
        elif isinstance(submod, MergedReplicatedLinear):
            if shard_id is None:
                norm_shape = (1,) if len(loaded_shape) == 0 else tuple(loaded_shape)
                if norm_shape != tuple(expected):
                    raise ValueError(
                        f"Shape mismatch for {full_label}: "
                        f"model={ref_tensor.shape}, loaded={torch.Size(loaded_shape)}"
                    )
            else:
                idx = (
                    {"q": 0, "k": 1, "v": 2}.get(shard_id, shard_id)
                    if isinstance(shard_id, str)
                    else shard_id
                )
                if not isinstance(idx, int) or not (
                    0 <= idx < len(submod.output_sizes)
                ):
                    raise ValueError(
                        f"Invalid merged shard id for {full_label}: {shard_id!r}"
                    )
                if out_dim is not None:
                    expected[out_dim] = submod.output_sizes[idx]
                    if tuple(loaded_shape) != tuple(expected):
                        raise ValueError(
                            f"Shape mismatch for {full_label}: "
                            f"model={torch.Size(expected)}, loaded={torch.Size(loaded_shape)}"
                        )
        elif isinstance(
            submod, (ColumnParallelLinear, RowParallelLinear, ReplicatedLinear)
        ):
            if shard_id is not None:
                raise ValueError(f"Unexpected shard_id={shard_id!r} for {full_label}")
            norm_shape = (1,) if len(loaded_shape) == 0 else tuple(loaded_shape)
            if (
                isinstance(submod, ColumnParallelLinear)
                and out_dim is not None
                and not is_sharded
            ):
                expected[out_dim] *= submod.tp_size
            elif isinstance(submod, RowParallelLinear):
                in_dim = _param_input_dim(param)
                if in_dim is not None and not is_sharded:
                    if submod.input_sizes is not None and submod.tp_size > 1:
                        factor = max(
                            sum(submod.input_sizes)
                            // (expected[in_dim] * submod.tp_size),
                            1,
                        )
                        expected[in_dim] = sum(submod.input_sizes) // factor
                    else:
                        expected[in_dim] *= submod.tp_size
            if norm_shape != tuple(expected):
                raise ValueError(
                    f"Shape mismatch for {full_label}: "
                    f"model={torch.Size(expected)}, loaded={torch.Size(loaded_shape)}"
                )
        return

    if shard_id is not None:
        raise ValueError(f"Unexpected shard_id={shard_id!r} for {full_label}")
    dtensor_param = param if isinstance(param, DTensor) else None
    if dtensor_param is None and isinstance(param.data, DTensor):
        dtensor_param = param.data
    expected_shape = (
        dtensor_param.shape if dtensor_param is not None else ref_tensor.shape
    )
    if (
        weight_loader in _DEFAULT_WEIGHT_LOADERS
        and expected_shape.numel() == 1
        and torch.Size(loaded_shape).numel() == 1
    ):
        return
    if tuple(expected_shape) != tuple(loaded_shape):
        raise ValueError(
            f"Shape mismatch for {full_label}: "
            f"model={expected_shape}, loaded={torch.Size(loaded_shape)}"
        )


def _preflight_spec_entries(
    module: torch.nn.Module,
    spec_iter,
    *,
    module_name: str | None = None,
    require_nonempty_match: bool = False,
) -> bool:
    model_params = dict(module.named_parameters())
    persistent_buffers = _get_persistent_buffers(module)
    offload_managers = (
        [m for m in module.layerwise_offload_managers if m.enabled]
        if is_layerwise_offloaded_module(module)
        else []
    )
    snapshot = weight_snapshot(module)
    stats = {"seen_loadable": 0}
    covered_params: dict[str, set[Any] | None] = {}
    covered_buffers: set[str] = set()
    matched_targets = 0

    for name, spec, shard_id in _iter_module_weight_updates(
        module, spec_iter, model_params, stats, persistent_buffers
    ):
        _validate_param_update(
            module=module,
            model_params=model_params,
            persistent_buffers=persistent_buffers,
            offload_managers=offload_managers,
            snapshot=snapshot,
            name=name,
            loaded_shape=spec.shape,
            loaded_dtype=spec.dtype,
            loaded_layout=spec.layout,
            shard_id=shard_id,
            scalar_loader=spec.load_scalar,
            module_name=module_name,
        )
        matched_targets += 1
        if name in model_params:
            if shard_id is None:
                covered_params[name] = None
            elif name not in covered_params or covered_params[name] is not None:
                shard_set = covered_params.setdefault(name, set())
                assert shard_set is not None
                shard_set.add(shard_id)
        else:
            covered_buffers.add(name)

    has_module_state = bool(model_params or persistent_buffers or offload_managers)
    is_idle_role = module.__dict__.get("runtime_role") == "idle"
    if (stats["seen_loadable"] > 0 and matched_targets == 0) or (
        require_nonempty_match
        and has_module_state
        and not is_idle_role
        and matched_targets == 0
    ):
        raise ValueError(f"No matching parameters found for {type(module).__name__}")

    for pname in model_params:
        if pname not in covered_params:
            return False
        shards = covered_params[pname]
        if shards is not None:
            submod, _, _ = _resolve_owning_submodule(module, pname)
            if isinstance(submod, QKVParallelLinear):
                if len(shards) < 3:
                    return False
            elif isinstance(
                submod, (MergedColumnParallelLinear, MergedReplicatedLinear)
            ) and len(shards) < len(submod.output_sizes):
                return False

    if not set(persistent_buffers).issubset(covered_buffers):
        return False

    return True


def _read_scalar_from_safetensors(st_file: str, key: str) -> torch.Tensor:
    with safe_open(st_file, framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def _preflight_disk_module(
    module: torch.nn.Module,
    weights_dir: str,
    *,
    safetensors_files: list[str] | None = None,
) -> tuple[bool, list[str], tuple[tuple[str, int, int, int, int, str], ...]]:
    if safetensors_files is None:
        safetensors_files = _list_safetensors_files(weights_dir)
    if not safetensors_files:
        raise FileNotFoundError(f"No safetensors files found in {weights_dir}")

    unreadable_files: list[str] = []
    key_to_file: dict[str, str] = {}
    duplicate_files_by_key: dict[str, set[str]] = defaultdict(set)
    header_manifest: list[tuple[str, _WeightSpec]] = []
    for st_file in safetensors_files:
        try:
            with safe_open(st_file, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    prev = key_to_file.get(key)
                    if prev is None:
                        key_to_file[key] = st_file
                    elif prev != st_file:
                        duplicate_files_by_key[key].update((prev, st_file))
                    slice_obj = handle.get_slice(key)
                    dtype_str = slice_obj.get_dtype()
                    dtype = _SAFETENSORS_DTYPE_MAP.get(dtype_str)
                    if dtype is None:
                        raise ValueError(
                            f"Unsupported safetensors dtype {dtype_str!r} for {key!r}"
                        )
                    shape = torch.Size(slice_obj.get_shape())
                    header_manifest.append(
                        (
                            key,
                            _WeightSpec(
                                shape=shape,
                                dtype=dtype,
                                scalar_loader=(
                                    (
                                        lambda p=st_file, k=key: (
                                            _read_scalar_from_safetensors(p, k)
                                        )
                                    )
                                    if shape.numel() == 1
                                    else None
                                ),
                            ),
                        )
                    )
        except ValueError as e:
            if "Unsupported safetensors dtype" in str(e):
                raise
            logger.error(
                "Failed to read safetensors file: %s - %s: %s",
                st_file,
                type(e).__name__,
                str(e),
            )
            unreadable_files.append(st_file)
        except Exception as e:
            logger.error(
                "Failed to read safetensors file: %s - %s: %s",
                st_file,
                type(e).__name__,
                str(e),
            )
            unreadable_files.append(st_file)

    if unreadable_files:
        raise RuntimeError(
            f"Cannot read {len(unreadable_files)} safetensors file(s): "
            f"{[os.path.basename(f) for f in unreadable_files]}. "
            "Files were not modified. Check permissions and checkpoint integrity."
        )
    _raise_if_duplicate_safetensors_keys(duplicate_files_by_key)
    shard_fingerprints = _compute_shard_fingerprints(safetensors_files)
    is_complete = _preflight_spec_entries(
        module, header_manifest, require_nonempty_match=True
    )
    return is_complete, safetensors_files, shard_fingerprints


def _preflight_tensor_module(
    module: torch.nn.Module,
    weights_list: list[tuple[str, torch.Tensor]],
) -> None:
    def _iter_tensor_specs():
        for key, tensor in weights_list:
            yield (
                key,
                _WeightSpec(
                    shape=tensor.shape,
                    dtype=tensor.dtype,
                    layout=tensor.layout,
                    scalar_loader=lambda t=tensor: t,
                ),
            )

    _preflight_spec_entries(module, _iter_tensor_specs())


def _load_weights_into_module(
    module: torch.nn.Module,
    weights_iter,
    *,
    mutation_tracker: dict[str, bool] | None = None,
) -> int:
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
    with torch.inference_mode():
        model_params = dict(module.named_parameters())
        persistent_buffers = _get_persistent_buffers(module)
        stats = {"seen_loadable": 0}
        updates = _iter_module_weight_updates(
            module, weights_iter, model_params, stats, persistent_buffers
        )
        first_entry = next(updates, _MISSING)
        if first_entry is _MISSING:
            if stats["seen_loadable"] > 0:
                raise ValueError(
                    f"No matching parameters found for {type(module).__name__}"
                )
            return 0

        if restore_weight_snapshot(module) and mutation_tracker is not None:
            mutation_tracker["mutated"] = True
        chained_updates = itertools.chain([first_entry], updates)

        offload_managers: list = []
        if is_layerwise_offloaded_module(module):
            offload_managers = [
                m for m in module.layerwise_offload_managers if m.enabled
            ]

        applied_count = 0
        if offload_managers:
            entries = list(chained_updates)
            if any(shard_id is not None for _, _, shard_id in entries):
                raise NotImplementedError(
                    "Fused-parameter weight updates are not supported for "
                    "layerwise-offloaded modules."
                )
            offload_weight_dict: dict[str, torch.Tensor] = {}
            raw_weight_dict: dict[str, torch.Tensor] = {}
            for n, w, _ in entries:
                raw_weight_dict[n] = w
                off_info = _get_offloaded_tensor_info(offload_managers, n)
                if off_info is None:
                    continue
                submod, parent_path, attr_name = _resolve_owning_submodule(module, n)
                qm = _get_finalized_modelopt_fp8_method(
                    submod, parent_path, offload_managers
                )
                if qm is not None and attr_name in (
                    "weight",
                    "weight_scale",
                    "input_scale",
                ):
                    assert submod is not None
                    _validate_finalized_fp8_param(
                        module=module,
                        submod=submod,
                        qm=qm,
                        parent_path=parent_path,
                        attr_name=attr_name,
                        full_label=n,
                        loaded_shape=w.shape,
                        loaded_dtype=w.dtype,
                        shard_id=None,
                        target_dtype=off_info["dtype"],
                        target_shape=off_info["shape"],
                        scalar_loader=lambda tensor=w: tensor,
                    )
                    offload_weight_dict[n] = _convert_finalized_fp8_tensor(
                        submod=submod,
                        qm=qm,
                        attr_name=attr_name,
                        target_dtype=off_info["dtype"],
                        target_shape=off_info["shape"],
                        target_device=torch.device("cpu"),
                        loaded_weight=w,
                    )
                else:
                    offload_weight_dict[n] = w

            offloaded_names: set[str] = set()
            if offload_weight_dict and mutation_tracker is not None:
                mutation_tracker["mutated"] = True
            for manager in offload_managers:
                updated = manager.update_cpu_weights(offload_weight_dict)
                if updated is not None:
                    offloaded_names.update(updated)
            applied_count += len(offloaded_names)
            remaining = (
                (n, w) for n, w in raw_weight_dict.items() if n not in offloaded_names
            )
            applied_count += load_weights_into_model(
                remaining,
                model_params,
                module=module,
                persistent_buffers=persistent_buffers,
                mutation_tracker=mutation_tracker,
            )
        else:
            applied_count += load_weights_into_model(
                chained_updates,
                model_params,
                module=module,
                persistent_buffers=persistent_buffers,
                mutation_tracker=mutation_tracker,
            )

        if stats["seen_loadable"] > 0 and applied_count == 0:
            raise ValueError(
                f"No matching parameters found for {type(module).__name__}"
            )
        return applied_count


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


def _is_intentionally_skipped_core_key(module: torch.nn.Module, name: str) -> bool:
    if not _is_loaded_cls_instance(module, *_PI05_POLICY_SPEC):
        try:
            cand_fn = module._candidate_weight_keys
        except AttributeError:
            cand_fn = None
        if callable(cand_fn) and not cand_fn(name):
            return True
        if "runtime_role" in module.__dict__ and "config" in module.__dict__:
            try:
                read_fn = module._should_read_source_key
            except AttributeError:
                read_fn = None
            if callable(read_fn) and not read_fn(name):
                try:
                    comp_fn = module._component_for_source_key
                except AttributeError:
                    return True
                return module.runtime_role == "idle" or comp_fn(name) is not None
        return False
    if not module._candidate_weight_keys(name):
        return True
    if (
        "runtime_role" in module.__dict__
        and "config" in module.__dict__
        and not module._should_read_source_key(name)
    ):
        return (
            module.runtime_role == "idle"
            or module._component_for_source_key(name) is not None
        )
    return False


def _get_tied_param_aliases(
    module: torch.nn.Module,
    model_params: dict[str, torch.nn.Parameter],
) -> dict[str, str]:
    canonical_by_id = {id(param): name for name, param in model_params.items()}
    aliases: dict[str, str] = {}
    for name, param in module.named_parameters(remove_duplicate=False):
        if name in model_params:
            continue
        canonical = canonical_by_id.get(id(param))
        if canonical is not None:
            aliases[name] = canonical
    return aliases


def _iter_module_weight_updates(
    module: torch.nn.Module,
    weights_iter,
    model_params: dict,
    stats: dict[str, int],
    persistent_buffers: dict[str, torch.Tensor] | None = None,
):
    if persistent_buffers is None:
        persistent_buffers = _get_persistent_buffers(module)
    tied_aliases = _get_tied_param_aliases(module, model_params)
    map_name = _build_module_weight_name_mapper(module)
    module_name = type(module).__name__
    core_candidate = module._modules.get(
        "core_model", module.__dict__.get("core_model")
    )
    if isinstance(core_candidate, torch.nn.Module):
        if _is_loaded_cls_instance(module, *_PI05_POLICY_SPEC):
            has_core_resolver = True
        else:
            try:
                has_core_resolver = callable(module._resolve_target_weight)
            except AttributeError:
                has_core_resolver = False
    else:
        has_core_resolver = False
    core_state: dict[str, torch.Tensor] | None = None
    core_params: dict[str, torch.nn.Parameter] | None = None

    for name, loaded_weight in weights_iter:
        if name in model_params or name in persistent_buffers:
            stats["seen_loadable"] += 1
            yield name, loaded_weight, None
            continue
        if name in tied_aliases:
            stats["seen_loadable"] += 1
            yield tied_aliases[name], loaded_weight, None
            continue

        mapped_name, merge_index = (
            map_name(name) if map_name is not None else (name, None)
        )
        resolved_mapped = tied_aliases.get(mapped_name, mapped_name)
        if resolved_mapped in model_params or resolved_mapped in persistent_buffers:
            stats["seen_loadable"] += 1
            yield resolved_mapped, loaded_weight, merge_index
            continue

        if has_core_resolver:
            if _is_intentionally_skipped_core_key(module, name):
                continue
            if core_state is None:
                core_state = module.core_model.state_dict()
                core_params = dict(module.core_model.named_parameters())
            assert core_params is not None
            stats["seen_loadable"] += 1
            resolved = module._resolve_target_weight(name, core_state, core_params)
            if resolved is not None:
                target_key, shard_id = resolved
                full_key = f"core_model.{target_key}"
                full_key = tied_aliases.get(full_key, full_key)
                if full_key in model_params or full_key in persistent_buffers:
                    yield full_key, loaded_weight, shard_id
                    continue
        else:
            stats["seen_loadable"] += 1

        if isinstance(loaded_weight, torch.Tensor):
            logger.warning(
                "Skipping weight update for %s: parameter %r not found after mapping to %r",
                module_name,
                name,
                mapped_name,
            )


def load_weights_into_model(
    weights_iter,
    model_params: dict,
    module_name: str | None = None,
    *,
    module: torch.nn.Module | None = None,
    persistent_buffers: dict[str, torch.Tensor] | None = None,
    mutation_tracker: dict[str, bool] | None = None,
) -> int:
    """Copy weights into model_params in-place."""
    if persistent_buffers is None:
        persistent_buffers = (
            _get_persistent_buffers(module) if module is not None else {}
        )
    applied = 0
    for entry in weights_iter:
        name, loaded_weight, *rest = entry
        shard_id = rest[0] if rest else None
        module_prefix = f"{module_name}." if module_name else ""
        full_label = f"{module_prefix}{name}"
        if name not in model_params:
            if name in persistent_buffers:
                buf = persistent_buffers[name]
                if shard_id is not None:
                    raise ValueError(
                        f"Unexpected shard_id={shard_id!r} for buffer {full_label}"
                    )
                if isinstance(buf, DTensor):
                    distributed_buf = distribute_tensor(
                        loaded_weight.to(buf.dtype),
                        buf.device_mesh,
                        buf.placements,
                    )
                    buf._local_tensor.copy_(distributed_buf._local_tensor)
                else:
                    if buf.shape != loaded_weight.shape:
                        raise ValueError(
                            f"Shape mismatch for {full_label}: "
                            f"model={buf.shape}, loaded={loaded_weight.shape}"
                        )
                    buf.copy_(loaded_weight.to(device=buf.device, dtype=buf.dtype))
                applied += 1
                if mutation_tracker is not None:
                    mutation_tracker["mutated"] = True
                continue
            logger.warning("Skipping weight update: parameter %r not found", name)
            continue
        param = model_params[name]
        submod, parent_path, attr_name = _resolve_owning_submodule(module, name)
        qm = _get_finalized_modelopt_fp8_method(submod, parent_path)
        if qm is not None and attr_name in ("weight", "weight_scale", "input_scale"):
            assert submod is not None
            _validate_finalized_fp8_param(
                module=module,
                submod=submod,
                qm=qm,
                parent_path=parent_path,
                attr_name=attr_name,
                full_label=full_label,
                loaded_shape=loaded_weight.shape,
                loaded_dtype=loaded_weight.dtype,
                shard_id=shard_id,
                target_dtype=param.dtype,
                target_shape=param.shape,
                scalar_loader=lambda w=loaded_weight: w,
            )
            if mutation_tracker is not None:
                mutation_tracker["mutated"] = True
            _apply_finalized_fp8_param(submod, qm, attr_name, param, loaded_weight)
            applied += 1
            continue
        elif _is_pi05_fp8_projection(module, submod, parent_path) and attr_name in (
            "weight",
            "weight_scale",
            "input_scale",
        ):
            if shard_id is not None or (
                attr_name == "weight" and loaded_weight.dtype != torch.float8_e4m3fn
            ):
                raise ValueError("Pi0.5 FP8 requires fused E4M3 checkpoint weights")

        weight_loader = getattr(param, "weight_loader", None)
        if callable(weight_loader):
            if mutation_tracker is not None:
                mutation_tracker["mutated"] = True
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
                    raise ValueError(
                        f"Shape mismatch for {full_label}: "
                        f"model={param.shape}, loaded={loaded_weight.shape}"
                    )
                param.data.copy_(loaded_weight.to(param.dtype))
        applied += 1
        if mutation_tracker is not None:
            mutation_tracker["mutated"] = True
    return applied


def _iter_safetensors_for_comparison(safetensors_files: list[str]):
    for st_file in safetensors_files:
        with safe_open(st_file, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                yield key, handle.get_tensor(key)


def _collect_module_process_groups(
    module: torch.nn.Module,
    model_params: dict[str, torch.nn.Parameter],
    persistent_buffers: dict[str, torch.Tensor],
) -> list[tuple[Any, torch.device]]:
    if not torch.distributed.is_initialized():
        return []
    seen: dict[int, tuple[Any, torch.device]] = {}

    def _record_pg(pg: Any, hint_device: torch.device | None = None) -> None:
        if not isinstance(pg, torch.distributed.ProcessGroup):
            return
        try:
            if torch.distributed.get_world_size(pg) <= 1:
                return
            backend = torch.distributed.get_backend(pg)
        except Exception:
            return
        if backend == "nccl":
            dev = (
                hint_device
                if hint_device is not None and hint_device.type == "cuda"
                else torch.device("cuda", torch.cuda.current_device())
            )
        else:
            dev = torch.device("cpu")
        seen.setdefault(id(pg), (pg, dev))

    for tensor_obj in itertools.chain(
        model_params.values(), persistent_buffers.values()
    ):
        dt = tensor_obj if isinstance(tensor_obj, DTensor) else None
        if dt is None and isinstance(tensor_obj.data, DTensor):
            dt = tensor_obj.data
        if dt is not None:
            for pg in dt.device_mesh.get_all_groups():
                _record_pg(pg, dt.device)

    for submod in module.modules():
        tp_grp = submod.__dict__.get("tp_group")
        if isinstance(tp_grp, torch.distributed.ProcessGroup):
            _record_pg(tp_grp, None)
        elif tp_grp is not None:
            try:
                grp_dict = tp_grp.__dict__
            except AttributeError:
                grp_dict = None
            if isinstance(grp_dict, dict):
                cpu_pg = grp_dict.get("cpu_group")
                if isinstance(cpu_pg, torch.distributed.ProcessGroup):
                    _record_pg(cpu_pg, torch.device("cpu"))
                else:
                    _record_pg(grp_dict.get("device_group"), None)

    return list(seen.values())


def _disk_shards_match_live_module(
    module: torch.nn.Module,
    safetensors_files: list[str],
) -> bool:
    with torch.inference_mode():
        model_params = dict(module.named_parameters())
        persistent_buffers = _get_persistent_buffers(module)
        process_groups = _collect_module_process_groups(
            module, model_params, persistent_buffers
        )
        offload_managers = (
            [m for m in module.layerwise_offload_managers if m.enabled]
            if is_layerwise_offloaded_module(module)
            else []
        )
        offloaded_cpu: dict[str, torch.Tensor] = {}
        for mgr in offload_managers:
            offloaded_cpu.update(dict(mgr.iter_cpu_weights()))

        def _extract_live_cpu(name: str) -> torch.Tensor:
            if name in offloaded_cpu:
                raw = offloaded_cpu[name]
            elif name in model_params:
                p = model_params[name]
                dt = p if isinstance(p, DTensor) else None
                if dt is None and isinstance(p.data, DTensor):
                    dt = p.data
                raw = dt._local_tensor if dt is not None else p.data
            else:
                b = persistent_buffers[name]
                raw = b._local_tensor if isinstance(b, DTensor) else b
            return raw.detach().cpu()

        local_ok = 1
        local_non_dtensor_match = 1
        staged_dtensor_map: dict[str, tuple[DTensor, torch.Tensor]] = {}
        stats = {"seen_loadable": 0}
        try:
            with contextlib.closing(
                _iter_safetensors_for_comparison(safetensors_files)
            ) as weights_iter:
                for name, loaded_weight, shard_id in _iter_module_weight_updates(
                    module, weights_iter, model_params, stats, persistent_buffers
                ):
                    if name not in model_params:
                        buf_obj = persistent_buffers[name]
                        if isinstance(buf_obj, DTensor):
                            if shard_id is not None:
                                local_non_dtensor_match = 0
                                continue
                            if local_non_dtensor_match == 1:
                                staged_dtensor_map[name] = (
                                    buf_obj,
                                    loaded_weight.detach().cpu(),
                                )
                            continue
                        if local_non_dtensor_match == 0:
                            continue
                        if shard_id is not None:
                            local_non_dtensor_match = 0
                            continue
                        live_cpu = _extract_live_cpu(name)
                        cand = loaded_weight.detach().cpu().to(dtype=live_cpu.dtype)
                        if live_cpu.shape != cand.shape or not torch.equal(
                            live_cpu, cand
                        ):
                            local_non_dtensor_match = 0
                        continue

                    param = model_params[name]
                    submod, parent_path, attr_name = _resolve_owning_submodule(
                        module, name
                    )
                    qm = _get_finalized_modelopt_fp8_method(
                        submod, parent_path, offload_managers
                    )
                    if qm is not None and attr_name in (
                        "weight",
                        "weight_scale",
                        "input_scale",
                    ):
                        if local_non_dtensor_match == 0:
                            continue
                        assert submod is not None
                        live_cpu = _extract_live_cpu(name)
                        converted = _convert_finalized_fp8_tensor(
                            submod=submod,
                            qm=qm,
                            attr_name=attr_name,
                            target_dtype=live_cpu.dtype,
                            target_shape=live_cpu.shape,
                            target_device=torch.device("cpu"),
                            loaded_weight=loaded_weight.detach().cpu(),
                        )
                        if live_cpu.shape != converted.shape or not torch.equal(
                            live_cpu, converted
                        ):
                            local_non_dtensor_match = 0
                        continue

                    weight_loader = getattr(param, "weight_loader", None)
                    if callable(weight_loader) and name not in offloaded_cpu:
                        if local_non_dtensor_match == 0:
                            continue
                        live_cpu = _extract_live_cpu(name)
                        target_buf = live_cpu.clone()
                        probe_param = torch.nn.Parameter.__new__(
                            type(param), target_buf, requires_grad=False
                        )
                        probe_param.__dict__.update(param.__dict__)
                        cand = loaded_weight.detach().cpu().to(dtype=live_cpu.dtype)
                        if shard_id is not None:
                            weight_loader(probe_param, cand, shard_id)
                        else:
                            weight_loader(probe_param, cand)
                        if not torch.equal(probe_param.data, live_cpu):
                            local_non_dtensor_match = 0
                        continue

                    dt_param = param if isinstance(param, DTensor) else None
                    if dt_param is None and isinstance(param.data, DTensor):
                        dt_param = param.data
                    if dt_param is not None:
                        if shard_id is not None:
                            local_non_dtensor_match = 0
                            continue
                        if local_non_dtensor_match == 1:
                            staged_dtensor_map[name] = (
                                dt_param,
                                loaded_weight.detach().cpu(),
                            )
                        continue

                    if local_non_dtensor_match == 0:
                        continue
                    live_cpu = _extract_live_cpu(name)
                    cand = loaded_weight.detach().cpu().to(dtype=live_cpu.dtype)
                    if live_cpu.shape != cand.shape or not torch.equal(live_cpu, cand):
                        local_non_dtensor_match = 0
        except Exception:
            local_ok = 0

        staged_dtensors: list[tuple[str, DTensor, torch.Tensor]] = []
        plan_sig = 0
        if local_ok == 1 and local_non_dtensor_match == 1:
            plan_hasher = hashlib.blake2b(digest_size=8)
            for key_name in itertools.chain(model_params, persistent_buffers):
                if key_name in staged_dtensor_map:
                    dt_target, cpu_slice = staged_dtensor_map[key_name]
                    staged_dtensors.append((key_name, dt_target, cpu_slice))
                    plan_entry = (
                        f"{key_name}:{tuple(cpu_slice.shape)}:{cpu_slice.dtype}\n"
                    )
                    plan_hasher.update(plan_entry.encode("utf-8"))
            raw_sig = int.from_bytes(plan_hasher.digest(), "little") & ((1 << 62) - 1)
            plan_sig = raw_sig if raw_sig > 0 else 1

        if process_groups:
            for pg, flag_dev in process_groups:
                status = torch.tensor(
                    [local_ok, local_non_dtensor_match, plan_sig, -plan_sig],
                    dtype=torch.int64,
                    device=flag_dev,
                )
                torch.distributed.all_reduce(
                    status, op=torch.distributed.ReduceOp.MIN, group=pg
                )
                local_ok = int(status[0].item())
                local_non_dtensor_match = int(status[1].item())
                min_plan = int(status[2].item())
                max_plan = int(-status[3].item())
                if min_plan <= 0 or min_plan != max_plan:
                    local_ok = 0
                    plan_sig = 0
                else:
                    plan_sig = min_plan

        if local_ok == 0 or local_non_dtensor_match == 0:
            return False

        matched = True
        for name, dt_param, loaded_cpu in staged_dtensors:
            dist_w = distribute_tensor(
                loaded_cpu.to(device=dt_param.device, dtype=dt_param.dtype),
                dt_param.device_mesh,
                dt_param.placements,
            )
            if matched:
                live_cpu = _extract_live_cpu(name)
                cand = dist_w._local_tensor.detach().cpu()
                if live_cpu.shape != cand.shape or not torch.equal(live_cpu, cand):
                    matched = False

        for pg, flag_dev in process_groups:
            flag = torch.tensor(
                [1 if matched else 0], dtype=torch.int64, device=flag_dev
            )
            torch.distributed.all_reduce(
                flag, op=torch.distributed.ReduceOp.MIN, group=pg
            )
            matched = bool(flag.item())

        return matched


def _safetensors_manifest_signature(safetensors_files: list[str]) -> int:
    hasher = hashlib.blake2b(digest_size=8)
    for st_file in safetensors_files:
        with safe_open(st_file, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                slice_obj = handle.get_slice(key)
                entry = (
                    f"{key}:{tuple(slice_obj.get_shape())}:{slice_obj.get_dtype()}\n"
                )
                hasher.update(entry.encode("utf-8"))
    sig = int.from_bytes(hasher.digest(), "little") & ((1 << 62) - 1)
    return sig if sig > 0 else 1


def _stage_component_ids(stage: Any, all_comp_ids: set[int]) -> set[int]:
    found: set[int] = set()
    try:
        stage_dict = stage.__dict__
    except AttributeError:
        return found
    if not isinstance(stage_dict, dict):
        return found
    for attr_name, val in stage_dict.items():
        if attr_name == "pipeline":
            continue
        if id(val) in all_comp_ids:
            found.add(id(val))
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                if id(item) in all_comp_ids:
                    found.add(id(item))
        elif isinstance(val, dict):
            for item in val.values():
                if id(item) in all_comp_ids:
                    found.add(id(item))
    return found


class WeightsUpdater:
    """In-place weight updates for diffusion pipeline modules.

    Args:
        pipeline: A ComposedPipelineBase (or DiffusersPipeline) instance
            whose modules will be updated.
    """

    def __init__(self, pipeline):
        self.pipeline = pipeline
        try:
            self.original_weights_path = pipeline.model_path
        except AttributeError:
            self.original_weights_path = None
        try:
            self._module_provenance = pipeline._weights_updater_module_provenance
        except AttributeError:
            self._module_provenance = {}
            pipeline._weights_updater_module_provenance = self._module_provenance

    def _ensure_initial_provenance(self) -> None:
        try:
            if self.pipeline._weights_updater_provenance_seeded:
                return
        except AttributeError:
            pass
        self.pipeline._weights_updater_provenance_seeded = True
        self._seed_initial_provenance()

    def _seed_initial_provenance(self) -> None:
        try:
            updatable_modules = get_updatable_modules(self.pipeline)
            if not updatable_modules:
                return
            local_model_path = self.original_weights_path
            root_path: Path | None = None
            if local_model_path:
                cand_root = Path(str(local_model_path))
                if cand_root.exists():
                    root_path = cand_root
                elif (
                    isinstance(local_model_path, str)
                    and "/" in local_model_path
                    and not os.path.isabs(local_model_path)
                ):
                    try:
                        from huggingface_hub import snapshot_download

                        root_path = Path(
                            snapshot_download(local_model_path, local_files_only=True)
                        )
                    except Exception:
                        root_path = None
            try:
                resolved_overrides = self.pipeline.__dict__.get(
                    "_resolved_component_paths"
                )
            except AttributeError:
                resolved_overrides = None
            is_single = len(updatable_modules) == 1
            for module_name, module in updatable_modules.items():
                process_groups: list[tuple[Any, torch.device]] = []
                try:
                    model_params = dict(module.named_parameters())
                    persistent_buffers = _get_persistent_buffers(module)
                    process_groups = _collect_module_process_groups(
                        module, model_params, persistent_buffers
                    )
                except Exception:
                    process_groups = []

                settled_by_recorded = False
                want_live_match = False
                has_local_candidate = False
                resolved_dir: str | None = None
                st_files: list[str] = []
                fps: Any = None
                is_complete = False

                try:
                    existing_prov = self._module_provenance.get(module_name)
                    if isinstance(existing_prov, dict) and existing_prov.get(
                        "dirty_from_tensor"
                    ):
                        settled_by_recorded = True

                    recorded_source = (
                        None
                        if settled_by_recorded
                        else module.__dict__.get("_sglang_weight_source")
                    )
                    if isinstance(recorded_source, dict):
                        src_dir = recorded_source.get("source_weights_dir")
                        rec_stats = recorded_source.get("shard_stats")
                        rec_fps = recorded_source.get("shard_fingerprints")
                        rec_files = recorded_source.get("selected_weight_files")
                        if (
                            isinstance(src_dir, str)
                            and src_dir
                            and (rec_stats is not None or rec_fps is not None)
                        ):
                            is_comp = False
                            cur_files: list[str] = []
                            cur_stats: Any = None
                            seeded_fps: Any = None
                            if Path(src_dir).exists():
                                if isinstance(rec_files, (list, tuple)) and rec_files:
                                    cand_files = [
                                        str(f) for f in rec_files if os.path.isfile(f)
                                    ]
                                    if len(cand_files) == len(rec_files):
                                        cur_files = cand_files
                                else:
                                    cur_files = _list_safetensors_files(src_dir)
                                if cur_files:
                                    cur_stats = _compute_shard_stats(cur_files)
                                    if rec_stats is None or cur_stats == rec_stats:
                                        cand_comp, _, cand_fps = _preflight_disk_module(
                                            module, src_dir, safetensors_files=cur_files
                                        )
                                        if cand_comp and (
                                            rec_fps is None or cand_fps == rec_fps
                                        ):
                                            is_comp = True
                                            seeded_fps = cand_fps
                            self._module_provenance[module_name] = {
                                "source_weights_dir": src_dir if is_comp else None,
                                "selected_weight_files": (
                                    tuple(cur_files) if is_comp else None
                                ),
                                "shard_stats": cur_stats if is_comp else None,
                                "shard_fingerprints": seeded_fps if is_comp else None,
                                "complete": is_comp,
                                "dirty_from_tensor": False,
                            }
                            settled_by_recorded = True

                    if not settled_by_recorded:
                        if (
                            isinstance(resolved_overrides, dict)
                            and module_name in resolved_overrides
                        ):
                            override_dir = Path(str(resolved_overrides[module_name]))
                            if override_dir.exists():
                                st_files = _list_safetensors_files(str(override_dir))
                                if st_files:
                                    resolved_dir = str(override_dir)
                        elif root_path is not None:
                            sub_dir = root_path / module_name
                            if _has_component_weight_artifacts(sub_dir):
                                st_files = _list_safetensors_files(str(sub_dir))
                                if st_files:
                                    resolved_dir = str(sub_dir)
                            elif is_single:
                                st_files = _list_safetensors_files(str(root_path))
                                if st_files:
                                    resolved_dir = str(root_path)

                        if resolved_dir is not None and st_files:
                            has_local_candidate = True
                            is_complete, _, fps = _preflight_disk_module(
                                module, resolved_dir, safetensors_files=st_files
                            )
                            want_live_match = bool(is_complete)
                except Exception:
                    want_live_match = False
                    is_complete = False

                can_live_match = want_live_match
                if process_groups:
                    sig = 0
                    if want_live_match:
                        try:
                            sig = _safetensors_manifest_signature(st_files)
                        except Exception:
                            sig = 0
                    for pg, flag_dev in process_groups:
                        sync_vec = torch.tensor(
                            [sig, -sig], dtype=torch.int64, device=flag_dev
                        )
                        torch.distributed.all_reduce(
                            sync_vec,
                            op=torch.distributed.ReduceOp.MIN,
                            group=pg,
                        )
                        min_sig = int(sync_vec[0].item())
                        max_sig = int(-sync_vec[1].item())
                        if min_sig <= 0 or min_sig != max_sig:
                            sig = 0
                    can_live_match = sig > 0

                if not settled_by_recorded:
                    if can_live_match:
                        try:
                            is_complete = _disk_shards_match_live_module(
                                module, st_files
                            )
                        except Exception:
                            is_complete = False
                    else:
                        is_complete = False

                    if has_local_candidate or process_groups:
                        seeded_stats = (
                            tuple(fp[:5] for fp in fps)
                            if is_complete and fps is not None
                            else None
                        )
                        self._module_provenance[module_name] = {
                            "source_weights_dir": resolved_dir if is_complete else None,
                            "selected_weight_files": (
                                tuple(st_files) if is_complete else None
                            ),
                            "shard_stats": seeded_stats,
                            "shard_fingerprints": fps if is_complete else None,
                            "complete": is_complete,
                            "dirty_from_tensor": False,
                        }

                if process_groups and module_name in self._module_provenance:
                    comp_flag = (
                        1
                        if self._module_provenance[module_name].get("complete") is True
                        else 0
                    )
                    for pg, flag_dev in process_groups:
                        flag_t = torch.tensor(
                            [comp_flag], dtype=torch.int32, device=flag_dev
                        )
                        torch.distributed.all_reduce(
                            flag_t,
                            op=torch.distributed.ReduceOp.MIN,
                            group=pg,
                        )
                        comp_flag = int(flag_t.item())
                    if comp_flag == 0:
                        was_dirty = bool(
                            self._module_provenance.get(module_name, {}).get(
                                "dirty_from_tensor", False
                            )
                        )
                        self._module_provenance[module_name] = {
                            "source_weights_dir": None,
                            "selected_weight_files": None,
                            "shard_stats": None,
                            "shard_fingerprints": None,
                            "complete": False,
                            "dirty_from_tensor": was_dirty,
                        }
        except Exception:
            return

    def _invalidate_module_provenance(self, module_names: list[str]) -> None:
        for name in module_names:
            self._module_provenance[name] = {
                "source_weights_dir": None,
                "selected_weight_files": None,
                "shard_stats": None,
                "shard_fingerprints": None,
                "complete": False,
                "dirty_from_tensor": False,
            }

    @staticmethod
    def _resolve_provenance_files(source_dir: str, selected_files: Any) -> list[str]:
        if isinstance(selected_files, (list, tuple)) and selected_files:
            existing = [str(f) for f in selected_files if os.path.isfile(f)]
            return existing if len(existing) == len(selected_files) else []
        return _list_safetensors_files(source_dir)

    def _resolve_default_target_modules(
        self, target_modules: list[str] | None
    ) -> list[str]:
        if target_modules is not None:
            return target_modules
        updatable_modules = get_updatable_modules(self.pipeline)
        if (
            _DEFAULT_TENSOR_TARGET_MODULE not in updatable_modules
            and len(updatable_modules) == 1
        ):
            return [next(iter(updatable_modules))]
        return [_DEFAULT_TENSOR_TARGET_MODULE]

    def update_weights_from_disk(
        self,
        model_path: str,
        flush_cache: bool = True,
        target_modules: list[str] | None = None,
    ) -> tuple[bool, str]:
        """Update model weights from disk without restarting the server."""
        invalidate_conditioning_caches()
        self._ensure_initial_provenance()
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

        updatable_modules = get_updatable_modules(self.pipeline)
        try:
            weights_map, missing = _validate_weight_files(
                local_model_path,
                modules_to_update,
                is_single_module_pipeline=len(updatable_modules) == 1,
            )
        except (OSError, ValueError, RuntimeError) as e:
            logger.error(str(e))
            return False, f"Invalid weight files in {local_model_path}: {e}"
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

        success, message, applied_provenance = self._apply_weights(
            modules_to_update, weights_map
        )

        if success:
            for module_name, _ in modules_to_update:
                is_complete, sel_files, shard_fps, applied_count = applied_provenance[
                    module_name
                ]
                if is_complete:
                    self._module_provenance[module_name] = {
                        "source_weights_dir": weights_map[module_name],
                        "selected_weight_files": sel_files,
                        "shard_stats": tuple(fp[:5] for fp in shard_fps),
                        "shard_fingerprints": shard_fps,
                        "complete": True,
                        "dirty_from_tensor": False,
                    }
                elif applied_count > 0:
                    self._invalidate_module_provenance([module_name])
            updated_names = {name for name, _ in modules_to_update}
            if (
                updatable_modules
                and updated_names >= set(updatable_modules)
                and all(is_comp for is_comp, *_ in applied_provenance.values())
            ):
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
    ) -> tuple[
        bool,
        str,
        dict[
            str,
            tuple[
                bool,
                tuple[str, ...],
                tuple[tuple[str, int, int, int, int, str], ...],
                int,
            ],
        ],
    ]:
        preflight_plans: dict[
            str,
            tuple[
                bool,
                list[str],
                tuple[tuple[str, int, int, int, int, str], ...],
            ],
        ] = {}
        for module_name, module in modules_to_update:
            try:
                preflight_plans[module_name] = _preflight_disk_module(
                    module, weights_map[module_name]
                )
            except Exception as e:
                logger.error(
                    f"Weight update preflight failed for module '{module_name}': {e}. "
                    f"Live weights were preserved unchanged.",
                    exc_info=True,
                )
                return (
                    False,
                    (
                        f"Failed to update module '{module_name}': {e}. "
                        f"Live weights were preserved unchanged (0 modules rolled back)."
                    ),
                    {},
                )

        updated_modules: list[str] = []
        applied_counts: dict[str, int] = {}

        for module_name, module in modules_to_update:
            try:
                _, st_files, expected_fps = preflight_plans[module_name]
                if _compute_shard_fingerprints(st_files) != expected_fps:
                    raise RuntimeError(
                        f"Checkpoint files changed during update in {weights_map[module_name]}"
                    )
                weights_iter = _iter_validated_safetensors_weights(st_files)
                applied_counts[module_name] = _load_weights_into_module(
                    module, weights_iter
                )
                updated_modules.append(module_name)
            except Exception as e:
                rollback_list = updated_modules + [module_name]
                if self._can_rollback_modules(rollback_list):
                    logger.error(
                        f"Weight update failed for module '{module_name}': {e}. "
                        f"Rolling back {len(rollback_list)} module(s) "
                        f"(including partially-loaded '{module_name}'): "
                        f"{rollback_list}.",
                        exc_info=True,
                    )
                    self._rollback(rollback_list)
                    return (
                        False,
                        (
                            f"Failed to update module '{module_name}': {e}. "
                            f"All modules rolled back to original weights."
                        ),
                        {},
                    )
                self._invalidate_module_provenance(rollback_list)
                logger.error(
                    f"Weight update failed for module '{module_name}': {e}. "
                    f"Automatic rollback unavailable for {rollback_list}.",
                    exc_info=True,
                )
                self._release_graphs(rollback_list)
                return (
                    False,
                    (
                        f"Failed to update module '{module_name}': {e}. "
                        f"Automatic rollback to the pre-call live generation was "
                        f"unavailable, so reload a complete checkpoint."
                    ),
                    {},
                )

        mutated_disk_modules = [
            name for name in updated_modules if applied_counts.get(name, 0) > 0
        ]
        if mutated_disk_modules:
            self._release_graphs(mutated_disk_modules)
        names = ", ".join(updated_modules)
        applied_provenance = {
            name: (is_comp, tuple(st_files), fps, applied_counts[name])
            for name, (is_comp, st_files, fps) in preflight_plans.items()
        }
        return (
            True,
            f"Updated {len(updated_modules)} modules ({names}).",
            applied_provenance,
        )

    def _release_graphs(self, updated_modules: list[str]) -> None:
        if not updated_modules:
            return
        components = get_updatable_modules(self.pipeline)
        all_comp_ids = {id(m) for m in components.values()}
        updated_comp_ids = {
            id(components[name]) for name in updated_modules if name in components
        }
        if isinstance(self.pipeline, ComposedPipelineBase):
            pipeline_stages = self.pipeline.stages or ()
        else:
            try:
                pipeline_stages = self.pipeline.stages or ()
            except AttributeError:
                pipeline_stages = ()
        affected_stages = []
        for stage in pipeline_stages:
            stage_comp_ids = _stage_component_ids(stage, all_comp_ids)
            if stage_comp_ids and not (stage_comp_ids & updated_comp_ids):
                continue
            affected_stages.append(stage)
        objs = [
            self.pipeline,
            *affected_stages,
            *(
                sub
                for name in updated_modules
                if name in components
                for sub in components[name].modules()
            ),
        ]
        seen_objs: set[int] = set()
        seen_runners: set[int] = set()
        for obj in objs:
            if id(obj) in seen_objs:
                continue
            seen_objs.add(id(obj))
            release_fn = getattr(obj, "release_cuda_graphs", None)
            if callable(release_fn):
                release_fn()
            try:
                obj_dict = obj.__dict__
            except AttributeError:
                obj_dict = None
            if isinstance(obj_dict, dict):
                contexts = obj_dict.get("_contexts")
                if isinstance(contexts, dict) and "_cached_tokens" in obj_dict:
                    contexts.clear()
                    obj._cached_tokens = 0
                for runner_attr in ("prefix_graph_runner", "graph_runner", "_graph"):
                    runner = obj_dict.get(runner_attr)
                    if runner is None or id(runner) in seen_runners:
                        continue
                    try:
                        clear_fn = runner.clear
                    except AttributeError:
                        clear_fn = None
                    if callable(clear_fn):
                        seen_runners.add(id(runner))
                        clear_fn()
        if not (set(updated_modules) <= {"vae"}):
            try:
                cache_dict = self.pipeline.prefix_cache._cache
            except AttributeError:
                cache_dict = None
            if isinstance(cache_dict, dict):
                cache_dict.clear()

    def _can_rollback_modules(self, rollback_list: list[str]) -> bool:
        if not rollback_list:
            return True
        self._ensure_initial_provenance()
        components = get_updatable_modules(self.pipeline)
        for name in rollback_list:
            module = components.get(name)
            if module is None:
                return False
            prov = self._module_provenance.get(name)
            if prov is None:
                return False
            if prov.get("dirty_from_tensor", False):
                return False
            if prov.get("complete") is not True:
                return False
            source_dir = prov.get("source_weights_dir")
            expected_stats = prov.get("shard_stats")
            expected_fps = prov.get("shard_fingerprints")
            if (
                not isinstance(source_dir, str)
                or not source_dir
                or expected_fps is None
            ):
                return False
            try:
                weights_dir = Path(source_dir)
                if not weights_dir.exists():
                    return False
                st_files = self._resolve_provenance_files(
                    source_dir, prov.get("selected_weight_files")
                )
                if not st_files:
                    return False
                if (
                    expected_stats is not None
                    and _compute_shard_stats(st_files) != expected_stats
                ):
                    return False
                if _compute_shard_fingerprints(st_files) != expected_fps:
                    return False
                is_complete, _, _ = _preflight_disk_module(
                    module, source_dir, safetensors_files=st_files
                )
                if not is_complete:
                    return False
            except Exception:
                return False
        return True

    def _rollback(self, updated_modules: list[str]) -> None:
        """Restore updated_modules to original weights.

        If rollback itself fails the exception propagates so the caller
        knows the model is in an inconsistent state.
        """
        if not updated_modules:
            return
        components = get_updatable_modules(self.pipeline)
        saved_prov = {
            name: dict(self._module_provenance[name])
            for name in updated_modules
            if name in self._module_provenance
        }
        self._invalidate_module_provenance(updated_modules)
        try:
            for name in updated_modules:
                module = components.get(name)
                if module is None:
                    raise RuntimeError(f"Cannot roll back missing module {name!r}")
                prov = saved_prov.get(name)
                source_dir = (
                    prov.get("source_weights_dir") if prov is not None else None
                )
                expected_stats = prov.get("shard_stats") if prov is not None else None
                expected_fps = (
                    prov.get("shard_fingerprints") if prov is not None else None
                )
                if (
                    not isinstance(source_dir, str)
                    or not source_dir
                    or expected_fps is None
                ):
                    raise RuntimeError(
                        f"Missing verified rollback provenance for module {name!r}"
                    )
                weights_dir = Path(source_dir)
                if not weights_dir.exists():
                    raise FileNotFoundError(
                        f"Rollback checkpoint directory missing for module {name!r}: "
                        f"{weights_dir}"
                    )
                st_files = self._resolve_provenance_files(
                    source_dir, prov.get("selected_weight_files")
                )
                if (
                    not st_files
                    or (
                        expected_stats is not None
                        and _compute_shard_stats(st_files) != expected_stats
                    )
                    or _compute_shard_fingerprints(st_files) != expected_fps
                ):
                    raise RuntimeError(
                        f"Rollback checkpoint changed for module {name!r} at {source_dir}"
                    )
                weights_iter = _iter_validated_safetensors_weights(st_files)
                _load_weights_into_module(module, weights_iter)
                self._module_provenance[name] = {
                    "source_weights_dir": source_dir,
                    "selected_weight_files": tuple(st_files),
                    "shard_stats": (
                        expected_stats
                        if expected_stats is not None
                        else tuple(fp[:5] for fp in expected_fps)
                    ),
                    "shard_fingerprints": expected_fps,
                    "complete": True,
                    "dirty_from_tensor": False,
                }
        finally:
            self._release_graphs(updated_modules)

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

        target_modules = self._resolve_default_target_modules(target_modules)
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

        materialized_payloads: list[
            tuple[str, torch.nn.Module, list[tuple[str, torch.Tensor]]]
        ] = []
        for module_name, module in modules_to_update:
            try:
                payload = module_payloads[module_name]
                weights_list = list(
                    self._materialize_weights_iter(payload, load_format)
                )
                _preflight_tensor_module(module, weights_list)
                materialized_payloads.append((module_name, module, weights_list))
            except Exception as e:
                error_msg = (
                    f"Failed to update module '{module_name}' from tensor: {e}. "
                    f"Live weights were preserved unchanged."
                )
                logger.error(error_msg, exc_info=True)
                return False, error_msg

        updated_modules: list[str] = []
        mutated_modules: list[str] = []
        for module_name, module, weights_list in materialized_payloads:
            mutation_tracker = {"mutated": False}
            try:
                applied_count = _load_weights_into_module(
                    module, weights_list, mutation_tracker=mutation_tracker
                )
                if applied_count > 0 or mutation_tracker["mutated"]:
                    self._module_provenance.setdefault(
                        module_name, {"complete": False}
                    )["dirty_from_tensor"] = True
                    mutated_modules.append(module_name)
                updated_modules.append(module_name)
            except Exception as e:
                affected_modules = mutated_modules + (
                    [module_name] if mutation_tracker["mutated"] else []
                )
                for affected in affected_modules:
                    self._module_provenance.setdefault(affected, {"complete": False})[
                        "dirty_from_tensor"
                    ] = True
                if affected_modules:
                    components = get_updatable_modules(self.pipeline)
                    for affected in affected_modules:
                        affected_mod = components.get(affected)
                        if isinstance(affected_mod, BaseDiT):
                            affected_mod.refresh_weight_derived_caches(
                                weights_path=None
                            )
                    self._release_graphs(affected_modules)
                error_msg = (
                    f"Failed to update module '{module_name}' from tensor: {e}. "
                    f"The pipeline may be partially updated. "
                    f"Please discard the whole weights and reload from a known-good checkpoint."
                )
                logger.error(error_msg, exc_info=True)
                return False, error_msg

        mutated_set = set(mutated_modules)
        for module_name, module in modules_to_update:
            if module_name in mutated_set and isinstance(module, BaseDiT):
                # Same invariant as the disk path. Any model whose derived
                # state needs an on-disk source rejected this update above, so
                # what reaches here only has caches to drop.
                module.refresh_weight_derived_caches(weights_path=None)

        if mutated_modules:
            self._release_graphs(mutated_modules)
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

        self._module_provenance.setdefault(target_module, {"complete": None})[
            "dirty_from_tensor"
        ] = True
        message = (
            f"Updated {updated} LoRA layers in {target_module} from IPC tensors "
            f"(skipped {skipped} unknown layers)."
        )
        logger.info(message)
        self._release_graphs([target_module])
        return True, message

    def _resolve_module_payloads(
        self,
        named_tensors: Any,
        modules_to_update: list[tuple[str, torch.nn.Module]],
    ) -> dict[str, Any]:
        module_names = [name for name, _ in modules_to_update]
        if isinstance(named_tensors, dict):
            if (
                len(module_names) == 1
                and module_names[0] not in named_tensors
                and "flattened_tensor" in named_tensors
                and "metadata" in named_tensors
            ):
                return {module_names[0]: named_tensors}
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
