# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, List

import regex as re
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe import (
    MoeRunner,
    MoeRunnerBackend,
    MoeRunnerConfig,
    get_moe_runner_backend,
)
from sglang.srt.layers.parameter import (
    BasevLLMParameter,
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    ModelWeightParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
)
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedFusedMoEMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils.device import is_sm120

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
    from sglang.srt.model_loader.auto_loader import WeightsMapper


DataType = None
HummingMethod = None
BaseInputSchema = None
BaseWeightSchema = None
HummingInputSchema = None
HummingWeightSchema = None


def _lazy_import_humming():
    global DataType, HummingMethod, BaseInputSchema, BaseWeightSchema
    global HummingInputSchema, HummingWeightSchema

    if HummingMethod is not None:
        return

    try:
        from humming.dtypes import DataType as _DataType
        from humming.layer import HummingMethod as _HummingMethod
        from humming.schema import BaseInputSchema as _BaseInputSchema
        from humming.schema import BaseWeightSchema as _BaseWeightSchema
        from humming.schema import HummingInputSchema as _HummingInputSchema
        from humming.schema import HummingWeightSchema as _HummingWeightSchema
    except ImportError as err:
        if isinstance(err, ModuleNotFoundError) and err.name == "humming":
            message = (
                "Humming quantization requires `humming-kernels`. "
                "Please install it to use `--quantization humming`."
            )
        else:
            message = (
                "Failed to import Humming quantization dependencies from "
                f"`humming-kernels`: {err}"
            )
        raise ImportError(message) from err

    DataType = _DataType
    HummingMethod = _HummingMethod
    BaseInputSchema = _BaseInputSchema
    BaseWeightSchema = _BaseWeightSchema
    HummingInputSchema = _HummingInputSchema
    HummingWeightSchema = _HummingWeightSchema


def _expand_tensor_scale_attrs(tensors_attrs, stack_size, num_experts=None):
    # Native Humming schemas describe runtime scalars. Keep one checkpoint scale
    # per logical shard until convert_humming merges the loaded tensors.
    for attrs in tensors_attrs.values():
        scale_type = attrs.get("extra_attrs", {}).get("scale_type")
        if scale_type not in ("tensor", "input_scale"):
            continue
        shape = (stack_size,)
        if num_experts is not None:
            shape = (num_experts, stack_size) if stack_size > 1 else (num_experts,)
        attrs["shape"] = shape


def _convert_humming_tensors(
    weight_schema,
    input_schema,
    tensors,
    shape_n_stacks,
    shape_k_stacks,
    param_dtype,
    num_experts=None,
    force_weight_schema=None,
    force_input_schema=None,
):
    conversion_args = {
        "shape_n_stacks": shape_n_stacks,
        "shape_k_stacks": shape_k_stacks,
        "param_dtype": param_dtype,
        "num_experts": num_experts,
    }
    input_tensor_attrs = input_schema.get_tensors_attrs(
        shape_k=sum(shape_k_stacks),
        param_dtype=param_dtype,
        num_experts=num_experts,
        stack_size=max(len(shape_n_stacks), len(shape_k_stacks)),
    )
    input_schema, input_tensors = input_schema.convert_humming(
        tensors=tensors.copy(), **conversion_args
    )
    weight_tensors = {
        name: tensor
        for name, tensor in tensors.items()
        if name not in input_tensor_attrs
    }
    weight_schema, weight_tensors = weight_schema.convert_humming(
        tensors=weight_tensors, **conversion_args
    )

    if force_weight_schema is not None and weight_schema != force_weight_schema:
        bias = weight_tensors.get("bias")
        weight_tensors = weight_schema.requant_tensors(
            tensors=weight_tensors,
            target_weight_schema=force_weight_schema,
            param_dtype=param_dtype,
        )
        if bias is not None:
            weight_tensors["bias"] = bias
        weight_schema = force_weight_schema

    if force_input_schema is not None:
        static_scale_name = force_input_schema.static_tensor_scale_name
        if static_scale_name is None:
            input_tensors = {}
        else:
            has_matching_scale = (
                static_scale_name in input_tensors
                and input_schema.a_dtype == force_input_schema.a_dtype
                and input_schema.input_quant_mode == force_input_schema.input_quant_mode
            )
            if not has_matching_scale:
                raise ValueError(
                    "Static Humming input quantization requires checkpoint scales "
                    "calibrated for the requested activation dtype and quantization mode."
                )
        input_schema = force_input_schema

    return weight_schema, input_schema, weight_tensors | input_tensors


def _replace_humming_parameters(layer, tensors, sublayer_name=""):
    prefix = f"{sublayer_name}_" if sublayer_name else ""
    for name, _ in list(layer.named_parameters(recurse=False)):
        if name.startswith(prefix):
            delattr(layer, name)
    for name, tensor in tensors.items():
        setattr(layer, prefix + name, torch.nn.Parameter(tensor, requires_grad=False))


def prepare_param(tensor, name, extra_attrs):
    extra_attrs = extra_attrs.copy()
    scale_type = extra_attrs.pop("scale_type", None)
    param_cls_name_map = {
        "block": BlockQuantScaleParameter,
        "tensor": PerTensorScaleParameter,
        "group": GroupQuantScaleParameter,
        "channel": ChannelQuantScaleParameter,
        "input_scale": PerTensorScaleParameter,
    }

    param_cls: type[BasevLLMParameter]
    if "packed_dim" in extra_attrs:
        param_cls = PackedvLLMParameter
    elif scale_type in param_cls_name_map:
        param_cls = param_cls_name_map[scale_type]
    elif "output_dim" in extra_attrs and "input_dim" in extra_attrs:
        param_cls = ModelWeightParameter
    elif "input_dim" in extra_attrs:
        param_cls = RowvLLMParameter
    elif "output_dim" in extra_attrs:
        param_cls = ChannelQuantScaleParameter
    else:
        param_cls = BasevLLMParameter

    kwargs_keys = [
        "input_dim",
        "output_dim",
        "packed_dim",
        "packed_factor",
        "weight_loader",
    ]
    cls_kwargs = {}
    for key in extra_attrs.copy():
        if key in kwargs_keys:
            cls_kwargs[key] = extra_attrs.pop(key)

    param = param_cls(data=tensor, **cls_kwargs)
    set_weight_attrs(param, extra_attrs)

    param.param_name = name
    param.ignore_warning = True
    if scale_type in ["tensor", "input_scale"]:
        param.needs_scalar_to_array = True

    return param


def prepare_moe_param(tensor, name, extra_attrs):
    param = torch.nn.Parameter(tensor, requires_grad=False)
    if "scale_type" in extra_attrs:
        scale_type = extra_attrs["scale_type"]
        extra_attrs["quant_method"] = (
            "tensor" if scale_type == "input_scale" else scale_type
        )
        extra_attrs["is_humming_input_scale"] = scale_type == "input_scale"

    if "input_dim" in extra_attrs and "output_dim" in extra_attrs:
        input_dim = extra_attrs["input_dim"]
        output_dim = extra_attrs["output_dim"]
        extra_attrs["is_transposed"] = input_dim < output_dim

    set_weight_attrs(param, extra_attrs)
    param.param_name = name
    return param


def compressed_tensors_get_config(config: dict[str, Any], key: str):
    assert key in ["weights", "input_activations"]
    target_group_config = None
    for group_config in config["config_groups"].values():
        if "Linear" in group_config["targets"]:
            if "weights" not in group_config:
                return None
            if key not in group_config or group_config[key] is None:
                return None
            target_group_config = group_config[key].copy()
            break

    if target_group_config is None:
        return None
    target_group_config["quant_method"] = config["quant_method"]
    if config["quant_method"] == "compressed-tensors":
        quant_format = group_config.get("format", config.get("format"))
        if quant_format is not None:
            target_group_config["format"] = quant_format
    elif config["quant_method"] == "modelopt":
        target_group_config["quant_algo"] = config["quant_algo"]
    return target_group_config


class _CheckpointWeightSchema:
    def process_loaded_weight(self, tensor: torch.Tensor, name: str) -> torch.Tensor:
        return tensor

    def get_padded_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        has_bias: bool = False,
        pad_n_to_multiple: int = 1,
        pad_k_to_multiple: int = 1,
        stack_size: int = 1,
    ) -> dict[str, dict[str, Any]]:
        _lazy_import_humming()
        return BaseWeightSchema.get_padded_tensors_attrs(
            self,
            shape_n=shape_n,
            shape_k=shape_k,
            param_dtype=param_dtype,
            num_experts=num_experts,
            has_bias=has_bias,
            pad_n_to_multiple=pad_n_to_multiple,
            pad_k_to_multiple=pad_k_to_multiple,
            stack_size=stack_size,
        )


class _W4AFp8CheckpointWeightSchema(_CheckpointWeightSchema):
    quant_method = "w4afp8"

    def __init__(self, group_size: int = 128):
        if (
            not isinstance(group_size, int)
            or isinstance(group_size, bool)
            or group_size <= 0
        ):
            raise ValueError(
                f"W4AFP8 group_size must be a positive integer, got {group_size!r}."
            )
        self.group_size = group_size

    def get_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        has_bias: bool = False,
        stack_size: int = 1,
    ) -> dict[str, dict[str, Any]]:
        if shape_k % self.group_size != 0:
            raise ValueError(
                f"W4AFP8 shape_k = {shape_k} must be divisible by group_size = "
                f"{self.group_size}. Choose a tensor-parallel configuration whose "
                "local K dimension preserves quantization groups."
            )
        if shape_k % 8 != 0:
            raise ValueError(
                f"W4AFP8 shape_k = {shape_k} must be divisible by 8 for int32 "
                "packed-weight storage."
            )

        tensors_attrs = {
            "weight": {
                "shape": (shape_n, shape_k // 2),
                "dtype": torch.int8,
                "extra_attrs": {"output_dim": 0, "input_dim": 1},
            },
            "weight_scale_inv": {
                "shape": (shape_n, shape_k // self.group_size),
                "dtype": param_dtype,
                "extra_attrs": {
                    "output_dim": 0,
                    "input_dim": 1,
                    "scale_type": "group",
                },
            },
        }
        if has_bias:
            tensors_attrs["bias"] = {
                "shape": (shape_n,),
                "dtype": param_dtype,
                "extra_attrs": {"output_dim": 0},
            }
        _lazy_import_humming()
        return BaseWeightSchema.may_add_expert_dim(tensors_attrs, num_experts)

    def convert_humming(
        self,
        tensors: dict[str, torch.Tensor],
        shape_n_stacks: list[int],
        shape_k_stacks: list[int],
        param_dtype: torch.dtype,
        num_experts: int | None = None,
    ):
        _lazy_import_humming()
        schema = HummingWeightSchema(
            b_dtype=DataType.from_str("uint4"),
            bs_dtype=DataType.from_torch_dtype(param_dtype),
            weight_scale_group_size=self.group_size,
        )
        weight = tensors["weight"].view(torch.uint8).bitwise_xor(0x88)
        output_tensors = {
            "weight": weight.contiguous().view(torch.int32),
            "weight_scale": tensors["weight_scale_inv"].to(param_dtype),
        }
        if "bias" in tensors:
            output_tensors["bias"] = tensors["bias"]
        return schema, output_tensors


class _StackedBlockFp8CheckpointWeightSchema(_CheckpointWeightSchema):
    def __init__(self, schema):
        self.schema = schema
        self.quant_method = schema.quant_method
        weight_block_size = tuple(schema.weight_block_size)
        if len(weight_block_size) != 2 or any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 0
            for size in weight_block_size
        ):
            raise ValueError(
                "FP8 weight_block_size must contain two positive integers, "
                f"got {schema.weight_block_size!r}."
            )
        self.weight_block_size = weight_block_size
        self.weight_scale_key = schema.weight_scale_key

    def get_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        has_bias: bool = False,
        stack_size: int = 1,
    ) -> dict[str, dict[str, Any]]:
        tensors_attrs = self.schema.get_tensors_attrs(
            shape_n=shape_n,
            shape_k=shape_k,
            param_dtype=param_dtype,
            num_experts=num_experts,
            has_bias=has_bias,
            stack_size=stack_size,
        )
        block_n, block_k = self.weight_block_size
        scale_shape = (math.ceil(shape_n / block_n), math.ceil(shape_k / block_k))
        if num_experts:
            scale_shape = (num_experts,) + scale_shape
        tensors_attrs[self.weight_scale_key]["shape"] = scale_shape
        return tensors_attrs

    def get_stacked_tensors_attrs(
        self,
        shape_n_stacks: list[int],
        shape_k: int,
        param_dtype: torch.dtype,
        has_bias: bool = False,
    ) -> dict[str, dict[str, Any]]:
        tensors_attrs = self.get_tensors_attrs(
            shape_n=sum(shape_n_stacks),
            shape_k=shape_k,
            param_dtype=param_dtype,
            has_bias=has_bias,
            stack_size=len(shape_n_stacks),
        )
        block_n, block_k = self.weight_block_size
        tensors_attrs[self.weight_scale_key]["shape"] = (
            sum(math.ceil(shape_n / block_n) for shape_n in shape_n_stacks),
            math.ceil(shape_k / block_k),
        )
        return tensors_attrs

    def convert_humming(
        self,
        tensors: dict[str, torch.Tensor],
        shape_n_stacks: list[int],
        shape_k_stacks: list[int],
        param_dtype: torch.dtype,
        num_experts: int | None = None,
    ):
        schema, output_tensors = self.schema.convert_humming(
            tensors=tensors,
            shape_n_stacks=shape_n_stacks,
            shape_k_stacks=shape_k_stacks,
            param_dtype=param_dtype,
            num_experts=num_experts,
        )
        if len(shape_n_stacks) == 1:
            return schema, output_tensors

        block_n, _ = self.weight_block_size
        scale_rows = [math.ceil(shape_n / block_n) for shape_n in shape_n_stacks]
        scale_stacks = tensors[self.weight_scale_key].split(scale_rows, dim=-2)
        output_tensors["weight_scale"] = (
            torch.cat(
                [
                    scale.repeat_interleave(block_n, -2)[..., :shape_n, :]
                    for scale, shape_n in zip(scale_stacks, shape_n_stacks, strict=True)
                ],
                dim=-2,
            )
            .to(param_dtype)
            .contiguous()
        )
        return schema, output_tensors


def _validate_block_fp8_partition_shape(
    layer: torch.nn.Module,
    weight_schema,
    input_size: int,
    output_size: int,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    skip_block_quant_check: bool = False,
) -> None:
    if skip_block_quant_check or not isinstance(
        weight_schema, _StackedBlockFp8CheckpointWeightSchema
    ):
        return

    from sglang.srt.layers.quantization.fp8_utils import validate_fp8_block_shape

    validate_fp8_block_shape(
        layer=layer,
        input_size=input_size,
        output_size=output_size,
        input_size_per_partition=input_size_per_partition,
        output_partition_sizes=output_partition_sizes,
        block_size=list(weight_schema.weight_block_size),
    )


def _build_checkpoint_weight_schema(layer_config: dict[str, Any]):
    quant_method = layer_config.get("quant_method")
    if quant_method is None:
        return None
    if quant_method == "w4afp8":
        return _W4AFp8CheckpointWeightSchema(
            group_size=layer_config.get("group_size", 128)
        )

    schema = BaseWeightSchema.from_config(layer_config)
    if quant_method == "fp8" and getattr(schema, "weight_block_size", None):
        return _StackedBlockFp8CheckpointWeightSchema(schema)
    return schema


def _humming_prefix_candidates(prefix: str) -> tuple[str, ...]:
    candidates = [prefix]
    if prefix.endswith(".lm_head"):
        candidates.append("lm_head")
    if prefix.startswith("language_model.model."):
        tail = prefix[len("language_model.model.") :]
        candidates.append("model.language_model." + tail)
        candidates.append("model." + tail)
    elif prefix.startswith("model.language_model."):
        tail = prefix[len("model.language_model.") :]
        candidates.append("language_model.model." + tail)
        candidates.append("model." + tail)
    elif prefix.startswith("model."):
        tail = prefix[len("model.") :]
        candidates.append("model.language_model." + tail)
    return tuple(dict.fromkeys(candidates))


def _is_mixed_modelopt_cfg(config: dict[str, Any]) -> bool:
    return (
        config.get("quant_method") in ("modelopt", "modelopt_mixed")
        and str(config.get("quant_algo", "")).upper() == "MIXED_PRECISION"
    )


def _resolve_mixed_modelopt_layer(
    config: dict[str, Any], prefix: str, key: str
) -> dict[str, Any] | None:
    quantized_layers = config.get("quantized_layers") or {}
    if not quantized_layers:
        return None
    matched_target = None
    layer_info = None
    for cand in _humming_prefix_candidates(prefix):
        if cand in quantized_layers:
            matched_target = cand
            layer_info = quantized_layers[cand]
            break
    if layer_info is None:
        return None
    if str(layer_info.get("quant_algo", "")).upper() != "NVFP4":
        return None
    for group_cfg in (config.get("config_groups") or {}).values():
        targets = group_cfg.get("targets") or []
        if matched_target in targets or any(
            c in targets for c in _humming_prefix_candidates(prefix)
        ):
            sub = group_cfg.get(key)
            if sub is None:
                return None
            out = dict(sub)
            out["quant_method"] = "modelopt"
            out["quant_algo"] = "NVFP4"
            if "group_size" in layer_info:
                out["group_size"] = layer_info["group_size"]
            return out
    return None


class HummingConfig(QuantizationConfig):
    packed_modules_mapping = {}

    def __init__(self, full_config: dict[str, Any] | None = None):
        _lazy_import_humming()
        self.full_config: dict[str, Any] = full_config or {}
        self._w4afp8_config = None
        if self.full_config.get("quant_method") == "w4afp8":
            from sglang.srt.layers.quantization.w4afp8 import W4AFp8Config

            self._w4afp8_config = W4AFp8Config.from_config(self.full_config)
            # W4AFp8Config.from_config() hardcodes group_size and
            # weight_block_size; carry the declared values (including an
            # explicit null) instead of silently quantizing with the defaults.
            # Unsupported values are rejected by checkpoint schema validation.
            if "group_size" in self.full_config:
                self._w4afp8_config.group_size = self.full_config["group_size"]
            if "weight_block_size" in self.full_config:
                self._w4afp8_config.weight_block_size = self.full_config[
                    "weight_block_size"
                ]
        # DeepSeek's MLA weight post-processing reads the dense FP8 block size
        # from the model-level quantization config before per-layer Humming
        # post-processing runs. Keep that checkpoint metadata available here
        # as well as on HummingLayerQuantizationConfig.
        self.weight_block_size = (
            self._w4afp8_config.weight_block_size
            if self._w4afp8_config is not None
            else self.full_config.get("weight_block_size")
        )
        self.is_fp4_experts: bool = False

    @classmethod
    def get_name(cls) -> str:
        return "humming"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "HummingConfig":
        return cls(full_config=config)

    def get_scaled_act_names(self) -> List[str]:
        raise NotImplementedError

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant) -> str | None:
        if hf_quant_cfg.get("quant_method") == "mxfp4":
            # NOTE: gpt-oss has a special weight loading logic, so we don't support it now.
            # TODO: integrate humming kernels to mxfp4.py
            return None
        return "humming" if user_quant == "humming" else None

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: "WeightsMapper"):
        self.hf_to_sglang_mapper = hf_to_sglang_mapper

    def is_layer_skipped(self, config: dict[str, Any], prefix: str):
        keys = ["ignored_layers", "ignore", "modules_to_not_convert"]
        ignored_layers = self.get_from_keys_or(config, keys, []) or []
        if hasattr(self, "hf_to_sglang_mapper"):
            ignored_layers = self.hf_to_sglang_mapper.apply_list(ignored_layers)

        for entry in ignored_layers:
            if isinstance(entry, str) and entry.startswith("re:"):
                if re.match(entry[3:], prefix):
                    return True
            elif entry in prefix:
                return True

        if "lm_head" in prefix:
            return True

        for regex in config.get("dynamic", {}):
            if regex[:1] != "-":
                continue
            if re.match(regex[2:], prefix):
                return True

        return False

    def get_layer_weight_schema(self, config: dict[str, Any], prefix: str):
        if self.is_layer_skipped(config, prefix):
            return None

        if _is_mixed_modelopt_cfg(config):
            resolved = _resolve_mixed_modelopt_layer(config, prefix, "weights")
            if resolved is None:
                return None
            return _build_checkpoint_weight_schema(resolved)

        if "config_groups" in config:
            group_config = compressed_tensors_get_config(config, "weights")
            if group_config is None:
                return None
            config = group_config

        layer_config = config
        layer_dynamic = config.get("dynamic", {})
        if not isinstance(layer_dynamic, dict):
            layer_dynamic = {}
        for regex, override_config in layer_dynamic.items():
            if regex[:1] != "+":
                continue
            if re.match(regex[2:], prefix):
                layer_config = config.copy()
                layer_config.update(override_config)
                break

        return _build_checkpoint_weight_schema(layer_config)

    def get_layer_input_schema(self, config: dict[str, Any], prefix: str):
        if self.is_layer_skipped(config, prefix):
            return None
        if _is_mixed_modelopt_cfg(config):
            resolved = _resolve_mixed_modelopt_layer(
                config, prefix, "input_activations"
            )
            if resolved is None:
                resolved = _resolve_mixed_modelopt_layer(config, prefix, "weights")
            if resolved is None:
                return None
            _lazy_import_humming()
            return BaseInputSchema.from_config(resolved)
        if "config_groups" in config:
            group_config = compressed_tensors_get_config(config, "input_activations")
            if group_config is None and config["quant_method"] == "modelopt":
                group_config = compressed_tensors_get_config(config, "weights")
            if group_config is None:
                return None
            config = group_config

        if (
            config.get("quant_method") == "modelopt"
            and config["quant_algo"].lower() != "nvfp4"
        ):
            return None
        if config.get("quant_method", None) in BaseInputSchema.INPUT_SCHEMA_MAP:
            return BaseInputSchema.from_config(config)
        return None

    def get_checkpoint_configs_for_layer(
        self, layer_type: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._w4afp8_config is None:
            return self.full_config, self.full_config

        activation_scheme = (
            self._w4afp8_config.moe_activation_scheme
            if layer_type == "moe"
            else self._w4afp8_config.linear_activation_scheme
        )
        fp8_config = {
            "quant_method": "fp8",
            "activation_scheme": activation_scheme,
            "weight_block_size": self._w4afp8_config.weight_block_size,
            "ignored_layers": self._w4afp8_config.ignored_layers,
        }
        weight_config = (
            {
                "quant_method": "w4afp8",
                "group_size": self._w4afp8_config.group_size,
            }
            if layer_type == "moe"
            else fp8_config
        )
        return weight_config, fp8_config

    def get_quant_config_for_layer(
        self, prefix: str, layer_type: str
    ) -> "HummingLayerQuantizationConfig | None":
        weight_schema: BaseWeightSchema | None = None
        force_weight_schema: HummingWeightSchema | None = None

        checkpoint_weight_config, checkpoint_input_config = (
            self.get_checkpoint_configs_for_layer(layer_type)
        )
        if checkpoint_weight_config:
            weight_schema = self.get_layer_weight_schema(
                checkpoint_weight_config, prefix
            )

        is_online_quant = False
        online_quant_config = envs.SGLANG_HUMMING_ONLINE_QUANT_CONFIG.get() or {}
        if online_quant_config and (
            not self.full_config or online_quant_config.get("force_requant", False)
        ):
            online_quant_config["quant_method"] = "humming"
            schema = self.get_layer_weight_schema(online_quant_config, prefix)
            if not self.full_config:
                weight_schema = schema
                is_online_quant = True
            else:
                force_weight_schema = schema

        if weight_schema is not None:
            input_schema = None
            force_input_schema = None

            if checkpoint_input_config:
                input_schema = self.get_layer_input_schema(
                    checkpoint_input_config, prefix
                )

            if envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG.get():
                quant_config = envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG.get().copy()
                quant_config["quant_method"] = "humming"
                force_input_schema = self.get_layer_input_schema(quant_config, prefix)
                if input_schema is None:
                    has_static_override = (
                        force_input_schema is not None
                        and force_input_schema.static_tensor_scale_name is not None
                    )
                    if has_static_override:
                        raise ValueError(
                            "Static Humming input quantization requires calibrated "
                            "checkpoint input scales; online weight quantization "
                            "does not provide them."
                        )
                    input_schema = force_input_schema

            if force_weight_schema is not None and force_input_schema is None:
                force_input_schema = HummingInputSchema()
            elif force_input_schema is None and is_sm120():
                w_algo = getattr(weight_schema, "quant_algo", "").lower()
                w_method = getattr(weight_schema, "quant_method", "").lower()
                if (
                    w_algo == "nvfp4"
                    and os.environ.get("SGLANG_HUMMING_NVFP4_W4A16", "0") == "1"
                ) or (
                    w_method == "fp8"
                    and os.environ.get("SGLANG_HUMMING_FP8_W8A16", "1") == "1"
                ):
                    _lazy_import_humming()
                    force_input_schema = HummingInputSchema()

            return HummingLayerQuantizationConfig(
                weight_schema=weight_schema,
                input_schema=input_schema,
                force_weight_schema=force_weight_schema,
                force_input_schema=force_input_schema,
                is_online_quant=is_online_quant,
            )
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        layer_type = "other"
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        if isinstance(layer, FusedMoE):
            layer_type = "moe"
        elif isinstance(layer, LinearBase):
            layer_type = "linear"

        if (
            isinstance(layer, FusedMoE)
            and self.full_config.get("quant_method") == "fp8"
            and self.is_fp4_experts
        ):
            from sglang.srt.layers.quantization.fp8 import Fp8Config

            fp8_config = Fp8Config.from_config(self.full_config)
            fp8_config.is_fp4_experts = True
            return fp8_config.get_quant_method(layer, prefix)

        quant_config = self.get_quant_config_for_layer(prefix, layer_type)
        if quant_config is None:
            if isinstance(layer, FusedMoE):
                return UnquantizedFusedMoEMethod()
            elif isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
        elif isinstance(layer, LinearBase):
            return HummingLinearMethod(quant_config)
        elif isinstance(layer, FusedMoE):
            return HummingMoEMethod(quant_config)
        return None


class HummingLayerQuantizationConfig(HummingConfig):
    def __init__(
        self,
        weight_schema: "BaseWeightSchema",
        input_schema: "BaseInputSchema | None" = None,
        force_weight_schema: "HummingWeightSchema | None" = None,
        force_input_schema: "HummingInputSchema | None" = None,
        is_online_quant: bool = False,
    ):
        _lazy_import_humming()
        self.weight_schema = weight_schema
        self.weight_block_size = getattr(weight_schema, "weight_block_size", None)
        if input_schema is None:
            input_schema = HummingInputSchema()
        self.input_schema = input_schema
        self.force_weight_schema = force_weight_schema
        self.force_input_schema = force_input_schema
        self.is_online_quant = is_online_quant

    @classmethod
    def from_config(cls, config):
        _lazy_import_humming()
        weight_schema = BaseWeightSchema.from_config(config)
        return cls(weight_schema)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        raise NotImplementedError


class HummingLinearMethod(LinearMethodBase):
    def __init__(self, quant_config: HummingLayerQuantizationConfig):
        self.quant_config = quant_config
        self.weight_schema = quant_config.weight_schema
        self.input_schema = quant_config.input_schema
        self.force_weight_schema = quant_config.force_weight_schema
        self.force_input_schema = quant_config.force_input_schema
        self.is_online_quant = self.quant_config.is_online_quant

    def prepare_weight_loader(self, layer: torch.nn.Module, weight_loader: Callable):
        def new_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            shard_id: str | int | None = None,
        ):
            name = param.param_name
            float_dtypes = [torch.float16, torch.bfloat16, torch.float32]
            is_unquantized = name == "weight" and loaded_weight.dtype in float_dtypes
            if is_unquantized and self.is_online_quant:
                # online quant (fp16/bf16 -> quant_type)
                assert isinstance(self.weight_schema, HummingWeightSchema)
                if self.weight_schema.hadamard_block_size > 1:
                    # Hadamard runs before Humming moves checkpoint weights to CUDA.
                    quant_device = (
                        param.device if param.is_cuda else torch.device("cuda")
                    )
                    loaded_weight = loaded_weight.to(device=quant_device)
                tensors = self.weight_schema.quant_tensor(
                    tensor=loaded_weight,
                    schema=self.weight_schema,
                    param_dtype=layer.param_dtype,
                )
                for key, tensor in tensors.items():
                    param = getattr(layer, key)
                    param.weight_loader(param, tensor, shard_id)

                return None
            elif is_unquantized and not self.is_online_quant:
                # fallback to unquantized linear
                # some model skip some layer when quantizing model, but
                # don't mark the layer as unquantized.
                if not layer.is_fallback:
                    layer.is_fallback = True
                    for name, _ in list(layer.named_parameters()):
                        if name != "bias":
                            delattr(layer, name)
                    delattr(layer, "locks")
                    self.__class__ = UnquantizedLinearMethod  # type: ignore
                    tensor = torch.empty(
                        (
                            layer.output_partition_sizes_sum,
                            layer.input_size_per_partition,
                        ),
                        dtype=layer.param_dtype,
                        device=param.device,
                    )
                    extra_weight_attrs = layer.extra_weight_attrs.copy()
                    orig_weight_loader = extra_weight_attrs.pop("weight_loader")
                    layer.weight = ModelWeightParameter(
                        data=tensor,
                        input_dim=1,
                        output_dim=0,
                        weight_loader=orig_weight_loader,
                    )
                    set_weight_attrs(layer.weight, extra_weight_attrs)

                param = layer.weight
                if shard_id is not None:
                    return layer.weight.weight_loader(param, loaded_weight, shard_id)
                return layer.weight.weight_loader(param, loaded_weight)

            # weight processing logic for specific quantization schema
            loaded_weight = self.weight_schema.process_loaded_weight(
                tensor=loaded_weight,
                name=name,
            )
            if shard_id is not None:
                return weight_loader(param, loaded_weight, shard_id)
            return weight_loader(param, loaded_weight)

        return new_weight_loader

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        skip_block_quant_check: bool = False,
        **extra_weight_attrs,
    ):
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        layer.is_fallback = False
        layer.param_dtype = params_dtype
        layer.input_size = input_size
        layer.output_size = output_size
        layer.input_size_per_partition = input_size_per_partition
        layer.output_partition_sizes_sum = sum(output_partition_sizes)
        layer.output_partition_sizes = output_partition_sizes
        layer.extra_weight_attrs = extra_weight_attrs.copy()

        _validate_block_fp8_partition_shape(
            layer=layer,
            weight_schema=self.weight_schema,
            input_size=input_size,
            output_size=output_size,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            skip_block_quant_check=skip_block_quant_check,
        )

        weight_loader = extra_weight_attrs.get("weight_loader", default_weight_loader)
        new_weight_loader = self.prepare_weight_loader(layer, weight_loader)
        extra_weight_attrs["weight_loader"] = new_weight_loader

        for key in ["weight_block_size", "block_structure"]:
            block_size = getattr(self.weight_schema, key, None)
            if block_size is not None:
                layer.weight_block_size = block_size

        get_stacked_tensors_attrs = getattr(
            self.weight_schema, "get_stacked_tensors_attrs", None
        )
        if get_stacked_tensors_attrs is not None:
            weight_tensor_attrs = get_stacked_tensors_attrs(
                shape_n_stacks=layer.output_partition_sizes,
                shape_k=layer.input_size_per_partition,
                param_dtype=params_dtype,
                has_bias=False,
            )
        else:
            weight_tensor_attrs = self.weight_schema.get_tensors_attrs(
                shape_n=layer.output_partition_sizes_sum,
                shape_k=layer.input_size_per_partition,
                param_dtype=params_dtype,
                stack_size=len(layer.output_partition_sizes),
            )

        input_tensor_attrs = self.input_schema.get_tensors_attrs(
            shape_k=layer.input_size_per_partition,
            param_dtype=params_dtype,
            stack_size=len(layer.output_partition_sizes),
        )

        tensors_attrs = weight_tensor_attrs | input_tensor_attrs
        _expand_tensor_scale_attrs(tensors_attrs, len(layer.output_partition_sizes))

        for name, attrs in tensors_attrs.items():
            tensor = torch.empty(attrs["shape"], dtype=attrs["dtype"])
            extra_attrs = attrs.get("extra_attrs", {}).copy()
            extra_attrs.update(extra_weight_attrs)
            param = prepare_param(tensor, name, extra_attrs)
            setattr(layer, name, param)

        locks = torch.zeros(1024, dtype=torch.int32)
        layer.register_buffer("locks", locks)

        if not hasattr(layer, "weight"):
            param = prepare_param(torch.tensor(0), "weight", extra_weight_attrs)
            layer.weight = param

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.is_fallback:
            return None

        tensors = {
            name: param.data for name, param in layer.named_parameters(recurse=False)
        }
        self.weight_schema, self.input_schema, tensors = _convert_humming_tensors(
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            tensors=tensors,
            shape_n_stacks=layer.output_partition_sizes,
            shape_k_stacks=[layer.input_size_per_partition],
            param_dtype=layer.param_dtype,
            force_weight_schema=self.force_weight_schema,
            force_input_schema=self.force_input_schema,
        )

        # prepare layer config from humming kernel
        HummingMethod.prepare_layer_meta(
            layer=layer,
            shape_n=layer.output_partition_sizes_sum,
            shape_k=layer.input_size_per_partition,
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            has_bias=layer.with_bias,
            torch_dtype=layer.param_dtype,
            tensors=tensors,
        )
        _replace_humming_parameters(layer, tensors)

        # preprocess weight for inference
        HummingMethod.transform_humming_layer(layer)

        # compute_config: kernel configs that do not directly affect weights
        # but significantly impact kernel behavior or computation precision.
        # see https://github.com/inclusionAI/humming/blob/main/docs/config.md
        compute_config = {
            "use_f16_accum": envs.SGLANG_HUMMING_USE_F16_ACCUM.get(),
            "gemm_type": "dense",
        }
        self.compute_config = json.dumps(compute_config)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        flatten_inputs = x.view(-1, x.size(-1))
        output = HummingMethod.forward_layer(
            layer=layer,
            inputs=flatten_inputs,
            compute_config=self.compute_config,
            hadamard_block_size=self.weight_schema.hadamard_block_size,
        )
        output = output.view(*x.shape[:-1], output.size(-1))
        return output


class HummingMoEMethod(FusedMoEMethodBase):
    def __init__(self, quant_config: HummingLayerQuantizationConfig) -> None:
        self.quant_config = quant_config
        self.weight_schema = quant_config.weight_schema
        self.input_schema = quant_config.input_schema
        self.force_weight_schema = quant_config.force_weight_schema
        self.force_input_schema = quant_config.force_input_schema
        self.is_online_quant = quant_config.is_online_quant

    def prepare_weight_loader(self, layer, weight_loader):
        def new_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int | None = None,
        ):
            name = param.param_name
            float_dtypes = [torch.float16, torch.bfloat16, torch.float32]
            is_unquantized = name == "weight" and loaded_weight.dtype in float_dtypes
            # online quant (fp16/bf16 -> quant_type)
            if is_unquantized and self.is_online_quant:
                assert isinstance(self.weight_schema, HummingWeightSchema)
                if self.weight_schema.hadamard_block_size > 1:
                    quant_device = (
                        param.device if param.is_cuda else torch.device("cuda")
                    )
                    loaded_weight = loaded_weight.to(device=quant_device)
                tensors = self.weight_schema.quant_tensor(
                    tensor=loaded_weight,
                    schema=self.weight_schema,
                    param_dtype=layer.param_dtype,
                )
                for key, tensor in tensors.items():
                    sublayer_name = "w2" if shard_id == "w2" else "w13"

                    param = getattr(layer, sublayer_name + "_" + key)
                    param.weight_loader(
                        param=param,
                        loaded_weight=tensor,
                        weight_name=shard_id + "_" + key,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )

                return None

            # weight processing logic for specific quantization schema
            loaded_weight = self.weight_schema.process_loaded_weight(
                tensor=loaded_weight,
                name=name,
            )
            if getattr(param, "is_humming_input_scale", False):
                # Preserve checkpoint w1/w3 scales until Humming normalizes them;
                # the generic input-scale loader overwrites both gate/up slots.
                weight_name = f"{shard_id}_weight_scale"
            return weight_loader(
                param,
                loaded_weight,
                weight_name,
                shard_id=shard_id,
                expert_id=expert_id,
            )

        return new_weight_loader

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        layer.num_experts = num_experts
        layer.param_dtype = params_dtype
        layer.intermediate_size = intermediate_size_per_partition
        layer.with_bias = with_bias
        weight_loader = extra_weight_attrs.get("weight_loader", default_weight_loader)
        weight_loader = self.prepare_weight_loader(layer, weight_loader)
        extra_weight_attrs["weight_loader"] = weight_loader

        # sublayer: a layer contains multiple sets of weights for quantized GEMM
        # (e.g., weight, weight_scale, etc.).
        # The weight names of sublayer start with the prefix "{sublayer_name}_"
        layer.sublayer_configs = {
            "w13": {
                "shape_n": intermediate_size_per_partition * 2,
                "shape_k": hidden_size,
                "stack_size": 2,
                "tensors_attrs": self.weight_schema.get_padded_tensors_attrs(
                    shape_n=intermediate_size_per_partition * 2,
                    shape_k=hidden_size,
                    num_experts=num_experts,
                    param_dtype=params_dtype,
                    has_bias=with_bias,
                    stack_size=2,
                ),
            },
            "w2": {
                "shape_n": hidden_size,
                "shape_k": intermediate_size_per_partition,
                "stack_size": 1,
                "tensors_attrs": self.weight_schema.get_padded_tensors_attrs(
                    shape_n=hidden_size,
                    shape_k=intermediate_size_per_partition,
                    num_experts=num_experts,
                    param_dtype=params_dtype,
                    has_bias=with_bias,
                ),
            },
        }

        for sublayer_name, configs in layer.sublayer_configs.items():
            input_tensor_attrs = self.input_schema.get_tensors_attrs(
                shape_k=configs["shape_k"],
                param_dtype=params_dtype,
                num_experts=num_experts,
                stack_size=configs["stack_size"],
            )
            tensors_attrs = configs["tensors_attrs"] | input_tensor_attrs
            _expand_tensor_scale_attrs(
                tensors_attrs, configs["stack_size"], num_experts
            )
            for name, attrs in tensors_attrs.items():
                tensor = torch.empty(attrs["shape"], dtype=attrs["dtype"])
                param = torch.nn.Parameter(tensor, requires_grad=False)
                extra_attrs = attrs.get("extra_attrs", {}).copy()
                extra_attrs.update(extra_weight_attrs)
                param = prepare_moe_param(tensor, name, extra_attrs)
                setattr(layer, f"{sublayer_name}_{name}", param)

        locks = torch.zeros(1024, dtype=torch.int32)
        layer.register_buffer("locks", locks)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(self, "processed", False):
            return
        from sglang.srt.layers.quantization.humming_utils import (
            configure_humming_deepep_dispatch,
        )

        use_deepep_fp8_dispatch = configure_humming_deepep_dispatch(layer)
        self.weight_schemas = {}
        self.input_schemas = {}
        layer.weight_schemas = self.weight_schemas
        layer.input_schemas = self.input_schemas
        for sublayer_name, configs in layer.sublayer_configs.items():
            self._process_sublayer_after_loading(
                layer, sublayer_name, configs, use_deepep_fp8_dispatch
            )
            # Free the replaced blocks before later allocations split them and
            # strand the rest.
            torch.cuda.empty_cache()
        self.processed = True

    def _process_sublayer_after_loading(
        self,
        layer: torch.nn.Module,
        sublayer_name: str,
        configs: dict[str, Any],
        use_deepep_fp8_dispatch: bool,
    ) -> None:
        # Release old-weight references before the next sublayer.
        from sglang.srt.layers.quantization.humming_utils import (
            make_humming_deepep_input_schema,
        )

        prefix = sublayer_name + "_"
        tensors = {
            name.removeprefix(prefix): param.data
            for name, param in layer.named_parameters(recurse=False)
            if name.startswith(prefix)
        }
        stack_size = configs["stack_size"]
        shape_n_stacks = [configs["shape_n"] // stack_size] * stack_size
        weight_schema, input_schema, tensors = _convert_humming_tensors(
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            tensors=tensors,
            shape_n_stacks=shape_n_stacks,
            shape_k_stacks=[configs["shape_k"]],
            param_dtype=layer.param_dtype,
            num_experts=layer.num_experts,
            force_weight_schema=self.force_weight_schema,
            force_input_schema=self.force_input_schema,
        )
        self.weight_schemas[sublayer_name] = weight_schema

        if use_deepep_fp8_dispatch:
            input_schema = make_humming_deepep_input_schema(
                sublayer_name,
                configs["shape_k"],
                weight_schema=weight_schema,
                param_dtype=layer.param_dtype,
            )
            tensors.pop("input_scale", None)
            tensors.pop("input_scale_2", None)
        self.input_schemas[sublayer_name] = input_schema

        # prepare layer config from humming kernel
        HummingMethod.prepare_layer_meta(
            layer=layer,
            shape_n=configs["shape_n"],
            shape_k=configs["shape_k"],
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            input_schema=input_schema,
            weight_schema=weight_schema,
            has_bias=layer.with_bias,
            num_experts=layer.num_experts,
            torch_dtype=layer.param_dtype,
            sublayer_name=sublayer_name,
            tensors=tensors,
        )
        _replace_humming_parameters(layer, tensors, sublayer_name)

        # preprocess weight for inference
        HummingMethod.transform_humming_layer(layer, sublayer_name=sublayer_name)

    def create_moe_runner(
        self,
        layer: torch.nn.Module,
        moe_runner_config: MoeRunnerConfig,
    ):
        moe_runner_backend = get_moe_runner_backend()
        if not (moe_runner_backend.is_auto() or moe_runner_backend.is_humming()):
            raise ValueError(
                "Humming quantization for MoE only supports "
                f"moe_runner_backend='auto' or 'humming', got "
                f"{moe_runner_backend.value!r}."
            )
        self.runner = MoeRunner(MoeRunnerBackend.HUMMING, moe_runner_config)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: "DispatchOutput",
    ) -> "CombineInput":
        from sglang.srt.layers.moe.moe_runner.humming import HummingMoeQuantInfo

        quant_info = HummingMoeQuantInfo(layer=layer)
        return self.runner.run(dispatch_output, quant_info)
