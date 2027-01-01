# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.marlin_utils import (
    check_marlin_supported,
    check_marlin_supports_layer,
    check_moe_marlin_supports_layer,
    verify_marlin_supported,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import (
    _FALLBACK_FUSED_SHARDS,
    get_scalar_types,
)

from .schemes import (
    AWQAscendLinearScheme,
    AWQAscendMoEScheme,
    AWQIntelAMXLinearScheme,
    AWQIntelAMXMoEScheme,
    AWQLinearScheme,
    AWQMarlinLinearScheme,
    AWQMoEScheme,
    AWQXPULinearScheme,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

from sglang.srt.utils import is_cuda, is_hip, is_npu, is_xpu

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_npu = is_npu()

if not (_is_cuda or _is_hip or _is_xpu or _is_npu):
    warnings.warn(f"Only CUDA, HIP and XPU support AWQ currently.")

logger = logging.getLogger(__name__)


ScalarType, scalar_types = get_scalar_types()


def _names_module(entry: str, path: str) -> bool:
    # Substring match that ends on a module boundary: "mlp.gate" names
    # "mlp.gate" but not "mlp.gate_proj", and "layers.1" not "layers.12".
    start = path.find(entry)
    while start != -1:
        end = start + len(entry)
        if end == len(path) or path[end] == "." or entry.endswith("."):
            return True
        start = path.find(entry, start + 1)
    return False


def _names_whole_module(entry: str, path: str) -> bool:
    # Like _names_module, but also starting on a boundary: "v_proj" does not
    # name "qkv_proj", while "self_attn.qkv_proj" and "visual" still do.
    start = path.find(entry)
    while start != -1:
        if (start == 0 or path[start - 1] == "." or entry.startswith(".")) and (
            _names_module(entry, path[start:])
        ):
            return True
        start = path.find(entry, start + 1)
    return False


def _fused_layer_shard_paths(
    quant_config: QuantizationConfig, prefix: str
) -> Optional[List[str]]:
    proj_name = prefix.rsplit(".", 1)[-1]
    leaf, scoped = {}, {}
    for key, shards in (quant_config.packed_modules_mapping or {}).items():
        if not isinstance(shards, (list, tuple)):
            continue
        # Gemma3n writes its keys and shards with a leading dot.
        key = key.lstrip(".")
        (scoped if "." in key else leaf)[key] = [s.lstrip(".") for s in shards]

    # A dotted key scopes a fusion to the paths ending in it (Qwen2.5-VL's
    # text self_attn.qkv_proj, Gemma 4 K=V layers); the longest match wins.
    matches = [k for k in scoped if prefix == k or prefix.endswith("." + k)]
    if matches:
        key = max(matches, key=len)
        parent = prefix[: len(prefix) - len(key)]
        return [parent + shard for shard in scoped[key]]

    if proj_name in leaf:
        shards = leaf[proj_name]
    elif any(k.rsplit(".", 1)[-1] == proj_name for k in scoped):
        # Scoped elsewhere only, so here it is one tensor (Qwen2.5-VL vision).
        return None
    else:
        shards = _FALLBACK_FUSED_SHARDS.get(proj_name)
        if shards is None:
            return None
    parent = prefix[: -len(proj_name)]
    return [parent + shard for shard in shards]


def _strip_language_model_wrapper(name: str) -> str:
    """Normalize the ``model.language_model.`` checkpoint prefix to ``model.``.

    The weight loader remaps ``model.language_model.`` -> ``model.`` (see the
    model's ``orig_to_new_prefix``), but the quantization exclusion list from
    the checkpoint still carries the wrapped names. Normalize both sides so
    per-layer entries such as ``model.language_model.layers.0.mlp.gate_proj``
    still match SGLang's module prefix ``model.layers.0.mlp.gate_up_proj``.
    """
    for wrapper in ("model.language_model.", "language_model."):
        if name.startswith(wrapper):
            return "model." + name[len(wrapper) :]
    return name


def is_layer_skipped_awq(
    prefix: str,
    *,
    modules_to_not_convert: List[str],
    quant_config: QuantizationConfig,
) -> bool:
    prefix = _strip_language_model_wrapper(prefix)
    modules_to_not_convert = [
        _strip_language_model_wrapper(module_name)
        for module_name in modules_to_not_convert
    ]
    shard_paths = _fused_layer_shard_paths(quant_config, prefix)
    # A mapping back to the layer itself (ChatGLM's dense_h_to_4h) is one
    # tensor: keep AutoAWQ's plain substring match, so "mlp.dense_" covers it.
    if not shard_paths or shard_paths == [prefix]:
        return any(module_name in prefix for module_name in modules_to_not_convert)

    # The list names checkpoint shards (self_attn.q_proj), not SGLang's fused
    # layer (self_attn.qkv_proj). An entry that matches the fused layer only
    # through a shard name (v_proj in kv_proj) must not decide for all shards.
    for module_name in modules_to_not_convert:
        if _names_whole_module(module_name, prefix) and not any(
            _names_module(module_name, p) for p in shard_paths
        ):
            return True

    shard_not_converted = {
        path: any(_names_module(m, path) for m in modules_to_not_convert)
        for path in shard_paths
    }
    if all(shard_not_converted.values()):
        return True
    if any(shard_not_converted.values()):
        raise ValueError(
            f"AWQ modules_to_not_convert lists only some shards of the fused "
            f"layer {prefix} ({shard_not_converted}). All shards of a fused "
            "layer must have the same precision."
        )
    return False


class AWQConfig(QuantizationConfig):
    """Config class for AWQ.

    Reference: https://arxiv.org/abs/2306.00978
    """

    def __init__(
        self,
        weight_bits: int,
        group_size: int,
        zero_point: bool,
        modules_to_not_convert: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self.weight_bits = weight_bits
        self.group_size = group_size
        self.zero_point = zero_point
        self.modules_to_not_convert = modules_to_not_convert or []

        if self.weight_bits != 4:
            raise ValueError(
                "Currently, only 4-bit weight quantization is supported for "
                f"AWQ, but got {self.weight_bits} bits."
            )
        self.pack_factor = 32 // self.weight_bits

    def __repr__(self) -> str:
        return (
            f"AWQConfig(weight_bits={self.weight_bits}, "
            f"group_size={self.group_size}, "
            f"zero_point={self.zero_point}, "
            f"modules_to_not_convert={self.modules_to_not_convert})"
        )

    def get_scaled_act_names(self) -> List[str]:
        return []

    def get_name(self) -> str:
        return "awq"

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16] if not _is_npu else [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        # The AWQ kernel only supports Turing or newer GPUs.
        if _is_npu:
            raise NotImplementedError(
                'NPU hardware does not support "get_min_capability" feature.'
            )
        else:
            return 75

    @staticmethod
    def get_config_filenames() -> List[str]:
        return [
            "quant_config.json",  # E.g., casperhansen/vicuna-7b-v1.5-awq
            # E.g., abhinavkulkarni/mosaicml-mpt-7b-instruct-w4-g128-awq
            "quantize_config.json",
        ]

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> AWQConfig:
        weight_bits = cls.get_from_keys(config, ["w_bit", "bits"])
        group_size = cls.get_from_keys(config, ["q_group_size", "group_size"])
        zero_point = cls.get_from_keys(config, ["zero_point"])
        modules_to_not_convert = cls.get_from_keys_or(
            config, ["modules_to_not_convert"], None
        )
        quant_config = cls(weight_bits, group_size, zero_point, modules_to_not_convert)
        quant_config.update_packed_modules_mapping(
            cls.get_from_keys_or(config, ["packed_modules_mapping"], None) or {}
        )
        return quant_config

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[LinearMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if _is_npu:
            if isinstance(layer, LinearBase):
                if is_layer_skipped_awq(
                    prefix,
                    modules_to_not_convert=self.modules_to_not_convert,
                    quant_config=self,
                ):
                    return UnquantizedLinearMethod()
                layer.scheme = self.get_linear_scheme(layer)
                return AWQLinearMethod(self)
            elif isinstance(layer, FusedMoE):
                if is_layer_skipped_awq(
                    prefix,
                    modules_to_not_convert=self.modules_to_not_convert,
                    quant_config=self,
                ):
                    return None
                layer.scheme = self.get_moe_scheme(layer)
                return AWQMoEMethod(self)
            return None

        if isinstance(layer, LinearBase):
            if is_layer_skipped_awq(
                prefix,
                modules_to_not_convert=self.modules_to_not_convert,
                quant_config=self,
            ):
                return UnquantizedLinearMethod()
            layer.scheme = self.get_linear_scheme(layer)
            return AWQLinearMethod(self)
        return None

    def get_linear_scheme(self, layer: torch.nn.Module):
        assert isinstance(layer, LinearBase)
        # TODO: move platform-specific AWQ scheme selection into the platform
        # plugin factory once quantization hooks are available there.
        if _is_npu:
            return AWQAscendLinearScheme(self)
        return AWQLinearScheme(self)

    def get_moe_scheme(self, layer: torch.nn.Module):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        assert isinstance(layer, FusedMoE)
        # This is currently only reached by the NPU path in get_quant_method.
        if _is_npu:
            return AWQAscendMoEScheme(self)
        raise NotImplementedError("AWQConfig only supports MoE scheme on NPU.")


class AWQCPUConfig(AWQConfig):
    """CPU Config class for AWQ, inherit from AWQConfig"""

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[LinearMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, LinearBase):
            if is_layer_skipped_awq(
                prefix,
                modules_to_not_convert=self.modules_to_not_convert,
                quant_config=self,
            ):
                return UnquantizedLinearMethod()
            layer.scheme = self.get_linear_scheme(layer)
            return AWQLinearMethod(self)
        elif isinstance(layer, FusedMoE):
            if is_layer_skipped_awq(
                prefix,
                modules_to_not_convert=self.modules_to_not_convert,
                quant_config=self,
            ):
                return None
            layer.scheme = self.get_moe_scheme(layer)
            return AWQMoEMethod(self)
        return None

    def get_linear_scheme(self, layer: torch.nn.Module):
        from sglang.srt.layers.linear import LinearBase

        assert isinstance(layer, LinearBase)
        return AWQIntelAMXLinearScheme(self)

    def get_moe_scheme(self, layer: torch.nn.Module):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        assert isinstance(layer, FusedMoE)
        return AWQIntelAMXMoEScheme(self)


class AWQXPUConfig(AWQConfig):
    """AWQ int4 dense linear on Intel XPU.

    Lowers to torch's native ``_weight_int4pack_mm_with_scales_and_zeros`` op.
    """

    @classmethod
    def from_config(cls, config):
        obj = super().from_config(config)
        obj.full_config = config
        return obj

    def get_supported_act_dtypes(self) -> List[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[LinearMethodBase]:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, FusedMoE):
            from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config
            from sglang.srt.layers.quantization.unquant import (
                UnquantizedFusedMoEMethod,
            )

            if is_layer_skipped_awq(
                prefix,
                modules_to_not_convert=self.modules_to_not_convert,
                quant_config=self,
            ):
                return UnquantizedFusedMoEMethod()
            experts = [
                f"{prefix}.{expert}.{proj}"
                for expert in range(getattr(layer, "num_experts", None) or 1)
                for proj in ("gate_proj", "up_proj", "down_proj")
            ]
            if any(
                _names_module(entry, name)
                for entry in self.modules_to_not_convert
                for name in experts
            ):
                raise NotImplementedError(
                    f"AWQ MoE layer '{prefix}' leaves only some experts unquantized "
                    "(modules_to_not_convert), which is not supported on XPU."
                )
            if self.group_size <= 0:
                raise NotImplementedError(
                    f"AWQ MoE with group_size={self.group_size} is not supported "
                    "on XPU."
                )
            moe_config = {
                **self.full_config,
                "bits": self.weight_bits,
                "group_size": self.group_size,
                "zero_point": self.zero_point,
            }
            return MoeWNA16Config(
                "awq",
                self.weight_bits,
                self.group_size,
                self.zero_point,
                False,
                [],
                moe_config,
            ).get_quant_method(layer, prefix)
        return super().get_quant_method(layer, prefix)

    def get_linear_scheme(self, layer: torch.nn.Module):
        from sglang.srt.layers.linear import LinearBase

        assert isinstance(layer, LinearBase)
        return AWQXPULinearScheme(self)


class AWQMarlinConfig(QuantizationConfig):
    """Config class for AWQ Marlin"""

    # num_bits -> type
    TYPE_MAP = {
        4: scalar_types.uint4,
        8: scalar_types.uint8,
    }

    def __init__(
        self,
        weight_bits: int,
        group_size: int,
        zero_point: bool,
        lm_head_quantized: bool,
        modules_to_not_convert: Optional[list[str]],
        full_config: dict[str, Any],
    ) -> None:
        super().__init__()
        if _is_hip:
            warnings.warn(f"HIP does not support fused_marlin_moe currently.")
        self.pack_factor = 32 // weight_bits  # packed into int32
        self.group_size = group_size
        self.zero_point = zero_point
        self.lm_head_quantized = lm_head_quantized
        self.weight_bits = weight_bits
        self.modules_to_not_convert = modules_to_not_convert or []
        self.full_config = full_config

        if self.weight_bits not in self.TYPE_MAP:
            raise ValueError(
                f"Unsupported num_bits = {self.weight_bits}. "
                f"Supported num_bits = {self.TYPE_MAP.keys()}"
            )

        self.quant_type = self.TYPE_MAP[self.weight_bits]

        verify_marlin_supported(
            self.quant_type, group_size=self.group_size, has_zp=self.zero_point
        )

    def __repr__(self) -> str:
        return (
            f"AWQMarlinConfig(quant_type={self.quant_type}, "
            f"group_size={self.group_size}, "
            f"zero_point={self.zero_point}, "
            f"lm_head_quantized={self.lm_head_quantized}, "
            f"modules_to_not_convert={self.modules_to_not_convert})"
        )

    def get_scaled_act_names(self) -> List[str]:
        return []

    @classmethod
    def get_name(cls) -> str:
        return "awq_marlin"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["quantize_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> AWQMarlinConfig:
        weight_bits = cls.get_from_keys(config, ["bits"])
        group_size = cls.get_from_keys(config, ["group_size"])
        zero_point = cls.get_from_keys(config, ["zero_point"])
        lm_head_quantized = cls.get_from_keys_or(config, ["lm_head"], default=False)
        modules_to_not_convert = cls.get_from_keys_or(
            config, ["modules_to_not_convert"], None
        )
        quant_config = cls(
            weight_bits,
            group_size,
            zero_point,
            lm_head_quantized,
            modules_to_not_convert,
            config,
        )
        quant_config.update_packed_modules_mapping(
            cls.get_from_keys_or(config, ["packed_modules_mapping"], None) or {}
        )
        return quant_config

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant) -> Optional[str]:
        can_convert = cls.is_awq_marlin_compatible(hf_quant_cfg)
        is_valid_user_quant = (
            user_quant is None or user_quant == "marlin" or user_quant == "awq_marlin"
        )

        if can_convert and is_valid_user_quant:
            msg = (
                "The model is convertible to {} during runtime."
                " Using {} kernel.".format(cls.get_name(), cls.get_name())
            )
            logger.info(msg)
            return cls.get_name()

        if can_convert and user_quant == "awq":
            logger.info(
                "Detected that the model can run with awq_marlin"
                ", however you specified quantization=awq explicitly,"
                " so forcing awq. Use quantization=awq_marlin for"
                " faster inference"
            )
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        if isinstance(layer, LinearBase) or (
            isinstance(layer, ParallelLMHead) and self.lm_head_quantized
        ):
            if is_layer_skipped_awq(
                prefix,
                modules_to_not_convert=self.modules_to_not_convert,
                quant_config=self,
            ):
                return UnquantizedLinearMethod()
            # Check if the layer is supported by AWQMarlin.
            if not check_marlin_supports_layer(layer, self.group_size):
                logger.warning_once(
                    "Layer '%s' is not supported by AWQMarlin. Falling back to unoptimized AWQ kernels.",  # noqa: E501
                    prefix,
                )
                return AWQConfig.from_config(self.full_config).get_quant_method(
                    layer, prefix
                )
            layer.scheme = self.get_linear_scheme(layer)
            return AWQLinearMethod(self)
        elif isinstance(layer, FusedMoE):
            if is_layer_skipped_awq(
                prefix,
                modules_to_not_convert=self.modules_to_not_convert,
                quant_config=self,
            ):
                return None
            from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config

            if not check_moe_marlin_supports_layer(
                layer, self.group_size, auto_only=True
            ):
                logger.warning_once(
                    f"Layer '{prefix}' is not supported by AWQMoeMarlin. "
                    "Falling back to Moe WNA16 kernels."
                )
                return MoeWNA16Config.from_config(self.full_config).get_quant_method(
                    layer, prefix
                )
            layer.scheme = self.get_moe_scheme(layer)
            return AWQMoEMethod(self)
        return None

    def get_linear_scheme(self, layer: torch.nn.Module):
        return AWQMarlinLinearScheme(self)

    def get_moe_scheme(self, layer: torch.nn.Module):
        return AWQMoEScheme(self)

    @classmethod
    def is_awq_marlin_compatible(cls, quant_config: dict[str, Any]):
        # Extract data from quant config.
        quant_method = quant_config.get("quant_method", "").lower()
        num_bits = quant_config.get("bits")
        group_size = quant_config.get("group_size")
        zero_point = quant_config.get("zero_point")

        if not _is_cuda:
            return False

        if quant_method != "awq":
            return False

        # If we cannot find the info needed in the config, cannot convert.
        if num_bits is None or group_size is None or zero_point is None:
            return False

        if num_bits not in cls.TYPE_MAP:
            return False

        return check_marlin_supported(
            quant_type=cls.TYPE_MAP[num_bits], group_size=group_size, has_zp=zero_point
        )


class AWQLinearMethod(LinearMethodBase):
    """Linear method for AWQ.

    Args:
        quant_config: The AWQ quantization config.
    """

    def __init__(self, quant_config: AWQConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.scheme.create_weights(
            layer=layer,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            input_size=input_size,
            output_size=output_size,
            params_dtype=params_dtype,
            weight_loader=weight_loader,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.scheme.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return layer.scheme.apply_weights(layer, x, bias)


class AWQMoEMethod(FusedMoEMethodBase):
    def __init__(self, quant_config: AWQMarlinConfig):
        self.quant_config = quant_config
        self.quant_type = scalar_types.uint4
        if self.quant_config.weight_bits != 4:
            raise ValueError("AWQMoEMethod only supports 4bit now.")

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        layer.scheme.create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.scheme.process_weights_after_loading(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        layer.scheme.create_moe_runner(layer, moe_runner_config)

    def get_moe_runner_backend(self, layer):
        return layer.scheme.get_moe_runner_backend(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        return layer.scheme.apply_weights(layer, dispatch_output)
