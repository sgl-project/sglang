# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch group-wise online weight-only INT8/INT4 quantization.

Weights load in BF16/FP16 and quantize incrementally as each logical linear
layer completes loading (when paired with streaming online-quant loading),
keeping peak memory near the quantized footprint on unified-memory Apple MPS,
CUDA, and CPU hosts without custom kernels.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch.nn import Parameter

from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase as DiffusionLinearBase,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    LinearMethodBase,
    UnquantizedLinearMethod,
    apply_unquantized_linear,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs
from sglang.srt.layers.linear import LinearBase as SrtLinearBase
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod as SrtUnquantizedLinearMethod,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.utils.common import copy_or_rebind_param

logger = logging.getLogger(__name__)

SUPPORTED_WEIGHT_ONLY_GROUP_SIZES: tuple[int, ...] = (32, 64, 128, 256)
DEFAULT_WEIGHT_ONLY_GROUP_SIZE: int = 128
WEIGHT_ONLY_ONLINE_METHODS: frozenset[str] = frozenset({"int8_wo", "int4_wo"})
_SCALE_EPS: float = 1e-8
_SUPPORTED_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)


def validate_weight_only_group_size(group_size: int | None) -> int:
    """Validate and resolve the group size along the input feature axis."""
    if group_size is None:
        return DEFAULT_WEIGHT_ONLY_GROUP_SIZE
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(
            f"--quantization-group-size must be an integer in "
            f"{SUPPORTED_WEIGHT_ONLY_GROUP_SIZES}, got {group_size!r}"
        )
    if group_size not in SUPPORTED_WEIGHT_ONLY_GROUP_SIZES:
        raise ValueError(
            f"Unsupported --quantization-group-size={group_size}; "
            f"expected one of {SUPPORTED_WEIGHT_ONLY_GROUP_SIZES}"
        )
    return group_size


def validate_weight_only_platform(method_name: str) -> None:
    """Ensure the active platform is supported by weight-only online quantization."""
    if (
        current_platform.is_mps()
        or current_platform.is_cuda()
        or current_platform.is_cpu()
    ):
        return
    raise ValueError(
        f"{method_name!r} weight-only online quantization is only supported on "
        "MPS, CUDA, and CPU"
    )


def _dequant_compute_dtype(output_dtype: torch.dtype) -> torch.dtype:
    # INT8 [-128, 127] and biased INT4 [-8, 7] represent exact integers in BF16
    # with an FP32-width exponent range, halving temporary activation-side
    # dequant memory on unified-memory MPS; FP16 uses FP32 to preserve subnormals.
    if output_dtype == torch.bfloat16:
        return torch.bfloat16
    return torch.float32


def quantize_weight_int8_groupwise(
    weight: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-wise INT8 quantization along dim 1.

    Returns ``(qweight_int8 [out, in], scale_fp32 [out, in // group_size])``.
    """
    if weight.ndim != 2:
        raise ValueError(
            f"Expected 2D weight tensor for int8_wo quantization, got shape {tuple(weight.shape)}"
        )
    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(
            f"Weight input dimension {in_features} is not divisible by "
            f"group_size={group_size}"
        )
    n_groups = in_features // group_size
    w = weight.float().reshape(out_features, n_groups, group_size)
    scale = (w.abs().amax(dim=-1) / 127.0).clamp_min(_SCALE_EPS)
    q = torch.round(w / scale.unsqueeze(-1)).clamp(-128, 127).to(torch.int8)
    return q.reshape(out_features, in_features).contiguous(), scale.contiguous()


def dequantize_weight_int8_groupwise(
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize INT8 group-wise weights into ``output_dtype``."""
    out_features, in_features = qweight.shape
    n_groups = in_features // group_size
    compute_dtype = _dequant_compute_dtype(output_dtype)
    # Convert scales unconditionally because component residency casting may have
    # moved module parameters to the model compute dtype (e.g. bfloat16).
    scale = weight_scale.to(compute_dtype).reshape(out_features, n_groups, 1)
    dequant = (
        qweight.reshape(out_features, n_groups, group_size).to(compute_dtype) * scale
    )
    return dequant.reshape(out_features, in_features).to(output_dtype)


def quantize_weight_int4_groupwise(
    weight: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-wise INT4 quantization packed as ``uint8`` along dim 1.

    Two consecutive values along ``in_features`` are packed per byte with an
    unsigned +8 bias: ``low_nibble | (high_nibble << 4)``.
    Returns ``(packed_uint8 [out, in // 2], scale_fp32 [out, in // group_size])``.
    """
    if weight.ndim != 2:
        raise ValueError(
            f"Expected 2D weight tensor for int4_wo quantization, got shape {tuple(weight.shape)}"
        )
    out_features, in_features = weight.shape
    if in_features % group_size != 0 or group_size % 2 != 0:
        raise ValueError(
            f"Weight input dimension {in_features} and group_size={group_size} "
            "must be even and divisible for int4_wo quantization"
        )
    n_groups = in_features // group_size
    w = weight.float().reshape(out_features, n_groups, group_size)
    scale = (w.abs().amax(dim=-1) / 7.0).clamp_min(_SCALE_EPS)
    q = torch.round(w / scale.unsqueeze(-1)).clamp(-8, 7).to(torch.int16)
    u = (q + 8).to(torch.uint8).reshape(out_features, in_features)
    low = u[:, 0::2]
    high = u[:, 1::2]
    packed = (low | (high << 4)).contiguous()
    return packed, scale.contiguous()


def dequantize_weight_int4_groupwise(
    packed_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack and dequantize ``uint8`` INT4 group-wise weights into ``output_dtype``."""
    out_features, packed_in = packed_weight.shape
    in_features = packed_in * 2
    n_groups = in_features // group_size
    low = packed_weight & 0x0F
    high = packed_weight >> 4
    unpacked = torch.stack((low, high), dim=-1).reshape(
        out_features, n_groups, group_size
    )
    compute_dtype = _dequant_compute_dtype(output_dtype)
    # Cast unsigned nibbles to floating point before subtracting the +8 zero point
    # to avoid unsigned underflow.
    scale = weight_scale.to(compute_dtype).reshape(out_features, n_groups, 1)
    dequant = (unpacked.to(compute_dtype) - 8.0) * scale
    return dequant.reshape(out_features, in_features).to(output_dtype)


class WeightOnlyIntLinearMethod(LinearMethodBase):
    """Linear method that stores group-wise INT8/INT4 weights and dequantizes on apply."""

    def __init__(self, quant_config: _WeightOnlyIntConfigBase) -> None:
        self.quant_config = quant_config
        self.bits = quant_config.bits
        self.group_size = quant_config.group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        if params_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"int{self.bits}_wo only supports bfloat16 or float16 parameters, "
                f"got {params_dtype}"
            )
        if input_size_per_partition % self.group_size != 0:
            raise ValueError(
                f"Layer {getattr(layer, 'prefix', '<linear>')} has input partition "
                f"{input_size_per_partition}, which is not divisible by "
                f"group_size={self.group_size} for int{self.bits}_wo"
            )
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight, extra_weight_attrs)
        layer.register_parameter("weight", weight)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight
        expected_dtype = torch.int8 if self.bits == 8 else torch.uint8
        if (
            weight.dtype == expected_dtype
            and getattr(layer, "weight_scale", None) is not None
        ):
            return
        if weight.is_meta:
            return
        if weight.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"int{self.bits}_wo requires bfloat16 or float16 loaded weights, "
                f"got {weight.dtype}"
            )
        if self.bits == 8:
            qweight, scale = quantize_weight_int8_groupwise(
                weight.data, self.group_size
            )
        else:
            qweight, scale = quantize_weight_int4_groupwise(
                weight.data, self.group_size
            )
        copy_or_rebind_param(layer, "weight", qweight)
        copy_or_rebind_param(layer, "weight_scale", scale)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.is_cuda and torch.is_autocast_enabled():
            output_dtype = torch.get_autocast_dtype("cuda")
        else:
            output_dtype = x.dtype
        if output_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"int{self.bits}_wo only supports bfloat16 or float16 activations, "
                f"got {output_dtype}"
            )
        if self.bits == 8:
            weight = dequantize_weight_int8_groupwise(
                layer.weight,
                layer.weight_scale,
                self.group_size,
                output_dtype,
            )
        else:
            weight = dequantize_weight_int4_groupwise(
                layer.weight,
                layer.weight_scale,
                self.group_size,
                output_dtype,
            )
        if (
            bias is not None
            and x.device.type != "mps"
            and bias.dtype != weight.dtype
            and not (x.is_cuda and torch.is_autocast_enabled())
        ):
            bias = bias.to(weight.dtype)
        return apply_unquantized_linear(x, weight, bias)


class _WeightOnlyIntConfigBase(QuantizationConfig):
    """Shared config contract for online INT8/INT4 weight-only quantization."""

    bits: int
    quantize_weights_on_load: bool = True
    supports_fsdp: bool = False
    supports_quantized_cpu_load: bool = True
    supports_srt_linear_layers: bool = True

    def __init__(
        self,
        ignored_layers: list[str] | None = None,
        group_size: int | None = None,
        packed_modules_mapping: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__()
        validate_weight_only_platform(self.get_name())
        self.group_size = validate_weight_only_group_size(group_size)
        self.ignored_layers = list(ignored_layers) if ignored_layers else []
        self.packed_modules_mapping = (
            dict(packed_modules_mapping) if packed_modules_mapping else {}
        )
        self.selected: set[str] = set()
        self._seen_linears: int = 0
        self._skipped_ignored: list[str] = []
        self._skipped_unaligned: list[tuple[str, int]] = []

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> _WeightOnlyIntConfigBase:
        return cls(
            ignored_layers=cls.get_from_keys_or(config, ["ignored_layers"], None),
            group_size=cls.get_from_keys_or(config, ["group_size"], None),
        )

    def supports_input_partition(
        self, prefix: str, input_size_per_partition: int
    ) -> bool:
        del prefix
        return input_size_per_partition % self.group_size == 0

    @staticmethod
    def _unquantized_method_for(layer: torch.nn.Module) -> QuantizeMethodBase:
        if isinstance(layer, SrtLinearBase):
            return SrtUnquantizedLinearMethod()
        return UnquantizedLinearMethod()

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if not isinstance(layer, (DiffusionLinearBase, SrtLinearBase)):
            return None
        self._seen_linears += 1
        if is_layer_skipped(
            prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
        ):
            self._skipped_ignored.append(prefix)
            return self._unquantized_method_for(layer)
        input_size = getattr(layer, "input_size", None)
        if input_size is not None and input_size % self.group_size != 0:
            self._skipped_unaligned.append((prefix, int(input_size)))
            return self._unquantized_method_for(layer)
        self.selected.add(prefix)
        return WeightOnlyIntLinearMethod(self)

    def log_skipped_summary(self, component_name: str = "model") -> None:
        """Log edge layers skipped because global input_size mismatches group_size."""
        if not self._skipped_unaligned:
            return
        preview = ", ".join(
            f"{prefix} (in={size})" for prefix, size in self._skipped_unaligned[:5]
        )
        suffix = (
            f", ... (+{len(self._skipped_unaligned) - 5} more)"
            if len(self._skipped_unaligned) > 5
            else ""
        )
        logger.info(
            "%s quantization (group_size=%d) for %s kept %d unaligned edge "
            "layer(s) unquantized: %s%s",
            self.get_name(),
            self.group_size,
            component_name,
            len(self._skipped_unaligned),
            preview,
            suffix,
        )

    def validate_has_quantized_layers(self, component_name: str = "model") -> None:
        """Fail fast when zero layers qualified for weight-only quantization."""
        self.log_skipped_summary(component_name)
        if not self.selected:
            raise ValueError(
                f"{self.get_name()} (group_size={self.group_size}) matched 0 "
                f"quantizable linear layers for {component_name!r} "
                f"(seen={self._seen_linears}, ignored={len(self._skipped_ignored)}, "
                f"unaligned={len(self._skipped_unaligned)})"
            )


class Int8WeightOnlyConfig(_WeightOnlyIntConfigBase):
    """Online group-wise symmetric INT8 weight-only quantization config."""

    bits: int = 8

    @classmethod
    def get_name(cls) -> str:
        return "int8_wo"


class Int4WeightOnlyConfig(_WeightOnlyIntConfigBase):
    """Online group-wise symmetric INT4 weight-only quantization config."""

    bits: int = 4

    @classmethod
    def get_name(cls) -> str:
        return "int4_wo"


__all__ = [
    "DEFAULT_WEIGHT_ONLY_GROUP_SIZE",
    "Int4WeightOnlyConfig",
    "Int8WeightOnlyConfig",
    "SUPPORTED_WEIGHT_ONLY_GROUP_SIZES",
    "WEIGHT_ONLY_ONLINE_METHODS",
    "WeightOnlyIntLinearMethod",
    "dequantize_weight_int4_groupwise",
    "dequantize_weight_int8_groupwise",
    "quantize_weight_int4_groupwise",
    "quantize_weight_int8_groupwise",
    "validate_weight_only_group_size",
    "validate_weight_only_platform",
]
