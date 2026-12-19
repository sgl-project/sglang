# SPDX-License-Identifier: Apache-2.0
"""Comfy per-layer FP8 checkpoint support."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    Fp8Config,
    Fp8LinearMethod,
)
from sglang.multimodal_gen.runtime.models.parameter import (
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs
from sglang.srt.layers.quantization.fp8_utils import can_auto_enable_marlin_fp8

logger = logging.getLogger(__name__)


class ComfyFullPrecisionFp8LinearMethod(LinearMethodBase):
    """Keep FP8 storage but honor Comfy's full-precision matmul marker."""

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        if len(output_partition_sizes) != 1:
            raise ValueError(
                "Comfy full_precision_matrix_mult does not support fused linears"
            )
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_partition_sizes[0]
        layer.orig_dtype = params_dtype
        weight = ModelWeightParameter(
            data=torch.empty(
                output_partition_sizes[0],
                input_size_per_partition,
                dtype=torch.float8_e4m3fn,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)
        weight_scale = PerTensorScaleParameter(
            data=torch.empty(1, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        layer.weight = nn.Parameter(layer.weight.data, requires_grad=False)
        layer.weight_scale = nn.Parameter(layer.weight_scale.data, requires_grad=False)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Comfy's marker disables quantized GEMM for this layer. Materialize one
        # compute-dtype matrix per call so the checkpoint's FP8 residency benefit
        # is retained instead of permanently expanding every fc2 weight to BF16.
        weight = layer.weight.to(dtype=x.dtype)
        weight.mul_(layer.weight_scale[0].to(dtype=x.dtype))
        return F.linear(x, weight, bias)


class ComfyLegacyFp8LinearMethod(Fp8LinearMethod):
    """FP8 weights in the layout ComfyUI wrote before ``comfy_quant`` metadata.

    ``fp8_scaled`` files store one dequantization scale per weight as
    ``<layer>.scale_weight``; plain ``fp8_e4m3fn`` files store none, so the
    scale is one. The scale is registered under the checkpoint's own name so
    the regular weight loader fills it, then handed back as ``weight_scale``.
    """

    def __init__(self, quant_config: Fp8Config, has_scale: bool) -> None:
        super().__init__(quant_config)
        self.has_scale = has_scale

    def create_weights(self, layer: nn.Module, *args: Any, **kwargs: Any) -> None:
        super().create_weights(layer, *args, **kwargs)
        if self.has_scale:
            layer.register_parameter(
                "scale_weight", layer._parameters.pop("weight_scale")
            )
        else:
            set_weight_attrs(layer.weight_scale, {"missing_param_init": "ones"})

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if self.has_scale:
            layer.register_parameter(
                "weight_scale", layer._parameters.pop("scale_weight")
            )
        super().process_weights_after_loading(layer)


class ComfyFp8Config(QuantizationConfig):
    """Dispatch each Linear according to its serialized ``comfy_quant`` marker."""

    checkpoint_uses_native_qkv_layout = True

    def __init__(
        self,
        layer_markers: dict[str, dict[str, Any]],
        dequant_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.layer_markers = layer_markers
        self.selected: list[str] = []
        # Set when the device has no FP8 GEMM: every layer then takes the
        # dequantized weights comfy_legacy_fp8_weights materializes.
        self.dequant_dtype = dequant_dtype
        # Checkpoint -> runtime prefix of each FP8 layer in a file that predates
        # comfy_quant metadata; set by build_comfy_legacy_fp8_config.
        self.legacy_runtime_prefixes: dict[str, str] | None = None
        self._fp8_configs = {
            activation_scheme: Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme=activation_scheme,
            )
            for activation_scheme in ("static", "dynamic")
        }

        unsupported = {
            prefix: marker.get("format")
            for prefix, marker in layer_markers.items()
            if marker.get("format") != "float8_e4m3fn"
        }
        if unsupported:
            raise ValueError(f"Unsupported Comfy FP8 layer formats: {unsupported}")

    @classmethod
    def get_name(cls) -> str:
        return "comfy_fp8"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return Fp8Config.get_supported_act_dtypes()

    @classmethod
    def get_min_capability(cls) -> int:
        return Fp8Config.get_min_capability()

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ComfyFp8Config:
        raise ValueError(
            "ComfyFp8Config must be constructed from safetensors layer markers"
        )

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        marker = self.layer_markers.get(prefix)
        if marker is None or self.dequant_dtype is not None:
            return UnquantizedLinearMethod()
        self.selected.append(prefix)
        if marker.get("full_precision_matrix_mult", False):
            return ComfyFullPrecisionFp8LinearMethod()
        activation_scheme = marker.get("_activation_scheme", "static")
        legacy_scale = marker.get("_legacy_scale")
        if legacy_scale is not None:
            return ComfyLegacyFp8LinearMethod(
                self._fp8_configs[activation_scheme], has_scale=legacy_scale
            )
        return Fp8LinearMethod(self._fp8_configs[activation_scheme])


_OTHER_FORMAT_SUFFIXES = (".weight_scale", ".input_scale", ".comfy_quant")
# ComfyUI saves a whole-model checkpoint's DiT tensors under this prefix.
_COMFY_DIT_PREFIX = "model.diffusion_model."

_FP8_PROBE_EXTENT = 16


@lru_cache(maxsize=1)
def _scaled_mm_fp8_supported() -> bool:
    """Whether this device runs an FP8 GEMM through ``torch._scaled_mm``.

    RDNA parts such as gfx1151 expose no FP8 matrix core, so the operator that
    ``Fp8LinearMethod`` applies raises on first use, after the whole checkpoint
    is already resident. Probing once at load time keeps that failure out of the
    denoising loop and lets the checkpoint be decoded instead.
    """
    if not torch.cuda.is_available():
        return False
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        a = torch.zeros(
            _FP8_PROBE_EXTENT,
            _FP8_PROBE_EXTENT,
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        b = torch.zeros(
            _FP8_PROBE_EXTENT,
            _FP8_PROBE_EXTENT,
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        one = torch.ones(1, dtype=torch.float32, device=device)
        torch._scaled_mm(a, b.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
    except torch.OutOfMemoryError:
        # A tiny probe must not turn memory pressure into a permanent BF16
        # fallback, which would then make the allocation problem worse.
        raise
    except Exception:
        return False
    return True


def _marlin_fp8_supported() -> bool:
    """Whether Fp8LinearMethod can preserve FP8 weights through Marlin."""
    if not current_platform.is_cuda():
        return False
    return get_bool_env_var("SGLANG_FORCE_FP8_MARLIN") or can_auto_enable_marlin_fp8()


def _comfy_fp8_gemm_supported() -> bool:
    """Whether this device has a usable FP8 path for legacy Comfy layers."""
    return _marlin_fp8_supported() or _scaled_mm_fp8_supported()


def build_comfy_legacy_fp8_config(
    tensor_dtypes: dict[str, str], param_names_mapping: dict
) -> ComfyFp8Config | None:
    """Recognize an undeclared ComfyUI FP8 file from its tensor names and dtypes.

    ``tensor_dtypes`` maps checkpoint keys to safetensors dtype strings. Layer
    markers are keyed by runtime module prefix, so checkpoint names (for
    example the original Wan ``blocks.0.self_attn.q``) are mapped first.
    Returns None when no FP8 weight is present, or when the file carries scale
    tensors of another format (``weight_scale``, ``input_scale``,
    ``comfy_quant``), which must not be read as unscaled FP8.

    Devices without an FP8 GEMM (``torch._scaled_mm``) get the same layer
    markers, but the runtime keeps the weights dequantized instead of failing at
    the first matmul.
    """
    from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping

    if any(key.endswith(_OTHER_FORMAT_SUFFIXES) for key in tensor_dtypes):
        return None
    tensor_dtypes = {
        key.removeprefix(_COMFY_DIT_PREFIX): dtype
        for key, dtype in tensor_dtypes.items()
    }
    fp8_layers = {
        key.removesuffix(".weight"): dtype
        for key, dtype in tensor_dtypes.items()
        if key.endswith(".weight") and dtype in ("F8_E4M3", "F8_E5M2")
    }
    if not fp8_layers:
        return None
    e5m2 = sorted(prefix for prefix, dtype in fp8_layers.items() if dtype == "F8_E5M2")
    if e5m2:
        raise ValueError(
            f"float8_e5m2 weights ({e5m2[0]} and {len(e5m2) - 1} more) are not "
            "supported; use the e4m3fn release of this checkpoint"
        )
    scaled = {
        prefix for prefix in fp8_layers if f"{prefix}.scale_weight" in tensor_dtypes
    }
    if scaled and scaled != set(fp8_layers):
        missing = sorted(set(fp8_layers) - scaled)
        raise ValueError(
            f"FP8 layer {missing[0]} has no scale_weight while other layers do"
        )
    map_name = get_param_names_mapping(param_names_mapping)
    markers, runtime_prefixes = {}, {}
    for prefix in fp8_layers:
        target, _, _ = map_name(f"{prefix}.weight")
        runtime_prefixes[prefix] = target.removesuffix(".weight")
        markers[runtime_prefixes[prefix]] = {
            "format": "float8_e4m3fn",
            "_activation_scheme": "dynamic",
            "_legacy_scale": bool(scaled),
        }
    config = ComfyFp8Config(
        markers, dequant_dtype=None if _comfy_fp8_gemm_supported() else torch.bfloat16
    )
    if config.dequant_dtype is not None:
        logger.info(
            "No usable FP8 GEMM (torch._scaled_mm or Marlin) on this device; "
            "decoding %d ComfyUI FP8 layers to %s during load",
            len(fp8_layers),
            config.dequant_dtype,
        )
    config.legacy_runtime_prefixes = runtime_prefixes
    return config


def comfy_legacy_fp8_weights(
    safetensors_files: list[str],
    config: ComfyFp8Config,
    key_filter: Callable[[str], bool] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Checkpoint tensors, with FP8 weights decoded where no FP8 layer took them.

    ComfyUI files store every matrix in FP8, including embedders and the final
    projection that the runtime model builds without a quantized method. Those
    load as ``weight * scale_weight`` in FP32; the loader then casts them to the
    parameter dtype. Runs after model construction, so ``config.selected`` is
    final. When the device has no FP8 GEMM every FP8 layer is decoded this way,
    straight to ``config.dequant_dtype``.
    """
    from safetensors import safe_open

    from sglang.multimodal_gen.runtime.loader.weight_utils import (
        safetensors_weights_iterator,
    )

    prefixes = config.legacy_runtime_prefixes
    selected = set(config.selected)
    scales = {}
    for path in safetensors_files:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            for key in checkpoint.keys():
                if key.endswith(".scale_weight"):
                    prefix = key.removeprefix(_COMFY_DIT_PREFIX)
                    scales[prefix.removesuffix(".scale_weight")] = (
                        checkpoint.get_tensor(key)
                    )
    for name, tensor in safetensors_weights_iterator(
        safetensors_files, key_filter=key_filter
    ):
        name = name.removeprefix(_COMFY_DIT_PREFIX)
        # ``scale_input`` is a static activation scale; activations are
        # scaled dynamically instead.
        if name == "scaled_fp8" or name.endswith(".scale_input"):
            continue
        prefix = name.removesuffix(".weight").removesuffix(".scale_weight")
        if prefix not in prefixes or prefixes[prefix] in selected:
            yield name, tensor
        elif name.endswith(".weight"):
            scale = scales.get(prefix)
            decoded = tensor.float()
            decoded = decoded * scale.float() if scale is not None else decoded
            yield (
                name,
                decoded
                if config.dequant_dtype is None
                else decoded.to(config.dequant_dtype),
            )


__all__ = [
    "ComfyFp8Config",
    "ComfyFullPrecisionFp8LinearMethod",
    "ComfyLegacyFp8LinearMethod",
    "build_comfy_legacy_fp8_config",
    "comfy_legacy_fp8_weights",
]
