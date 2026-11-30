# SPDX-License-Identifier: Apache-2.0
"""Diffusion Linear adapter for SRT's GGUF kernels."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gguf
import torch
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
from sglang.multimodal_gen.runtime.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from sglang.multimodal_gen.runtime.loader.gguf_weights import GGUFTensorMeta
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs
from sglang.srt.layers.quantization.gguf import (
    DEQUANT_TYPES,
    UNQUANTIZED_TYPES,
    apply_gguf_embedding,
    dequantize_gguf_weight,
)
from sglang.srt.layers.quantization.gguf_dequant_torch import TORCH_DEQUANT_TYPES


def _platform_label(platform: Any) -> str:
    """Return a readable platform name (distinguishing ROCm from CUDA)."""
    device_type = getattr(platform, "device_type", None)
    device_name = getattr(platform, "device_name", None)
    if (
        device_type == "cuda"
        and isinstance(device_name, str)
        and device_name
        and device_name != "cuda"
    ):
        return device_name
    return str(device_type or device_name or platform)


def get_supported_gguf_dequant_types(
    platform: Any = None,
) -> set[gguf.GGMLQuantizationType] | frozenset[gguf.GGMLQuantizationType]:
    """Return packed GGML types executable on the target diffusion platform."""
    platform = current_platform if platform is None else platform
    if platform.is_cuda():
        return DEQUANT_TYPES
    if platform.is_mps() or getattr(platform, "device_type", None) == "cpu":
        return TORCH_DEQUANT_TYPES
    return frozenset()


class GGUFConfig(QuantizationConfig):
    """Select a GGUF method from each checkpoint tensor's metadata."""

    def __init__(self, gguf_file: str, tensor_meta: dict[str, GGUFTensorMeta]):
        super().__init__()
        self.gguf_file = gguf_file
        self.tensor_meta = tensor_meta
        self._refresh_quantized_prefixes()
        self.selected: set[str] = set()

    def retain_tensor_meta(self, key_filter: Callable[[str], bool]) -> None:
        self.tensor_meta = {
            name: metadata
            for name, metadata in self.tensor_meta.items()
            if key_filter(name)
        }
        self._refresh_quantized_prefixes()

    def _refresh_quantized_prefixes(self) -> None:
        self.quantized_prefixes = {
            metadata.param_name.removesuffix(".qweight")
            for metadata in self.tensor_meta.values()
            if metadata.is_packed
        }

    @classmethod
    def get_name(cls) -> str:
        return "gguf"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float32, torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GGUFConfig:
        raise ValueError("GGUFConfig must be constructed from a GGUF checkpoint")

    def validate_supported_types(self, platform: Any = None) -> None:
        """Fail fast when any packed tensor uses a GGML type unsupported here."""
        platform = current_platform if platform is None else platform
        platform_label = _platform_label(platform)
        supported = get_supported_gguf_dequant_types(platform)
        supported_names = ", ".join(
            sorted(weight_type.name for weight_type in supported)
        )
        for name, metadata in self.tensor_meta.items():
            if not metadata.is_packed:
                continue
            try:
                weight_type = metadata.weight_type
            except ValueError as exc:
                raise ValueError(
                    f"GGUF tensor {name} uses unsupported GGML type code "
                    f"{metadata.ggml_type} on {platform_label}"
                ) from exc
            if weight_type not in supported:
                raise ValueError(
                    f"GGUF tensor {name} uses unsupported type {weight_type.name} "
                    f"on {platform_label} (supported packed types: "
                    f"{supported_names or 'none'})"
                )

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            unquantized_method = UnquantizedLinearMethod
        elif isinstance(layer, VocabParallelEmbedding):
            unquantized_method = None
        else:
            return None

        metadata = self.tensor_meta.get(f"{prefix}.weight")
        if metadata is None:
            raise ValueError(
                f"Linear layer {prefix!r} has no weight in the GGUF checkpoint "
                f"{self.gguf_file!r}"
            )
        weight_type = metadata.weight_type
        if not metadata.is_packed or weight_type in UNQUANTIZED_TYPES:
            if unquantized_method is None:
                return None
            return unquantized_method()
        supported = TORCH_DEQUANT_TYPES if current_platform.is_mps() else DEQUANT_TYPES
        if weight_type not in supported:
            raise ValueError(
                f"GGUF tensor {prefix}.weight uses unsupported type "
                f"{weight_type.name} on {_platform_label(current_platform)}"
            )
        self.selected.add(prefix)
        if isinstance(layer, VocabParallelEmbedding):
            return GGUFEmbeddingMethod(metadata, prefix)
        return GGUFLinearMethod(metadata, prefix)

    def supports_input_partition(
        self, prefix: str, input_size_per_partition: int
    ) -> bool:
        metadata = self.tensor_meta.get(f"{prefix}.weight")
        if metadata is None or not metadata.is_packed:
            return True
        block_size, _ = gguf.GGML_QUANT_SIZES[metadata.weight_type]
        return input_size_per_partition % block_size == 0


class GGUFLinearMethod(LinearMethodBase):
    """Register TP-local packed weights and reuse SRT dequantization."""

    def __init__(self, metadata: GGUFTensorMeta, prefix: str) -> None:
        self.metadata = metadata
        self.prefix = prefix
        self.weight_type = metadata.weight_type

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
        self.params_dtype = params_dtype
        if self.metadata.logical_shape != (output_size, input_size):
            raise ValueError(
                f"GGUF tensor {self.prefix}.weight has logical shape "
                f"{self.metadata.logical_shape}, expected {(output_size, input_size)}"
            )

        block_size, type_size = gguf.GGML_QUANT_SIZES[self.weight_type]
        if input_size_per_partition % block_size:
            raise ValueError(
                f"GGUF tensor {self.prefix}.weight cannot be TP-sharded: input "
                f"partition {input_size_per_partition} is not aligned to "
                f"quantization block size {block_size}"
            )
        qweight = nn.Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition // block_size * type_size,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        set_weight_attrs(qweight, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = dequantize_gguf_weight(layer.qweight, self.weight_type, x.dtype)
        return nn.functional.linear(x, weight, bias)


class GGUFEmbeddingMethod(GGUFLinearMethod):
    """Use SRT's packed GGUF lookup for a diffusion vocabulary table."""

    def embedding(self, layer: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
        return apply_gguf_embedding(
            tokens,
            layer.qweight,
            self.weight_type,
            self.metadata.logical_shape[1],
            dtype=self.params_dtype,
        )


__all__ = [
    "GGUFConfig",
    "GGUFEmbeddingMethod",
    "GGUFLinearMethod",
    "get_supported_gguf_dequant_types",
]
