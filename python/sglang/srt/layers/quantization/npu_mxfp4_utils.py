"""Shared MXFP4 config contracts, without NPU-only imports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch
from typing_extensions import Self

from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizationModeCapabilities,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.linear import LinearBase

MXFP4_BLOCK_SIZE = 32


def local_input_size(layer: LinearBase) -> int:
    """Resolve K before LinearBase calls create_weights and sets local sizes."""
    from sglang.srt.distributed.utils import get_group_rank_size
    from sglang.srt.layers.linear import RowParallelLinear

    if isinstance(layer, RowParallelLinear):
        return layer.input_size // get_group_rank_size(layer.tp_group)[1]
    return layer.input_size


class NpuMxfp4ConfigBase(QuantizationConfig):
    """Configuration shared by online Ascend MXFP4 activation formats."""

    def __init__(
        self,
        ignored_layers: Optional[List[str]] = None,
        packed_modules_mapping: Optional[Dict[str, str]] = None,
    ):
        super().__init__()
        self.ignored_layers = ignored_layers or []
        self.packed_modules_mapping = packed_modules_mapping or {}

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0  # NPU bypasses CUDA capability checks

    @classmethod
    def get_mode_capabilities(
        cls, method: Optional[str] = None
    ) -> QuantizationModeCapabilities:
        return QuantizationModeCapabilities(
            supports_offline=False,
            supports_online=True,
        )

    @classmethod
    def from_online_config(
        cls,
        method: str,
        *,
        model_config: Optional[ModelConfig] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
        source_quant_config: Optional[Dict[str, Any]] = None,
    ) -> Self:
        if method != cls.get_name():
            raise ValueError(
                f"{cls.__name__} does not support online quantization method {method!r}."
            )
        return cls(packed_modules_mapping=packed_modules_mapping)

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict) -> Self:
        ignored_layers = cls.get_from_keys_or(
            config, ["ignored_layers", "modules_to_not_convert"], None
        )
        if ignored_layers:
            normalized: List[str] = []
            for layer in ignored_layers:
                base = layer.removeprefix("model.")
                normalized.append(base)
                normalized.append(f"model.{base}")
            ignored_layers = normalized
        packed_modules_mapping = (
            cls.get_from_keys_or(config, ["packed_modules_mapping"], {}) or {}
        )
        return cls(
            ignored_layers=ignored_layers,
            packed_modules_mapping=packed_modules_mapping,
        )

    def get_scaled_act_names(self) -> List[str]:
        return []
