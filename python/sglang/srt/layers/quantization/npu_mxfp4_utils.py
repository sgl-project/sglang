"""Shared MXFP4 config contracts, without NPU-only imports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence

import torch
from typing_extensions import Self

from sglang.srt.layers.quantization.base_config import QuantizationConfig

if TYPE_CHECKING:
    from sglang.srt.layers.linear import LinearBase

MXFP4_BLOCK_SIZE = 32


def _layer_name_aliases(name: str) -> frozenset[str]:
    stem = name.removeprefix("language_model.").removeprefix("model.")
    prefixed_names = (
        stem,
        f"model.{stem}",
        f"language_model.{stem}",
        f"language_model.model.{stem}",
    )
    return frozenset(
        aliased
        for prefixed in prefixed_names
        for aliased in (
            prefixed,
            prefixed.replace(".mlp.", ".block_sparse_moe."),
            prefixed.replace(".block_sparse_moe.", ".mlp."),
        )
    )


def normalize_layer_names(names: Optional[Iterable[str]]) -> frozenset[str]:
    """Normalize model wrappers and MoE aliases in checkpoint layer names."""
    return frozenset(
        alias for name in names or () for alias in _layer_name_aliases(str(name))
    )


def is_layer_named(prefix: str, names: Iterable[str]) -> bool:
    """Match exact paths or consistently configured fused projections."""
    names = frozenset(names)
    candidates = _layer_name_aliases(prefix)
    for fused, logical in (
        ("gate_up_proj", ("gate_proj", "up_proj")),
        ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
    ):
        stems = {
            candidate[: -len(fused)]
            for candidate in candidates
            if candidate.endswith(fused)
        }
        if not stems:
            continue
        if candidates & names:
            return True
        matches = [
            any(f"{stem}{projection}" in names for stem in stems)
            for projection in logical
        ]
        if any(matches) and not all(matches):
            missing = [
                projection
                for projection, matched in zip(logical, matches)
                if not matched
            ]
            raise ValueError(
                f"Inconsistent fused projection configuration for {prefix}: "
                f"missing {', '.join(missing)}"
            )
        if all(matches):
            return True
        return False
    return bool(candidates & names)


def validate_mxfp4_layout(
    weight_shape: Sequence[int],
    scale_shape: Sequence[int],
    *,
    output_size: int,
    input_size: int,
) -> None:
    """Validate packed FP4 and group-32 scale dimensions from a checkpoint."""
    expected_weight = (output_size, input_size // 2)
    expected_scale = (output_size, input_size // MXFP4_BLOCK_SIZE)
    if (
        tuple(weight_shape) != expected_weight
        or tuple(scale_shape) != expected_scale
    ):
        raise ValueError(
            "Invalid MXFP4 checkpoint layout: "
            f"weight={tuple(weight_shape)} (expected {expected_weight}), "
            f"scale={tuple(scale_shape)} (expected {expected_scale})"
        )


def tp_mxfp4_expert_shapes(
    projection: str,
    *,
    hidden_size: int,
    intermediate_size: int,
    tp_size: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return (packed weight, UE8M0 scale) shapes for one local expert shard."""
    if tp_size <= 0 or intermediate_size % tp_size:
        raise ValueError("intermediate_size must be divisible by tp_size")
    local_intermediate = intermediate_size // tp_size
    if projection in ("w1", "w3"):
        output_size, input_size = local_intermediate, hidden_size
    elif projection == "w2":
        output_size, input_size = hidden_size, local_intermediate
    else:
        raise ValueError(f"Unknown expert projection {projection!r}")
    return (
        (output_size, input_size // 2),
        (output_size, input_size // MXFP4_BLOCK_SIZE),
    )


def validate_fp8_channelwise_layout(
    weight_shape: Sequence[int], scale_shape: Sequence[int]
) -> None:
    """Require one FP32 scale per output channel in checkpoint orientation."""
    if len(weight_shape) != 2 or tuple(scale_shape) != (weight_shape[0], 1):
        raise ValueError(
            "Invalid FP8 channelwise layout: "
            f"weight={tuple(weight_shape)} scale={tuple(scale_shape)}"
        )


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
        fp8_channelwise_layers: Optional[List[str]] = None,
        is_checkpoint_mxfp4_serialized: bool = False,
    ):
        super().__init__()
        self.ignored_layers = sorted(normalize_layer_names(ignored_layers))
        self.fp8_channelwise_layers = normalize_layer_names(fp8_channelwise_layers)
        self.packed_modules_mapping = packed_modules_mapping or {}
        self.is_checkpoint_mxfp4_serialized = is_checkpoint_mxfp4_serialized

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0  # NPU bypasses CUDA capability checks

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict) -> Self:
        ignored_layers = cls.get_from_keys_or(
            config, ["ignored_layers", "modules_to_not_convert", "ignore"], None
        )
        packed_modules_mapping = (
            cls.get_from_keys_or(config, ["packed_modules_mapping"], {}) or {}
        )
        fp8_channelwise_layers = config.get("fp8_channelwise_layers", ())
        serialized = config.get("is_checkpoint_mxfp4_serialized")
        if serialized is None:
            quant_method = str(config.get("quant_method", "")).lower()
            serialized = "mxfp4" in quant_method or bool(fp8_channelwise_layers)
        return cls(
            ignored_layers=ignored_layers,
            packed_modules_mapping=packed_modules_mapping,
            fp8_channelwise_layers=fp8_channelwise_layers,
            is_checkpoint_mxfp4_serialized=serialized,
        )

    def get_scaled_act_names(self) -> List[str]:
        return []
