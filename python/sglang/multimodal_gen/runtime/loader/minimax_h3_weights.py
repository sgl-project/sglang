# SPDX-License-Identifier: Apache-2.0
"""Checkpoint inspection for MiniMax-H3 transformer overrides."""

import json
from typing import Any

from safetensors import safe_open
from torch import nn

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTArchConfig
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.rowwise_fp8 import (
    BF16_FORMAT as ROWWISE_BF16_FORMAT,
)
from sglang.multimodal_gen.runtime.layers.quantization.rowwise_fp8 import (
    FP8_FORMAT as ROWWISE_FP8_FORMAT,
)
from sglang.multimodal_gen.runtime.layers.quantization.rowwise_fp8 import (
    QUANT_META_KEY,
    RowwiseFp8Config,
    RowwiseFp8Error,
    build_rowwise_fp8_config_from_metadata,
    verify_rowwise_fp8_layers,
)
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.utils.quantization_utils import (
    build_nvfp4_config_from_safetensors_list,
    inspect_comfy_quant_markers,
    resolve_comfy_checkpoint_quantization,
)


def comfy_quant_key_filter(name: str) -> bool:
    return not name.endswith(".comfy_quant")


def inspect_minimax_h3_safetensors(
    safetensors_list: list[str],
) -> tuple[tuple[int, int] | None, dict[str, dict[str, Any]]]:
    """Read H3 architecture metadata and Comfy per-layer format markers."""
    adaln_curve_shape = None
    mapping = get_param_names_mapping(MiniMaxH3DiTArchConfig().param_names_mapping)
    layer_markers = inspect_comfy_quant_markers(
        safetensors_list,
        param_name_mapper=lambda prefix: mapping(f"{prefix}.weight")[0].removesuffix(
            ".weight"
        ),
    )

    for path in safetensors_list:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            for key in checkpoint.keys():
                if mapping(key)[0] != "adaln_t_table":
                    continue
                shape = tuple(checkpoint.get_slice(key).get_shape())
                if len(shape) != 2 or shape[0] < 2:
                    raise ValueError(
                        "MiniMax-H3 adaln_t_table must have shape [N, D] with "
                        f"N >= 2, got {shape} in {path}"
                    )
                if adaln_curve_shape is not None and adaln_curve_shape != shape:
                    raise ValueError(
                        "MiniMax-H3 checkpoint shards disagree on adaln_t_table "
                        f"shape: {adaln_curve_shape} vs {shape}"
                    )
                adaln_curve_shape = shape

    return adaln_curve_shape, layer_markers


def _merge_rowwise_declarations(
    merged: dict[str, Any], declared: dict[str, Any], path: str
) -> dict[str, Any]:
    for key in ("format_version", "quant_configs"):
        if declared.get(key) != merged.get(key):
            raise RowwiseFp8Error(
                f"{path} declares {key}={declared.get(key)!r}, another shard "
                f"{merged.get(key)!r}"
            )
    layers = dict(merged.get("layers") or {})
    for prefix, entry in (declared.get("layers") or {}).items():
        if layers.setdefault(prefix, entry) != entry:
            raise RowwiseFp8Error(f"{path} declares {prefix!r} differently")
    return {**merged, "layers": layers}


def build_minimax_h3_rowwise_fp8_config(
    safetensors_list: list[str],
) -> RowwiseFp8Config:
    """The ``rowwise-float8_e4m3fn`` layers of an H3 transformer checkpoint.

    The layers are those the shards' ``_quantization_metadata`` declares, checked
    with the generic rowwise contract (``F8_E4M3 [N, K]`` weight, ``F32 [N]``
    weight_scale) against the tensors of every shard, and named after the DiT's
    modules. They load into ``Fp8LinearMethod`` as stored (no BF16 copy, no
    requantization) and end up held as the online ``--quantization fp8`` path
    holds the layers it quantizes, so a checkpoint written from that path's
    layers loads into its exact parameters. QKV rows follow
    ``checkpoint_qkv_layout`` like every other H3 checkpoint.
    """
    declaration: dict[str, Any] | None = None
    tensors: dict[str, dict[str, Any]] = {}
    for path in safetensors_list:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            serialized = (checkpoint.metadata() or {}).get(QUANT_META_KEY)
            for key in checkpoint.keys():
                if key in tensors:
                    raise RowwiseFp8Error(f"{key!r} is in more than one shard")
                tensor_slice = checkpoint.get_slice(key)
                tensors[key] = {
                    "dtype": tensor_slice.get_dtype(),
                    "shape": list(tensor_slice.get_shape()),
                }
        if serialized is None:
            continue
        declared = json.loads(serialized)
        declaration = (
            declared
            if declaration is None
            else _merge_rowwise_declarations(
                merged=declaration, declared=declared, path=path
            )
        )
    if declaration is None:
        raise RowwiseFp8Error(
            f"MiniMax-H3 {ROWWISE_FP8_FORMAT} layers must be declared in "
            f"{QUANT_META_KEY}"
        )
    config = build_rowwise_fp8_config_from_metadata(
        config=declaration, tensor_metadata=tensors
    )
    # FP8 bytes in a layer not declared FP8 would be dequantized on load.
    stray = sorted(
        name
        for name, meta in tensors.items()
        if name.endswith(".weight")
        and meta["dtype"] == "F8_E4M3"
        and name.removesuffix(".weight") not in config.fp8_layers
    )
    if stray:
        raise RowwiseFp8Error(
            f"FP8 weights of layers not declared {ROWWISE_FP8_FORMAT}: {stray[:5]}"
        )

    mapping = get_param_names_mapping(MiniMaxH3DiTArchConfig().param_names_mapping)

    def module_names(prefixes: frozenset[str]) -> frozenset[str]:
        names = frozenset(
            mapping(f"{prefix}.weight")[0].removesuffix(".weight")
            for prefix in prefixes
        )
        if len(names) != len(prefixes):
            raise RowwiseFp8Error(
                f"{ROWWISE_FP8_FORMAT} layers collide on MiniMax-H3 module names "
                "(split q/k/v projections are not supported)"
            )
        return names

    return RowwiseFp8Config(
        format_version=config.format_version,
        fp8_layers=module_names(config.fp8_layers),
        input_scale_layers=module_names(config.input_scale_layers),
        online_fp8_layout=True,
    )


def resolve_minimax_h3_checkpoint_quantization(
    layer_markers: dict[str, dict[str, Any]],
    safetensors_list: list[str] | None = None,
    param_names_mapping: dict | None = None,
    reverse_param_names_mapping: dict | None = None,
) -> QuantizationConfig | None:
    formats = {str(marker.get("format")) for marker in layer_markers.values()}
    if ROWWISE_FP8_FORMAT in formats:
        others = formats - {ROWWISE_FP8_FORMAT, ROWWISE_BF16_FORMAT}
        if others:
            raise NotImplementedError(
                f"MiniMax-H3 {ROWWISE_FP8_FORMAT} checkpoints cannot also carry "
                "Comfy quantization format(s): " + ", ".join(sorted(others))
            )
        if safetensors_list is None:
            raise ValueError(
                f"MiniMax-H3 {ROWWISE_FP8_FORMAT} metadata requires checkpoint files"
            )
        config = build_minimax_h3_rowwise_fp8_config(safetensors_list)
        marked = {
            prefix
            for prefix, marker in layer_markers.items()
            if marker.get("format") == ROWWISE_FP8_FORMAT
        }
        if marked != config.fp8_layers:
            raise RowwiseFp8Error(
                f"{ROWWISE_FP8_FORMAT} markers and {QUANT_META_KEY} disagree on "
                f"{sorted(marked ^ config.fp8_layers)[:5]}"
            )
        return config
    if "nvfp4" in formats:
        unsupported = formats - {"nvfp4", "int8_tensorwise", "float8_e4m3fn"}
        if unsupported:
            raise NotImplementedError(
                "Unsupported Comfy NVFP4 companion format(s): "
                + ", ".join(sorted(unsupported))
            )
        if safetensors_list is None:
            raise ValueError("MiniMax-H3 NVFP4 metadata requires checkpoint files")
        config = build_nvfp4_config_from_safetensors_list(
            safetensors_list,
            param_names_mapping,
            reverse_param_names_mapping,
        )
        if not isinstance(config, ModelOptFp4Config):
            raise ValueError("Could not resolve MiniMax-H3 NVFP4 checkpoint layout")
        config.set_comfy_layer_markers(layer_markers)
        config.checkpoint_uses_comfy_quantization = True
        config.checkpoint_uses_native_qkv_layout = True
        config.checkpoint_weight_scale_layout = "swizzled"
        config.swap_weight_nibbles = True
        return config
    return resolve_comfy_checkpoint_quantization(layer_markers)


def verify_minimax_h3_checkpoint_quantization(
    model: nn.Module, quant_config: QuantizationConfig | None
) -> None:
    """After load: every rowwise FP8 layer of the checkpoint is an FP8 linear."""
    if isinstance(quant_config, RowwiseFp8Config):
        verify_rowwise_fp8_layers(model=model, config=quant_config)


def validate_minimax_h3_checkpoint_variant(
    checkpoint_paths: list[str], selected_variant: str
) -> None:
    # hybrid is an explicit cross-partition override, not a filename heuristic
    if selected_variant.strip().lower() == "hybrid":
        return
    names = " ".join(path.lower() for path in checkpoint_paths)
    checkpoint_variants = {
        variant for variant in ("fl2va", "ref2va") if variant in names
    }
    if (
        len(checkpoint_variants) == 1
        and selected_variant.lower() not in checkpoint_variants
    ):
        (checkpoint_variant,) = checkpoint_variants
        raise ValueError(
            f"MiniMax-H3 checkpoint variant {checkpoint_variant!r} does not match "
            f"--model-variant {selected_variant!r}"
        )


__all__ = [
    "build_minimax_h3_rowwise_fp8_config",
    "comfy_quant_key_filter",
    "inspect_minimax_h3_safetensors",
    "resolve_minimax_h3_checkpoint_quantization",
    "validate_minimax_h3_checkpoint_variant",
    "verify_minimax_h3_checkpoint_quantization",
]
