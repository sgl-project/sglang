# SPDX-License-Identifier: Apache-2.0
"""Shared vision-encoder quantization resolution across VLM families."""

from __future__ import annotations

from copy import copy
from typing import Optional

from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_loader.auto_loader import WeightsMapper

# idempotent rewrite for HF vision QKV names (`attn.qkv` -> `attn.qkv_proj`),
# covering dotted paths, parameter suffixes, and bare `attn.qkv` env entries
VISION_ATTN_QKV_MAPPER = WeightsMapper(
    orig_to_new_substr={".attn.qkv.": ".attn.qkv_proj."},
    orig_to_new_prefix={"attn.qkv.": "attn.qkv_proj."},
    orig_to_new_suffix={
        ".attn.qkv": ".attn.qkv_proj",
        "attn.qkv": "attn.qkv_proj",
    },
)


def _expand_fp8_ignored_layers(
    ignored_layers: list[str],
    vision_name_mapper: Optional[WeightsMapper],
) -> list[str]:
    # keep original entries and add mapped aliases idempotently so derived
    # classes with hf_to_sglang_mapper=None (e.g. Qwen3.5/3.6) still skip
    # checkpoint names like attn.qkv when runtime layers use attn.qkv_proj
    expanded: list[str] = []
    seen: set[str] = set()

    def _add(entry: str) -> None:
        if entry and entry not in seen:
            seen.add(entry)
            expanded.append(entry)

    for entry in ignored_layers:
        _add(entry)
        stripped = entry.removesuffix(".*")
        if stripped != entry:
            _add(stripped)
        if vision_name_mapper is not None:
            for mapped in vision_name_mapper.apply_list([stripped]):
                _add(mapped)
                if mapped.startswith("model."):
                    _add(mapped.removeprefix("model."))
                elif mapped.startswith(("visual.", "vision_tower.")) or mapped in (
                    "visual",
                    "vision_tower",
                ):
                    _add(f"model.{mapped}")
    return expanded


def resolve_vision_quant_config(
    quant_config: Optional[QuantizationConfig],
    *,
    allow_serialized_fp8: bool = False,
    pass_through_other: bool = False,
    vision_name_mapper: Optional[WeightsMapper] = None,
    preserved_types: tuple[type[QuantizationConfig], ...] = (),
    preserved_name_mapper: Optional[WeightsMapper] = None,
) -> Optional[QuantizationConfig]:
    """Resolve the quantization config forwarded to a VLM vision encoder.

    1. Non-MXFP8 ``Fp8Config`` is forwarded for online FP8, and for serialized
       FP8 checkpoints only when ``allow_serialized_fp8`` is True.
    2. Online FP8 sets ``require_online_shape_alignment`` on a shallow copy so
       TP shards incompatible with CUTLASS (16-aligned) or channelwise Marlin
       ((K % 128, N % 64) or (K % 64, N % 128)) stay in source precision
       instead of crashing or slowing down.
    3. ``ignored_layers`` is copied and expanded idempotently with
       ``vision_name_mapper`` without mutating the language model's config.
    """
    if quant_config is None:
        return None

    if preserved_types and isinstance(quant_config, preserved_types):
        if preserved_name_mapper is None:
            return quant_config
        vision_quant_config = copy(quant_config)
        vision_quant_config.apply_weight_name_mapper(preserved_name_mapper)
        return vision_quant_config

    # exact type check avoids hybrid NVFP4 subclasses of Fp8Config
    if type(quant_config) is Fp8Config:
        if quant_config.use_mxfp8:
            return quant_config if pass_through_other else None
        if quant_config.is_checkpoint_fp8_serialized and not allow_serialized_fp8:
            return None
        vision_quant_config = copy(quant_config)
        vision_quant_config.ignored_layers = _expand_fp8_ignored_layers(
            quant_config.ignored_layers,
            vision_name_mapper,
        )
        if not quant_config.is_checkpoint_fp8_serialized:
            vision_quant_config.require_online_shape_alignment = True
            vision_quant_config._logged_online_shape_fallback = False
        return vision_quant_config

    return quant_config if pass_through_other else None
