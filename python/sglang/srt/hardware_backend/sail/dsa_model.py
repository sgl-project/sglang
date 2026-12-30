"""SAIL-specific precision handling for DSA models."""

import copy
import logging

logger = logging.getLogger(__name__)


def remap_nextn_exclusions(model, config, quant_config):
    """Match GLM MoE DSA draft precision lists to the NextN weight loader."""
    if quant_config is None:
        return None
    if quant_config.get_name() == "mxfp4":
        fields = ("fp8_channelwise_layers", "ignored_layers")
    else:
        from sglang.srt.hardware_backend.sail.moe.mega_moe_sm80 import (
            requires_separate_shared_experts,
        )

        if not requires_separate_shared_experts(quant_config):
            return quant_config
        fields = ("ignore",)

    # A standalone NextN checkpoint numbers its only block from zero.
    n = config.num_hidden_layers
    prefix = f"model.layers.{0 if n == 1 else n}"
    draft = copy.copy(quant_config)
    for field in fields:
        names = getattr(quant_config, field)
        if names is not None:
            mapped = [
                model._map_mtp_ckpt_name(name, prefix)
                if name == prefix or name.startswith(prefix + ".")
                else name
                for name in names
            ]
            setattr(draft, field, mapped)

    # NextN bypasses the target constructor that registers the fused A projection.
    if draft.get_name() == "mxfp4" and getattr(config, "q_lora_rank", None) is not None:
        draft.update_packed_modules_mapping(
            {
                **draft.packed_modules_mapping,
                "fused_qkv_a_proj_with_mqa": ["q_a_proj", "kv_a_proj_with_mqa"],
            }
        )
    return draft


def resolve_nextn_quant_config(config, quant_config, ignored, mapper):
    """Honor whole-block exclusions and remap the draft's per-module names."""
    if quant_config is None:
        return None
    layer_id = config.num_hidden_layers
    whole_layer_patterns = {
        f"model.layers.{layer_id}.*",
        f"model.language_model.layers.{layer_id}.*",
        "model.decoder.*",
    }
    # The loader may already have mapped the checkpoint's exclusions.
    effective_ignore = getattr(quant_config, "ignore", None) or []
    if whole_layer_patterns.intersection([*ignored, *effective_ignore]):
        logger.warning(
            "GLM5 NextN layer %s is checkpoint-declared unquantized; "
            "using BF16 draft modules",
            layer_id,
        )
        return None
    if not effective_ignore:
        return quant_config
    remapped_ignore = mapper.apply_list(effective_ignore)
    if remapped_ignore == effective_ignore:
        return quant_config
    # The target and draft can share a configuration object.
    remapped = copy.deepcopy(quant_config)
    remapped.ignore = remapped_ignore
    if hasattr(remapped, "quant_description"):
        remapped.quant_description["ignore"] = remapped_ignore
    return remapped


def shared_fp8_block_size(shared_experts):
    """Channelwise projections carry no block metadata and must agree."""
    from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod

    gate = shared_experts.gate_up_proj.quant_method
    down = shared_experts.down_proj.quant_method
    gate_channelwise = isinstance(gate, W8A8Fp8LinearMethod)
    if gate_channelwise != isinstance(down, W8A8Fp8LinearMethod):
        raise ValueError(
            "SAIL channelwise FP8 shared experts require both "
            "gate/up and down projections to use W8A8Fp8LinearMethod."
        )
    if gate_channelwise:
        return None
    assert gate.quant_config.weight_block_size == down.quant_config.weight_block_size
    return gate.quant_config.weight_block_size
