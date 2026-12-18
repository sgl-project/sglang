# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Mistral 5 (NemoChonk) configs, built from a Mistral-native ``params.json``.

Mistral 5 is the Nemotron Shortcut architecture (GDP / sparse-MQA hybrid on a
wide residual, latent shortcut MoE, Pixtral vision) with a multi-head FP8 DSA
indexer. Its text config carries the Nemotron Shortcut attribute names, so the
Nemotron Shortcut stack serves it; ``hybrid_layer_pattern`` is parsed into the
same ``layer_types``.

The checkpoint numbers its layers by sublayer: ``layers.N`` is the N-th
character of ``hybrid_layer_pattern``, and an ``E`` (MoE) is stored under the
mixer before it, so ``E`` positions have no layer of their own.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

from transformers import PixtralVisionConfig
from transformers.configuration_utils import PretrainedConfig

MISTRAL_LARGE_5_MODEL_TYPE = "mistral_large_5"
MISTRAL_LARGE_5_TEXT_MODEL_TYPE = "mistral_large_5_text"
MISTRAL_LARGE_5_ARCH = "MistralLarge5ForConditionalGeneration"
MISTRAL_LARGE_5_MTP_ARCH = "MistralLarge5MTP"
MISTRAL_LARGE_5_QUANT_METHOD = "mistral5_mx"

_MIXER_LAYER_TYPES = {"M": "linear_attention", "*": "attention"}
_SHORTCUT_MOE_LAYER_TYPES = {"M": "shortcut_moe_gdp", "*": "shortcut_moe_attn"}


class MistralLarge5TextConfig(PretrainedConfig):
    model_type = MISTRAL_LARGE_5_TEXT_MODEL_TYPE

    def __init__(
        self,
        hidden_size: int = 3072,
        num_hidden_layers: int = 44,
        layer_types: Optional[list[str]] = None,
        checkpoint_layer_ids: Optional[list[int]] = None,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 1,
        head_dim: int = 256,
        intermediate_size: int = 12288,
        rms_norm_eps: float = 1e-5,
        vocab_size: int = 262144,
        max_position_embeddings: int = 1048576,
        activation_clamp_value: float = 16.0,
        gdp_conv_kernel: int = 4,
        gdp_g_clamp_value: Optional[float] = None,
        gdp_head_dim: int = 64,
        gdp_key_head_dim: int = 128,
        gdp_num_groups: int = 24,
        gdp_num_heads: int = 24,
        gdp_num_householder: int = 3,
        gdp_norm_eps: float = 1e-5,
        index_topk: int = 2048,
        index_n_heads: int = 4,
        index_head_dim: int = 128,
        index_norm_eps: float = 1e-6,
        dsa_fp8_kv_cache: bool = False,
        n_routed_experts: int = 512,
        num_experts_per_tok: int = 10,
        routed_scaling_factor: float = 1.0,
        moe_intermediate_size: int = 4096,
        moe_latent_size: int = 768,
        moe_shared_expert_intermediate_size: int = 4096,
        moe_router_bias_space: str = "logit",
        wide_residual_num_streams: int = 3,
        wide_residual_retention_max_forget: float = 0.1,
        residual_in_fp32: bool = False,
        num_nextn_predict_layers: int = 0,
        mtp_shortcut_moe: bool = False,
        lm_head_in_fp32: bool = False,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.checkpoint_layer_ids = list(checkpoint_layer_ids or [])
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.rms_norm_eps = rms_norm_eps
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.activation_clamp_value = activation_clamp_value
        self.gdp_conv_kernel = gdp_conv_kernel
        self.gdp_g_clamp_value = gdp_g_clamp_value
        self.gdp_head_dim = gdp_head_dim
        self.gdp_key_head_dim = gdp_key_head_dim
        self.gdp_num_groups = gdp_num_groups
        self.gdp_num_heads = gdp_num_heads
        self.gdp_num_householder = gdp_num_householder
        self.gdp_norm_eps = gdp_norm_eps
        self.index_topk = index_topk
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_norm_eps = index_norm_eps
        # The checkpoint serves its sparse-MQA KV cache as fp8_ds_mla rows.
        self.dsa_fp8_kv_cache = dsa_fp8_kv_cache
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.routed_scaling_factor = routed_scaling_factor
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.moe_router_bias_space = moe_router_bias_space
        self.wide_residual_num_streams = wide_residual_num_streams
        self.wide_residual_retention_max_forget = wide_residual_retention_max_forget
        self.residual_in_fp32 = residual_in_fp32
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.mtp_shortcut_moe = mtp_shortcut_moe
        self.lm_head_in_fp32 = lm_head_in_fp32
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        # Set after the base init: its layer_types check only knows the
        # transformers layer kinds, not the Nemotron Shortcut block types.
        self.layer_types = list(layer_types or [])


class MistralLarge5Config(PretrainedConfig):
    model_type = MISTRAL_LARGE_5_MODEL_TYPE
    sub_configs = {
        "text_config": MistralLarge5TextConfig,
        "vision_config": PixtralVisionConfig,
    }

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_index: int = 10,
        **kwargs,
    ):
        if isinstance(text_config, dict):
            text_config = MistralLarge5TextConfig(**text_config)
        self.text_config = text_config or MistralLarge5TextConfig()
        if isinstance(vision_config, dict):
            vision_config = PixtralVisionConfig(**vision_config)
        self.vision_config = vision_config
        self.image_token_index = image_token_index
        super().__init__(**kwargs)

    def get_text_config(self, *args, **kwargs) -> MistralLarge5TextConfig:
        return self.text_config


def is_mistral_large_5_params(params: dict[str, Any]) -> bool:
    """A Mistral-native params.json of the Mistral 5 hybrid family."""
    return bool(params.get("gdp")) and bool(params.get("hybrid_layer_pattern"))


def is_mistral_large_5_text_config(config: PretrainedConfig) -> bool:
    return config.model_type == MISTRAL_LARGE_5_TEXT_MODEL_TYPE


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[int]]:
    """``layer_types`` and the checkpoint layer id of each layer: a mixer, or
    ``-`` (dense MLP), is a layer; ``E`` turns the mixer before it into a
    shortcut-MoE layer."""
    layer_types: list[str] = []
    checkpoint_ids: list[int] = []
    for index, symbol in enumerate(pattern):
        if symbol in _MIXER_LAYER_TYPES:
            layer_types.append(_MIXER_LAYER_TYPES[symbol])
            checkpoint_ids.append(index)
        elif symbol == "-":
            layer_types.append("mlp")
            checkpoint_ids.append(index)
        elif (
            symbol == "E"
            and layer_types
            and layer_types[-1] in _MIXER_LAYER_TYPES.values()
        ):
            mixer = pattern[checkpoint_ids[-1]]
            layer_types[-1] = _SHORTCUT_MOE_LAYER_TYPES[mixer]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: an E must follow a mixer (M or *)."
            )
    if "attention" in layer_types:
        raise NotImplementedError(
            "Mistral 5 attention layers without a shortcut MoE are not supported."
        )
    return layer_types, checkpoint_ids


def _text_config_dict(params: dict[str, Any]) -> dict[str, Any]:
    layer_types, checkpoint_ids = parse_hybrid_layer_pattern(
        params["hybrid_layer_pattern"]
    )
    gdp, moe, dsa = params["gdp"], params["moe"], params["dsa"]
    if gdp["n_qk_heads"] != gdp["n_v_heads"] or gdp["output_gate"] != "mamba2":
        raise NotImplementedError(f"Unsupported Mistral 5 GDP config: {gdp}")
    if moe.get("renorm_strategy", "NORMALIZED_SIGMOID") != "NORMALIZED_SIGMOID":
        raise NotImplementedError(f"Unsupported Mistral 5 MoE routing: {moe}")
    if not dsa.get("fp8_indexer", True):
        raise NotImplementedError("Mistral 5 needs the FP8 DSA indexer.")
    if "shared" in (dsa.get("sharing") or "").split(","):
        # Every attention layer runs its own indexer; reusing an earlier
        # layer's top-k is not implemented.
        raise NotImplementedError(
            f"Mistral 5 DSA index sharing {dsa['sharing']!r} is not supported."
        )
    wide_residual = params["residual"]["wide_residual"]
    lower_bound = gdp["decay"]["lower_bound"]
    mtp = params.get("mtp") or {}
    return {
        "model_type": MISTRAL_LARGE_5_TEXT_MODEL_TYPE,
        "hidden_size": params["dim"],
        "num_hidden_layers": len(layer_types),
        "layer_types": layer_types,
        "checkpoint_layer_ids": checkpoint_ids,
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params["n_kv_heads"],
        "head_dim": params["head_dim"],
        "intermediate_size": params["hidden_dim"],
        "rms_norm_eps": params["norm_eps"],
        "vocab_size": params["vocab_size"],
        "max_position_embeddings": params["max_position_embeddings"],
        "activation_clamp_value": params["squared_relu_tanh_clamp_scale"],
        "gdp_conv_kernel": gdp["conv_kernel_size"],
        "gdp_g_clamp_value": None if lower_bound is None else -float(lower_bound),
        "gdp_head_dim": gdp["v_head_dim"],
        "gdp_key_head_dim": gdp["qk_head_dim"],
        "gdp_num_groups": gdp["n_qk_heads"],
        "gdp_num_heads": gdp["n_v_heads"],
        "gdp_num_householder": gdp["num_householder"],
        "gdp_norm_eps": params["norm_eps"],
        "index_topk": dsa["topk"],
        "index_n_heads": dsa["n_heads"],
        "index_head_dim": dsa["head_dim"],
        "index_norm_eps": dsa.get("norm_eps", 1e-6),
        "dsa_fp8_kv_cache": bool(dsa.get("fp8_kv_cache")),
        "n_routed_experts": moe["num_experts"],
        "num_experts_per_tok": moe["num_experts_per_tok"],
        "routed_scaling_factor": float(moe.get("routed_scale", 1.0)),
        "moe_intermediate_size": moe["expert_hidden_dim"],
        "moe_latent_size": moe["expert_latent_dim"],
        "moe_shared_expert_intermediate_size": moe["expert_hidden_dim"]
        * moe.get("num_shared_experts", 1),
        "moe_router_bias_space": moe.get("router_bias_space", "score"),
        "wide_residual_num_streams": wide_residual["num_residuals"],
        "wide_residual_retention_max_forget": float(
            wide_residual["retention"]["max_forget"]
        ),
        # Served with BF16 wide-residual streams, as the reference serves them.
        "residual_in_fp32": False,
        "num_nextn_predict_layers": mtp.get("depth", 0) if mtp.get("n_layers") else 0,
        "mtp_shortcut_moe": bool(mtp.get("shortcut_moe")),
        "lm_head_in_fp32": bool(params.get("unemb_logits_in_fp32")),
        "tie_word_embeddings": bool(params.get("tied_embeddings")),
        "torch_dtype": "bfloat16",
    }


def _vision_config_dict(vision: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_type": "pixtral",
        **vision,
        "head_dim": vision["hidden_size"] // vision["num_attention_heads"],
    }


def _mxfp8_checkpoint_modules(model_path: str) -> list[str]:
    """Mistral names of the modules stored as BF16 weights with MXFP8 block
    scales (``qscale_weight``), from the checkpoint's index."""
    index_path = os.path.join(model_path, "consolidated.safetensors.index.json")
    if not os.path.isfile(index_path):
        return []
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]
    suffix = ".qscale_weight"
    return sorted(name[: -len(suffix)] for name in weight_map if name.endswith(suffix))


def mistral_large_5_config_dict(
    params: dict[str, Any], model_path: str
) -> dict[str, Any]:
    """The MistralLarge5Config dict of a Mistral-native params.json."""
    text = _text_config_dict(params)
    mxfp8_modules = _mxfp8_checkpoint_modules(model_path)
    vision = params.get("vision_encoder")
    config = {
        "model_type": MISTRAL_LARGE_5_MODEL_TYPE,
        "architectures": [MISTRAL_LARGE_5_ARCH],
        "text_config": text,
        "vision_config": None if vision is None else _vision_config_dict(vision),
        "image_token_index": 10 if vision is None else vision["image_token_id"],
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": text["tie_word_embeddings"],
        "quantization_config": {
            "quant_method": MISTRAL_LARGE_5_QUANT_METHOD,
            "mxfp8_modules": [
                name
                for module in mxfp8_modules
                for name in mistral_large_5_module_names(module, text)
            ],
        },
    }
    return config


# ---------------------------------------------------------------------------
# Checkpoint names
# ---------------------------------------------------------------------------

# Wide-residual connection tensors: Mistral suffix -> SGLang suffix.
_CONNECTION_TENSORS = {
    "reader.read_logit": "read_logit",
    "writer.write_logit": "write_logit",
    "writer.discount.retention_logit": "retention_logit",
}
_ATTENTION_PROJECTIONS = {
    "wq": "q_proj",
    "wk": "k_proj",
    "wv": "v_proj",
    "wo": "o_proj",
}
_MOE_TENSORS = {
    "gate.weight": "moe.gate.weight",
    "router_biases": "moe.gate.e_score_correction_bias",
    "routed_expert_down_proj.weight": "moe.fc1_latent_proj.weight",
    "routed_expert_norm.weight": "moe.fc2_norm.weight",
    "routed_expert_up_proj.weight": "moe.fc2_latent_proj.weight",
    "shortcut_moe_pre_norm.weight": "shortcut_input_layernorm.weight",
}
_EXPERT_PROJECTIONS = {"w1": "up_proj", "w2": "down_proj"}
_GDP_PREFIX = "attention."
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^experts\.(\d+)\.(w1|w2)\.(.+)$")
# The text stack's prefix in the target model.
TEXT_PREFIX = "model.language_model."


def mistral_large_5_layer_index(
    text: dict[str, Any] | PretrainedConfig,
) -> dict[int, int]:
    """Checkpoint layer id -> SGLang layer id."""
    ids = (
        text["checkpoint_layer_ids"]
        if isinstance(text, dict)
        else text.checkpoint_layer_ids
    )
    return {checkpoint_id: layer_id for layer_id, checkpoint_id in enumerate(ids)}


def map_block_tensor(name: str, layer_type: str) -> Optional[str]:
    """SGLang name, relative to its layer, of a Mistral decoder-block tensor;
    None for the GDP mixer tensors, which the loader assembles itself."""
    shortcut = layer_type.startswith("shortcut_moe")
    if name.startswith("attention_connection."):
        tail = _CONNECTION_TENSORS[name.removeprefix("attention_connection.")]
        owner = "mixer_residual_connection" if shortcut else "residual_connection"
        return f"{owner}.{tail}"
    if name.startswith("ffn_connection."):
        tail = _CONNECTION_TENSORS[name.removeprefix("ffn_connection.")]
        owner = "moe_residual_connection" if shortcut else "residual_connection"
        return f"{owner}.{tail}"
    if name == "attention_norm.weight":
        return "input_layernorm.weight"
    if name == "ffn_norm.weight":
        return "pre_moe_layernorm.weight" if shortcut else "input_layernorm.weight"
    if name == "shortcut_moe_reader.read_logit":
        return "shortcut_read.logit"
    if name in _MOE_TENSORS:
        return _MOE_TENSORS[name]
    if name.startswith("ffn.ffn."):
        proj, _, tail = name.removeprefix("ffn.ffn.").partition(".")
        return f"mlp.{_EXPERT_PROJECTIONS[proj]}.{tail}"
    if name.startswith("shared_experts."):
        proj, _, tail = name.removeprefix("shared_experts.").partition(".")
        return f"moe.shared_experts.{_EXPERT_PROJECTIONS[proj]}.{tail}"
    expert = _EXPERT_RE.match(name)
    if expert is not None:
        expert_id, proj, tail = expert.groups()
        return f"moe.experts.{expert_id}.{_EXPERT_PROJECTIONS[proj]}.{tail}"
    if name.startswith(_GDP_PREFIX):
        attn = name.removeprefix(_GDP_PREFIX)
        if layer_type in ("linear_attention", "shortcut_moe_gdp"):
            return None
        if attn.startswith("indexer."):
            return f"self_attn.{attn}"
        proj, _, tail = attn.partition(".")
        return f"self_attn.{_ATTENTION_PROJECTIONS[proj]}.{tail}"
    raise KeyError(f"Unexpected Mistral 5 block tensor: {name}")


def mistral_large_5_module_names(module: str, text: dict[str, Any]) -> list[str]:
    """SGLang module prefixes of a Mistral module, in the target model and in
    the MTP draft."""
    if module == "mtp_linear":
        return ["mtp.eh_proj"]
    if module.startswith("mtp_layers.0."):
        mapped = map_block_tensor(
            module.removeprefix("mtp_layers.0.") + ".weight", "shortcut_moe_attn"
        )
        return [f"mtp.block.{mapped.removesuffix('.weight')}"]
    match = _LAYER_RE.match(module + ".weight")
    if match is None:
        return []
    layer_id = mistral_large_5_layer_index(text)[int(match.group(1))]
    mapped = map_block_tensor(match.group(2), text["layer_types"][layer_id])
    if mapped is None:
        return []
    return [f"{TEXT_PREFIX}layers.{layer_id}.{mapped.removesuffix('.weight')}"]
