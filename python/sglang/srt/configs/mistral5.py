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
"""Configuration for Mistral 5 Nano & Flash ("NemoChonk").

Handles both native Mistral ``params.json`` (adapted via ``mistral_utils``) and
HF ``config.json`` checkpoints, preserving every Nano vs Flash architectural
and quantization field:

- ``moe_router_bias_space``: ``"score"`` (Nano) vs ``"logit"`` (Flash)
- ``gdp_decay_lower_bound``: ``None`` (Nano) vs ``-20.0`` (Flash)
- ``mtp_shortcut_moe``: ``True`` (Nano) vs ``False`` (Flash)
- Non-expert quantization: Nano ships BF16 weights with F32 ``*.qscale_weight``
  UE8M0 ``[1, 32]`` scales; Flash ships pure BF16 non-experts; both ship packed
  OCP MXFP4 routed experts (``PackMxfp4RoutedExperts``).
"""

from __future__ import annotations

from typing import Any, Optional

from transformers import PixtralVisionConfig, PretrainedConfig

from sglang.srt.configs.linear_attn_model_registry import (
    LinearAttnModelSpec,
    register_linear_attn_model,
)
from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateShape,
    mamba2_state_dtype,
)

TEXT_MODEL_TYPE = "mistral5_text"
VLM_MODEL_TYPE = "mistral5"

CAUSAL_ARCH = "Mistral5ForCausalLM"
VLM_ARCH = "Mistral5ForConditionalGeneration"
MTP_ARCH = "Mistral5ForCausalLMMTP"

GDP_LAYER_TYPES = ("linear_attention", "shortcut_moe_gdp")
ATTENTION_LAYER_TYPES = ("full_attention", "shortcut_moe_attn")
MOE_LAYER_TYPES = ("moe", "shortcut_moe_gdp", "shortcut_moe_attn")
VALID_LAYER_TYPES = (
    "linear_attention",
    "mlp",
    "full_attention",
    "moe",
    "shortcut_moe_gdp",
    "shortcut_moe_attn",
)


def parse_mistral5_hybrid_pattern(
    pattern: str, *, shortcut_moe_pos1: bool = True
) -> tuple[list[str], list[int]]:
    """Collapse a Megatron hybrid pattern (``M``, ``-``, ``*``, ``E``) into
    physical decoder blocks and their checkpoint ``layers.<idx>`` indices.

    When ``shortcut_moe_pos1`` is True, each ``ME`` or ``*E`` pair shares the
    preceding mixer's checkpoint layer index (e.g. 72 slots -> 44 blocks on
    Nano, 92 slots -> 56 blocks on Flash).
    """
    if not pattern:
        raise ValueError("Mistral 5 hybrid_layer_pattern must be non-empty.")

    layer_types: list[str] = []
    ckpt_layer_ids: list[int] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if (
            shortcut_moe_pos1
            and ch in ("M", "*")
            and i + 1 < n
            and pattern[i + 1] == "E"
        ):
            layer_types.append("shortcut_moe_gdp" if ch == "M" else "shortcut_moe_attn")
            ckpt_layer_ids.append(i)
            i += 2
            continue
        if ch == "M":
            layer_types.append("linear_attention")
        elif ch == "-":
            layer_types.append("mlp")
        elif ch == "*":
            layer_types.append("full_attention")
        elif ch == "E":
            layer_types.append("moe")
        else:
            raise ValueError(
                f"Unknown symbol {ch!r} at index {i} in hybrid_layer_pattern={pattern!r}."
            )
        ckpt_layer_ids.append(i)
        i += 1
    return layer_types, ckpt_layer_ids


def mistral5_gdp_value_dim(config: PretrainedConfig) -> int:
    return config.gdp_num_heads * config.gdp_head_dim


def mistral5_gdp_key_dim(config: PretrainedConfig) -> int:
    return config.gdp_num_groups * config.gdp_key_head_dim


def mistral5_gdp_conv_dim(config: PretrainedConfig) -> int:
    """Conv channels: n value blocks, then n key blocks and the query."""
    n = config.gdp_num_householder
    return n * mistral5_gdp_value_dim(config) + (n + 1) * mistral5_gdp_key_dim(config)


class Mistral5TextConfig(PretrainedConfig):
    """Text backbone configuration for Mistral 5 Nano and Flash."""

    model_type = TEXT_MODEL_TYPE

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 3072,
        intermediate_size: int = 12288,
        num_hidden_layers: Optional[int] = None,
        raw_num_layers: Optional[int] = None,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 1,
        head_dim: int = 256,
        hidden_act: str = "relu2",
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        tie_word_embeddings: bool = False,
        max_position_embeddings: int = 1048576,
        max_seq_len: Optional[int] = None,
        # Hybrid layer layout
        hybrid_layer_pattern: Optional[str] = None,
        layer_naming_convention: str = "megatron",
        layer_types: Optional[list[str]] = None,
        ckpt_layer_ids: Optional[list[int]] = None,
        nope_layer_flags: Optional[list[bool]] = None,
        # GDP (Gated Delta Product)
        gdp_num_householder: int = 3,
        gdp_num_heads: int = 24,
        gdp_num_groups: Optional[int] = None,
        gdp_key_head_dim: int = 128,
        gdp_head_dim: int = 64,
        gdp_conv_kernel: int = 4,
        gdp_output_gate: str = "mamba2",
        gdp_decay_activation: str = "softplus",
        gdp_decay_lower_bound: Optional[float] = None,
        gdp_norm_eps: Optional[float] = None,
        # DSA (DeepSeek-style Sparse Attention over MQA)
        index_topk: int = 2048,
        index_n_heads: int = 4,
        index_head_dim: int = 128,
        index_rope_head_dim: int = 0,
        indexer_match_nope: bool = True,
        indexer_ssmax_scaling: bool = False,
        indexer_norm_eps: float = 1e-6,
        dsa_fp8_indexer: bool = True,
        dsa_fp8_kv_cache: bool = True,
        dsa_fp8_kv_cache_scale_floor: float = 0.0,
        index_kv_dtype: Optional[str] = None,
        # Latent Shortcut MoE
        n_routed_experts: int = 512,
        num_experts_per_tok: int = 10,
        n_group: int = 1,
        topk_group: int = 1,
        routed_scaling_factor: float = 3.16,
        moe_intermediate_size: int = 4096,
        n_shared_experts: int = 1,
        moe_shared_expert_intermediate_size: Optional[int] = None,
        moe_latent_size: int = 768,
        expert_latent_rms_norm: bool = True,
        shortcut_moe_pos1: bool = True,
        moe_renorm_strategy: str = "NORMALIZED_SIGMOID",
        use_load_balancing_bias: bool = True,
        moe_router_bias_space: str = "score",
        experts_fake_quant: Optional[str] = "mxfp4",
        pack_mxfp4_routed_experts: bool = True,
        # FFN / Wide Residual / Head
        ffn_type: str = "squared_relu",
        activation_clamp_value: float = 16.0,
        unemb_logits_in_fp32: bool = True,
        wide_residual_num_streams: int = 3,
        wide_residual_wide_embedding: bool = False,
        wide_residual_write_init_scale: float = 0.01,
        wide_residual_retention_init: float = 0.999,
        wide_residual_retention_max_forget: float = 0.1,
        # MTP (built-in multi-token prediction)
        num_nextn_predict_layers: int = 3,
        mtp_n_layers: int = 1,
        mtp_is_moe: bool = True,
        mtp_shortcut_moe: bool = False,
        mtp_norm_strategy: str = "megatron",
        mtp_target_activation_layers: str = "-1",
        mtp_nope: Optional[str] = "nope",
        mtp_dsa_config: Optional[dict[str, Any]] = None,
        mtp_config: Optional[dict[str, Any]] = None,
        # Misc Mistral flags
        ssmax_scaling: bool = False,
        lerope: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.max_seq_len = (
            max_position_embeddings if max_seq_len is None else max_seq_len
        )

        # Hybrid layer layout: derive collapsed physical blocks when pattern given.
        self.hybrid_layer_pattern = hybrid_layer_pattern
        self.layer_naming_convention = layer_naming_convention
        self.shortcut_moe_pos1 = shortcut_moe_pos1

        if layer_types is None and hybrid_layer_pattern is not None:
            layer_types, parsed_ckpt_ids = parse_mistral5_hybrid_pattern(
                hybrid_layer_pattern, shortcut_moe_pos1=shortcut_moe_pos1
            )
            if ckpt_layer_ids is None:
                ckpt_layer_ids = parsed_ckpt_ids
            if raw_num_layers is None:
                raw_num_layers = len(hybrid_layer_pattern)
        elif layer_types is not None:
            unknown = sorted(set(layer_types) - set(VALID_LAYER_TYPES))
            if unknown:
                raise ValueError(f"Unsupported Mistral 5 layer_types: {unknown}")
            if ckpt_layer_ids is None:
                ckpt_layer_ids = list(range(len(layer_types)))
            if raw_num_layers is None:
                raw_num_layers = (
                    len(hybrid_layer_pattern)
                    if hybrid_layer_pattern is not None
                    else len(layer_types)
                )
        else:
            count = 0 if num_hidden_layers is None else num_hidden_layers
            layer_types = ["full_attention"] * count
            ckpt_layer_ids = list(range(count))
            if raw_num_layers is None:
                raw_num_layers = count

        if len(ckpt_layer_ids) != len(layer_types):
            raise ValueError(
                f"ckpt_layer_ids length ({len(ckpt_layer_ids)}) != "
                f"layer_types length ({len(layer_types)})."
            )

        self.ckpt_layer_ids = [int(i) for i in ckpt_layer_ids]
        self.num_hidden_layers = len(layer_types)
        self.raw_num_layers = int(raw_num_layers)
        self.linear_layer_ids = [
            i for i, t in enumerate(layer_types) if t in GDP_LAYER_TYPES
        ]
        self.full_attention_layer_ids = [
            i for i, t in enumerate(layer_types) if t in ATTENTION_LAYER_TYPES
        ]
        self.moe_layer_ids = [
            i for i, t in enumerate(layer_types) if t in MOE_LAYER_TYPES
        ]
        self.nope_layer_flags = (
            list(nope_layer_flags)
            if nope_layer_flags is not None
            else [True] * self.num_hidden_layers
        )

        # GDP
        self.gdp_num_householder = int(gdp_num_householder)
        self.gdp_num_heads = int(gdp_num_heads)
        self.gdp_num_groups = (
            int(gdp_num_heads) if gdp_num_groups is None else int(gdp_num_groups)
        )
        self.gdp_key_head_dim = int(gdp_key_head_dim)
        self.gdp_head_dim = int(gdp_head_dim)
        self.gdp_conv_kernel = int(gdp_conv_kernel)
        self.gdp_output_gate = gdp_output_gate
        self.gdp_decay_activation = gdp_decay_activation
        self.gdp_decay_lower_bound = (
            None if gdp_decay_lower_bound is None else float(gdp_decay_lower_bound)
        )
        self.gdp_norm_eps = (
            float(rms_norm_eps) if gdp_norm_eps is None else float(gdp_norm_eps)
        )

        # DSA
        self.index_topk = int(index_topk)
        self.index_n_heads = int(index_n_heads)
        self.index_head_dim = int(index_head_dim)
        self.index_rope_head_dim = int(index_rope_head_dim)
        self.indexer_match_nope = bool(indexer_match_nope)
        self.indexer_ssmax_scaling = bool(indexer_ssmax_scaling)
        self.indexer_norm_eps = float(indexer_norm_eps)
        self.dsa_fp8_indexer = bool(dsa_fp8_indexer)
        self.dsa_fp8_kv_cache = bool(dsa_fp8_kv_cache)
        self.dsa_fp8_kv_cache_scale_floor = float(dsa_fp8_kv_cache_scale_floor)
        self.index_kv_dtype = (
            index_kv_dtype
            if index_kv_dtype is not None
            else ("fp8" if self.dsa_fp8_indexer else "bf16")
        )

        # MoE
        if moe_router_bias_space not in ("score", "logit"):
            raise ValueError(
                f"Unsupported moe_router_bias_space={moe_router_bias_space!r}; "
                "expected 'score' (Nano) or 'logit' (Flash)."
            )
        self.n_routed_experts = int(n_routed_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.n_group = int(n_group)
        self.topk_group = int(topk_group)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.n_shared_experts = int(n_shared_experts)
        self.moe_shared_expert_intermediate_size = (
            self.n_shared_experts * self.moe_intermediate_size
            if moe_shared_expert_intermediate_size is None
            else int(moe_shared_expert_intermediate_size)
        )
        self.moe_latent_size = int(moe_latent_size)
        self.expert_latent_rms_norm = bool(expert_latent_rms_norm)
        self.moe_renorm_strategy = moe_renorm_strategy
        self.use_load_balancing_bias = bool(use_load_balancing_bias)
        self.moe_router_bias_space = moe_router_bias_space
        self.experts_fake_quant = experts_fake_quant
        self.pack_mxfp4_routed_experts = bool(pack_mxfp4_routed_experts)

        # FFN / Wide Residual / Head
        self.ffn_type = ffn_type
        self.activation_clamp_value = float(activation_clamp_value)
        self.unemb_logits_in_fp32 = bool(unemb_logits_in_fp32)
        # LogitsProcessor reads enable_lm_head_output_fp32 to emit FP32 logits
        # directly via torch.mm(..., out_dtype=torch.float32) without casting
        # the 262k-vocab LM head weight to FP32.
        self.enable_lm_head_output_fp32 = self.unemb_logits_in_fp32
        self.wide_residual_num_streams = int(wide_residual_num_streams)
        self.wide_residual_wide_embedding = bool(wide_residual_wide_embedding)
        self.wide_residual_write_init_scale = float(wide_residual_write_init_scale)
        self.wide_residual_retention_init = float(wide_residual_retention_init)
        self.wide_residual_retention_max_forget = float(
            wide_residual_retention_max_forget
        )

        # MTP
        self.num_nextn_predict_layers = int(num_nextn_predict_layers)
        self.mtp_n_layers = int(mtp_n_layers)
        self.mtp_is_moe = bool(mtp_is_moe)
        self.mtp_shortcut_moe = bool(mtp_shortcut_moe)
        self.mtp_norm_strategy = mtp_norm_strategy
        self.mtp_target_activation_layers = mtp_target_activation_layers
        self.mtp_nope = mtp_nope
        self.mtp_dsa_config = dict(mtp_dsa_config) if mtp_dsa_config else None
        self.mtp_config = dict(mtp_config) if mtp_config else None

        self.ssmax_scaling = bool(ssmax_scaling)
        self.lerope = bool(lerope)

        if "dtype" not in kwargs and "torch_dtype" not in kwargs:
            kwargs["dtype"] = "bfloat16"
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        # Set after super().__init__ because transformers v5's PretrainedConfig
        # validate_layer_type rejects shortcut_moe_gdp / shortcut_moe_attn / mlp.
        self.layer_types = list(layer_types)

    @property
    def mamba2_cache_params(self) -> Mamba2CacheParams:
        """Per-request GDP state for ``GDPAttnBackend``: conv window over
        ``[V0..Vn-1, K0..Kn-1, Q]`` and one FP32 ``[H, V, K]`` recurrent state
        per GDP layer."""
        from sglang.srt.runtime_context import get_parallel

        if self.gdp_num_heads != self.gdp_num_groups:
            raise ValueError(
                "Mistral 5 GDP requires gdp_num_groups == gdp_num_heads, "
                f"got {self.gdp_num_groups} vs {self.gdp_num_heads}."
            )
        n = self.gdp_num_householder
        value_dim = mistral5_gdp_value_dim(self)
        key_dim = mistral5_gdp_key_dim(self)
        if ((n + 1) * self.gdp_num_groups) % 2 != 0:
            raise ValueError(
                f"Mistral 5 GDP requires (num_householder + 1) * gdp_num_groups "
                f"to be even, got ({n} + 1) * {self.gdp_num_groups}."
            )
        shape = Mamba2StateShape.create(
            tp_world_size=get_parallel().attn_tp_size,
            intermediate_size=n * value_dim,
            n_groups=(n + 1) * self.gdp_num_groups // 2,
            num_heads=self.gdp_num_heads,
            head_dim=self.gdp_head_dim,
            state_size=self.gdp_key_head_dim,
            conv_kernel=self.gdp_conv_kernel,
            conv_shard_groups=[value_dim] * n + [key_dim] * (n + 1),
        )
        assert shape.conv_dim == mistral5_gdp_conv_dim(self), (
            shape.conv_dim,
            mistral5_gdp_conv_dim(self),
        )
        return Mamba2CacheParams(
            shape=shape,
            layers=self.linear_layer_ids,
            dtype=mamba2_state_dtype(self),
        )


class Mistral5Config(PretrainedConfig):
    """Multimodal VLM configuration for Mistral 5 (text backbone + 30L Pixtral ViT)."""

    model_type = VLM_MODEL_TYPE
    sub_configs = {
        "text_config": Mistral5TextConfig,
        "vision_config": PixtralVisionConfig,
    }

    def __init__(
        self,
        text_config: Optional[dict[str, Any] | Mistral5TextConfig] = None,
        vision_config: Optional[dict[str, Any] | PixtralVisionConfig] = None,
        image_token_id: int = 10,
        image_break_token_id: int = 12,
        image_end_token_id: int = 13,
        spatial_merge_size: int = 2,
        **kwargs,
    ):
        if isinstance(text_config, dict):
            text_config = Mistral5TextConfig(**text_config)
        elif text_config is None:
            text_config = Mistral5TextConfig()
        self.text_config = text_config

        if isinstance(vision_config, dict):
            vc_dict = dict(vision_config)
            image_token_id = vc_dict.get("image_token_id", image_token_id)
            image_break_token_id = vc_dict.get(
                "image_break_token_id", image_break_token_id
            )
            image_end_token_id = vc_dict.get("image_end_token_id", image_end_token_id)
            spatial_merge_size = vc_dict.get("spatial_merge_size", spatial_merge_size)
            vision_config = PixtralVisionConfig(**vc_dict)
        elif vision_config is None:
            vision_config = PixtralVisionConfig()
        self.vision_config = vision_config

        self.image_token_id = int(image_token_id)
        # Alias read by PixtralProcessor.
        self.image_token_index = self.image_token_id
        self.image_break_token_id = int(image_break_token_id)
        self.image_end_token_id = int(image_end_token_id)
        self.spatial_merge_size = int(spatial_merge_size)
        self.tie_word_embeddings = getattr(text_config, "tie_word_embeddings", False)

        if "dtype" not in kwargs and "torch_dtype" not in kwargs:
            kwargs["dtype"] = "bfloat16"
        super().__init__(tie_word_embeddings=self.tie_word_embeddings, **kwargs)

    def get_text_config(self, decoder: bool = False) -> Mistral5TextConfig:
        del decoder
        return self.text_config


def is_mistral5_text_config(config: Any) -> bool:
    return (
        isinstance(config, Mistral5TextConfig)
        or getattr(config, "model_type", None) == TEXT_MODEL_TYPE
    )


def is_mistral5_config(config: Any) -> bool:
    if isinstance(config, (Mistral5Config, Mistral5TextConfig)):
        return True
    model_type = getattr(config, "model_type", None)
    if model_type in (VLM_MODEL_TYPE, TEXT_MODEL_TYPE):
        return True
    text_config = getattr(config, "text_config", None)
    return text_config is not None and is_mistral5_text_config(text_config)


def mistral5_dsa_index_head_dim(hf_config: Any) -> Optional[int]:
    """Index-key width when Mistral 5 DSA serves this model's target attention,
    else None. The MTP draft's attention is dense, so its KV pool has no index
    cache."""
    if not isinstance(hf_config, PretrainedConfig):
        return None
    if (hf_config.architectures or [None])[0] == MTP_ARCH:
        return None
    text_config = hf_config.get_text_config()
    if is_mistral5_text_config(text_config):
        return int(text_config.index_head_dim)
    return None


def _is_mistral5_target_config(config: PretrainedConfig) -> bool:
    # MTP draft has 1 DSA+MoE layer and zero GDP layers, so it must not enroll
    # in the hybrid linear-attention backend / Mamba pool.
    archs = getattr(config, "architectures", None) or ()
    if archs and archs[0] == MTP_ARCH:
        return False
    return is_mistral5_text_config(config.get_text_config())


def _unwrap_mistral5_text_config(config: PretrainedConfig) -> Mistral5TextConfig:
    return config.get_text_config()


register_linear_attn_model(
    LinearAttnModelSpec(
        config_class=PretrainedConfig,
        config_predicate=_is_mistral5_target_config,
        config_view=_unwrap_mistral5_text_config,
        backend_class_name=(
            "sglang.srt.layers.attention.mistral5_gdp_backend.Mistral5GDPAttnBackend"
        ),
        arch_names=[CAUSAL_ARCH, VLM_ARCH],
        uses_mamba_radix_cache=True,
        support_mamba_cache=True,
        support_mamba_cache_extra_buffer=True,
        full_attn_backend_factory_name=(
            "sglang.srt.layers.attention.mistral5_dsa_backend."
            "create_mistral5_dsa_backend"
        ),
    )
)
