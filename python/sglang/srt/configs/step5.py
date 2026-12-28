# SPDX-License-Identifier: Apache-2.0
"""Step5 text and vision-language checkpoint configurations."""

from typing import Any

import msgspec
from transformers.configuration_utils import PretrainedConfig

from sglang.srt.configs.draft_model_config import register_draft_model_arch
from sglang.srt.configs.step3p7 import Step3p7Config, Step3p7VisionEncoderConfig


class Step5Config(PretrainedConfig):
    model_type = "step5"
    architectures = ["Step5ForCausalLM"]

    def __init__(
        self,
        hidden_size: int = 4096,
        intermediate_size: int = 13824,
        num_attention_heads: int = 64,
        num_attention_groups: int = 4,
        num_hidden_layers: int = 92,
        head_dim: int = 192,
        vocab_size: int = 128896,
        rms_norm_eps: float = 1e-5,
        max_position_embeddings: int = 1048576,
        rope_theta: list[float] | None = None,
        rope_scaling: dict[str, Any] | None = None,
        partial_rotary_factors: list[float] | None = None,
        layer_types: list[str] | None = None,
        sliding_window: int = 512,
        moe_intermediate_size: int = 1536,
        share_expert_dim: int = 1536,
        moe_num_experts: int = 352,
        moe_top_k: int = 8,
        moe_router_scaling_factor: float = 1.0,
        moe_layers_enum: str | None = None,
        swiglu_limits: list[float] | None = None,
        swiglu_limits_shared: list[float] | None = None,
        sparse_config: dict[str, Any] | None = None,
        num_nextn_predict_layers: int = 0,
        **kwargs: Any,
    ) -> None:
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_attention_groups = num_attention_groups
        self.num_hidden_layers = num_hidden_layers
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.partial_rotary_factors = partial_rotary_factors
        self.layer_types = list(layer_types) if layer_types else None
        self.sliding_window = sliding_window
        self.is_hybrid_swa = True
        self.moe_intermediate_size = moe_intermediate_size
        self.share_expert_dim = share_expert_dim
        self.moe_num_experts = moe_num_experts
        self.moe_top_k = moe_top_k
        self.moe_router_scaling_factor = moe_router_scaling_factor
        self.moe_layers_enum = moe_layers_enum
        self.moe_layer_list = (
            sorted(int(i) for i in moe_layers_enum.split(","))
            if moe_layers_enum
            else []
        )
        self.swiglu_limits = swiglu_limits
        self.swiglu_limits_shared = swiglu_limits_shared
        self.sparse_config = sparse_config or {}
        self.num_nextn_predict_layers = num_nextn_predict_layers
        super().__init__(**kwargs)

    @property
    def mtp_local_layer_ids(self) -> list[int]:
        layer_types = self.layer_types or []
        return [
            depth
            for depth in range(self.num_nextn_predict_layers)
            if self.num_hidden_layers + depth < len(layer_types)
            and layer_types[self.num_hidden_layers + depth] == "sliding_attention"
        ]

    def wrap_attention_backend(self, runner, full_attn_backend):
        from sglang.srt.layers.attention.step5_backend import (
            wrap_step5_attention_backend,
        )

        return wrap_step5_attention_backend(runner, full_attn_backend)


class Step5VLConfig(Step3p7Config):
    model_type = "step5_vl"
    architectures = ["Step5ForConditionalGeneration"]

    def __init__(
        self,
        vision_config: dict | Step3p7VisionEncoderConfig | None = None,
        text_config: dict | PretrainedConfig | None = None,
        **kwargs: Any,
    ) -> None:
        if text_config is None or isinstance(text_config, dict):
            text_config = Step5Config(**(text_config or {}))
        super().__init__(vision_config=vision_config, text_config=text_config, **kwargs)


_KERNEL_SUPPORTED_VALUES = {
    "head_dim": frozenset({192}),
    "index_head_dim": frozenset({256}),
    "index_rope_dim": frozenset({32}),
    "index_k_heads": frozenset({1}),
    "region_size": frozenset({8}),
    "topk": frozenset({512}),
    "sliding_window": frozenset({512}),
}


class Step5AttentionProfile(msgspec.Struct, frozen=True, kw_only=True):
    hidden_size: int
    head_dim: int
    num_heads: int
    num_kv_heads: int
    index_head_dim: int
    index_num_heads: int
    index_rope_dim: int
    index_k_heads: int
    provider_groups: int
    region_size: int
    topk: int
    sliding_window: int


def parse_step5_attention_profile(config: Step5Config) -> Step5AttentionProfile:
    sparse = config.sparse_config
    profile = Step5AttentionProfile(
        hidden_size=config.hidden_size,
        head_dim=config.head_dim,
        num_heads=config.num_attention_heads,
        num_kv_heads=config.num_attention_groups,
        index_head_dim=sparse["proxy_dim"],
        index_num_heads=sparse["sparse_indexer_num_heads"],
        index_rope_dim=sparse["sparse_indexer_rope_dim"],
        index_k_heads=sparse["sparse_indexer_num_k_heads"],
        provider_groups=sparse["num_provider_groups"],
        region_size=sparse["region_block_size"],
        topk=sparse["topk"],
        sliding_window=config.sliding_window,
    )
    values = msgspec.structs.asdict(profile)
    unsupported = {
        name: values[name]
        for name, supported in _KERNEL_SUPPORTED_VALUES.items()
        if values[name] not in supported
    }
    if unsupported:
        raise ValueError(f"Step5 kernels do not support {unsupported}")
    return profile


def step5_verify_tokens(
    *, speculative_algorithm: str | None, speculative_num_draft_tokens: int | None
) -> int:
    if speculative_algorithm is None:
        return 1
    return speculative_num_draft_tokens or 1


def step5_ring_capacity(*, region_size: int, tokens_per_forward: int) -> int:
    return -(-(region_size - 1 + tokens_per_forward) // region_size) * region_size


for _arch in ("Step5ForCausalLM", "Step5ForConditionalGeneration"):
    register_draft_model_arch(
        _arch, "Step5MTP", promote_text_config=True, deepcopy_config=True
    )
