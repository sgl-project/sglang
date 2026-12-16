from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence

import msgspec
from transformers import (
    DeepseekV2Config,
    DeepseekV3Config,
    GptOssConfig,
    LlamaConfig,
    MistralConfig,
    MixtralConfig,
    Qwen2Config,
    Qwen2MoeConfig,
    Qwen3Config,
    Qwen3MoeConfig,
)

from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.configs.model_config import AttentionArch, mixed_sliding_layer_types
from sglang.srt.configs.muse_spark import MuseSparkTextConfig
from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig, Qwen3_5TextConfig
from sglang.srt.configs.qwen3_next import Qwen3NextConfig

logger = logging.getLogger(__name__)


def _dense_width(c) -> int:
    return c.intermediate_size


def _mixtral_width(c) -> int:
    return c.intermediate_size * c.num_experts_per_tok


def _routed_width(c) -> int:
    return c.moe_intermediate_size * c.num_experts_per_tok


def _shared_width_experts(c) -> int:
    return _routed_width(c) + c.shared_expert_intermediate_size


def _deepseek_width(c) -> int:
    return c.moe_intermediate_size * (c.num_experts_per_tok + c.n_shared_experts)


def _muse_spark_width(c) -> int:
    return c.moe_intermediate_size * (c.num_experts_per_tok + c.num_shared_experts)


# Summed width of the MLPs one token runs in a layer. Keyed by exact class:
# a subclass may change the layout (Qwen3.5 dense subclasses Qwen3-Next).
_MLP_WIDTH: dict[type, Callable[[Any], int]] = {
    LlamaConfig: _dense_width,
    MistralConfig: _dense_width,
    Qwen2Config: _dense_width,
    Qwen3Config: _dense_width,
    Qwen3_5TextConfig: _dense_width,
    MixtralConfig: _mixtral_width,
    GptOssConfig: _mixtral_width,
    Qwen3MoeConfig: _routed_width,
    Qwen2MoeConfig: _shared_width_experts,
    Qwen3NextConfig: _shared_width_experts,
    Qwen3_5MoeTextConfig: _shared_width_experts,
    DeepseekV2Config: _deepseek_width,
    DeepseekV3Config: _deepseek_width,
    MuseSparkTextConfig: _muse_spark_width,
}


def _mlp_width(hf_config: Any) -> int:
    width = _MLP_WIDTH.get(type(hf_config))
    if width is None:
        raise ValueError(
            "--prefill-long-chunk-tokens and --prefill-pace-min-forward-tokens "
            f"do not support {type(hf_config).__name__}: its MLP layout is unknown"
        )
    return width(hf_config)


# The classes above that declare a layer_types field.
_LAYER_TYPED = (
    Qwen2Config,
    Qwen2MoeConfig,
    Qwen3Config,
    GptOssConfig,
    MuseSparkTextConfig,
)


def _window_layer_count(model_config: Any) -> int:
    if model_config.swa_attention_layer_ids:
        return len(model_config.swa_attention_layer_ids)
    # Without the hybrid-SWA split (e.g. --disable-hybrid-swa-memory),
    # only layer_types names the window layers.
    hf_config = model_config.hf_text_config
    layer_types = mixed_sliding_layer_types(hf_config)
    if layer_types is None and type(hf_config) in _LAYER_TYPED:
        # Also all-sliding schedules, which the mixed-layer helper leaves out.
        layer_types = (hf_config.layer_types or ())[: hf_config.num_hidden_layers]
    return sum(t == "sliding_attention" for t in layer_types or ())


def _attention_layer_count(model_config: Any) -> int:
    # Linear-attention layers (GDN, Mamba, KDA) hold a fixed-size state.
    hybrid = mambaish_config(model_config)
    if hybrid is None:
        return model_config.num_attention_layers
    return len(hybrid.full_attention_layer_ids)


class PrefillCost(msgspec.Struct, frozen=True, kw_only=True):
    """Prefill compute in token equivalents: a new token costs 1 plus, per
    context position it attends to, the model's attention FLOPs per (token,
    position) over its other FLOPs per token. Sliding-window layers attend to
    at most `sliding_window` positions. A FLOPs ratio, the same on every GPU."""

    full_context_ratio: float = 0.0
    window_context_ratio: float = 0.0
    sliding_window: int = 0

    @classmethod
    def from_model_config(cls, model_config: Any) -> PrefillCost:
        hf_config = model_config.hf_text_config
        hidden = model_config.hidden_size
        heads = model_config.num_attention_heads or 0
        kv_heads = model_config.get_total_num_kv_heads() if heads else 0
        qk_dim = model_config.head_dim
        if model_config.attention_arch == AttentionArch.MLA:
            # Under MLA head_dim is a kernel layout size, not the q.k width.
            qk_dim = hf_config.qk_nope_head_dim + hf_config.qk_rope_head_dim
        v_dim = model_config.v_head_dim
        attn_proj = 2 * hidden * (heads * qk_dim + kv_heads * (qk_dim + v_dim))
        attn_proj += 2 * heads * v_dim * hidden
        linear_flops = (attn_proj + 6 * hidden * _mlp_width(hf_config)) * (
            model_config.num_hidden_layers
        )
        attn_flops = 2 * heads * (qk_dim + v_dim)
        window_layers = _window_layer_count(model_config)
        window = model_config.sliding_window_size if window_layers else 0
        full_layers = _attention_layer_count(model_config) - window_layers
        if linear_flops <= 0 or attn_flops <= 0:
            logger.info("Prefill cost counts new tokens only: no attention FLOPs.")
            return cls()
        return cls(
            full_context_ratio=attn_flops * full_layers / linear_flops,
            window_context_ratio=attn_flops * window_layers / linear_flops,
            sliding_window=window or 0,
        )

    def token(self, context: int) -> float:
        return (
            1.0
            + self.full_context_ratio * context
            + self.window_context_ratio * min(context, self.sliding_window)
        )

    def forward(self, *, extend_lens: Sequence[int], seq_lens: Sequence[int]) -> float:
        return sum(e * self.token(s) for e, s in zip(extend_lens, seq_lens))


# --prefill-long-chunk-tokens caps chunks only from this many computed tokens
# on, and never below this many pages. Not tuned; safe to change.
LONG_CHUNK_MIN_COMPUTED = 65536
LONG_CHUNK_MIN_PAGES = 16


class LongChunkCap(msgspec.Struct, frozen=True, kw_only=True):
    tokens: int
    cost: PrefillCost

    @classmethod
    def from_args(
        cls, *, tokens: Optional[int], model_config: Any
    ) -> Optional[LongChunkCap]:
        if tokens is None:
            return None
        return cls(tokens=tokens, cost=PrefillCost.from_model_config(model_config))

    def limit(
        self, *, computed: int, budget: int, page_size: int, limit: Optional[int]
    ) -> Optional[int]:
        if computed < LONG_CHUNK_MIN_COMPUTED:
            return limit
        cap = int(self.tokens / self.cost.token(computed))
        cap = max(cap // page_size * page_size, LONG_CHUNK_MIN_PAGES * page_size)
        if cap >= (budget if limit is None else limit):
            return limit
        return cap
