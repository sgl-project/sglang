from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

import msgspec

from sglang.srt.configs.model_config import AttentionArch

logger = logging.getLogger(__name__)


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
        # HF configs name the MLP widths per model family; one not read here
        # (e.g. DBRX's ffn_config) counts as no MLP and overstates attention.
        top_k = getattr(hf_config, "num_experts_per_tok", None) or 1
        moe_width = getattr(hf_config, "moe_intermediate_size", None)
        if moe_width:
            shared = getattr(hf_config, "n_shared_experts", None) or getattr(
                hf_config, "num_shared_experts", 0
            )
            mlp_width = moe_width * (top_k + (shared or 0))
        else:
            # Mixtral-style MoE configs give the expert width as intermediate_size.
            mlp_width = (getattr(hf_config, "intermediate_size", 0) or 0) * top_k
        linear_flops = (attn_proj + 6 * hidden * mlp_width) * (
            model_config.num_hidden_layers
        )
        attn_flops = 2 * heads * (qk_dim + v_dim)
        window_layers = len(model_config.swa_attention_layer_ids or ())
        if not window_layers:
            # Outside the hybrid-SWA split, window layers are named only in the
            # HF config's layer_types, which older configs lack.
            layer_types = getattr(hf_config, "layer_types", None) or ()
            window_layers = sum(t == "sliding_attention" for t in layer_types)
        window = model_config.sliding_window_size if window_layers else 0
        full_layers = model_config.num_attention_layers - window_layers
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
