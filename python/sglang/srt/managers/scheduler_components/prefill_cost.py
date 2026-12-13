from __future__ import annotations

import logging
from typing import Any, Sequence

import msgspec

logger = logging.getLogger(__name__)


class PrefillCost(msgspec.Struct, frozen=True, kw_only=True):
    """Prefill compute in token equivalents, from the model's FLOPs.

    A new token costs 1 plus, for each position of context it attends to, the
    attention FLOPs per (token, context position) over the FLOPs of the rest of
    the model per token. Sliding-window layers attend to at most
    `sliding_window` positions. Kernel efficiency is not modelled: the ratio
    is a FLOPs count, the same on every GPU.
    """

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
        v_dim = model_config.v_head_dim
        # Q, K, V and O projections of one layer, per token.
        attn_proj = 2 * hidden * (heads * qk_dim + kv_heads * (qk_dim + v_dim))
        attn_proj += 2 * heads * v_dim * hidden
        # Gate, up and down projections of the experts a token runs through,
        # or of the dense MLP.
        top_k = getattr(hf_config, "num_experts_per_tok", None)
        moe_width = getattr(hf_config, "moe_intermediate_size", None)
        if top_k and moe_width:
            shared = getattr(hf_config, "n_shared_experts", None) or getattr(
                hf_config, "num_shared_experts", 0
            )
            mlp_width = moe_width * (top_k + (shared or 0))
        else:
            mlp_width = getattr(hf_config, "intermediate_size", 0) or 0
        linear_flops = (attn_proj + 6 * hidden * mlp_width) * (
            model_config.num_hidden_layers
        )
        # QK^T and PV of one layer, per (token, context position).
        attn_flops = 2 * heads * (qk_dim + v_dim)
        window_layers = len(model_config.swa_attention_layer_ids or ())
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
        """Cost of one new token that attends to `context` positions."""
        return (
            1.0
            + self.full_context_ratio * context
            + self.window_context_ratio * min(context, self.sliding_window)
        )

    def forward(self, extend_lens: Sequence[int], seq_lens: Sequence[int]) -> float:
        """Cost of a prefill forward, charging each row's new tokens at the
        row's full sequence length."""
        return sum(e * self.token(s) for e, s in zip(extend_lens, seq_lens))
