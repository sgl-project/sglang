"""Lara Mini configuration."""

from transformers import PretrainedConfig

from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateShape,
    mamba2_state_dtype,
)
from sglang.srt.runtime_context import linear_attn_tp_size

LINEAR_ATTENTION = "linear_attention"
SLIDING_ATTENTION = "sliding_attention"
FULL_ATTENTION = "full_attention"

# The released pattern, with period 5.
_DEFAULT_LAYER_PATTERN = (
    LINEAR_ATTENTION,
    SLIDING_ATTENTION,
    LINEAR_ATTENTION,
    FULL_ATTENTION,
    SLIDING_ATTENTION,
)


class LaraMiniConfig(PretrainedConfig):
    """Lara Mini: each layer is a Gated DeltaNet (`linear_attention`), sliding-window
    attention with RoPE (`sliding_attention`) or global attention without positional
    encoding (`full_attention`), followed by a MoE with one ungated shared expert."""

    model_type = "lara_mini"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 1024,
        num_hidden_layers: int = 34,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 131072,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        tie_word_embeddings: bool = True,
        rope_parameters: dict | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        sliding_window: int = 512,
        layer_types: list[str] | None = None,
        linear_conv_kernel_dim: int = 4,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_num_key_heads: int = 8,
        linear_num_value_heads: int = 16,
        moe_intermediate_size: int = 512,
        shared_expert_intermediate_size: int = 512,
        num_experts_per_tok: int = 4,
        num_experts: int = 128,
        norm_topk_prob: bool = True,
        output_router_logits: bool = False,
        router_aux_loss_coef: float = 0.001,
        output_gate_type: str | None = None,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = 151643,
        **kwargs,
    ):
        if layer_types is None:
            layer_types = [
                _DEFAULT_LAYER_PATTERN[i % len(_DEFAULT_LAYER_PATTERN)]
                for i in range(num_hidden_layers)
            ]
        if len(layer_types) != num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(layer_types)} entries but "
                f"num_hidden_layers is {num_hidden_layers}"
            )
        unknown_types = set(layer_types) - {
            LINEAR_ATTENTION,
            SLIDING_ATTENTION,
            FULL_ATTENTION,
        }
        if unknown_types:
            raise ValueError(f"Unsupported layer_types: {sorted(unknown_types)}")
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_parameters = dict(rope_parameters or {})
        self.rope_parameters.setdefault("rope_type", "default")
        self.rope_parameters.setdefault("rope_theta", 10000.0)
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.sliding_window = sliding_window
        self.layer_types = list(layer_types)
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.num_experts = num_experts
        self.norm_topk_prob = norm_topk_prob
        self.output_router_logits = output_router_logits
        self.router_aux_loss_coef = router_aux_loss_coef
        self.output_gate_type = output_gate_type

    @property
    def full_attention_layer_ids(self) -> list[int]:
        """The layers that hold KV cache: sliding-window layers included, as their
        window is applied by the attention backend."""
        return [
            i
            for i, layer_type in enumerate(self.layer_types)
            if layer_type in (SLIDING_ATTENTION, FULL_ATTENTION)
        ]

    @property
    def linear_layer_ids(self) -> list[int]:
        return [
            i
            for i, layer_type in enumerate(self.layer_types)
            if layer_type == LINEAR_ATTENTION
        ]

    @property
    def mamba2_cache_params(self) -> Mamba2CacheParams:
        key_dim = self.linear_key_head_dim * self.linear_num_key_heads
        value_dim = self.linear_value_head_dim * self.linear_num_value_heads
        shape = Mamba2StateShape.create(
            tp_world_size=linear_attn_tp_size(),
            intermediate_size=value_dim,
            n_groups=self.linear_num_key_heads,
            num_heads=self.linear_num_value_heads,
            head_dim=self.linear_value_head_dim,
            state_size=self.linear_key_head_dim,
            conv_kernel=self.linear_conv_kernel_dim,
            # The conv state is cat([query, key, value]), each sharded on its own.
            conv_shard_groups=[key_dim, key_dim, value_dim],
        )
        return Mamba2CacheParams(
            shape=shape, layers=self.linear_layer_ids, dtype=mamba2_state_dtype(self)
        )
