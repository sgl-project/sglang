from typing import Any, Optional

from transformers.configuration_utils import PretrainedConfig


class InfixV1Config(PretrainedConfig):
    model_type = "infix_v1"
    architectures = ["InfixV1ForCausalLM"]

    def __init__(
        self,
        # core dimensions
        hidden_size: int = 2048,
        intermediate_size: int = 11264,
        num_hidden_layers: int = 27,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        # SWA can override the query and KV head counts independently.
        # An unset override uses the corresponding full-attention count.
        swa_num_attention_heads: Optional[int] = None,
        swa_num_key_value_heads: Optional[int] = None,
        head_dim: int = 128,
        # Full and SWA layers may have distinct K/V head dimensions.
        swa_head_dim: Optional[int] = None,
        swa_v_head_dim: Optional[int] = None,
        v_head_dim: Optional[int] = None,
        max_position_embeddings: int = 8192,
        max_seq_len: Optional[int] = None,
        vocab_size: int = 129280,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 50000.0,
        # None preserves legacy checkpoints with one RoPE base.
        swa_rope_theta: Optional[float] = None,
        # MoE
        n_routed_experts: int = 64,
        num_experts_per_tok: int = 6,
        moe_intermediate_size: int = 1408,
        shared_expert_intermediate_size: int = 2816,
        first_k_dense_replace: int = 1,
        routed_scaling_factor: float = 2.446,
        use_moe_router_bias: bool = True,
        need_fp32_gate: bool = True,
        # SwiGLU output-clamp limits. Optional per-layer lists. When None (default)
        # every MLP runs the fused SiluAndMul path with no clamp (back-compat).
        # * swiglu_limits[layer_id]        — clamp for routed experts (gemm1_clamp_limit)
        # * swiglu_limits_shared[layer_id] — clamp for shared-expert / dense-MLP
        # Layers set to 0 or None inside the list also disable the clamp for that layer.
        swiglu_limits: Optional[list] = None,
        swiglu_limits_shared: Optional[list] = None,
        # attention layout
        sliding_window: int = 512,
        layer_types: Optional[list[str]] = None,
        attention_other_setting: Optional[dict[str, Any]] = None,
        # Megatron --softmax-type: "vanilla" or "learnable" (per-head sink logit).
        # None = vanilla (back-compat with pre-sink ckpts).
        softmax_type: Optional[str] = None,
        # misc
        tie_word_embeddings: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
        **kwargs,
    ) -> None:
        if layer_types is None:
            layer_types = ["full_attention"] * num_hidden_layers
        if attention_other_setting is None:
            _sw_heads = (
                swa_num_attention_heads
                if swa_num_attention_heads is not None
                else num_attention_heads
            )
            _sw_kv = (
                swa_num_key_value_heads
                if swa_num_key_value_heads is not None
                else num_key_value_heads
            )
            attention_other_setting = {
                "attention_type": "sliding_attention",
                "num_attention_heads": _sw_heads,
                "num_key_value_heads": _sw_kv,
                "head_dim": head_dim,
            }

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.swa_num_attention_heads = (
            swa_num_attention_heads
            if swa_num_attention_heads is not None
            else num_attention_heads
        )
        self.swa_num_key_value_heads = (
            swa_num_key_value_heads
            if swa_num_key_value_heads is not None
            else num_key_value_heads
        )
        self.head_dim = head_dim
        self.swa_head_dim = swa_head_dim if swa_head_dim is not None else head_dim
        self.v_head_dim = v_head_dim if v_head_dim is not None else head_dim
        self.swa_v_head_dim = (
            swa_v_head_dim if swa_v_head_dim is not None else self.v_head_dim
        )
        self.max_position_embeddings = max_position_embeddings
        # Do not shadow the checkpoint's positional limit with an unrelated
        # 8192 default; SGLang resolves max_seq_len before max_position_embeddings.
        self.max_seq_len = (
            max_position_embeddings if max_seq_len is None else max_seq_len
        )
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = (
            float(rope_theta)
            if not isinstance(rope_theta, (list, tuple))
            else float(rope_theta[0])
        )

        self.swa_rope_theta = (
            float(swa_rope_theta) if swa_rope_theta is not None else self.rope_theta
        )

        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.first_k_dense_replace = first_k_dense_replace
        self.routed_scaling_factor = routed_scaling_factor
        self.use_moe_router_bias = use_moe_router_bias
        self.need_fp32_gate = need_fp32_gate
        self.swiglu_limits = swiglu_limits
        self.swiglu_limits_shared = swiglu_limits_shared

        self.sliding_window = sliding_window
        self.layer_types = layer_types
        self.attention_other_setting = attention_other_setting
        if softmax_type is None:
            softmax_type = "vanilla"
        if softmax_type not in ("vanilla", "learnable"):
            raise ValueError(f"unsupported softmax_type: {softmax_type!r}")
        self.softmax_type = softmax_type

        kwargs.setdefault("architectures", ["InfixV1ForCausalLM"])
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )
