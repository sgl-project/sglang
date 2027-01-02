"""EKA-1 hybrid decoder configuration."""

from sglang.srt.configs.linear_attn_model_registry import (
    LinearAttnModelSpec,
    register_linear_attn_model,
)
from sglang.srt.configs.nemotron_h import NemotronHConfig


class EkaV1Config(NemotronHConfig):
    """Use the Nemotron-H layer pattern and Mamba2 state layout with MLA."""

    model_type = "eka_v1"
    use_mla = True
    mamba_ssm_dtype = "bfloat16"

    def __init__(
        self,
        *,
        hybrid_override_pattern=None,
        layer_types=None,
        num_hidden_layers=None,
        vocab_size=256000,
        pad_token_id=3,
        hidden_size=2688,
        num_key_value_heads=32,
        max_position_embeddings=65536,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        mamba_state_dim=128,
        mamba_num_groups=8,
        mamba_num_heads=64,
        mamba_chunk_size=128,
        n_routed_experts=128,
        n_shared_experts=2,
        num_experts_per_tok=6,
        moe_intermediate_size=1856,
        moe_latent_size=1344,
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        q_lora_rank=512,
        kv_lora_rank=256,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        rope_theta=10000.0,
        rope_scaling=None,
        **kwargs,
    ):
        for name, types in (
            ("layer_types", layer_types),
            ("layers_block_type", kwargs.get("layers_block_type")),
        ):
            if types is not None:
                types = self._normalize_layer_type_names(types)
                self._validate_layers_block_type(types, param_name=name)
                pattern = self._list_to_pattern(types)
                if (
                    hybrid_override_pattern is not None
                    and pattern != hybrid_override_pattern
                ):
                    raise ValueError(f"{name} disagrees with hybrid_override_pattern")
                hybrid_override_pattern = pattern
        if hybrid_override_pattern is None:
            hybrid_override_pattern = (
                "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
            )
        if num_hidden_layers is not None and num_hidden_layers != len(
            hybrid_override_pattern
        ):
            raise ValueError("num_hidden_layers disagrees with hybrid_override_pattern")
        if not hybrid_override_pattern or set(hybrid_override_pattern) - set("ME*"):
            raise ValueError(
                f"Invalid EKA-1 layer pattern: {hybrid_override_pattern!r}"
            )
        if mamba_chunk_size != 128 or mamba_state_dim != 128:
            raise ValueError("EKA-1 requires a Mamba chunk size and state size of 128")
        if kwargs.get("value_residual_subtraction") or not kwargs.get(
            "qk_layernorm", True
        ):
            raise ValueError(
                "EKA-1 requires Q/K normalization without value residual subtraction"
            )
        if (
            scoring_func != "sigmoid"
            or topk_method != "noaux_tc"
            or hidden_act != "silu"
        ):
            raise ValueError("EKA-1 requires sigmoid noaux_tc routing and SiLU")
        super().__init__(
            hybrid_override_pattern=hybrid_override_pattern,
            vocab_size=vocab_size,
            pad_token_id=pad_token_id,
            hidden_size=hidden_size,
            num_key_value_heads=num_key_value_heads,
            max_position_embeddings=max_position_embeddings,
            mamba_num_heads=mamba_num_heads,
            mamba_chunk_size=mamba_chunk_size,
            n_routed_experts=n_routed_experts,
            n_shared_experts=n_shared_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            moe_latent_size=moe_latent_size,
            routed_scaling_factor=routed_scaling_factor,
            **kwargs,
        )
        self.rms_norm_eps = self.layer_norm_epsilon = rms_norm_eps
        self.hidden_act = self.mlp_hidden_act = hidden_act
        self.mamba_state_dim = self.ssm_state_size = mamba_state_dim
        self.mamba_num_groups = self.mamba_n_groups = self.n_groups = mamba_num_groups
        self.scoring_func = scoring_func
        self.topk_method = topk_method
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.rope_theta = rope_theta
        if rope_scaling is not None:
            self.rope_scaling = rope_scaling
        elif not getattr(self, "rope_parameters", None):
            self.rope_scaling = {
                "type": "yarn",
                "factor": 16,
                "original_max_position_embeddings": 4096,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "beta_fast": 32,
                "beta_slow": 1,
            }


register_linear_attn_model(
    LinearAttnModelSpec(
        config_class=EkaV1Config,
        arch_names=["EkaV1ForCausalLM"],
        backend_class_name="sglang.srt.layers.attention.hybrid_linear_attn_backend.Mamba2AttnBackend",
        support_mamba_cache_extra_buffer=True,
    )
)
