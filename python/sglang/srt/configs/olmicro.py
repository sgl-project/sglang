"""Olmicro release configuration, using SGLang's managed GDN state layout."""

from sglang.srt.configs.qwen3_next import HybridLayerType, Qwen3NextConfig


class OlmicroConfig(Qwen3NextConfig):
    model_type = "olmicro"
    has_no_defaults_at_init = True

    def __init__(
        self,
        layer_types=None,
        linear_allow_neg_eigval=True,
        embed_scale=None,
        embedding_norm_eps=1e-6,
        use_head_qk_norm=True,
        use_attention_gate=True,
        rope_parameters=None,
        **kwargs,
    ):
        if not layer_types or set(layer_types) != {
            "linear_attention",
            "full_attention",
        }:
            raise ValueError("Olmicro requires both linear and full attention layers")
        kwargs.setdefault("num_experts", 0)
        kwargs.setdefault("num_experts_per_tok", 0)
        super().__init__(**kwargs)
        if len(layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must describe every decoder layer")
        if rope_parameters and rope_parameters.get("rope_theta") is not None:
            raise ValueError("Olmicro requires checkpoints without RoPE")
        self.rope_parameters = rope_parameters
        self.layer_types = list(layer_types)
        self.mamba_ssm_dtype = "float32"
        self.linear_allow_neg_eigval = linear_allow_neg_eigval
        self.embed_scale = self.hidden_size**0.5 if embed_scale is None else embed_scale
        self.embedding_norm_eps = embedding_norm_eps
        self.use_head_qk_norm = use_head_qk_norm
        self.use_attention_gate = use_attention_gate

    @property
    def layers_block_type(self):
        return [HybridLayerType[layer_type].value for layer_type in self.layer_types]

    def convert_rope_params_to_dict(self, **kwargs):
        return kwargs
