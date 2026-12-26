# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""FLUNG (black-forest-labs/flung-8b) configuration."""

from typing import List, Optional, Union

from transformers import PretrainedConfig

# <|im_end|> ends every reply, but config.json names only <|endoftext|>.
IM_END_TOKEN_ID = 151645


class FlungConfig(PretrainedConfig):
    model_type = "flung"

    def __init__(
        self,
        vocab_size: int = 151936,
        d_model: int = 3584,
        depth: int = 34,
        n_heads: int = 56,
        swiglu_mult: float = 8.0 / 3.0,
        mlp_type: str = "swiglu",
        linear_bias: bool = False,
        time_embed_dim: int = 256,
        rope_theta: float = 10000.0,
        rep_mode: str = "embedding",
        embed_rep_dim: int = 3584,
        embed_scale: float = 1.2,
        input_norm: str = "none",
        self_conditioning: bool = True,
        flow_map: bool = True,
        max_position_embeddings: int = 16384,
        generation_defaults: Optional[dict] = None,
        sampler_fixed: Optional[dict] = None,
        eos_token_id: Optional[Union[int, List[int]]] = 151643,
        pad_token_id: Optional[int] = 151643,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        eos_token_ids = (
            [eos_token_id]
            if isinstance(eos_token_id, int)
            else list(eos_token_id or [])
        )
        if IM_END_TOKEN_ID not in eos_token_ids:
            eos_token_ids.append(IM_END_TOKEN_ID)
        kwargs.setdefault("architectures", ["FlungModel"])
        super().__init__(
            eos_token_id=eos_token_ids,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.depth = depth
        self.n_heads = n_heads
        self.swiglu_mult = swiglu_mult
        self.mlp_type = mlp_type
        self.linear_bias = linear_bias
        self.time_embed_dim = time_embed_dim
        self.rope_theta = rope_theta
        self.rep_mode = rep_mode
        self.embed_rep_dim = embed_rep_dim
        self.embed_scale = embed_scale
        self.input_norm = input_norm
        self.self_conditioning = self_conditioning
        self.flow_map = flow_map
        self.max_position_embeddings = max_position_embeddings
        self.generation_defaults = generation_defaults
        self.sampler_fixed = sampler_fixed

        self.hidden_size = d_model
        self.num_hidden_layers = depth
        self.num_attention_heads = n_heads
        self.num_key_value_heads = n_heads
        self.head_dim = d_model // n_heads
        self.intermediate_size = int(((swiglu_mult * d_model + 63) // 64) * 64)
