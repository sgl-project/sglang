# SPDX-License-Identifier: Apache-2.0
from typing import Optional

from transformers import PretrainedConfig


class ErgoConfig(PretrainedConfig):
    model_type = "ergo"

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 2048,
        num_hidden_layers: int = 16,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 16,
        head_dim: int = 128,
        max_position_embeddings: int = 16384,
        rope_theta: float = 1000000.0,
        rms_norm_eps: float = 1e-12,
        # Every n-th layer attends globally without positions; the others
        # attend within `local_attention_window` tokens with RoPE.
        global_attention_every_n_layers: int = 4,
        local_attention_window: int = 512,
        # Extra softmax scale of the global layers.
        global_attention_scale: Optional[float] = None,
        # SwiGLU width of dense models.
        intermediate_size: int = 5504,
        # 0 for dense models. MoE models start with `num_dense_blocks`
        # ReLU-squared blocks of width `first_dense_intermediate_size`.
        num_experts: int = 0,
        num_experts_per_tok: int = 8,
        num_dense_blocks: int = 1,
        first_dense_intermediate_size: Optional[int] = None,
        moe_intermediate_size: Optional[int] = None,
        shared_intermediate_size: Optional[int] = None,
        moe_routed_scaling_factor: Optional[float] = None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.local_attention_window = local_attention_window
        self.global_attention_scale = global_attention_scale
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_dense_blocks = num_dense_blocks
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        super().__init__(**kwargs)
