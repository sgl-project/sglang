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
        global_attention_every_n_layers: int = 4,
        local_attention_window: int = 512,
        global_attention_scale: Optional[float] = None,
        intermediate_size: int = 5504,
        num_experts: int = 0,
        num_experts_per_tok: int = 8,
        num_dense_blocks: int = 1,
        first_dense_intermediate_size: Optional[int] = None,
        moe_intermediate_size: Optional[int] = None,
        shared_intermediate_size: Optional[int] = None,
        moe_routed_scaling_factor: Optional[float] = None,
        **kwargs,
    ):
        for key, value in locals().items():
            if key not in ("self", "kwargs", "__class__"):
                setattr(self, key, value)
        super().__init__(**kwargs)
