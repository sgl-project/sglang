# SPDX-License-Identifier: Apache-2.0
from transformers import PretrainedConfig

_K = (
    "vocab_size hidden_size num_hidden_layers num_attention_heads "
    "num_key_value_heads head_dim max_position_embeddings rope_theta "
    "rms_norm_eps global_attention_every_n_layers local_attention_window "
    "global_attention_scale intermediate_size num_experts num_experts_per_tok "
    "num_dense_blocks first_dense_intermediate_size moe_intermediate_size "
    "shared_intermediate_size moe_routed_scaling_factor"
).split()
_V = (262144, 2048, 16, 16, 16, 128, 16384, 1e6, 1e-12, 4, 512, None, 5504, 0, 8, 1)


class ErgoConfig(PretrainedConfig):
    model_type = "ergo"

    def __init__(self, **kwargs):
        for k, v in zip(_K, (*_V, None, None, None, None)):
            setattr(self, k, kwargs.pop(k, v))
        super().__init__(**kwargs)
