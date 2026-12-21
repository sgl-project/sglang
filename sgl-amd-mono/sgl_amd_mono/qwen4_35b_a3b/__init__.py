# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B monokernels (RFC #43949; SGLang's Qwen4-Exp, BF16 checkpoint): the
spec and its SGLang glue in ``spec`` (target verify), and the gfx950 forward and its
kernels in ``gfx950``.
"""

# Qwen4-35B-A3B's text config, which the forward is built for
# (Qwen/Qwen4-35B-A3B-1118 config.json, text_config)
HF_CONFIG = {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "full_attention_interval": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "output_gate_type": "sigmoid",
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "hc_count": 4,
    "hc_lowrank": 256,
    "ple_layer_ids": [2],
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
}
# Its QSA indexer: 4 index heads of 128, 4-token compressed blocks, top-2048
# tokens (512 blocks)
INDEXER_CONFIG = {
    "indexer_n_heads": 4,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 2048,
}
# 3 Gated DeltaNet layers, then one QSA layer, repeated over the 40 layers
LAYER_PATTERN = ("linear_attention",) * 3 + ("full_attention",)
# the tokens a request's context holds at most, verify tokens included: 9 index
# segments of 8192 compressed blocks of 4 (``gfx950/layout.MAX_CTX``); the checkpoint
# allows 1,048,576, so a server serves it with --context-length at most MAX_CTX - 64
MAX_CTX = 294912
