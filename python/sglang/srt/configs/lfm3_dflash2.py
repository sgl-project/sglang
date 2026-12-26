# coding=utf-8
# Copyright 2026 Liquid AI and the SGLang team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""LFM3 DFlash2 draft-model configuration.

The published `LiquidAI/LFM3-*-DFlash2` checkpoints declare
`model_type: lfm3_dflash2_draft` and `architectures: [DFlash2DraftLfm3]`,
which no released Transformers version knows. The checkpoint stores the
DFlash2 fields at the top level (`block_size`, `target_layer_ids`, ...);
SGLang's generic DFlash parser expects them under `dflash_config`, so this
config mirrors them into that mapping while preserving the native fields.
"""

from __future__ import annotations

from transformers import PretrainedConfig


class Lfm3Dflash2DraftConfig(PretrainedConfig):
    model_type = "lfm3_dflash2_draft"

    def __init__(self, **kwargs):
        kwargs.setdefault("architectures", ["DFlash2DraftLfm3"])
        kwargs.setdefault("hidden_size", 2048)
        kwargs.setdefault("num_attention_heads", 16)
        kwargs.setdefault("num_key_value_heads", 4)
        kwargs.setdefault("head_dim", 128)
        kwargs.setdefault("intermediate_size", 6144)
        kwargs.setdefault("num_hidden_layers", 5)
        kwargs.setdefault("vocab_size", 128000)
        kwargs.setdefault("max_position_embeddings", 128000)
        kwargs.setdefault("rope_theta", 1000000.0)
        kwargs.setdefault("rope_is_neox_style", False)
        kwargs.setdefault("norm_eps", 1e-5)
        kwargs.setdefault("block_size", 16)
        kwargs.setdefault("target_layer_ids", [2, 6, 10, 18, 22])
        kwargs.setdefault("conv_kernel_size", 2)
        kwargs.setdefault("conv_group_size", 16)
        kwargs.setdefault("selector_rank", 256)
        kwargs.setdefault("selector_top_k", 16)
        kwargs.setdefault("hidden_act", "silu")
        kwargs.setdefault("attention_bias", False)
        kwargs.setdefault("partial_rotary_factor", 1.0)
        kwargs.setdefault("tie_word_embeddings", False)
        # LFM3 DFlash2 masks unverified block positions with the target's
        # <|pad|> token (id 124893), not an added <|MASK|> token.
        kwargs.setdefault("mask_token", "<|pad|>")
        super().__init__(**kwargs)

        if not getattr(self, "rms_norm_eps", None):
            self.rms_norm_eps = float(getattr(self, "norm_eps", 1e-5))
        if not getattr(self, "hidden_act", None):
            self.hidden_act = "silu"
        if not hasattr(self, "attention_bias"):
            self.attention_bias = False
        if not hasattr(self, "partial_rotary_factor"):
            self.partial_rotary_factor = 1.0

        nested = dict(getattr(self, "dflash_config", None) or {})
        for key in (
            "block_size",
            "target_layer_ids",
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
            "mask_token",
            "mask_token_id",
        ):
            value = getattr(self, key, None)
            if value is not None and key not in nested:
                nested[key] = value
        self.dflash_config = nested
