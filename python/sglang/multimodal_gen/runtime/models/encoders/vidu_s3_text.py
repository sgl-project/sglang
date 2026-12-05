# SPDX-License-Identifier: Apache-2.0
"""Encoder-only T5Gemma with SGLang's layerwise residency and optional encoder TP."""

import torch
from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel

from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)


class _ColumnProjection(ColumnParallelLinear):
    def forward(self, x):
        return super().forward(x)[0]


class _RowProjection(RowParallelLinear):
    def forward(self, x):
        return super().forward(x)[0]


class ViduS3TextEncoder(T5GemmaEncoderModel, LayerwiseOffloadableModuleMixin):
    layer_names = ["encoder.layers"]
    layerwise_offload_dit_group_enabled = False

    @torch.no_grad()
    def shard_projections(self, group):
        # HF derives local head counts from the Q/K/V projection shapes. Leave
        # the embedding, norms and rotary buffers in the reference implementation.
        if self.config.encoder.num_key_value_heads % group.world_size:
            raise ValueError("T5Gemma KV heads must divide evenly across encoder ranks")
        for layer in self.encoder.layers:
            for parent, names in (
                (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ):
                for name in names:
                    full = getattr(parent, name)
                    cls = (
                        _RowProjection
                        if name in ("o_proj", "down_proj")
                        else _ColumnProjection
                    )
                    shard = cls(
                        full.in_features,
                        full.out_features,
                        bias=full.bias is not None,
                        params_dtype=full.weight.dtype,
                        tp_group=group,
                    )
                    shard.weight.weight_loader(shard.weight, full.weight)
                    if full.bias is not None:
                        shard.bias.weight_loader(shard.bias, full.bias)
                    setattr(parent, name, shard.requires_grad_(False))
