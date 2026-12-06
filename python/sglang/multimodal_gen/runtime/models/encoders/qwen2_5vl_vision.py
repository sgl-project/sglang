# SPDX-License-Identifier: Apache-2.0
"""Native Qwen2.5-VL vision encoder."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.models.encoders.qwen_vl_vision import (
    packed_attention_metadata,
    qwen_vl_vision_attention,
)
from sglang.srt.layers.attention.vision import VisionAttentionMetadata
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models.qwen2_5_vl import (
    Qwen2_5_VisionPatchEmbed as Qwen2_5VLVisionPatchEmbed,
)
from sglang.srt.models.qwen2_5_vl import (
    Qwen2_5_VisionPatchMerger as Qwen2_5VLVisionPatchMerger,
)
from sglang.srt.models.qwen2_5_vl import (
    Qwen2_5_VLMLP,
)
from sglang.srt.models.utils import (
    compute_cu_seqlens_from_grid_numpy,
    vision_position_ids,
    vision_window_index,
)


class Qwen2_5VLVisionRotaryEmbedding(nn.Module):
    recompute_on_device_change = False

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._inv_freq_device = inv_freq.device

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        if self.recompute_on_device_change and (
            self.inv_freq.device != self._inv_freq_device
            or self.inv_freq.dtype != torch.float32
        ):
            # match resident initialization: CPU and GPU pow round differently,
            # and a reload with a component precision casts this buffer too
            indices = torch.arange(
                0, self.dim, 2, dtype=torch.float32, device=self.inv_freq.device
            )
            self.inv_freq = 1.0 / (self.theta ** (indices / self.dim))
            self._inv_freq_device = self.inv_freq.device
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)


class Qwen2_5VLVisionBlock(nn.Module):
    def __init__(self, config: Any, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(
            config.hidden_size,
            eps=1e-6,
            cast_x_before_out_mul=True,
            force_native=True,
        )
        self.norm2 = RMSNorm(
            config.hidden_size,
            eps=1e-6,
            cast_x_before_out_mul=True,
            force_native=True,
        )
        self.attn = qwen_vl_vision_attention(
            config,
            prefix=f"visual.blocks.{layer_idx}.attn",
            model_name="Qwen2.5-VL",
        )
        self.mlp = Qwen2_5_VLMLP(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            hidden_act=config.hidden_act,
            prefix=f"visual.blocks.{layer_idx}.mlp",
            fuse_gate_up=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        metadata: VisionAttentionMetadata,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        attention = self.attn(
            self.norm1(hidden_states),
            cu_seqlens=metadata.cu_seqlens,
            position_embeddings=position_embeddings,
            forward_metadata=metadata,
        )
        hidden_states = hidden_states + attention.squeeze(0)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class Qwen2_5VLVisionTransformer(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.spatial_merge_size = config.spatial_merge_size
        self.spatial_merge_unit = config.spatial_merge_size**2
        self.patch_size = config.patch_size
        self.window_size = config.window_size
        self.full_attention_layers = frozenset(
            int(layer_idx) for layer_idx in config.fullatt_block_indexes
        )
        self.patch_embed = Qwen2_5VLVisionPatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            embed_dim=config.hidden_size,
            disable_linear=True,
        )
        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen2_5VLVisionRotaryEmbedding(head_dim // 2)
        self.blocks = nn.ModuleList(
            Qwen2_5VLVisionBlock(config, layer_idx) for layer_idx in range(config.depth)
        )
        self.merger = Qwen2_5VLVisionPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.hidden_size,
            padded_context_dim=config.hidden_size,
            spatial_merge_size=config.spatial_merge_size,
            prefix="visual.merger",
            cast_x_before_out_mul=True,
            force_native_norm=True,
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = hidden_states.to(device=self.device, dtype=self.dtype)
        grid_thw = grid_thw.cpu()
        hidden_states = self.patch_embed(hidden_states)

        position_ids = vision_position_ids(grid_thw, self.spatial_merge_size)
        position_ids = position_ids.to(self.device, non_blocking=True)
        window_index, cu_window_seqlens = vision_window_index(
            grid_thw, self.spatial_merge_size, self.window_size, self.patch_size
        )
        window_index = window_index.to(self.device, non_blocking=True)

        seq_len = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(
            seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
        )[window_index]
        hidden_states = hidden_states.reshape(seq_len, -1)

        rotary = self.rotary_pos_emb(position_ids)
        rotary = rotary.reshape(
            seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
        )[window_index]
        rotary = rotary.reshape(seq_len, -1)
        rotary = torch.cat((rotary, rotary), dim=-1)
        position_embeddings = (
            rotary.cos(),
            rotary.sin(),
        )

        cu_seqlens = compute_cu_seqlens_from_grid_numpy(grid_thw).tolist()
        full_metadata = packed_attention_metadata(cu_seqlens, self.device)
        window_metadata = packed_attention_metadata(cu_window_seqlens, self.device)

        for layer_idx, block in enumerate(self.blocks):
            metadata = (
                full_metadata
                if layer_idx in self.full_attention_layers
                else window_metadata
            )
            hidden_states = block(
                hidden_states,
                metadata=metadata,
                position_embeddings=position_embeddings,
            )

        merged = self.merger(hidden_states)
        return merged[torch.argsort(window_index)]
