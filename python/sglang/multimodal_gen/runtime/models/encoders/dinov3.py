# SPDX-License-Identifier: Apache-2.0
"""Meta DINOv3 ViT image encoder (``facebook/dinov3-vit*``).

Follows transformers' ``DINOv3ViTModel`` for inference; parameter names equal the
checkpoint's keys.
"""

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.configs.pipeline_configs.dinov3 import DINOv3PipelineConfig
from sglang.multimodal_gen.runtime.layers.activation import get_act_fn
from sglang.multimodal_gen.runtime.loader.utils import (
    _list_safetensors_files,
    finalize_loaded_model,
    initialize_model,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.utils.precision import precision_to_dtype


def build_rope_table(
    *,
    grid_height: int,
    grid_width: int,
    head_dim: int,
    rope_theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 cos and sin of the 2D rotary angles, each [grid_height * grid_width, head_dim]."""
    inv_freq = 1 / rope_theta ** torch.arange(
        0, 1, 4 / head_dim, dtype=torch.float32, device=device
    )
    rows = torch.arange(0.5, grid_height, dtype=torch.float32, device=device)
    columns = torch.arange(0.5, grid_width, dtype=torch.float32, device=device)
    coords = torch.stack(
        torch.meshgrid(rows / grid_height, columns / grid_width, indexing="ij"), dim=-1
    ).flatten(0, 1)
    # Patch centres as (y, x), scaled from [0, 1] to [-1, 1].
    coords = 2.0 * coords - 1.0
    angles = 2 * math.pi * coords[:, :, None] * inv_freq
    angles = angles.flatten(1, 2).tile(2)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(
    states: torch.Tensor, *, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate the patch tokens of [B, heads, T, head_dim]; the tokens before them stay."""
    num_patches = cos.shape[0]
    prefix, patches = states.split((states.shape[2] - num_patches, num_patches), dim=2)
    first, second = patches.chunk(2, dim=-1)
    rotated = patches * cos + torch.cat((-second, first), dim=-1) * sin
    return torch.cat((prefix, rotated), dim=2)


class _Embeddings(nn.Module):
    def __init__(self, config: DINOv3PipelineConfig):
        super().__init__()
        hidden_size = config.hidden_size
        self.cls_token = nn.Parameter(torch.empty(1, 1, hidden_size))
        # Used in training only; kept so the checkpoint loads strictly.
        self.mask_token = nn.Parameter(torch.empty(1, 1, hidden_size))
        self.register_tokens = nn.Parameter(
            torch.empty(1, config.num_register_tokens, hidden_size)
        )
        self.patch_embeddings = nn.Conv2d(
            config.num_channels,
            hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch_size = pixel_values.shape[0]
        patches = self.patch_embeddings(pixel_values).flatten(2).transpose(1, 2)
        return torch.cat(
            [
                self.cls_token.expand(batch_size, -1, -1),
                self.register_tokens.expand(batch_size, -1, -1),
                patches,
            ],
            dim=1,
        )


class _Attention(nn.Module):
    def __init__(self, config: DINOv3PipelineConfig):
        super().__init__()
        hidden_size = config.hidden_size
        self._num_heads = config.num_attention_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=config.query_bias)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=config.key_bias)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=config.value_bias)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=config.proj_bias)

    def _split_heads(self, projected: torch.Tensor) -> torch.Tensor:
        return projected.unflatten(-1, (self._num_heads, -1)).transpose(1, 2)

    def forward(
        self, hidden: torch.Tensor, *, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        q = _apply_rope(self._split_heads(self.q_proj(hidden)), cos=cos, sin=sin)
        k = _apply_rope(self._split_heads(self.k_proj(hidden)), cos=cos, sin=sin)
        v = self._split_heads(self.v_proj(hidden))
        attended = F.scaled_dot_product_attention(q, k, v)
        return self.o_proj(attended.transpose(1, 2).flatten(2))


class _LayerScale(nn.Module):
    def __init__(self, config: DINOv3PipelineConfig):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.empty(config.hidden_size))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden * self.lambda1


class _MLP(nn.Module):
    def __init__(self, config: DINOv3PipelineConfig):
        super().__init__()
        sizes = (config.hidden_size, config.intermediate_size)
        self._act = get_act_fn(config.hidden_act)
        self._gated = config.use_gated_mlp
        if self._gated:
            self.gate_proj = nn.Linear(*sizes, bias=config.mlp_bias)
        self.up_proj = nn.Linear(*sizes, bias=config.mlp_bias)
        self.down_proj = nn.Linear(*reversed(sizes), bias=config.mlp_bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self._gated:
            expanded = self._act(self.gate_proj(hidden)) * self.up_proj(hidden)
        else:
            expanded = self._act(self.up_proj(hidden))
        return self.down_proj(expanded)


class _Layer(nn.Module):
    def __init__(self, config: DINOv3PipelineConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = _Attention(config)
        self.layer_scale1 = _LayerScale(config)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = _MLP(config)
        self.layer_scale2 = _LayerScale(config)

    def forward(
        self, hidden: torch.Tensor, *, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        hidden = hidden + self.layer_scale1(
            self.attention(self.norm1(hidden), cos=cos, sin=sin)
        )
        return hidden + self.layer_scale2(self.mlp(self.norm2(hidden)))


class DINOv3ViT(nn.Module):
    def __init__(self, config: DINOv3PipelineConfig):
        super().__init__()
        self._config = config
        self.embeddings = _Embeddings(config)
        self.layer = nn.ModuleList(
            _Layer(config) for _ in range(config.num_hidden_layers)
        )
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    @classmethod
    def from_pretrained(
        cls, checkpoint_dir: Path, *, config: DINOv3PipelineConfig, device: torch.device
    ) -> "DINOv3ViT":
        dtype = precision_to_dtype(config.materialize_dtype, "materialize_dtype")
        model = initialize_model(
            cls, {"config": config}, dtype, device=torch.device("meta")
        )
        weight_files = _list_safetensors_files(str(checkpoint_dir))
        model.load_state_dict(
            dict(safetensors_weights_iterator(weight_files)), strict=True, assign=True
        )
        return finalize_loaded_model(model.to(device=device, dtype=dtype))

    @property
    def device(self) -> torch.device:
        return self.norm.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.norm.weight.dtype

    def forward(
        self, pixel_values: torch.Tensor, layers: tuple[int, ...] | None = None
    ) -> torch.Tensor:
        """[B, C, H, W] -> normalized hidden states [B, T, D], T = class, registers, patches.

        ``layers`` selects blocks by 0-based index and gives [B, len(layers), T, D].
        """
        config = self._config
        grid_height, grid_width = config.patch_grid(pixel_values.shape[-2:])
        cos, sin = build_rope_table(
            grid_height=grid_height,
            grid_width=grid_width,
            head_dim=config.hidden_size // config.num_attention_heads,
            rope_theta=config.rope_theta,
            device=self.device,
        )
        cos, sin = cos.to(self.dtype), sin.to(self.dtype)
        hidden = self.embeddings(pixel_values)
        selected = {}
        for index, layer in enumerate(self.layer):
            hidden = layer(hidden, cos=cos, sin=sin)
            if layers is not None and index in layers:
                selected[index] = self.norm(hidden)
        if layers is None:
            return self.norm(hidden)
        return torch.stack([selected[index] for index in layers], dim=1)
