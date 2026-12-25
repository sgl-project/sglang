# SPDX-License-Identifier: Apache-2.0
"""Iris action-conditioned, window-relative variant of the causal Wan DiT."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from sglang.multimodal_gen.runtime.models.dits.causal_wanvideo import (
    CausalWanTransformer3DModel,
    CausalWanTransformerBlock,
)

# Iris was trained with five 512px auxiliary reference slots. Even when all
# slots are masked, their zero tokens participate in the clean-prefix prefill.
REF_SLOTS = 5
REF_SIDE = 16
REF_TOKENS = REF_SLOTS * REF_SIDE**2


class ActionResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x)))


class IrisActionAdapter(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(32 * 16**2, dim, 2, stride=2)
        self.residual_blocks = nn.Sequential(ActionResidualBlock(dim))

    def forward(self, keys, height, width):
        # Every pixel in a frame has the same eight keys. Construct the
        # pixel-unshuffled channels directly, once per held action.
        action = self.conv.weight.new_tensor([k in keys for k in "WASDIJKL"])
        action = action.repeat_interleave(4 * 16**2)[None, :, None, None]
        patches = self.conv(action.expand(1, -1, height, width).contiguous())
        return self.residual_blocks(patches).unsqueeze(2)


def _grid_freqs(times, height, width, head_dim):
    bands = head_dim // 2
    spatial = bands // 3
    phases = []
    for axis, (positions, count) in enumerate(
        (
            (times, bands - 2 * spatial),
            (torch.arange(height, device=times.device), spatial),
            (torch.arange(width, device=times.device), spatial),
        )
    ):
        inv_freq = 10000 ** (
            -torch.arange(count, device=times.device, dtype=torch.float64) / count
        )
        shape = [1, 1, 1, count]
        shape[axis] = -1
        phases.append(
            (positions[:, None] * inv_freq)
            .view(shape)
            .expand(len(times), height, width, count)
        )
    phase = torch.cat(phases, dim=-1).flatten(0, 2)
    return torch.polar(torch.ones_like(phase), phase)[:, None]


def _rotate(x, freqs):
    pairs = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * freqs).flatten(-2).to(x.dtype)


@dataclass
class IrisLayerCache:
    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None

    text_kv: tuple[torch.Tensor, torch.Tensor] | None = None

    def visible_kv(self, k, v, visible_tokens, commit):
        if self.keys is not None:
            # Preserve reference keys and rebase the video window after eviction.
            start = self.keys.shape[1] + k.shape[1] - visible_tokens + REF_TOKENS
            k = torch.cat((self.keys[:, :REF_TOKENS], self.keys[:, start:], k), dim=1)
            v = torch.cat(
                (self.values[:, :REF_TOKENS], self.values[:, start:], v), dim=1
            )
        if commit:
            self.keys, self.values = k, v
        return k, v


class IrisTransformerBlock(CausalWanTransformerBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for norm in (self.norm_q, self.norm_k, self.attn2.norm_q, self.attn2.norm_k):
            norm.cast_x_before_out_mul = True

    def forward(self, x, context, modulation, cache, q_freqs, k_freqs, prefix, commit):
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            self.scale_shift_table + modulation
        ).chunk(6, dim=1)
        normed = F.layer_norm(x, (self.hidden_dim,), eps=self.norm1.eps)
        normed = normed * (1 + scale) + shift
        heads = (self.local_num_heads, self.dim_head)
        q = self.norm_q(self.to_q(normed)[0]).unflatten(-1, heads)
        k = self.norm_k(self.to_k(normed)[0]).unflatten(-1, heads)
        v = self.to_v(normed)[0].unflatten(-1, heads)
        k, v = cache.visible_kv(k, v, k_freqs.shape[0], commit)
        attention = self.attn1.attn(_rotate(q, q_freqs), _rotate(k, k_freqs), v)
        x = x + gate * self.to_out(attention.flatten(2))[0]
        norm = self.self_attn_residual_norm.norm
        video = x[:, prefix:]
        # Preserve Iris' bf16 residual/modulation rounding between the sublayers.
        normalized = F.layer_norm(
            video,
            (self.hidden_dim,),
            norm.weight.to(video.dtype),
            norm.bias.to(video.dtype),
            norm.eps,
        )
        if cache.text_kv is None:
            cache.text_kv = self.attn2.project_context_kv(context)
        video = video + self.attn2(
            normalized, context=context, context_lens=None, context_kv=cache.text_kv
        )
        x = torch.cat((x[:, :prefix], video), dim=1) if prefix else video
        normed = F.layer_norm(x, (self.hidden_dim,), eps=self.norm1.eps)
        return x + ff_gate * self.ffn(normed * (1 + ff_scale) + ff_shift)


class IrisTransformer3DModel(CausalWanTransformer3DModel):
    block_cls = IrisTransformerBlock

    def __init__(self, config, hf_config):
        super().__init__(config, hf_config)
        self.condition_embedder.time_embedder.freq_dtype = torch.float64
        self.act_control_adapter = IrisActionAdapter(self.hidden_size)

    def forward(self, latent, timestep, context, action, cache, *, commit=False):
        x = self.patch_embedding(latent) + action
        batch, _, frames, height, width = x.shape
        x = x.flatten(2).transpose(1, 2)
        prefill = cache[0].keys is None
        prefix = REF_TOKENS if prefill else 0
        if prefill:
            x = torch.cat((x.new_zeros(batch, prefix, self.hidden_size), x), dim=1)
        previous = (
            0 if prefill else (cache[0].keys.shape[1] - REF_TOKENS) // (height * width)
        )
        visible = min(previous + frames, self.local_attn_size)
        device = x.device
        video_freqs = _grid_freqs(
            torch.arange(visible, device=device), height, width, self.attention_head_dim
        )
        ref_freqs = _grid_freqs(
            torch.arange(-REF_SLOTS, 0, device=device) * 256,
            REF_SIDE,
            REF_SIDE,
            self.attention_head_dim,
        )
        k_freqs = torch.cat((ref_freqs, video_freqs))
        q_freqs = k_freqs if prefill else video_freqs[-x.shape[1] :]
        temb, modulation, context, _ = self.condition_embedder(timestep, context, None)
        modulation = modulation.reshape(batch, 6, self.hidden_size)
        for block, layer_cache in zip(self.blocks, cache, strict=True):
            x = block(
                x, context, modulation, layer_cache, q_freqs, k_freqs, prefix, commit
            )
        x = x[:, prefix:]
        shift, scale = (self.scale_shift_table + temb[:, None]).chunk(2, dim=1)
        x = self.proj_out(
            F.layer_norm(x, (self.hidden_size,), eps=self.config.eps) * (1 + scale)
            + shift
        )
        x = x.reshape(batch, frames, height, width, 2, 2, self.out_channels)
        return x.permute(0, 6, 1, 2, 4, 3, 5).reshape(
            batch, self.out_channels, frames, height * 2, width * 2
        )


EntryClass = IrisTransformer3DModel
