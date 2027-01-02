# SPDX-License-Identifier: Apache-2.0
"""UnifoLM-WMA-0 conditioning: image and action tokens, state and action embeddings."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sglang.multimodal_gen.configs.pipeline_configs.unifolm_wma import UnifoLMWMAArch

_FEED_FORWARD_EXPANSION = 4


def _gelu(*, tanh: bool) -> nn.GELU:
    return nn.GELU(approximate="tanh" if tanh else "none")


class _PerceiverAttention(nn.Module):
    def __init__(self, *, dim: int, heads: int, head_dim: int):
        super().__init__()
        inner_dim = heads * head_dim
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, 2 * inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def _split_heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, inputs: Tensor, queries: Tensor) -> Tensor:
        inputs = self.norm1(inputs)
        queries = self.norm2(queries)
        # The queries attend to themselves too, after the inputs on the token axis.
        key, value = self.to_kv(torch.cat([inputs, queries], dim=1)).chunk(2, dim=-1)
        out = F.scaled_dot_product_attention(
            self._split_heads(self.to_q(queries)),
            self._split_heads(key),
            self._split_heads(value),
        )
        return self.to_out(out.transpose(1, 2).flatten(2))


class PerceiverLayer(nn.ModuleList):
    """Attention then feed-forward, both residual on the queries."""

    def __init__(self, *, dim: int, heads: int, head_dim: int, tanh_gelu: bool):
        hidden_dim = _FEED_FORWARD_EXPANSION * dim
        # A list, because the checkpoint names the two parts "0" and "1".
        super().__init__(
            [
                _PerceiverAttention(dim=dim, heads=heads, head_dim=head_dim),
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, hidden_dim, bias=False),
                    _gelu(tanh=tanh_gelu),
                    nn.Linear(hidden_dim, dim, bias=False),
                ),
            ]
        )

    def forward(self, inputs: Tensor, queries: Tensor) -> Tensor:
        attention, feed_forward = self
        queries = queries + attention(inputs, queries)
        return queries + feed_forward(queries)


def _learned_queries(*, num_queries: int, dim: int) -> nn.Parameter:
    return nn.Parameter(torch.randn(1, num_queries, dim) / dim**0.5)


class ImageResampler(nn.Module):
    """CLIP vision tokens to ``tokens_per_frame`` tokens per frame, in frame order."""

    def __init__(self, arch: UnifoLMWMAArch):
        super().__init__()
        dim = arch.context_dim
        self.latents = _learned_queries(
            num_queries=arch.num_frames * arch.tokens_per_frame, dim=dim
        )
        self.proj_in = nn.Linear(arch.clip_vision_dim, dim)
        self.layers = nn.ModuleList(
            PerceiverLayer(
                dim=dim,
                heads=arch.resampler_heads,
                head_dim=arch.head_dim,
                tanh_gelu=False,
            )
            for _ in range(arch.resampler_depth)
        )
        self.proj_out = nn.Linear(dim, dim)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, clip_tokens: Tensor) -> Tensor:
        inputs = self.proj_in(clip_tokens)
        queries = self.latents.expand(len(inputs), -1, -1)
        for layer in self.layers:
            queries = layer(inputs, queries)
        return self.norm_out(self.proj_out(queries))


class ActionTokenProjector(nn.Module):
    """Action embeddings [B, T, C] to per-frame tokens [B, frame, T * group, C]."""

    def __init__(self, arch: UnifoLMWMAArch):
        super().__init__()
        dim = arch.context_dim
        self.num_frames = arch.num_frames
        self.latents = _learned_queries(
            num_queries=arch.num_frames * arch.tokens_per_frame, dim=dim
        )
        self.layers = nn.ModuleList(
            [
                PerceiverLayer(
                    dim=dim,
                    heads=arch.action_projector_heads,
                    head_dim=arch.head_dim,
                    tanh_gelu=True,
                )
            ]
        )
        self.proj_out = nn.Linear(dim, dim)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, actions: Tensor) -> Tensor:
        batch_size, num_steps, _ = actions.shape
        # Each action step is its own one-token sequence.
        inputs = actions.flatten(0, 1).unsqueeze(1)
        queries = self.latents.expand(len(inputs), -1, -1)
        for layer in self.layers:
            queries = layer(inputs, queries)
        tokens = self.norm_out(self.proj_out(queries))
        # Query group f of every step belongs to frame f: [B, step, frame, group, C].
        tokens = tokens.unflatten(1, (self.num_frames, -1))
        tokens = tokens.unflatten(0, (batch_size, num_steps))
        return tokens.transpose(1, 2).flatten(2, 3)


class VectorProjector(nn.Module):
    """Embeds a padded state or action vector."""

    def __init__(self, *, in_dim: int, out_dim: int):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            _gelu(tanh=True),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.projector(x)


def build_frame_context(
    *, state: Tensor, action_tokens: Tensor, text: Tensor, image: Tensor
) -> Tensor:
    """Cross-attention context of each frame, [B * T, tokens, C] with time fastest.

    Token order is state, this frame's action tokens, text, this frame's image tokens.
    ``action_tokens`` is [B, T, tokens, C], possibly with no tokens.
    """
    batch_size, num_frames = action_tokens.shape[:2]
    return torch.cat(
        [
            state.repeat_interleave(num_frames, dim=0),
            action_tokens.flatten(0, 1),
            text.repeat_interleave(num_frames, dim=0),
            image.reshape(batch_size * num_frames, -1, image.shape[-1]),
        ],
        dim=1,
    )
