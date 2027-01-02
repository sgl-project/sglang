# SPDX-License-Identifier: Apache-2.0
"""UnifoLM-WMA-0 video UNet: SD2.1 blocks with temporal layers and robot conditioning.

Blocks run frame-flat, [B * T, C, h, w] with time varying fastest; temporal layers
regroup the frames themselves.
"""

from collections.abc import Iterator
from functools import partial

import msgspec
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sglang.multimodal_gen.configs.pipeline_configs.unifolm_wma import UnifoLMWMAArch
from sglang.multimodal_gen.runtime.models.dits.stable_diffusion import (
    Downsample2D,
    FeedForward,
    ResnetBlock2D,
    StableDiffusionAttention,
    TimestepEmbedding,
    Upsample2D,
    timestep_embedding,
)

_NORM_GROUPS = 32
_TIME_EMBEDDING_EXPANSION = 4


class TokenSlices(msgspec.Struct, frozen=True):
    """Where each source's tokens are in the per-frame context."""

    state: slice
    action: slice
    text: slice
    image: slice


def token_slices(*, action_len: int, text_len: int, obs_steps: int) -> TokenSlices:
    text_start = obs_steps + action_len
    image_start = text_start + text_len
    return TokenSlices(
        state=slice(0, obs_steps),
        action=slice(obs_steps, text_start),
        text=slice(text_start, image_start),
        image=slice(image_start, None),
    )


def action_visibility_mask(*, num_frames: int, num_tokens: int) -> Tensor:
    """Bool [T, 1, 1, num_tokens]: frame t sees the first (t + 1) / T of the tokens."""
    # Explicitly on the CPU, so that a model built on the meta device has real masks.
    frames = torch.arange(1, num_frames + 1, device="cpu")
    num_visible = frames * num_tokens // num_frames
    mask = torch.arange(num_tokens, device="cpu") < num_visible[:, None]
    return mask[:, None, None, :]


class ContextKV(msgspec.Struct):
    """(key, value) of each context source, [B * T, heads, tokens, head_dim]."""

    text: tuple[Tensor, Tensor]
    image: tuple[Tensor, Tensor]
    state: tuple[Tensor, Tensor]
    # With their mask, [B * T, 1, 1, tokens]; None if the context has no action tokens.
    action: tuple[Tensor, Tensor, Tensor] | None


class FourSourceAttention(nn.Module):
    """One query attends to text, image, state and action tokens separately."""

    def __init__(
        self,
        *,
        query_dim: int,
        num_heads: int,
        head_dim: int,
        context_dim: int,
        num_frames: int,
        slices: TokenSlices,
    ):
        super().__init__()
        inner_dim = num_heads * head_dim
        self.num_heads = num_heads
        self.num_frames = num_frames
        self.slices = slices
        # Not a buffer: it is in no checkpoint, and to_empty() would wipe it.
        self.action_mask = action_visibility_mask(
            num_frames=num_frames,
            num_tokens=slices.action.stop - slices.action.start,
        )
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_k_ip = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v_ip = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_k_as = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v_as = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_k_aa = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v_aa = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, query_dim)])

    def _split_heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

    def _project_action(self, context: Tensor) -> tuple[Tensor, Tensor, Tensor] | None:
        action = context[:, self.slices.action]
        if action.shape[1] == 0:
            return None
        batch_size = len(context) // self.num_frames
        return (
            self._split_heads(self.to_k_aa(action)),
            self._split_heads(self.to_v_aa(action)),
            self.action_mask.repeat(batch_size, 1, 1, 1).to(context.device),
        )

    def project_context(self, context: Tensor) -> ContextKV:
        """All the attention needs from [B * T, tokens, C], reusable over steps."""
        text = context[:, self.slices.text]
        image = context[:, self.slices.image]
        state = context[:, self.slices.state]
        return ContextKV(
            text=(
                self._split_heads(self.to_k(text)),
                self._split_heads(self.to_v(text)),
            ),
            image=(
                self._split_heads(self.to_k_ip(image)),
                self._split_heads(self.to_v_ip(image)),
            ),
            state=(
                self._split_heads(self.to_k_as(state)),
                self._split_heads(self.to_v_as(state)),
            ),
            action=self._project_action(context),
        )

    def forward(self, hidden_states: Tensor, *, context_kv: ContextKV) -> Tensor:
        query = self._split_heads(self.to_q(hidden_states))
        out = (
            F.scaled_dot_product_attention(query, *context_kv.text)
            + F.scaled_dot_product_attention(query, *context_kv.image)
            + F.scaled_dot_product_attention(query, *context_kv.state)
        )
        if context_kv.action is not None:
            key, value, mask = context_kv.action
            out = out + F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask
            )
        return self.to_out[0](out.transpose(1, 2).flatten(2))


class TemporalConv(nn.Module):
    """Four convolutions over time with one residual around all of them."""

    def __init__(self, *, channels: int, num_frames: int):
        super().__init__()
        self.num_frames = num_frames
        self.conv1 = self._stage(channels)
        # The checkpoint numbers the later convolutions 3, after a dropout.
        self.conv2 = self._stage(channels, nn.Identity())
        self.conv3 = self._stage(channels, nn.Identity())
        self.conv4 = self._stage(channels, nn.Identity())

    @staticmethod
    def _stage(channels: int, *before_conv: nn.Module) -> nn.Sequential:
        return nn.Sequential(
            nn.GroupNorm(_NORM_GROUPS, channels),
            nn.SiLU(),
            *before_conv,
            nn.Conv3d(channels, channels, (3, 1, 1), padding=(1, 0, 0)),
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        video = hidden_states.unflatten(0, (-1, self.num_frames)).transpose(1, 2)
        for stage in (self.conv1, self.conv2, self.conv3, self.conv4):
            video = stage(video)
        return hidden_states + video.transpose(1, 2).flatten(0, 1)


class _ResidualBlock(ResnetBlock2D):
    """SD2.1 residual block followed by a convolution over time."""

    def __init__(self, arch: UnifoLMWMAArch, *, in_channels: int, out_channels: int):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            time_embedding_dim=_TIME_EMBEDDING_EXPANSION * arch.model_channels,
            norm_num_groups=_NORM_GROUPS,
            norm_eps=1e-5,
            dropout=0.0,
        )
        # Spelled as in the checkpoint.
        self.temopral_conv = TemporalConv(
            channels=out_channels, num_frames=arch.num_frames
        )

    def forward(self, hidden_states: Tensor, time_embedding: Tensor) -> Tensor:
        return self.temopral_conv(super().forward(hidden_states, time_embedding))


class _TransformerBlock(nn.Module):
    def __init__(self, *, dim: int, num_heads: int, head_dim: int, attn2: nn.Module):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = StableDiffusionAttention(
            query_dim=dim, num_heads=num_heads, head_dim=head_dim
        )
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = attn2
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, hidden_states: Tensor, **attn2_inputs: ContextKV) -> Tensor:
        hidden_states = hidden_states + self.attn1(self.norm1(hidden_states))
        hidden_states = hidden_states + self.attn2(
            self.norm2(hidden_states), **attn2_inputs
        )
        return hidden_states + self.ff(self.norm3(hidden_states))


class SpatialTransformer(nn.Module):
    """Attention among the pixels of a frame, then to that frame's context."""

    def __init__(self, arch: UnifoLMWMAArch, *, channels: int, slices: TokenSlices):
        super().__init__()
        num_heads = channels // arch.head_dim
        self.norm = nn.GroupNorm(_NORM_GROUPS, channels, eps=1e-6)
        self.proj_in = nn.Linear(channels, channels)
        self.transformer_blocks = nn.ModuleList(
            [
                _TransformerBlock(
                    dim=channels,
                    num_heads=num_heads,
                    head_dim=arch.head_dim,
                    attn2=FourSourceAttention(
                        query_dim=channels,
                        num_heads=num_heads,
                        head_dim=arch.head_dim,
                        context_dim=arch.context_dim,
                        num_frames=arch.num_frames,
                        slices=slices,
                    ),
                )
            ]
        )
        self.proj_out = nn.Linear(channels, channels)

    def project_context(self, context: Tensor) -> ContextKV:
        return self.transformer_blocks[0].attn2.project_context(context)

    def forward(self, hidden_states: Tensor, *, context_kv: ContextKV) -> Tensor:
        tokens = self.norm(hidden_states).flatten(2).transpose(1, 2)
        tokens = self.proj_in(tokens)
        tokens = self.transformer_blocks[0](tokens, context_kv=context_kv)
        tokens = self.proj_out(tokens)
        return hidden_states + tokens.transpose(1, 2).reshape(hidden_states.shape)


class _TokenConv1d(nn.Conv1d):
    """A linear layer on [N, T, C] whose weight is stored as a 1x1 convolution."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(in_channels, out_channels, kernel_size=1)

    def forward(self, tokens: Tensor) -> Tensor:
        return F.linear(tokens, self.weight.squeeze(-1), self.bias)


class TemporalTransformer(nn.Module):
    """Attention among the frames of each pixel; both attentions are over time."""

    def __init__(
        self,
        *,
        channels: int,
        num_heads: int,
        head_dim: int,
        num_frames: int,
        conv_projection: bool = False,
    ):
        super().__init__()
        inner_dim = num_heads * head_dim
        projection = _TokenConv1d if conv_projection else nn.Linear
        self.num_frames = num_frames
        self.norm = nn.GroupNorm(_NORM_GROUPS, channels, eps=1e-6)
        self.proj_in = projection(channels, inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [
                _TransformerBlock(
                    dim=inner_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    attn2=StableDiffusionAttention(
                        query_dim=inner_dim, num_heads=num_heads, head_dim=head_dim
                    ),
                )
            ]
        )
        self.proj_out = projection(inner_dim, channels)

    def forward(self, hidden_states: Tensor) -> Tensor:
        video = hidden_states.unflatten(0, (-1, self.num_frames)).transpose(1, 2)
        batch_size, _, _, height, width = video.shape
        tokens = self.norm(video).permute(0, 3, 4, 2, 1).flatten(0, 2)
        tokens = self.proj_in(tokens)
        for block in self.transformer_blocks:
            tokens = block(tokens)
        tokens = self.proj_out(tokens)
        video = tokens.unflatten(0, (batch_size, height, width))
        return hidden_states + video.permute(0, 3, 4, 1, 2).flatten(0, 1)


class UNetOutput(msgspec.Struct):
    # [B, latent channels, T, h, w]
    velocity: Tensor
    # Nine tensors [B, T, C, h, w], in the order in which they are computed.
    hidden_states: tuple[Tensor, ...]


def _transformers(
    arch: UnifoLMWMAArch, *, channels: int, slices: TokenSlices
) -> list[nn.Module]:
    return [
        SpatialTransformer(arch, channels=channels, slices=slices),
        TemporalTransformer(
            channels=channels,
            num_heads=channels // arch.head_dim,
            head_dim=arch.head_dim,
            num_frames=arch.num_frames,
        ),
    ]


def _build_input_blocks(
    arch: UnifoLMWMAArch, *, slices: TokenSlices
) -> tuple[nn.ModuleList, list[int]]:
    """The blocks and the number of channels each one outputs."""
    channels = arch.model_channels
    # Noisy latent and image latent.
    conv_in = nn.Conv2d(2 * arch.latent_channels, channels, 3, padding=1)
    blocks = [nn.ModuleList([conv_in])]
    block_channels = [channels]
    for level, mult in enumerate(arch.channel_mult):
        out_channels = mult * arch.model_channels
        for _ in range(arch.num_res_blocks):
            layers = [
                _ResidualBlock(arch, in_channels=channels, out_channels=out_channels)
            ]
            channels = out_channels
            if level in arch.attention_levels:
                layers += _transformers(arch, channels=channels, slices=slices)
            blocks.append(nn.ModuleList(layers))
            block_channels.append(channels)
        if level < len(arch.channel_mult) - 1:
            blocks.append(nn.ModuleList([Downsample2D(channels, padding=1)]))
            block_channels.append(channels)
    return nn.ModuleList(blocks), block_channels


def _build_middle_block(
    arch: UnifoLMWMAArch, *, channels: int, slices: TokenSlices
) -> nn.ModuleList:
    return nn.ModuleList(
        [
            _ResidualBlock(arch, in_channels=channels, out_channels=channels),
            *_transformers(arch, channels=channels, slices=slices),
            _ResidualBlock(arch, in_channels=channels, out_channels=channels),
        ]
    )


def _build_output_blocks(
    arch: UnifoLMWMAArch, *, skip_channels: list[int], slices: TokenSlices
) -> nn.ModuleList:
    remaining_skips = list(skip_channels)
    channels = remaining_skips[-1]
    blocks = []
    for level, mult in reversed(list(enumerate(arch.channel_mult))):
        out_channels = mult * arch.model_channels
        for index in range(arch.num_res_blocks + 1):
            in_channels = channels + remaining_skips.pop()
            layers = [
                _ResidualBlock(arch, in_channels=in_channels, out_channels=out_channels)
            ]
            channels = out_channels
            if level in arch.attention_levels:
                layers += _transformers(arch, channels=channels, slices=slices)
            if level > 0 and index == arch.num_res_blocks:
                layers.append(Upsample2D(channels))
            blocks.append(nn.ModuleList(layers))
    return nn.ModuleList(blocks)


def _run_layers(
    layers: nn.ModuleList,
    hidden_states: Tensor,
    *,
    time_embedding: Tensor,
    context_kv: Iterator[ContextKV],
) -> Tensor:
    for layer in layers:
        if isinstance(layer, _ResidualBlock):
            hidden_states = layer(hidden_states, time_embedding)
        elif isinstance(layer, SpatialTransformer):
            hidden_states = layer(hidden_states, context_kv=next(context_kv))
        else:
            hidden_states = layer(hidden_states)
    return hidden_states


class UnifoLMVideoUNet(nn.Module):
    """Predicts the video velocity, and hidden states for the action and state heads."""

    def __init__(self, arch: UnifoLMWMAArch, *, omit_action_tokens: bool = False):
        super().__init__()
        channels = arch.model_channels
        self.num_frames = arch.num_frames
        self.model_channels = channels
        action_len = arch.num_frames * arch.tokens_per_frame
        slices = token_slices(
            action_len=0 if omit_action_tokens else action_len,
            text_len=arch.text_len,
            obs_steps=arch.obs_steps,
        )
        self.num_context_tokens = slices.image.start + arch.tokens_per_frame
        # Not where a context with action tokens has these sources, but the weights
        # were trained so.
        output_slices = token_slices(
            action_len=0 if omit_action_tokens else arch.num_frames,
            text_len=arch.text_len,
            obs_steps=arch.obs_steps,
        )

        embedding_dim = _TIME_EMBEDDING_EXPANSION * channels
        self.time_embed = TimestepEmbedding(channels, embedding_dim)
        self.fps_embedding = TimestepEmbedding(channels, embedding_dim)
        self.init_attn = nn.ModuleList(
            [
                TemporalTransformer(
                    channels=channels,
                    num_heads=arch.init_attn_heads,
                    head_dim=arch.head_dim,
                    num_frames=arch.num_frames,
                    conv_projection=True,
                )
            ]
        )
        self.input_blocks, skip_channels = _build_input_blocks(arch, slices=slices)
        self.middle_block = _build_middle_block(
            arch, channels=skip_channels[-1], slices=slices
        )
        self.output_blocks = _build_output_blocks(
            arch, skip_channels=skip_channels, slices=output_slices
        )
        self.num_spatial_transformers = len(self._spatial_transformers())
        self.out = nn.Sequential(
            nn.GroupNorm(_NORM_GROUPS, channels),
            nn.SiLU(),
            nn.Conv2d(channels, arch.latent_channels, 3, padding=1),
        )

        # Blocks whose output the heads read: the last one of each level;
        # on the way up, the one before the upsampling block.
        blocks_per_level = arch.num_res_blocks + 1
        last = blocks_per_level * len(arch.channel_mult) - 1
        self.input_state_blocks = tuple(
            range(arch.num_res_blocks, last + 1, blocks_per_level)
        )
        self.output_state_blocks = (
            *range(arch.num_res_blocks - 1, last - 1, blocks_per_level),
            last,
        )

    def _spatial_transformers(self) -> list[SpatialTransformer]:
        """In the order they run."""
        return [
            layer
            for layers in (*self.input_blocks, self.middle_block, *self.output_blocks)
            for layer in layers
            if isinstance(layer, SpatialTransformer)
        ]

    def _split_frames(self, hidden_states: Tensor) -> Tensor:
        return hidden_states.unflatten(0, (-1, self.num_frames))

    def _embed_time(
        self, *, timestep: Tensor, fps: Tensor, dtype: torch.dtype
    ) -> Tensor:
        def sinusoid(value: Tensor) -> Tensor:
            # Computed in fp32, whatever type the weights have.
            return timestep_embedding(
                value,
                self.model_channels,
                flip_sin_to_cos=True,
                downscale_freq_shift=0.0,
            ).to(dtype)

        embedding = self.time_embed(sinusoid(timestep)) + self.fps_embedding(
            sinusoid(fps)
        )
        return embedding.repeat_interleave(self.num_frames, dim=0)

    def project_context(self, context: Tensor) -> tuple[ContextKV, ...]:
        """Per-request inputs of every spatial transformer, in the order they run."""
        num_rows, num_tokens, _ = context.shape
        if num_tokens != self.num_context_tokens or num_rows % self.num_frames != 0:
            raise ValueError(
                f"context must be [B * {self.num_frames}, {self.num_context_tokens}, "
                f"C], got {list(context.shape)}"
            )
        return tuple(
            layer.project_context(context) for layer in self._spatial_transformers()
        )

    def forward(
        self,
        sample: Tensor,
        *,
        timestep: Tensor,
        fps: Tensor,
        context_kv: tuple[ContextKV, ...],
    ) -> UNetOutput:
        """``sample`` is [B, 8, T, h, w]; ``timestep`` and ``fps`` are [B].

        ``sample`` and ``context_kv`` must have the type of the weights.
        """
        if len(context_kv) != self.num_spatial_transformers:
            raise ValueError(
                f"context_kv must have {self.num_spatial_transformers} entries, one "
                f"per spatial transformer, got {len(context_kv)}"
            )
        run_layers = partial(
            _run_layers,
            time_embedding=self._embed_time(
                timestep=timestep, fps=fps, dtype=sample.dtype
            ),
            context_kv=iter(context_kv),
        )
        hidden_states = sample.transpose(1, 2).flatten(0, 1)
        skips = []
        collected = []
        for index, layers in enumerate(self.input_blocks):
            hidden_states = run_layers(layers, hidden_states)
            if index == 0:
                hidden_states = self.init_attn[0](hidden_states)
            skips.append(hidden_states)
            if index in self.input_state_blocks:
                collected.append(hidden_states)
        hidden_states = run_layers(self.middle_block, hidden_states)
        collected.append(hidden_states)
        for index, layers in enumerate(self.output_blocks):
            hidden_states = torch.cat([hidden_states, skips.pop()], dim=1)
            hidden_states = run_layers(layers, hidden_states)
            if index in self.output_state_blocks:
                collected.append(hidden_states)
        return UNetOutput(
            velocity=self._split_frames(self.out(hidden_states)).transpose(1, 2),
            hidden_states=tuple(self._split_frames(state) for state in collected),
        )
