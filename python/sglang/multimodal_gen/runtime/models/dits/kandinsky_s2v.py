# Copied and adapted from: https://github.com/huggingface/diffusers
# (models/transformers/transformer_kandinsky_s2v.py)

# SPDX-License-Identifier: Apache-2.0
"""Kandinsky S2V 1.0 speech-to-video transformer.

Module and parameter names match the checkpoints, so a Diffusers
``transformer/diffusion_pytorch_model.safetensors`` loads with no remapping.

Inference is batch size 1 and the tensors carry no batch axis inside the model:
the visual stream is one packed sequence ``[memory | ref | visual]``, and the
speech cross-attention is frame-aligned. Ulysses shards that packed sequence;
the text and audio towers and the conditioning stay replicated.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.configs.models.dits.kandinsky_s2v import (
    KandinskyS2VArchConfig,
    KandinskyS2VConfig,
)
from sglang.multimodal_gen.configs.models.fsdp import is_module_list_entry_in
from sglang.multimodal_gen.runtime.distributed import divide, get_tp_world_size
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ring_ctx,
    get_ulysses_ctx,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    SpShard,
    gather_seq,
    shard_like,
    shard_seq,
    tail_attn_meta,
)
from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.srt.layers.utils.common import add_prefix

_ARCH_CONFIG_DEFAULTS = KandinskyS2VArchConfig()

# The first latent frame takes a single audio token, so the rest need at least one frame.
_MIN_DURATION = 2

_BLOCK_CONTAINERS = (
    "text_transformer_blocks",
    "audio_transformer_blocks",
    "visual_transformer_blocks",
)

# The checkpoint keeps the time embedding and every normalisation in fp32, and the
# AdaLN modulation runs in fp32. Diffusers' `_keep_in_fp32_modules` for this model;
# matched against the last component of a module's name.
_FP32_MODULE_NAMES = frozenset(
    {
        "time_embeddings",
        "modulation",
        "text_modulation",
        "visual_modulation",
        "norm",
        "self_attention_norm",
        "cross_attention_norm",
        "cross_attention_norm_v2a",
        "feed_forward_norm",
        "query_norm",
        "key_norm",
    }
)


def _is_transformer_block(name: str, module: object) -> bool:
    return is_module_list_entry_in(name, _BLOCK_CONTAINERS)


def get_freqs(dim: int, max_period: float = 10000.0) -> torch.Tensor:
    return torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=dim, dtype=torch.float32)
        / dim
    )


def apply_rotary(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """RoPE apply in fp32 (rope tables are fp32), cast back to ``x.dtype``."""
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2).float()
    return (rope.float() * x_).sum(dim=-1).reshape(*x.shape).to(dtype=x.dtype)


def audio_group_lengths(num_audio_tokens: int, duration: int) -> list[int]:
    """First latent frame gets one audio token, the remaining frames split the rest evenly."""
    if duration < _MIN_DURATION:
        raise ValueError(
            f"duration must be >= {_MIN_DURATION} to split audio tokens, got {duration}"
        )
    # Fewer tokens than frames leaves empty groups, whose attention rows are fully
    # masked; SDPA returns NaN for those and it spreads through every later block.
    if num_audio_tokens < duration:
        raise ValueError(
            f"{num_audio_tokens} audio tokens cannot cover {duration} latent frames: "
            "every frame needs at least one"
        )
    rest = num_audio_tokens - 1
    bounds = [rest * i // (duration - 1) for i in range(duration)]
    return [1] + [
        end - start for start, end in zip(bounds[:-1], bounds[1:], strict=True)
    ]


def audio_group_index(
    num_audio_tokens: int, duration: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather index ``(duration, max_len)`` of each latent frame's audio tokens, and a mask of the real ones."""
    max_len = max(
        audio_group_lengths(num_audio_tokens=num_audio_tokens, duration=duration)
    )
    # the bounds of audio_group_lengths, computed on the device rather than uploaded
    ends = 1 + (num_audio_tokens - 1) * torch.arange(duration, device=device) // (
        duration - 1
    )
    starts = F.pad(ends[:-1], (1, 0))
    positions = torch.arange(max_len, device=device)
    mask = positions < (ends - starts)[:, None]
    # The last group is the longest, so the padded index of every other group stays in range.
    index = starts[:, None] + positions
    return index, mask


def _on_device(table: torch.Tensor, device: torch.device) -> torch.Tensor:
    return table if table.device == device else table.to(device)


def _validate_parallelism(num_heads: int, ff_dim: int) -> None:
    """TP splits the heads and the FFN; Ulysses splits the heads left after TP."""
    ring_size, _ = get_ring_ctx()
    if ring_size != 1:
        raise NotImplementedError("Kandinsky S2V does not support ring attention.")
    tp_size = get_tp_world_size()
    for name, value in (("attention heads", num_heads), ("ff_dim", ff_dim)):
        if value % tp_size:
            raise ValueError(
                f"Kandinsky S2V {name} {value} must be divisible by the TP size {tp_size}."
            )
    ulysses_size, _ = get_ulysses_ctx()
    local_heads = num_heads // tp_size
    if local_heads % ulysses_size:
        raise ValueError(
            f"Kandinsky S2V TP-local attention heads {local_heads} must be divisible "
            f"by the Ulysses size {ulysses_size} (heads={num_heads}, TP={tp_size})."
        )


class KandinskyS2VTimeEmbeddings(nn.Module):
    def __init__(self, model_dim: int, time_dim: int, max_period: float = 10000.0):
        super().__init__()
        if model_dim % 2 != 0:
            raise ValueError(f"model_dim must be even, got {model_dim}")
        self.model_dim = model_dim
        self.max_period = max_period
        # A plain attribute rather than a buffer: rebuilt by post_load_weights
        # after a meta-device build, and never cast down by `.to(dtype)`.
        self.freqs = get_freqs(dim=model_dim // 2, max_period=max_period)
        self.in_layer = nn.Linear(model_dim, time_dim, bias=True)
        self.activation = nn.SiLU()
        self.out_layer = nn.Linear(time_dim, time_dim, bias=True)

    def build_tables(self) -> None:
        self.freqs = get_freqs(dim=self.model_dim // 2, max_period=self.max_period)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        # stays fp32 all the way into the AdaLN path
        self.freqs = _on_device(table=self.freqs, device=time.device)
        args = torch.outer(time.to(torch.float32), self.freqs)
        time_embed = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.out_layer(self.activation(self.in_layer(time_embed)))


class KandinskyS2VGeneralEmbeddings(nn.Module):
    """Linear projection plus LayerNorm; used for text, pooled text and audio."""

    def __init__(self, dim: int, model_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(dim, model_dim, bias=True)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=True)

    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        embed = self.in_layer(embed)
        return self.norm(embed.float()).type_as(embed)


class KandinskyS2VVisualEmbeddings(nn.Module):
    """Patch projection for ``[T, H, W, C]`` visual tokens."""

    def __init__(
        self, visual_dim: int, model_dim: int, patch_size: tuple[int, int, int]
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = nn.Linear(math.prod(patch_size) * visual_dim, model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        duration, height, width, channels = x.shape
        p_t, p_h, p_w = self.patch_size
        x = (
            x.view(
                duration // p_t, p_t, height // p_h, p_h, width // p_w, p_w, channels
            )
            .permute(0, 2, 4, 1, 3, 5, 6)
            .flatten(3, 6)
        )
        return self.in_layer(x)


class KandinskyS2VModulation(nn.Module):
    """AdaLN modulation projection."""

    def __init__(self, time_dim: int, model_dim: int, num_params: int):
        super().__init__()
        self.activation = nn.SiLU()
        self.out_layer = nn.Linear(time_dim, num_params * model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.activation(x.to(self.out_layer.weight.dtype)))


class KandinskyS2VFeedForward(nn.Module):
    def __init__(self, dim: int, ff_dim: int, prefix: str = ""):
        super().__init__()
        self.in_layer = ColumnParallelLinear(
            dim,
            ff_dim,
            bias=False,
            gather_output=False,
            prefix=add_prefix("in_layer", prefix),
        )
        self.activation = nn.GELU()
        self.out_layer = RowParallelLinear(
            ff_dim,
            dim,
            bias=False,
            input_is_parallel=True,
            prefix=add_prefix("out_layer", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.in_layer(x)
        x, _ = self.out_layer(self.activation(x))
        return x


class KandinskyS2VAttention(nn.Module):
    """Attention with head-local QK RMSNorm.

    TP splits whole heads: column-parallel Q/K/V, row-parallel output.
    Visual self-attention runs through Ulysses; every other role (text and audio
    self-attention, cross-attention to text) has replicated K/V and stays local.
    The frame-aligned speech cross-attention has its own entry point."""

    def __init__(
        self,
        num_channels: int,
        head_dim: int,
        supported_attention_backends: set[AttentionBackendEnum],
        skip_sequence_parallel: bool,
        is_cross_attention: bool = False,
        prefix: str = "",
    ):
        super().__init__()
        if num_channels % head_dim != 0:
            raise ValueError(
                f"num_channels={num_channels} not divisible by head_dim={head_dim}"
            )
        self.num_heads = num_channels // head_dim
        self.local_num_heads = divide(self.num_heads, get_tp_world_size())
        for name in ("to_query", "to_key", "to_value"):
            self.add_module(
                name,
                ColumnParallelLinear(
                    num_channels,
                    num_channels,
                    bias=True,
                    gather_output=False,
                    prefix=add_prefix(name, prefix),
                ),
            )
        self.query_norm = nn.RMSNorm(head_dim)
        self.key_norm = nn.RMSNorm(head_dim)
        self.out_layer = RowParallelLinear(
            num_channels,
            num_channels,
            bias=True,
            input_is_parallel=True,
            prefix=add_prefix("out_layer", prefix),
        )
        self.attention = USPAttention(
            num_heads=self.local_num_heads,
            global_num_heads=self.num_heads,
            head_size=head_dim,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            is_cross_attention=is_cross_attention,
            skip_sequence_parallel=skip_sequence_parallel,
            prefix=add_prefix("attention", prefix),
        )

    def _project(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        rotary_emb: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cond = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        shape, cond_shape = hidden_states.shape[:-1], cond.shape[:-1]
        # rank-local whole heads after the column-parallel projections
        heads = self.local_num_heads
        query = self.to_query(hidden_states)[0].reshape(*shape, heads, -1)
        key = self.to_key(cond)[0].reshape(*cond_shape, heads, -1)
        value = self.to_value(cond)[0].reshape(*cond_shape, heads, -1)

        query = self.query_norm(query.float()).type_as(query)
        key = self.key_norm(key.float()).type_as(key)
        if rotary_emb is not None:
            query = apply_rotary(x=query, rope=rotary_emb).type_as(query)
            key = apply_rotary(x=key, rope=rotary_emb).type_as(key)
        return query, key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        rotary_emb: torch.Tensor | None = None,
        attn_mask_meta: dict | None = None,
    ) -> torch.Tensor:
        query, key, value = self._project(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            rotary_emb=rotary_emb,
        )
        hidden_states = self.attention(
            query.unsqueeze(0),
            key.unsqueeze(0),
            value.unsqueeze(0),
            attn_mask_meta=attn_mask_meta,
        ).squeeze(0)
        return self.out_layer(hidden_states.flatten(-2, -1))[0]

    def forward_frame_aligned(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        plan: _FrameAlignedPlan,
    ) -> torch.Tensor:
        """Block-diagonal attention: each latent frame attends to its own audio tokens.

        The frames are equal in size, so the queries are laid out on a
        ``(frames, tokens_per_frame)`` grid; the audio groups are not, so they are
        gathered into a padded axis and masked. The masked SDPA call is the one
        Diffusers' native dispatch makes, and the K/V are a handful of tokens per
        frame, so no backend dispatch is involved."""
        query, key, value = self._project(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            rotary_emb=None,
        )
        query = plan.to_grid(query)
        key = key[plan.kv_index]
        value = value[plan.kv_index]
        out = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=plan.kv_mask[:, None, None, :],
        ).transpose(1, 2)
        out = plan.from_grid(out)
        return self.out_layer(out.flatten(-2, -1))[0]


class _FrameAlignedPlan:
    """Where this rank's noisy tokens sit on the ``(frame, token)`` grid.

    Without sequence parallelism the local noisy rows are the whole grid and the
    mapping is a reshape. Under Ulysses a rank holds a contiguous slice of the
    packed sequence, which may start and end mid-frame; its rows are scattered
    into the frames they touch, and the padding rows of the grid are dropped."""

    def __init__(
        self,
        *,
        local_start: int,
        local_end: int,
        num_clean_tokens: int,
        duration: int,
        tokens_per_frame: int,
        kv_index: torch.Tensor,
        kv_mask: torch.Tensor,
    ):
        noisy_start = num_clean_tokens
        noisy_end = num_clean_tokens + duration * tokens_per_frame
        start = max(local_start, noisy_start)
        end = min(local_end, noisy_end)
        # local row range of this rank's noisy tokens
        self.row_start = max(start - local_start, 0)
        self.row_end = max(end - local_start, self.row_start)
        self.num_rows = self.row_end - self.row_start
        self.tokens_per_frame = tokens_per_frame
        self.scatter_index: torch.Tensor | None = None
        if self.num_rows == 0:
            return
        first_frame = (start - noisy_start) // tokens_per_frame
        last_frame = (end - 1 - noisy_start) // tokens_per_frame
        self.num_frames = last_frame - first_frame + 1
        self.kv_index = kv_index[first_frame : last_frame + 1]
        self.kv_mask = kv_mask[first_frame : last_frame + 1]
        offset = start - noisy_start - first_frame * tokens_per_frame
        if offset != 0 or self.num_rows != self.num_frames * tokens_per_frame:
            self.scatter_index = torch.arange(
                offset, offset + self.num_rows, device=kv_index.device
            )

    def to_grid(self, rows: torch.Tensor) -> torch.Tensor:
        if self.scatter_index is not None:
            grid = rows.new_zeros(
                self.num_frames * self.tokens_per_frame, *rows.shape[1:]
            )
            rows = grid.index_copy(0, self.scatter_index, rows)
        return rows.reshape(self.num_frames, self.tokens_per_frame, *rows.shape[1:])

    def from_grid(self, grid: torch.Tensor) -> torch.Tensor:
        rows = grid.flatten(0, 1)
        if self.scatter_index is not None:
            rows = rows.index_select(0, self.scatter_index)
        return rows


class KandinskyS2VOutLayer(nn.Module):
    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        visual_dim: int,
        patch_size: tuple[int, int, int],
    ):
        super().__init__()
        self.patch_size = patch_size
        self.modulation = KandinskyS2VModulation(
            time_dim=time_dim, model_dim=model_dim, num_params=2
        )
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.out_layer = nn.Linear(
            model_dim, math.prod(patch_size) * visual_dim, bias=True
        )

    def forward(
        self,
        visual_embed: torch.Tensor,
        time_embed: torch.Tensor,
        time_embed_idx: torch.Tensor,
    ) -> torch.Tensor:
        """``(T, H, W, model_dim)`` -> ``(T*p0, H*p1, W*p2, visual_dim)``."""
        shift, scale = (
            p.float()[:, None, None].index_select(0, time_embed_idx)
            for p in torch.chunk(self.modulation(time_embed), 2, dim=-1)
        )
        visual_embed = (
            self.norm(visual_embed.float()) * (scale + 1.0) + shift
        ).type_as(visual_embed)
        x = self.out_layer(visual_embed)

        duration, height, width, _ = x.shape
        return (
            x.view(duration, height, width, -1, *self.patch_size)
            .permute(0, 4, 1, 5, 2, 6, 3)
            .flatten(0, 1)
            .flatten(1, 2)
            .flatten(2, 3)
        )


class KandinskyS2VRoPE1D(nn.Module):
    def __init__(self, dim: int, max_pos: int = 1024, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_pos = max_pos
        self.max_period = max_period
        self.build_tables()

    def build_tables(self) -> None:
        freq = get_freqs(dim=self.dim // 2, max_period=self.max_period)
        pos = torch.arange(self.max_pos, dtype=freq.dtype)
        # plain attribute, so `.to(torch.bfloat16)` leaves the table in fp32
        self.args = torch.outer(pos, freq)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        self.args = _on_device(table=self.args, device=pos.device)
        args = self.args[pos]
        rope = torch.stack(
            [torch.cos(args), -torch.sin(args), torch.sin(args), torch.cos(args)],
            dim=-1,
        )
        return rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4)


class KandinskyS2VRoPE3D(nn.Module):
    """3-D RoPE; the temporal axis spans negative positions for memory frames."""

    def __init__(
        self,
        axes_dims: tuple[int, int, int],
        max_pos: tuple[int, int, int] = (128, 128, 128),
        max_period: float = 10000.0,
    ):
        super().__init__()
        self.axes_dims = axes_dims
        self.max_pos = max_pos
        self.max_period = max_period
        self.offsets_t = max_pos[0]
        self.build_tables()

    def build_tables(self) -> None:
        # plain attributes, so `.to(torch.bfloat16)` leaves the tables in fp32
        self.args = []
        for i, (axes_dim, ax_max_pos) in enumerate(
            zip(self.axes_dims, self.max_pos, strict=True)
        ):
            freq = get_freqs(dim=axes_dim // 2, max_period=self.max_period)
            pos = (
                torch.arange(-ax_max_pos, ax_max_pos, dtype=freq.dtype)
                if i == 0
                else torch.arange(ax_max_pos, dtype=freq.dtype)
            )
            self.args.append(torch.outer(pos, freq))

    def forward(
        self,
        shape: tuple[int, int, int],
        pos: list[torch.Tensor],
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> torch.Tensor:
        duration, height, width = shape
        self.args = [_on_device(table=args, device=pos[0].device) for args in self.args]
        args_0, args_1, args_2 = self.args
        args_t = args_0[pos[0] + self.offsets_t] / scale_factor[0]
        args_h = args_1[pos[1]] / scale_factor[1]
        args_w = args_2[pos[2]] / scale_factor[2]

        args = torch.cat(
            [
                args_t.view(duration, 1, 1, -1).repeat(1, height, width, 1),
                args_h.view(1, height, 1, -1).repeat(duration, 1, width, 1),
                args_w.view(1, 1, width, -1).repeat(duration, height, 1, 1),
            ],
            dim=-1,
        )
        rope = torch.stack(
            [torch.cos(args), -torch.sin(args), torch.sin(args), torch.cos(args)],
            dim=-1,
        )
        return rope.view(*rope.shape[:-1], 2, 2).unsqueeze(-4)


def _modulate(
    norm: nn.Module,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    return (
        norm(x.float()) * (scale.float().index_select(0, idx) + 1.0)
        + shift.float().index_select(0, idx)
    ).type_as(x)


def _gated_residual(
    x: torch.Tensor, gate: torch.Tensor, out: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    return (x.float() + gate.float().index_select(0, idx) * out.float()).type_as(x)


class KandinskyS2VTransformerTextEncoderBlock(nn.Module):
    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        ff_dim: int,
        head_dim: int,
        supported_attention_backends: set[AttentionBackendEnum],
        prefix: str = "",
    ):
        super().__init__()
        self.text_modulation = KandinskyS2VModulation(
            time_dim=time_dim, model_dim=model_dim, num_params=6
        )
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = KandinskyS2VAttention(
            num_channels=model_dim,
            head_dim=head_dim,
            supported_attention_backends=supported_attention_backends,
            skip_sequence_parallel=True,
            prefix=add_prefix("self_attention", prefix),
        )
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = KandinskyS2VFeedForward(
            dim=model_dim, ff_dim=ff_dim, prefix=add_prefix("feed_forward", prefix)
        )

    def forward(
        self,
        x: torch.Tensor,
        time_embed: torch.Tensor,
        rope: torch.Tensor,
        time_embed_idx: torch.Tensor,
    ) -> torch.Tensor:
        self_attn_params, ff_params = torch.chunk(
            self.text_modulation(time_embed), 2, dim=-1
        )
        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        out = _modulate(
            norm=self.self_attention_norm,
            x=x,
            shift=shift,
            scale=scale,
            idx=time_embed_idx,
        )
        out = self.self_attention(out, rotary_emb=rope)
        x = _gated_residual(x=x, gate=gate, out=out, idx=time_embed_idx)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = _modulate(
            norm=self.feed_forward_norm,
            x=x,
            shift=shift,
            scale=scale,
            idx=time_embed_idx,
        )
        out = self.feed_forward(out)
        return _gated_residual(x=x, gate=gate, out=out, idx=time_embed_idx)


class KandinskyS2VTransformerAudioEncoderBlock(nn.Module):
    """Plain pre-norm transformer block; the audio tower is not time-modulated."""

    def __init__(
        self,
        model_dim: int,
        ff_dim: int,
        head_dim: int,
        supported_attention_backends: set[AttentionBackendEnum],
        prefix: str = "",
    ):
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=True)
        self.self_attention = KandinskyS2VAttention(
            num_channels=model_dim,
            head_dim=head_dim,
            supported_attention_backends=supported_attention_backends,
            skip_sequence_parallel=True,
            prefix=add_prefix("self_attention", prefix),
        )
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=True)
        self.feed_forward = KandinskyS2VFeedForward(
            dim=model_dim, ff_dim=ff_dim, prefix=add_prefix("feed_forward", prefix)
        )

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attention(
            self.self_attention_norm(x.float()).type_as(x), rotary_emb=rope
        )
        return x + self.feed_forward(self.feed_forward_norm(x.float()).type_as(x))


class KandinskyS2VTransformerDecoderBlock(nn.Module):
    """Visual block; ``enable_audio`` adds the frame-aligned speech adapter."""

    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        ff_dim: int,
        head_dim: int,
        supported_attention_backends: set[AttentionBackendEnum],
        enable_audio: bool = False,
        prefix: str = "",
    ):
        super().__init__()
        self.visual_modulation = KandinskyS2VModulation(
            time_dim=time_dim, model_dim=model_dim, num_params=9
        )

        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = KandinskyS2VAttention(
            num_channels=model_dim,
            head_dim=head_dim,
            supported_attention_backends=supported_attention_backends,
            skip_sequence_parallel=False,
            prefix=add_prefix("self_attention", prefix),
        )

        self.cross_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.cross_attention = KandinskyS2VAttention(
            num_channels=model_dim,
            head_dim=head_dim,
            supported_attention_backends=supported_attention_backends,
            skip_sequence_parallel=True,
            is_cross_attention=True,
            prefix=add_prefix("cross_attention", prefix),
        )

        self.enable_audio = enable_audio
        if enable_audio:
            self.cross_attention_norm_v2a = nn.LayerNorm(
                model_dim, elementwise_affine=True
            )
            self.cross_attention_v2a = KandinskyS2VAttention(
                num_channels=model_dim,
                head_dim=head_dim,
                supported_attention_backends=supported_attention_backends,
                skip_sequence_parallel=True,
                is_cross_attention=True,
                prefix=add_prefix("cross_attention_v2a", prefix),
            )

        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = KandinskyS2VFeedForward(
            dim=model_dim, ff_dim=ff_dim, prefix=add_prefix("feed_forward", prefix)
        )

    def forward(
        self,
        visual_embed: torch.Tensor,
        text_embed: torch.Tensor,
        audio_embed: torch.Tensor,
        time_embed: torch.Tensor,
        rope: torch.Tensor,
        time_embed_idx: torch.Tensor,
        audio_plan: _FrameAlignedPlan,
        attn_mask_meta: dict | None,
    ) -> torch.Tensor:
        self_attn_params, cross_attn_params, ff_params = torch.chunk(
            self.visual_modulation(time_embed), 3, dim=-1
        )

        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        out = _modulate(
            norm=self.self_attention_norm,
            x=visual_embed,
            shift=shift,
            scale=scale,
            idx=time_embed_idx,
        )
        out = self.self_attention(out, rotary_emb=rope, attn_mask_meta=attn_mask_meta)
        visual_embed = _gated_residual(
            x=visual_embed, gate=gate, out=out, idx=time_embed_idx
        )

        shift, scale, gate = torch.chunk(cross_attn_params, 3, dim=-1)
        out = _modulate(
            norm=self.cross_attention_norm,
            x=visual_embed,
            shift=shift,
            scale=scale,
            idx=time_embed_idx,
        )
        out = self.cross_attention(out, encoder_hidden_states=text_embed)
        visual_embed = _gated_residual(
            x=visual_embed, gate=gate, out=out, idx=time_embed_idx
        )

        if self.enable_audio and audio_plan.num_rows > 0:
            # Speech conditions only the noisy tail, frame by frame. The residual
            # is ungated, as in native generation with audio_adaln=False.
            start, end = audio_plan.row_start, audio_plan.row_end
            noisy = visual_embed[start:end]
            out = self.cross_attention_v2a.forward_frame_aligned(
                hidden_states=self.cross_attention_norm_v2a(noisy.float()).type_as(
                    noisy
                ),
                encoder_hidden_states=audio_embed,
                plan=audio_plan,
            )
            visual_embed = torch.cat(
                [visual_embed[:start], noisy + out, visual_embed[end:]], dim=0
            )

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        out = _modulate(
            norm=self.feed_forward_norm,
            x=visual_embed,
            shift=shift,
            scale=scale,
            idx=time_embed_idx,
        )
        out = self.feed_forward(out)
        return _gated_residual(x=visual_embed, gate=gate, out=out, idx=time_embed_idx)


class KandinskyS2VTransformer3DModel(BaseDiT, LayerwiseOffloadableModuleMixin):
    """Native sglang-diffusion implementation of the Kandinsky S2V 1.0 transformer.

    The visual stream is one packed sequence ``[memory | ref | visual]``:
    FramePack memory from the previous chunk at 4x / 2x / 1x temporal
    downsampling (negative temporal RoPE positions), the reference frame, and the
    noisy latent. ``memory`` and ``ref`` are clean, so they are modulated with
    ``t = 0``; the modulation holds both rows and an index selects per token.
    """

    _fsdp_shard_conditions = [_is_transformer_block]
    _compile_conditions = [_is_transformer_block]
    param_names_mapping = _ARCH_CONFIG_DEFAULTS.param_names_mapping
    reverse_param_names_mapping = _ARCH_CONFIG_DEFAULTS.reverse_param_names_mapping
    lora_param_names_mapping = _ARCH_CONFIG_DEFAULTS.lora_param_names_mapping
    _supported_attention_backends = {
        AttentionBackendEnum.FA,
        AttentionBackendEnum.TORCH_SDPA,
    }

    def __init__(
        self,
        config: KandinskyS2VConfig,
        hf_config: dict[str, Any],
        quant_config: Any = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)
        if quant_config is not None:
            raise NotImplementedError("Kandinsky S2V does not support quantization.")
        arch: KandinskyS2VArchConfig = self.config
        head_dim = sum(arch.axes_dims)
        _validate_parallelism(num_heads=arch.model_dim // head_dim, ff_dim=arch.ff_dim)

        self.model_dim = arch.model_dim
        self.enable_framepack = arch.enable_framepack
        self._build_embeddings(arch=arch, head_dim=head_dim)
        self._build_blocks(arch=arch, head_dim=head_dim)
        self.out_layer = KandinskyS2VOutLayer(
            model_dim=arch.model_dim,
            time_dim=arch.time_dim,
            visual_dim=arch.out_visual_dim,
            patch_size=arch.patch_size,
        )

        self._keep_fp32_modules()
        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.num_channels_latents
        self.layer_names = [
            "text_transformer_blocks",
            "audio_transformer_blocks",
            "visual_transformer_blocks",
        ]
        self.__post_init__()

    def _build_embeddings(self, arch: KandinskyS2VArchConfig, head_dim: int) -> None:
        self.time_embeddings = KandinskyS2VTimeEmbeddings(
            model_dim=arch.model_dim, time_dim=arch.time_dim
        )
        self.text_embeddings = KandinskyS2VGeneralEmbeddings(
            dim=arch.in_text_dim, model_dim=arch.model_dim
        )
        self.pooled_text_embeddings = KandinskyS2VGeneralEmbeddings(
            dim=arch.in_text_dim2, model_dim=arch.time_dim
        )
        self.audio_embeddings = KandinskyS2VGeneralEmbeddings(
            dim=arch.in_audio_dim, model_dim=arch.model_dim
        )

        patch = arch.patch_size
        self.visual_embeddings = KandinskyS2VVisualEmbeddings(
            visual_dim=arch.in_visual_dim, model_dim=arch.model_dim, patch_size=patch
        )
        for name, coef in (
            ("visual_embeddings_proj1x", arch.patch_proj1x_coef),
            ("visual_embeddings_proj2x", arch.patch_proj2x_coef),
            ("visual_embeddings_proj4x", arch.patch_proj4x_coef),
        ):
            self.add_module(
                name,
                KandinskyS2VVisualEmbeddings(
                    visual_dim=arch.in_visual_dim,
                    model_dim=arch.model_dim,
                    patch_size=tuple(p * c for p, c in zip(patch, coef, strict=True)),
                ),
            )
        # 0 = visual, 1 = reference frame, 2 = memory
        self.mask_embeddings = nn.Embedding(3, arch.model_dim)

        self.text_rope_embeddings = KandinskyS2VRoPE1D(
            head_dim, max_pos=arch.text_rope_max_pos
        )
        self.audio_rope_embeddings = KandinskyS2VRoPE1D(head_dim)
        self.visual_rope_embeddings = KandinskyS2VRoPE3D(arch.axes_dims)

    def _build_blocks(self, arch: KandinskyS2VArchConfig, head_dim: int) -> None:
        backends = self._supported_attention_backends
        self.text_transformer_blocks = nn.ModuleList(
            KandinskyS2VTransformerTextEncoderBlock(
                model_dim=arch.model_dim,
                time_dim=arch.time_dim,
                ff_dim=arch.ff_dim,
                head_dim=head_dim,
                supported_attention_backends=backends,
                prefix=add_prefix(f"text_transformer_blocks.{i}", self.prefix),
            )
            for i in range(arch.num_text_blocks)
        )
        self.audio_transformer_blocks = nn.ModuleList(
            KandinskyS2VTransformerAudioEncoderBlock(
                model_dim=arch.model_dim,
                ff_dim=arch.ff_dim,
                head_dim=head_dim,
                supported_attention_backends=backends,
                prefix=add_prefix(f"audio_transformer_blocks.{i}", self.prefix),
            )
            for i in range(arch.num_audio_blocks)
        )
        self.visual_transformer_blocks = nn.ModuleList(
            KandinskyS2VTransformerDecoderBlock(
                model_dim=arch.model_dim,
                time_dim=arch.time_dim,
                ff_dim=arch.ff_dim,
                head_dim=head_dim,
                supported_attention_backends=backends,
                enable_audio=i in arch.audio_inject_layers,
                prefix=add_prefix(f"visual_transformer_blocks.{i}", self.prefix),
            )
            for i in range(arch.num_visual_blocks)
        )

    def _keep_fp32_modules(self) -> None:
        # The loader casts each checkpoint tensor to the dtype of the parameter it
        # fills, so building these modules in fp32 keeps the stored fp32 values.
        for name, module in self.named_modules():
            if name.rsplit(".", 1)[-1] in _FP32_MODULE_NAMES:
                module.to(torch.float32)

    def post_load_weights(self) -> None:
        """Rebuild the RoPE and time-frequency tables a meta-device build left empty.

        Built on the CPU, as Diffusers builds them, and moved to the device on first use."""
        for module in self.modules():
            if isinstance(
                module,
                (KandinskyS2VTimeEmbeddings, KandinskyS2VRoPE1D, KandinskyS2VRoPE3D),
            ):
                tables = (
                    [module.freqs]
                    if isinstance(module, KandinskyS2VTimeEmbeddings)
                    else (
                        module.args if isinstance(module.args, list) else [module.args]
                    )
                )
                if any(t.is_meta for t in tables):
                    with torch.device("cpu"):
                        module.build_tables()

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        *,
        audio_hidden_states: torch.Tensor,
        reference_hidden_states: torch.Tensor,
        memory_hidden_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        pooled_projections: torch.Tensor,
        visual_rope_pos: list[torch.Tensor],
        reference_rope_pos: list[torch.Tensor],
        memory_rope_pos: tuple[
            list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]
        ],
        text_rope_pos: torch.Tensor,
        audio_rope_pos: torch.Tensor,
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
        **kwargs: Any,
    ) -> torch.Tensor:
        """Denoise one chunk. No batch axis anywhere.

        Args:
            hidden_states: noisy latent, ``(T, H, W, C)``.
            encoder_hidden_states: text embeddings, ``(S_text, in_text_dim)``.
            timestep: current timestep, ``(1,)``.
            audio_hidden_states: speech features, ``(S_audio, in_audio_dim)``.
            reference_hidden_states: reference frame latent, ``(1, H, W, C)``.
            memory_hidden_states: FramePack memory at 4x / 2x / 1x, each ``(T_i, H_i, W_i, C)``.
            pooled_projections: pooled CLIP text embedding, ``(1, in_text_dim2)``.

        Returns:
            the widened prediction, ``(T, H, W, out_visual_dim)``.
        """
        device = hidden_states.device
        time_embed, time_embed_full = self._embed_time(
            timestep=timestep, pooled_projections=pooled_projections
        )

        text_embed = self._encode_text(
            encoder_hidden_states=encoder_hidden_states,
            time_embed=time_embed,
            text_rope_pos=text_rope_pos,
        )
        audio_embed = self._encode_audio(
            audio_hidden_states=audio_hidden_states, audio_rope_pos=audio_rope_pos
        )

        (
            visual_embed_full,
            visual_rope_full,
            time_embed_idx_full,
            visual_shape,
            num_clean_tokens,
        ) = self._embed_visual_sequence(
            hidden_states=hidden_states,
            reference_hidden_states=reference_hidden_states,
            memory_hidden_states=memory_hidden_states,
            visual_rope_pos=visual_rope_pos,
            reference_rope_pos=reference_rope_pos,
            memory_rope_pos=memory_rope_pos,
            scale_factor=scale_factor,
        )
        num_visual_tokens = visual_shape.numel()

        visual_embed_full, shard = shard_seq(visual_embed_full, dim=0)
        visual_rope_full = shard_like(
            visual_rope_full, shard, dim=0, pad_mode="repeat_last"
        )
        time_embed_idx_full = shard_like(
            time_embed_idx_full, shard, dim=0, pad_mode="repeat_last"
        )
        attn_mask_meta = tail_attn_meta(shard, 1, device)
        audio_plan = self._audio_plan(
            shard=shard,
            num_clean_tokens=num_clean_tokens,
            visual_shape=visual_shape,
            num_audio_tokens=audio_embed.shape[0],
            device=device,
        )

        for block in self.visual_transformer_blocks:
            visual_embed_full = block(
                visual_embed=visual_embed_full,
                text_embed=text_embed,
                audio_embed=audio_embed,
                time_embed=time_embed_full,
                rope=visual_rope_full,
                time_embed_idx=time_embed_idx_full,
                audio_plan=audio_plan,
                attn_mask_meta=attn_mask_meta,
            )

        visual_embed_full = gather_seq(visual_embed_full, shard.orig_len, dim=0)
        visual_embed = visual_embed_full[-num_visual_tokens:].reshape(
            *visual_shape, self.model_dim
        )
        visual_time_embed_idx = torch.zeros(
            visual_shape[0], dtype=torch.int32, device=device
        )
        return self.out_layer(
            visual_embed=visual_embed,
            time_embed=time_embed,
            time_embed_idx=visual_time_embed_idx,
        )

    def _embed_time(
        self, timestep: torch.Tensor, pooled_projections: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The time embedding, and the per-token table: row 0 for memory and the
        reference (t = 0), row 1 for the noisy latent (t)."""
        pooled = self.pooled_text_embeddings(pooled_projections)
        time_embed = self.time_embeddings(timestep) + pooled
        time_embed_clean = self.time_embeddings(torch.zeros_like(timestep)) + pooled
        time_embed_full = torch.stack((time_embed_clean, time_embed), dim=1).flatten(
            0, 1
        )
        return time_embed, time_embed_full

    def _encode_text(
        self,
        encoder_hidden_states: torch.Tensor,
        time_embed: torch.Tensor,
        text_rope_pos: torch.Tensor,
    ) -> torch.Tensor:
        text_embed = self.text_embeddings(encoder_hidden_states)
        text_rope = self.text_rope_embeddings(text_rope_pos)
        time_embed_idx = torch.zeros(
            text_embed.shape[0], dtype=torch.int32, device=text_embed.device
        )
        for block in self.text_transformer_blocks:
            text_embed = block(
                x=text_embed,
                time_embed=time_embed,
                rope=text_rope,
                time_embed_idx=time_embed_idx,
            )
        return text_embed

    def _encode_audio(
        self, audio_hidden_states: torch.Tensor, audio_rope_pos: torch.Tensor
    ) -> torch.Tensor:
        audio_embed = self.audio_embeddings(audio_hidden_states)
        audio_rope = self.audio_rope_embeddings(audio_rope_pos)
        for block in self.audio_transformer_blocks:
            audio_embed = block(x=audio_embed, rope=audio_rope)
        return audio_embed

    def _embed_visual_sequence(
        self,
        hidden_states: torch.Tensor,
        reference_hidden_states: torch.Tensor,
        memory_hidden_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        visual_rope_pos: list[torch.Tensor],
        reference_rope_pos: list[torch.Tensor],
        memory_rope_pos: tuple[
            list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]
        ],
        scale_factor: tuple[float, float, float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Size, int]:
        """The packed ``[memory | ref | visual]`` tokens, their RoPE, the time
        modulation index of each (0 clean, 1 noisy), the noisy chunk's patch
        grid and the number of clean tokens."""
        visual_embed, visual_rope, visual_shape = self._embed_latent(
            embeddings=self.visual_embeddings,
            latent=hidden_states,
            rope_pos=visual_rope_pos,
            scale_factor=scale_factor,
        )
        ref_embed, ref_rope, _ = self._embed_latent(
            embeddings=self.visual_embeddings,
            latent=reference_hidden_states,
            rope_pos=reference_rope_pos,
            scale_factor=scale_factor,
        )
        memory_embed, memory_rope = self._embed_memory(
            memory_hidden_states=memory_hidden_states,
            memory_rope_pos=memory_rope_pos,
            scale_factor=scale_factor,
        )
        visual_embed = visual_embed + self.mask_embeddings.weight[0]
        ref_embed = ref_embed + self.mask_embeddings.weight[1]
        memory_embed = memory_embed + self.mask_embeddings.weight[2]

        num_clean_tokens = memory_embed.shape[0] + ref_embed.shape[0]
        time_embed_idx = torch.cat(
            [
                torch.zeros(
                    num_clean_tokens, dtype=torch.int32, device=visual_embed.device
                ),
                torch.ones(
                    visual_embed.shape[0], dtype=torch.int32, device=visual_embed.device
                ),
            ]
        )
        return (
            torch.cat([memory_embed, ref_embed, visual_embed], dim=0),
            torch.cat([memory_rope, ref_rope, visual_rope], dim=0),
            time_embed_idx,
            visual_shape,
            num_clean_tokens,
        )

    def _embed_latent(
        self,
        embeddings: KandinskyS2VVisualEmbeddings,
        latent: torch.Tensor,
        rope_pos: list[torch.Tensor],
        scale_factor: tuple[float, float, float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Size]:
        """Patch-embedded tokens and their RoPE, flattened, and the patch grid."""
        embed = embeddings(latent)
        grid = embed.shape[:-1]
        rope = self.visual_rope_embeddings(
            shape=grid, pos=rope_pos, scale_factor=scale_factor
        )
        return embed.flatten(0, 2), rope.flatten(0, 2), grid

    def _embed_memory(
        self,
        memory_hidden_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        memory_rope_pos: tuple[
            list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]
        ],
        scale_factor: tuple[float, float, float],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """FramePack memory at 4x / 2x / 1x, or only 1x without FramePack."""
        parts = list(
            zip(
                (
                    self.visual_embeddings_proj4x,
                    self.visual_embeddings_proj2x,
                    self.visual_embeddings_proj1x,
                ),
                memory_hidden_states,
                memory_rope_pos,
                strict=True,
            )
        )
        if not self.enable_framepack:
            parts = parts[-1:]
        embeds, ropes, _ = zip(
            *(
                self._embed_latent(
                    embeddings=embeddings,
                    latent=latent,
                    rope_pos=rope_pos,
                    scale_factor=scale_factor,
                )
                for embeddings, latent, rope_pos in parts
            )
        )
        return torch.cat(embeds, dim=0), torch.cat(ropes, dim=0)

    @staticmethod
    def _audio_plan(
        shard: SpShard,
        num_clean_tokens: int,
        visual_shape: torch.Size,
        num_audio_tokens: int,
        device: torch.device,
    ) -> _FrameAlignedPlan:
        duration, height, width = visual_shape
        audio_index, audio_mask = audio_group_index(
            num_audio_tokens=num_audio_tokens,
            duration=duration,
            device=device,
        )
        local_start = shard.sp_rank * shard.local_len
        return _FrameAlignedPlan(
            local_start=local_start,
            local_end=min(local_start + shard.local_len, shard.orig_len),
            num_clean_tokens=num_clean_tokens,
            duration=duration,
            tokens_per_frame=height * width,
            kv_index=audio_index,
            kv_mask=audio_mask,
        )


EntryClass = KandinskyS2VTransformer3DModel
