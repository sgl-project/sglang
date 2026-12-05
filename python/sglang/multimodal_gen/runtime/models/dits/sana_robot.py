# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0
"""SANA-Robot-AR inference transformer: a world action model that denoises the next chunk of video latents and
robot actions on a memory of the episode.

Reference implementation: https://github.com/NVlabs/Sana/tree/robot (``sana_robot/policy``). The backbone is the
one of SANA-Video 2.0 with Gated DeltaNet layers in place of the linear attention layers. An episode is streamed
chunk by chunk through per-layer caches (``runtime/vla/sana_robot_session.py``): the softmax layers read the sink
(the episode's first frame) and the last committed chunks, the Gated DeltaNet layers one recurrent state over every
committed chunk.
"""

import math
from typing import ClassVar, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from sglang.multimodal_gen.configs.models.dits.sana_robot import SanaRobotConfig
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

# Which robot rows a streaming window carries.
ROBOT_ROWS_NONE = "none"
ROBOT_ROWS_STATE = "state"
ROBOT_ROWS_ACTIONS = "actions"

# The 2x2 layout places every view centred on a tile of this many latents.
TILE_SHAPE_2X2 = (8, 16)
T_SHAPE_HEAD_COLUMN = 3


def softmax_layer_indices(depth: int, softmax_ratio: float) -> list[int]:
    """The layers that use softmax attention, spread evenly over the depth."""
    count = max(1, int(depth * softmax_ratio))
    step = depth / count
    return [int((index + 1) * step) - 1 for index in range(count)]


def latent_centre_offset(vae_stride: int) -> float:
    """The middle of the video frames one target latent covers, in latent frames after the first of them."""
    return (int(vae_stride) + 1) / (2 * int(vae_stride))


class RMSNorm(nn.Module):
    """RMS normalization over one dimension with a learnable scale, computed in float32."""

    def __init__(self, dim: int, eps: float = 1e-6, norm_dim: int = -1) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.norm_dim = norm_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = [1] * x.dim()
        shape[self.norm_dim] = -1
        values = x.float()
        normalized = values * torch.rsqrt(
            values.pow(2).mean(self.norm_dim, keepdim=True) + self.eps
        )
        return (self.weight.view(*shape) * normalized).type_as(x)


class DepthRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        half = self.frequency_embedding_size // 2
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, dtype=torch.float32, device=timestep.device)
            / half
        )
        angles = timestep[:, None].float() * frequencies[None]
        embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        return self.mlp(embedding.to(self.mlp[0].weight.dtype))


class TextProjection(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, hidden_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class CaptionEmbedder(nn.Module):
    def __init__(self, in_channels: int, hidden_size: int) -> None:
        super().__init__()
        self.y_proj = TextProjection(in_channels, hidden_size)

    def forward(self, caption: torch.Tensor) -> torch.Tensor:
        return self.y_proj(caption)


class FinalLayer(nn.Module):
    """LayerNorm modulated per token by the time embedding, then a projection."""

    def __init__(self, hidden_size: int, out_features: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_features)
        self.scale_shift_table = nn.Parameter(
            torch.randn(2, hidden_size) / hidden_size**0.5
        )

    def forward(
        self, hidden: torch.Tensor, time_embedding: torch.Tensor
    ) -> torch.Tensor:
        shift, scale = (
            self.scale_shift_table[None, None] + time_embedding.transpose(1, 2)
        ).unbind(2)
        return self.linear(modulate(self.norm_final(hidden), shift, scale))


class VideoPatchEmbed(nn.Module):
    def __init__(self, patch_size: tuple, in_channels: int, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv3d(
            in_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class MaskedProjector(nn.Module):
    """One token from a robot row [..., 80] and the mask of the slots the robot has."""

    def __init__(self, robot_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(2 * robot_dim, hidden_size)

    def forward(self, value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        value = value.masked_fill(~mask, 0)
        return self.proj(torch.cat((value, mask.to(value.dtype)), dim=-1))


class SwiGLU(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(in_features, hidden_features)
        self.up_proj = nn.Linear(in_features, hidden_features)
        self.down_proj = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class PhysicalTimeRotary:
    """Rotary phases over (time, y, x); latent frame j of a video at ``fps`` sits at time ``base_fps * j / fps``."""

    def __init__(
        self, head_dim: int, base_fps: float = 16.0, theta: float = 10000.0
    ) -> None:
        spatial_dim = 2 * (head_dim // 6)
        self.axis_dims = (head_dim - 2 * spatial_dim, spatial_dim, spatial_dim)
        self.base_fps = float(base_fps)
        self.theta = float(theta)

    def axis_phase(self, positions: torch.Tensor, axis: int) -> torch.Tensor:
        """Complex phases [..., dim / 2] of float64 positions [...] on one axis."""
        dim = self.axis_dims[axis]
        exponent = (
            torch.arange(0, dim, 2, device=positions.device, dtype=torch.float64) / dim
        )
        phase = positions.to(torch.float64)[..., None] * self.theta ** (-exponent)
        return torch.polar(torch.ones_like(phase), phase)

    def from_position_ids(self, position_ids: torch.Tensor) -> torch.Tensor:
        """Phases [B, 1, N, head_dim / 2] of (time, y, x) position ids [B, N, 3]."""
        phases = []
        for axis, dim in enumerate(self.axis_dims):
            exponent = (
                torch.arange(0, dim, 2, device=position_ids.device, dtype=torch.float64)
                / dim
            )
            phases.append(
                position_ids[..., axis : axis + 1].to(torch.float64)
                * self.theta ** (-exponent)
            )
        phase = torch.cat(phases, dim=-1)
        return torch.polar(torch.ones_like(phase), phase).unsqueeze(1)


def view_origins(
    view_shapes: Sequence[tuple[int, int]], view_slots: Sequence[int], layout: str
) -> list[tuple[float, float]]:
    """The (y, x) origin of every view: centred on its tile of a 2x2 grid, or the head view (slot 0) on the
    left and the other views stacked in one column to its right ("t_shape")."""
    if layout == "t_shape":
        slots = [int(slot) for slot in view_slots]
        head = slots.index(0)
        column = T_SHAPE_HEAD_COLUMN + view_shapes[head][1]
        origins = {head: (0, T_SHAPE_HEAD_COLUMN)}
        row = 0
        for _, view in sorted(
            (slot, view) for (view, slot) in enumerate(slots) if view != head
        ):
            origins[view] = (row, column)
            row += view_shapes[view][0]
        return [origins[view] for view in range(len(slots))]
    tile_height, tile_width = TILE_SHAPE_2X2
    origins = []
    for (height, width), slot in zip(view_shapes, view_slots):
        row, column = divmod(int(slot), 2)
        origins.append(
            (
                row * tile_height + (tile_height - height) / 2.0,
                column * tile_width + (tile_width - width) / 2.0,
            )
        )
    return origins


def strip_to_view_tokens(tokens: torch.Tensor, frames: int, shapes) -> torch.Tensor:
    """Frame-first tokens (every latent frame holds its views side by side) -> view-first tokens."""
    areas = [height * width for (height, width) in shapes]
    tokens = tokens.unflatten(1, (frames, sum(areas)))
    return torch.cat([view.flatten(1, 2) for view in tokens.split(areas, dim=2)], dim=1)


def view_to_strip_tokens(tokens: torch.Tensor, frames: int, shapes) -> torch.Tensor:
    areas = [height * width for (height, width) in shapes]
    views = [
        view.unflatten(1, (frames, area))
        for (view, area) in zip(tokens.split([frames * a for a in areas], dim=1), areas)
    ]
    return torch.cat(views, dim=2).flatten(1, 2)


def rotate_softmax(features: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
    """Rotate [B, N, heads, head_dim] features by complex phases [B, 1, N, head_dim / 2] in float64."""
    pairs = torch.view_as_complex(
        features.transpose(1, 2).to(torch.float64).unflatten(3, (-1, 2))
    )
    rotated = torch.view_as_real(pairs * phases).flatten(3, 4).transpose(1, 2)
    return rotated.type_as(features)


def rotate_linear(features: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
    """Rotate [B, heads, N, head_dim] features by complex phases [B, 1, N, head_dim / 2] in float32."""
    pairs = torch.view_as_complex(
        features.to(torch.float32).contiguous().unflatten(-1, (-1, 2))
    )
    rotated = pairs * phases.to(torch.complex64)
    return torch.view_as_real(rotated).flatten(-2).type_as(features)


class SoftmaxAttention(nn.Module):
    """Gated softmax attention of a streaming window over the keys the layer's memory holds.

    The memory (``kv_cache["kv"]``) stores the keys unrotated, in read order, and returns with every read the
    phases of all its keys; the window's own queries take the phases of the window's keys.
    """

    def __init__(self, hidden_size: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.dim = hidden_size // heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.q_norm = RMSNorm(hidden_size, eps=1e-5)
        self.k_norm = RMSNorm(hidden_size, eps=1e-5)
        self.output_gate = nn.Linear(hidden_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, kv_cache: dict, mode: str, **_) -> torch.Tensor:
        batch, tokens, channels = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, channels).unbind(2)
        q = self.q_norm(q).reshape(batch, tokens, self.heads, self.dim)
        k = self.k_norm(k).reshape(batch, tokens, self.heads, self.dim)
        v = v.reshape(batch, tokens, self.heads, self.dim)
        keys, values, phases = kv_cache["kv"].write(k, v, mode)
        q = rotate_softmax(q, phases.narrow(2, keys.shape[1] - tokens, tokens))
        keys = rotate_softmax(keys, phases)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2)
        ).transpose(1, 2)
        out = out.reshape(x.shape).to(v.dtype)
        return self.proj(out * torch.sigmoid(self.output_gate(x)))


class GatedDeltaNet(nn.Module):
    """Gated DeltaNet across chunks: every token of a chunk reads the recurrent state decayed by the chunk's
    gate together with the chunk's own keys; a committed chunk then writes the state by the delta rule.

    ``kv_cache["S"]`` holds the committed state. An observation window leaves the state it would write under
    ``kv_cache["observation"]``, which the denoising steps of its chunk read and the next commit drops.
    """

    def __init__(self, hidden_size: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.dim = hidden_size // heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.q_norm = RMSNorm(hidden_size, eps=1e-5)
        self.k_norm = RMSNorm(hidden_size, eps=1e-5)
        self.beta_proj = nn.Linear(hidden_size, heads)
        self.gate_proj = nn.Linear(hidden_size, heads)
        self.A_log = nn.Parameter(torch.zeros(heads))
        self.dt_bias = nn.Parameter(torch.zeros(heads))
        self.output_gate = nn.Linear(hidden_size, hidden_size)
        self.o_norm = RMSNorm(self.dim, eps=1e-5, norm_dim=-2)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self, x: torch.Tensor, kv_cache: dict, mode: str, rotary_emb: torch.Tensor
    ) -> torch.Tensor:
        batch, tokens, channels = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, channels).unbind(2)

        def heads_first(tensor):
            return tensor.reshape(batch, tokens, self.heads, self.dim).permute(
                0, 2, 1, 3
            )

        q = rotate_linear(heads_first(self.q_norm(q)), rotary_emb)
        k = rotate_linear(heads_first(self.k_norm(k)), rotary_emb)
        v = heads_first(v)
        beta = self.beta_proj(x).sigmoid().permute(0, 2, 1).contiguous()
        gate = self.gate_proj(x.mean(dim=1)).float()
        decay = (
            -self.A_log.float().exp() * F.softplus(gate + self.dt_bias.float())
        ).exp()
        compute = torch.float64 if q.dtype == torch.float64 else torch.float32
        state = kv_cache.get("S")
        if state is None:
            state = torch.zeros(
                batch, self.heads, self.dim, self.dim, dtype=compute, device=q.device
            )
        if mode == "denoise":
            out = _chunk_read(q, k, v, beta, decay, kv_cache["observation"])
        else:
            out = _chunk_read(q, k, v, beta, decay, state)
            if mode == "observation":
                kv_cache["observation"] = _observation_write(k, v, beta, decay, state)
            else:
                kv_cache["S"] = _chunk_write(k, v, beta, decay, state)
                kv_cache.pop("observation", None)
        out = self.o_norm(out.to(v.dtype).permute(0, 1, 3, 2))
        out = out.permute(0, 3, 1, 2).reshape(batch, tokens, channels)
        out = out * torch.sigmoid(self.output_gate(x))
        return self.proj(out.to(self.proj.weight.dtype))


def _chunk_read(q, k, v, beta, decay, state):
    """Output [B, heads, N, head_dim] of a chunk that reads ``state`` scaled by ``decay`` [B, heads] together
    with its own tokens; keys are scaled by 1 / sqrt(head_dim * tokens)."""
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q, k, v, beta, decay = (t.to(dtype) for t in (q, k, v, beta, decay))
    key_scale = torch.full(
        (), q.shape[-1] * q.shape[2], dtype=dtype, device=q.device
    ).rsqrt()
    own = torch.einsum("bhld,bhl,bhlv->bhdv", k * key_scale, beta, v)
    return torch.einsum(
        "bhld,bhdv->bhlv", q, state.to(dtype) * decay[..., None, None] + own
    ).to(dtype)


def _chunk_write(k, v, beta, decay, state):
    """State after a chunk writes its tokens by the delta rule, ``S' = g S + K^T diag(beta) (V - K g S)``."""
    dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
    k, v, beta, decay = (t.to(dtype) for t in (k, v, beta, decay))
    key_scale = torch.full(
        (), k.shape[-1] * k.shape[2], dtype=dtype, device=k.device
    ).rsqrt()
    k = k * key_scale
    decayed = state.to(dtype) * decay[..., None, None]
    correction = (v - torch.einsum("bhld,bhdv->bhlv", k, decayed)) * beta[..., None]
    return decayed + torch.einsum("bhld,bhlv->bhdv", k, correction)


def _observation_write(k, v, beta, decay, state):
    """``_chunk_write`` of a chunk's observation into the committed ``state``, as the reference computes it."""
    dtype = torch.float64 if k.dtype == torch.float64 else torch.float32
    key_scale = float(k.shape[-1] * k.shape[2]) ** (-0.5)
    k = k.to(dtype) * key_scale
    decayed = state.to(dtype) * decay.to(dtype)[..., None, None]
    correction = (v.to(dtype) - torch.einsum("bhld,bhdv->bhlv", k, decayed)) * beta.to(
        dtype
    )[..., None]
    return decayed + torch.einsum("bhld,bhlv->bhdv", k, correction)


class TextCrossAttention(nn.Module):
    """Text cross-attention: the tokens of every view read the prompt of their view, the robot rows the
    prompt of the robot (``spans`` pairs every token span with its text rows)."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_linear = nn.Linear(hidden_size, hidden_size)
        self.kv_linear = nn.Linear(hidden_size, hidden_size * 2)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.q_norm = RMSNorm(hidden_size, eps=1e-6)
        self.k_norm = RMSNorm(hidden_size, eps=1e-6)

    def forward(
        self, x: torch.Tensor, text: torch.Tensor, spans: Sequence[tuple[int, int]]
    ) -> torch.Tensor:
        batch, tokens, channels = x.shape
        heads, dim = self.num_heads, self.head_dim
        k, v = self.kv_linear(text).view(1, -1, 2, channels).unbind(2)
        q = self.q_norm(self.q_linear(x)).reshape(-1, heads, dim)
        k = self.k_norm(k).reshape(-1, heads, dim).to(q.dtype)
        v = v.reshape(-1, heads, dim).to(q.dtype)
        query_offset, text_offset, outputs = 0, 0, []
        for query_length, text_length in spans:
            out = F.scaled_dot_product_attention(
                q[query_offset : query_offset + query_length].transpose(0, 1)[None],
                k[text_offset : text_offset + text_length].transpose(0, 1)[None],
                v[text_offset : text_offset + text_length].transpose(0, 1)[None],
            )
            outputs.append(out[0].transpose(0, 1))
            query_offset += query_length
            text_offset += text_length
        return self.proj(torch.cat(outputs, dim=0).reshape(batch, tokens, channels))


class SanaRobotBlock(nn.Module):
    """Self-attention (softmax or Gated DeltaNet) plus text cross-attention, then the MLP; every token carries
    its own AdaLN modulation."""

    def __init__(
        self, hidden_size: int, attention: nn.Module, heads: int, mlp_ratio: float
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = attention
        self.cross_attn = TextCrossAttention(hidden_size, heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = SwiGLU(hidden_size, int(hidden_size * mlp_ratio))
        self.scale_shift_table = nn.Parameter(
            torch.randn(6, hidden_size) / hidden_size**0.5
        )

    def _terms(self, modulation: torch.Tensor, hidden: torch.Tensor, first: int):
        batch, tokens, channels = hidden.shape
        terms = (
            self.scale_shift_table[None, None]
            + modulation.reshape(batch, tokens, 6, channels)
        ).unbind(2)
        return terms[first : first + 3]

    def attention_sublayer(
        self, hidden, text, spans, modulation, **attention_arguments
    ):
        shift, scale, gate = self._terms(modulation, hidden, 0)
        delta = gate * self.attn(
            modulate(self.norm1(hidden), shift, scale), **attention_arguments
        )
        return delta + self.cross_attn(hidden + delta, text, spans)

    def mlp_sublayer(self, hidden, modulation):
        shift, scale, gate = self._terms(modulation, hidden, 3)
        return gate * self.mlp(modulate(self.norm2(hidden), shift, scale))


class BlockAttnRes(nn.Module):
    """Attention residuals over blocks of layers: the input of every sublayer is a per-token softmax mix of the
    embedding, the finished blocks and the running sum of the current block."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.attn_proj = nn.Linear(hidden_size, 1, bias=False)
        self.mlp_proj = nn.Linear(hidden_size, 1, bias=False)
        self.final_proj = nn.Linear(hidden_size, 1, bias=False)
        self.key_norm = DepthRMSNorm(eps=1e-6)

    def attend(
        self, projection: nn.Linear, sources: list, partial=None
    ) -> torch.Tensor:
        sources = sources + [partial] if partial is not None else sources
        if len(sources) == 1:
            return sources[0]
        values = torch.stack(sources, dim=0)
        logits = torch.einsum(
            "d,nbtd->nbt", projection.weight.squeeze(), self.key_norm(values)
        )
        return torch.einsum("nbt,nbtd->btd", F.softmax(logits, dim=0), values)


class SanaRobotTransformer(BaseDiT):
    """SANA-Robot-AR. Parameter names equal the keys of the released checkpoints."""

    _fsdp_shard_conditions: ClassVar[list] = []
    _compile_conditions: ClassVar[list] = []
    _supported_attention_backends: ClassVar[set] = {AttentionBackendEnum.TORCH_SDPA}
    param_names_mapping: ClassVar[dict] = {}
    reverse_param_names_mapping: ClassVar[dict] = {}
    lora_param_names_mapping: ClassVar[dict] = {}

    def __init__(self, config: SanaRobotConfig, hf_config=None, **kwargs) -> None:
        super().__init__(config, hf_config=hf_config or {}, **kwargs)
        c = self.config
        hidden = c.hidden_size
        self.hidden_size = hidden
        self.num_attention_heads = c.cross_attention_heads
        self.num_channels_latents = c.in_channels
        self.out_channels = c.in_channels
        self.patch_size = tuple(c.patch_size)
        self.vae_temporal_stride = int(c.vae_temporal_stride)
        self.spatial_layout = c.spatial_layout
        self.attn_res_block_size = c.attn_res_block_size
        self.actions_per_chunk = int(c.actions_per_chunk)
        self.sliding_window_chunks = int(c.sliding_window_chunks)
        self.softmax_layer_indices = softmax_layer_indices(c.depth, c.softmax_ratio)
        self.t_embedder = TimestepEmbedder(hidden)
        self.t_block = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden))
        self.y_embedder = CaptionEmbedder(c.caption_channels, hidden)
        self.attention_y_norm = RMSNorm(hidden, eps=1e-5)
        self.x_embedder = VideoPatchEmbed(self.patch_size, c.in_channels, hidden)
        blocks = []
        for index in range(c.depth):
            if index in self.softmax_layer_indices:
                attention = SoftmaxAttention(hidden, hidden // c.softmax_head_dim)
            else:
                attention = GatedDeltaNet(hidden, hidden // c.linear_head_dim)
            blocks.append(
                SanaRobotBlock(hidden, attention, c.cross_attention_heads, c.mlp_ratio)
            )
        self.blocks = nn.ModuleList(blocks)
        self.final_layer = FinalLayer(
            hidden, math.prod(self.patch_size) * c.in_channels
        )
        self.attn_res = BlockAttnRes(hidden)
        self.rope_linear = PhysicalTimeRotary(c.linear_head_dim)
        self.rope_softmax = PhysicalTimeRotary(c.softmax_head_dim)
        self.state_embed = MaskedProjector(c.robot_dim, hidden)
        self.action_embed = MaskedProjector(c.robot_dim, hidden)
        self.action_head = FinalLayer(hidden, c.robot_dim)
        self._rope_table_cache: dict = {}

    @property
    def dtype(self) -> torch.dtype:
        return self.x_embedder.proj.weight.dtype

    def chunk_frames(self, video_frame_stride: int) -> int:
        """Target latent frames of one chunk."""
        return self.actions_per_chunk // (
            self.vae_temporal_stride * int(video_frame_stride)
        )

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "SANA-Robot-AR runs through forward_window; see runtime/vla/sana_robot_session.py"
        )

    @torch.no_grad()
    def forward_window(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        text: Sequence[torch.Tensor],
        caches: list[dict],
        mode: str,
        geometry: "WindowGeometry",
        chunk: int,
        robot: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run one streaming window of chunk ``chunk`` against the per-layer caches.

        Args:
            latents: The window's latent frames [1, C, f, 1, sum(h_v * w_v)], every view side by side.
            timestep: Video timestep [1, 1, f].
            text: The embedded real text tokens of every prompt group, [L_g, hidden] each (``embed_text``): one
                group per view, then the robot's.
            caches: One dict per layer: a softmax layer's memory under ``"kv"``, a Gated DeltaNet layer's states.
            mode: ``"sink"`` or ``"commit"`` writes the latents into the memory; ``"observation"`` reads the
                chunk's observation latent and state next to the memory; ``"denoise"`` runs a denoising step of
                the chunk's targets and actions.
            geometry: The views and the clock (``WindowGeometry``).
            chunk: The index of the chunk in the episode.
            robot: For ``"observation"`` the normalized ``state`` [1, 80] and ``state_mask``; for ``"denoise"``
                the noisy ``action`` [1, A, 80], ``action_mask`` and ``action_timestep`` [1, A].

        Returns:
            ``video`` (the video flow, as ``latents``) and for ``"denoise"`` ``action`` [1, A, 80].
        """
        shapes = geometry.view_shapes
        frames = latents.shape[2]
        rows = {
            "sink": ROBOT_ROWS_NONE,
            "commit": ROBOT_ROWS_NONE,
            "observation": ROBOT_ROWS_STATE,
            "denoise": ROBOT_ROWS_ACTIONS,
        }[mode]
        chunk_actions = self.actions_per_chunk
        chunk_frames = self.chunk_frames(geometry.video_frame_stride)
        if mode in ("commit", "denoise"):
            frame_offset = chunk * chunk_frames + latent_centre_offset(
                self.vae_temporal_stride
            )
        else:
            frame_offset = chunk * chunk_frames

        video = strip_to_view_tokens(
            self.x_embedder(latents.to(self.dtype)), frames, shapes
        )
        video_tokens = video.shape[1]
        timesteps = [
            strip_to_view_tokens(
                timestep.long()
                .float()
                .reshape(1, frames, 1)
                .expand(1, frames, video_tokens // frames)
                .reshape(1, video_tokens, 1),
                frames,
                shapes,
            )[..., 0]
        ]
        hidden = video
        robot_steps = None
        if rows == ROBOT_ROWS_STATE:
            state = self.state_embed(
                robot["state"].to(self.dtype), robot["state_mask"]
            ).unsqueeze(1)
            hidden = torch.cat((video, state), dim=1)
            timesteps.append(timesteps[0].new_zeros(1, 1))
            robot_steps = torch.zeros(1, dtype=torch.long, device=latents.device)
        elif rows == ROBOT_ROWS_ACTIONS:
            actions = self.action_embed(
                robot["action"].to(self.dtype), robot["action_mask"]
            )
            hidden = torch.cat((video, actions), dim=1)
            timesteps.append(robot["action_timestep"].long().float().reshape(1, -1))
            robot_steps = 1 + torch.arange(
                actions.shape[1], dtype=torch.long, device=latents.device
            )
        token_timestep = torch.cat(timesteps, dim=1).unsqueeze(1)
        time_embedding = self.t_embedder(token_timestep.flatten()).unflatten(
            0, token_timestep.shape
        )
        modulation = self.t_block(time_embedding)

        frame_positions = frame_offset + torch.arange(
            frames, dtype=torch.float64, device=latents.device
        )
        if robot_steps is not None:
            robot_steps = chunk * chunk_actions + robot_steps
        rope_linear = self._rope_linear(geometry, frames, frame_positions, robot_steps)
        tables = self.rope_tables(
            geometry, caches_clock(caches, self.softmax_layer_indices)
        )
        for layer in self.softmax_layer_indices:
            caches[layer]["kv"].rope_tables = tables

        groups = list(text[: len(shapes)])
        spans = [
            (frames * h * w, int(group.shape[0]))
            for ((h, w), group) in zip(shapes, groups)
        ]
        if hidden.shape[1] > video_tokens:
            groups.append(text[-1])
            spans.append((hidden.shape[1] - video_tokens, int(text[-1].shape[0])))
        packed_text = torch.cat(groups, dim=0)[None]
        hidden = self._run_layers(
            hidden, packed_text, spans, modulation, rope_linear, caches, mode
        )

        video_hidden = self.final_layer(
            hidden[:, :video_tokens], time_embedding[:, :, :video_tokens]
        )
        flow = view_to_strip_tokens(video_hidden, frames, shapes)
        result = {
            "video": flow.transpose(1, 2).reshape(
                1, self.out_channels, frames, 1, video_tokens // frames
            )
        }
        if rows == ROBOT_ROWS_ACTIONS:
            action = self.action_head(
                hidden[:, video_tokens:], time_embedding[:, :, video_tokens:]
            )
            result["action"] = action.masked_fill(~robot["action_mask"], 0)
        return result

    @torch.no_grad()
    def embed_text(
        self, embeddings: torch.Tensor, mask: torch.Tensor
    ) -> list[torch.Tensor]:
        """The projected real text tokens [L_g, hidden] of every prompt group, from the text encoder's
        embeddings [1, G, L, C_text] and token mask [1, G, L]."""
        groups, length = embeddings.shape[1], embeddings.shape[2]
        text = self.y_embedder(
            embeddings.to(self.dtype).reshape(groups, 1, length, -1)
        ).reshape(1, groups, length, self.hidden_size)
        text = self.attention_y_norm(text)
        real = mask.to(torch.bool)
        return [text[0, group][real[0, group]] for group in range(groups)]

    def _run_layers(self, hidden, text, spans, modulation, rope_linear, caches, mode):
        attn_res = self.attn_res
        depth = len(self.blocks)
        sources = [hidden]
        for first in range(0, depth, self.attn_res_block_size):
            partial = None
            for layer in range(first, min(first + self.attn_res_block_size, depth)):
                block = self.blocks[layer]
                attention_input = attn_res.attend(attn_res.attn_proj, sources, partial)
                delta = block.attention_sublayer(
                    attention_input,
                    text,
                    spans,
                    modulation,
                    kv_cache=caches[layer],
                    mode=mode,
                    rotary_emb=rope_linear,
                )
                partial = delta if partial is None else partial + delta
                mlp_input = attn_res.attend(attn_res.mlp_proj, sources, partial)
                partial = partial + block.mlp_sublayer(mlp_input, modulation)
            sources.append(partial)
        return attn_res.attend(attn_res.final_proj, sources)

    def _video_position_ids(
        self, geometry, frames: int, fps: torch.Tensor
    ) -> torch.Tensor:
        """(time, y, x) position ids [1, N, 3] of the video tokens of every view in turn."""
        rope = self.rope_softmax
        device = fps.device
        time = (
            rope.base_fps
            * torch.arange(frames, device=device, dtype=torch.float64)[None]
            / fps[:, None]
        )
        shapes = geometry.view_shapes
        if len(shapes) == 1:
            origins = [(0.0, 0.0)]
        else:
            origins = view_origins(shapes, geometry.view_slots, self.spatial_layout)
        ids = []
        for (height, width), (y0, x0) in zip(shapes, origins):
            view_time = time[:, :, None, None].expand(-1, -1, height, width)
            view_y = (torch.arange(height, device=device, dtype=torch.float64) + y0)[
                None, None, :, None
            ].expand_as(view_time)
            view_x = (torch.arange(width, device=device, dtype=torch.float64) + x0)[
                None, None, None, :
            ].expand_as(view_time)
            ids.append(
                torch.stack((view_time, view_y, view_x), dim=-1).reshape(
                    1, frames * height * width, 3
                )
            )
        return torch.cat(ids, dim=1)

    def _rope_linear(self, geometry, frames, frame_positions, robot_steps):
        """Phases [1, 1, N, linear_head_dim / 2] of every token of a window on the episode clock."""
        rope = self.rope_linear
        fps = geometry.fps_tensor(frame_positions.device)
        video_fps = fps / geometry.video_frame_stride
        ids = self._video_position_ids(geometry, frames, video_fps).clone()
        token_frame = torch.cat(
            [
                torch.arange(frames, device=fps.device).repeat_interleave(h * w)
                for (h, w) in geometry.view_shapes
            ]
        )
        ids[..., 0] = (
            rope.base_fps * frame_positions[token_frame][None] / video_fps[:, None]
        )
        phases = rope.from_position_ids(ids)
        if robot_steps is None:
            return phases
        robot_time = (
            rope.base_fps
            * robot_steps.to(torch.float64)[None]
            / (self.vae_temporal_stride * fps[:, None])
        )
        robot_ids = torch.stack(
            (robot_time, torch.zeros_like(robot_time), torch.zeros_like(robot_time)),
            dim=-1,
        )
        return torch.cat(
            (phases, rope.from_position_ids(robot_ids).to(phases.dtype)), dim=2
        )

    def rope_tables(self, geometry, clock_chunks: int) -> dict:
        """Separable phase tables of the softmax layers (time, spatial, robot) covering ``clock_chunks`` chunks."""
        rope = self.rope_softmax
        chunk_actions = self.actions_per_chunk
        chunk_frames = self.chunk_frames(geometry.video_frame_stride)
        key = (geometry.key, chunk_frames)
        cached = self._rope_table_cache.get(key)
        if cached is not None and cached[0] >= clock_chunks:
            return cached[1]
        device = self.x_embedder.proj.weight.device
        fps = geometry.fps_tensor(device)
        video_fps = fps / geometry.video_frame_stride
        frames = 1 + chunk_frames * (clock_chunks + 1) + 1
        steps = chunk_actions * (clock_chunks + 1) + 1 + chunk_actions // chunk_frames
        units = 2 * self.vae_temporal_stride
        frame_time = (
            torch.arange(frames * units, dtype=torch.float64, device=device) / units
        )
        video_time = (rope.base_fps * frame_time[None] / video_fps[:, None])[0]
        step = torch.arange(steps, dtype=torch.float64, device=device)
        robot_time = (
            rope.base_fps * step[None] / (self.vae_temporal_stride * fps[:, None])
        )[0]
        spatial_ids = self._video_position_ids(geometry, 1, video_fps)[0]
        spatial = torch.cat(
            [
                rope.axis_phase(spatial_ids[:, 1], 1),
                rope.axis_phase(spatial_ids[:, 2], 2),
            ],
            dim=-1,
        )
        robot = torch.cat(
            [
                rope.axis_phase(robot_time, 0),
                torch.ones_like(spatial[:1]).expand(steps, -1),
            ],
            dim=-1,
        )
        tables = {
            "time": rope.axis_phase(video_time, 0),
            "spatial": spatial,
            "robot": robot,
        }
        self._rope_table_cache[key] = (clock_chunks, tables)
        return tables


class WindowGeometry:
    """The cameras and the clock of an episode: latent (h, w) and slot of every view, the control frequency
    and the control steps between two video frames."""

    def __init__(
        self, view_shapes, view_slots, fps: float, video_frame_stride: int
    ) -> None:
        self.view_shapes = tuple((int(h), int(w)) for (h, w) in view_shapes)
        self.view_slots = tuple(int(slot) for slot in view_slots)
        self.fps = float(fps)
        self.video_frame_stride = int(video_frame_stride)
        self.key = (
            self.view_shapes,
            self.view_slots,
            self.fps,
            self.video_frame_stride,
        )
        self._fps = {}

    @property
    def view_areas(self) -> tuple[int, ...]:
        return tuple(h * w for (h, w) in self.view_shapes)

    def fps_tensor(self, device) -> torch.Tensor:
        device = torch.device(device)
        if device not in self._fps:
            self._fps[device] = torch.tensor(
                [self.fps], dtype=torch.float64, device=device
            )
        return self._fps[device]


def caches_clock(caches: list[dict], softmax_layers: Sequence[int]) -> int:
    return caches[softmax_layers[0]]["kv"].clock_chunks


EntryClass = SanaRobotTransformer
