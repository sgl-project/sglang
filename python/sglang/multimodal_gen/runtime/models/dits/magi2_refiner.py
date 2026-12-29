# SPDX-License-Identifier: Apache-2.0
"""MAGI-2's 30-layer refiner DiT: one residual stream, dense GQA attention with
output gating, dense swiglu7 MLP, and block-window local attention in every layer.
"""

from __future__ import annotations

import functools
import math

import msgspec
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, create_mask, flex_attention

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    magi2_qk_norm_rope,
    magi2_residual_rmsnorm,
    magi2_swiglu7,
)
from sglang.multimodal_gen.configs.models.dits.magi2 import (
    Magi2RefinerArchConfig,
    Magi2RefinerConfig,
)
from sglang.multimodal_gen.configs.models.fsdp import is_block
from sglang.multimodal_gen.runtime.layers.lora.magi2_modality import (
    validate_magi2_non_expert_lora_layers,
)
from sglang.multimodal_gen.runtime.managers.forward_context import request_allows
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    Magi2ModalityLinear,
    Magi2ModalityRMSNorm,
    Magi2PostAdapter,
    Magi2PreAdapter,
    Magi2SegmentLayout,
    apply_partial_rope,
    gather_packed_rows,
    pad_rows_to_multiple,
    shard_packed_rows,
    swiglu7_interleaved,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_triton_ops import (
    fused_attn_head_gate,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

# magi2_refiner_condition_input is "none", so no reference-image kwargs exist.
MAGI2_REFINER_FORWARD_KWARGS = frozenset(
    {"video_latents", "audio_latents", "text_embeds", "layout", "coords", "timestep"}
)


def _use_eager_bf16_cuda(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
    )


def _add_and_norm(
    x: torch.Tensor,
    delta: torch.Tensor,
    norm: Magi2ModalityRMSNorm,
    modality_ids: torch.Tensor,
    *,
    use_fused: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_fused:
        return magi2_residual_rmsnorm(
            x,
            delta,
            norm.weight,
            modality_ids if norm.num_modality > 1 else None,
            norm.eps,
        )
    residual = x + delta
    return residual, norm(residual, modality_ids)


class Magi2RefinerDiT(CachableDiT, LayerwiseOffloadableModuleMixin):
    """MAGI-2's refiner denoiser."""

    _fsdp_shard_conditions = [is_block]
    _compile_conditions = [is_block]
    param_names_mapping: dict = {r"^block\.layers\.": r"blocks."}
    layer_names = ["blocks"]
    _fsdp_mixed_dtype_params = True
    # flex_attention drives the grid mask; this only picks the dense fallback.
    _supported_attention_backends = {AttentionBackendEnum.FA}

    def __init__(
        self,
        config: Magi2RefinerConfig,
        hf_config: dict | None = None,
        *,
        attention: nn.Module,
        **kwargs,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config or {}, **kwargs)
        arch: Magi2RefinerArchConfig = self.config

        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.num_channels_latents
        self._can_use_fused_residual_rmsnorm = (
            current_arch().is_sm_at_least(8)
            and arch.hidden_size == 4096
            and arch.num_modality in (1, 3)
        )

        self.pre_adapter = Magi2PreAdapter(arch)
        self.blocks = nn.ModuleList(
            Magi2RefinerBlock(arch, layer_idx=i, attention=attention)
            for i in range(arch.num_layers)
        )
        self.post_adapter = Magi2PostAdapter(arch)

        self.__post_init__()

    def validate_lora_layers(self, layer_names: list[str]) -> None:
        validate_magi2_non_expert_lora_layers(layer_names)
        super().validate_lora_layers(layer_names)

    def refresh_weight_derived_caches(self, *, weights_path: str | None) -> None:
        """The rope projection is memoized per coords tensor."""
        self.pre_adapter.rope.clear_cache()

    def forward(self, **kwargs) -> tuple[torch.Tensor, torch.Tensor | None]:
        unexpected = set(kwargs) - MAGI2_REFINER_FORWARD_KWARGS
        if unexpected:
            raise TypeError(f"unexpected forward kwargs: {sorted(unexpected)}")

        layout: Magi2SegmentLayout = kwargs["layout"]
        rows, rope = self.pre_adapter(
            video=kwargs["video_latents"],
            audio=kwargs["audio_latents"],
            text=kwargs["text_embeds"],
            layout=layout,
            coords=kwargs["coords"],
            timestep=kwargs["timestep"],
        )

        # KNOWN DEVIATION: the reference keeps this residual fp32 for all 30 layers;
        # bf16 here trades accumulation error for footprint.
        rows = rows.to(self.blocks[0].attention.linear_qkv.weight.dtype)

        num_tail = layout.total_tokens - layout.video_index.numel()

        # Block-scan order is required by the mask, raster again after
        # (refiner_data_proxy.py:889-891, :921).
        order, restore = cached_block_scan_order(
            grid=Magi2BlockGrid.from_arch_config(
                arch_config=self.config,
                latent_thw=layout.video_latent_thw,
                num_tail_tokens=num_tail,
            ),
            device=rows.device,
        )
        rows = rows.index_select(0, order)
        rope = rope.index_select(0, order)
        modality_ids = layout.modality_ids.index_select(0, order)

        # Rounded to SEQ_BUCKET because the mask compiles per length and keeps every
        # graph, so varying prompt lengths would recompile and leak memory per clip.
        (rows, rope, modality_ids), num_bucket_pad = pad_rows_to_multiple(
            rows, rope, modality_ids, multiple=SEQ_BUCKET
        )

        (rows, rope, modality_ids), plan = shard_packed_rows(rows, rope, modality_ids)
        local_layout = msgspec.structs.replace(layout, modality_ids=modality_ids)

        # Pad rows are declared separately from the tail: pad must not be attendable,
        # since the tail is globally visible and pad repeats a real row.
        grid = Magi2BlockGrid.from_arch_config(
            arch_config=self.config,
            latent_thw=layout.video_latent_thw,
            num_tail_tokens=num_tail,
            num_pad_tokens=num_bucket_pad + plan.num_pad,
        )

        if (
            self._can_use_fused_residual_rmsnorm
            and _use_eager_bf16_cuda(rows)
            and rows.shape[0] >= 16
            and self.blocks[0]._compiled_call_impl is None
        ):
            # Defer the MLP residual to the next block, where its pre-norm weights
            # are available after that block's layerwise offload hook.
            delta = None
            for block in self.blocks:
                rows, delta = block(
                    rows,
                    rope=rope,
                    layout=local_layout,
                    grid=grid,
                    residual_delta=delta,
                    defer_mlp_residual=True,
                )
            rows = rows + delta
        else:
            for block in self.blocks:
                rows = block(rows, rope=rope, layout=local_layout, grid=grid)

        projected = gather_packed_rows(self.post_adapter.project(rows), plan=plan)
        return self.post_adapter(
            projected.narrow(0, 0, restore.numel()).index_select(0, restore),
            layout=layout,
        )


class Magi2RefinerAttention(nn.Module):
    """Grouped-query attention with per-head output gating."""

    def __init__(
        self,
        config: Magi2RefinerArchConfig,
        *,
        num_modality: int,
        attention: nn.Module,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_query_groups
        self._can_use_fused_qk_norm_rope = (
            current_arch().is_sm_at_least(8)
            and self.num_heads == 32
            and self.num_kv_heads == 8
            and self.head_dim == 128
            and config.rotary_dim == 96
            and num_modality in (1, 3)
        )
        qkv_out = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim

        self.pre_norm = Magi2ModalityRMSNorm(hidden, num_modality=num_modality)
        self.linear_qkv = Magi2ModalityLinear(
            hidden, qkv_out, num_modality=num_modality
        )
        self.q_norm = Magi2ModalityRMSNorm(self.head_dim, num_modality=num_modality)
        self.k_norm = Magi2ModalityRMSNorm(self.head_dim, num_modality=num_modality)
        self.linear_g = Magi2ModalityLinear(
            hidden, self.num_heads, num_modality=num_modality
        )
        self.linear_proj = Magi2ModalityLinear(
            self.num_heads * self.head_dim, hidden, num_modality=num_modality
        )
        self.attention = attention

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope: torch.Tensor,
        layout: Magi2SegmentLayout,
        grid: Magi2BlockGrid,
        normalized: torch.Tensor | None = None,
    ) -> torch.Tensor:
        modality_ids = layout.modality_ids
        normed = self.pre_norm(x, modality_ids) if normalized is None else normalized
        qkv = self.linear_qkv(normed, modality_ids)
        gate = self.linear_g(normed, modality_ids)

        tokens = qkv.shape[0]
        q_width = self.num_heads * self.head_dim
        kv_width = self.num_kv_heads * self.head_dim

        # KNOWN DEVIATION: the reference carries q and k in fp32 from the norm through
        # the rotary. The norms still reduce in fp32 internally.
        if (
            self._can_use_fused_qk_norm_rope
            and _use_eager_bf16_cuda(qkv)
            and tokens >= 16
        ):
            q, k = magi2_qk_norm_rope(
                qkv,
                rope,
                self.q_norm.weight,
                self.k_norm.weight,
                modality_ids if self.q_norm.num_modality > 1 else None,
                self.q_norm.eps,
                self.k_norm.eps,
            )
            v = qkv.narrow(-1, q_width + kv_width, kv_width).view(
                tokens, self.num_kv_heads, self.head_dim
            )
        else:
            q, k, v = qkv.split([q_width, kv_width, kv_width], dim=-1)
            q = q.view(tokens, self.num_heads, self.head_dim)
            k = k.view(tokens, self.num_kv_heads, self.head_dim)
            v = v.view(tokens, self.num_kv_heads, self.head_dim)
            q = self.q_norm(q, modality_ids)
            k = self.k_norm(k, modality_ids)
            sin, cos = rope.tensor_split(2, -1)
            q = apply_partial_rope(q, cos, sin)
            k = apply_partial_rope(k, cos, sin)

        out = self.attention(q, k, v, grid=grid)
        gated = fused_attn_head_gate(out, gate) if request_allows("lossless") else None
        out = gated if gated is not None else out * torch.sigmoid(gate).unsqueeze(-1)
        return self.linear_proj(out.reshape(tokens, q_width), modality_ids)


class Magi2RefinerMLP(nn.Module):
    """Dense per-modality swiglu7 MLP."""

    def __init__(self, config: Magi2RefinerArchConfig, *, num_modality: int) -> None:
        super().__init__()
        hidden = config.hidden_size
        inter = config.ffn_hidden_size
        self._can_use_fused_swiglu7 = current_arch().is_sm_at_least(8)
        self.pre_norm = Magi2ModalityRMSNorm(hidden, num_modality=num_modality)
        self.up_gate_proj = Magi2ModalityLinear(
            hidden, 2 * inter, num_modality=num_modality
        )
        self.down_proj = Magi2ModalityLinear(inter, hidden, num_modality=num_modality)

    def forward(
        self,
        x: torch.Tensor,
        *,
        modality_ids: torch.Tensor,
        normalized: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.pre_norm(x, modality_ids) if normalized is None else normalized
        up_gate = self.up_gate_proj(h, modality_ids)
        if self._can_use_fused_swiglu7 and _use_eager_bf16_cuda(up_gate):
            h = magi2_swiglu7(up_gate)
        else:
            h = swiglu7_interleaved(up_gate)
        del up_gate
        return self.down_proj(h, modality_ids)


class Magi2RefinerBlock(nn.Module):
    """Pre-norm attention then MLP, both residual."""

    def __init__(
        self,
        config: Magi2RefinerArchConfig,
        *,
        layer_idx: int,
        attention: nn.Module,
    ) -> None:
        super().__init__()
        num_modality = config.num_modality if layer_idx in config.mm_layers else 1
        self._can_use_fused_residual_rmsnorm = (
            current_arch().is_sm_at_least(8)
            and config.hidden_size == 4096
            and num_modality in (1, 3)
        )
        self.attention = Magi2RefinerAttention(
            config, num_modality=num_modality, attention=attention
        )
        self.mlp = Magi2RefinerMLP(config, num_modality=num_modality)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope: torch.Tensor,
        layout: Magi2SegmentLayout,
        grid: Magi2BlockGrid,
        residual_delta: torch.Tensor | None = None,
        defer_mlp_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # ATen switches to a multi-warp reduction below 16 rows, changing FP32 rounding.
        use_fused_resnorm = (
            self._can_use_fused_residual_rmsnorm
            and _use_eager_bf16_cuda(x)
            and x.shape[0] >= 16
        )
        modalities = layout.modality_ids
        normalized = None
        if residual_delta is not None:
            x, normalized = _add_and_norm(
                x,
                residual_delta,
                self.attention.pre_norm,
                modalities,
                use_fused=use_fused_resnorm,
            )
        delta = self.attention(
            x, rope=rope, layout=layout, grid=grid, normalized=normalized
        )
        del normalized

        if defer_mlp_residual:
            x, normalized = _add_and_norm(
                x,
                delta,
                self.mlp.pre_norm,
                modalities,
                use_fused=use_fused_resnorm,
            )
            del delta
            return x, self.mlp(x, modality_ids=modalities, normalized=normalized)
        x = x + delta
        del delta
        return x + self.mlp(x, modality_ids=modalities)


_TILE = 128

# Each distinct sequence length compiles its own graph, hence SEQ_BUCKET.
_flex_attention = torch.compile(flex_attention, dynamic=False)

try:
    from magi_attention.api import flex_flash_attn_func

    _HAS_FFA = True
except ImportError:
    # Optional: the flex path below is equivalent, just 2.5x slower here.
    flex_flash_attn_func = None
    _HAS_FFA = False


class Magi2BlockGrid(msgspec.Struct, frozen=True):
    """Frozen so it can key the mask cache."""

    latent_thw: tuple[int, int, int]
    block_thw: tuple[int, int, int]
    radius_thw: tuple[int, int, int]
    num_tail_tokens: int
    num_pad_tokens: int = 0

    @classmethod
    def from_arch_config(
        cls,
        *,
        arch_config: Magi2RefinerArchConfig,
        latent_thw: tuple[int, int, int],
        num_tail_tokens: int,
        num_pad_tokens: int = 0,
    ) -> Magi2BlockGrid:
        return cls(
            latent_thw=latent_thw,
            block_thw=(
                arch_config.block_t_size,
                arch_config.block_size,
                arch_config.block_size,
            ),
            radius_thw=(
                arch_config.block_t_radius,
                arch_config.block_h_radius,
                arch_config.block_w_radius,
            ),
            num_tail_tokens=num_tail_tokens,
            num_pad_tokens=num_pad_tokens,
        )

    @property
    def num_video_tokens(self) -> int:
        return math.prod(self.latent_thw)

    @property
    def num_valid_tokens(self) -> int:
        return self.num_video_tokens + self.num_tail_tokens

    @property
    def seq_len(self) -> int:
        return self.num_valid_tokens + self.num_pad_tokens

    @property
    def block_grid_thw(self) -> tuple[int, int, int]:
        t, h, w = (math.ceil(n / b) for n, b in zip(self.latent_thw, self.block_thw))
        return (t, h, w)

    @property
    def num_tiles(self) -> int:
        return math.ceil(self.seq_len / _TILE)


# Divides every supported sp degree, so the shard adds no padding of its own.
SEQ_BUCKET = 8 * _TILE


def _dim_block_sizes(*, dim: int, block: int, device: torch.device) -> torch.Tensor:
    sizes = torch.full(
        (math.ceil(dim / block),), block, dtype=torch.int64, device=device
    )
    sizes[-1] = dim - block * (sizes.numel() - 1)
    return sizes


def _block_token_counts(*, grid: Magi2BlockGrid, device: torch.device) -> torch.Tensor:
    t_sizes, h_sizes, w_sizes = (
        _dim_block_sizes(dim=dim, block=block, device=device)
        for dim, block in zip(grid.latent_thw, grid.block_thw)
    )
    return (
        t_sizes[:, None, None] * h_sizes[None, :, None] * w_sizes[None, None, :]
    ).flatten()


def block_scan_order(
    *, grid: Magi2BlockGrid, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    nt, nh, nw = grid.block_grid_thw
    bt, bh, bw = grid.block_thw
    ids = torch.arange(grid.num_video_tokens, dtype=torch.int64, device=device)
    padded = ids.new_full((nt * bt, nh * bh, nw * bw), -1)
    t, h, w = grid.latent_thw
    padded[:t, :h, :w] = ids.view(t, h, w)
    scan = padded.view(nt, bt, nh, bh, nw, bw).permute(0, 2, 4, 1, 3, 5).reshape(-1)
    tail = torch.arange(
        grid.num_video_tokens, grid.seq_len, dtype=torch.int64, device=device
    )
    order = torch.cat([scan[scan >= 0], tail])
    restore = torch.empty_like(order)
    restore[order] = torch.arange(order.numel(), dtype=torch.int64, device=device)
    return order, restore


def _token_block_coords(
    *, grid: Magi2BlockGrid, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Must cover the padded length: the kernel evaluates ``mask_mod`` on the full tile including its ragged end."""
    counts = _block_token_counts(grid=grid, device=device)
    ids = torch.repeat_interleave(
        torch.arange(counts.numel(), dtype=torch.int64, device=device), counts
    )
    ids = F.pad(ids, (0, grid.num_tiles * _TILE - grid.num_video_tokens))
    _, nh, nw = grid.block_grid_thw
    return (
        (ids // (nh * nw)).to(torch.int32),
        (ids // nw % nh).to(torch.int32),
        (ids % nw).to(torch.int32),
    )


def build_mask_mod(*, grid: Magi2BlockGrid, device: torch.device):
    # Only video->video is grid-local; the tail attends densely.
    block_t, block_h, block_w = _token_block_coords(grid=grid, device=device)
    # dynamo guards a captured int BY VALUE, so the prompt-dependent valid length
    # must be a tensor; num_video is tier-fixed and safe as an int.
    num_video = grid.num_video_tokens
    is_valid_key = (
        torch.arange(grid.num_tiles * _TILE, device=device) < grid.num_valid_tokens
    )
    radius_t, radius_h, radius_w = grid.radius_thw

    def mask_mod(b, h, q_idx, kv_idx):
        video_pair = (q_idx < num_video) & (kv_idx < num_video)
        near = (
            ((block_t[q_idx] - block_t[kv_idx]).abs() <= radius_t)
            & ((block_h[q_idx] - block_h[kv_idx]).abs() <= radius_h)
            & ((block_w[q_idx] - block_w[kv_idx]).abs() <= radius_w)
        )
        # Pad stays attendable as a query: a fully masked row softmaxes to NaN.
        return (near | ~video_pair) & is_valid_key[kv_idx]

    return mask_mod


@functools.lru_cache(maxsize=4)
def cached_block_scan_order(
    *, grid: Magi2BlockGrid, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The scan order is a pure function of the grid, but every refiner step
    rebuilt its two full-sequence index tensors."""
    return block_scan_order(grid=grid, device=device)


_FA4_PAGE = 16


@functools.lru_cache(maxsize=4)
def _supports_paged_fa4(*, grid: Magi2BlockGrid, device: torch.device) -> bool:
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or torch.cuda.get_device_capability(device) != (10, 3)
    ):
        return False
    from sglang.kernels.ops.attention.flash_attention_v4 import (
        is_flash_attention_v4_available,
    )

    # Each block, including the final partial block on each axis, must own whole pages.
    sizes = [{min(n, b), n % b or b} for n, b in zip(grid.latent_thw, grid.block_thw)]
    return (
        is_flash_attention_v4_available()
        and grid.seq_len % _FA4_PAGE == 0
        and all(
            t * h * w % _FA4_PAGE == 0
            for t in sizes[0]
            for h in sizes[1]
            for w in sizes[2]
        )
    )


@functools.lru_cache(maxsize=4)
def _cached_page_plan(
    *, grid: Magi2BlockGrid, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Map each video query block to its local KV pages followed by the shared tail."""
    counts = _block_token_counts(grid=grid, device=device)
    starts = F.pad(counts.cumsum(0), (1, 0)).int()
    nt, nh, nw = grid.block_grid_thw
    coords = torch.cartesian_prod(
        *(torch.arange(n, device=device) for n in (nt, nh, nw))
    )
    offsets = torch.cartesian_prod(
        *(torch.arange(-r, r + 1, device=device) for r in grid.radius_thw)
    )
    t, h, w = (coords[:, None, :] + offsets).unbind(-1)
    inside = (t >= 0) & (t < nt) & (h >= 0) & (h < nh) & (w >= 0) & (w < nw)
    neighbor = ((t * nh + h) * nw + w).clamp(0, counts.numel() - 1)

    # Compact in block-scan order. Unused entries must still be valid page IDs.
    max_q = math.prod(min(n, b) for n, b in zip(grid.latent_thw, grid.block_thw))
    offset = torch.arange(max_q // _FA4_PAGE, device=device)
    pages = (starts[neighbor] // _FA4_PAGE)[..., None] + offset
    valid = inside[..., None] & (offset < (counts[neighbor] // _FA4_PAGE)[..., None])
    pages, valid = pages.flatten(1), valid.flatten(1)
    order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)
    table = pages.masked_fill(~valid, 0).int().gather(1, order)
    lengths = valid.sum(1)
    if grid.num_tail_tokens:
        tail = torch.arange(math.ceil(grid.num_tail_tokens / _FA4_PAGE), device=device)
        table = F.pad(table, (0, tail.numel()))
        tail_ids = (grid.num_video_tokens // _FA4_PAGE + tail).int()
        table.scatter_(1, lengths[:, None] + tail, tail_ids.expand(counts.numel(), -1))
    used = (lengths * _FA4_PAGE + grid.num_tail_tokens).int()
    return starts, table, used, max_q


def _paged_fa4(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grid: Magi2BlockGrid,
    scale: float,
) -> torch.Tensor:
    from sglang.kernels.ops.attention.flash_attention_v4 import (
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
    )

    starts, table, used, max_q = _cached_page_plan(grid=grid, device=q.device)
    video, valid = grid.num_video_tokens, grid.num_valid_tokens
    out = torch.empty_like(q)
    out[:video] = flash_attn_with_kvcache(
        q[:video],
        k.view(-1, _FA4_PAGE, *k.shape[1:]),
        v.view(-1, _FA4_PAGE, *v.shape[1:]),
        cache_seqlens=used,
        page_table=table,
        cu_seqlens_q=starts,
        max_seqlen_q=max_q,
        softmax_scale=scale,
    )
    if grid.seq_len > video:
        # Tail and pad queries see all valid keys. Split per KV head so Ulysses
        # sharding does not change the split-K reduction layout.
        cu_q = starts.new_tensor([0, grid.seq_len - video])
        cu_k = starts.new_tensor([0, valid])
        group = q.shape[1] // k.shape[1]
        for i in range(k.shape[1]):
            heads = slice(i * group, (i + 1) * group)
            out[video:, heads] = flash_attn_varlen_func(
                q[video:, heads],
                k[:valid, i : i + 1],
                v[:valid, i : i + 1],
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=grid.seq_len - video,
                max_seqlen_k=valid,
                softmax_scale=scale,
                num_splits=16,
            )
    return out


@functools.lru_cache(maxsize=4)
def cached_ffa_ranges(
    *, grid: Magi2BlockGrid, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """``mask_mod`` as (q, k) token-range pairs: 1.4 MB against the BlockMask's 123 MB.

    A block's neighbours along ``w`` are consecutive block ids, so each ``(t, h)``
    offset collapses to one contiguous key range.
    """
    counts = _block_token_counts(grid=grid, device=device)
    starts = F.pad(counts.cumsum(0), (1, 0)).to(torch.int32)
    nt, nh, nw = grid.block_grid_thw
    radius_t, radius_h, radius_w = grid.radius_thw

    ids = torch.arange(nt * nh * nw, dtype=torch.int64, device=device)
    block_t, block_h, block_w = ids // (nh * nw), ids // nw % nh, ids % nw
    offs_t = torch.arange(-radius_t, radius_t + 1, device=device)
    offs_h = torch.arange(-radius_h, radius_h + 1, device=device)

    near_t = block_t[:, None, None] + offs_t[None, :, None]
    near_h = block_h[:, None, None] + offs_h[None, None, :]
    inside = (near_t >= 0) & (near_t < nt) & (near_h >= 0) & (near_h < nh)
    base = (near_t.clamp(0, nt - 1) * nh + near_h.clamp(0, nh - 1)) * nw
    lo = (block_w - radius_w).clamp(min=0)[:, None, None]
    hi = (block_w + radius_w).clamp(max=nw - 1)[:, None, None]

    q_lo = starts[ids][:, None, None].expand_as(base)[inside]
    q_hi = starts[ids + 1][:, None, None].expand_as(base)[inside]
    q_ranges = [torch.stack((q_lo, q_hi), dim=-1)]
    k_ranges = [
        torch.stack((starts[base + lo][inside], starts[base + hi + 1][inside]), dim=-1)
    ]

    num_video, num_valid = grid.num_video_tokens, grid.num_valid_tokens
    extra = []
    if num_valid > num_video:
        # Only video->video is grid-local, so every video query sees the whole tail.
        extra.append(((0, num_video), (num_video, num_valid)))
    if grid.seq_len > num_video:
        # Tail and pad queries attend densely; a fully masked pad row would be NaN.
        extra.append(((num_video, grid.seq_len), (0, num_valid)))
    for (q0, q1), (k0, k1) in extra:
        q_ranges.append(torch.tensor([[q0, q1]], dtype=torch.int32, device=device))
        k_ranges.append(torch.tensor([[k0, k1]], dtype=torch.int32, device=device))

    return torch.cat(q_ranges), torch.cat(k_ranges)


def _tile_coord_bounds(
    *, grid: Magi2BlockGrid, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``lo``/``hi`` are [3, num_tiles]; a tile with no video token gets ``lo > hi``."""
    coords = torch.stack(_token_block_coords(grid=grid, device=device))
    positions = torch.arange(coords.shape[1], dtype=torch.int64, device=device)
    is_video = (positions < grid.num_video_tokens).expand(3, -1)
    unreachable = torch.iinfo(torch.int32).max // 2
    tiles = (3, grid.num_tiles, _TILE)
    lo = torch.where(is_video, coords, unreachable).view(tiles).amin(-1)
    hi = torch.where(is_video, coords, -unreachable).view(tiles).amax(-1)
    has_tail = (
        ((positions >= grid.num_video_tokens) & (positions < grid.seq_len))
        .view(grid.num_tiles, _TILE)
        .any(-1)
    )
    return lo, hi, has_tail


def _tile_near(*, grid: Magi2BlockGrid, device: torch.device) -> torch.Tensor:
    """Tile pairs whose video block ranges come within ``radius_thw`` on every axis."""
    lo, hi, _ = _tile_coord_bounds(grid=grid, device=device)
    near = torch.ones((grid.num_tiles, grid.num_tiles), dtype=torch.bool, device=device)
    for axis, radius in enumerate(grid.radius_thw):
        near &= (lo[axis][:, None] - radius <= hi[axis][None, :]) & (
            hi[axis][:, None] + radius >= lo[axis][None, :]
        )
    return near


def _tile_occupancy(*, grid: Magi2BlockGrid, device: torch.device) -> torch.Tensor:
    """A superset of the true mask, which ``mask_mod`` then masks elementwise."""
    _, _, has_tail = _tile_coord_bounds(grid=grid, device=device)
    near = _tile_near(grid=grid, device=device)
    return near | has_tail[:, None] | has_tail[None, :]


def _tile_kinds(
    *, grid: Magi2BlockGrid, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Which tiles hold one block of video, only tail, or any pad key."""
    lo, hi, has_tail = _tile_coord_bounds(grid=grid, device=device)
    positions = torch.arange(grid.num_tiles * _TILE, device=device)
    tiled = positions.view(grid.num_tiles, _TILE)
    has_video = (tiled < grid.num_video_tokens).any(-1)
    has_pad = (tiled >= grid.num_valid_tokens).any(-1)
    # lo == hi on every axis means all of the tile's video tokens sit in one block,
    # which holds for a full block but not for a ragged edge one.
    single_block = ((lo == hi).all(0)) & has_video
    return single_block & ~has_tail & ~has_pad, ~has_video & ~has_pad, has_pad


def _tile_full(*, grid: Magi2BlockGrid, device: torch.device) -> torch.Tensor:
    """Tile pairs with no masked element, so the kernel can skip ``mask_mod`` on them."""
    video, tail, has_pad = _tile_kinds(grid=grid, device=device)
    both_video = video[:, None] & video[None, :] & _tile_near(grid=grid, device=device)
    # A tail token on either side clears the video-only test for the whole pair.
    with_tail = (tail[:, None] & (video | tail)[None, :]) | (
        video[:, None] & tail[None, :]
    )
    return (both_video | with_tail) & ~has_pad[None, :]


def _rows_to_blockmask_args(keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    counts = keep.sum(-1, dtype=torch.int32)
    # Keep all num_tiles columns rather than trimming to counts.max(): from_kv_blocks
    # sizes its transposed-mask buffer from kv_indices.shape[-1].
    indices = keep.to(torch.int8).argsort(dim=-1, descending=True, stable=True)
    return counts[None, None], indices.to(torch.int32)[None, None].contiguous()


@functools.lru_cache(maxsize=2)
def cached_block_mask(*, grid: Magi2BlockGrid, device: torch.device) -> BlockMask:
    """Built sparsely because ``create_block_mask`` materializes a dense [seq_len, seq_len] bool first."""
    allow = _tile_occupancy(grid=grid, device=device)
    first_padding_tile = (grid.num_valid_tokens + _TILE - 1) // _TILE
    if 0 < first_padding_tile < grid.num_tiles:
        # Drop all-padding K tiles. All-padding Q rows are discarded downstream,
        # so only keep one valid K tile to avoid a fully masked softmax.
        allow[:, first_padding_tile:] = False
        allow[first_padding_tile:, :] = False
        allow[first_padding_tile:, 0] = True
    full = _tile_full(grid=grid, device=device) & allow
    full_counts, full_indices = _rows_to_blockmask_args(full)
    # Only the ragged and pad-bearing pairs are left to mask elementwise.
    counts, indices = _rows_to_blockmask_args(allow & ~full)
    return BlockMask.from_kv_blocks(
        kv_num_blocks=counts,
        kv_indices=indices,
        full_kv_num_blocks=full_counts,
        full_kv_indices=full_indices,
        BLOCK_SIZE=(_TILE, _TILE),
        mask_mod=build_mask_mod(grid=grid, device=device),
        seq_lengths=(grid.seq_len, grid.seq_len),
    )


class Magi2BlockGridAttention(nn.Module):
    """Q/K/V must already be in ``block_scan_order``; only video->video is grid-local."""

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int | None = None,
        softmax_scale: float | None = None,
        dense_fallback: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads or num_heads
        self.softmax_scale = softmax_scale or head_dim**-0.5
        self.enable_gqa = self.num_kv_heads != num_heads
        self.dense_fallback = dense_fallback

    # Opaque to dynamo: the mask is compiled by _flex_attention above, and an outer
    # region would recompile it per sequence length instead of per bucket.
    @torch._dynamo.disable()
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        grid: Magi2BlockGrid,
    ) -> torch.Tensor:
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_ulysses_parallel_world_size,
        )
        from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
            _usp_input_all_to_all,
            _usp_output_all_to_all,
        )

        ulysses = get_ulysses_parallel_world_size() > 1
        if ulysses:
            # Per-tensor: the packed helper asserts q/k/v share a shape, and this is GQA.
            q, k, v = (_usp_input_all_to_all(t[None], head_dim=2)[0] for t in (q, k, v))

        if (
            not self.dense_fallback
            and not torch.is_grad_enabled()
            and q.dtype == torch.bfloat16
            and self.head_dim == 128
            and _supports_paged_fa4(grid=grid, device=q.device)
        ):
            out = _paged_fa4(q=q, k=k, v=v, grid=grid, scale=self.softmax_scale)
        elif _HAS_FFA and not self.dense_fallback:
            # FFA takes the packed [S, H, D] layout directly, with no transpose.
            out = self._attend_ffa(q=q, k=k, v=v, grid=grid)
        else:
            out = self._attend(
                q=q.transpose(0, 1)[None],
                k=k.transpose(0, 1)[None],
                v=v.transpose(0, 1)[None],
                grid=grid,
            )[0].transpose(0, 1)

        if ulysses:
            out = _usp_output_all_to_all(out[None], head_dim=2)[0]
        return out

    def _attend_ffa(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        grid: Magi2BlockGrid,
    ) -> torch.Tensor:
        q_ranges, k_ranges = cached_ffa_ranges(grid=grid, device=q.device)
        out, _ = flex_flash_attn_func(
            q,
            k,
            v,
            q_ranges,
            k_ranges,
            softmax_scale=self.softmax_scale,
            # Measured free (41.99 vs 41.06 ms) and keeps runs reproducible.
            deterministic=True,
            disable_fwd_atomic_reduction=True,
            auto_range_merge=True,
        )
        return out

    def _attend(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        grid: Magi2BlockGrid,
    ) -> torch.Tensor:
        if self.dense_fallback:
            mask = create_mask(
                build_mask_mod(grid=grid, device=q.device),
                1,
                1,
                grid.seq_len,
                grid.seq_len,
                device=q.device,
            )
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                scale=self.softmax_scale,
                enable_gqa=self.enable_gqa,
            )
        return _flex_attention(
            q,
            k,
            v,
            block_mask=cached_block_mask(grid=grid, device=q.device),
            scale=self.softmax_scale,
            enable_gqa=self.enable_gqa,
        )
