# SPDX-License-Identifier: Apache-2.0
"""Native multi-view UNet used by Hunyuan3D Paint."""

from __future__ import annotations

import copy
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.stable_diffusion import (
    BasicTransformerBlock,
    CrossAttnDownBlock2D,
    CrossAttnUpBlock2D,
    StableDiffusionAttention,
    StableDiffusionUNet2DConditionModel,
    StableDiffusionUNetConfig,
    StableDiffusionUNetOutput,
    Transformer2DModel,
    UNetMidBlock2DCrossAttn,
)

_FA3_MIN_SEQ_LEN = 4096


@lru_cache(maxsize=1)
def _get_forward_context_helpers():
    try:
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            get_forward_context_or_none,
            request_allows_lossless,
        )

        return get_forward_context_or_none, request_allows_lossless
    except Exception:
        return None, None


def _allow_fast_paint_attn() -> bool:
    get_ctx, allows_lossless = _get_forward_context_helpers()
    if get_ctx is None or allows_lossless is None:
        return True
    try:
        ctx = get_ctx()
        if ctx is None or ctx.forward_batch is None:
            return True
        return bool(allows_lossless())
    except Exception:
        return True


@lru_cache(maxsize=1)
def _get_sm90_fa3_fn():
    try:
        import sgl_fa3

        return sgl_fa3.flash_attn_with_kvcache
    except Exception:
        return None


@lru_cache(maxsize=8)
def _is_sm90_device(device_index: int) -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device_index)
    return major == 9


def _paint_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention over ``(B, L, H, D)`` tensors.

    On Hopper (SM90) CUDA devices, long unmasked fp16/bf16 sequences route
    directly to ``sgl_fa3`` in ``(B, L, H, D)`` layout with zero transposes,
    while shorter sequences and non-SM90 CUDA GPUs use cuDNN SDPA with safe
    fallback to default PyTorch SDPA.
    """
    use_fast = (
        query.is_cuda
        and query.dtype in (torch.float16, torch.bfloat16)
        and _allow_fast_paint_attn()
    )
    if (
        use_fast
        and attention_mask is None
        and query.shape[1] >= _FA3_MIN_SEQ_LEN
        and key.shape[1] >= _FA3_MIN_SEQ_LEN
        and _is_sm90_device(query.device.index or 0)
    ):
        fa3_fn = _get_sm90_fa3_fn()
        if fa3_fn is not None:
            out = fa3_fn(query, key, value)
            return out[0] if isinstance(out, tuple) else out

    q_bhl = query.transpose(1, 2)
    k_bhl = key.transpose(1, 2)
    v_bhl = value.transpose(1, 2)
    if use_fast:
        try:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                out = F.scaled_dot_product_attention(
                    q_bhl,
                    k_bhl,
                    v_bhl,
                    attn_mask=attention_mask,
                    dropout_p=0.0,
                    is_causal=False,
                )
            return out.transpose(1, 2)
        except RuntimeError:
            pass
    out = F.scaled_dot_product_attention(
        q_bhl,
        k_bhl,
        v_bhl,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
    )
    return out.transpose(1, 2)


class _ChannelsLastTransformer2DModel(Transformer2DModel):
    """Transformer2DModel that preserves channels-last layout without NCHW copy."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        cross_attention_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        batch_size, channels, height, width = hidden_states.shape
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(
            batch_size, height * width, channels
        )
        hidden_states = self.proj_in(hidden_states)
        for block in self.transformer_blocks:
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                attention_mask=attention_mask,
                encoder_attention_mask=encoder_attention_mask,
                cross_attention_kwargs=cross_attention_kwargs,
            )
        hidden_states = self.proj_out(hidden_states)
        hidden_states = hidden_states.reshape(
            batch_size, height, width, channels
        ).permute(0, 3, 1, 2)
        if not residual.is_contiguous(memory_format=torch.channels_last):
            hidden_states = hidden_states.contiguous()
        return hidden_states + residual


class Hunyuan3DPaintTransformerBlock(nn.Module):
    def __init__(
        self,
        transformer: BasicTransformerBlock,
        layer_name: str,
        *,
        use_multiview_attention: bool,
        use_reference_attention: bool,
        is_turbo: bool,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.layer_name = layer_name
        self.use_multiview_attention = use_multiview_attention
        self.use_reference_attention = use_reference_attention
        self.is_turbo = is_turbo
        self.attn_multiview = (
            StableDiffusionAttention(
                transformer.dim,
                transformer.num_attention_heads,
                transformer.attention_head_dim,
            )
            if use_multiview_attention
            else None
        )
        self.attn_refview = (
            StableDiffusionAttention(
                transformer.dim,
                transformer.num_attention_heads,
                transformer.attention_head_dim,
            )
            if use_reference_attention
            else None
        )
        self._fused_a1_mv_cache: tuple[tuple[Any, ...], torch.Tensor] | None = None
        self._fused_a1_cache: tuple[tuple[Any, ...], torch.Tensor] | None = None
        if is_turbo:
            self._initialize_added_attention()

    def _initialize_added_attention(self) -> None:
        for attention in (self.attn_multiview, self.attn_refview):
            if attention is None:
                continue
            attention.load_state_dict(self.transformer.attn1.state_dict())
            with torch.no_grad():
                for parameter in attention.to_out[0].parameters():
                    parameter.zero_()

    @staticmethod
    def _broadcast_scale(
        scale: float | torch.Tensor,
        output: torch.Tensor,
        num_views: int,
    ) -> float | torch.Tensor:
        if not isinstance(scale, torch.Tensor):
            return scale
        scale = scale.unsqueeze(1).repeat(1, num_views).reshape(-1)
        for _ in range(output.ndim - 1):
            scale = scale.unsqueeze(-1)
        return scale

    def _get_fused_a1_mv_weight(self) -> torch.Tensor | None:
        if torch.is_grad_enabled() or self.attn_multiview is None:
            return None
        a1 = self.transformer.attn1
        am = self.attn_multiview
        if (
            not a1.to_q.weight.is_cuda
            or a1.to_q.bias is not None
            or a1.to_k.bias is not None
            or a1.to_v.bias is not None
            or am.to_q.bias is not None
            or am.to_k.bias is not None
            or am.to_v.bias is not None
        ):
            return None
        weights = (
            a1.to_q.weight,
            a1.to_k.weight,
            a1.to_v.weight,
            am.to_q.weight,
            am.to_k.weight,
            am.to_v.weight,
        )
        key = tuple((w.data_ptr(), w.device, w.dtype, w.shape) for w in weights)
        cached = self._fused_a1_mv_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        fused = torch.cat(weights, dim=0).contiguous()
        self._fused_a1_mv_cache = (key, fused)
        return fused

    def _get_fused_a1_weight(self) -> torch.Tensor | None:
        if torch.is_grad_enabled():
            return None
        a1 = self.transformer.attn1
        if (
            not a1.to_q.weight.is_cuda
            or a1.to_q.bias is not None
            or a1.to_k.bias is not None
            or a1.to_v.bias is not None
        ):
            return None
        weights = (a1.to_q.weight, a1.to_k.weight, a1.to_v.weight)
        key = tuple((w.data_ptr(), w.device, w.dtype, w.shape) for w in weights)
        cached = self._fused_a1_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        fused = torch.cat(weights, dim=0).contiguous()
        self._fused_a1_cache = (key, fused)
        return fused

    def _project_kv(
        self,
        attention: StableDiffusionAttention,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = context.shape[0]
        key = attention.to_k(context).view(
            batch, -1, attention.heads, attention.head_dim
        )
        value = attention.to_v(context).view(
            batch, -1, attention.heads, attention.head_dim
        )
        return key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        cross_attention_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        options = {} if cross_attention_kwargs is None else cross_attention_kwargs
        num_views = int(options.get("num_in_batch", 1))
        mode = options.get("mode")
        condition_embeddings = options.get("condition_embed_dict")
        if mode is not None and not isinstance(condition_embeddings, dict):
            raise ValueError("Hunyuan3D reference attention requires a shared cache.")

        kv_cache = options.get("_kv_cache")
        ref_skip_uncond = bool(options.get("_ref_skip_uncond", False))
        enc_skip_uncond = bool(options.get("_enc_skip_uncond", False))

        normalized = self.transformer.norm1(hidden_states)
        a1 = self.transformer.attn1
        bn, seq_len, dim = normalized.shape
        batch_size = bn // num_views

        qkv_mv: torch.Tensor | None = None
        if (
            mode is not None
            and "r" in mode
            and num_views > 1
            and self.use_multiview_attention
            and attention_mask is None
            and not torch.is_grad_enabled()
            and normalized.is_cuda
        ):
            fused_both = self._get_fused_a1_mv_weight()
            if fused_both is not None:
                both = F.linear(normalized, fused_both)
                qkv1, qkv_mv = both.chunk(2, dim=-1)
                q1, k1, v1 = qkv1.view(bn, seq_len, 3, a1.heads, a1.head_dim).unbind(
                    dim=2
                )
                out1 = _paint_sdpa(q1, k1, v1).reshape(bn, seq_len, dim)
                hidden_states = hidden_states + a1.to_out[1](a1.to_out[0](out1))
            else:
                hidden_states = hidden_states + a1(
                    normalized, attention_mask=attention_mask
                )
        elif attention_mask is None and not torch.is_grad_enabled() and normalized.is_cuda:
            fused_a1 = self._get_fused_a1_weight()
            if fused_a1 is not None:
                qkv1 = F.linear(normalized, fused_a1)
                q1, k1, v1 = qkv1.view(bn, seq_len, 3, a1.heads, a1.head_dim).unbind(
                    dim=2
                )
                out1 = _paint_sdpa(q1, k1, v1).reshape(bn, seq_len, dim)
                hidden_states = hidden_states + a1.to_out[1](a1.to_out[0](out1))
            else:
                hidden_states = hidden_states + a1(
                    normalized, attention_mask=attention_mask
                )
        else:
            hidden_states = hidden_states + a1(
                normalized, attention_mask=attention_mask
            )

        if mode is not None and "w" in mode:
            condition_embeddings[self.layer_name] = rearrange(
                normalized, "(b n) l c -> b (n l) c", n=num_views
            )

        if mode is not None and "r" in mode and self.use_reference_attention:
            if self.attn_refview is None:
                raise RuntimeError("Reference attention was not initialized.")
            ar = self.attn_refview
            use_fast_ref = not torch.is_grad_enabled() and normalized.is_cuda
            if use_fast_ref and ref_skip_uncond and batch_size == 2:
                cache_key = ("ref", self.layer_name)
                if kv_cache is not None and cache_key in kv_cache:
                    k_ref, v_ref = kv_cache[cache_key]
                else:
                    ref_src = condition_embeddings[self.layer_name][1:]
                    k_ref, v_ref = self._project_kv(ar, ref_src)
                    if kv_cache is not None:
                        kv_cache[cache_key] = (k_ref, v_ref)
                q_cond = ar.to_q(normalized[num_views:]).view(
                    num_views, seq_len, ar.heads, ar.head_dim
                )
                out_ref = _paint_sdpa(
                    q_cond,
                    k_ref.expand(num_views, -1, -1, -1),
                    v_ref.expand(num_views, -1, -1, -1),
                ).reshape(num_views, seq_len, dim)
                out_ref = ar.to_out[1](ar.to_out[0](out_ref))
                hidden_states = hidden_states.clone()
                hidden_states[num_views:].add_(out_ref)
            elif use_fast_ref:
                cache_key = ("ref", self.layer_name)
                if kv_cache is not None and cache_key in kv_cache:
                    k_ref, v_ref = kv_cache[cache_key]
                else:
                    ref_src = condition_embeddings[self.layer_name]
                    k_ref, v_ref = self._project_kv(ar, ref_src)
                    if kv_cache is not None:
                        kv_cache[cache_key] = (k_ref, v_ref)
                q_ref = ar.to_q(normalized).view(bn, seq_len, ar.heads, ar.head_dim)
                k_exp = (
                    k_ref.unsqueeze(1)
                    .expand(batch_size, num_views, -1, -1, -1)
                    .reshape(bn, -1, ar.heads, ar.head_dim)
                )
                v_exp = (
                    v_ref.unsqueeze(1)
                    .expand(batch_size, num_views, -1, -1, -1)
                    .reshape(bn, -1, ar.heads, ar.head_dim)
                )
                reference_output = _paint_sdpa(q_ref, k_exp, v_exp).reshape(
                    bn, seq_len, dim
                )
                reference_output = ar.to_out[1](ar.to_out[0](reference_output))
                reference_scale = self._broadcast_scale(
                    1.0 if self.is_turbo else options.get("ref_scale", 1.0),
                    reference_output,
                    num_views,
                )
                hidden_states = hidden_states + reference_scale * reference_output
            else:
                reference = condition_embeddings[self.layer_name]
                reference = reference.unsqueeze(1).repeat(1, num_views, 1, 1)
                reference = rearrange(reference, "b n l c -> (b n) l c")
                reference_output = ar(normalized, encoder_hidden_states=reference)
                reference_scale = self._broadcast_scale(
                    1.0 if self.is_turbo else options.get("ref_scale", 1.0),
                    reference_output,
                    num_views,
                )
                hidden_states = hidden_states + reference_scale * reference_output

        if num_views > 1 and self.use_multiview_attention:
            if self.attn_multiview is None:
                raise RuntimeError("Multiview attention was not initialized.")
            am = self.attn_multiview
            position_masks = options.get("position_attn_mask")
            position_mask = None
            if isinstance(position_masks, dict):
                position_mask = position_masks.get(num_views * seq_len)
            if qkv_mv is not None:
                q_mv, k_mv, v_mv = qkv_mv.view(
                    batch_size, num_views * seq_len, 3, am.heads, am.head_dim
                ).unbind(dim=2)
                prepared_mask = am._prepare_mask(position_mask)
                multiview_output = _paint_sdpa(q_mv, k_mv, v_mv, prepared_mask).reshape(
                    bn, seq_len, dim
                )
                multiview_output = am.to_out[1](am.to_out[0](multiview_output))
            else:
                multiview = rearrange(normalized, "(b n) l c -> b (n l) c", n=num_views)
                multiview_output = am(
                    multiview,
                    encoder_hidden_states=multiview,
                    attention_mask=position_mask,
                )
                multiview_output = rearrange(
                    multiview_output, "b (n l) c -> (b n) l c", n=num_views
                )
            multiview_scale = 1.0 if self.is_turbo else options.get("mva_scale", 1.0)
            if multiview_scale == 1.0:
                hidden_states = hidden_states + multiview_output
            else:
                hidden_states = hidden_states + multiview_scale * multiview_output

        norm2_states = self.transformer.norm2(hidden_states)
        a2 = self.transformer.attn2
        if (
            not torch.is_grad_enabled()
            and hidden_states.is_cuda
            and encoder_attention_mask is None
            and a2.to_k.bias is None
            and a2.to_v.bias is None
            and enc_skip_uncond
            and batch_size == 2
        ):
            enc_key = ("enc", self.layer_name)
            if kv_cache is not None and enc_key in kv_cache:
                k_enc, v_enc = kv_cache[enc_key]
            else:
                enc_src = encoder_hidden_states[num_views : num_views + 1]
                k_enc, v_enc = self._project_kv(a2, enc_src)
                if kv_cache is not None:
                    kv_cache[enc_key] = (k_enc, v_enc)
            q_enc = a2.to_q(norm2_states[num_views:]).view(
                num_views, seq_len, a2.heads, a2.head_dim
            )
            out_enc = _paint_sdpa(
                q_enc,
                k_enc.expand(num_views, -1, -1, -1),
                v_enc.expand(num_views, -1, -1, -1),
            ).reshape(num_views, seq_len, dim)
            out_enc = a2.to_out[1](a2.to_out[0](out_enc))
            hidden_states = hidden_states.clone()
            if a2.to_out[0].bias is not None:
                hidden_states[:num_views].add_(a2.to_out[0].bias)
            hidden_states[num_views:].add_(out_enc)
        else:
            hidden_states = hidden_states + a2(
                norm2_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
            )

        return hidden_states + self.transformer.ff(
            self.transformer.norm3(hidden_states)
        )


def _replace_transformer_blocks(
    unet: StableDiffusionUNet2DConditionModel,
    *,
    use_multiview_attention: bool,
    use_reference_attention: bool,
    is_turbo: bool,
) -> None:
    def replace(model: Transformer2DModel, layer_name: str) -> None:
        transformer = model.transformer_blocks[0]
        if not isinstance(transformer, BasicTransformerBlock):
            raise TypeError(
                f"Expected BasicTransformerBlock, got {type(transformer).__name__}."
            )
        model.__class__ = _ChannelsLastTransformer2DModel
        model.transformer_blocks[0] = Hunyuan3DPaintTransformerBlock(
            transformer,
            layer_name,
            use_multiview_attention=use_multiview_attention,
            use_reference_attention=use_reference_attention,
            is_turbo=is_turbo,
        )

    for block_index, block in enumerate(unet.down_blocks):
        if not isinstance(block, CrossAttnDownBlock2D):
            continue
        for attention_index, attention in enumerate(block.attentions):
            replace(attention, f"down_{block_index}_{attention_index}_0")

    mid_block = unet.mid_block
    if not isinstance(mid_block, UNetMidBlock2DCrossAttn):
        raise TypeError(f"Unexpected SD2 mid block: {type(mid_block).__name__}.")
    replace(mid_block.attentions[0], "mid_0_0")

    for block_index, block in enumerate(unet.up_blocks):
        if not isinstance(block, CrossAttnUpBlock2D):
            continue
        for attention_index, attention in enumerate(block.attentions):
            replace(attention, f"up_{block_index}_{attention_index}_0")


@torch.no_grad()
def compute_voxel_grid_mask(
    position: torch.Tensor, grid_resolution: int = 8
) -> torch.Tensor:
    position = position.half()
    _, _, _, height, width = position.shape
    if height % grid_resolution != 0 or width % grid_resolution != 0:
        raise ValueError(
            f"Position map {height}x{width} is not divisible by {grid_resolution}."
        )
    valid_mask = (position != 1).all(dim=2, keepdim=True).expand_as(position)
    position = position.masked_fill(~valid_mask, 0)
    position = rearrange(
        position,
        "b n c (nh gh) (nw gw) -> b n nh nw c gh gw",
        nh=grid_resolution,
        nw=grid_resolution,
    )
    valid_mask = rearrange(
        valid_mask,
        "b n c (nh gh) (nw gw) -> b n nh nw c gh gw",
        nh=grid_resolution,
        nw=grid_resolution,
    )
    counts = valid_mask.sum(dim=(-2, -1))
    grid_position = position.sum(dim=(-2, -1)) / counts.clamp(min=1)
    grid_position = grid_position.masked_fill(counts < 5, 0)
    grid_position = rearrange(grid_position, "b n h w c -> b n (h w) c")
    lhs = grid_position.unsqueeze(2).unsqueeze(4)
    rhs = grid_position.unsqueeze(1).unsqueeze(3)
    return torch.linalg.vector_norm(lhs - rhs, dim=-1) < 1.73 / grid_resolution


def compute_multi_resolution_mask(
    position_maps: torch.Tensor,
    grid_resolutions: tuple[int, ...] = (32, 16, 8),
) -> dict[int, torch.Tensor]:
    masks: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for grid_resolution in grid_resolutions:
            mask = compute_voxel_grid_mask(position_maps, grid_resolution)
            mask = rearrange(mask, "b ni nj li lj -> b (ni li) (nj lj)")
            masks[mask.shape[1]] = mask
    return masks


class Hunyuan3DPaintUNet(nn.Module, LayerwiseOffloadableModuleMixin):
    layer_names = [
        "unet.down_blocks",
        "unet.up_blocks",
        "unet_dual.down_blocks",
        "unet_dual.up_blocks",
    ]
    layerwise_offload_dit_group_enabled = True

    def __init__(
        self,
        config: StableDiffusionUNetConfig,
        *,
        is_turbo: bool = False,
    ) -> None:
        super().__init__()
        base_unet = StableDiffusionUNet2DConditionModel(config)
        self.unet = base_unet
        self.unet_dual = copy.deepcopy(base_unet)

        _replace_transformer_blocks(
            self.unet_dual,
            use_multiview_attention=False,
            use_reference_attention=False,
            is_turbo=is_turbo,
        )
        _replace_transformer_blocks(
            self.unet,
            use_multiview_attention=True,
            use_reference_attention=True,
            is_turbo=is_turbo,
        )

        self.unet.conv_in = nn.Conv2d(12, self.unet.conv_in.out_channels, 3, padding=1)
        self.unet.learned_text_clip_gen = nn.Parameter(
            torch.randn(1, 77, config.cross_attention_dim)
        )
        self.unet.learned_text_clip_ref = nn.Parameter(
            torch.randn(1, 77, config.cross_attention_dim)
        )
        self.max_num_ref_images = 5
        self.max_num_generated_images = 44
        time_embedding_dim = config.block_out_channels[0] * 4
        self.unet.class_embedding = nn.Embedding(
            self.max_num_ref_images + self.max_num_generated_images,
            time_embedding_dim,
        )
        self._is_turbo = is_turbo
        self._channels_last_ptrs: tuple[int, int] | None = None
        self._request_state: dict[int, dict[str, Any]] = {}

    @property
    def config(self) -> StableDiffusionUNetConfig:
        return self.unet.config

    @property
    def dtype(self) -> torch.dtype:
        return self.unet.dtype

    @property
    def learned_text_clip_gen(self) -> torch.Tensor:
        return self.unet.learned_text_clip_gen

    def _is_layerwise_offloaded(self) -> bool:
        manager = getattr(self, "_layerwise_offload_manager", None)
        return manager is not None and getattr(manager, "enabled", True)

    def _ensure_channels_last(self, device: torch.device) -> None:
        if device.type != "cuda" or self._is_layerwise_offloaded():
            return
        ptrs = (
            self.unet.conv_in.weight.data_ptr(),
            self.unet_dual.conv_in.weight.data_ptr(),
        )
        if self._channels_last_ptrs == ptrs:
            return
        if self.unet.conv_in.weight.device == device:
            self.unet.to(memory_format=torch.channels_last)
        if self.unet_dual.conv_in.weight.device == device:
            self.unet_dual.to(memory_format=torch.channels_last)
        self._channels_last_ptrs = (
            self.unet.conv_in.weight.data_ptr(),
            self.unet_dual.conv_in.weight.data_ptr(),
        )

    def _paint_blocks(self) -> list[Hunyuan3DPaintTransformerBlock]:
        blocks: list[Hunyuan3DPaintTransformerBlock] = []
        for module in self.unet.modules():
            if isinstance(module, Hunyuan3DPaintTransformerBlock):
                blocks.append(module)
        return blocks

    def _compute_kv_dict(
        self,
        *,
        condition_embed_dict: dict[str, torch.Tensor],
        encoder_hidden_states: torch.Tensor,
        ref_skip_uncond: bool,
        enc_skip_uncond: bool,
    ) -> dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]]:
        kv_dict: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}
        for block in self._paint_blocks():
            if block.use_reference_attention and block.attn_refview is not None:
                ref_src = condition_embed_dict[block.layer_name]
                if ref_skip_uncond:
                    ref_src = ref_src[1:]
                kv_dict[("ref", block.layer_name)] = block._project_kv(
                    block.attn_refview, ref_src
                )
            if (
                enc_skip_uncond
                and block.transformer.attn2.to_k.bias is None
                and block.transformer.attn2.to_v.bias is None
            ):
                kv_dict[("enc", block.layer_name)] = block._project_kv(
                    block.transformer.attn2, encoder_hidden_states[1:2]
                )
        return kv_dict

    def _prepare_request_state(
        self,
        *,
        condition_embed_dict: dict[str, torch.Tensor],
        batch_size: int,
        num_generated: int,
        encoder_hidden_states: torch.Tensor,
        camera_info_gen: torch.Tensor,
        normal_imgs: torch.Tensor | None,
        position_imgs: torch.Tensor | None,
        ref_scale: float | torch.Tensor,
        use_fast_cuda: bool,
    ) -> dict[str, Any]:
        req_id = id(condition_embed_dict)
        state = self._request_state.get(req_id)
        if state is not None and state.get("embed_len") == len(condition_embed_dict):
            return state

        # Bound cache size so old request tensors are released promptly.
        if len(self._request_state) >= 2:
            self._request_state.clear()

        ref_skip_uncond = False
        enc_skip_uncond = False
        if use_fast_cuda and batch_size == 2:
            if (
                not self._is_turbo
                and isinstance(ref_scale, torch.Tensor)
                and ref_scale.numel() == 2
            ):
                rs_cpu = ref_scale.detach().float().cpu()
                ref_skip_uncond = bool(
                    rs_cpu[0].item() == 0.0 and rs_cpu[1].item() == 1.0
                )
            if encoder_hidden_states.ndim == 3 and encoder_hidden_states.shape[0] == 2:
                enc_skip_uncond = bool((encoder_hidden_states[0] == 0).all().item())

        camera_gen = rearrange(
            camera_info_gen + self.max_num_ref_images, "b n -> (b n)"
        )
        encoder_gen = encoder_hidden_states.unsqueeze(1).repeat(
            1, num_generated, 1, 1
        )
        encoder_gen = rearrange(encoder_gen, "b n l c -> (b n) l c")

        cond_parts: list[torch.Tensor] = []
        if normal_imgs is not None:
            cond_parts.append(normal_imgs)
        if position_imgs is not None:
            cond_parts.append(position_imgs)
        cond_flat: torch.Tensor | None = None
        if cond_parts:
            cond_flat = rearrange(
                torch.cat(cond_parts, dim=2), "b n c h w -> (b n) c h w"
            )

        kv_cache: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}
        if use_fast_cuda:
            kv_cache = self._compute_kv_dict(
                condition_embed_dict=condition_embed_dict,
                encoder_hidden_states=encoder_hidden_states,
                ref_skip_uncond=ref_skip_uncond,
                enc_skip_uncond=enc_skip_uncond,
            )

        state = {
            "req_id": req_id,
            "embed_len": len(condition_embed_dict),
            "ref_skip_uncond": ref_skip_uncond,
            "enc_skip_uncond": enc_skip_uncond,
            "camera_gen": camera_gen,
            "encoder_gen": encoder_gen,
            "cond_flat": cond_flat,
            "kv_cache": kv_cache,
            "ref_scale": ref_scale,
        }
        self._request_state[req_id] = state
        return state

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        *,
        ref_latents: torch.Tensor,
        num_in_batch: int,
        condition_embed_dict: dict[str, torch.Tensor],
        normal_imgs: torch.Tensor | None = None,
        position_imgs: torch.Tensor | None = None,
        camera_info_gen: torch.Tensor,
        camera_info_ref: torch.Tensor,
        ref_scale: float | torch.Tensor = 1.0,
        mva_scale: float | torch.Tensor = 1.0,
        position_attn_mask: dict[int, torch.Tensor] | None = None,
        timestep_cond: torch.Tensor | None = None,
        cross_attention_kwargs: dict[str, Any] | None = None,
        added_cond_kwargs: dict[str, torch.Tensor] | None = None,
        return_dict: bool = True,
    ) -> StableDiffusionUNetOutput | tuple[torch.Tensor]:
        if timestep_cond is not None or cross_attention_kwargs is not None:
            raise ValueError("Hunyuan3D Paint does not use extra UNet conditioning.")
        if added_cond_kwargs is not None:
            raise ValueError("Hunyuan3D Paint does not use added conditioning.")
        batch_size, num_generated, _, height, width = sample.shape
        if height != width or num_generated != num_in_batch:
            raise ValueError(
                "Hunyuan3D Paint expects square latents and a matching view count."
            )

        use_fast_cuda = (
            sample.is_cuda
            and not torch.is_grad_enabled()
            and not self._is_layerwise_offloaded()
        )
        if use_fast_cuda:
            self._ensure_channels_last(sample.device)

        if not condition_embed_dict:
            self._request_state.pop(id(condition_embed_dict), None)
            num_reference = ref_latents.shape[1]
            camera_ref = rearrange(camera_info_ref, "b n -> (b n)")
            reference = rearrange(ref_latents, "b n c h w -> (b n) c h w")
            if use_fast_cuda:
                reference = reference.to(memory_format=torch.channels_last)
            encoder_ref = self.unet.learned_text_clip_ref.unsqueeze(1).repeat(
                batch_size, num_reference, 1, 1
            )
            encoder_ref = rearrange(encoder_ref, "b n l c -> (b n) l c")
            self.unet_dual(
                reference,
                0,
                encoder_ref,
                class_labels=camera_ref,
                return_dict=False,
                cross_attention_kwargs={
                    "mode": "w",
                    "num_in_batch": num_reference,
                    "condition_embed_dict": condition_embed_dict,
                },
            )

        state = self._prepare_request_state(
            condition_embed_dict=condition_embed_dict,
            batch_size=batch_size,
            num_generated=num_generated,
            encoder_hidden_states=encoder_hidden_states,
            camera_info_gen=camera_info_gen,
            normal_imgs=normal_imgs,
            position_imgs=position_imgs,
            ref_scale=ref_scale,
            use_fast_cuda=use_fast_cuda,
        )

        sample_flat = rearrange(sample, "b n c h w -> (b n) c h w")
        if state["cond_flat"] is not None:
            sample_input = torch.cat([sample_flat, state["cond_flat"]], dim=1)
        else:
            sample_input = sample_flat
        if use_fast_cuda:
            sample_input = sample_input.to(memory_format=torch.channels_last)

        options: dict[str, Any] = {
            "mode": "r",
            "num_in_batch": num_generated,
            "condition_embed_dict": condition_embed_dict,
            "mva_scale": mva_scale,
            "ref_scale": ref_scale,
        }
        if use_fast_cuda:
            options["_kv_cache"] = state["kv_cache"]
            options["_ref_skip_uncond"] = state["ref_skip_uncond"]
            options["_enc_skip_uncond"] = state["enc_skip_uncond"]
        if position_attn_mask is not None:
            options["position_attn_mask"] = position_attn_mask
        return self.unet(
            sample_input,
            timestep,
            state["encoder_gen"],
            class_labels=state["camera_gen"],
            return_dict=return_dict,
            cross_attention_kwargs=options,
        )


EntryClass = Hunyuan3DPaintUNet
