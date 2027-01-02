# SPDX-License-Identifier: Apache-2.0
"""Inference equations for the Robbyant LingBot-VLA-2.0 6B checkpoints.

Based on Robbyant/lingbot-vla-v2, modeling_lingbot_vla_v2.py and
qwen2_action_expert.py. Both releases use the same 36-layer sparse action expert.
"""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLTextRMSNorm,
    Qwen3VLTextRotaryEmbedding,
    Qwen3VLVisionAttention,
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_vision,
)
from transformers.vision_utils import get_vision_position_ids

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows

_prefix_runtime_ctx: ContextVar[tuple[Any, tuple[int, ...] | None]] = ContextVar(
    "lingbot_vla_prefix_runtime_ctx", default=(None, None)
)


@contextmanager
def lingbot_vla_prefix_runtime(
    prefix_graph: Any = None, grid_thw_key: tuple[int, ...] | None = None
):
    token = _prefix_runtime_ctx.set((prefix_graph, grid_thw_key))
    try:
        yield
    finally:
        _prefix_runtime_ctx.reset(token)


def is_lingbot_vla_fast_device(device: torch.device | str | None) -> bool:
    if device is None or torch.version.cuda is None:
        return False
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    sm = torch.cuda.get_device_capability(dev)
    return sm in ((10, 0), (10, 3)) or (
        sm == (9, 0) and envs.SGLANG_DIFFUSION_LINGBOT_VLA_SM90_FAST_PATH
    )


def can_use_lingbot_vla_fast_path(
    device: torch.device | str | None,
    dtype: torch.dtype,
    quality: str,
    *,
    is_robotwin: bool = False,
) -> bool:
    return (
        not is_robotwin
        and quality in ("lossless", "high")
        and dtype == torch.bfloat16
        and is_lingbot_vla_fast_device(device)
    )


def _supports_sm90_layout(expert, heads, kv_heads):
    return (
        (heads, kv_heads, expert.width, expert.experts, expert.top_k)
        == (32, 8, 768, 32, 4)
        and expert.release_cuda_norm
        and expert.release_cuda_experts
    )


class _PackedKVCache(tuple):
    """Tuple of per-layer (k, v) views backed by contiguous [L, B, S, HKV, D] buffers."""

    k_all: torch.Tensor
    v_all: torch.Tensor

    def __new__(cls, k_all: torch.Tensor, v_all: torch.Tensor):
        layers = int(k_all.shape[0])
        obj = super().__new__(cls, ((k_all[i], v_all[i]) for i in range(layers)))
        obj.k_all = k_all
        obj.v_all = v_all
        return obj


def _pack_linears_zero_copy(
    linears: tuple[nn.Linear, ...],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pack linear weights (and optional biases) into contiguous backing tensors and rebind views."""
    w_packed = torch.cat([lin.weight.data for lin in linears], dim=0).contiguous()
    offset = 0
    for lin in linears:
        rows = lin.weight.shape[0]
        lin.weight.data = w_packed[offset : offset + rows]
        offset += rows
    if any(lin.bias is not None for lin in linears):
        b_packed = torch.cat(
            [
                lin.bias.data
                if lin.bias is not None
                else torch.zeros(
                    lin.weight.shape[0], device=w_packed.device, dtype=w_packed.dtype
                )
                for lin in linears
            ],
            dim=0,
        ).contiguous()
        offset = 0
        for lin in linears:
            rows = lin.weight.shape[0]
            if lin.bias is not None:
                lin.bias.data = b_packed[offset : offset + rows]
            offset += rows
    else:
        b_packed = None
    return w_packed, b_packed


@dataclass(frozen=True)
class ExpertConfig:
    width: int = 768
    action_dim: int = 55
    experts: int = 32
    top_k: int = 4
    expert_size: int = 512
    shared_size: int = 704
    route_scale: float = 4.0
    query_tokens: int = 8
    align_tokens: int = 256
    release_cuda_experts: bool = False
    release_cuda_norm: bool = False
    is_robotwin: bool = False


def _attention(q, k, v, mask):
    """Grouped-query eager attention with the mask fill used during training."""
    groups = q.shape[2] // k.shape[2]
    k = k.repeat_interleave(groups, dim=2).transpose(1, 2)
    v = v.repeat_interleave(groups, dim=2).transpose(1, 2)
    scores = (q.transpose(1, 2) @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5
    probs = scores.masked_fill(~mask[:, None], -2.3819763e38).softmax(-1)
    return (probs @ v).transpose(1, 2).flatten(2)


class ReleaseVisionAttention(Qwen3VLVisionAttention):
    """The release casts only the CUDA vision attention kernel inputs to BF16."""

    _sm100_cudnn_sdpa = False

    def forward(
        self, hidden_states, cu_seqlens, position_embeddings, max_seqlen=None, **kwargs
    ):
        if not hidden_states.is_cuda:
            return super().forward(
                hidden_states,
                cu_seqlens,
                position_embeddings,
                max_seqlen=max_seqlen,
                **kwargs,
            )
        q, k, v = (
            self.qkv(hidden_states).view(-1, 3, self.num_heads, self.head_dim).unbind(1)
        )
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        q, k, v = (x.to(torch.bfloat16).contiguous() for x in (q, k, v))
        try:
            from flash_attn import flash_attn_varlen_func
        except (ImportError, OSError):
            # The wheels for SGLang also ship PyTorch FlashAttention on CUDA.
            from torch.nn.attention import SDPBackend, sdpa_kernel

            # The policy processor resizes and pads every RGB view to the same
            # patch grid. Keep views independent without reading CUDA offsets.
            views = cu_seqlens.numel() - 1
            queries, keys, values = (
                x.unflatten(0, (views, -1)).transpose(1, 2) for x in (q, k, v)
            )
            backend = (
                SDPBackend.CUDNN_ATTENTION
                if self._sm100_cudnn_sdpa
                else SDPBackend.FLASH_ATTENTION
            )
            with sdpa_kernel(backend):
                attended = F.scaled_dot_product_attention(queries, keys, values)
            attended = attended.transpose(1, 2).flatten(0, 1)
        else:
            longest = int(cu_seqlens.diff().max()) if max_seqlen is None else max_seqlen
            attended = flash_attn_varlen_func(
                q, k, v, cu_seqlens, cu_seqlens, longest, longest
            )
        return self.proj(attended.flatten(1).to(hidden_states.dtype))


def _release_vision_positions(vision, grids):
    """Reproduce Qwen3-VL 4.57's interpolation and rotary rounding order."""
    # All configured cameras are square-resized to the same grid by the
    # processor. Upstream generates these interpolation axes on CPU.
    height, width = grids[0, 1:].tolist()
    side = vision.num_grid_per_side
    coords = get_vision_position_ids(grids, vision.spatial_merge_size)
    h, w = (
        torch.linspace(0, side - 1, n, device="cpu").to(grids.device)[idx]
        for n, idx in zip((height, width), coords.unbind(1), strict=True)
    )
    i, j = h.long(), w.long()
    dh, dw = h - i, w - j
    ii, jj = (i + 1).clamp_max(side - 1), (j + 1).clamp_max(side - 1)
    indices = torch.stack((i * side + j, i * side + jj, ii * side + j, ii * side + jj))
    weights = torch.stack(
        ((1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw)
    ).to(vision.pos_embed.weight.dtype)
    p0, p1, p2, p3 = (vision.pos_embed(indices) * weights[..., None]).unbind(0)
    freq = vision.rotary_pos_emb.inv_freq
    angles = (coords.to(freq.dtype)[..., None] * freq).flatten(1)
    angles = torch.cat((angles, angles), dim=-1)
    return p0 + p1 + p2 + p3, (angles.cos(), angles.sin())


class ReleaseTextNorm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.variance_epsilon = norm.variance_epsilon

    def forward(self, x):
        from sglang.kernels.ops.diffusion import lingbot_vla_rmsnorm

        return lingbot_vla_rmsnorm(x, self.weight, self.variance_epsilon)


class PrefixModel(nn.Module):
    def __init__(self, config, expert):
        super().__init__()
        self.qwen = Qwen3VLModel(config)
        for block in self.qwen.visual.blocks:
            block.attn = ReleaseVisionAttention(config.vision_config)
        if expert.release_cuda_norm:
            for layer in self.qwen.language_model.layers:
                layer.input_layernorm = ReleaseTextNorm(layer.input_layernorm)
                layer.post_attention_layernorm = ReleaseTextNorm(
                    layer.post_attention_layernorm
                )
                layer.self_attn.q_norm = ReleaseTextNorm(layer.self_attn.q_norm)
                layer.self_attn.k_norm = ReleaseTextNorm(layer.self_attn.k_norm)
        width = config.text_config.hidden_size
        self.query_tokens = expert.query_tokens
        for stream in ("depth", "current_video", "future_depth", "future_video"):
            self.register_parameter(
                f"{stream}_align_embs",
                nn.Parameter(torch.empty(expert.align_tokens, width)),
            )
        self.current_shared_task_proj = nn.Linear(2 * width, width)
        self.future_shared_task_proj = nn.Linear(2 * width, width)
        self._expert_config = expert
        self._sm100_weights_packed = False
        self._sm100_vision_cache: dict[tuple, tuple] = {}
        self._sm100_boundary: torch.Tensor | None = None

    def _queries(self):
        def group(tokens):
            return tokens.reshape(self.query_tokens, -1, tokens.shape[-1]).mean(dim=1)

        current = self.current_shared_task_proj(
            torch.cat(
                (group(self.depth_align_embs), group(self.current_video_align_embs)),
                dim=-1,
            )
        )
        future = self.future_shared_task_proj(
            torch.cat(
                (
                    group(self.future_depth_align_embs),
                    group(self.future_video_align_embs),
                ),
                dim=-1,
            )
        )
        return torch.cat((current, future))[None]

    def _ensure_sm100_packed_weights(self) -> None:
        if self._sm100_weights_packed:
            return
        lm = self.qwen.language_model
        for index, layer in enumerate(lm.layers):
            a = layer.self_attn
            w_qkv, _ = _pack_linears_zero_copy((a.q_proj, a.k_proj, a.v_proj))
            a._sm100_qkv_w = w_qkv
            if index + 1 < len(lm.layers):
                w_gu, _ = _pack_linears_zero_copy(
                    (layer.mlp.gate_proj, layer.mlp.up_proj)
                )
                layer.mlp._sm100_gu_w = w_gu
        self._sm100_weights_packed = True

    def _get_sm100_vision_meta(
        self,
        grid_thw_key: tuple[int, ...],
        grids: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ):
        cache_key = (grid_thw_key, device, dtype)
        cached = self._sm100_vision_cache.get(cache_key)
        if cached is not None:
            return cached
        vision = self.qwen.visual
        pos, (rope_cos, rope_sin) = _release_vision_positions(vision, grids)
        grid_t, grid_h, grid_w = grid_thw_key[0], grid_thw_key[1], grid_thw_key[2]
        merge = vision.spatial_merge_size
        llm_t, llm_h, llm_w = grid_t, grid_h // merge, grid_w // merge
        p_tokens = llm_t * llm_h * llm_w
        cam_span = max(llm_t, llm_h, llm_w)
        cam_advance = cam_span + 2
        t_idx = (
            torch.arange(llm_t, device=device)
            .view(-1, 1, 1)
            .expand(llm_t, llm_h, llm_w)
            .reshape(-1)
        )
        h_idx = (
            torch.arange(llm_h, device=device)
            .view(1, -1, 1)
            .expand(llm_t, llm_h, llm_w)
            .reshape(-1)
        )
        w_idx = (
            torch.arange(llm_w, device=device)
            .view(1, 1, -1)
            .expand(llm_t, llm_h, llm_w)
            .reshape(-1)
        )
        cam_tpl = torch.empty((3, p_tokens + 2), device=device, dtype=torch.int64)
        cam_tpl[:, 0] = 0
        cam_tpl[0, 1:-1] = t_idx + 1
        cam_tpl[1, 1:-1] = h_idx + 1
        cam_tpl[2, 1:-1] = w_idx + 1
        cam_tpl[:, -1] = cam_span + 1
        num_views = len(grid_thw_key) // 3
        longest = grid_t * grid_h * grid_w
        cu_seqlens = (
            torch.arange(num_views + 1, device=device, dtype=torch.int32) * longest
        )
        val = (
            pos.contiguous(),
            rope_cos.contiguous(),
            rope_sin.contiguous(),
            cu_seqlens,
            longest,
            cam_tpl,
            cam_advance,
            p_tokens,
        )
        self._sm100_vision_cache[cache_key] = val
        return val

    def _sm90_prefix_layers(
        self, hidden, cos, sin, mask, deepstack, img_masks, p_tokens
    ):
        from sglang.kernels.ops.diffusion import (
            lingbot_vla_qkv_qknorm_rope,
            lingbot_vla_silu_mul,
            lingbot_vla_sm90_prefix_attention,
        )

        layers = self.qwen.language_model.layers
        batch, n = mask.shape
        cameras = img_masks.shape[1]
        causal = torch.ones((n, n), device=hidden.device, dtype=torch.bool).tril()
        attention_mask = mask[:, None, :] & mask[:, :, None] & causal
        keys = torch.empty(
            (len(layers), batch, n, 8, 128), dtype=torch.float32, device=hidden.device
        )
        values = torch.empty_like(keys)
        queries = keys.new_empty((batch, 32, n, 128)).transpose(1, 2)
        cos, sin = cos.contiguous(), sin.contiguous()
        for i, layer in enumerate(layers):
            a = layer.self_attn
            qkv = F.linear(layer.input_layernorm(hidden), a._sm100_qkv_w)
            lingbot_vla_qkv_qknorm_rope(
                qkv,
                a.q_norm.weight,
                a.k_norm.weight,
                cos,
                sin,
                num_heads=32,
                num_kv_heads=8,
                head_dim=128,
                eps=a.q_norm.variance_epsilon,
                round_norm=True,
                q_out=queries,
                k_out=keys[i],
                v_out=values[i],
            )
            if i + 1 == len(layers):
                break
            attn = lingbot_vla_sm90_prefix_attention(
                queries, keys[i], values[i], attention_mask
            )
            hidden = hidden + a.o_proj(attn)
            gu = F.linear(layer.post_attention_layernorm(hidden), layer.mlp._sm100_gu_w)
            hidden = hidden + layer.mlp.down_proj(
                lingbot_vla_silu_mul(gu, round_silu=True)
            )
            if i < len(deepstack):
                ds = deepstack[i].reshape(batch, cameras, p_tokens, -1)
                framed = hidden[:, : cameras * (p_tokens + 2)].view(
                    batch, cameras, p_tokens + 2, -1
                )
                framed[:, :, 1:-1, :].add_(ds * img_masks[:, :, None, None])
        return keys, values

    def _forward_sm100_graph_body(
        self,
        images: torch.Tensor,
        img_masks: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        *,
        pos: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        longest: int,
        cam_tpl: torch.Tensor,
        cam_advance: int,
        p_tokens: int,
        sm90_lossless: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.diffusion import (
            fused_linear_gelu_tanh,
            lingbot_vla_add_rmsnorm,
            lingbot_vla_prefix_causal_gqa,
            lingbot_vla_qkv_qknorm_rope,
            lingbot_vla_silu_mul,
        )

        vision = self.qwen.visual
        x = vision.patch_embed(images.reshape(-1, images.shape[-1]))
        x = x + pos
        rope = (rope_cos, rope_sin)
        deepstack = []
        for i, block in enumerate(vision.blocks):
            block.attn._sm100_cudnn_sdpa = not sm90_lossless
            try:
                x = x + block.attn(
                    block.norm1(x),
                    cu_seqlens=cu_seqlens,
                    max_seqlen=longest,
                    position_embeddings=rope,
                )
            finally:
                block.attn._sm100_cudnn_sdpa = False
            if sm90_lossless:
                h_mlp = F.gelu(block.mlp.linear_fc1(block.norm2(x)), approximate="tanh")
            else:
                h_mlp = fused_linear_gelu_tanh(
                    block.norm2(x),
                    block.mlp.linear_fc1.weight,
                    block.mlp.linear_fc1.bias,
                )
            x = x + block.mlp.linear_fc2(h_mlp)
            if i in vision.deepstack_visual_indexes:
                deepstack.append(vision.deepstack_merger_list[len(deepstack)](x))

        image = vision.merger(x)
        batch, cameras = img_masks.shape
        image = image.reshape(batch, cameras, p_tokens, image.shape[-1])
        config = self.qwen.config
        lm = self.qwen.language_model
        if (
            self._sm100_boundary is None
            or self._sm100_boundary.device != lang_tokens.device
        ):
            self._sm100_boundary = torch.tensor(
                [config.vision_start_token_id, config.vision_end_token_id],
                device=lang_tokens.device,
                dtype=torch.int64,
            )
        start, end = (
            lm.embed_tokens(self._sm100_boundary)
            .reshape(2, 1, 1, 1, -1)
            .expand(-1, batch, cameras, -1, -1)
        )
        framed = torch.cat((start, image, end), dim=2).flatten(1, 2)
        image_mask = img_masks.repeat_interleave(p_tokens + 2, dim=1)
        queries = self._queries().expand(batch, -1, -1)
        n_queries = int(queries.shape[1])
        q_mask = torch.ones(
            (batch, n_queries), device=lang_masks.device, dtype=torch.bool
        )
        mask = torch.cat((image_mask, lang_masks, q_mask), dim=1)

        # Pure-GPU 3D MRoPE index (bit-identical to Qwen3VLModel.get_rope_index)
        prefix_cams = img_masks.long().cumsum(dim=1) - img_masks.long()
        cam_base = prefix_cams * cam_advance
        img_pos = (cam_base[None, :, :, None] + cam_tpl[:, None, None, :]).flatten(2, 3)
        tail_base = img_masks.long().sum(dim=1, keepdim=True) * cam_advance
        tail_mask = torch.cat((lang_masks, q_mask), dim=1)
        tail_pos_1d = tail_base + (tail_mask.long().cumsum(dim=1) - 1)
        position = torch.cat((img_pos, tail_pos_1d[None].expand(3, -1, -1)), dim=2)
        position = position.masked_fill(~mask[None], 1)

        hidden = torch.cat((framed, lm.embed_tokens(lang_tokens), queries), dim=1)
        cos, sin = lm.rotary_emb(position.new_empty((), dtype=torch.float32), position)
        if sm90_lossless:
            k_all, v_all = self._sm90_prefix_layers(
                hidden, cos, sin, mask, deepstack, img_masks, p_tokens
            )
            offset = position.masked_fill(~mask[None], 0).amax(dim=(0, 2)) + 1
            return k_all, v_all, mask, offset
        seqlen = int(hidden.shape[1])
        num_layers = len(lm.layers)
        num_heads = int(config.text_config.num_attention_heads)
        num_kv_heads = int(config.text_config.num_key_value_heads)
        head_dim = int(config.text_config.head_dim)

        k_all = torch.empty(
            (num_layers, batch, seqlen, num_kv_heads, head_dim),
            device=hidden.device,
            dtype=hidden.dtype,
        )
        v_all = torch.empty(
            (num_layers, batch, seqlen, num_kv_heads, head_dim),
            device=hidden.device,
            dtype=hidden.dtype,
        )
        q_buf = torch.empty(
            (batch, seqlen, num_heads, head_dim),
            device=hidden.device,
            dtype=hidden.dtype,
        )
        attn_buf = torch.empty(
            (batch, seqlen, num_heads * head_dim),
            device=hidden.device,
            dtype=hidden.dtype,
        )

        img_total = cameras * (p_tokens + 2)
        img_mask_4d = img_masks[:, :, None, None]
        x_norm = lm.layers[0].input_layernorm(hidden)
        for index, layer in enumerate(lm.layers):
            a = layer.self_attn
            qkv = F.linear(x_norm, a._sm100_qkv_w)
            lingbot_vla_qkv_qknorm_rope(
                qkv,
                a.q_norm.weight,
                a.k_norm.weight,
                cos,
                sin,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                eps=a.q_norm.variance_epsilon,
                q_out=q_buf,
                k_out=k_all[index],
                v_out=v_all[index],
            )
            if index + 1 < num_layers:
                lingbot_vla_prefix_causal_gqa(
                    q_buf, k_all[index], v_all[index], mask, out=attn_buf
                )
                o_out = a.o_proj(attn_buf)
                hidden, mlp_in = lingbot_vla_add_rmsnorm(
                    hidden,
                    o_out,
                    layer.post_attention_layernorm.weight,
                    eps=layer.post_attention_layernorm.variance_epsilon,
                )
                gu = F.linear(mlp_in, layer.mlp._sm100_gu_w)
                mlp_act = lingbot_vla_silu_mul(gu)
                mlp_out = layer.mlp.down_proj(mlp_act)
                if index < len(deepstack):
                    hidden = hidden + mlp_out
                    ds_view = deepstack[index].reshape(
                        batch, cameras, p_tokens, hidden.shape[-1]
                    )
                    framed_view = hidden[:, :img_total].view(
                        batch, cameras, p_tokens + 2, hidden.shape[-1]
                    )
                    framed_view[:, :, 1:-1, :] = (
                        framed_view[:, :, 1:-1, :] + ds_view * img_mask_4d
                    )
                    x_norm = lm.layers[index + 1].input_layernorm(hidden)
                else:
                    hidden, x_norm = lingbot_vla_add_rmsnorm(
                        hidden,
                        mlp_out,
                        lm.layers[index + 1].input_layernorm.weight,
                        eps=lm.layers[index + 1].input_layernorm.variance_epsilon,
                    )

        offset = position.masked_fill(~mask[None], 0).amax(dim=(0, 2)) + 1
        return k_all, v_all, mask, offset

    def forward(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        image_grid_thw,
        *,
        quality: str = "lossless",
    ):
        if (
            can_use_lingbot_vla_fast_path(
                images.device,
                images.dtype,
                quality,
                is_robotwin=self._expert_config.is_robotwin,
            )
            and self.qwen.config.text_config.head_dim == 128
            and self.qwen.config.vision_config.num_heads > 0
            and (
                torch.cuda.get_device_capability(images.device) != (9, 0)
                or _supports_sm90_layout(
                    self._expert_config,
                    self.qwen.config.text_config.num_attention_heads,
                    self.qwen.config.text_config.num_key_value_heads,
                )
            )
        ):
            prefix_graph, grid_thw_key = _prefix_runtime_ctx.get()
            grids = image_grid_thw.reshape(-1, 3)
            if grid_thw_key is None:
                grid_thw_key = tuple(int(v) for v in grids.reshape(-1).tolist())
            # Verify uniform camera grid across views
            n_views = len(grid_thw_key) // 3
            if n_views > 0 and all(
                grid_thw_key[3 * i : 3 * i + 3] == grid_thw_key[:3]
                for i in range(1, n_views)
            ):
                self._ensure_sm100_packed_weights()
                (
                    pos,
                    rope_cos,
                    rope_sin,
                    cu_seqlens,
                    longest,
                    cam_tpl,
                    cam_advance,
                    p_tokens,
                ) = self._get_sm100_vision_meta(
                    grid_thw_key, grids, images.device, images.dtype
                )

                sm90_lossless = (
                    quality == "lossless"
                    and torch.cuda.get_device_capability(images.device) == (9, 0)
                )

                def _run(im, im_m, lt, lm_m):
                    return self._forward_sm100_graph_body(
                        im,
                        im_m,
                        lt,
                        lm_m,
                        pos=pos,
                        rope_cos=rope_cos,
                        rope_sin=rope_sin,
                        cu_seqlens=cu_seqlens,
                        longest=longest,
                        cam_tpl=cam_tpl,
                        cam_advance=cam_advance,
                        p_tokens=p_tokens,
                        sm90_lossless=sm90_lossless,
                    )

                if prefix_graph is not None:
                    k_all, v_all, mask, offset = prefix_graph.run(
                        _run,
                        (images, img_masks, lang_tokens, lang_masks),
                        key=(quality, grid_thw_key),
                    )
                else:
                    k_all, v_all, mask, offset = _run(
                        images, img_masks, lang_tokens, lang_masks
                    )
                return _PackedKVCache(k_all, v_all), mask, offset
        # All configured views, including masked ones, use the same grid.
        grids = image_grid_thw.reshape(-1, 3)
        vision = self.qwen.visual
        x = vision.patch_embed(images.reshape(-1, images.shape[-1]))
        pos, rope = _release_vision_positions(vision, grids)
        x = x + pos
        longest = images.shape[-2]
        cu_seqlens = (
            torch.arange(grids.shape[0] + 1, device=grids.device, dtype=torch.int32)
            * longest
        )
        deepstack = []
        for i, block in enumerate(vision.blocks):
            x = block(
                x, cu_seqlens=cu_seqlens, max_seqlen=longest, position_embeddings=rope
            )
            if i in vision.deepstack_visual_indexes:
                deepstack.append(vision.deepstack_merger_list[len(deepstack)](x))
        image = vision.merger(x)
        batch, cameras = img_masks.shape
        image = image.reshape(batch, cameras, -1, image.shape[-1])
        config = self.qwen.config
        lm = self.qwen.language_model
        boundary = torch.tensor(
            [config.vision_start_token_id, config.vision_end_token_id],
            device=lang_tokens.device,
        )
        start, end = (
            lm.embed_tokens(boundary)
            .reshape(2, 1, 1, 1, -1)
            .expand(-1, batch, cameras, -1, -1)
        )
        framed = torch.cat((start, image, end), dim=2).flatten(1, 2)
        image_ids = lang_tokens.new_full(
            (batch, cameras, image.shape[2] + 2), config.image_token_id
        )
        image_ids[:, :, 0], image_ids[:, :, -1] = boundary.unbind()
        image_ids = image_ids.flatten(1)
        image_mask = img_masks.repeat_interleave(image.shape[2] + 2, dim=1)
        queries = self._queries().expand(batch, -1, -1)
        query_ids = lang_tokens.new_full(
            (batch, queries.shape[1]), config.text_config.eos_token_id
        )
        ids = torch.cat((image_ids, lang_tokens, query_ids), dim=1)
        mask = torch.cat(
            (image_mask, lang_masks, torch.ones_like(query_ids, dtype=torch.bool)),
            dim=1,
        )
        # The instruction may contain the literal Qwen image-pad token.
        visual_positions = torch.zeros_like(mask)
        visual_positions[:, : image_ids.shape[1]] = (
            image_ids == config.image_token_id
        ) & image_mask
        position, _ = self.qwen.get_rope_index(
            input_ids=ids,
            mm_token_type_ids=visual_positions.int(),
            image_grid_thw=grids[img_masks.flatten()],
            attention_mask=mask.long(),
        )
        position = position.masked_fill(~mask[None], 1)
        hidden = torch.cat((framed, lm.embed_tokens(lang_tokens), queries), dim=1)
        cos, sin = lm.rotary_emb(position.new_empty((), dtype=torch.float32), position)
        causal = torch.ones(
            (hidden.shape[1], hidden.shape[1]), device=hidden.device, dtype=torch.bool
        ).tril()
        attention_mask = mask[:, None, :] & mask[:, :, None] & causal
        active_patches = img_masks.flatten().repeat_interleave(image.shape[2])
        kv = []
        for index, layer in enumerate(lm.layers):
            a = layer.self_attn
            x = layer.input_layernorm(hidden)
            shape = (*x.shape[:2], -1, a.head_dim)
            q = a.q_norm(a.q_proj(x).view(shape))
            k = a.k_norm(a.k_proj(x).view(shape))
            v = a.v_proj(x).view(shape)
            # The released decoder promotes Q/K/V before RoPE and eager attention.
            q, k = apply_rotary_pos_emb(q.float(), k.float(), cos, sin, unsqueeze_dim=2)
            v = v.float()
            kv.append((k, v))
            if index + 1 < len(lm.layers):
                hidden = hidden + a.o_proj(
                    _attention(q, k, v, attention_mask).to(hidden.dtype)
                )
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
                if index < len(deepstack):
                    hidden[visual_positions] += deepstack[index][active_patches]
        offset = position.masked_fill(~mask[None], 0).amax(dim=(0, 2)) + 1
        return kv, mask, offset


class AdaptiveNorm(nn.Module):
    def __init__(self, width, release_cuda_norm=False):
        super().__init__()
        self.release_cuda_norm = release_cuda_norm
        self.weight = nn.Parameter(torch.ones(width))
        self.gamma = nn.Linear(width, width)
        self.beta = nn.Linear(width, width)

    def forward(self, x, time):
        if self.release_cuda_norm:
            from sglang.kernels.ops.diffusion import lingbot_vla_rmsnorm

            return lingbot_vla_rmsnorm(
                x, self.weight, 1e-6, self.gamma(time), self.beta(time)
            )
        values = x.float()
        normed = self.weight * (
            values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
        )
        gamma = self.gamma(time).float()[:, None]
        beta = self.beta(time).float()[:, None]
        return ((1 + gamma) * normed + beta).to(x.dtype)


class RoutedMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.expert_config = c
        self.top_k = c.top_k
        self.scale = c.route_scale
        self.gate = nn.Linear(c.width, c.experts, bias=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(c.experts))
        self.experts = nn.Module()
        self.shared_expert = nn.Module()
        for name in ("up_proj", "gate_proj", "down_proj"):
            fan_in, fan_out = (
                (c.expert_size, c.width)
                if name == "down_proj"
                else (c.width, c.expert_size)
            )
            self.experts.register_parameter(
                name, nn.Parameter(torch.empty(c.experts, fan_out, fan_in))
            )
            fan_in, fan_out = (
                (c.shared_size, c.width)
                if name == "down_proj"
                else (c.width, c.shared_size)
            )
            setattr(self.shared_expert, name, nn.Linear(fan_in, fan_out, bias=False))

    def forward(self, hidden, quality: str = "lossless"):
        x = hidden.flatten(0, 1)
        scores = F.linear(x.float(), self.gate.weight.float()).sigmoid()
        choice = (
            (scores + self.e_score_correction_bias).topk(self.top_k, dim=-1).indices
        )
        weights = scores.gather(1, choice)
        batched_reference = self.expert_config.is_robotwin and x.is_cuda
        if self.top_k == 4 and not batched_reference:
            # Torch 2.8 reduces four FP32 route weights in adjacent pairs.
            first, second, third, fourth = weights.unbind(-1)
            total = ((first + second) + (third + fourth)).unsqueeze(-1)
        else:
            total = weights.sum(dim=-1, keepdim=True)
        weights = (weights / (total + 1e-20) * self.scale).to(x.dtype)
        # Grouped GEMM is Base's reference, but can change RoboTwin actions.
        if self.expert_config.release_cuda_experts and (
            not self.expert_config.is_robotwin or quality_allows(quality, "high")
        ):
            from sglang.kernels.ops.diffusion import lingbot_vla_routed_experts

            routed = lingbot_vla_routed_experts(
                x,
                weights,
                choice,
                self.experts.gate_proj,
                self.experts.up_proj,
                self.experts.down_proj,
            ).to(x.dtype)
        elif batched_reference:
            routed = self._batched_experts(x, choice, weights)
        else:
            routed = self._selected_experts(x, choice, weights)
        shared = self.shared_expert
        return (
            routed + shared.down_proj(F.silu(shared.gate_proj(x)) * shared.up_proj(x))
        ).view_as(hidden)

    def _batched_experts(self, x, choice, weights):
        # The release weights the SiLU product before the down projection.
        # Keep these short, fixed-size GEMMs in FP32 until each release cast.
        experts = self.experts
        tokens = torch.arange(x.size(0), device=x.device)[:, None]
        expanded = x.expand(self.gate.out_features, -1, -1)

        def project(inputs, bank):
            kwargs = {"out_dtype": torch.float32} if x.dtype == torch.bfloat16 else {}
            return torch.bmm(inputs, bank.transpose(1, 2), **kwargs)

        gate = project(expanded, experts.gate_proj)[choice, tokens]
        up = project(expanded, experts.up_proj)[choice, tokens]
        intermediate = x.new_zeros(
            self.gate.out_features, x.size(0), experts.down_proj.size(-1)
        )
        intermediate[choice, tokens] = (F.silu(gate) * up * weights[..., None]).to(
            x.dtype
        )
        return project(intermediate, experts.down_proj).sum(0).to(x.dtype)

    def _selected_experts(self, x, choice, weights):
        # Promote one active expert at a time and retain only the selected routes.
        partial = x.new_empty((*choice.shape, x.shape[-1]), dtype=torch.float32)
        for expert_id in range(self.gate.out_features):
            rows, slots = torch.where(choice == expert_id)
            if rows.numel() == 0:
                continue
            selected = x[rows].float()
            gate = F.linear(selected, self.experts.gate_proj[expert_id].float())
            up = F.linear(selected, self.experts.up_proj[expert_id].float())
            weighted = (gate * gate.sigmoid() * up * weights[rows, slots, None]).to(
                x.dtype
            )
            partial[rows, slots] = F.linear(
                weighted.float(), self.experts.down_proj[expert_id].float()
            )
        routed = partial[:, 0]
        for slot in range(1, self.top_k):
            routed = routed + partial[:, slot]
        return routed.to(x.dtype)


class ActionLayer(nn.Module):
    def __init__(self, text, c):
        super().__init__()
        self.input_layernorm = AdaptiveNorm(c.width, c.release_cuda_norm)
        self.post_attention_layernorm = AdaptiveNorm(c.width, c.release_cuda_norm)
        self.head_dim = text.head_dim
        q_width = text.num_attention_heads * text.head_dim
        kv_width = text.num_key_value_heads * text.head_dim
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(c.width, q_width)
        self.self_attn.k_proj = nn.Linear(c.width, kv_width)
        self.self_attn.v_proj = nn.Linear(c.width, kv_width)
        self.self_attn.o_proj = nn.Linear(q_width, c.width, bias=False)
        self.mlp = RoutedMLP(c)

    def forward(self, hidden, time, kv, mask, cos, sin, quality: str):
        x = self.input_layernorm(hidden, time)
        shape = (*x.shape[:2], -1, self.head_dim)
        a = self.self_attn
        q, k = apply_rotary_pos_emb(
            a.q_proj(x).view(shape).float(),
            a.k_proj(x).view(shape).float(),
            cos,
            sin,
            unsqueeze_dim=2,
        )
        keys = torch.cat((kv[0], k), dim=1)
        values = torch.cat((kv[1], a.v_proj(x).view(shape).float()), dim=1)
        hidden = hidden + a.o_proj(_attention(q, keys, values, mask).to(hidden.dtype))
        return hidden + self.mlp(self.post_attention_layernorm(hidden, time), quality)


def _sm90_action_cache(k_all, v_all, valid, n):
    batch = valid.shape[0]
    prefix = valid.shape[1]
    suffix = torch.ones((batch, n, n), device=valid.device, dtype=torch.bool)
    suffix[:, 0, 1:] = False
    mask = torch.cat((valid[:, None].expand(-1, n, -1), suffix), dim=-1)
    # Keep the prefix immutable across steps. Only the final n slots are rewritten.
    keys = torch.empty(
        (len(k_all), batch * 8, prefix + n, 128),
        dtype=torch.float32,
        device=valid.device,
    )
    values = torch.empty_like(keys)
    for dst, src in ((keys, k_all), (values, v_all)):
        if isinstance(src, tuple):
            src = torch.stack(src)
        dst.view(len(src), batch, 8, prefix + n, 128)[:, :, :, :prefix].copy_(
            src.transpose(2, 3)
        )
    return keys, values, mask


class ActionModel(nn.Module):
    def __init__(self, config, c):
        super().__init__()
        self.layers = nn.ModuleList(
            ActionLayer(config.text_config, c)
            for _ in range(config.text_config.num_hidden_layers)
        )
        self.norm = Qwen3VLTextRMSNorm(c.width, eps=1e-6)
        if c.release_cuda_norm:
            self.norm = ReleaseTextNorm(self.norm)
        self.rotary = Qwen3VLTextRotaryEmbedding(config.text_config)
        self.state_proj = nn.Linear(c.action_dim, c.width)
        self.action_in_proj = nn.Linear(c.action_dim, c.width)
        self.action_time_mlp_in = nn.Linear(2 * c.width, c.width)
        self.action_time_mlp_out = nn.Linear(c.width, c.width)
        self.action_out_proj = nn.Linear(c.width, c.action_dim)
        self._expert_config = c
        self._num_heads = int(config.text_config.num_attention_heads)
        self._num_kv_heads = int(config.text_config.num_key_value_heads)
        self._head_dim = int(config.text_config.head_dim)
        self._sm100_weights_packed = False
        self._sm100_time_cache: dict[tuple, tuple] = {}

    def _ensure_sm100_packed_weights(self) -> None:
        if self._sm100_weights_packed:
            return
        for layer in self.layers:
            a = layer.self_attn
            w_qkv, b_qkv = _pack_linears_zero_copy((a.q_proj, a.k_proj, a.v_proj))
            a._sm100_qkv_w = w_qkv
            a._sm100_qkv_b = b_qkv
            if w_qkv.is_cuda and torch.cuda.get_device_capability(w_qkv.device) == (
                9,
                0,
            ):
                layer.mlp._sm90_gate_fp32 = layer.mlp.gate.weight.float().contiguous()
            sh = layer.mlp.shared_expert
            w_sgu, _ = _pack_linears_zero_copy((sh.gate_proj, sh.up_proj))
            sh._sm100_gu_w = w_sgu
        self._sm100_weights_packed = True

    def _get_sm100_time_cache(
        self, num_steps: int, device: torch.device, dtype: torch.dtype
    ):
        key = (num_steps, device, dtype)
        cached = self._sm100_time_cache.get(key)
        if cached is not None:
            return cached
        width = self.state_proj.out_features
        fraction = torch.linspace(0, 1, width // 2, device=device, dtype=torch.float32)
        frequency = 1 / (0.004 * (4.0 / 0.004) ** fraction) * 2 * math.pi
        dt = torch.full((), -1.0 / num_steps, device=device, dtype=dtype)
        t = torch.ones((), device=device, dtype=dtype)
        times = []
        for _ in range(num_steps):
            phase = t * frequency
            times.append(torch.cat((phase.sin(), phase.cos())).to(dtype))
            t = t + dt
        time_bank = torch.stack(times, dim=0)  # [num_steps, width]

        num_layers = len(self.layers)
        g1 = torch.empty((num_steps, num_layers, width), device=device, dtype=dtype)
        b1 = torch.empty((num_steps, num_layers, width), device=device, dtype=dtype)
        g2 = torch.empty((num_steps, num_layers, width), device=device, dtype=dtype)
        b2 = torch.empty((num_steps, num_layers, width), device=device, dtype=dtype)
        for li, layer in enumerate(self.layers):
            g1[:, li] = layer.input_layernorm.gamma(time_bank)
            b1[:, li] = layer.input_layernorm.beta(time_bank)
            g2[:, li] = layer.post_attention_layernorm.gamma(time_bank)
            b2[:, li] = layer.post_attention_layernorm.beta(time_bank)

        # Split action_time_mlp_in([action | time]) -> F.linear(action, w_act, time_bias[step])
        w_in = self.action_time_mlp_in.weight
        w_act = w_in[:, :width].contiguous()
        w_time = w_in[:, width:].contiguous()
        time_bias = F.linear(
            time_bank, w_time, self.action_time_mlp_in.bias
        ).contiguous()

        val = (
            g1.contiguous(),
            b1.contiguous(),
            g2.contiguous(),
            b2.contiguous(),
            w_act,
            time_bias,
            dt,
            time_bank,
        )
        self._sm100_time_cache[key] = val
        return val

    def _forward_sm100(
        self,
        state: torch.Tensor,
        noise: torch.Tensor,
        k_all: torch.Tensor | tuple[torch.Tensor, ...],
        v_all: torch.Tensor | tuple[torch.Tensor, ...],
        valid: torch.Tensor,
        offset: torch.Tensor,
        num_steps: int,
        *,
        sm90_lossless: bool = False,
    ) -> torch.Tensor:
        from sglang.kernels.ops.diffusion import (
            lingbot_vla_action_rope_split_gqa_attn,
            lingbot_vla_add_adaptive_rmsnorm,
            lingbot_vla_routed_experts_sm100,
            lingbot_vla_router_topk4,
            lingbot_vla_silu_mul,
        )

        self._ensure_sm100_packed_weights()
        g1, b1, g2, b2, w_act, time_bias, dt, time_bank = self._get_sm100_time_cache(
            num_steps, noise.device, noise.dtype
        )
        batch, horizon, _ = noise.shape
        n = horizon + 1
        positions = (offset.view(-1, 1) + torch.arange(n, device=noise.device)).expand(
            3, batch, -1
        )
        cos, sin = self.rotary(positions.new_empty((), dtype=torch.float32), positions)
        state_embedding = self.state_proj(state)[:, None]
        num_heads = self._num_heads
        num_kv_heads = self._num_kv_heads
        head_dim = self._head_dim
        route_scale = float(self._expert_config.route_scale)

        if sm90_lossless:
            from sglang.kernels.ops.diffusion import (
                lingbot_vla_sm90_action_attention,
                lingbot_vla_sm90_router,
            )

            k_all, v_all, mask = _sm90_action_cache(k_all, v_all, valid, n)
            cos, sin = cos.contiguous(), sin.contiguous()

        for step in range(num_steps):
            action = self.action_in_proj(noise)
            if sm90_lossless:
                # A split projection rounds separately before the action/time sum.
                time = time_bank[step].expand(batch, horizon, -1)
                projected = self.action_time_mlp_in(torch.cat((action, time), dim=-1))
            else:
                projected = F.linear(action, w_act, time_bias[step])
            action = self.action_time_mlp_out(F.silu(projected))
            hidden = torch.cat((state_embedding, action), dim=1)
            num_layers = len(self.layers)
            _, x_attn = lingbot_vla_add_adaptive_rmsnorm(
                hidden,
                None,
                self.layers[0].input_layernorm.weight,
                g1[step, 0],
                b1[step, 0],
                release_norm=sm90_lossless,
            )
            for li, layer in enumerate(self.layers):
                a = layer.self_attn
                qkv = F.linear(x_attn, a._sm100_qkv_w, a._sm100_qkv_b)
                if sm90_lossless:
                    attn_out = lingbot_vla_sm90_action_attention(
                        qkv, k_all[li], v_all[li], mask, cos, sin
                    )
                else:
                    attn_out = lingbot_vla_action_rope_split_gqa_attn(
                        qkv,
                        k_all[li],
                        v_all[li],
                        valid,
                        cos,
                        sin,
                        num_heads=num_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                    )
                o_out = a.o_proj(attn_out)
                hidden, x_mlp = lingbot_vla_add_adaptive_rmsnorm(
                    hidden,
                    o_out,
                    layer.post_attention_layernorm.weight,
                    g2[step, li],
                    b2[step, li],
                    release_norm=sm90_lossless,
                )
                mlp = layer.mlp
                x_flat = x_mlp.flatten(0, 1)
                if sm90_lossless:
                    logits = F.linear(x_flat.float(), mlp._sm90_gate_fp32)
                    choice, weights = lingbot_vla_sm90_router(
                        logits, mlp.e_score_correction_bias, route_scale
                    )
                else:
                    choice, weights = lingbot_vla_router_topk4(
                        x_flat,
                        mlp.gate.weight,
                        mlp.e_score_correction_bias,
                        route_scale,
                    )
                sh = mlp.shared_expert
                sh_gu = F.linear(x_flat, sh._sm100_gu_w)
                sh_out = sh.down_proj(
                    lingbot_vla_silu_mul(sh_gu, round_silu=sm90_lossless)
                )
                if li + 1 < num_layers:
                    next_layer = self.layers[li + 1]
                    h_flat, x_next_flat = lingbot_vla_routed_experts_sm100(
                        x_flat,
                        weights,
                        choice,
                        mlp.experts.gate_proj,
                        mlp.experts.up_proj,
                        mlp.experts.down_proj,
                        shared_out=sh_out,
                        residual=hidden.flatten(0, 1),
                        release_norm=sm90_lossless,
                        next_norm_weight=next_layer.input_layernorm.weight,
                        next_gamma=g1[step, li + 1],
                        next_beta=b1[step, li + 1],
                    )
                    hidden = h_flat.view_as(hidden)
                    x_attn = x_next_flat.view_as(hidden)
                else:
                    hidden = lingbot_vla_routed_experts_sm100(
                        x_flat,
                        weights,
                        choice,
                        mlp.experts.gate_proj,
                        mlp.experts.up_proj,
                        mlp.experts.down_proj,
                        shared_out=sh_out,
                        residual=hidden.flatten(0, 1),
                        release_norm=sm90_lossless,
                    ).view_as(hidden)
            velocity = self.action_out_proj(self.norm(hidden)[:, 1:])
            noise = noise + dt * velocity
        return noise

    def forward(self, state, noise, prefix, num_steps, quality: str):
        kv, valid, offset = prefix
        if (
            can_use_lingbot_vla_fast_path(
                noise.device,
                noise.dtype,
                quality,
                is_robotwin=self._expert_config.is_robotwin,
            )
            and self._expert_config.release_cuda_experts
            and self._expert_config.top_k == 4
            and self._head_dim == 128
            and (
                torch.cuda.get_device_capability(noise.device) != (9, 0)
                or _supports_sm90_layout(
                    self._expert_config, self._num_heads, self._num_kv_heads
                )
            )
        ):
            sm90_lossless = quality == "lossless" and torch.cuda.get_device_capability(
                noise.device
            ) == (9, 0)
            if isinstance(kv, _PackedKVCache):
                return self._forward_sm100(
                    state,
                    noise,
                    kv.k_all,
                    kv.v_all,
                    valid,
                    offset,
                    num_steps,
                    sm90_lossless=sm90_lossless,
                )
            k_list = tuple(pair[0] for pair in kv)
            v_list = tuple(pair[1] for pair in kv)
            return self._forward_sm100(
                state,
                noise,
                k_list,
                v_list,
                valid,
                offset,
                num_steps,
                sm90_lossless=sm90_lossless,
            )
        kv, valid, offset = prefix
        batch, horizon, _ = noise.shape
        n = horizon + 1
        mask = valid[:, None].expand(-1, n, -1)
        suffix_mask = torch.ones((batch, n, n), device=noise.device, dtype=torch.bool)
        suffix_mask[:, 0, 1:] = False
        mask = torch.cat((mask, suffix_mask), dim=-1)
        positions = (offset.view(-1, 1) + torch.arange(n, device=noise.device)).expand(
            3, batch, -1
        )
        cos, sin = self.rotary(positions.new_empty((), dtype=torch.float32), positions)
        fraction = torch.linspace(
            0,
            1,
            self.state_proj.out_features // 2,
            device=noise.device,
            dtype=torch.float32,
        )
        frequency = 1 / (0.004 * (4.0 / 0.004) ** fraction) * 2 * math.pi
        dt = torch.full((), -1.0 / num_steps, device=noise.device, dtype=noise.dtype)
        t = noise.new_ones(())
        state_embedding = self.state_proj(state)[:, None]
        for _ in range(num_steps):
            phase = t * frequency
            time = (
                torch.cat((phase.sin(), phase.cos()))
                .to(state.dtype)[None]
                .expand(batch, -1)
            )
            action = self.action_in_proj(noise)
            fused = torch.cat((action, time[:, None].expand(-1, horizon, -1)), dim=-1)
            action = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(fused)))
            hidden = torch.cat((state_embedding, action), dim=1)
            for layer, layer_kv in zip(self.layers, kv, strict=True):
                hidden = layer(hidden, time, layer_kv, mask, cos, sin, quality)
            velocity = self.action_out_proj(self.norm(hidden)[:, 1:])
            noise = noise + dt * velocity
            t = t + dt
        return noise
