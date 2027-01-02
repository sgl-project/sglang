# Copied and adapted from: https://github.com/Tencent-Hunyuan/Hunyuan3D-2


from __future__ import annotations

from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from tqdm import tqdm

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    can_use_hy3d_grid_fourier,
    can_use_hy3d_layernorm,
    can_use_hy3d_res_ln_proj1,
    hy3d_grid_fourier_embed,
    hy3d_head_layernorm,
    hy3d_layernorm,
    hy3d_res_layernorm,
    hy3d_res_ln_proj1,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

try:
    import sgl_fa3
except ImportError:
    sgl_fa3 = None

logger = init_logger(__name__)

# Attention backend selection
scaled_dot_product_attention = F.scaled_dot_product_attention


class CrossAttentionProcessor:
    def __call__(self, attn, q, k, v):
        out = scaled_dot_product_attention(q, k, v)
        return out


class FourierEmbedder(nn.Module):
    def __init__(
        self,
        num_freqs: int = 6,
        logspace: bool = True,
        input_dim: int = 3,
        include_input: bool = True,
        include_pi: bool = True,
    ) -> None:
        """The initialization"""

        super().__init__()

        if logspace:
            frequencies = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        else:
            frequencies = torch.linspace(
                1.0, 2.0 ** (num_freqs - 1), num_freqs, dtype=torch.float32
            )

        if include_pi:
            frequencies *= torch.pi

        self.register_buffer("frequencies", frequencies, persistent=False)
        self.include_input = include_input
        self.num_freqs = num_freqs

        self.out_dim = self.get_dims(input_dim)

    def get_dims(self, input_dim):
        temp = 1 if self.include_input or self.num_freqs == 0 else 0
        out_dim = input_dim * (self.num_freqs * 2 + temp)

        return out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward process."""

        if self.num_freqs > 0:
            embed = (x[..., None].contiguous() * self.frequencies).view(
                *x.shape[:-1], -1
            )
            if self.include_input:
                return torch.cat((x, embed.sin(), embed.cos()), dim=-1)
            else:
                return torch.cat((embed.sin(), embed.cos()), dim=-1)
        else:
            return x


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (
            x.ndim - 1
        )  # work with diff dim tensors, not just 2D ConvNets
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor

    def extra_repr(self):
        return f"drop_prob={round(self.drop_prob, 3):0.3f}"


class MLP(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        expand_ratio: int = 4,
        output_width: int = None,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.width = width
        self.c_fc = nn.Linear(width, width * expand_ratio)
        self.c_proj = nn.Linear(
            width * expand_ratio, output_width if output_width is not None else width
        )
        self.gelu = nn.GELU()
        self.drop_path = (
            DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        )

    def forward(self, x):
        return self.drop_path(self.c_proj(self.gelu(self.c_fc(x))))


class QKVMultiheadCrossAttention(nn.Module):
    def __init__(
        self,
        *,
        heads: int,
        n_data: Optional[int] = None,
        width=None,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.heads = heads
        self.q_norm = (
            norm_layer(width // heads, elementwise_affine=True, eps=1e-6)
            if qk_norm
            else nn.Identity()
        )
        self.k_norm = (
            norm_layer(width // heads, elementwise_affine=True, eps=1e-6)
            if qk_norm
            else nn.Identity()
        )

        self.attn_processor = CrossAttentionProcessor()

    def forward(self, q, kv):
        _, n_ctx, _ = q.shape
        bs, n_data, width = kv.shape
        attn_ch = width // self.heads // 2
        q = q.view(bs, n_ctx, self.heads, -1)
        kv = kv.view(bs, n_data, self.heads, -1)
        k, v = torch.split(kv, attn_ch, dim=-1)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k, v = map(
            lambda t: rearrange(t, "b n h d -> b h n d", h=self.heads), (q, k, v)
        )
        out = self.attn_processor(self, q, k, v)
        out = out.transpose(1, 2).reshape(bs, n_ctx, -1)
        return out


class MultiheadCrossAttention(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        heads: int,
        qkv_bias: bool = True,
        n_data: Optional[int] = None,
        data_width: Optional[int] = None,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
    ):
        super().__init__()
        self.width = width
        self.heads = heads
        self.data_width = width if data_width is None else data_width
        self.c_q = nn.Linear(width, width, bias=qkv_bias)
        self.c_kv = nn.Linear(self.data_width, width * 2, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = QKVMultiheadCrossAttention(
            heads=heads,
            n_data=n_data,
            width=width,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
        )

    def forward(self, x, data):
        x = self.c_q(x)
        data = self.c_kv(data)
        x = self.attention(x, data)
        x = self.c_proj(x)
        return x


class ResidualCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        n_data: Optional[int] = None,
        width: int,
        heads: int,
        mlp_expand_ratio: int = 4,
        data_width: Optional[int] = None,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
    ):
        super().__init__()

        if data_width is None:
            data_width = width

        self.attn = MultiheadCrossAttention(
            n_data=n_data,
            width=width,
            heads=heads,
            data_width=data_width,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
        )
        self.ln_1 = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.ln_2 = norm_layer(data_width, elementwise_affine=True, eps=1e-6)
        self.ln_3 = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.mlp = MLP(width=width, expand_ratio=mlp_expand_ratio)

    def forward(self, x: torch.Tensor, data: torch.Tensor):
        x = x + self.attn(self.ln_1(x), self.ln_2(data))
        x = x + self.mlp(self.ln_3(x))
        return x


class QKVMultiheadAttention(nn.Module):
    def __init__(
        self,
        *,
        heads: int,
        n_ctx: int,
        width=None,
        qk_norm=False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.heads = heads
        self.q_norm = (
            norm_layer(width // heads, elementwise_affine=True, eps=1e-6)
            if qk_norm
            else nn.Identity()
        )
        self.k_norm = (
            norm_layer(width // heads, elementwise_affine=True, eps=1e-6)
            if qk_norm
            else nn.Identity()
        )

    def forward(self, qkv):
        bs, n_ctx, width = qkv.shape
        attn_ch = width // self.heads // 3
        qkv = qkv.view(bs, n_ctx, self.heads, -1)
        q, k, v = torch.split(qkv, attn_ch, dim=-1)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q, k, v = map(
            lambda t: rearrange(t, "b n h d -> b h n d", h=self.heads), (q, k, v)
        )
        out = (
            scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bs, n_ctx, -1)
        )
        return out


class MultiheadAttention(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        heads: int,
        qkv_bias: bool,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.width = width
        self.heads = heads
        self.c_qkv = nn.Linear(width, width * 3, bias=qkv_bias)
        self.c_proj = nn.Linear(width, width)
        self.attention = QKVMultiheadAttention(
            heads=heads,
            n_ctx=n_ctx,
            width=width,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
        )
        self.drop_path = (
            DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        )

    def forward(self, x):
        x = self.c_qkv(x)
        x = self.attention(x)
        x = self.drop_path(self.c_proj(x))
        return x


class ResidualAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        heads: int,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.attn = MultiheadAttention(
            n_ctx=n_ctx,
            width=width,
            heads=heads,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            qk_norm=qk_norm,
            drop_path_rate=drop_path_rate,
        )
        self.ln_1 = norm_layer(width, elementwise_affine=True, eps=1e-6)
        self.mlp = MLP(width=width, drop_path_rate=drop_path_rate)
        self.ln_2 = norm_layer(width, elementwise_affine=True, eps=1e-6)

    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        *,
        n_ctx: int,
        width: int,
        layers: int,
        heads: int,
        qkv_bias: bool = True,
        norm_layer=nn.LayerNorm,
        qk_norm: bool = False,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList(
            [
                ResidualAttentionBlock(
                    n_ctx=n_ctx,
                    width=width,
                    heads=heads,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    qk_norm=qk_norm,
                    drop_path_rate=drop_path_rate,
                )
                for _ in range(layers)
            ]
        )

    def forward(self, x: torch.Tensor):
        for block in self.resblocks:
            x = block(x)
        return x


class CrossAttentionDecoder(nn.Module):
    def __init__(
        self,
        *,
        num_latents: int,
        out_channels: int,
        fourier_embedder: FourierEmbedder,
        width: int,
        heads: int,
        mlp_expand_ratio: int = 4,
        downsample_ratio: int = 1,
        enable_ln_post: bool = True,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        label_type: str = "binary",
    ):
        super().__init__()

        self.enable_ln_post = enable_ln_post
        self.fourier_embedder = fourier_embedder
        self.downsample_ratio = downsample_ratio
        self.query_proj = nn.Linear(self.fourier_embedder.out_dim, width)
        if self.downsample_ratio != 1:
            self.latents_proj = nn.Linear(width * downsample_ratio, width)
        if self.enable_ln_post == False:
            qk_norm = False
        self.cross_attn_decoder = ResidualCrossAttentionBlock(
            n_data=num_latents,
            width=width,
            mlp_expand_ratio=mlp_expand_ratio,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
        )

        if self.enable_ln_post:
            self.ln_post = nn.LayerNorm(width)
        self.output_proj = nn.Linear(width, out_channels)

    def _can_use_fast_volume_decode(self, latents: torch.Tensor) -> bool:
        if not (
            latents.is_cuda
            and latents.dtype == torch.float16
            and latents.ndim == 3
            and latents.shape[0] == 1
            and not torch.compiler.is_compiling()
            and self.query_proj.weight.dtype == torch.float16
            and isinstance(self.output_proj, nn.Linear)
            and self.output_proj.out_features == 1
            and self.cross_attn_decoder.attn.width == 1024
            and self.cross_attn_decoder.attn.heads == 16
            and self.cross_attn_decoder.attn.attention.heads == 16
            and can_use_hy3d_grid_fourier(
                self.fourier_embedder.frequencies,
                self.fourier_embedder.num_freqs,
                self.fourier_embedder.include_input,
                latents.dtype,
                latents.device,
            )
        ):
            return False
        cab = self.cross_attn_decoder
        attn_m = cab.attn.attention
        if not (
            isinstance(cab.ln_1, nn.LayerNorm)
            and cab.ln_1.weight is not None
            and cab.ln_1.bias is not None
            and isinstance(cab.ln_3, nn.LayerNorm)
            and cab.ln_3.weight is not None
            and cab.ln_3.bias is not None
            and can_use_hy3d_layernorm(latents, cab.ln_1.weight, cab.ln_1.bias)
            and can_use_hy3d_layernorm(latents, cab.ln_3.weight, cab.ln_3.bias)
        ):
            return False
        if isinstance(attn_m.q_norm, nn.LayerNorm):
            if not (
                attn_m.q_norm.weight is not None
                and attn_m.q_norm.bias is not None
                and attn_m.q_norm.weight.is_cuda
                and attn_m.q_norm.bias.is_cuda
                and attn_m.q_norm.weight.dtype == torch.float16
                and attn_m.q_norm.bias.dtype == torch.float16
                and attn_m.q_norm.weight.shape == (64,)
                and attn_m.q_norm.bias.shape == (64,)
                and attn_m.q_norm.weight.is_contiguous()
                and attn_m.q_norm.bias.is_contiguous()
                and attn_m.q_norm.weight.data_ptr() % 8 == 0
                and attn_m.q_norm.bias.data_ptr() % 8 == 0
            ):
                return False
        elif not isinstance(attn_m.q_norm, nn.Identity):
            return False
        ln_post_w = None
        ln_post_b = None
        if self.enable_ln_post:
            if not (
                isinstance(self.ln_post, nn.LayerNorm)
                and self.ln_post.weight is not None
                and self.ln_post.bias is not None
            ):
                return False
            ln_post_w = self.ln_post.weight
            ln_post_b = self.ln_post.bias
        return can_use_hy3d_res_ln_proj1(
            latents, latents, self.output_proj.weight, ln_post_w, ln_post_b
        )

    def _prepare_fast_kv(
        self, latents: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        if self.downsample_ratio != 1:
            latents = self.latents_proj(latents)
        cab = self.cross_attn_decoder
        data = cab.ln_2(latents)
        kv = cab.attn.c_kv(data)
        bs, n_data, width = kv.shape
        heads = cab.attn.attention.heads
        head_dim = width // heads // 2
        kv = kv.view(bs, n_data, heads, 2 * head_dim)
        k, v = torch.split(kv, head_dim, dim=-1)
        k = cab.attn.attention.k_norm(k)
        use_fa3 = sgl_fa3 is not None and current_arch().is_sm(9, 0) and head_dim <= 256
        if use_fa3:
            # FA3 varlen layout: [N_kv, H, D] contiguous
            k_out = k.squeeze(0).contiguous()
            v_out = v.squeeze(0).contiguous()
        else:
            # PyTorch SDPA layout: [B, H, N_kv, D] contiguous
            k_out = k.transpose(1, 2).contiguous()
            v_out = v.transpose(1, 2).contiguous()
        return k_out, v_out, use_fa3

    @torch.no_grad()
    def forward_fast_volume_grid(
        self,
        latents: torch.Tensor,
        grid_size: list[int],
        bbox_min: np.ndarray,
        bbox_max: np.ndarray,
        num_chunks: int,
        enable_pbar: bool = False,
    ) -> torch.Tensor:
        device = latents.device
        gx, gy, gz = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
        total_pts = gx * gy * gz
        step = (
            float(bbox_max[0] - bbox_min[0]) / max(gx - 1, 1),
            float(bbox_max[1] - bbox_min[1]) / max(gy - 1, 1),
            float(bbox_max[2] - bbox_min[2]) / max(gz - 1, 1),
        )
        bmin = (float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2]))
        gsize = (gx, gy, gz)

        # Adaptive chunk size: 98304 reduces launches with bounded scratch memory
        chunk_sz = (
            max(int(num_chunks), 98304) if num_chunks <= 98304 else int(num_chunks)
        )
        chunk_sz = min(chunk_sz, total_pts)

        k_pre, v_pre, use_fa3 = self._prepare_fast_kv(latents)
        n_kv = k_pre.shape[0] if use_fa3 else k_pre.shape[2]
        cu_k = (
            torch.tensor([0, n_kv], device=device, dtype=torch.int32)
            if use_fa3
            else None
        )

        cab = self.cross_attn_decoder
        attn = cab.attn
        attn_m = attn.attention
        has_q_norm = isinstance(attn_m.q_norm, nn.LayerNorm)
        heads = attn_m.heads
        head_dim = attn.width // heads
        mlp = cab.mlp
        out_bias = (
            float(self.output_proj.bias.item())
            if self.output_proj.bias is not None
            else 0.0
        )
        ln_post_w = self.ln_post.weight if self.enable_ln_post else None
        ln_post_b = self.ln_post.bias if self.enable_ln_post else None
        ln_post_eps = self.ln_post.eps if self.enable_ln_post else 1e-5

        freqs_f32 = self.fourier_embedder.frequencies.to(
            dtype=torch.float32
        ).contiguous()
        grid_logits = torch.empty((1, total_pts), device=device, dtype=torch.float32)

        # Reusable scratch buffers for full-size chunks (zero per-chunk alloc overhead!)
        fe_buf = torch.empty(
            (chunk_sz, self.fourier_embedder.out_dim),
            device=device,
            dtype=torch.float16,
        )
        ln1_buf = torch.empty(
            (chunk_sz, attn.width), device=device, dtype=torch.float16
        )
        qn_buf = (
            torch.empty((chunk_sz, heads, head_dim), device=device, dtype=torch.float16)
            if has_q_norm
            else None
        )
        res_buf = torch.empty(
            (chunk_sz, attn.width), device=device, dtype=torch.float16
        )
        ln3_buf = torch.empty(
            (chunk_sz, attn.width), device=device, dtype=torch.float16
        )
        cu_q_full = (
            torch.tensor([0, chunk_sz], device=device, dtype=torch.int32)
            if use_fa3
            else None
        )

        for start in tqdm(
            range(0, total_pts, chunk_sz),
            desc="Volume Decoding",
            disable=not enable_pbar,
        ):
            n = min(chunk_sz, total_pts - start)
            is_full = n == chunk_sz
            fe_out = hy3d_grid_fourier_embed(
                freqs_f32,
                start,
                n,
                gsize,
                bmin,
                step,
                out=fe_buf if is_full else None,
            )
            x = self.query_proj(fe_out)  # [n, 1024]
            x_ln1 = hy3d_layernorm(
                x,
                cab.ln_1.weight,
                cab.ln_1.bias,
                cab.ln_1.eps,
                out=ln1_buf if is_full else None,
            )
            q = attn.c_q(x_ln1).view(n, heads, head_dim)
            if has_q_norm:
                q = hy3d_head_layernorm(
                    q,
                    attn_m.q_norm.weight,
                    attn_m.q_norm.bias,
                    attn_m.q_norm.eps,
                    out=qn_buf if is_full else None,
                )
            if use_fa3:
                cu_q = (
                    cu_q_full
                    if is_full
                    else torch.tensor([0, n], device=device, dtype=torch.int32)
                )
                attn_out = sgl_fa3.flash_attn_varlen_func(
                    q,
                    k_pre,
                    v_pre,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    max_seqlen_q=n,
                    max_seqlen_k=n_kv,
                    causal=False,
                ).view(n, attn.width)
            else:
                q_t = q.unsqueeze(0).transpose(1, 2)
                attn_out = (
                    F.scaled_dot_product_attention(q_t, k_pre, v_pre)
                    .transpose(1, 2)
                    .reshape(n, attn.width)
                )
            attn_out = attn.c_proj(attn_out)
            x, x_ln3 = hy3d_res_layernorm(
                x,
                attn_out,
                cab.ln_3.weight,
                cab.ln_3.bias,
                cab.ln_3.eps,
                res_out=res_buf if is_full else None,
                norm_out=ln3_buf if is_full else None,
            )
            mlp_out = mlp.c_proj(mlp.gelu(mlp.c_fc(x_ln3)))
            hy3d_res_ln_proj1(
                x,
                mlp_out,
                self.output_proj.weight,
                out_bias,
                grid_logits[0, start : start + n],
                ln_weight=ln_post_w,
                ln_bias=ln_post_b,
                eps=ln_post_eps,
            )

        return grid_logits.view((1, gx, gy, gz))

    def forward(self, queries=None, query_embeddings=None, latents=None):
        if query_embeddings is None:
            fourier_out = self.fourier_embedder(queries)
            query_embeddings = self.query_proj(fourier_out.to(latents.dtype))

        if self.downsample_ratio != 1:
            latents = self.latents_proj(latents)

        x = self.cross_attn_decoder(query_embeddings, latents)

        if self.enable_ln_post:
            x = self.ln_post(x)

        occ = self.output_proj(x)
        return occ


def generate_dense_grid_points(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    octree_resolution: int,
    indexing: str = "ij",
):
    length = bbox_max - bbox_min
    num_cells = octree_resolution

    x = np.linspace(bbox_min[0], bbox_max[0], int(num_cells) + 1, dtype=np.float32)
    y = np.linspace(bbox_min[1], bbox_max[1], int(num_cells) + 1, dtype=np.float32)
    z = np.linspace(bbox_min[2], bbox_max[2], int(num_cells) + 1, dtype=np.float32)
    [xs, ys, zs] = np.meshgrid(x, y, z, indexing=indexing)
    xyz = np.stack((xs, ys, zs), axis=-1)
    grid_size = [int(num_cells) + 1, int(num_cells) + 1, int(num_cells) + 1]

    return xyz, grid_size, length


class VanillaVolumeDecoder:
    """Standard volume decoder using dense grid evaluation."""

    @torch.no_grad()
    def __call__(
        self,
        latents: torch.FloatTensor,
        geo_decoder: Callable,
        bounds: Union[Tuple[float], List[float], float] = 1.01,
        num_chunks: int = 10000,
        octree_resolution: int = None,
        enable_pbar: bool = True,
        **kwargs,
    ):
        device = latents.device
        dtype = latents.dtype
        batch_size = latents.shape[0]

        if isinstance(bounds, float):
            bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]

        bbox_min, bbox_max = np.array(bounds[0:3]), np.array(bounds[3:6])
        grid_size = [int(octree_resolution) + 1] * 3
        if isinstance(
            geo_decoder, CrossAttentionDecoder
        ) and geo_decoder._can_use_fast_volume_decode(latents):
            return geo_decoder.forward_fast_volume_grid(
                latents,
                grid_size=grid_size,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                num_chunks=num_chunks,
                enable_pbar=enable_pbar,
            )

        x = np.linspace(bbox_min[0], bbox_max[0], grid_size[0], dtype=np.float32)
        y = np.linspace(bbox_min[1], bbox_max[1], grid_size[1], dtype=np.float32)
        z = np.linspace(bbox_min[2], bbox_max[2], grid_size[2], dtype=np.float32)
        x = torch.from_numpy(x).to(device, dtype=dtype)
        y = torch.from_numpy(y).to(device, dtype=dtype)
        z = torch.from_numpy(z).to(device, dtype=dtype)
        xs, ys, zs = torch.meshgrid(x, y, z, indexing="ij")
        xyz_samples = torch.stack((xs, ys, zs), dim=-1).reshape(-1, 3)

        batch_logits = []
        for start in tqdm(
            range(0, xyz_samples.shape[0], num_chunks),
            desc="Volume Decoding",
            disable=not enable_pbar,
        ):
            chunk_queries = xyz_samples[start : start + num_chunks, :]
            chunk_queries = repeat(chunk_queries, "p c -> b p c", b=batch_size)
            logits = geo_decoder(queries=chunk_queries, latents=latents)
            batch_logits.append(logits)

        grid_logits = torch.cat(batch_logits, dim=1)
        grid_logits = grid_logits.view((batch_size, *grid_size)).float()

        return grid_logits


class Latent2MeshOutput:
    """Container for mesh output from VAE decoder."""

    def __init__(self, mesh_v=None, mesh_f=None):
        self.mesh_v = mesh_v
        self.mesh_f = mesh_f


def center_vertices(vertices):
    """Translate vertices so bounding box is centered at zero."""
    vert_min = vertices.min(dim=0)[0]
    vert_max = vertices.max(dim=0)[0]
    vert_center = 0.5 * (vert_min + vert_max)
    return vertices - vert_center


class SurfaceExtractor:
    """Base class for surface extraction algorithms."""

    def _compute_box_stat(
        self, bounds: Union[Tuple[float], List[float], float], octree_resolution: int
    ):
        if isinstance(bounds, float):
            bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]

        bbox_min, bbox_max = np.array(bounds[0:3]), np.array(bounds[3:6])
        bbox_size = bbox_max - bbox_min
        grid_size = [
            int(octree_resolution) + 1,
            int(octree_resolution) + 1,
            int(octree_resolution) + 1,
        ]
        return grid_size, bbox_min, bbox_size

    def run(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, grid_logits, **kwargs):
        outputs = []
        for i in range(grid_logits.shape[0]):
            try:
                vertices, faces = self.run(grid_logits[i], **kwargs)
                vertices = vertices.astype(np.float32)
                faces = np.ascontiguousarray(faces)
                outputs.append(Latent2MeshOutput(mesh_v=vertices, mesh_f=faces))
            except Exception:
                import traceback

                traceback.print_exc()
                outputs.append(None)
        return outputs


class MCSurfaceExtractor(SurfaceExtractor):
    """Marching Cubes surface extractor."""

    @staticmethod
    def _tight_active_slice(
        grid_logit: torch.Tensor, mc_level: float
    ) -> tuple[torch.Tensor, np.ndarray] | None:
        # Every Marching Cubes surface crossing touches a voxel on BOTH sides of
        # mc_level, so cropping to the minority side's bounding box padded by +-2
        # voxels produces bit-identical vertices and faces while skipping empty
        # exterior space during both D2H copy and CPU Lewiner marching cubes.
        if grid_logit.ndim != 3:
            return None
        above = grid_logit >= mc_level
        n_above = int(above.sum().item())
        total = grid_logit.numel()
        if n_above == 0 or n_above == total:
            return None
        mask = above if n_above <= total - n_above else ~above
        gx, gy, gz = grid_logit.shape
        x_any = mask.any(dim=(1, 2))
        y_any = mask.any(dim=(0, 2))
        z_any = mask.any(dim=(0, 1))
        xs = torch.nonzero(x_any, as_tuple=False)
        ys = torch.nonzero(y_any, as_tuple=False)
        zs = torch.nonzero(z_any, as_tuple=False)
        if xs.numel() == 0 or ys.numel() == 0 or zs.numel() == 0:
            return None
        x0 = max(int(xs[0].item()) - 2, 0)
        x1 = min(int(xs[-1].item()) + 3, gx)
        y0 = max(int(ys[0].item()) - 2, 0)
        y1 = min(int(ys[-1].item()) + 3, gy)
        z0 = max(int(zs[0].item()) - 2, 0)
        z1 = min(int(zs[-1].item()) + 3, gz)
        if (x1 - x0) * (y1 - y0) * (z1 - z0) >= int(total * 0.92):
            return None
        sub = grid_logit[x0:x1, y0:y1, z0:z1].contiguous()
        offset = np.array([x0, y0, z0], dtype=np.float32)
        return sub, offset

    def run(self, grid_logit, *, mc_level, bounds, octree_resolution, **kwargs):
        from skimage import measure

        cropped = self._tight_active_slice(grid_logit, mc_level)
        if cropped is not None:
            sub_grid, offset = cropped
            vertices, faces, normals, _ = measure.marching_cubes(
                sub_grid.cpu().numpy(), mc_level, method="lewiner"
            )
            vertices = vertices + offset
        else:
            vertices, faces, normals, _ = measure.marching_cubes(
                grid_logit.cpu().numpy(), mc_level, method="lewiner"
            )
        grid_size, bbox_min, bbox_size = self._compute_box_stat(
            bounds, octree_resolution
        )
        vertices = vertices / grid_size * bbox_size + bbox_min
        return vertices, faces


class DMCSurfaceExtractor(SurfaceExtractor):
    """Differentiable Marching Cubes surface extractor."""

    def run(self, grid_logit, *, octree_resolution, **kwargs):
        device = grid_logit.device
        if not hasattr(self, "dmc"):
            try:
                from diso import DiffDMC

                self.dmc = DiffDMC(dtype=torch.float32).to(device)
            except ImportError:
                raise ImportError(
                    "Please install diso via `pip install diso`, or set mc_algo to 'mc'"
                )
        sdf = -grid_logit / octree_resolution
        sdf = sdf.to(torch.float32).contiguous()
        verts, faces = self.dmc(sdf, deform=None, return_quads=False, normalize=True)
        verts = center_vertices(verts)
        vertices = verts.detach().cpu().numpy()
        faces = faces.detach().cpu().numpy()[:, ::-1]
        return vertices, faces


SurfaceExtractors = {
    "mc": MCSurfaceExtractor,
    "dmc": DMCSurfaceExtractor,
}


class VectsetVAE(nn.Module, LayerwiseOffloadableModuleMixin):
    """Base VAE class for vector set encoding."""

    layerwise_offload_dit_group_enabled = False
    layer_names = ["transformer.resblocks"]

    def __init__(self, volume_decoder=None, surface_extractor=None):
        super().__init__()
        if volume_decoder is None:
            volume_decoder = VanillaVolumeDecoder()
        if surface_extractor is None:
            surface_extractor = MCSurfaceExtractor()
        self.volume_decoder = volume_decoder
        self.surface_extractor = surface_extractor

    def latents2mesh(self, latents: torch.FloatTensor, **kwargs):
        """Convert latents to mesh."""
        grid_logits = self.volume_decoder(latents, self.geo_decoder, **kwargs)
        outputs = self.surface_extractor(grid_logits, **kwargs)
        return outputs


class ShapeVAE(VectsetVAE):
    """Shape VAE for 3D mesh generation from latent codes."""

    _aliases = ["hy3dgen.shapegen.models.ShapeVAE"]

    def __init__(
        self,
        *,
        num_latents: int,
        embed_dim: int,
        width: int,
        heads: int,
        num_decoder_layers: int,
        num_encoder_layers: int = 8,
        pc_size: int = 5120,
        pc_sharpedge_size: int = 5120,
        point_feats: int = 3,
        downsample_ratio: int = 20,
        geo_decoder_downsample_ratio: int = 1,
        geo_decoder_mlp_expand_ratio: int = 4,
        geo_decoder_ln_post: bool = True,
        num_freqs: int = 8,
        include_pi: bool = True,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        label_type: str = "binary",
        drop_path_rate: float = 0.0,
        scale_factor: float = 1.0,
        use_ln_post: bool = True,
        ckpt_path=None,
    ):
        super().__init__()
        self.geo_decoder_ln_post = geo_decoder_ln_post
        self.downsample_ratio = downsample_ratio

        self.fourier_embedder = FourierEmbedder(
            num_freqs=num_freqs, include_pi=include_pi
        )

        self.post_kl = nn.Linear(embed_dim, width)

        self.transformer = Transformer(
            n_ctx=num_latents,
            width=width,
            layers=num_decoder_layers,
            heads=heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            drop_path_rate=drop_path_rate,
        )

        self.geo_decoder = CrossAttentionDecoder(
            fourier_embedder=self.fourier_embedder,
            out_channels=1,
            num_latents=num_latents,
            mlp_expand_ratio=geo_decoder_mlp_expand_ratio,
            downsample_ratio=geo_decoder_downsample_ratio,
            enable_ln_post=self.geo_decoder_ln_post,
            width=width // geo_decoder_downsample_ratio,
            heads=heads // geo_decoder_downsample_ratio,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            label_type=label_type,
        )

        self.scale_factor = scale_factor
        self.latent_shape = (num_latents, embed_dim)

    def forward(self, latents):
        latents = self.post_kl(latents)
        latents = self.transformer(latents)
        return latents

    def decode(self, latents):
        """Decode latents to features."""
        latents = self.post_kl(latents)
        latents = self.transformer(latents)
        return latents


# Entry class for model registry
EntryClass = ShapeVAE
