# SPDX-License-Identifier: Apache-2.0
# ViT3D video and 2D image decoders for the MiniMax H3 visual VAE.
from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils import logging

from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate
from sglang.multimodal_gen.runtime.platforms import current_platform

from .base_module import RotaryEmbeddingND, TransformerBlock, _scaled_residual_add
from .fused_decoder import block_forward, can_use_fused_decoder, finish
from .vit_utils import create_token_ids, prepare_rotary_pos_emb

logger = logging.get_logger(__name__)


def _linear_with_module_dtype(linear, tensor, out_dtype=None):
    weight = getattr(linear, "weight", None)
    target_dtype = getattr(weight, "dtype", tensor.dtype)
    output = linear(tensor.to(target_dtype))
    if out_dtype is not None and output.dtype != out_dtype:
        output = output.to(out_dtype)
    return output


def _autocast_disabled(tensor: torch.Tensor):
    return (
        torch.autocast(tensor.device.type, enabled=False)
        if tensor.device.type in ("cuda", "npu")
        else nullcontext()
    )


def _fused_blocks_available(blocks, hidden_states) -> bool:
    if not (current_platform.is_cuda() or current_platform.is_rocm()):
        return False
    if (
        not hidden_states.is_cuda
        or hidden_states.dim() != 3
        or hidden_states.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or len(blocks) == 0
        or hidden_states.shape[-1] > 4096
    ):
        return False
    dim = hidden_states.shape[-1]
    for block in blocks:
        if type(block) is not TransformerBlock or not block.use_scale:
            return False
        norm1, norm2 = block.norm1, block.norm2
        if not isinstance(norm1, nn.RMSNorm) or not isinstance(norm2, nn.RMSNorm):
            return False
        if (
            norm1.weight is None
            or norm2.weight is None
            # offloaded parameters are placeholders until the block's pre-hook
            or norm1.normalized_shape != (dim,)
            or norm2.normalized_shape != (dim,)
        ):
            return False
    return True


_FUSED_BLOCKS_LOGGED = False


def _run_fused_transformer_blocks(blocks, hidden_states, rotary_pos_emb):
    global _FUSED_BLOCKS_LOGGED

    if not _FUSED_BLOCKS_LOGGED:
        _FUSED_BLOCKS_LOGGED = True
        logger.info(
            "MiniMax H3 video VAE decoder fuses each scaled residual add into the next RMSNorm"
        )
    # attn.to_qkv and ff.w1 take the normed rows straight into an autocast
    # linear; storing them in its dtype skips a cast kernel (same rounding).
    # Measured on ROCm only.
    linear_dtype = None
    if (
        current_platform.is_rocm()
        and hidden_states.is_cuda
        and torch.is_autocast_enabled("cuda")
    ):
        linear_dtype = torch.get_autocast_dtype("cuda")
        if linear_dtype not in (torch.float16, torch.bfloat16):
            linear_dtype = None
    pending = None
    pending_scale = None
    for block in blocks:
        hidden_states, pending, pending_scale = block(
            hidden_states,
            rotary_pos_emb,
            fused_norm=True,
            pending=pending,
            pending_scale=pending_scale,
            out_dtype=linear_dtype,
        )
    return _scaled_residual_add(hidden_states, pending, pending_scale)


def _expand_rotary_batch(rotary_pos_emb, batch: int):
    """Broadcast a batch-1 rotary cache across stacked spatial tiles."""
    cos, sin, *extra = rotary_pos_emb
    if cos.shape[0] == batch:
        return rotary_pos_emb
    if cos.shape[0] != 1:
        raise ValueError(
            f"MiniMax H3 VAE rotary cache batch must be 1 or {batch}, got {cos.shape[0]}"
        )
    return (
        cos.expand(batch, -1, -1, -1),
        sin.expand(batch, -1, -1, -1),
        *extra,
    )


def _pack_tensors_3d(tensors, patch_size, patch_size_t):
    batch_size, num_channels_tensors, temporal, height, width = tensors.shape

    tensors = tensors.view(
        batch_size,
        num_channels_tensors,
        temporal // patch_size_t,
        patch_size_t,
        height // patch_size,
        patch_size,
        width // patch_size,
        patch_size,
    )
    tensors = tensors.permute(0, 2, 4, 6, 1, 3, 5, 7)
    tensors = tensors.reshape(
        batch_size,
        (temporal // patch_size_t) * (height // patch_size) * (width // patch_size),
        num_channels_tensors * patch_size_t * patch_size * patch_size,
    )
    return tensors


def _unpack_tensors_3d(tensors, patch_size, patch_size_t, temporal, height, width):
    batch_size, num_patches, channels = tensors.shape
    num_channels_tensors = channels // (patch_size_t * patch_size * patch_size)

    tensors = tensors.view(
        batch_size,
        temporal // patch_size_t,
        height // patch_size,
        width // patch_size,
        num_channels_tensors,
        patch_size_t,
        patch_size,
        patch_size,
    )
    tensors = tensors.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    tensors = tensors.reshape(batch_size, num_channels_tensors, temporal, height, width)
    return tensors


class ViTBase(ModelMixin, ConfigMixin):
    """Base class for ViT Encoder and Decoder with common functionality."""

    _no_split_modules = ["TransformerBlock"]
    # Set by minimax_h3_vae_cuda_opt at load and enabled per request by the
    # decode stage from the quality tier; the fused residual add + RMSNorm is not
    # bit-exact, so None (or "exact") keeps the unfused blocks.
    _sgl_gate: VaeFastPathGate | None = None

    def _init_weights(self):
        def basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        self.apply(basic_init)

    def init_mask_config(self, dim, is_3d=False):
        self._mask_dim = dim
        self._mask_is_3d = is_3d
        self.register_buffer("mask_token", torch.zeros(1, 1, dim))

    def set_mask_config(self, mask_config):
        self.mask_prob = mask_config.get("mask_prob", 0.0)
        self.mask_enabled = self.mask_prob > 0
        self.mask_style = mask_config.get("mask_style", "replace")
        if self.mask_enabled and self.mask_style == "drop" and self.mask_prob < 1.0:
            logger.warning("mask_style='drop' with mask_prob < 1.0")
        if self._mask_is_3d:
            self.temporal_scale_range = mask_config.get(
                "temporal_scale_range", (0.3, 0.5)
            )
            self.spatial_scale_range = mask_config.get(
                "spatial_scale_range", (0.1, 0.25)
            )
            self.min_mask_ratio = mask_config.get("min_mask_ratio", 0.75)
            self.max_mask_ratio = mask_config.get("max_mask_ratio", 0.95)
        else:
            self.spatial_scale_range = mask_config.get(
                "spatial_scale_range", (0.15, 0.15)
            )
            self.min_mask_ratio = mask_config.get("min_mask_ratio", 0.5)
            self.max_mask_ratio = mask_config.get("max_mask_ratio", 0.75)
        self.aspect_ratio_range = mask_config.get("aspect_ratio_range", (0.75, 1.5))
        self.max_retries = mask_config.get("max_retries", 100)
        if self.mask_enabled and "mask_token" in self._buffers:
            del self._buffers["mask_token"]
            self.mask_token = nn.Parameter(torch.randn(1, 1, self._mask_dim) * 0.02)

    def init_suffix_tokens(self, dim, num_register_tokens, has_cls_token=True):
        self.num_register_tokens = num_register_tokens
        if num_register_tokens > 0:
            self.register_tokens = nn.Parameter(
                torch.randn(1, num_register_tokens, dim) * 0.02
            )
        else:
            self.register_tokens = None
        if has_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def apply_mask_preprocess(self, hidden_states, img_ids, patch_dims, num_suffix):
        if self.training and self.mask_enabled:
            raise NotImplementedError(
                "mask modeling is not supported in this inference-only bundle"
            )
        return hidden_states, img_ids

    def forward_transformer_blocks(self, hidden_states, rotary_pos_emb):
        if (
            self._sgl_gate is not None
            and self._sgl_gate.enabled
            and _fused_blocks_available(self.transformer_blocks, hidden_states)
        ):
            return _run_fused_transformer_blocks(
                self.transformer_blocks, hidden_states, rotary_pos_emb
            )
        for block in self.transformer_blocks:
            hidden_states = block(hidden_states, rotary_pos_emb)
        return hidden_states

    def apply_mask_postprocess(self, hidden_states, num_patches):
        if self.training and self.mask_enabled and self.mask_style == "drop":
            raise NotImplementedError(
                "mask modeling is not supported in this inference-only bundle"
            )
        return hidden_states


class ViT3DDecoder(ViTBase):
    """Vision Transformer Video Decoder using TransformerBlock."""

    # Trailing latent axes that receive RoPE token ids.
    _rope_n_dim = 3

    @register_to_config
    def __init__(
        self,
        patch_size: int = 16,
        patch_size_t: int = 4,
        t_causal: bool = False,
        in_channels: int = 16,
        out_channels: int = 3,
        num_layers: int = 24,
        heads: int = 16,
        dim_head: int = 64,
        norm_type: str = "layer_norm",
        norm_affine: bool = True,
        qk_norm_type: str = None,
        qk_norm_affine: bool = False,
        ffn_activation_fn: str = "gelu",
        ffn_use_gated: bool = False,
        rope_theta: float = 100.0,
        rope_dim_ratio: float = 1.0,
        bias: bool = True,
        eps: float = 1e-5,
        num_register_tokens: int = 4,
        mask_config: dict = {},
        **kwargs,
    ):
        super().__init__()

        if t_causal:
            raise ValueError("MiniMax H3's released ViT decoder is non-causal")

        dim = heads * dim_head
        rope_apply_dim = int(dim_head * rope_dim_ratio)

        self.pos_embed = RotaryEmbeddingND(
            rope_apply_dim, rope_theta, n_dim=self._rope_n_dim, use_angle=True
        )

        self.x_embedder = nn.Linear(in_channels, dim)

        self.init_suffix_tokens(dim, num_register_tokens, has_cls_token=False)

        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    heads=heads,
                    dim_head=dim_head,
                    rotary_dim=rope_apply_dim,
                    norm_type=norm_type,
                    norm_affine=norm_affine,
                    qk_norm_type=qk_norm_type,
                    qk_norm_affine=qk_norm_affine,
                    ffn_activation_fn=ffn_activation_fn,
                    ffn_use_gated=ffn_use_gated,
                    bias=bias,
                    eps=eps,
                    **kwargs,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm_out = nn.LayerNorm(dim, elementwise_affine=norm_affine, eps=eps)
        patch_dim = out_channels * patch_size_t * patch_size * patch_size
        self.proj_out = nn.Linear(dim, patch_dim)

        self.init_mask_config(dim, is_3d=True)
        self.set_mask_config(mask_config)

        self._rotary_pos_emb_cache = None
        self._autocast_linear_dtype = None
        # Set by fp8.install_fp8_block_linears: the block linears are FP8, and
        # the block layout lets fused_decoder run them on the fused producers.
        self.fp8_installed = False
        self.fused_decoder_ready = False
        # fp16 unit weight that makes the fused RMSNorm+RoPE kernel the
        # weightless Q/K norm of the fused FP8 blocks.
        self._fused_qk_weight = None

        if len(kwargs) > 0 and (not dist.is_initialized() or dist.get_rank() == 0):
            logger.warning(f"Unused kwargs: {kwargs}")

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._rotary_pos_emb_cache = None
        self._autocast_linear_dtype = None
        self._fused_qk_weight = None
        return result

    def prepare_autocast_linear_weights(self, dtype: torch.dtype) -> int:
        """Keep decoder-block linear weights in their autocast compute dtype.

        PyTorch autocast does not cache casts for these frozen parameters, so
        tiled decode otherwise converts every FP32 weight and bias once per
        block invocation.  Persisting the rounded values is numerically
        equivalent to the per-call autocast conversion.  The embedding and
        output projections stay FP32 because their calls explicitly disable
        autocast.
        """

        if self.fp8_installed:
            if dtype != torch.float16:
                raise ValueError("The FP8 decoder requires FP16 autocast")
            return 0

        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"MiniMax H3 decoder autocast weights require fp16 or bf16, got {dtype}"
            )
        if self._autocast_linear_dtype == dtype:
            return 0

        converted = 0
        for block in self.transformer_blocks:
            for linear in (
                block.attn.to_qkv,
                block.attn.to_out,
                block.ff.w1,
                block.ff.w2,
            ):
                if linear.weight.dtype != dtype:
                    linear.to(dtype=dtype)
                    converted += 1
        self._autocast_linear_dtype = dtype
        return converted

    def _qk_unit_weight(self, device: torch.device) -> torch.Tensor:
        weight = self._fused_qk_weight
        if weight is None or weight.device != device:
            # The packed FP8 QKV GEMM output is fp16, so the Q/K norm weight is too.
            weight = torch.ones(
                self.config.dim_head, dtype=torch.float16, device=device
            )
            self._fused_qk_weight = weight
        return weight

    def _run_blocks(self, hidden_states, rotary_pos_emb):
        if can_use_fused_decoder(self, hidden_states, rotary_pos_emb):
            qk_weight = self._qk_unit_weight(hidden_states.device)
            for block in self.transformer_blocks:
                hidden_states = block_forward(
                    block, hidden_states, rotary_pos_emb, qk_weight
                )
            return finish(hidden_states, self.norm_out)
        hidden_states = self.forward_transformer_blocks(hidden_states, rotary_pos_emb)
        return self.norm_out(hidden_states)

    def _pack_latents(self, x: torch.Tensor) -> torch.Tensor:
        return _pack_tensors_3d(x, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, latent_T, latent_H, latent_W = x.shape
        patch_size = self.config.patch_size
        patch_size_t = self.config.patch_size_t
        num_suffix = 1 + self.num_register_tokens

        hidden_states = self._pack_latents(x)
        latent_size = (latent_T, latent_H, latent_W)

        with _autocast_disabled(hidden_states):
            hidden_states = _linear_with_module_dtype(
                self.x_embedder, hidden_states, hidden_states.dtype
            )

        num_patches = hidden_states.shape[1]

        tokens = [hidden_states]

        if self.register_tokens is not None:
            register_tokens = self.register_tokens.expand(B, -1, -1)
            tokens.append(register_tokens)

        cls_token = torch.zeros_like(hidden_states[:, 0:1, :])
        tokens.append(cls_token)
        hidden_states = torch.cat(tokens, dim=1)

        patch_dims = [latent_T, latent_H, latent_W]
        rotary_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if x.device.type in ("cuda", "npu")
            and torch.is_autocast_enabled(x.device.type)
            else hidden_states.dtype
        )
        cache_enabled = (
            not self.training
            and not self.mask_enabled
            and not torch.compiler.is_compiling()
        )
        cache_key = (
            B,
            latent_T,
            latent_H,
            latent_W,
            num_suffix,
            x.device,
            x.dtype,
            rotary_dtype,
        )
        cache_record = self._rotary_pos_emb_cache if cache_enabled else None
        cache_hit = cache_record is not None and cache_record[0] == cache_key
        if cache_hit:
            img_ids = cache_record[1]
        else:
            id_dims = latent_size[len(latent_size) - self._rope_n_dim :]
            img_ids = create_token_ids(id_dims, x.device, x.dtype).expand(B, -1, -1)
            suffix_ids = torch.zeros(
                (B, num_suffix, self._rope_n_dim), device=x.device, dtype=img_ids.dtype
            )
            img_ids = torch.cat([img_ids, suffix_ids], dim=1)

        hidden_states, img_ids = self.apply_mask_preprocess(
            hidden_states, img_ids, patch_dims, num_suffix
        )
        cache_img_ids = img_ids

        if cache_hit:
            rotary_pos_emb = cache_record[2]
        else:
            # Every stacked tile has the same coordinates, so one rotary
            # table is broadcast across the batch. That keeps the fused
            # NeoX kernel, which indexes a single sequence, on the batched path.
            rotary_pos_emb = prepare_rotary_pos_emb(
                self.pos_embed(img_ids[:1]),
                dtype=rotary_dtype,
                batch=B,
            )
            if B > 1:
                rotary_pos_emb = _expand_rotary_batch(rotary_pos_emb, B)
            if cache_enabled:
                self._rotary_pos_emb_cache = (
                    cache_key,
                    cache_img_ids,
                    rotary_pos_emb,
                )

        hidden_states = self._run_blocks(hidden_states, rotary_pos_emb)

        hidden_states = self.apply_mask_postprocess(hidden_states, num_patches)

        with _autocast_disabled(hidden_states):
            output = _linear_with_module_dtype(
                self.proj_out, hidden_states, hidden_states.dtype
            )

        output = output[:, :num_patches, :]

        video_t = latent_size[0] * patch_size_t
        video_h = latent_size[1] * patch_size
        video_w = latent_size[2] * patch_size
        output = _unpack_tensors_3d(
            output, patch_size, patch_size_t, video_t, video_h, video_w
        )

        return output


class ViT2DDecoder(ViT3DDecoder):
    """2D image decoder on the shared ViT3D stack.

    Build with ``patch_size_t=1``. Tokens carry 2D (H, W) RoPE ids; forward
    maps BCHW latents to BCHW pixels.
    """

    _rope_n_dim = 2

    def _pack_latents(self, x: torch.Tensor) -> torch.Tensor:
        # Contiguous tokens: the low-precision x_embedder GEMM's rounding
        # depends on the input strides.
        return super()._pack_latents(x).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or self.config.patch_size_t != 1:
            raise ValueError("ViT2DDecoder decodes BCHW latents with patch_size_t=1")
        return super().forward(x.unsqueeze(2)).squeeze(2)
