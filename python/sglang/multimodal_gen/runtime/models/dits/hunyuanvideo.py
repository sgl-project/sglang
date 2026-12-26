# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    HUNYUAN_QKNORM,
    BitExactFusionGate,
    can_use_linear_gelu,
    fused_linear_gelu_tanh,
    hunyuan_qkv_qknorm_rope_pack,
    hunyuan_qkv_rope_pack,
    tensors_equal,
    try_hunyuan_qknorm,
)
from sglang.multimodal_gen.configs.models.dits import (
    HunyuanVideo15Config,
    HunyuanVideoConfig,
)
from sglang.multimodal_gen.configs.models.fsdp import (
    is_double_block,
    is_refiner_block,
    is_single_block,
    is_txt_in,
)
from sglang.multimodal_gen.runtime.distributed import divide, get_tp_world_size
from sglang.multimodal_gen.runtime.distributed.communication_op import (
    sequence_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ring_parallel_world_size,
    get_sp_parallel_rank,
    get_sp_world_size,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    SpShard,
    tail_attn_meta,
)
from sglang.multimodal_gen.runtime.layers.attention import (
    LocalAttention,
    USPAttention,
)
from sglang.multimodal_gen.runtime.layers.elementwise import MulAdd
from sglang.multimodal_gen.runtime.layers.layernorm import (
    LayerNormScaleShift,
    RMSNorm,
    ScaleResidualLayerNormScaleShift,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA
from sglang.multimodal_gen.runtime.layers.mlp import MLP
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    NDRotaryEmbedding,
    _apply_rotary_emb,
    get_rotary_pos_embed,
)
from sglang.multimodal_gen.runtime.layers.visual_embedding import (
    ModulateProjection,
    PatchEmbed,
    TimestepEmbedder,
    unpatchify,
)
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_HUNYUAN_QKV_PACK = BitExactFusionGate("HunyuanVideo QKV RoPE pack", per_signature=True)
_HUNYUAN_QKV_PACK_SIGS = _HUNYUAN_QKV_PACK.verified_sigs
assert _HUNYUAN_QKV_PACK_SIGS is not None


def _hunyuan_qknorm(
    site: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    fused = try_hunyuan_qknorm(
        site,
        q,
        k,
        q_norm.weight,
        k_norm.weight,
        q_norm.variance_epsilon,
    )
    if fused is not None:
        return fused
    return q_norm(q.contiguous()).to(q), k_norm(k.contiguous()).to(k)


def _try_hunyuan_qknorm_rope_pack(
    site: nn.Module,
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    img_q_norm: RMSNorm,
    img_k_norm: RMSNorm,
    txt_q_norm: RMSNorm,
    txt_k_norm: RMSNorm,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse Q/K per-head RMSNorm, image RoPE, and QKV pack under HUNYUAN_QKNORM."""
    eps = img_q_norm.variance_epsilon
    if not (
        HUNYUAN_QKNORM.is_enabled(site)
        and not torch.compiler.is_compiling()
        and img_q.is_cuda
        and img_q.dtype == torch.bfloat16
        and img_q.shape[-1] <= 128
        and img_q.shape[-1] % 2 == 0
        and img_q.shape[1] + txt_q.shape[1] > 0
        and img_k_norm.variance_epsilon == eps
        and txt_q_norm.variance_epsilon == eps
        and txt_k_norm.variance_epsilon == eps
        and all(
            t.is_cuda and t.dtype == torch.bfloat16 and t.stride(-1) == 1
            for t in (img_q, img_k, img_v, txt_q, txt_k, txt_v)
        )
        and all(
            w.is_cuda
            and w.dtype in (torch.bfloat16, torch.float32)
            and w.stride(0) == 1
            for w in (
                img_q_norm.weight,
                img_k_norm.weight,
                txt_q_norm.weight,
                txt_k_norm.weight,
            )
        )
    ):
        return None
    if img_q.shape[1] > 0 and not (
        cos.is_cuda
        and sin.is_cuda
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
        and cos.device == img_q.device
        and sin.device == img_q.device
    ):
        return None
    return hunyuan_qkv_qknorm_rope_pack(
        img_q,
        img_k,
        img_v,
        txt_q,
        txt_k,
        txt_v,
        img_q_norm.weight,
        img_k_norm.weight,
        txt_q_norm.weight,
        txt_k_norm.weight,
        cos,
        sin,
        eps=eps,
    )


class HunyuanMLP(MLP):
    """Hunyuan MLP with a quality-gated cublasLt GELU epilogue."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        FUSED_LINEAR_GELU.mark(self, "fc_in")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if FUSED_LINEAR_GELU.is_enabled(self) and can_use_linear_gelu(self.fc_in, x):
            x = fused_linear_gelu_tanh(x, self.fc_in.weight, self.fc_in.bias)
        else:
            x, _ = self.fc_in(x)
            x = self.act(x)
        x, _ = self.fc_out(x)
        return x


def _hunyuan_pack_qkv(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply image RoPE and pack image/text QKV in one bit-exact kernel."""
    if torch.compiler.is_compiling():
        return _hunyuan_pack_qkv_reference(
            img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
        )
    sig = (
        img_q.dtype,
        img_q.device,
        img_q.shape[0],
        img_q.shape[2],
        img_q.shape[3],
        tuple(img_q.stride()[2:]),
        tuple(txt_q.stride()[2:]),
        cos.dtype,
        sin.dtype,
    )
    verified = sig in _HUNYUAN_QKV_PACK_SIGS
    can_attempt = (
        not _HUNYUAN_QKV_PACK.disabled
        and img_q.shape[1] > 0
        and txt_q.shape[1] > 0
        and img_q.is_cuda
        and img_q.dtype == torch.bfloat16
        and img_q.shape[-1] <= 128
        and img_q.shape[-1] % 2 == 0
        and all(x.stride(-1) == 1 for x in (img_q, img_k, img_v, txt_q, txt_k, txt_v))
        and (verified or not torch.cuda.is_current_stream_capturing())
    )
    if not can_attempt:
        return _hunyuan_pack_qkv_reference(
            img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
        )
    try:
        out = hunyuan_qkv_rope_pack(img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin)
    except Exception as exc:
        _HUNYUAN_QKV_PACK.on_exception(exc, logger=logger)
        return _hunyuan_pack_qkv_reference(
            img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
        )
    if verified:
        return out
    return _HUNYUAN_QKV_PACK.accept_or_fallback(
        out,
        _hunyuan_pack_qkv_reference(img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin),
        sig=sig,
        equal=tensors_equal,
        logger=logger,
    )


def _hunyuan_pack_qkv_reference(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.cat(
            (_apply_rotary_emb(img_q, cos, sin, is_neox_style=False), txt_q),
            dim=1,
        ),
        torch.cat(
            (_apply_rotary_emb(img_k, cos, sin, is_neox_style=False), txt_k),
            dim=1,
        ),
        torch.cat((img_v, txt_v), dim=1),
    )


class MMDoubleStreamBlock(nn.Module):
    """
    A multimodal DiT block with separate modulation for text and image/video,
    using distributed attention and linear layers.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        mlp_ratio: float,
        dtype: torch.dtype | None = None,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()

        self.num_attention_heads = num_attention_heads
        tp_size = get_tp_world_size()
        self.local_num_attention_heads = divide(num_attention_heads, tp_size)
        head_dim = hidden_size // num_attention_heads
        mlp_hidden_dim = int(hidden_size * mlp_ratio)

        # Image modulation components
        self.img_mod = ModulateProjection(
            hidden_size,
            factor=6,
            act_layer="silu",
            dtype=dtype,
            prefix=f"{prefix}.img_mod",
        )

        # Fused operations for image stream
        self.img_attn_norm = LayerNormScaleShift(
            hidden_size, elementwise_affine=False, dtype=dtype
        )
        self.img_prev_residual_attn_norm = ScaleResidualLayerNormScaleShift(
            hidden_size, elementwise_affine=False, dtype=dtype
        )
        self.img_attn_residual_mlp_norm = ScaleResidualLayerNormScaleShift(
            hidden_size, elementwise_affine=False, dtype=dtype
        )
        self.img_mlp_residual = MulAdd()

        # Image attention components
        self.img_attn_qkv = MergedColumnParallelLinear(
            hidden_size,
            [hidden_size] * 3,
            bias=True,
            gather_output=False,
            params_dtype=dtype,
            prefix=f"{prefix}.img_attn_qkv",
            quant_config=quant_config,
        )

        self.img_attn_q_norm = RMSNorm(head_dim, eps=1e-6, dtype=dtype)
        self.img_attn_k_norm = RMSNorm(head_dim, eps=1e-6, dtype=dtype)

        self.img_attn_proj = RowParallelLinear(
            hidden_size,
            hidden_size,
            bias=True,
            input_is_parallel=True,
            params_dtype=dtype,
            prefix=f"{prefix}.img_attn_proj",
            quant_config=quant_config,
        )

        self.img_mlp = HunyuanMLP(
            hidden_size,
            mlp_hidden_dim,
            bias=True,
            dtype=dtype,
            prefix=f"{prefix}.img_mlp",
            quant_config=quant_config,
        )

        # Text modulation components
        self.txt_mod = ModulateProjection(
            hidden_size,
            factor=6,
            act_layer="silu",
            dtype=dtype,
            prefix=f"{prefix}.txt_mod",
        )

        # Fused operations for text stream
        self.txt_attn_norm = LayerNormScaleShift(
            hidden_size, elementwise_affine=False, dtype=dtype
        )
        self.txt_prev_residual_attn_norm = ScaleResidualLayerNormScaleShift(
            hidden_size, elementwise_affine=False, dtype=dtype
        )
        self.txt_attn_residual_mlp_norm = ScaleResidualLayerNormScaleShift(
            hidden_size, elementwise_affine=False, dtype=dtype
        )
        self.txt_mlp_residual = MulAdd()

        # Text attention components
        self.txt_attn_qkv = MergedColumnParallelLinear(
            hidden_size,
            [hidden_size] * 3,
            bias=True,
            gather_output=False,
            params_dtype=dtype,
            prefix=f"{prefix}.txt_attn_qkv",
            quant_config=quant_config,
        )

        # QK norm layers for text
        self.txt_attn_q_norm = RMSNorm(head_dim, eps=1e-6, dtype=dtype)
        self.txt_attn_k_norm = RMSNorm(head_dim, eps=1e-6, dtype=dtype)

        self.txt_attn_proj = RowParallelLinear(
            hidden_size,
            hidden_size,
            bias=True,
            input_is_parallel=True,
            params_dtype=dtype,
            prefix=f"{prefix}.txt_attn_proj",
            quant_config=quant_config,
        )

        self.txt_mlp = HunyuanMLP(
            hidden_size,
            mlp_hidden_dim,
            bias=True,
            dtype=dtype,
            prefix=f"{prefix}.txt_mlp",
            quant_config=quant_config,
        )

        self.attn = USPAttention(
            num_heads=self.local_num_attention_heads,
            global_num_heads=num_attention_heads,
            head_size=head_dim,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            prefix=f"{prefix}.attn",
        )
        HUNYUAN_QKNORM.mark(self)

    @property
    def chains_residual(self) -> bool:
        """Whether the MLP residual (MulAdd) and next attn_norm fuse bit-identically."""
        hidden_size = self.img_attn_norm.norm.normalized_shape[0]
        return (
            hidden_size % 256 == 0
            and hidden_size <= 8192
            and all(
                op._forward_method == op.forward_cuda
                for op in (
                    self.img_mlp_residual,
                    self.img_attn_norm,
                    self.img_prev_residual_attn_norm,
                    self.txt_mlp_residual,
                    self.txt_attn_norm,
                    self.txt_prev_residual_attn_norm,
                )
            )
        )

    def _empty_stream_qkv(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, _, hidden_size = x.shape
        device_type = x.device.type
        empty = x.new_empty(
            batch_size,
            0,
            self.local_num_attention_heads,
            hidden_size // self.num_attention_heads,
            dtype=(
                torch.get_autocast_dtype(device_type)
                if torch.is_autocast_enabled(device_type)
                else x.dtype
            ),
        )
        return empty, empty, empty

    def _stream_qkv_raw(
        self,
        x: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
        attn_norm: LayerNormScaleShift,
        prev_residual_norm: ScaleResidualLayerNormScaleShift,
        attn_qkv: MergedColumnParallelLinear,
        pending_residual: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Raw (pre-QKNorm) Q, K, V and updated residual stream for one stream."""
        batch_size, seq_len, _ = x.shape
        if seq_len == 0:
            q, k, v = self._empty_stream_qkv(x)
            return q, k, v, x
        if pending_residual is not None:
            prev_out, prev_gate = pending_residual
            x_norm, x = prev_residual_norm(x, prev_out, prev_gate, shift, scale)
        else:
            x_norm = attn_norm(x, shift, scale)
        qkv, _ = attn_qkv(x_norm)
        qkv = qkv.view(batch_size, seq_len, 3, self.local_num_attention_heads, -1)
        return qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], x

    def _stream_qkv(self, x, shift, scale, attn_norm, attn_qkv, q_norm, k_norm):
        """Q, K, V of one stream; a sequence-parallel rank may hold no rows of it."""
        batch_size, seq_len, _ = x.shape
        if seq_len == 0:
            return MMDoubleStreamBlock._empty_stream_qkv(self, x)
        qkv, _ = attn_qkv(attn_norm(x, shift, scale))
        qkv = qkv.view(batch_size, seq_len, 3, self.local_num_attention_heads, -1)
        q, k = _hunyuan_qknorm(self, qkv[:, :, 0], qkv[:, :, 1], q_norm, k_norm)
        return q, k, qkv[:, :, 2]

    @staticmethod
    def _stream_out(
        x,
        attn,
        attn_gate,
        mlp_shift,
        mlp_scale,
        mlp_gate,
        attn_proj,
        residual_mlp_norm,
        mlp,
        mlp_residual,
        defer_residual: bool = False,
    ):
        """Attention projection, gated residual and MLP of one stream."""
        if x.shape[1] == 0:
            return (x, None) if defer_residual else x
        attn_out, _ = attn_proj(attn.reshape(*x.shape[:2], -1))
        mlp_input, residual = residual_mlp_norm(
            x, attn_out, attn_gate, mlp_shift, mlp_scale
        )
        mlp_out = mlp(mlp_input)
        if defer_residual:
            return residual, (mlp_out, mlp_gate)
        return mlp_residual(mlp_out, mlp_gate, residual)

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        vec: torch.Tensor,
        freqs_cis: tuple,
        txt_is_sharded: bool = False,
        seq_lens: list[int] | None = None,
        joint_attn_kwargs: dict | None = None,
        pending_img_residual: tuple[torch.Tensor, torch.Tensor] | None = None,
        pending_txt_residual: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_residual: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[
            torch.Tensor,
            torch.Tensor,
            tuple[torch.Tensor, torch.Tensor] | None,
            tuple[torch.Tensor, torch.Tensor] | None,
        ]
    ):
        # Process modulation vectors
        img_mod_outputs = self.img_mod(vec)
        (
            img_attn_shift,
            img_attn_scale,
            img_attn_gate,
            img_mlp_shift,
            img_mlp_scale,
            img_mlp_gate,
        ) = torch.chunk(img_mod_outputs, 6, dim=-1)

        txt_mod_outputs = self.txt_mod(vec)
        (
            txt_attn_shift,
            txt_attn_scale,
            txt_attn_gate,
            txt_mlp_shift,
            txt_mlp_scale,
            txt_mlp_gate,
        ) = torch.chunk(txt_mod_outputs, 6, dim=-1)

        img_q_raw, img_k_raw, img_v, img = self._stream_qkv_raw(
            img,
            img_attn_shift,
            img_attn_scale,
            self.img_attn_norm,
            self.img_prev_residual_attn_norm,
            self.img_attn_qkv,
            pending_residual=pending_img_residual,
        )
        txt_q_raw, txt_k_raw, txt_v, txt = self._stream_qkv_raw(
            txt,
            txt_attn_shift,
            txt_attn_scale,
            self.txt_attn_norm,
            self.txt_prev_residual_attn_norm,
            self.txt_attn_qkv,
            pending_residual=pending_txt_residual,
        )
        image_seq_len, text_seq_len = img.shape[1], txt.shape[1]

        cos, sin = freqs_cis
        packed = _try_hunyuan_qknorm_rope_pack(
            self,
            img_q_raw,
            img_k_raw,
            img_v,
            txt_q_raw,
            txt_k_raw,
            txt_v,
            self.img_attn_q_norm,
            self.img_attn_k_norm,
            self.txt_attn_q_norm,
            self.txt_attn_k_norm,
            cos,
            sin,
        )
        if packed is not None:
            q, k, v = packed
        else:
            if image_seq_len > 0:
                img_q, img_k = _hunyuan_qknorm(
                    self,
                    img_q_raw,
                    img_k_raw,
                    self.img_attn_q_norm,
                    self.img_attn_k_norm,
                )
            else:
                img_q, img_k = img_q_raw, img_k_raw
            if text_seq_len > 0:
                txt_q, txt_k = _hunyuan_qknorm(
                    self,
                    txt_q_raw,
                    txt_k_raw,
                    self.txt_attn_q_norm,
                    self.txt_attn_k_norm,
                )
            else:
                txt_q, txt_k = txt_q_raw, txt_k_raw
            q, k, v = _hunyuan_pack_qkv(
                img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
            )

        # Run distributed attention
        if joint_attn_kwargs is not None:
            # both streams are already split across SP ranks by the caller
            attn = self.attn(q, k, v, **joint_attn_kwargs)
        elif txt_is_sharded:
            attn = self.attn(
                q,
                k,
                v,
                seq_lens=seq_lens,
            )
        else:
            attn = self.attn(
                q,
                k,
                v,
                num_replicated_suffix=text_seq_len,
            )
        img_attn, txt_attn = attn.split([image_seq_len, text_seq_len], dim=1)
        img_res = self._stream_out(
            img,
            img_attn,
            img_attn_gate,
            img_mlp_shift,
            img_mlp_scale,
            img_mlp_gate,
            self.img_attn_proj,
            self.img_attn_residual_mlp_norm,
            self.img_mlp,
            self.img_mlp_residual,
            defer_residual=defer_residual,
        )
        txt_res = self._stream_out(
            txt,
            txt_attn,
            txt_attn_gate,
            txt_mlp_shift,
            txt_mlp_scale,
            txt_mlp_gate,
            self.txt_attn_proj,
            self.txt_attn_residual_mlp_norm,
            self.txt_mlp,
            self.txt_mlp_residual,
            defer_residual=defer_residual,
        )
        if defer_residual:
            img_out, next_img_pending = img_res
            txt_out, next_txt_pending = txt_res
            return img_out, txt_out, next_img_pending, next_txt_pending

        return img_res, txt_res


class MMSingleStreamBlock(nn.Module):
    """
    A DiT block with parallel linear layers using distributed attention
    and tensor parallelism.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        mlp_ratio: float = 4.0,
        dtype: torch.dtype | None = None,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        prefix: str = "",
        quant_config: QuantizationConfig | None = None,
        linear_prefix: str | None = None,
    ):
        super().__init__()
        # ``prefix`` numbers attention layers across double and single blocks;
        # quantization looks linears up by their module path, ``linear_prefix``.
        attn_prefix, prefix = prefix, linear_prefix or prefix

        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        tp_size = get_tp_world_size()
        self.local_num_attention_heads = divide(num_attention_heads, tp_size)
        head_dim = hidden_size // num_attention_heads
        self.head_dim = head_dim
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp_hidden_dim = mlp_hidden_dim
        self.local_mlp_hidden_dim = divide(mlp_hidden_dim, tp_size)

        # Combined QKV and MLP input projection
        self.linear1 = MergedColumnParallelLinear(
            hidden_size,
            [hidden_size] * 3 + [mlp_hidden_dim],
            bias=True,
            gather_output=False,
            params_dtype=dtype,
            prefix=f"{prefix}.linear1",
            quant_config=quant_config,
        )

        # Combined projection and MLP output
        self.linear2 = RowParallelLinear(
            hidden_size + mlp_hidden_dim,
            hidden_size,
            input_sizes=[hidden_size, mlp_hidden_dim],
            bias=True,
            input_is_parallel=True,
            params_dtype=dtype,
            prefix=f"{prefix}.linear2",
            quant_config=quant_config,
        )

        # QK norm layers
        self.q_norm = RMSNorm(head_dim, eps=1e-6, dtype=dtype)
        self.k_norm = RMSNorm(head_dim, eps=1e-6, dtype=dtype)

        # Fused operations with better naming
        self.input_norm_scale_shift = LayerNormScaleShift(
            hidden_size,
            eps=1e-6,
            elementwise_affine=False,
            dtype=dtype,
        )
        self.prev_residual_input_norm = ScaleResidualLayerNormScaleShift(
            hidden_size,
            eps=1e-6,
            elementwise_affine=False,
            dtype=dtype,
        )
        self.output_residual = MulAdd()

        # Activation function
        self.mlp_act = nn.GELU(approximate="tanh")

        # Modulation
        self.modulation = ModulateProjection(
            hidden_size,
            factor=3,
            act_layer="silu",
            dtype=dtype,
            prefix=f"{prefix}.modulation",
        )

        self.attn = USPAttention(
            num_heads=self.local_num_attention_heads,
            global_num_heads=num_attention_heads,
            head_size=head_dim,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            prefix=f"{attn_prefix}.attn",
        )
        HUNYUAN_QKNORM.mark(self)
        FUSED_LINEAR_GELU.mark(self, "linear1")

    @property
    def chains_residual(self) -> bool:
        """Whether output_residual and next input_norm_scale_shift fuse bit-identically."""
        return (
            self.hidden_size % 256 == 0
            and self.hidden_size <= 8192
            and all(
                op._forward_method == op.forward_cuda
                for op in (
                    self.output_residual,
                    self.input_norm_scale_shift,
                    self.prev_residual_input_norm,
                )
            )
        )

    def _can_use_split_linear_path(self, x_mod: torch.Tensor) -> bool:
        """Whether split linear1 (qkv + cublasLt gelubias) and split linear2 addmm apply."""
        if not (
            FUSED_LINEAR_GELU.is_enabled(self)
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and x_mod.numel() > 0
            and can_use_linear_gelu(self.linear1, x_mod)
        ):
            return False
        l1 = self.linear1
        l2 = self.linear2
        if getattr(l1, "skip_bias_add", False) or getattr(l1, "gather_output", False):
            return False
        if isinstance(l2, BaseLayerWithLoRA) and l2.lora_active:
            return False
        if (
            type(getattr(l2, "quant_method", None)) is not UnquantizedLinearMethod
            or getattr(l2, "skip_bias_add", False)
            or not getattr(l2, "input_is_parallel", False)
        ):
            return False
        w1 = getattr(l1, "weight", None)
        b1 = getattr(l1, "bias", None)
        w2 = getattr(l2, "weight", None)
        b2 = getattr(l2, "bias", None)
        local_attn_dim = self.local_num_attention_heads * self.head_dim
        local_qkv_dim = 3 * local_attn_dim
        if (
            w1 is None
            or b1 is None
            or w2 is None
            or not w2.is_cuda
            or w1.ndim != 2
            or w2.ndim != 2
            or w1.shape[0] != local_qkv_dim + self.local_mlp_hidden_dim
            or w1.shape[1] != x_mod.shape[-1]
            or b1.shape[0] != w1.shape[0]
            or w2.dtype != x_mod.dtype
            or w2.shape[1] != local_attn_dim + self.local_mlp_hidden_dim
        ):
            return False
        return b2 is None or (b2.is_cuda and b2.dtype == x_mod.dtype)

    def forward(
        self,
        x: torch.Tensor,
        vec: torch.Tensor,
        txt_len: int,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        txt_is_sharded: bool = False,
        seq_lens: list[int] | None = None,
        pending_residual: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # Process modulation
        mod_shift, mod_scale, mod_gate = self.modulation(vec).chunk(3, dim=-1)

        # Apply pre-norm and modulation using fused operation (or fuse previous residual)
        if pending_residual is not None:
            prev_output, prev_gate = pending_residual
            x_mod, x = self.prev_residual_input_norm(
                x, prev_output, prev_gate, mod_shift, mod_scale
            )
        else:
            x_mod = self.input_norm_scale_shift(x, mod_shift, mod_scale)

        local_attn_dim = self.local_num_attention_heads * self.head_dim
        local_qkv_dim = 3 * local_attn_dim
        use_split_linear = self._can_use_split_linear_path(x_mod)
        if use_split_linear:
            # Compute only QKV before attention so MLP hidden states are not live
            # across peak attention memory, and defer MLP up-projection to cublasLt
            # fused linear+GELU right before the in-place addmm linear2 accumulation.
            w1 = self.linear1.weight
            b1 = self.linear1.bias
            qkv = F.linear(x_mod, w1[:local_qkv_dim], b1[:local_qkv_dim])
            mlp = None
        else:
            # Get combined projections
            linear1_out, _ = self.linear1(x_mod)
            # Split into QKV and MLP parts
            qkv, mlp = torch.split(
                linear1_out,
                [local_qkv_dim, self.local_mlp_hidden_dim],
                dim=-1,
            )

        # Process QKV
        batch_size, seq_len = qkv.shape[0], qkv.shape[1]
        img_len = seq_len - txt_len
        qkv = qkv.view(batch_size, seq_len, 3, self.local_num_attention_heads, -1)
        q_raw, k_raw, v_raw = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        cos, sin = freqs_cis
        packed = _try_hunyuan_qknorm_rope_pack(
            self,
            q_raw[:, :img_len],
            k_raw[:, :img_len],
            v_raw[:, :img_len],
            q_raw[:, img_len:],
            k_raw[:, img_len:],
            v_raw[:, img_len:],
            self.q_norm,
            self.k_norm,
            self.q_norm,
            self.k_norm,
            cos,
            sin,
        )
        if packed is not None:
            q, k, v = packed
        else:
            # Apply QK-Norm
            q, k = _hunyuan_qknorm(self, q_raw, k_raw, self.q_norm, self.k_norm)
            # Split into image and text parts
            img_q, txt_q = q[:, :img_len], q[:, img_len:]
            img_k, txt_k = k[:, :img_len], k[:, img_len:]
            img_v, txt_v = v_raw[:, :img_len], v_raw[:, img_len:]
            q, k, v = _hunyuan_pack_qkv(
                img_q, img_k, img_v, txt_q, txt_k, txt_v, cos, sin
            )

        # Run distributed attention
        if txt_is_sharded:
            attn_output = self.attn(
                q,
                k,
                v,
                seq_lens=seq_lens,
            )
        else:
            attn_output = self.attn(
                q,
                k,
                v,
                num_replicated_suffix=txt_len,
            )
        attn_output = attn_output.reshape(batch_size, seq_len, -1)

        if use_split_linear:
            w1 = self.linear1.weight
            b1 = self.linear1.bias
            w2 = self.linear2.weight
            b2 = self.linear2.bias if self.linear2.tp_rank == 0 else None
            attn_2d = attn_output.reshape(-1, local_attn_dim)
            w2_attn_t = w2[:, :local_attn_dim].t()
            w2_mlp_t = w2[:, local_attn_dim:].t()
            out_2d = (
                torch.addmm(b2, attn_2d, w2_attn_t)
                if b2 is not None
                else torch.mm(attn_2d, w2_attn_t)
            )
            mlp_output = fused_linear_gelu_tanh(
                x_mod, w1[local_qkv_dim:], b1[local_qkv_dim:]
            )
            out_2d.addmm_(
                mlp_output.reshape(-1, self.local_mlp_hidden_dim),
                w2_mlp_t,
                beta=1.0,
                alpha=1.0,
            )
            output = self.linear2.collect_output(out_2d.view(batch_size, seq_len, -1))
        else:
            # Process MLP activation
            mlp_output = self.mlp_act(mlp)

            # Combine attention and MLP outputs
            combined = torch.cat((attn_output, mlp_output), dim=-1)

            # Final projection
            output, _ = self.linear2(combined)

        if defer_residual:
            return x, (output, mod_gate)

        # Apply residual connection with gating using fused operation
        return self.output_residual(output, mod_gate, x)


class HunyuanVideoTransformer3DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    """
    HunyuanVideo Transformer backbone adapted for distributed training.

    This implementation uses distributed attention and linear layers for efficient
    parallel processing across multiple GPUs.

    Based on the architecture from:
    - Flux.1: https://github.com/black-forest-labs/flux
    - MMDiT: http://arxiv.org/abs/2403.03206
    """

    # PY: we make the input args the same as HF config

    # shard single stream, double stream blocks, and refiner_blocks
    _fsdp_shard_conditions = [is_double_block, is_single_block, is_refiner_block]
    _compile_conditions = [is_double_block, is_single_block, is_txt_in]
    param_names_mapping = HunyuanVideoConfig().param_names_mapping
    reverse_param_names_mapping = HunyuanVideoConfig().reverse_param_names_mapping
    lora_param_names_mapping = HunyuanVideoConfig().lora_param_names_mapping

    def __init__(
        self,
        config: HunyuanVideoConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__(config=config, hf_config=hf_config)
        # Original-name checkpoints (community GGUFs) order the final modulation
        # [shift, scale]; the Diffusers layout this model follows is [scale, shift].
        self._swap_final_modulation = (
            quant_config is not None
            and quant_config.get_name() == "gguf"
            and "final_layer.adaLN_modulation.1.weight" in quant_config.tensor_meta
        )

        self.patch_size = [config.patch_size_t, config.patch_size, config.patch_size]
        self.in_channels = config.in_channels
        self.num_channels_latents = config.num_channels_latents
        self.out_channels = (
            config.in_channels if config.out_channels is None else config.out_channels
        )
        self.guidance_embeds = config.guidance_embeds
        self.rope_dim_list = list(config.rope_axes_dim)
        self.rope_theta = config.rope_theta
        self.text_states_dim = config.text_embed_dim
        self.text_states_dim_2 = config.pooled_projection_dim
        # TODO(will): hack?
        self.dtype = config.dtype

        pe_dim = config.hidden_size // config.num_attention_heads
        if sum(config.rope_axes_dim) != pe_dim:
            raise ValueError(
                f"Got {config.rope_axes_dim} but expected positional dim {pe_dim}"
            )

        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_channels_latents = config.num_channels_latents

        # Image projection
        self.img_in = PatchEmbed(
            self.patch_size,
            self.in_channels,
            self.hidden_size,
            dtype=config.dtype,
            prefix=f"{config.prefix}.img_in",
        )

        self.txt_in = SingleTokenRefiner(
            self.text_states_dim,
            config.hidden_size,
            config.num_attention_heads,
            depth=config.num_refiner_layers,
            dtype=config.dtype,
            prefix=f"{config.prefix}.txt_in",
        )

        # Time modulation
        self.time_in = TimestepEmbedder(
            self.hidden_size,
            act_layer="silu",
            dtype=config.dtype,
            prefix=f"{config.prefix}.time_in",
        )

        # Text modulation
        self.vector_in = MLP(
            self.text_states_dim_2,
            self.hidden_size,
            self.hidden_size,
            act_type="silu",
            dtype=config.dtype,
            prefix=f"{config.prefix}.vector_in",
        )

        # Guidance modulation
        self.guidance_in = (
            TimestepEmbedder(
                self.hidden_size,
                act_layer="silu",
                dtype=config.dtype,
                prefix=f"{config.prefix}.guidance_in",
            )
            if self.guidance_embeds
            else None
        )

        # Double blocks
        self.double_blocks = nn.ModuleList(
            [
                MMDoubleStreamBlock(
                    config.hidden_size,
                    config.num_attention_heads,
                    mlp_ratio=config.mlp_ratio,
                    dtype=config.dtype,
                    supported_attention_backends=self._supported_attention_backends,
                    prefix=f"{config.prefix}.double_blocks.{i}",
                    quant_config=quant_config,
                )
                for i in range(config.num_layers)
            ]
        )

        # Single blocks
        self.single_blocks = nn.ModuleList(
            [
                MMSingleStreamBlock(
                    config.hidden_size,
                    config.num_attention_heads,
                    mlp_ratio=config.mlp_ratio,
                    dtype=config.dtype,
                    supported_attention_backends=self._supported_attention_backends,
                    prefix=f"{config.prefix}.single_blocks.{i + config.num_layers}",
                    quant_config=quant_config,
                    linear_prefix=f"{config.prefix}.single_blocks.{i}",
                )
                for i in range(config.num_single_layers)
            ]
        )

        self.final_layer = FinalLayer(
            config.hidden_size,
            self.patch_size,
            self.out_channels,
            dtype=config.dtype,
            prefix=f"{config.prefix}.final_layer",
        )

        self.__post_init__()

        self.layer_names = ["double_blocks", "single_blocks"]

    def post_load_weights(self) -> None:
        super().post_load_weights()
        if not self._swap_final_modulation:
            return
        linear = self.final_layer.adaLN_modulation.linear
        for name in ("weight", "qweight", "bias"):
            param = getattr(linear, name, None)
            if param is None:
                continue
            half = param.shape[0] // 2
            with torch.no_grad():
                param.copy_(torch.cat([param[half:], param[:half]]))

    # TODO: change the input the FORWARD_BATCH Dict
    # TODO: change output to a dict
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        pooled_projections: torch.Tensor | None = None,
        guidance=None,
        **kwargs,
    ):
        """
        Forward pass of the HunyuanDiT model.

        Args:
            hidden_states: Input image/video latents [B, C, T, H, W]
            encoder_hidden_states: Text embeddings [B, L, D]
            timestep: Diffusion timestep
            guidance: Guidance scale for CFG

        Returns:
            Tuple of (output)
        """
        forward_context = get_forward_context()
        forward_batch = forward_context.forward_batch
        enable_spectrum = forward_batch is not None and forward_batch.enable_spectrum

        if guidance is None:
            guidance = torch.tensor(
                [6016.0], device=hidden_states.device, dtype=hidden_states.dtype
            )

        img = x = hidden_states
        t = timestep

        # Split text embeddings - first token is global, rest are per-token
        if isinstance(encoder_hidden_states, torch.Tensor):
            if pooled_projections is None:
                txt = encoder_hidden_states[:, 1:]
                text_states_2 = encoder_hidden_states[:, 0, : self.text_states_dim_2]
            else:
                txt = encoder_hidden_states
                text_states_2 = pooled_projections
        else:
            txt = encoder_hidden_states[0]
            text_states_2 = encoder_hidden_states[1]

        # Get spatial dimensions
        _, _, ot, oh, ow = x.shape  # codespell:ignore
        tt, th, tw = (
            ot // self.patch_size[0],  # codespell:ignore
            oh // self.patch_size[1],
            ow // self.patch_size[2],
        )

        # Get rotary embeddings, built on the host and uploaded once per request
        rope_cache = (
            {}
            if forward_batch is None
            else forward_batch.extra.setdefault("_hunyuanvideo_rope", {})
        )
        rope_key = (tt, th, tw, x.device)
        if rope_key not in rope_cache:
            freqs_cos, freqs_sin = get_rotary_pos_embed(
                (tt * get_sp_world_size(), th, tw),
                self.hidden_size,
                self.num_attention_heads,
                self.rope_dim_list,
                self.rope_theta,
            )
            rope_cache[rope_key] = (freqs_cos.to(x.device), freqs_sin.to(x.device))
        freqs_cos, freqs_sin = rope_cache[rope_key]
        # Prepare modulation vectors
        vec = self.time_in(t)

        # Add text modulation
        vec = vec + self.vector_in(text_states_2)

        # Add guidance modulation if needed
        if self.guidance_in and guidance is not None:
            vec = vec + self.guidance_in(guidance)
        # Embed image and text
        img = self.img_in(img)
        txt = self.txt_in(txt, t)
        txt_seq_len = txt.shape[1]
        sp_size = get_sp_world_size()
        txt_is_sharded = (
            sp_size > 1
            and get_ring_parallel_world_size() == 1
            and txt_seq_len >= sp_size
            and not torch.is_grad_enabled()
        )
        seq_lens = None
        if txt_is_sharded:
            sp_rank = get_sp_parallel_rank()
            base_text_shard_len = txt_seq_len // sp_size
            extra_text_tokens = txt_seq_len % sp_size
            text_seq_lens = [
                base_text_shard_len + (1 if rank < extra_text_tokens else 0)
                for rank in range(sp_size)
            ]
            text_shard_start = base_text_shard_len * sp_rank + min(
                sp_rank, extra_text_tokens
            )
            text_shard_len = text_seq_lens[sp_rank]
            txt = txt[
                :, text_shard_start : text_shard_start + text_shard_len
            ].contiguous()
            txt_seq_len = text_shard_len
        img_seq_len = img.shape[1]
        if txt_is_sharded:
            seq_lens = [img_seq_len + text_len for text_len in text_seq_lens]

        freqs_cis = (freqs_cos, freqs_sin) if freqs_cos is not None else None

        run_transformer_blocks = self.begin_spectrum_step()
        if enable_spectrum and not run_transformer_blocks:
            img = self.spectrum_predict_features(img)
        elif self.should_skip_forward_for_cached_states(img=img, vec=vec):
            img = self.retrieve_cached_states(img)
        else:
            # Process through double stream blocks
            if self._can_chain_blocks(self.double_blocks, MMDoubleStreamBlock):
                pending_img = None
                pending_txt = None
                for block in self.double_blocks[:-1]:
                    img, txt, pending_img, pending_txt = block(
                        img,
                        txt,
                        vec,
                        freqs_cis,
                        txt_is_sharded,
                        seq_lens,
                        pending_img_residual=pending_img,
                        pending_txt_residual=pending_txt,
                        defer_residual=True,
                    )
                img, txt = self.double_blocks[-1](
                    img,
                    txt,
                    vec,
                    freqs_cis,
                    txt_is_sharded,
                    seq_lens,
                    pending_img_residual=pending_img,
                    pending_txt_residual=pending_txt,
                )
            else:
                for block in self.double_blocks:
                    img, txt = block(
                        img,
                        txt,
                        vec,
                        freqs_cis,
                        txt_is_sharded,
                        seq_lens,
                    )
            # Merge txt and img to pass through single stream blocks
            x = torch.cat((img, txt), 1)

            # Process through single stream blocks
            if len(self.single_blocks) > 0:
                if self._can_chain_blocks(self.single_blocks, MMSingleStreamBlock):
                    pending_res = None
                    for block in self.single_blocks[:-1]:
                        x, pending_res = block(
                            x,
                            vec,
                            txt_seq_len,
                            freqs_cis,
                            txt_is_sharded,
                            seq_lens,
                            pending_residual=pending_res,
                            defer_residual=True,
                        )
                    x = self.single_blocks[-1](
                        x,
                        vec,
                        txt_seq_len,
                        freqs_cis,
                        txt_is_sharded,
                        seq_lens,
                        pending_residual=pending_res,
                    )
                else:
                    for block in self.single_blocks:
                        x = block(
                            x,
                            vec,
                            txt_seq_len,
                            freqs_cis,
                            txt_is_sharded,
                            seq_lens,
                        )

            # Extract image features
            img = x[:, :img_seq_len, ...]

            if enable_spectrum:
                self.spectrum_record_features(img)

        # Final layer processing
        img = self.final_layer(img, vec)
        # Unpatchify to get original shape
        img = unpatchify(img, tt, th, tw, self.patch_size, self.out_channels)

        return img

    def _can_chain_blocks(
        self, blocks: nn.ModuleList, block_cls: type[nn.Module]
    ) -> bool:
        return (
            len(blocks) > 1
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not self.layerwise_offload_managers
            and all(
                type(block) is block_cls
                and block.chains_residual
                and not block._forward_pre_hooks
                and not block._forward_hooks
                for block in blocks
            )
        )

    def should_skip_forward_for_cached_states(self, **kwargs) -> bool:
        forward_batch = get_forward_context().forward_batch
        if forward_batch is None or not forward_batch.enable_teacache:
            return False
        raise NotImplementedError("teacache is not supported yet for HunyuanVideo")


class SingleTokenRefiner(nn.Module):
    """
    A token refiner that processes text embeddings with attention to improve
    their representation for cross-attention with image features.
    """

    def __init__(
        self,
        in_channels,
        hidden_size,
        num_attention_heads,
        depth=2,
        qkv_bias=True,
        dtype=None,
        prefix: str = "",
    ) -> None:
        super().__init__()

        # Input projection
        self.input_embedder = ReplicatedLinear(
            in_channels,
            hidden_size,
            bias=True,
            params_dtype=dtype,
            prefix=f"{prefix}.input_embedder",
        )

        # Timestep embedding
        self.t_embedder = TimestepEmbedder(
            hidden_size, act_layer="silu", dtype=dtype, prefix=f"{prefix}.t_embedder"
        )

        # Context embedding
        self.c_embedder = MLP(
            in_channels,
            hidden_size,
            hidden_size,
            act_type="silu",
            dtype=dtype,
            prefix=f"{prefix}.c_embedder",
        )

        # Refiner blocks
        self.refiner_blocks = nn.ModuleList(
            [
                IndividualTokenRefinerBlock(
                    hidden_size,
                    num_attention_heads,
                    qkv_bias=qkv_bias,
                    dtype=dtype,
                    prefix=f"{prefix}.refiner_blocks.{i}",
                )
                for i in range(depth)
            ]
        )

    def forward(self, x, t):
        # Get timestep embeddings
        timestep_aware_representations = self.t_embedder(t)

        # Get context-aware representations

        context_aware_representations = torch.mean(x, dim=1)

        context_aware_representations = self.c_embedder(context_aware_representations)
        c = timestep_aware_representations + context_aware_representations
        # Project input
        x, _ = self.input_embedder(x)
        # Process through refiner blocks
        for block in self.refiner_blocks:
            x = block(x, c)
        return x


class IndividualTokenRefinerBlock(nn.Module):
    """
    A transformer block for refining individual tokens with self-attention.
    """

    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        dtype=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        tp_size = get_tp_world_size()
        self.local_num_attention_heads = divide(num_attention_heads, tp_size)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        head_dim = hidden_size // num_attention_heads

        # Normalization and attention
        self.norm1 = nn.LayerNorm(
            hidden_size, eps=1e-6, elementwise_affine=True, dtype=dtype
        )

        self.self_attn_qkv = MergedColumnParallelLinear(
            hidden_size,
            [hidden_size] * 3,
            bias=qkv_bias,
            gather_output=False,
            params_dtype=dtype,
            prefix=f"{prefix}.self_attn_qkv",
        )

        self.self_attn_proj = RowParallelLinear(
            hidden_size,
            hidden_size,
            bias=qkv_bias,
            input_is_parallel=True,
            params_dtype=dtype,
            prefix=f"{prefix}.self_attn_proj",
        )

        # MLP
        self.norm2 = nn.LayerNorm(
            hidden_size, eps=1e-6, elementwise_affine=True, dtype=dtype
        )
        self.mlp = MLP(
            hidden_size,
            mlp_hidden_dim,
            bias=True,
            act_type="silu",
            dtype=dtype,
            prefix=f"{prefix}.mlp",
        )

        # Modulation
        self.adaLN_modulation = ModulateProjection(
            hidden_size,
            factor=2,
            act_layer="silu",
            dtype=dtype,
            prefix=f"{prefix}.adaLN_modulation",
        )

        # Scaled dot product attention
        self.attn = LocalAttention(
            num_heads=self.local_num_attention_heads,
            head_size=head_dim,
            # TODO: remove hardcode; remove STA
            supported_attention_backends=(
                AttentionBackendEnum.FA,
                AttentionBackendEnum.AITER,
                AttentionBackendEnum.TORCH_SDPA,
            ),
        )

    def forward(self, x, c):
        # Get modulation parameters
        gate_msa, gate_mlp = self.adaLN_modulation(c).chunk(2, dim=-1)
        # Self-attention
        norm_x = self.norm1(x)
        qkv, _ = self.self_attn_qkv(norm_x)

        batch_size, seq_len = qkv.shape[0], qkv.shape[1]
        qkv = qkv.view(batch_size, seq_len, 3, self.local_num_attention_heads, -1)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        # Run scaled dot product attention
        attn_output = self.attn(q, k, v)  # [B, L, H, D]
        attn_output = attn_output.reshape(batch_size, seq_len, -1)  # [B, L, H*D]

        # Project and apply residual connection with gating
        attn_out, _ = self.self_attn_proj(attn_output)
        x = x + attn_out * gate_msa.unsqueeze(1)

        # MLP
        mlp_out = self.mlp(self.norm2(x))
        x = x + mlp_out * gate_mlp.unsqueeze(1)

        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT that projects features to pixel space.
    """

    def __init__(
        self, hidden_size, patch_size, out_channels, dtype=None, prefix: str = ""
    ) -> None:
        super().__init__()

        # Normalization
        self.norm_final = nn.LayerNorm(
            hidden_size, eps=1e-6, elementwise_affine=False, dtype=dtype
        )

        output_dim = patch_size[0] * patch_size[1] * patch_size[2] * out_channels

        self.linear = ReplicatedLinear(
            hidden_size,
            output_dim,
            bias=True,
            params_dtype=dtype,
            prefix=f"{prefix}.linear",
        )

        # Modulation
        self.adaLN_modulation = ModulateProjection(
            hidden_size,
            factor=2,
            act_layer="silu",
            dtype=dtype,
            prefix=f"{prefix}.adaLN_modulation",
        )

    def forward(self, x, c):
        # What the heck HF? Why you change the scale and shift order here???
        scale, shift = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = self.norm_final(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        x, _ = self.linear(x)
        return x


class HunyuanVideo15ByT5Projection(nn.Module):
    """Projects ByT5 glyph-text states into the DiT width."""

    def __init__(self, in_dim, hidden_dim, out_dim, dtype=None, prefix: str = ""):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, dtype=dtype)
        self.linear_1 = ReplicatedLinear(
            in_dim, hidden_dim, params_dtype=dtype, prefix=f"{prefix}.linear_1"
        )
        self.linear_2 = ReplicatedLinear(
            hidden_dim, hidden_dim, params_dtype=dtype, prefix=f"{prefix}.linear_2"
        )
        self.linear_3 = ReplicatedLinear(
            hidden_dim, out_dim, params_dtype=dtype, prefix=f"{prefix}.linear_3"
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.linear_1(self.norm(x))
        x, _ = self.linear_2(self.act(x))
        x, _ = self.linear_3(self.act(x))
        return x


class HunyuanVideo15VisionProjection(nn.Module):
    """Projects SigLIP image states into the DiT width."""

    def __init__(self, in_dim, out_dim, dtype=None, prefix: str = ""):
        super().__init__()
        self.norm_in = nn.LayerNorm(in_dim, dtype=dtype)
        self.linear_1 = ReplicatedLinear(
            in_dim, in_dim, params_dtype=dtype, prefix=f"{prefix}.linear_1"
        )
        self.linear_2 = ReplicatedLinear(
            in_dim, out_dim, params_dtype=dtype, prefix=f"{prefix}.linear_2"
        )
        self.norm_out = nn.LayerNorm(out_dim, dtype=dtype)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.linear_1(self.norm_in(x))
        x, _ = self.linear_2(self.act(x))
        return self.norm_out(x)


def plan_joint_shard(
    num_img: int, num_txt: int, sp_size: int, sp_rank: int
) -> tuple[SpShard, slice, slice]:
    """Split the joint [image; text] token sequence into equal contiguous SP chunks.

    Returns the shard and this rank's image and text row ranges. Any padding
    lands at the tail of the last rank, so attention masks it through the
    tail-pad metadata without moving rows.
    """
    total = num_img + num_txt
    local_len = -(-total // sp_size)
    if local_len * sp_size - total >= local_len:
        raise ValueError(
            f"{total} tokens are too few to split across {sp_size} SP ranks"
        )
    shard = SpShard(
        orig_len=total,
        local_len=local_len,
        num_pad=local_len * sp_size - total,
        sp_size=sp_size,
        sp_rank=sp_rank,
    )
    start, end = sp_rank * local_len, (sp_rank + 1) * local_len
    img_rows = slice(min(start, num_img), min(end, num_img))
    txt_rows = slice(max(start - num_img, 0), max(min(end, total) - num_img, 0))
    return shard, img_rows, txt_rows


class HunyuanVideo15Transformer3DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    """HunyuanVideo-1.5 DiT: 54 HunyuanVideo double-stream blocks over the video
    tokens and a joint Qwen2.5-VL / ByT5 / SigLIP condition stream."""

    _fsdp_shard_conditions = [is_double_block, is_refiner_block]
    _compile_conditions = [is_double_block, is_txt_in]
    param_names_mapping = HunyuanVideo15Config().param_names_mapping
    reverse_param_names_mapping = HunyuanVideo15Config().reverse_param_names_mapping
    lora_param_names_mapping = HunyuanVideo15Config().lora_param_names_mapping

    def __init__(
        self,
        config: HunyuanVideo15Config,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__(config=config, hf_config=hf_config)

        self.patch_size = [config.patch_size_t, config.patch_size, config.patch_size]
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels
        self.num_channels_latents = config.num_channels_latents
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.dtype = config.dtype
        if sum(config.rope_axes_dim) != self.hidden_size // self.num_attention_heads:
            raise ValueError(
                f"rope_axes_dim {config.rope_axes_dim} does not sum to the head dim"
            )
        self.rotary_emb = NDRotaryEmbedding(
            rope_dim_list=list(config.rope_axes_dim),
            rope_theta=config.rope_theta,
            dtype=torch.float32,
        )

        prefix = config.prefix
        self.img_in = PatchEmbed(
            self.patch_size,
            self.in_channels,
            self.hidden_size,
            dtype=config.dtype,
            prefix=f"{prefix}.img_in",
        )
        self.txt_in = SingleTokenRefiner(
            config.text_embed_dim,
            self.hidden_size,
            self.num_attention_heads,
            depth=config.num_refiner_layers,
            dtype=config.dtype,
            prefix=f"{prefix}.txt_in",
        )
        self.byt5_in = HunyuanVideo15ByT5Projection(
            config.text_embed_2_dim,
            2048,
            self.hidden_size,
            dtype=config.dtype,
            prefix=f"{prefix}.byt5_in",
        )
        self.vision_in = HunyuanVideo15VisionProjection(
            config.image_embed_dim,
            self.hidden_size,
            dtype=config.dtype,
            prefix=f"{prefix}.vision_in",
        )
        # rows: 0 = Qwen2.5-VL text, 1 = ByT5 glyph text, 2 = SigLIP image
        self.cond_type_embedding = nn.Embedding(3, self.hidden_size, dtype=config.dtype)
        self.time_in = TimestepEmbedder(
            self.hidden_size,
            act_layer="silu",
            dtype=config.dtype,
            prefix=f"{prefix}.time_in",
        )
        self.time_r_in = (
            TimestepEmbedder(
                self.hidden_size,
                act_layer="silu",
                dtype=config.dtype,
                prefix=f"{prefix}.time_r_in",
            )
            if config.use_meanflow
            else None
        )
        self.double_blocks = nn.ModuleList(
            [
                MMDoubleStreamBlock(
                    self.hidden_size,
                    self.num_attention_heads,
                    mlp_ratio=config.mlp_ratio,
                    dtype=config.dtype,
                    supported_attention_backends=self._supported_attention_backends,
                    prefix=f"{prefix}.double_blocks.{i}",
                    quant_config=quant_config,
                )
                for i in range(config.num_layers)
            ]
        )
        self.final_layer = FinalLayer(
            self.hidden_size,
            self.patch_size,
            self.out_channels,
            dtype=config.dtype,
            prefix=f"{prefix}.final_layer",
        )

        self.__post_init__()

        self.layer_names = ["double_blocks"]

    def _condition_tokens(
        self,
        encoder_hidden_states: list[torch.Tensor],
        image_embeds: torch.Tensor | None,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        """[image, glyph text, text] condition tokens. The text inputs hold only
        valid rows, which equals the reference's key mask over padded ones."""
        mllm_states, byt5_states = encoder_hidden_states
        type_embeds = self.cond_type_embedding.weight
        tokens = []
        if image_embeds is not None:
            tokens.append(self.vision_in(image_embeds) + type_embeds[2])
        if byt5_states.shape[1] > 0:
            tokens.append(self.byt5_in(byt5_states) + type_embeds[1])
        tokens.append(self.txt_in(mllm_states, timestep) + type_embeds[0])
        return torch.cat(tokens, dim=1)

    def _image_rope(
        self, grid: tuple[int, int, int], start: int, end: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """RoPE for flattened image tokens [start, end), cached per request."""
        forward_batch = get_forward_context().forward_batch
        cache = (
            {}
            if forward_batch is None
            else forward_batch.extra.setdefault("_hunyuanvideo15_rope", {})
        )
        key = (grid, start, end, device)
        if key not in cache:
            frame_stride = grid[1] * grid[2]
            index = torch.arange(start, end, device=device)
            positions = torch.stack(
                (
                    index // frame_stride,
                    index % frame_stride // grid[2],
                    index % grid[2],
                ),
                dim=1,
            )
            cache[key] = self.rotary_emb.forward_uncached(positions)
        return cache[key]

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: list[torch.Tensor],
        timestep: torch.Tensor,
        encoder_hidden_states_image: list[torch.Tensor] | None = None,
        timestep_r: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        batch_size, channels, frames, height, width = hidden_states.shape
        if channels < self.in_channels:
            # text-to-video: no condition latent and an all-zero frame mask
            hidden_states = torch.cat(
                [
                    hidden_states,
                    hidden_states.new_zeros(
                        batch_size, self.in_channels - channels, frames, height, width
                    ),
                ],
                dim=1,
            )
        grid = (
            frames // self.patch_size[0],
            height // self.patch_size[1],
            width // self.patch_size[2],
        )
        num_img = grid[0] * grid[1] * grid[2]

        vec = self.time_in(timestep)
        if self.time_r_in is not None:
            vec = vec + self.time_r_in(timestep_r)
        image_embeds = (
            encoder_hidden_states_image[0] if encoder_hidden_states_image else None
        )
        txt = self._condition_tokens(encoder_hidden_states, image_embeds, timestep)
        img = self.img_in(hidden_states)

        shard, img_rows, txt_rows = plan_joint_shard(
            num_img, txt.shape[1], get_sp_world_size(), get_sp_parallel_rank()
        )
        joint_attn_kwargs = {}
        if shard.sp_size > 1:
            img, txt = img[:, img_rows], txt[:, txt_rows]
            if shard.local_pad > 0:
                txt = nn.functional.pad(txt, (0, 0, 0, shard.local_pad))
            meta = tail_attn_meta(shard, img.shape[0], img.device)
            if meta is not None:
                joint_attn_kwargs["attn_mask_meta"] = meta
        freqs_cis = self._image_rope(grid, img_rows.start, img_rows.stop, img.device)

        if (
            len(self.double_blocks) > 1
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not self.layerwise_offload_managers
            and all(
                type(block) is MMDoubleStreamBlock
                and block.chains_residual
                and not block._forward_pre_hooks
                and not block._forward_hooks
                for block in self.double_blocks
            )
        ):
            pending_img = None
            pending_txt = None
            for block in self.double_blocks[:-1]:
                img, txt, pending_img, pending_txt = block(
                    img,
                    txt,
                    vec,
                    freqs_cis,
                    joint_attn_kwargs=joint_attn_kwargs,
                    pending_img_residual=pending_img,
                    pending_txt_residual=pending_txt,
                    defer_residual=True,
                )
            img, txt = self.double_blocks[-1](
                img,
                txt,
                vec,
                freqs_cis,
                joint_attn_kwargs=joint_attn_kwargs,
                pending_img_residual=pending_img,
                pending_txt_residual=pending_txt,
            )
        else:
            for block in self.double_blocks:
                img, txt = block(
                    img, txt, vec, freqs_cis, joint_attn_kwargs=joint_attn_kwargs
                )

        img = self.final_layer(img, vec)
        if shard.sp_size > 1:
            img = nn.functional.pad(img, (0, 0, 0, shard.local_len - img.shape[1]))
            img = sequence_model_parallel_all_gather(img.contiguous(), dim=1)
            img = img[:, :num_img]
        return unpatchify(img, *grid, self.patch_size, self.out_channels)


EntryClass = [HunyuanVideoTransformer3DModel, HunyuanVideo15Transformer3DModel]
