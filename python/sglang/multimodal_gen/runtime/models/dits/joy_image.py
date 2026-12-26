# SPDX-License-Identifier: Apache-2.0

import math
from functools import lru_cache
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
from einops import rearrange

from sglang.kernels.arch import current_arch
from sglang.kernels.ops import diffusion as diffusion_kernels
from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.kernels.ops.diffusion.sites.fused_linear_gelu_site import (
    can_use_linear_gelu_static,
    fused_linear_gelu_tanh,
)
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.models.dits.joy_image import JoyImageDiTConfig
from sglang.multimodal_gen.configs.models.fsdp import is_blocks_or_double_blocks
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.distributed import (
    divide,
    get_sp_group,
    get_sp_world_size,
    get_tp_world_size,
    sequence_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.layers.layernorm import (
    LayerNormScaleShift,
    RMSNorm,
    apply_qk_norm_with_optional_rope,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA
from sglang.multimodal_gen.runtime.layers.mlp import MLP
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import NDRotaryEmbedding
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTimeTextImageEmbedding
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs

logger = init_logger(__name__)
_MODULATION_FACTOR = 6
_JOY_QKV_CAT = BitExactFusionGate(
    "Joy image/text QKV concatenation", per_signature=True
)
_JOY_IMAGE_QK_ROPE = BitExactFusionGate("Joy strided image QK RoPE", per_signature=True)
_JOY_JOINT_QKV_QKNORM_ROPE = BitExactFusionGate(
    "Joy joint QKV QK-norm RoPE", per_signature=True
)
_JOY_RESIDUAL_GATE = BitExactFusionGate("Joy image residual gate", per_signature=True)
_JOY_RESIDUAL_NORM = BitExactFusionGate(
    "Joy gated residual LayerNormScaleShift", per_signature=True
)


def _module_has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
    )


def _joy_image_qk_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    cache: torch.Tensor,
    complex_freqs: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    def reference():
        return apply_qk_norm_with_optional_rope(
            q=q.contiguous(),
            k=k.contiguous(),
            q_norm=q_norm,
            k_norm=k_norm,
            head_dim=q.shape[-1],
            cos_sin_cache=cache,
            freqs_complex=complex_freqs,
            is_neox=False,
            allow_inplace=True,
        )

    # Read the packed projection directly, using the same CUDA arithmetic as
    # the original contiguous in-place operation; apply_qk_norm_rope only fuses
    # in place, so it needs the contiguous copies. Keep unmeasured paths native.
    if (
        not q.is_cuda
        or torch.version.hip
        or torch.compiler.is_compiling()
        or q.ndim != 4
        or q.shape != k.shape
        or q.shape[2:] != (32, 128)
        or q.numel() < 16 * 1024 * 1024
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
        or k.device != q.device
        or torch.cuda.get_device_capability(q.device) not in ((9, 0), (10, 3))
        or any(x.stride() != (q.shape[1] * 12288, 12288, 128, 1) for x in (q, k))
        or cache.ndim != 2
        or cache.shape[1] != 128
        or cache.shape[0] < q.shape[1]
        or cache.dtype != torch.float32
        or cache.device != q.device
        or not cache.is_contiguous()
        or q_norm.variance_epsilon != k_norm.variance_epsilon
        or any(
            norm.weight.shape != (128,)
            or norm.weight.dtype != q.dtype
            or norm.weight.device != q.device
            or not norm.weight.is_contiguous()
            for norm in (q_norm, k_norm)
        )
        or (
            torch.is_grad_enabled()
            and any(
                x.requires_grad for x in (q, k, q_norm.weight, k_norm.weight, cache)
            )
        )
        or not envs.SGLANG_ENABLE_FUSED_QKNORM_ROPE
    ):
        return reference()
    if not diffusion_kernels.can_use_fused_inplace_qknorm_rope(
        128, 128, False, q.dtype, cache.dtype
    ):
        return reference()

    def fused():
        q_out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        k_out = torch.empty_like(q_out)
        positions = torch.arange(q.shape[1], device=q.device, dtype=torch.int64)
        if q.shape[0] != 1:
            positions = positions.repeat(q.shape[0])
        diffusion_kernels.fused_qknorm_rope_out_of_place(
            q.view(-1, 32, 128),
            k.view(-1, 32, 128),
            q_out.view(-1, 32, 128),
            k_out.view(-1, 32, 128),
            q_norm.weight,
            k_norm.weight,
            cache,
            positions,
            is_neox=False,
            eps=q_norm.variance_epsilon,
            head_dim=128,
            rope_dim=128,
        )
        return q_out, k_out

    # The out-of-place kernel leaves packed Q/K/V pristine, including when it
    # has written part of an output before raising, so a failure falls back.
    return _JOY_IMAGE_QK_ROPE.run(
        fused,
        reference,
        sig=(q.device, tuple(q.shape), tuple(q.stride()), q_norm.variance_epsilon),
        equal=lambda actual, expected: all(
            torch.equal(a.view(torch.int16), b.view(torch.int16))
            for a, b in zip(actual, expected, strict=True)
        ),
        logger=logger,
    )


def _joy_joint_qkv(*inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    def reference():
        return tuple(torch.cat((inputs[i], inputs[i + 3]), dim=1) for i in range(3))

    # Below 32 MiB per image tensor, eager dispatch costs more than the copy
    # saves. Keep small resolutions and short sequence-parallel shards native.
    if (
        inputs[0].numel() < 16 * 1024 * 1024
        or not inputs[0].is_cuda
        or torch.version.hip
        or torch.compiler.is_compiling()
        or inputs[0].dtype not in (torch.float16, torch.bfloat16)
        or inputs[0].shape[-2] * inputs[0].shape[-1] > 8192
        or any(x.requires_grad for x in inputs)
    ):
        return reference()
    return _JOY_QKV_CAT.run(
        lambda: diffusion_kernels.joint_qkv_cat(*inputs),
        reference,
        sig=(inputs[0].device, inputs[0].dtype)
        + tuple((tuple(x.shape), tuple(x.stride())) for x in inputs),
        equal=lambda actual, expected: all(
            torch.equal(a.view(torch.int16), b.view(torch.int16))
            for a, b in zip(actual, expected, strict=True)
        ),
        logger=logger,
    )


def fused_add_gate(
    residual: torch.Tensor, x: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """Preserve addcmul's FP32 product before the final cast."""
    gate = gate.unsqueeze(1)

    def reference():
        return torch.addcmul(residual, x, gate)

    # Keep small text updates on the faster native path.
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not residual.is_cuda
        or not current_arch().is_sm(10, 3)
        or residual.numel() < 16 * 1024 * 1024
        or residual.ndim != 3
        or residual.shape != x.shape
        or residual.dtype != torch.bfloat16
        or x.dtype != residual.dtype
        or gate.dtype != residual.dtype
        or x.device != residual.device
        or gate.device != residual.device
        or not residual.is_contiguous()
        or not x.is_contiguous()
        or gate.shape != (residual.shape[0], 1, residual.shape[2])
    ):
        return reference()
    return _JOY_RESIDUAL_GATE.run(
        lambda: diffusion_kernels.residual_gate_fp32(residual, x, gate),
        reference,
        sig=(residual.device, residual.shape, gate.stride()),
        logger=logger,
    )


def _joy_joint_qkv_qknorm_rope(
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
    vis_freqs_cis: torch.Tensor,
    txt_freqs_cis: Optional[torch.Tensor],
    vis_complex_freqs: Optional[torch.Tensor],
    txt_complex_freqs: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    def reference():
        vis_cf = (
            vis_complex_freqs
            if vis_complex_freqs is not None
            else _joy_complex_freqs(vis_freqs_cis)
        )
        txt_cf = (
            txt_complex_freqs
            if txt_complex_freqs is not None
            else _joy_complex_freqs(txt_freqs_cis)
        )
        iq, ik = _joy_image_qk_rope(
            img_q, img_k, img_q_norm, img_k_norm, vis_freqs_cis, vis_cf
        )
        iq, ik = iq.to(img_v), ik.to(img_v)
        tq, tk = apply_qk_norm_with_optional_rope(
            q=txt_q.contiguous(),
            k=txt_k.contiguous(),
            q_norm=txt_q_norm,
            k_norm=txt_k_norm,
            head_dim=txt_q.shape[-1],
            cos_sin_cache=txt_freqs_cis,
            freqs_complex=txt_cf,
            is_neox=False,
            allow_inplace=True,
        )
        tq, tk = tq.to(txt_v), tk.to(txt_v)
        return _joy_joint_qkv(iq, ik, img_v, tq, tk, txt_v)

    if (
        not img_q.is_cuda
        or torch.version.hip
        or torch.compiler.is_compiling()
        or not envs.SGLANG_ENABLE_FUSED_QKNORM_ROPE
        or img_q.ndim != 4
        or txt_q.ndim != 4
        or img_q.shape != img_k.shape
        or img_q.shape != img_v.shape
        or txt_q.shape != txt_k.shape
        or txt_q.shape != txt_v.shape
        or img_q.shape[0] != txt_q.shape[0]
        or img_q.shape[2:] != txt_q.shape[2:]
        or img_q.shape[-1] != 128
        or min(img_q.shape) == 0
        or txt_q.shape[1] == 0
        or any(
            x.dtype != img_q.dtype
            or x.device != img_q.device
            or x.stride(-1) != 1
            or x.stride(-2) != 128
            for x in (img_q, img_k, img_v, txt_q, txt_k, txt_v)
        )
        or vis_freqs_cis.ndim != 2
        or vis_freqs_cis.shape[1] != 128
        or vis_freqs_cis.shape[0] < img_q.shape[1]
        or vis_freqs_cis.device != img_q.device
        or not vis_freqs_cis.is_contiguous()
        or (
            txt_freqs_cis is not None
            and (
                txt_freqs_cis.ndim != 2
                or txt_freqs_cis.shape[1] != 128
                or txt_freqs_cis.shape[0] < txt_q.shape[1]
                or txt_freqs_cis.dtype != vis_freqs_cis.dtype
                or txt_freqs_cis.device != img_q.device
                or not txt_freqs_cis.is_contiguous()
            )
        )
        or img_q_norm.variance_epsilon != img_k_norm.variance_epsilon
        or txt_q_norm.variance_epsilon != txt_k_norm.variance_epsilon
        or any(
            _module_has_hooks(norm)
            or norm.weight.shape != (128,)
            or norm.weight.dtype != img_q.dtype
            or norm.weight.device != img_q.device
            or not norm.weight.is_contiguous()
            for norm in (img_q_norm, img_k_norm, txt_q_norm, txt_k_norm)
        )
        or (
            torch.is_grad_enabled()
            and any(
                x is not None and x.requires_grad
                for x in (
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
                    vis_freqs_cis,
                    txt_freqs_cis,
                )
            )
        )
        or not diffusion_kernels.can_use_fused_joint_qkv_qknorm_rope(
            128, img_q.dtype, vis_freqs_cis.dtype
        )
    ):
        return reference()

    def fused():
        return diffusion_kernels.fused_joint_qkv_qknorm_rope(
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
            vis_freqs_cis,
            txt_freqs_cis,
            img_eps=img_q_norm.variance_epsilon,
            txt_eps=txt_q_norm.variance_epsilon,
        )

    return _JOY_JOINT_QKV_QKNORM_ROPE.run(
        fused,
        reference,
        sig=(
            img_q.device,
            img_q.dtype,
            vis_freqs_cis.dtype,
            tuple(img_q.shape),
            tuple(img_q.stride()),
            tuple(txt_q.shape),
            tuple(txt_q.stride()),
            txt_freqs_cis is not None,
            img_q_norm.variance_epsilon,
            txt_q_norm.variance_epsilon,
        ),
        equal=lambda actual, expected: all(
            torch.equal(a.view(torch.int16), b.view(torch.int16))
            for a, b in zip(actual, expected, strict=True)
        ),
        logger=logger,
    )


def _joy_gated_residual_norm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    norm: LayerNormScaleShift,
    shift: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``residual + gate * update`` followed by ``LayerNormScaleShift``."""

    def reference():
        new_residual = fused_add_gate(residual, update, gate)
        return new_residual, norm(new_residual, shift=shift, scale=scale)

    if (
        not residual.is_cuda
        or torch.version.hip
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or residual.ndim != 3
        or residual.shape != update.shape
        or residual.numel() == 0
        or residual.dtype != torch.bfloat16
        or residual.shape[-1] % 256 != 0
        or residual.shape[-1] > 8192
        or not residual.is_contiguous()
        or not update.is_contiguous()
        or not isinstance(norm, LayerNormScaleShift)
        or norm.norm_type != "layer"
        or getattr(norm.norm, "weight", None) is not None
        or getattr(norm.norm, "bias", None) is not None
        or _module_has_hooks(norm)
        or any(
            t.device != residual.device or t.dtype != residual.dtype
            for t in (update, gate, shift, scale)
        )
        or gate.shape != (residual.shape[0], residual.shape[2])
        or shift.shape != (residual.shape[0], residual.shape[2])
        or scale.shape != (residual.shape[0], residual.shape[2])
    ):
        return reference()

    def fused():
        norm_out, new_residual = (
            diffusion_kernels.fused_scale_residual_norm_scale_shift(
                residual,
                update,
                gate.contiguous(),
                None,
                None,
                scale.contiguous(),
                shift.contiguous(),
                "layer",
                norm.eps,
            )
        )
        return new_residual, norm_out

    return _JOY_RESIDUAL_NORM.run(
        fused,
        reference,
        sig=(
            residual.device,
            residual.dtype,
            tuple(residual.shape),
            norm.eps,
        ),
        equal=lambda actual, expected: all(
            torch.equal(a.view(torch.int16), b.view(torch.int16))
            for a, b in zip(actual, expected, strict=True)
        ),
        logger=logger,
    )


def _joy_complex_freqs(freqs_cis: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Complex-valued RoPE table from a hoisted cat([cos, sin], dim=-1)
    cos_sin_cache tensor, split back in half.
    """
    if freqs_cis is None:
        return None
    cos, sin = freqs_cis.chunk(2, dim=-1)
    return torch.complex(cos.to(torch.float32), sin.to(torch.float32))


class ModulateWan(nn.Module):
    """Modulation layer for WanX."""

    def __init__(self, hidden_size: int, factor: int, dtype=None, device=None):
        super().__init__()
        self.factor = factor
        self.modulate_table = nn.Parameter(
            torch.zeros(1, factor, hidden_size, dtype=dtype, device=device)
            / hidden_size**0.5,
            requires_grad=False,
        )
        set_weight_attrs(
            self.modulate_table,
            {
                "input_dim": 1,
                "output_dim": 2,
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(x.shape) != 3:
            x = x.unsqueeze(1)
        return [
            o.squeeze(1) for o in (self.modulate_table + x).chunk(self.factor, dim=1)
        ]


def _joy_image_mlp(mlp: MLP, x: torch.Tensor, fuse_gelu: bool) -> torch.Tensor:
    """Use the SM120 image epilogue when eligible; retain the original MLP otherwise."""
    fc_in = mlp.fc_in
    # SM120's epilogue wins for the large image projection, but regresses the
    # smaller text projection. It also removes the intermediate BF16 rounding.
    # Native single-reference image buckets have at least 7168 image tokens.
    if (
        not fuse_gelu
        or torch.compiler.is_compiling()
        or not x.is_cuda
        or torch.version.hip
        or x.ndim != 3
        or x.shape[0] != 1
        or x.shape[1] < 7168
        or x.shape[2] != 4096
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or torch.cuda.get_device_capability(x.device) != (12, 0)
        or not isinstance(mlp.act, nn.GELU)
        or mlp.act.approximate != "tanh"
        or (isinstance(fc_in, BaseLayerWithLoRA) and fc_in.lora_active)
        or not can_use_linear_gelu_static(fc_in)
        or fc_in.weight.shape != (16384, 4096)
        or fc_in.weight.dtype != x.dtype
        or fc_in.weight.device != x.device
        or fc_in.bias.device != x.device
    ):
        return mlp(x)
    hidden = fused_linear_gelu_tanh(x, fc_in.weight, fc_in.bias)
    # Keep the output projection wrapper, including LoRA and TP reduction.
    return mlp.fc_out(hidden)[0]


class MMDoubleStreamBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        heads_num: int,
        mlp_width_ratio: float,
        mlp_act_type: str = "gelu_pytorch_tanh",
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.heads_num = heads_num
        self.hidden_size = hidden_size
        self.tp_size = get_tp_world_size()
        self.local_heads_num = divide(self.heads_num, self.tp_size)
        self.head_dim = self.hidden_size // self.heads_num
        self.mlp_hidden_dim = int(self.hidden_size * mlp_width_ratio)

        self.img_mod = ModulateWan(self.hidden_size, factor=_MODULATION_FACTOR)
        self.fused_modulate_img_norm1 = LayerNormScaleShift(
            self.hidden_size,
            eps=1e-6,
            elementwise_affine=False,
        )

        self.img_attn_qkv = MergedColumnParallelLinear(
            self.hidden_size,
            [hidden_size, hidden_size, hidden_size],
            bias=True,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.img_attn_qkv",
        )
        self.img_attn_q_norm = RMSNorm(
            self.head_dim,
            eps=1e-6,
        )
        self.img_attn_k_norm = RMSNorm(
            self.head_dim,
            eps=1e-6,
        )
        self.img_attn_proj = RowParallelLinear(
            self.hidden_size,
            hidden_size,
            bias=True,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.img_attn_proj",
        )

        self.fused_modulate_img_norm2 = LayerNormScaleShift(
            self.hidden_size,
            eps=1e-6,
            elementwise_affine=False,
        )
        self.img_mlp = MLP(
            input_dim=self.hidden_size,
            mlp_hidden_dim=self.mlp_hidden_dim,
            act_type=mlp_act_type,
            quant_config=quant_config,
            prefix=f"{prefix}.img_mlp",
        )

        # Text modulation and attention
        self.txt_mod = ModulateWan(self.hidden_size, factor=_MODULATION_FACTOR)
        self.fused_modulate_txt_norm1 = LayerNormScaleShift(
            self.hidden_size,
            eps=1e-6,
            elementwise_affine=False,
        )
        self.txt_attn_qkv = MergedColumnParallelLinear(
            self.hidden_size,
            [self.hidden_size, self.hidden_size, self.hidden_size],
            bias=True,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.txt_attn_qkv",
        )
        self.txt_attn_q_norm = RMSNorm(
            self.head_dim,
            eps=1e-6,
        )
        self.txt_attn_k_norm = RMSNorm(
            self.head_dim,
            eps=1e-6,
        )
        self.txt_attn_proj = RowParallelLinear(
            self.hidden_size,
            self.hidden_size,
            bias=True,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.txt_attn_proj",
        )

        self.fused_modulate_txt_norm2 = LayerNormScaleShift(
            self.hidden_size,
            eps=1e-6,
            elementwise_affine=False,
        )
        self.txt_mlp = MLP(
            input_dim=self.hidden_size,
            mlp_hidden_dim=self.mlp_hidden_dim,
            act_type=mlp_act_type,
            quant_config=quant_config,
            prefix=f"{prefix}.txt_mlp",
        )
        self.attn = USPAttention(
            num_heads=self.local_heads_num,
            global_num_heads=self.heads_num,
            head_size=self.head_dim,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            softmax_scale=None,
            capture_dense_attention=True,
        )

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        vec: torch.Tensor,
        vis_freqs_cis: Optional[torch.Tensor] = None,
        txt_freqs_cis: Optional[torch.Tensor] = None,
        vis_complex_freqs: Optional[torch.Tensor] = None,
        txt_complex_freqs: Optional[torch.Tensor] = None,
        num_replicated_suffix: int = 0,
        fuse_image_gelu: bool = False,
        pending_img_residual: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pending_txt_residual: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        defer_mlp_residual: bool = False,
        skip_txt_post_attn: bool = False,
    ) -> Tuple[Any, ...]:
        """Forward pass through multimodal double stream block."""
        (
            img_mod1_shift,
            img_mod1_scale,
            img_mod1_gate,
            img_mod2_shift,
            img_mod2_scale,
            img_mod2_gate,
        ) = self.img_mod(vec)
        (
            txt_mod1_shift,
            txt_mod1_scale,
            txt_mod1_gate,
            txt_mod2_shift,
            txt_mod2_scale,
            txt_mod2_gate,
        ) = self.txt_mod(vec)

        # Image attention norm1 (fused with previous block MLP residual when deferred)
        if pending_img_residual is not None:
            img, img_modulated = _joy_gated_residual_norm(
                img,
                pending_img_residual[0],
                pending_img_residual[1],
                self.fused_modulate_img_norm1,
                img_mod1_shift,
                img_mod1_scale,
            )
        else:
            img_modulated = self.fused_modulate_img_norm1(
                img, shift=img_mod1_shift, scale=img_mod1_scale
            )
        img_qkv, _ = self.img_attn_qkv(img_modulated)
        img_q, img_k, img_v = rearrange(
            img_qkv, "B L (K H D) -> K B L H D", K=3, H=self.local_heads_num
        )

        if vis_freqs_cis is None:
            raise ValueError(
                "vis_freqs_cis is required for fused QK-Norm + RoPE kernel"
            )
        if not (isinstance(vis_freqs_cis, torch.Tensor) and vis_freqs_cis.dim() == 2):
            raise ValueError("vis_freqs_cis must be a 2D cos_sin_cache tensor")
        if img_q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"Fused QK-Norm + RoPE kernel only supports float16/bfloat16, but got {img_q.dtype}"
            )

        # Text attention norm1 (fused with previous block MLP residual when deferred)
        if pending_txt_residual is not None:
            txt, txt_modulated = _joy_gated_residual_norm(
                txt,
                pending_txt_residual[0],
                pending_txt_residual[1],
                self.fused_modulate_txt_norm1,
                txt_mod1_shift,
                txt_mod1_scale,
            )
        else:
            txt_modulated = self.fused_modulate_txt_norm1(
                txt, shift=txt_mod1_shift, scale=txt_mod1_scale
            )
        txt_qkv, _ = self.txt_attn_qkv(txt_modulated)
        txt_q, txt_k, txt_v = rearrange(
            txt_qkv, "B L (K H D) -> K B L H D", K=3, H=self.local_heads_num
        )

        if txt_freqs_cis is not None and not (
            isinstance(txt_freqs_cis, torch.Tensor) and txt_freqs_cis.dim() == 2
        ):
            raise ValueError("txt_freqs_cis must be a 2D cos_sin_cache tensor")

        # Single-pass bit-exact joint QK-Norm + RoPE + QKV concat
        joint_query, joint_key, joint_value = _joy_joint_qkv_qknorm_rope(
            img_q,
            img_k,
            img_v,
            txt_q,
            txt_k,
            txt_v,
            self.img_attn_q_norm,
            self.img_attn_k_norm,
            self.txt_attn_q_norm,
            self.txt_attn_k_norm,
            vis_freqs_cis,
            txt_freqs_cis,
            vis_complex_freqs,
            txt_complex_freqs,
        )
        attn = self.attn(
            joint_query,
            joint_key,
            joint_value,
            num_replicated_suffix=num_replicated_suffix,
        )
        attn = attn.flatten(2, 3)
        img_attn, txt_attn = (
            attn[:, : img.shape[1]],
            attn[:, img.shape[1] :],
        )

        # Image post-attention residual + norm2 fused, then MLP
        img, img_norm2 = _joy_gated_residual_norm(
            img,
            self.img_attn_proj(img_attn)[0],
            img_mod1_gate,
            self.fused_modulate_img_norm2,
            img_mod2_shift,
            img_mod2_scale,
        )
        img_mlp_out = _joy_image_mlp(self.img_mlp, img_norm2, fuse_image_gelu)

        # Text post-attention (skipped on final block when txt output is unused)
        if skip_txt_post_attn:
            img = fused_add_gate(img, img_mlp_out, img_mod2_gate)
            return img, txt

        txt, txt_norm2 = _joy_gated_residual_norm(
            txt,
            self.txt_attn_proj(txt_attn)[0],
            txt_mod1_gate,
            self.fused_modulate_txt_norm2,
            txt_mod2_shift,
            txt_mod2_scale,
        )
        txt_mlp_out = self.txt_mlp(txt_norm2)

        if defer_mlp_residual:
            return img, txt, (img_mlp_out, img_mod2_gate), (txt_mlp_out, txt_mod2_gate)

        img = fused_add_gate(img, img_mlp_out, img_mod2_gate)
        txt = fused_add_gate(txt, txt_mlp_out, txt_mod2_gate)
        return img, txt


class JoyTransformer3DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    """
    JoyImage Transformer 3D Model for image generation.

    """

    _fsdp_shard_conditions = [is_blocks_or_double_blocks]
    _compile_conditions = [is_blocks_or_double_blocks]
    param_names_mapping = JoyImageDiTConfig().param_names_mapping
    reverse_param_names_mapping = JoyImageDiTConfig().reverse_param_names_mapping
    lora_param_names_mapping = JoyImageDiTConfig().lora_param_names_mapping

    def __init__(
        self,
        config: JoyImageDiTConfig,
        hf_config: dict[str, Any],
        quant_config: Optional[QuantizationConfig] = None,
    ) -> None:
        super().__init__(
            config=config,
            hf_config=hf_config,
        )
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels or config.in_channels
        self.patch_size = config.patch_size
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.rope_dim_list = config.rope_dim_list
        self.mm_double_blocks_depth = config.mm_double_blocks_depth
        self.rope_theta = config.rope_theta
        self.quant_config = quant_config
        self.num_channels_latents = self.out_channels

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"Hidden size {self.hidden_size} must be divisible by num_attention_heads {self.num_attention_heads}"
            )

        # Image projection (patch embedding)
        self.img_in = nn.Conv3d(
            self.in_channels,
            self.hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

        # Condition embedding
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=self.hidden_size,
            time_freq_dim=config.freq_dim,
            text_embed_dim=config.text_states_dim,
        )

        # Double blocks (DiT layers)
        self.double_blocks = nn.ModuleList(
            [
                MMDoubleStreamBlock(
                    self.hidden_size,
                    self.num_attention_heads,
                    mlp_width_ratio=config.mlp_width_ratio,
                    supported_attention_backends=self._supported_attention_backends,
                    quant_config=quant_config,
                    prefix=f"{config.prefix}.double_blocks.{i}",
                )
                for i in range(self.mm_double_blocks_depth)
            ]
        )
        # Layerwise offload expects ModuleList names here.
        self.layer_names = ["double_blocks"]

        # Output norm & projection
        self.norm_out = nn.LayerNorm(
            self.hidden_size, elementwise_affine=False, eps=1e-6
        )
        self.proj_out = ReplicatedLinear(
            self.hidden_size,
            self.out_channels * math.prod(self.patch_size),
            quant_config=quant_config,
            prefix="proj_out",
        )
        self.__post_init__()

        self.sp_size = get_sp_world_size()
        self.rotary_emb = NDRotaryEmbedding(
            rope_dim_list=config.rope_dim_list,
            rope_theta=config.rope_theta,
            dtype=torch.float32,
        )

    @lru_cache(maxsize=1)
    def _compute_rope_for_local_shard(
        self,
        local_len: int,
        rank: int,
        vae_image_sizes: tuple[tuple[int, int, int], ...],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        token_start = rank * local_len
        token_indices = torch.arange(
            token_start,
            token_start + local_len,
            device=device,
            dtype=torch.long,
        )
        positions = torch.zeros(local_len, 3, device=device, dtype=torch.long)

        cumsum = 0
        current_t_offset = 0
        for t, h, w in vae_image_sizes:
            item_size = t * h * w
            mask = (token_indices >= cumsum) & (token_indices < cumsum + item_size)
            if mask.any():
                local_idx = token_indices[mask] - cumsum
                frame_stride = h * w
                positions[mask, 0] = local_idx // frame_stride + current_t_offset
                positions[mask, 1] = (local_idx % frame_stride) // w
                positions[mask, 2] = local_idx % w
            cumsum += item_size
            current_t_offset += t

        return self.rotary_emb.forward_uncached(positions)

    @lru_cache(maxsize=1)
    def _compute_vis_freqs_cis(
        self,
        local_len: int,
        rank: int,
        vae_image_sizes: tuple[tuple[int, int, int], ...],
        device: torch.device,
    ) -> torch.Tensor:
        freqs_cos, freqs_sin = self._compute_rope_for_local_shard(
            local_len,
            rank,
            vae_image_sizes,
            device,
        )
        return torch.cat(
            [
                freqs_cos.to(dtype=torch.float32).contiguous(),
                freqs_sin.to(dtype=torch.float32).contiguous(),
            ],
            dim=-1,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_mask: torch.Tensor | list[torch.Tensor] | None = None,
        vis_freqs_cis: torch.Tensor | None = None,
        txt_freqs_cis: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Forward pass through JoyImage Transformer."""
        forward_batch = get_forward_context().forward_batch
        fuse_image_gelu = forward_batch is not None and quality_allows(
            forward_batch.sampling_params.quality, "high"
        )
        sequence_shard_enabled = (
            forward_batch is not None
            and getattr(forward_batch, "enable_sequence_shard", False)
            and self.sp_size > 1
        )

        batch_size = hidden_states.shape[0]

        if not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]

        if isinstance(encoder_hidden_states_mask, list):
            encoder_hidden_states_mask = encoder_hidden_states_mask[0]

        cond_batch = int(encoder_hidden_states.shape[0])
        if cond_batch != int(batch_size):
            if cond_batch <= 0 or int(batch_size) % cond_batch != 0:
                raise ValueError(
                    "JoyImage conditioning batch mismatch: "
                    f"hidden_states batch={batch_size}, "
                    f"encoder_hidden_states batch={cond_batch}."
                )
            repeat_factor = int(batch_size) // cond_batch
            encoder_hidden_states = encoder_hidden_states.repeat_interleave(
                repeat_factor, dim=0
            )
            if encoder_hidden_states_mask is not None:
                encoder_hidden_states_mask = (
                    encoder_hidden_states_mask.repeat_interleave(repeat_factor, dim=0)
                )

        # Prepare img
        x = rearrange(hidden_states, "b n c p1 p2 p3 -> (b n) c p1 p2 p3")
        x = self.img_in(x)
        img = rearrange(x, "(b n) d 1 1 1 -> b n d", b=batch_size)

        seq_len_orig = img.shape[1]
        seq_shard_pad = 0
        if sequence_shard_enabled:
            if seq_len_orig % self.sp_size != 0:
                seq_shard_pad = self.sp_size - (seq_len_orig % self.sp_size)
                pad = torch.zeros(
                    (batch_size, seq_shard_pad, img.shape[2]),
                    dtype=img.dtype,
                    device=img.device,
                )
                img = torch.cat([img, pad], dim=1)
            sp_rank = get_sp_group().rank_in_group
            local_seq_len = img.shape[1] // self.sp_size
            img = img.view(batch_size, self.sp_size, local_seq_len, img.shape[2])[
                :, sp_rank, :, :
            ].contiguous()

        # Compute rope in model for all SP modes
        if forward_batch is not None and forward_batch.vae_image_sizes is not None:
            vae_image_sizes = tuple(tuple(s) for s in forward_batch.vae_image_sizes)
            local_len = img.shape[1]
            rank = get_sp_group().rank_in_group if self.sp_size > 1 else 0
            vis_freqs_cis = self._compute_vis_freqs_cis(
                local_len,
                rank,
                vae_image_sizes,
                img.device,
            )

        _, vec, txt, _ = self.condition_embedder(timestep, encoder_hidden_states)
        if vec.shape[-1] > self.hidden_size:
            vec = vec.unflatten(1, (_MODULATION_FACTOR, -1))

        txt_suffix_len = txt.shape[1] if sequence_shard_enabled else 0

        # Defer complex RoPE table creation unless the fallback path runs.
        vis_complex_freqs = None
        txt_complex_freqs = None

        num_blocks = len(self.double_blocks)
        can_defer_cross_block = (
            num_blocks > 1
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not any(_module_has_hooks(b) for b in self.double_blocks)
        )
        pending_img_res = None
        pending_txt_res = None

        # Pass through DiT blocks
        for block_idx, block in enumerate(self.double_blocks):
            is_last = block_idx == num_blocks - 1
            skip_txt_post_attn = (
                is_last
                and not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
                and not _module_has_hooks(block)
                and not _module_has_hooks(block.txt_attn_proj)
                and not _module_has_hooks(block.txt_mlp)
                and not _module_has_hooks(block.fused_modulate_txt_norm2)
            )
            defer_this = can_defer_cross_block and not is_last
            if defer_this:
                img, txt, pending_img_res, pending_txt_res = block(
                    img,
                    txt,
                    vec,
                    vis_freqs_cis,
                    txt_freqs_cis,
                    vis_complex_freqs=vis_complex_freqs,
                    txt_complex_freqs=txt_complex_freqs,
                    num_replicated_suffix=txt_suffix_len,
                    fuse_image_gelu=fuse_image_gelu,
                    pending_img_residual=pending_img_res,
                    pending_txt_residual=pending_txt_res,
                    defer_mlp_residual=True,
                )
            else:
                img, txt = block(
                    img,
                    txt,
                    vec,
                    vis_freqs_cis,
                    txt_freqs_cis,
                    vis_complex_freqs=vis_complex_freqs,
                    txt_complex_freqs=txt_complex_freqs,
                    num_replicated_suffix=txt_suffix_len,
                    fuse_image_gelu=fuse_image_gelu,
                    pending_img_residual=pending_img_res,
                    pending_txt_residual=pending_txt_res,
                    skip_txt_post_attn=skip_txt_post_attn,
                )
                pending_img_res = None
                pending_txt_res = None

        if sequence_shard_enabled:
            img = img.contiguous()
            img = sequence_model_parallel_all_gather(img, dim=1)
            if seq_shard_pad > 0:
                img = img[:, :seq_len_orig, :]

        img, _ = self.proj_out(self.norm_out(img))

        # Restore patch layout expected by downstream latent decoding.
        img = rearrange(
            img,
            "b n (pt ph pw c) -> b n c pt ph pw",
            pt=self.patch_size[0],
            ph=self.patch_size[1],
            pw=self.patch_size[2],
            c=self.out_channels,
        )

        return img


class JoyImageEditTransformer3DModel(JoyTransformer3DModel):
    """Backward-compatible alias for JoyImageEdit model configs."""

    pass


EntryClass = [JoyTransformer3DModel, JoyImageEditTransformer3DModel]
