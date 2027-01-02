# Copyright 2025 The NVIDIA Team and The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native Cosmos Predict2 image transformer used by Anima."""

import math

import torch
from diffusers.models.embeddings import Timesteps
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    is_plain_layer_norm,
    modulate_scale_shift,
    residual_gate_add,
    tensors_equal,
    try_gelu_erf_lookup,
)
from sglang.kernels.ops.diffusion.norm.flux2_gated_resnorm_jit import (
    try_anima_gated_resnorm,
)
from sglang.multimodal_gen.configs.models.dits.anima import AnimaDiTConfig
from sglang.multimodal_gen.configs.models.fsdp import is_module_list_entry_in
from sglang.multimodal_gen.runtime.cache.conditioning import (
    _inference_cache,
    conditioning_weights_epoch,
)
from sglang.multimodal_gen.runtime.distributed import get_tp_world_size, get_world_size
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_classifier_free_guidance_world_size,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    gather_seq,
    shard_like,
    shard_seq,
    tail_attn_meta,
)
from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import (
    ColumnParallelLinearWithLoRA,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    DENOISING_LOOP_STATE,
    get_forward_context,
    get_forward_context_or_none,
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.dits.common import (
    dense_cudnn_capture_mode,
    layernorm_modulate_bitexact,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.utils import is_device_stream_capturing

logger = init_logger(__name__)


_ANIMA_LN_MOD = BitExactFusionGate("Anima LayerNorm modulation", per_signature=True)
_ANIMA_RESNORM = BitExactFusionGate(
    "Anima gated residual LayerNorm", per_signature=True
)
_ANIMA_ROPE = BitExactFusionGate("Anima FP32 RoPE", per_signature=True)
_ANIMA_GELU = BitExactFusionGate("Anima BF16 erf GELU", per_signature=True)
_ANIMA_NORM_ROPE = BitExactFusionGate("Anima RMSNorm and FP32 RoPE", per_signature=True)


def _anima_npu_lossless_fusions_enabled() -> bool:
    return request_allows_lossless() and not get_bool_env_var(
        "SGLANG_ENABLE_DETERMINISTIC_INFERENCE"
    )


def _anima_rope_eager(q, k, cos, sin):
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    return (
        (q.float() * cos + torch.cat((-q2, q1), -1).float() * sin).to(q.dtype),
        (k.float() * cos + torch.cat((-k2, k1), -1).float() * sin).to(k.dtype),
    )


def _anima_rope(q, k, cos, sin):
    if (
        not torch.compiler.is_compiling()
        and q.is_cuda
        and torch.version.hip is None
        and not _ANIMA_ROPE.disabled
    ):
        from sglang.kernels.ops.diffusion import (
            can_use_fused_rope_rotate_half_fp32,
            fused_rope_rotate_half_fp32,
        )

        if can_use_fused_rope_rotate_half_fp32(q, k, cos, sin):
            return _ANIMA_ROPE.run(
                lambda: fused_rope_rotate_half_fp32(q, k, cos, sin),
                lambda: _anima_rope_eager(q, k, cos, sin),
                sig=(q.device, q.dtype, q.shape),
                equal=tensors_equal,
                logger=logger,
            )
    return _anima_rope_eager(q, k, cos, sin)


def _is_anima_block(name, module):
    return is_module_list_entry_in(name, ("transformer_blocks",))


def _anima_residual_add(residual, update, gate):
    # Fuse in BCG warmup/capture; dispatch overhead outweighs the savings in eager.
    if is_in_breakable_cuda_graph() and not torch.compiler.is_compiling():
        return residual_gate_add(residual, update, gate)
    return residual + gate * update


class AnimaPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        channels = config.in_channels + int(config.concat_padding_mask)
        self.proj = ReplicatedLinear(
            channels * math.prod(config.patch_size), config.hidden_size, bias=False
        )

    def forward(self, x):
        b, c, t, h, w = x.shape
        pt, ph, pw = self.patch_size
        x = x.reshape(b, c, t // pt, pt, h // ph, ph, w // pw, pw)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4).flatten(1, 3)
        return self.proj(x)[0]


class AnimaRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.attention_head_dim
        self.dims = (d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6))
        self.scales = config.rope_scale
        self.patch_size = config.patch_size

    def forward(self, x):
        shape = [size // patch for size, patch in zip(x.shape[-3:], self.patch_size)]
        freqs = []
        for axis, (dim, scale) in enumerate(zip(self.dims, self.scales)):
            theta = 10000.0 * scale ** (dim / (dim - 2))
            inv = 1.0 / (
                theta ** (torch.arange(0, dim, 2, device=x.device).float() / dim)
            )
            angles = torch.outer(
                torch.arange(shape[axis], device=x.device).float(), inv
            )
            view = [1, 1, 1, dim // 2]
            view[axis] = shape[axis]
            freqs.append(angles.view(view).expand(*shape, dim // 2))
        angles = torch.cat(freqs * 2, dim=-1).flatten(0, 2)
        return angles.cos(), angles.sin()


class AnimaTimeEmbedding(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.time_proj = Timesteps(
            hidden_size, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.t_embedder = nn.Module()
        self.t_embedder.linear_1 = ReplicatedLinear(
            hidden_size, hidden_size, bias=False
        )
        self.t_embedder.linear_2 = ReplicatedLinear(
            hidden_size, 3 * hidden_size, bias=False
        )
        self.norm = RMSNorm(hidden_size, eps=1e-6)

    def forward(self, timestep, dtype):
        x = self.time_proj(timestep).to(dtype)
        emb = self.t_embedder.linear_1(x)[0]
        emb = self.t_embedder.linear_2(torch.nn.functional.silu(emb))[0]
        return emb, self.norm(x)


class AnimaAdaLayerNorm(nn.Module):
    def __init__(self, hidden_size, rank, gated=True):
        super().__init__()
        self.gated = gated
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear_1 = ReplicatedLinear(hidden_size, rank, bias=False)
        self.linear_2 = ReplicatedLinear(
            rank, (3 if gated else 2) * hidden_size, bias=False
        )

    def _project_modulation_from_activated(self, activated, temb):
        modulation = self.linear_1(activated)[0]
        modulation = self.linear_2(modulation)[0]
        modulation = modulation + temb[..., : modulation.shape[-1]]
        return modulation.unsqueeze(1).chunk(3 if self.gated else 2, dim=-1)

    def project_modulation(self, embedded_timestep, temb):
        return self._project_modulation_from_activated(
            torch.nn.functional.silu(embedded_timestep), temb
        )

    def forward(
        self, x, embedded_timestep, temb, values=None, silu_embedded_timestep=None
    ):
        if values is None:
            values = _project_anima_modulation(
                self,
                embedded_timestep,
                temb,
                silu_embedded_timestep=silu_embedded_timestep,
            )
        shift, scale = values[:2]
        if (
            is_in_breakable_cuda_graph()
            and not torch.compiler.is_compiling()
            and x.is_contiguous()
        ):
            out = layernorm_modulate_bitexact(
                _ANIMA_LN_MOD,
                self.norm,
                x,
                scale.squeeze(1),
                shift.squeeze(1),
                lambda: self._modulate(x, scale, shift),
                sig=(x.device, x.shape, scale.stride(0), self.norm.eps),
            )
        else:
            out = self._modulate(x, scale, shift)
        return (out, values[2]) if self.gated else out

    def _modulate(self, x, scale, shift):
        norm_x = self.norm(x)
        if (
            norm_x.is_cuda
            and norm_x.dtype in (torch.float16, torch.bfloat16)
            and not torch.compiler.is_compiling()
        ):
            # Batched chunk views are strided; only copy the small [B, D] rows.
            return modulate_scale_shift(
                norm_x, scale.squeeze(1).contiguous(), shift.squeeze(1).contiguous()
            )
        return norm_x * (1 + scale) + shift


_DEFAULT_ANIMA_PROJECT_MODULATION = AnimaAdaLayerNorm.project_modulation
_DEFAULT_ANIMA_NORM_FORWARD = AnimaAdaLayerNorm.forward


def _can_pass_silu_to_norm(norm) -> bool:
    return (
        type(norm) is AnimaAdaLayerNorm
        and type(norm).forward is _DEFAULT_ANIMA_NORM_FORWARD
        and "forward" not in vars(norm)
        and norm._compiled_call_impl is None
        and not norm._forward_pre_hooks
        and not norm._forward_hooks
    )


def _project_anima_modulation(
    norm: AnimaAdaLayerNorm,
    embedded_timestep,
    temb,
    silu_embedded_timestep=None,
):
    if (
        silu_embedded_timestep is not None
        and type(norm).project_modulation is _DEFAULT_ANIMA_PROJECT_MODULATION
        and "project_modulation" not in vars(norm)
    ):
        return norm._project_modulation_from_activated(silu_embedded_timestep, temb)
    return norm.project_modulation(embedded_timestep, temb)


class AnimaAttention(nn.Module):
    def __init__(self, config, cross_attention, quant_config, prefix):
        super().__init__()
        self.heads = config.num_attention_heads // get_tp_world_size()
        self.head_dim = config.attention_head_dim
        size = config.hidden_size
        context_size = config.text_embed_dim if cross_attention else size
        self.to_q = ColumnParallelLinear(
            size, size, bias=False, quant_config=quant_config, prefix=f"{prefix}.to_q"
        )
        self.to_k = ColumnParallelLinear(
            context_size,
            size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_k",
        )
        self.to_v = ColumnParallelLinear(
            context_size,
            size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.to_v",
        )
        self.to_out = nn.ModuleList(
            [
                RowParallelLinear(
                    size,
                    size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.to_out.0",
                )
            ]
        )
        self.norm_q = RMSNorm(self.head_dim, eps=1e-6)
        self.norm_k = RMSNorm(self.head_dim, eps=1e-6)
        self.attn = USPAttention(
            self.heads,
            self.head_dim,
            global_num_heads=config.num_attention_heads,
            is_cross_attention=cross_attention,
            skip_sequence_parallel=cross_attention,
            capture_dense_attention=dense_cudnn_capture_mode(
                current_platform.get_device_capability(),
                quant_config,
                supported_sms=((10, 3),),
            ),
            prefix=prefix,
        )

    def _project_kv(self, context):
        shape = (self.heads, self.head_dim)
        k = self.to_k(context)[0].unflatten(-1, shape)
        v = self.to_v(context)[0].unflatten(-1, shape)
        return k, v

    def project_context_kv(self, context):
        k, v = self._project_kv(context)
        return self.norm_k(k), v

    def _norm_rope(self, q, k, cos, sin):
        q_norm, k_norm = self.norm_q, self.norm_k

        def reference():
            normalized_k = self.norm_k(k)
            return _anima_rope(self.norm_q(q), normalized_k, cos, sin)

        if q.device.type == "npu":
            if (
                torch.compiler.is_compiling()
                or not _anima_npu_lossless_fusions_enabled()
                or nn.modules.module._global_forward_hooks
                or nn.modules.module._global_forward_pre_hooks
                or any(
                    type(norm) is not RMSNorm
                    or norm._forward_method != norm.forward_npu
                    or "forward" in vars(norm)
                    or norm._compiled_call_impl is not None
                    or norm._forward_hooks
                    or norm._forward_pre_hooks
                    or norm.cast_x_before_out_mul
                    or norm.variance_size_override is not None
                    for norm in (q_norm, k_norm)
                )
                or q_norm.variance_epsilon != k_norm.variance_epsilon
            ):
                return reference()
            from sglang.kernels.ops.attention.anima_qk_norm_rope_npu_triton import (
                anima_qk_rmsnorm_rope_npu,
                can_use_anima_qk_rmsnorm_rope_npu,
            )

            eps = q_norm.variance_epsilon
            if can_use_anima_qk_rmsnorm_rope_npu(
                q, k, q_norm.weight, k_norm.weight, cos, sin, eps=eps
            ):
                return anima_qk_rmsnorm_rope_npu(
                    q, k, q_norm.weight, k_norm.weight, cos, sin, eps=eps
                )
            return reference()

        if (
            torch.compiler.is_compiling()
            or not q.is_cuda
            or q.dtype != torch.bfloat16
            or _ANIMA_NORM_ROPE.disabled
            or not current_arch().is_sm_at_least(10)
            or nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
            or any(
                type(norm) is not RMSNorm
                or norm._forward_method != norm.forward_cuda
                or "forward" in vars(norm)
                or norm._compiled_call_impl is not None
                or norm._forward_hooks
                or norm._forward_pre_hooks
                or norm.cast_x_before_out_mul
                or norm.variance_size_override is not None
                for norm in (q_norm, k_norm)
            )
            or q_norm.variance_epsilon != k_norm.variance_epsilon
        ):
            return reference()
        from sglang.kernels.ops.diffusion import prepare_rmsnorm_rope_rotate_half_fp32

        eps = q_norm.variance_epsilon
        launch = prepare_rmsnorm_rope_rotate_half_fp32(
            q, k, q_norm.weight, k_norm.weight, cos, sin, eps
        )
        if launch is None:
            return reference()
        return _ANIMA_NORM_ROPE.run(
            launch,
            reference,
            sig=(q.device, q.shape, eps),
            equal=tensors_equal,
            logger=logger,
        )

    def forward(self, x, context=None, rope=None, attn_mask_meta=None):
        q = self.to_q(x)[0].unflatten(-1, (self.heads, self.head_dim))
        if context is None and rope is not None:
            k, v = self._project_kv(x)
            q, k = self._norm_rope(q, k, *rope)
        else:
            if isinstance(context, tuple):
                k, v = context
            else:
                k, v = self.project_context_kv(x if context is None else context)
            q = self.norm_q(q)
            if rope is not None:
                q, k = _anima_rope(q, k, *rope)
        out = self.attn(q, k, v, attn_mask_meta=attn_mask_meta).flatten(2)
        return self.to_out[0](out)[0]


def _ffn_gelu(x: torch.Tensor) -> torch.Tensor:
    if torch.compiler.is_compiling() or torch.is_grad_enabled() or not x.is_cuda:
        return torch.nn.functional.gelu(x)

    sig = (x.device, x.shape)
    if not _ANIMA_GELU.can_attempt(sig):
        return torch.nn.functional.gelu(x)
    out = try_gelu_erf_lookup(x)
    if out is None:
        return torch.nn.functional.gelu(x)
    if _ANIMA_GELU.is_verified(sig):
        return out
    return _ANIMA_GELU.accept_or_fallback(
        out,
        torch.nn.functional.gelu(x),
        sig=sig,
        logger=logger,
        # Include signed zero and NaN payloads in the first-use check.
        equal=lambda a, b: torch.equal(a.view(torch.int16), b.view(torch.int16)),
    )


class AnimaFeedForward(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        size = config.hidden_size
        inner = int(size * config.mlp_ratio)
        projection = nn.Module()
        projection.proj = ColumnParallelLinear(
            size,
            inner,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.net.0.proj",
        )
        self.net = nn.ModuleList(
            [
                projection,
                nn.Identity(),
                RowParallelLinear(
                    inner,
                    size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.net.2",
                ),
            ]
        )

    def forward(self, x):
        x = _ffn_gelu(self.net[0].proj(x)[0])
        return self.net[2](x)[0]


def _residual_then_norm(
    norm,
    residual,
    update,
    gate,
    embedded_timestep,
    temb,
    values,
    *,
    silu_embedded_timestep=None,
):
    def eager(projected=None):
        result = _anima_residual_add(residual, update, gate)
        vals = values if projected is None else projected
        if vals is not None:
            out = norm(result, embedded_timestep, temb, values=vals)
        elif silu_embedded_timestep is not None and _can_pass_silu_to_norm(norm):
            out = norm(
                result,
                embedded_timestep,
                temb,
                silu_embedded_timestep=silu_embedded_timestep,
            )
        else:
            out = norm(result, embedded_timestep, temb)
        if norm.gated:
            x, next_gate = out
            return x, result, next_gate
        return out, result, None

    # Preserve module calls when a wrapper or hook observes either normalization.
    if residual.device.type == "npu":
        if (
            torch.compiler.is_compiling()
            or torch.is_grad_enabled()
            or norm.training
            or not _anima_npu_lossless_fusions_enabled()
            or not _can_pass_silu_to_norm(norm)
            or not is_plain_layer_norm(norm.norm, 2048)
            or nn.modules.module._global_forward_pre_hooks
            or nn.modules.module._global_forward_hooks
            or "forward" in vars(norm.norm)
            or norm.norm._compiled_call_impl is not None
            or norm.norm._forward_pre_hooks
            or norm.norm._forward_hooks
        ):
            return eager()
        projected = values
        if projected is None:
            if (
                "project_modulation" in vars(norm)
                or type(norm).project_modulation
                is not _DEFAULT_ANIMA_PROJECT_MODULATION
            ):
                return eager()
            projected = _project_anima_modulation(
                norm,
                embedded_timestep,
                temb,
                silu_embedded_timestep=silu_embedded_timestep,
            )
        shift, scale = projected[:2]
        next_gate = projected[2] if norm.gated else None
        from sglang.kernels.ops.layernorm.anima_gated_resnorm_npu_triton import (
            anima_gated_resnorm_npu,
            can_use_anima_gated_resnorm_npu,
        )

        if can_use_anima_gated_resnorm_npu(
            residual, update, gate, scale, shift, eps=norm.norm.eps
        ):
            out, res_out = anima_gated_resnorm_npu(
                residual, update, gate, scale, shift, eps=norm.norm.eps
            )
            return out, res_out, next_gate
        return eager(projected)

    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or norm.training
        or not current_arch().is_sm_at_least(10)
        or not _can_pass_silu_to_norm(norm)
        or not is_plain_layer_norm(norm.norm, 2048)
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or "forward" in vars(norm.norm)
        or norm.norm._compiled_call_impl is not None
        or norm.norm._forward_pre_hooks
        or norm.norm._forward_hooks
    ):
        return eager()
    projected = values
    if projected is None:
        if (
            "project_modulation" in vars(norm)
            or type(norm).project_modulation is not _DEFAULT_ANIMA_PROJECT_MODULATION
        ):
            return eager()
        projected = _project_anima_modulation(
            norm,
            embedded_timestep,
            temb,
            silu_embedded_timestep=silu_embedded_timestep,
        )
    shift, scale = projected[:2]
    next_gate = projected[2] if norm.gated else None
    sig = (residual.device, residual.shape, norm.norm.eps)
    if not _ANIMA_RESNORM.can_attempt(sig):
        return eager(projected)
    try:
        pair = try_anima_gated_resnorm(
            residual, update, gate, scale, shift, norm.norm.eps
        )
    except Exception as exc:
        _ANIMA_RESNORM.on_exception(exc, logger=logger)
        return eager(projected)
    if pair is None:
        return eager(projected)
    if not _ANIMA_RESNORM.is_verified(sig):
        ref_out, ref_res, _ = eager(projected)
        pair = _ANIMA_RESNORM.accept_or_fallback(
            pair, (ref_out, ref_res), sig=sig, equal=tensors_equal, logger=logger
        )
    return pair[0], pair[1], next_gate


class AnimaTransformerBlock(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        size, rank = config.hidden_size, config.adaln_lora_dim
        self.norm1 = AnimaAdaLayerNorm(size, rank)
        self.attn1 = AnimaAttention(config, False, quant_config, f"{prefix}.attn1")
        self.norm2 = AnimaAdaLayerNorm(size, rank)
        self.attn2 = AnimaAttention(config, True, quant_config, f"{prefix}.attn2")
        self.norm3 = AnimaAdaLayerNorm(size, rank)
        self.ff = AnimaFeedForward(config, quant_config, f"{prefix}.ff")

    def _forward_with_deferred_residual(
        self,
        hidden_states,
        encoder_hidden_states,
        embedded_timestep,
        temb,
        rope,
        attn_mask_meta=None,
        modulations=None,
        *,
        pending_ff=None,
        defer_ff_residual=False,
        silu_embedded_timestep=None,
    ):
        mod0 = None if modulations is None else modulations[0]
        if pending_ff is not None:
            prev_update, prev_gate = pending_ff
            x, hidden_states, gate = _residual_then_norm(
                self.norm1,
                hidden_states,
                prev_update,
                prev_gate,
                embedded_timestep,
                temb,
                mod0,
                silu_embedded_timestep=silu_embedded_timestep,
            )
        else:
            kw = {} if mod0 is None else {"values": mod0}
            if (
                mod0 is None
                and silu_embedded_timestep is not None
                and _can_pass_silu_to_norm(self.norm1)
            ):
                kw["silu_embedded_timestep"] = silu_embedded_timestep
            x, gate = self.norm1(hidden_states, embedded_timestep, temb, **kw)
        x, hidden_states, gate = _residual_then_norm(
            self.norm2,
            hidden_states,
            self.attn1(x, rope=rope, attn_mask_meta=attn_mask_meta),
            gate,
            embedded_timestep,
            temb,
            None if modulations is None else modulations[1],
            silu_embedded_timestep=silu_embedded_timestep,
        )
        x, hidden_states, gate = _residual_then_norm(
            self.norm3,
            hidden_states,
            self.attn2(x, context=encoder_hidden_states),
            gate,
            embedded_timestep,
            temb,
            None if modulations is None else modulations[2],
            silu_embedded_timestep=silu_embedded_timestep,
        )
        ff_out = self.ff(x)
        if defer_ff_residual:
            return hidden_states, (ff_out, gate)
        return _anima_residual_add(hidden_states, ff_out, gate)

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        embedded_timestep,
        temb,
        rope,
        attn_mask_meta=None,
        modulations=None,
    ):
        return self._forward_with_deferred_residual(
            hidden_states,
            encoder_hidden_states,
            embedded_timestep,
            temb,
            rope,
            attn_mask_meta=attn_mask_meta,
            modulations=modulations,
        )


_DEFAULT_ANIMA_BLOCK_FORWARD = AnimaTransformerBlock.forward


class AnimaTransformer3DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    _aliases = ["CosmosTransformer3DModel"]
    _fsdp_shard_conditions = [_is_anima_block]
    _compile_conditions = [_is_anima_block]
    layer_names = ["transformer_blocks"]
    param_names_mapping = {}
    reverse_param_names_mapping = {}

    def __init__(self, config: AnimaDiTConfig, hf_config, quant_config=None, **kwargs):
        super().__init__(config=config, hf_config=hf_config)
        arch = self.config
        if (
            arch.extra_pos_embed_type
            or arch.use_crossattn_projection
            or arch.img_context_dim_in
        ):
            raise ValueError(
                "Only Anima's Cosmos image transformer architecture is supported"
            )
        if arch.num_attention_heads % get_tp_world_size():
            raise ValueError("Anima attention heads must be divisible by TP size")
        self._unquantized = quant_config is None
        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.in_channels
        self.patch_embed = AnimaPatchEmbed(arch)
        self.rope = AnimaRotaryEmbedding(arch)
        self.time_embed = AnimaTimeEmbedding(arch.hidden_size)
        self.transformer_blocks = nn.ModuleList(
            [
                AnimaTransformerBlock(arch, quant_config, f"transformer_blocks.{i}")
                for i in range(arch.num_layers)
            ]
        )
        self.norm_out = AnimaAdaLayerNorm(
            arch.hidden_size, arch.adaln_lora_dim, gated=False
        )
        self.proj_out = ReplicatedLinear(
            arch.hidden_size, math.prod(arch.patch_size) * arch.out_channels, bias=False
        )
        self.__post_init__()

    def _step_modulations(self, timestep, embedded_timestep, temb):
        if (
            torch.compiler.is_compiling()
            or torch.is_grad_enabled()
            or is_in_breakable_cuda_graph()
            or is_device_stream_capturing(embedded_timestep.device)
            or self.layerwise_offload_managers
            or type(self.time_embed) is not AnimaTimeEmbedding
            or "forward" in vars(self.time_embed)
            or not all(
                type(block) is AnimaTransformerBlock and "forward" not in vars(block)
                for block in self.transformer_blocks
            )
        ):
            return None
        ctx = get_forward_context()
        req = ctx.forward_batch
        if (
            req is None
            or not req.do_classifier_free_guidance
            or get_classifier_free_guidance_world_size() != 1
        ):
            return None
        norms = [
            norm
            for block in self.transformer_blocks
            for norm in (block.norm1, block.norm2, block.norm3)
        ] + [self.norm_out]
        if not all(
            type(norm) is AnimaAdaLayerNorm
            and "forward" not in vars(norm)
            and type(norm.linear_1) is ReplicatedLinear
            and type(norm.linear_2) is ReplicatedLinear
            for norm in norms
        ):
            return None
        cached = req.extra.setdefault(DENOISING_LOOP_STATE, {}).setdefault(
            "anima_modulations", {}
        )
        key = (ctx.current_timestep, embedded_timestep.device, embedded_timestep.dtype)
        entry = cached.get(id(self))
        if entry is not None and entry[0] is timestep and entry[1] == key:
            return entry[2]
        # CFG branches share this tensor. Retain it to prevent id reuse, and keep
        # only the latest step; the denoising stage drops the state before decode.
        values = self._shared_step_modulations(norms, embedded_timestep, temb)
        if values is None:
            values = [
                norm.project_modulation(embedded_timestep, temb) for norm in norms
            ]
        cached[id(self)] = (timestep, key, values)
        return values

    def _shared_step_modulations(self, norms, embedded_timestep, temb):
        if (
            not self._unquantized
            or type(embedded_timestep) is not torch.Tensor
            or type(temb) is not torch.Tensor
            or not embedded_timestep.is_cuda
            or embedded_timestep.dtype != torch.bfloat16
            or embedded_timestep.shape != (1, 2048)
            or temb.shape != (1, 6144)
            or temb.device != embedded_timestep.device
            or temb.dtype != embedded_timestep.dtype
            or embedded_timestep.requires_grad
            or temb.requires_grad
            or not embedded_timestep.is_contiguous()
            or not temb.is_contiguous()
            or not current_arch().is_sm_at_least(10)
            or get_world_size() != 1
        ):
            return None
        cache = _inference_cache(self)
        # Each block norm projects shift, scale and gate. The output norm has no gate.
        size = (3 * len(norms) - 1) * embedded_timestep.nbytes
        if cache is None or size > cache.max_bytes:
            return None
        if (
            nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
        ):
            return None
        for i, norm in enumerate(norms):
            if (
                norm.gated != (i < len(norms) - 1)
                or "project_modulation" in vars(norm)
                or type(norm).project_modulation
                is not _DEFAULT_ANIMA_PROJECT_MODULATION
            ):
                return None
            for linear in (norm.linear_1, norm.linear_2):
                if (
                    "forward" in vars(linear)
                    or linear._forward_hooks
                    or linear._forward_pre_hooks
                ):
                    return None

        # Store one bounded tensor so a cache hit copies the table only once.
        def project():
            return torch.stack(
                [
                    part
                    for norm in norms
                    for part in norm.project_modulation(embedded_timestep, temb)
                ]
            )

        # The two BF16 inputs have fixed widths. Hash their concatenated bytes
        # in one device-to-host transfer per step.
        key = torch.cat((embedded_timestep, temb), dim=-1)
        table = cache.run(
            self,
            "anima_step_modulations",
            (conditioning_weights_epoch(), key),
            {},
            project,
            keep_on_device=True,
        )
        rows = table.unbind()
        return [rows[i : i + 3] for i in range(0, len(rows), 3)]

    def _text_kvs(self, source, context):
        if (
            not self._unquantized
            or not context.is_cuda
            or torch.compiler.is_compiling()
            or torch.is_grad_enabled()
            or is_in_breakable_cuda_graph()
            or is_device_stream_capturing(context.device)
            or self.layerwise_offload_managers
        ):
            return None
        ctx = get_forward_context_or_none()
        req = ctx.forward_batch if ctx is not None else None
        projections = (ColumnParallelLinear, ColumnParallelLinearWithLoRA)
        if req is None or not all(
            type(block) is AnimaTransformerBlock
            and "forward" not in vars(block)
            and type(block.attn2) is AnimaAttention
            and "forward" not in vars(block.attn2)
            and type(block.attn2.to_k) in projections
            and type(block.attn2.to_v) in projections
            for block in self.transformer_blocks
        ):
            return None
        # Only the two fixed conditioning tensors live for the whole loop.
        if getattr(req, "prompt_embeds", None) and source is req.prompt_embeds[0]:
            branch = "positive"
        elif (
            getattr(req, "negative_prompt_embeds", None)
            and source is req.negative_prompt_embeds[0]
        ):
            branch = "negative"
        else:
            return None
        cache = req.extra.setdefault(DENOISING_LOOP_STATE, {}).setdefault(
            "anima_kv", {}
        )
        key = (id(self), branch)
        # Adapters are fixed within a loop, but their scale may change each
        # step. Replace stale K/V instead of retaining a copy per scale.
        signature = (context.device, context.dtype, req.runtime_lora_scale)
        entry = cache.get(key)
        if entry is None or entry[0] is not source or entry[1] != signature:
            cache.pop(key, None)
            del entry
            tokens = math.prod(context.shape[:-1])
            if (
                req.do_classifier_free_guidance
                and get_classifier_free_guidance_world_size() == 1
            ):
                tokens = sum(
                    math.prod(embeds[0].shape[:-1])
                    for embeds in (req.prompt_embeds, req.negative_prompt_embeds)
                    if embeds
                )
            local_features = sum(
                block.attn2.heads * block.attn2.head_dim
                for block in self.transformer_blocks
            )
            cache_bytes = 2 * tokens * local_features * context.element_size()
            free_bytes, _ = torch.cuda.mem_get_info(context.device)
            # Leave at least three quarters of free memory for denoising.
            kvs = None
            if cache_bytes <= free_bytes // 4:
                kvs = [
                    block.attn2.project_context_kv(context)
                    for block in self.transformer_blocks
                ]
            cache[key] = (source, signature, kvs)
            return kvs
        return entry[2]

    def forward(self, hidden_states, encoder_hidden_states, timestep, **kwargs):
        source = encoder_hidden_states
        encoder_hidden_states = source.to(hidden_states.dtype)
        context_kvs = self._text_kvs(source, encoder_hidden_states)
        b, _, t, h, w = hidden_states.shape
        pt, ph, pw = self.config.patch_size
        if t % pt or h % ph or w % pw:
            raise ValueError(
                "Anima latent dimensions must be divisible by the patch size"
            )
        rope = self.rope(hidden_states)
        if self.config.concat_padding_mask:
            hidden_states = torch.cat(
                [hidden_states, hidden_states.new_zeros(b, 1, t, h, w)], dim=1
            )
        hidden_states = self.patch_embed(hidden_states)
        hidden_states, shard = shard_seq(hidden_states)
        rope = tuple(shard_like(r, shard, dim=0) for r in rope)
        attn_mask_meta = tail_attn_meta(shard, b, hidden_states.device)
        temb, embedded_timestep = self.time_embed(
            timestep.to(hidden_states.dtype) / 1000, hidden_states.dtype
        )
        modulations = self._step_modulations(timestep, embedded_timestep, temb)
        can_defer_cross_block = (
            not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and not self.layerwise_offload_managers
            and (
                current_arch().is_sm_at_least(10)
                or (
                    hidden_states.device.type == "npu"
                    and _anima_npu_lossless_fusions_enabled()
                )
            )
            and AnimaTransformerBlock.forward is _DEFAULT_ANIMA_BLOCK_FORWARD
            and not nn.modules.module._global_forward_pre_hooks
            and not nn.modules.module._global_forward_hooks
            and all(
                type(block) is AnimaTransformerBlock
                and "forward" not in vars(block)
                and block._compiled_call_impl is None
                and not block._forward_pre_hooks
                and not block._forward_hooks
                for block in self.transformer_blocks
            )
        )
        silu_embedded_timestep = (
            torch.nn.functional.silu(embedded_timestep)
            if can_defer_cross_block and modulations is None
            else None
        )
        pending_ff = None
        for i, block in enumerate(self.transformer_blocks):
            block_mods = None if modulations is None else modulations[3 * i : 3 * i + 3]
            ctx_i = encoder_hidden_states if context_kvs is None else context_kvs[i]
            if can_defer_cross_block:
                hidden_states, pending_ff = block._forward_with_deferred_residual(
                    hidden_states,
                    ctx_i,
                    embedded_timestep,
                    temb,
                    rope,
                    attn_mask_meta,
                    block_mods,
                    pending_ff=pending_ff,
                    defer_ff_residual=True,
                    silu_embedded_timestep=silu_embedded_timestep,
                )
            else:
                kw = {} if block_mods is None else {"modulations": block_mods}
                hidden_states = block(
                    hidden_states,
                    ctx_i,
                    embedded_timestep,
                    temb,
                    rope,
                    attn_mask_meta,
                    **kw,
                )
        out_mod = None if modulations is None else modulations[-1]
        if pending_ff is not None:
            hidden_states, _, _ = _residual_then_norm(
                self.norm_out,
                hidden_states,
                pending_ff[0],
                pending_ff[1],
                embedded_timestep,
                temb,
                out_mod,
                silu_embedded_timestep=silu_embedded_timestep,
            )
        else:
            kw = {} if out_mod is None else {"values": out_mod}
            hidden_states = self.norm_out(hidden_states, embedded_timestep, temb, **kw)
        hidden_states = self.proj_out(hidden_states)[0]
        hidden_states = gather_seq(hidden_states, shard.orig_len)
        # checkpoint output ordering is (ph, pw, pt, c), unlike the input patches
        hidden_states = hidden_states.reshape(
            b, t // pt, h // ph, w // pw, ph, pw, pt, -1
        )
        return hidden_states.permute(0, 7, 1, 6, 2, 4, 3, 5).reshape(
            b, self.config.out_channels, t, h, w
        )


EntryClass = AnimaTransformer3DModel
