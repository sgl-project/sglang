# Copyright 2026 Baidu ERNIE-Image Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps

from sglang.kernels.ops.activation.activation import (
    gelu_and_mul_with_activation_rounding,
)
from sglang.kernels.ops.diffusion import (
    ERNIE_FUSED_GEGLU,
    BitExactFusionGate,
    can_use_ernie_fused_geglu,
    can_use_ernie_gated_resnorm,
    can_use_fused_rmsnorm_scale_shift,
    ernie_fused_linear_geglu,
    ernie_gated_resnorm_raw,
    ernie_norm_modulate_raw,
    flashinfer_rmsnorm_diagnostic_hint,
    fused_rmsnorm_scale_shift_bitexact,
    fused_rope_rotate_half_bitexact,
    fused_scale_residual_rmsnorm_scale_shift_bitexact,
    residual_gate_add,
    tensors_equal,
    warmup_ernie_gated_resnorm,
)
from sglang.multimodal_gen.configs.models.dits.ernie_image import (
    ErnieImageDitConfig,
)
from sglang.multimodal_gen.configs.models.fsdp import is_layer
from sglang.multimodal_gen.runtime.distributed import (
    get_sp_world_size,
    get_tp_world_size,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ring_parallel_world_size,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    build_shard_plan,
    gather_seq,
    shard_seq_prefix,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import (
    USPAttention,
    build_varlen_mask_meta,
)
from sglang.multimodal_gen.runtime.layers.layernorm import (
    RMSNorm,
    apply_qk_norm,
    apply_qk_norm_rope,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization import QuantizationConfig
from sglang.multimodal_gen.runtime.layers.rotary_embedding import RotaryEmbedding
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


_ERNIE_NORM = BitExactFusionGate("ERNIE fused-norm")
_ERNIE_NORM_CUDA = BitExactFusionGate("ERNIE CUDA JIT fused-norm")
_ERNIE_GATED_NORM = BitExactFusionGate("ERNIE fused gated-norm")
_ERNIE_GATED_NORM_CUDA = BitExactFusionGate("ERNIE CUDA JIT fused gated-norm")
_ERNIE_ROPE = BitExactFusionGate("ERNIE fused RoPE")
_ERNIE_QKNORM_ROPE = BitExactFusionGate("ERNIE fused QKNorm+RoPE")
_ERNIE_GEGLU = BitExactFusionGate("ERNIE fused GELU-mul")


def _eager_norm_scale_shift(
    norm: RMSNorm, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    return norm(x) * (1 + scale) + shift


def _ernie_norm_scale_shift(
    norm: RMSNorm, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    """Single-kernel ``norm(x) * (1 + scale) + shift``, bit-exact vs eager.

    The Triton kernel replicates the flashinfer CuTe rmsnorm reduction order
    and every aten bf16 rounding boundary.  Because bit-exactness depends on
    which rmsnorm implementation ``RMSNorm.forward_cuda`` dispatches to, the
    first call verifies ``torch.equal`` against the eager chain and disables
    the fast path permanently on any mismatch.
    """
    if (
        not _ERNIE_NORM_CUDA.disabled
        and norm.variance_size_override is None
        and can_use_ernie_gated_resnorm(x, norm.weight, scale, shift)
    ):
        return _ERNIE_NORM_CUDA.run(
            lambda: ernie_norm_modulate_raw(
                x, norm.weight, scale, shift, norm.variance_epsilon
            ),
            lambda: _eager_norm_scale_shift(norm, x, scale, shift),
            logger=logger,
            diagnostic_hint=flashinfer_rmsnorm_diagnostic_hint,
        )
    if (
        x.is_cuda
        and norm.variance_size_override is None
        and can_use_fused_rmsnorm_scale_shift(x.dtype, x.shape[-1])
    ):
        return _ERNIE_NORM.run(
            lambda: fused_rmsnorm_scale_shift_bitexact(
                x, norm.weight, scale, shift, norm.variance_epsilon
            ),
            lambda: _eager_norm_scale_shift(norm, x, scale, shift),
            logger=logger,
            diagnostic_hint=flashinfer_rmsnorm_diagnostic_hint,
        )
    return _eager_norm_scale_shift(norm, x, scale, shift)


def _ernie_gated_norm_scale_shift(
    norm: RMSNorm,
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``res = residual + gate * update`` then the fused norm/scale/shift.

    Returns ``(modulated, res)``.  Single kernel, bit-exact vs the eager pair
    (and the ``residual_gate_add_cuda`` fast path) + norm chain; first call
    self-verifies like :func:`_ernie_norm_scale_shift`.
    """
    verified_cuda = _ERNIE_GATED_NORM_CUDA.verified
    if (
        not _ERNIE_GATED_NORM_CUDA.disabled
        and norm.variance_size_override is None
        and can_use_ernie_gated_resnorm(
            update,
            norm.weight,
            scale,
            shift,
            residual=residual,
            gate=gate,
        )
        and (verified_cuda or _ERNIE_GATED_NORM_CUDA.can_attempt_once())
    ):
        try:
            out, res = ernie_gated_resnorm_raw(
                residual,
                update,
                gate,
                norm.weight,
                scale,
                shift,
                norm.variance_epsilon,
            )
        except Exception as exc:
            _ERNIE_GATED_NORM_CUDA.on_exception(exc, logger=logger)
        else:
            if verified_cuda:
                return out, res
            res_ref = residual + gate * update
            ref = _eager_norm_scale_shift(norm, res_ref, scale, shift)
            return _ERNIE_GATED_NORM_CUDA.accept_or_fallback(
                (out, res),
                (ref, res_ref),
                equal=tensors_equal,
                logger=logger,
                diagnostic_hint=flashinfer_rmsnorm_diagnostic_hint,
            )

    verified = _ERNIE_GATED_NORM.verified
    if (
        not _ERNIE_GATED_NORM.disabled
        and residual.is_cuda
        and norm.variance_size_override is None
        and can_use_fused_rmsnorm_scale_shift(residual.dtype, residual.shape[-1])
        and (verified or _ERNIE_GATED_NORM.can_attempt_once())
    ):
        try:
            out, res = fused_scale_residual_rmsnorm_scale_shift_bitexact(
                residual,
                update,
                gate,
                norm.weight,
                scale,
                shift,
                norm.variance_epsilon,
            )
        except Exception as exc:
            _ERNIE_GATED_NORM.on_exception(exc, logger=logger)
        else:
            if verified:
                return out, res
            res_ref = residual + gate * update
            ref = _eager_norm_scale_shift(norm, res_ref, scale, shift)
            return _ERNIE_GATED_NORM.accept_or_fallback(
                (out, res),
                (ref, res_ref),
                equal=tensors_equal,
                logger=logger,
                diagnostic_hint=flashinfer_rmsnorm_diagnostic_hint,
            )

    res = residual_gate_add(residual, update, gate)
    return _eager_norm_scale_shift(norm, res, scale, shift), res


def _rope(pos: torch.Tensor, dim: int, theta: int) -> torch.Tensor:
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)  # codespell:ignore nd
    return out.float()


class EmbedND3(nn.Module):
    """3D rotary positional embedding for (temporal/batch_idx, height, width)."""

    def __init__(self, dim: int, theta: int, axes_dim: Tuple[int, int, int]):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = list(axes_dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        emb = torch.cat(
            [_rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(3)],
            dim=-1,
        )
        emb = emb.unsqueeze(1).permute(2, 0, 1, 3)
        return torch.stack([emb, emb], dim=-1).reshape(*emb.shape[:-1], -1)


class ErnieImageSelfAttention(nn.Module):
    """Self-attention with separate Q/K/V projections and QK LayerNorm.

    Module name hierarchy matches diffusers Attention naming convention:
      self_attention.to_q, self_attention.to_k, self_attention.to_v,
      self_attention.to_out.0, self_attention.norm_q, self_attention.norm_k.

    Supports tensor parallelism: Q/K/V projections use ColumnParallelLinear
    (output dim sharded by heads), output projection uses RowParallelLinear
    (input dim sharded, all-reduce after matmul).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        eps: float = 1e-6,
        qk_layernorm: bool = True,
        prefix: str = "",
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim

        tp_size = get_tp_world_size()
        self.num_local_heads = num_heads // tp_size
        assert num_heads % tp_size == 0, (
            f"num_heads ({num_heads}) must be divisible by tp_size ({tp_size})"
        )

        self.to_q = ColumnParallelLinear(
            hidden_size,
            hidden_size,
            bias=False,
            gather_output=False,
            prefix=f"{prefix}.to_q",
        )
        self.to_k = ColumnParallelLinear(
            hidden_size,
            hidden_size,
            bias=False,
            gather_output=False,
            prefix=f"{prefix}.to_k",
        )
        self.to_v = ColumnParallelLinear(
            hidden_size,
            hidden_size,
            bias=False,
            gather_output=False,
            prefix=f"{prefix}.to_v",
        )
        self.to_out = nn.ModuleList(
            [
                RowParallelLinear(
                    hidden_size,
                    hidden_size,
                    bias=False,
                    input_is_parallel=True,
                    prefix=f"{prefix}.to_out.0",
                ),
            ]
        )

        self.qk_layernorm = qk_layernorm
        if qk_layernorm:
            self.norm_q = RMSNorm(head_dim, eps=eps)
            self.norm_k = RMSNorm(head_dim, eps=eps)
        self.rotary_emb = RotaryEmbedding(
            head_size=head_dim,
            rotary_dim=head_dim,
            is_neox_style=True,
            use_precomputed_cache=False,
        )

        self.attn = USPAttention(
            num_heads=self.num_local_heads,
            global_num_heads=num_heads,
            head_size=head_dim,
            prefix=f"{prefix}.attn",
            skip_sequence_parallel=get_ring_parallel_world_size() > 1,
        )

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        rope_cache: torch.Tensor,
        rope_positions: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        attn_mask_meta: dict | None = None,
        num_replicated_suffix: int = 0,
        use_sp: bool = False,
        *,
        shared_rope_cos: torch.Tensor,
        shared_rope_sin: torch.Tensor,
        output_slice_len: int | None = None,
    ) -> torch.Tensor:
        B, S, H = x.shape

        q, _ = self.to_q(x)
        k, _ = self.to_k(x)
        v, _ = self.to_v(x)

        q = q.view(B, S, self.num_local_heads, self.head_dim)
        k = k.view(B, S, self.num_local_heads, self.head_dim)
        v = v.view(B, S, self.num_local_heads, self.head_dim)

        if self.qk_layernorm and q.is_cuda:
            q, k = _ernie_qknorm_rope(
                q,
                k,
                self.norm_q,
                self.norm_k,
                self.head_dim,
                rope_cos,
                rope_sin,
                rope_cache,
                rope_positions,
            )
        elif self.qk_layernorm:
            # The full-width fused QKNorm+RoPE kernel is CUDA/ROCm-only; skip its gate.
            q, k = _ernie_qknorm_rotary(
                q,
                k,
                self.norm_q,
                self.norm_k,
                self.head_dim,
                rotary_emb=self.rotary_emb,
                shared_rope_cos=shared_rope_cos,
                shared_rope_sin=shared_rope_sin,
            )
        else:
            q = _ernie_rope(q, rope_cos, rope_sin)
            k = _ernie_rope(k, rope_cos, rope_sin)

        attn_out = self.attn(
            q,
            k,
            v,
            attn_mask=attn_mask,
            attn_mask_meta=attn_mask_meta,
            num_replicated_suffix=num_replicated_suffix,
            skip_sequence_parallel_override=not use_sp,
        )
        attn_out = attn_out.reshape(B, S, self.num_local_heads * self.head_dim)
        if output_slice_len is not None and output_slice_len < S:
            attn_out = attn_out[:, :output_slice_len, :].contiguous()
        out, _ = self.to_out[0](attn_out)
        return out


class ErnieImageMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        prefix: str = "",
    ):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [ffn_hidden_size, ffn_hidden_size],
            bias=False,
            gather_output=False,
            prefix=f"{prefix}.gate_up_proj",
        )
        ERNIE_FUSED_GEGLU.mark(self, "gate_up_proj")
        self.linear_fc2 = RowParallelLinear(
            ffn_hidden_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            prefix=f"{prefix}.linear_fc2",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if ERNIE_FUSED_GEGLU.is_enabled(self) and can_use_ernie_fused_geglu(
            self.gate_up_proj, x
        ):
            x = ernie_fused_linear_geglu(x, self.gate_up_proj.weight)
        else:
            gate_up, _ = self.gate_up_proj(x)
            x = _ernie_geglu(gate_up)
        x, _ = self.linear_fc2(x)
        return x


class ErnieImageSharedAdaLNBlock(nn.Module):
    """Single-stream transformer block with externally-computed Shared AdaLN."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        ffn_hidden_size: int,
        eps: float = 1e-6,
        qk_layernorm: bool = True,
        prefix: str = "",
    ):
        super().__init__()
        self.adaLN_sa_ln = RMSNorm(hidden_size, eps=eps)
        self.self_attention = ErnieImageSelfAttention(
            hidden_size,
            num_heads,
            head_dim,
            eps,
            qk_layernorm,
            prefix=f"{prefix}.self_attention",
        )
        self.adaLN_mlp_ln = RMSNorm(hidden_size, eps=eps)
        self.mlp = ErnieImageMLP(hidden_size, ffn_hidden_size, prefix=f"{prefix}.mlp")

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        rope_cache: torch.Tensor,
        rope_positions: torch.Tensor,
        shift_msa: torch.Tensor,
        scale_msa: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        attn_mask_meta: dict | None = None,
        num_replicated_suffix: int = 0,
        use_sp: bool = False,
        *,
        shared_rope_cos: torch.Tensor,
        shared_rope_sin: torch.Tensor,
        pending_residual: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        defer_residual: bool = False,
        output_slice_len: int | None = None,
    ):
        if pending_residual is not None:
            prev_res, prev_upd, prev_gate = pending_residual
            x, residual = _ernie_gated_norm_scale_shift(
                self.adaLN_sa_ln, prev_res, prev_upd, prev_gate, scale_msa, shift_msa
            )
        else:
            residual = x
            x = _ernie_norm_scale_shift(self.adaLN_sa_ln, x, scale_msa, shift_msa)
        attn_out = self.self_attention(
            x,
            rope_cos,
            rope_sin,
            rope_cache,
            rope_positions,
            attn_mask=attn_mask,
            attn_mask_meta=attn_mask_meta,
            shared_rope_cos=shared_rope_cos,
            shared_rope_sin=shared_rope_sin,
            num_replicated_suffix=num_replicated_suffix,
            use_sp=use_sp,
            output_slice_len=output_slice_len,
        )
        if output_slice_len is not None and output_slice_len < residual.shape[1]:
            residual = residual[:, :output_slice_len, :].contiguous()
        x, residual = _ernie_gated_norm_scale_shift(
            self.adaLN_mlp_ln, residual, attn_out, gate_msa, scale_mlp, shift_mlp
        )
        mlp_out = self.mlp(x)
        if defer_residual:
            return residual, mlp_out, gate_mlp
        return residual_gate_add(residual, mlp_out, gate_mlp)


def _precompute_rope_cos_sin(
    freqs: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin of the rotary embedding, computed once per forward.

    ``freqs`` is the ``(S, B, 1, rot_dim)`` output of :class:`EmbedND3`; the
    eager chain recomputed ``torch.cos(freqs).to(dtype)`` per layer per
    projection.  Returns bit-identical ``(B * S, rot_dim)`` rows.
    """
    freqs = freqs.permute(1, 0, 2, 3)
    cos_ = torch.cos(freqs).to(dtype)
    sin_ = torch.sin(freqs).to(dtype)
    rot_dim = freqs.shape[-1]
    return cos_.reshape(-1, rot_dim), sin_.reshape(-1, rot_dim)


def _apply_rotary_bshd_eager(
    x: torch.Tensor, cos_: torch.Tensor, sin_: torch.Tensor
) -> torch.Tensor:
    """Reference rotate-half chain on precomputed cos/sin (bit-exact vs the
    original per-layer version, which materialized the same cos/sin)."""
    batch, seq_len = x.shape[0], x.shape[1]
    rot_dim = cos_.shape[-1]
    cos_b = cos_.view(batch, seq_len, 1, rot_dim)
    sin_b = sin_.view(batch, seq_len, 1, rot_dim)
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]

    x1, x2 = x_rot.chunk(2, dim=-1)
    x_rotated = torch.cat((-x2, x1), dim=-1)

    x_rot = x_rot * cos_b + x_rotated * sin_b
    return torch.cat((x_rot, x_pass), dim=-1)


def _ernie_rope(
    x: torch.Tensor, cos_: torch.Tensor, sin_: torch.Tensor
) -> torch.Tensor:
    """Single-kernel rotate-half RoPE, bit-exact vs the eager chain.

    Pure elementwise math, so the Triton kernel reproduces every aten bf16
    rounding boundary exactly; the first call still verifies ``torch.equal``
    against the eager chain and disables the fast path on any mismatch.
    """
    if x.is_cuda and x.dtype is torch.bfloat16:
        return _ERNIE_ROPE.run(
            lambda: fused_rope_rotate_half_bitexact(x, cos_, sin_),
            lambda: _apply_rotary_bshd_eager(x, cos_, sin_),
            logger=logger,
        )
    return _apply_rotary_bshd_eager(x, cos_, sin_)


def _ernie_qknorm_rope_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q, k = apply_qk_norm(q, k, q_norm, k_norm, head_dim)
    return _ernie_rope(q, rope_cos, rope_sin), _ernie_rope(k, rope_cos, rope_sin)


def _ernie_qknorm_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
    *,
    rotary_emb: RotaryEmbedding,
    shared_rope_cos: torch.Tensor,
    shared_rope_sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """QK RMSNorm and RoPE through the class, for devices without the fused kernel."""
    q, k = apply_qk_norm(q, k, q_norm, k_norm, head_dim)
    return rotary_emb(query=q, key=k, cos=shared_rope_cos, sin=shared_rope_sin)


def _ernie_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cache: torch.Tensor,
    rope_positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ERNIE's QK RMSNorm and rotate-half RoPE without changing bits."""
    verified = _ERNIE_QKNORM_ROPE.verified
    if not _ERNIE_QKNORM_ROPE.disabled and (
        verified or _ERNIE_QKNORM_ROPE.can_attempt_once()
    ):
        q_input = q.clone() if not verified else q
        k_input = k.clone() if not verified else k
        try:
            out = apply_qk_norm_rope(
                q=q,
                k=k,
                q_norm=q_norm,
                k_norm=k_norm,
                head_dim=head_dim,
                cos_sin_cache=rope_cache,
                is_neox=True,
                positions=rope_positions,
                round_norm_before_rope=True,
                cache_has_full_width=True,
            )
        except Exception as exc:
            _ERNIE_QKNORM_ROPE.on_exception(exc, logger=logger)
            return _ernie_qknorm_rope_reference(
                q_input,
                k_input,
                q_norm,
                k_norm,
                head_dim,
                rope_cos,
                rope_sin,
            )
        else:
            if verified:
                return out
            ref = _ernie_qknorm_rope_reference(
                q_input,
                k_input,
                q_norm,
                k_norm,
                head_dim,
                rope_cos,
                rope_sin,
            )
            return _ERNIE_QKNORM_ROPE.accept_or_fallback(
                out,
                ref,
                equal=tensors_equal,
                logger=logger,
            )

    return _ernie_qknorm_rope_reference(
        q, k, q_norm, k_norm, head_dim, rope_cos, rope_sin
    )


def _eager_geglu(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return up * F.gelu(gate)


def _ernie_geglu(gate_up: torch.Tensor) -> torch.Tensor:
    """``up * gelu(gate)`` in one kernel, bit-exact vs the eager pair.

    Uses the activation kernel's rounding variant, which rounds the erf-GELU
    to bf16 before the multiply exactly like the eager two-step; first call
    self-verifies like :func:`_ernie_rope`.
    """
    if (
        gate_up.dtype in (torch.bfloat16, torch.float16)
        and gate_up.is_cuda
        and gate_up.is_contiguous()
        and gate_up.shape[-1] % 2 == 0
    ):
        return _ERNIE_GEGLU.run(
            lambda: gelu_and_mul_with_activation_rounding(gate_up),
            lambda: _eager_geglu(gate_up),
            logger=logger,
        )
    return _eager_geglu(gate_up)


class ErnieImageTransformer2DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    """ErnieImage DiT: Single-stream transformer with Shared AdaLN."""

    _no_split_modules = ["ErnieImageSharedAdaLNBlock"]
    _skip_layerwise_casting_patterns = ["pos_embed", "norm"]

    _fsdp_shard_conditions = [is_layer]
    _compile_conditions = []
    param_names_mapping = ErnieImageDitConfig().arch_config.param_names_mapping
    reverse_param_names_mapping = {}

    def __init__(
        self,
        config: ErnieImageDitConfig,
        hf_config: dict[str, Any],
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__(config=config, hf_config=hf_config)

        arch = self.config
        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.out_channels
        self.head_dim = arch.attention_head_dim
        self.num_layers = arch.num_layers
        self.patch_size = arch.patch_size
        self.out_channels = arch.out_channels
        self.inner_dim = self.hidden_size

        self.x_embedder = nn.ModuleDict(
            {
                "proj": nn.Conv2d(
                    arch.in_channels,
                    self.inner_dim,
                    kernel_size=arch.patch_size,
                    stride=arch.patch_size,
                    bias=True,
                ),
            }
        )

        if arch.text_in_dim != self.inner_dim:
            self.text_proj = nn.Linear(arch.text_in_dim, self.inner_dim, bias=False)
        else:
            self.text_proj = None

        self.time_proj = Timesteps(
            self.inner_dim,
            flip_sin_to_cos=False,
            downscale_freq_shift=0,
        )
        self.time_embedding = TimestepEmbedding(
            in_channels=self.inner_dim,
            time_embed_dim=self.inner_dim,
        )

        self.pos_embed = EmbedND3(
            dim=self.head_dim,
            theta=arch.rope_theta,
            axes_dim=arch.rope_axes_dim,
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.inner_dim, 6 * self.inner_dim),
        )

        self.layers = nn.ModuleList(
            [
                ErnieImageSharedAdaLNBlock(
                    hidden_size=self.inner_dim,
                    num_heads=self.num_attention_heads,
                    head_dim=self.head_dim,
                    ffn_hidden_size=arch.ffn_hidden_size,
                    eps=arch.eps,
                    qk_layernorm=arch.qk_layernorm,
                    prefix=f"layers.{i}",
                )
                for i in range(self.num_layers)
            ]
        )

        self.final_norm = nn.ModuleDict(
            {
                "norm": nn.LayerNorm(
                    self.inner_dim, elementwise_affine=False, eps=arch.eps
                ),
                "linear": nn.Linear(self.inner_dim, self.inner_dim * 2),
            }
        )

        self.final_linear = ColumnParallelLinear(
            self.inner_dim,
            arch.patch_size * arch.patch_size * self.out_channels,
            bias=True,
            gather_output=True,
            prefix="final_linear",
        )

        self.layer_names = ["layers"]
        self._rope_cache: dict[tuple, tuple[torch.Tensor, ...]] = {}

        self.__post_init__()

    def post_load_weights(self) -> None:
        warmup_ernie_gated_resnorm(self.inner_dim)
        # Pre-populate the 64K shared-memory GELU rounding LUT before BCG capture.
        if torch.cuda.is_available():
            from sglang.kernels.ops.activation.activation import (
                _activation_rounding_table,
            )

            dummy = torch.empty(1, dtype=torch.bfloat16, device="cuda")
            _activation_rounding_table(dummy, "gelu")

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        guidance=None,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: [B, C, H, W] latent images (patchified, 128 channels)
            encoder_hidden_states: [B, T, text_dim] or list of text embeddings
            timestep: [B] timestep values
        Returns:
            output: [B, C, H, W] predicted noise / denoised output
        """
        device, dtype = hidden_states.device, hidden_states.dtype
        B, C, H, W = hidden_states.shape
        p = self.patch_size
        Hp, Wp = H // p, W // p
        N_img = Hp * Wp
        sp_size = get_sp_world_size()
        # The replicated suffix path requires an unmasked, evenly split image.
        use_sp = (
            sp_size > 1
            and get_ring_parallel_world_size() == 1
            and N_img % sp_size == 0
            and encoder_hidden_states_mask is None
        )
        local_image_len = N_img // sp_size if use_sp else N_img

        img_tokens = self.x_embedder["proj"](hidden_states)  # [B, D, Hp, Wp]
        img_tokens = img_tokens.reshape(B, self.inner_dim, N_img).transpose(
            1, 2
        )  # [B, N_img, D]

        if isinstance(encoder_hidden_states, (list, tuple)):
            encoder_hidden_states = encoder_hidden_states[0]
        text_tokens = encoder_hidden_states  # [B, T, text_dim]
        if self.text_proj is not None and text_tokens.numel() > 0:
            text_tokens = self.text_proj(text_tokens)
        Tmax = text_tokens.shape[1]

        x = torch.cat([img_tokens, text_tokens], dim=1)  # [B, S, D]

        if use_sp:
            plan = build_shard_plan(N_img)
            x = shard_seq_prefix(x, N_img, plan, dim=1)
        else:
            plan = None

        rope_key = (Hp, Wp, Tmax, B, dtype, device, use_sp)
        cached_rope = self._rope_cache.get(rope_key)
        if cached_rope is not None:
            (
                rope_cos,
                rope_sin,
                shared_rope_cos,
                shared_rope_sin,
                rope_cache,
                rope_positions,
            ) = cached_rope
        else:
            grid_yx = torch.stack(
                torch.meshgrid(
                    torch.arange(Hp, device=device, dtype=torch.float32),
                    torch.arange(Wp, device=device, dtype=torch.float32),
                    indexing="ij",
                ),
                dim=-1,
            ).reshape(-1, 2)

            image_ids = torch.cat(
                [
                    torch.full((B, N_img, 1), Tmax, device=device, dtype=torch.float32),
                    grid_yx.view(1, N_img, 2).expand(B, -1, -1),
                ],
                dim=-1,
            )

            if Tmax > 0:
                text_ids = torch.cat(
                    [
                        torch.arange(Tmax, device=device, dtype=torch.float32)
                        .view(1, Tmax, 1)
                        .expand(B, -1, -1),
                        torch.zeros((B, Tmax, 2), device=device),
                    ],
                    dim=-1,
                )
            else:
                text_ids = torch.zeros((B, 0, 3), device=device)

            all_ids = torch.cat([image_ids, text_ids], dim=1)
            rotary_pos_emb = self.pos_embed(all_ids)
            rope_cos, rope_sin = _precompute_rope_cos_sin(rotary_pos_emb, dtype)
            if use_sp:
                # Preserve global positions while sharding the image prefix.
                rope_cos, rope_sin = (
                    shard_seq_prefix(
                        rope.view(B, N_img + Tmax, -1), N_img, plan, dim=1
                    ).flatten(0, 1)
                    for rope in (rope_cos, rope_sin)
                )
            # ids are expanded over B, so every batch row block is identical; the
            # first local [S, rot] block broadcasts over B inside RotaryEmbedding.
            shared_rope_cos = rope_cos.view(B, -1, rope_cos.shape[-1])[0]
            shared_rope_sin = rope_sin.view(B, -1, rope_sin.shape[-1])[0]
            rope_cache = torch.cat((rope_cos, rope_sin), dim=-1).contiguous()
            rope_positions = torch.arange(
                rope_cache.shape[0], device=device, dtype=torch.long
            )
            if (
                not torch.is_grad_enabled()
                and not torch.compiler.is_compiling()
                and not (
                    device.type == "cuda" and torch.cuda.is_current_stream_capturing()
                )
            ):
                if len(self._rope_cache) >= 16:
                    self._rope_cache.clear()
                self._rope_cache[rope_key] = (
                    rope_cos,
                    rope_sin,
                    shared_rope_cos,
                    shared_rope_sin,
                    rope_cache,
                    rope_positions,
                )

        attn_mask = attn_mask_meta = None
        if encoder_hidden_states_mask is not None:
            image_mask = torch.ones((B, N_img), dtype=torch.bool, device=device)
            attn_mask = torch.cat(
                [
                    image_mask,
                    encoder_hidden_states_mask.to(device=device, dtype=torch.bool),
                ],
                dim=1,
            )
            attn_mask_meta = build_varlen_mask_meta(attn_mask)

        t_emb = self.time_proj(timestep.to(dtype))
        c = self.time_embedding(t_emb.to(dtype=dtype))

        mod_params = self.adaLN_modulation(c)
        # .contiguous() is a bit-exact copy of the tiny (B, 1, D) modulation
        # params; the fused residual-gate kernel requires dense inputs.
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            t.unsqueeze(1).contiguous() for t in mod_params.chunk(6, dim=-1)
        )

        num_layers = len(self.layers)
        can_defer_cross_block = (
            x.is_cuda
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not self.layerwise_offload_managers
            and all(
                type(layer) is ErnieImageSharedAdaLNBlock
                and "forward" not in vars(layer)
                for layer in self.layers
            )
        )
        pending_residual = None
        for idx, layer in enumerate(self.layers):
            is_last = idx == num_layers - 1
            defer_here = can_defer_cross_block and not is_last
            slice_len = local_image_len if (can_defer_cross_block and is_last) else None
            out_layer = layer(
                x,
                rope_cos,
                rope_sin,
                rope_cache,
                rope_positions,
                shift_msa,
                scale_msa,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                attn_mask=attn_mask,
                attn_mask_meta=attn_mask_meta,
                shared_rope_cos=shared_rope_cos,
                shared_rope_sin=shared_rope_sin,
                num_replicated_suffix=Tmax if use_sp else 0,
                use_sp=use_sp,
                pending_residual=pending_residual,
                defer_residual=defer_here,
                output_slice_len=slice_len,
            )
            if defer_here:
                pending_residual = out_layer
            else:
                pending_residual = None
                x = out_layer

        scale, shift = self.final_norm["linear"](c).chunk(2, dim=-1)
        img_x = x[:, :local_image_len, :] if x.shape[1] > local_image_len else x
        img_x = self.final_norm["norm"](img_x) * (
            1 + scale.unsqueeze(1)
        ) + shift.unsqueeze(1)

        patches, _ = self.final_linear(img_x)
        if use_sp:
            patches = gather_seq(patches, N_img)

        output = patches.view(B, Hp, Wp, p, p, self.out_channels)
        output = output.permute(0, 5, 1, 3, 2, 4).contiguous()
        output = output.view(B, self.out_channels, H, W)

        return output


EntryClass = ErnieImageTransformer2DModel
