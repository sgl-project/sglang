# Copied and adapted from: https://github.com/huggingface/diffusers
# main/src/diffusers/models/transformers/transformer_longcat_image.py
"""LongCat-Image Transformer2D model for SGLang.

Implements the LongCatImageTransformer2DModel architecture from diffusers
adapted for SGLang's inference pipeline.

Key adaptation: the transformer accepts raw scheduler timesteps (in [0, 1000])
and feeds them directly to the timestep embedder. The diffusers pipeline passes
``timestep / 1000`` to its transformer (which then multiplies by 1000 internally);
SGLang's DenoisingStage passes the raw timestep instead, so the value reaching
the embedder is identical and no division is needed here.

Attention alignment: uses USPAttention (FA3/FA4 on Hopper/Blackwell) and the
SGLang fused QKNorm+RoPE kernel. LongCat's full-width, interleaved RoPE cache is
handled directly instead of materializing the Diffusers rotate-pair chain.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from diffusers.models.embeddings import (
    TimestepEmbedding,
    Timesteps,
    apply_rotary_emb,
    get_1d_rotary_pos_embed,
)
from diffusers.models.normalization import (
    AdaLayerNormContinuous,
    AdaLayerNormZero,
    AdaLayerNormZeroSingle,
)

from sglang.kernels.ops import diffusion as diffusion_ops
from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    BitExactFusionGate,
    can_use_fused_inplace_qknorm_rope,
    can_use_linear_gelu,
    can_use_longcat_gated_resnorm,
    fused_linear_gelu_tanh,
    longcat_gated_resnorm_raw,
    residual_gate_add,
    tensors_equal,
    try_longcat_sm90_joint_attn,
    try_longcat_sm90_linear_gelu,
    try_longcat_sm90_single_block_body,
    warmup_longcat_gated_resnorm,
)
from sglang.multimodal_gen.runtime.distributed import get_tp_world_size
from sglang.multimodal_gen.runtime.layers.attention import USPAttention
from sglang.multimodal_gen.runtime.layers.layernorm import (
    RMSNorm,
    apply_qk_norm,
    apply_qk_norm_rope,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    DENOISING_LOOP_STATE,
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.models.dits.common import (
    layernorm_modulate_bitexact,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

_is_cuda = current_platform.is_cuda()

logger = init_logger(__name__)

_LONGCAT_QKNORM_ROPE = BitExactFusionGate("LongCat fused QKNorm+RoPE")
_LONGCAT_LN_MOD = BitExactFusionGate("LongCat fused LN+modulate", per_signature=True)
_LONGCAT_GATED_RESNORM = BitExactFusionGate(
    "LongCat gated residual LN+modulate", per_signature=True
)
_LONGCAT_GELU_CAT = BitExactFusionGate("LongCat fused GELU+cat")


def _longcat_gelu_cat(
    attn: torch.Tensor, mlp: torch.Tensor, activation: nn.Module
) -> torch.Tensor:
    if (
        type(activation) is nn.GELU
        and activation.approximate == "tanh"
        and _is_cuda
        and attn.is_cuda
        and attn.dtype is torch.bfloat16
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    ):
        return _LONGCAT_GELU_CAT.run(
            lambda: diffusion_ops.fused_gelu_tanh_cat(attn, mlp),
            lambda: torch.cat((attn, activation(mlp)), dim=-1),
            logger=logger,
        )
    return torch.cat((attn, activation(mlp)), dim=-1)


def _longcat_norm_modulate(
    norm: nn.Module,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:

    def reference():
        return norm(x) * (1 + scale[:, None]) + shift[:, None]

    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return reference()
    # LayerNorm's reduction depends on the live aten dispatch, so each
    # shape/stride is verified separately.
    return layernorm_modulate_bitexact(
        _LONGCAT_LN_MOD,
        norm,
        x,
        scale,
        shift,
        reference,
        sig=(
            x.shape,
            x.stride(),
            scale.shape,
            scale.stride(),
            shift.shape,
            shift.stride(),
            norm.eps,
            x.dtype,
            x.device,
        ),
    )


def _optional_tensors_equal(
    a: Tuple[torch.Tensor, Optional[torch.Tensor]],
    b: Tuple[torch.Tensor, Optional[torch.Tensor]],
) -> bool:
    if not torch.equal(a[0], b[0]):
        return False
    if a[1] is None or b[1] is None:
        return a[1] is b[1]
    return torch.equal(a[1], b[1])


def _longcat_gated_norm_modulate(
    norm: nn.Module,
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    write_residual: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    def reference():
        res = residual_gate_add(residual, update, gate.unsqueeze(1))
        out = _longcat_norm_modulate(norm, res, scale, shift)
        return out, (res if write_residual else None)

    if (
        _LONGCAT_GATED_RESNORM.disabled
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not isinstance(norm, nn.LayerNorm)
        or norm.elementwise_affine
        or not can_use_longcat_gated_resnorm(residual, update, gate, scale, shift)
    ):
        return reference()
    return _LONGCAT_GATED_RESNORM.run(
        lambda: longcat_gated_resnorm_raw(
            residual,
            update,
            gate,
            scale,
            shift,
            norm.eps,
            write_residual=write_residual,
        ),
        reference,
        equal=_optional_tensors_equal,
        sig=(
            residual.shape,
            residual.stride(),
            update.stride(),
            gate.shape,
            scale.shape,
            shift.shape,
            norm.eps,
            write_residual,
            residual.dtype,
            residual.device,
        ),
        logger=logger,
    )


def _is_plain_bf16_col_linear(layer: nn.Module) -> bool:
    return (
        type(layer) is ColumnParallelLinear
        and "forward" not in vars(layer)
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and getattr(layer, "quant_config", None) is None
        and isinstance(getattr(layer, "quant_method", None), UnquantizedLinearMethod)
        and not layer.gather_output
        and not layer.skip_bias_add
        and layer.bias is not None
        and layer.weight.dtype is torch.bfloat16
        and layer.bias.dtype is torch.bfloat16
    )


def _longcat_modulation(norm, emb, cache, chunks):
    if (
        cache is not None
        and type(norm.linear) is nn.Linear
        and type(norm.silu) is nn.SiLU
        and not norm.silu.inplace
        and getattr(norm, "emb", None) is None
    ):
        values = cache.get(id(norm))
        if values is not None:
            return values
    return norm.linear(norm.silu(emb)).chunk(chunks, dim=1)


class _LongCatAdaLayerNormZero(AdaLayerNormZero):
    def forward(
        self,
        x: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.LongTensor] = None,
        hidden_dtype: Optional[torch.dtype] = None,
        emb: Optional[torch.Tensor] = None,
        modulation_cache: Optional[dict] = None,
        mod_chunks: Optional[Tuple[torch.Tensor, ...]] = None,
        pending_residual: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
    ):
        if mod_chunks is not None:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod_chunks
        else:
            if self.emb is not None:
                emb = self.emb(timestep, class_labels, hidden_dtype=hidden_dtype)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                _longcat_modulation(self, emb, modulation_cache, 6)
            )
        if pending_residual is not None:
            res, upd, g = pending_residual
            x_norm, res_out = _longcat_gated_norm_modulate(
                self.norm, res, upd, g, scale_msa, shift_msa, write_residual=True
            )
            return x_norm, res_out, gate_msa, shift_mlp, scale_mlp, gate_mlp
        x = _longcat_norm_modulate(self.norm, x, scale_msa, shift_msa)
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class _LongCatAdaLayerNormZeroSingle(AdaLayerNormZeroSingle):
    def forward(
        self,
        x: torch.Tensor,
        emb: Optional[torch.Tensor] = None,
        modulation_cache=None,
        mod_chunks: Optional[Tuple[torch.Tensor, ...]] = None,
        pending_residual: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
    ):
        if mod_chunks is not None:
            shift_msa, scale_msa, gate_msa = mod_chunks
        else:
            shift_msa, scale_msa, gate_msa = _longcat_modulation(
                self, emb, modulation_cache, 3
            )
        if pending_residual is not None:
            res, upd, g = pending_residual
            x_norm, res_out = _longcat_gated_norm_modulate(
                self.norm, res, upd, g, scale_msa, shift_msa, write_residual=True
            )
            return x_norm, res_out, gate_msa
        return _longcat_norm_modulate(self.norm, x, scale_msa, shift_msa), gate_msa


def _longcat_qknorm_rope_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
    image_rotary_emb: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    q, k = apply_qk_norm(q, k, q_norm, k_norm, head_dim)
    q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1)
    k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
    return q, k


def _apply_longcat_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
    image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]],
    cos_sin_cache: Optional[torch.Tensor],
    positions: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if image_rotary_emb is None:
        return apply_qk_norm(q, k, q_norm, k_norm, head_dim)

    q_eps = q_norm.variance_epsilon
    k_eps = k_norm.variance_epsilon
    can_fuse = (
        cos_sin_cache is not None
        and positions is not None
        and q.is_cuda
        and not torch.compiler.is_compiling()
        and q_eps == k_eps
        and q.dtype in (torch.float16, torch.bfloat16)
        and k.dtype == q.dtype
        and q_norm.weight.dtype == q.dtype
        and k_norm.weight.dtype == k.dtype
        and q.is_contiguous()
        and k.is_contiguous()
        and can_use_fused_inplace_qknorm_rope(
            head_dim=head_dim,
            rope_dim=head_dim,
            is_neox=False,
            dtype=q.dtype,
            cache_dtype=cos_sin_cache.dtype,
            round_norm_before_rope=True,
            cache_has_full_width=True,
        )
    )
    verified = _LONGCAT_QKNORM_ROPE.verified
    if (
        can_fuse
        and not _LONGCAT_QKNORM_ROPE.disabled
        and (verified or _LONGCAT_QKNORM_ROPE.can_attempt_once())
    ):
        if q.shape[0] > 1:
            positions = positions.repeat(q.shape[0])
        q_input = q.clone() if not verified else q
        k_input = k.clone() if not verified else k
        try:
            out = apply_qk_norm_rope(
                q=q,
                k=k,
                q_norm=q_norm,
                k_norm=k_norm,
                head_dim=head_dim,
                cos_sin_cache=cos_sin_cache,
                is_neox=False,
                positions=positions,
                round_norm_before_rope=True,
                cache_has_full_width=True,
            )
        except Exception as exc:
            _LONGCAT_QKNORM_ROPE.on_exception(exc, logger=logger)
            return _longcat_qknorm_rope_reference(
                q_input,
                k_input,
                q_norm,
                k_norm,
                head_dim,
                image_rotary_emb,
            )
        else:
            if verified:
                return out
            ref = _longcat_qknorm_rope_reference(
                q_input,
                k_input,
                q_norm,
                k_norm,
                head_dim,
                image_rotary_emb,
            )
            return _LONGCAT_QKNORM_ROPE.accept_or_fallback(
                out,
                ref,
                equal=tensors_equal,
                logger=logger,
            )

    return _longcat_qknorm_rope_reference(
        q,
        k,
        q_norm,
        k_norm,
        head_dim,
        image_rotary_emb,
    )


# ---------------------------------------------------------------------------
# FFN
# ---------------------------------------------------------------------------


class _LongCatFFN(nn.Module):
    """TP-parallel FFN matching diffusers FeedForward(activation_fn="gelu-approximate").

    Weight names mirror the diffusers checkpoint layout so loading works without remapping:
      net.0.proj  ->  ColumnParallelLinear  (project in, dim -> inner_dim)
      net.2       ->  RowParallelLinear     (project out, inner_dim -> dim)
    """

    def __init__(self, dim: int, inner_dim: int, bias: bool = True, prefix: str = ""):
        super().__init__()
        self.net = nn.ModuleList(
            [
                # net.0: GELU activation wrapper — only the inner proj is a parameter
                nn.ModuleDict(
                    {
                        "proj": ColumnParallelLinear(
                            dim,
                            inner_dim,
                            bias=bias,
                            gather_output=False,
                            prefix=f"{prefix}.net.0.proj",
                        )
                    }
                ),
                nn.Dropout(
                    0.0
                ),  # net.1: dummy dropout, matches diffusers checkpoint layout
                RowParallelLinear(
                    inner_dim,
                    dim,
                    bias=bias,
                    input_is_parallel=True,
                    prefix=f"{prefix}.net.2",
                ),
            ]
        )
        self.act = nn.GELU(approximate="tanh")
        # lossless/high site: up-proj GEMM + tanh-GELU epilogue. Off by
        # default; the denoising stage mounts it per batch. The ModuleDict holds
        # `proj` in _modules, so getattr resolves it for the fusion helper.
        FUSED_LINEAR_GELU.mark(self.net[0], "proj")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        proj = self.net[0]["proj"]
        if FUSED_LINEAR_GELU.is_enabled(self.net[0]) and can_use_linear_gelu(
            proj, hidden_states
        ):
            sm90_out = try_longcat_sm90_linear_gelu(hidden_states, proj)
            hidden_states = (
                sm90_out
                if sm90_out is not None
                else fused_linear_gelu_tanh(hidden_states, proj.weight, proj.bias)
            )
        else:
            hidden_states, _ = proj(hidden_states)
            hidden_states = self.act(hidden_states)
        hidden_states, _ = self.net[2](hidden_states)
        return hidden_states


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class _LongCatJointAttention(nn.Module):
    """Double-stream (joint) attention for _TransformerBlock.

    img and txt tokens are projected separately, passed through fused QKNorm
    and full-width interleaved RoPE, then concatenated (txt first) before
    USPAttention.

    TP: Q/K/V and add_q/k/v use ColumnParallelLinear (heads sharded across TP ranks).
    Output projections use RowParallelLinear (all-reduce after matmul).
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        bias: bool = True,
        eps: float = 1e-6,
        prefix: str = "",
    ):
        super().__init__()
        tp_size = get_tp_world_size()
        self.num_local_heads = num_attention_heads // tp_size
        assert num_attention_heads % tp_size == 0, (
            f"num_attention_heads ({num_attention_heads}) must be divisible by tp_size ({tp_size})"
        )
        self.head_dim = attention_head_dim
        inner_dim = num_attention_heads * attention_head_dim

        self.norm_q = RMSNorm(attention_head_dim, eps=eps)
        self.norm_k = RMSNorm(attention_head_dim, eps=eps)
        self.norm_added_q = RMSNorm(attention_head_dim, eps=eps)
        self.norm_added_k = RMSNorm(attention_head_dim, eps=eps)

        self.to_q = ColumnParallelLinear(
            dim, inner_dim, bias=bias, gather_output=False, prefix=f"{prefix}.to_q"
        )
        self.to_k = ColumnParallelLinear(
            dim, inner_dim, bias=bias, gather_output=False, prefix=f"{prefix}.to_k"
        )
        self.to_v = ColumnParallelLinear(
            dim, inner_dim, bias=bias, gather_output=False, prefix=f"{prefix}.to_v"
        )
        self.add_q_proj = ColumnParallelLinear(
            dim,
            inner_dim,
            bias=bias,
            gather_output=False,
            prefix=f"{prefix}.add_q_proj",
        )
        self.add_k_proj = ColumnParallelLinear(
            dim,
            inner_dim,
            bias=bias,
            gather_output=False,
            prefix=f"{prefix}.add_k_proj",
        )
        self.add_v_proj = ColumnParallelLinear(
            dim,
            inner_dim,
            bias=bias,
            gather_output=False,
            prefix=f"{prefix}.add_v_proj",
        )

        self.to_out = nn.ModuleList(
            [
                RowParallelLinear(
                    inner_dim,
                    dim,
                    bias=bias,
                    input_is_parallel=True,
                    prefix=f"{prefix}.to_out.0",
                )
            ]
        )
        self.to_add_out = RowParallelLinear(
            inner_dim,
            dim,
            bias=bias,
            input_is_parallel=True,
            prefix=f"{prefix}.to_add_out",
        )

        self.attn = USPAttention(
            num_heads=self.num_local_heads,
            global_num_heads=num_attention_heads,
            head_size=attention_head_dim,
            causal=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        sm90_workspace: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if sm90_workspace is not None:
            sm90_out = try_longcat_sm90_joint_attn(
                self,
                hidden_states,
                encoder_hidden_states,
                image_rotary_emb=image_rotary_emb,
                cos_sin_cache=cos_sin_cache,
                positions=positions,
                apply_qknorm_rope_fn=_apply_longcat_qknorm_rope,
                workspace=sm90_workspace,
            )
            if sm90_out is not None:
                return sm90_out
        txt_seq_len = encoder_hidden_states.shape[1]

        if image_rotary_emb is None:
            image_rotary_emb_txt = image_rotary_emb_img = None
        else:
            cos, sin = image_rotary_emb
            image_rotary_emb_txt = (cos[:txt_seq_len], sin[:txt_seq_len])
            image_rotary_emb_img = (cos[txt_seq_len:], sin[txt_seq_len:])
        positions_txt = positions[:txt_seq_len] if positions is not None else None
        positions_img = positions[txt_seq_len:] if positions is not None else None

        img_seq_len = hidden_states.shape[1]
        use_nocat_qkv = (
            hidden_states.is_cuda
            and hidden_states.dtype is torch.bfloat16
            and encoder_hidden_states.dtype is torch.bfloat16
            and hidden_states.shape[0] == 1
            and encoder_hidden_states.shape[0] == 1
            and hidden_states.is_contiguous()
            and encoder_hidden_states.is_contiguous()
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and get_tp_world_size() == 1
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
            and all(
                _is_plain_bf16_col_linear(m)
                for m in (
                    self.to_q,
                    self.to_k,
                    self.to_v,
                    self.add_q_proj,
                    self.add_k_proj,
                    self.add_v_proj,
                )
            )
        )
        if use_nocat_qkv:
            total_seq = txt_seq_len + img_seq_len
            inner_dim = self.num_local_heads * self.head_dim
            q_buf = torch.empty(
                (1, total_seq, inner_dim),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            k_buf = torch.empty_like(q_buf)
            v_buf = torch.empty_like(q_buf)
            enc_2d = encoder_hidden_states[0]
            img_2d = hidden_states[0]
            torch.addmm(
                self.add_q_proj.bias,
                enc_2d,
                self.add_q_proj.weight.t(),
                out=q_buf[0, :txt_seq_len],
            )
            torch.addmm(
                self.to_q.bias,
                img_2d,
                self.to_q.weight.t(),
                out=q_buf[0, txt_seq_len:],
            )
            torch.addmm(
                self.add_k_proj.bias,
                enc_2d,
                self.add_k_proj.weight.t(),
                out=k_buf[0, :txt_seq_len],
            )
            torch.addmm(
                self.to_k.bias,
                img_2d,
                self.to_k.weight.t(),
                out=k_buf[0, txt_seq_len:],
            )
            torch.addmm(
                self.add_v_proj.bias,
                enc_2d,
                self.add_v_proj.weight.t(),
                out=v_buf[0, :txt_seq_len],
            )
            torch.addmm(
                self.to_v.bias,
                img_2d,
                self.to_v.weight.t(),
                out=v_buf[0, txt_seq_len:],
            )
            q = q_buf.view(1, total_seq, self.num_local_heads, self.head_dim)
            k = k_buf.view(1, total_seq, self.num_local_heads, self.head_dim)
            v = v_buf.view(1, total_seq, self.num_local_heads, self.head_dim)
            q_img_v = q[:, txt_seq_len:]
            k_img_v = k[:, txt_seq_len:]
            q_img_out, k_img_out = _apply_longcat_qknorm_rope(
                q_img_v,
                k_img_v,
                self.norm_q,
                self.norm_k,
                self.head_dim,
                image_rotary_emb_img,
                cos_sin_cache,
                positions_img,
            )
            if q_img_out.data_ptr() != q_img_v.data_ptr():
                q_img_v.copy_(q_img_out)
            if k_img_out.data_ptr() != k_img_v.data_ptr():
                k_img_v.copy_(k_img_out)
            q_txt_v = q[:, :txt_seq_len]
            k_txt_v = k[:, :txt_seq_len]
            q_txt_out, k_txt_out = _apply_longcat_qknorm_rope(
                q_txt_v,
                k_txt_v,
                self.norm_added_q,
                self.norm_added_k,
                self.head_dim,
                image_rotary_emb_txt,
                cos_sin_cache,
                positions_txt,
            )
            if q_txt_out.data_ptr() != q_txt_v.data_ptr():
                q_txt_v.copy_(q_txt_out)
            if k_txt_out.data_ptr() != k_txt_v.data_ptr():
                k_txt_v.copy_(k_txt_out)
        else:
            q, _ = self.to_q(hidden_states)
            k, _ = self.to_k(hidden_states)
            v, _ = self.to_v(hidden_states)
            q = q.unflatten(-1, (self.num_local_heads, self.head_dim))
            k = k.unflatten(-1, (self.num_local_heads, self.head_dim))
            v = v.unflatten(-1, (self.num_local_heads, self.head_dim))

            eq, _ = self.add_q_proj(encoder_hidden_states)
            ek, _ = self.add_k_proj(encoder_hidden_states)
            ev, _ = self.add_v_proj(encoder_hidden_states)
            eq = eq.unflatten(-1, (self.num_local_heads, self.head_dim))
            ek = ek.unflatten(-1, (self.num_local_heads, self.head_dim))
            ev = ev.unflatten(-1, (self.num_local_heads, self.head_dim))

            q, k = _apply_longcat_qknorm_rope(
                q,
                k,
                self.norm_q,
                self.norm_k,
                self.head_dim,
                image_rotary_emb_img,
                cos_sin_cache,
                positions_img,
            )
            eq, ek = _apply_longcat_qknorm_rope(
                eq,
                ek,
                self.norm_added_q,
                self.norm_added_k,
                self.head_dim,
                image_rotary_emb_txt,
                cos_sin_cache,
                positions_txt,
            )

            # Concatenate: txt first, then img (matches diffusers convention)
            q = torch.cat([eq, q], dim=1)
            k = torch.cat([ek, k], dim=1)
            v = torch.cat([ev, v], dim=1)

        x = self.attn(q, k, v, num_replicated_prefix=txt_seq_len)
        x = x.flatten(2, 3).to(q.dtype)

        encoder_out, hidden_out = x.split_with_sizes(
            [txt_seq_len, x.shape[1] - txt_seq_len], dim=1
        )
        hidden_out, _ = self.to_out[0](hidden_out)
        encoder_out, _ = self.to_add_out(encoder_out)
        return hidden_out, encoder_out


class _LongCatSingleAttention(nn.Module):
    """Single-stream attention for _SingleTransformerBlock.

    The single-stream stack keeps text tokens before the image tokens.
    No output projection — the block handles proj_out itself.

    TP: Q/K/V use ColumnParallelLinear with gather_output=False (head-sharded).
    USPAttention receives [B, S, H_local, D] directly; no all-gather needed here.
    proj_mlp/proj_out in _SingleTransformerBlock must also use gather_output=False
    so the concat [attn_output, mlp_hidden_states] is uniformly sharded.
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        bias: bool = True,
        eps: float = 1e-6,
        prefix: str = "",
    ):
        super().__init__()
        tp_size = get_tp_world_size()
        self.num_local_heads = num_attention_heads // tp_size
        assert num_attention_heads % tp_size == 0, (
            f"num_attention_heads ({num_attention_heads}) must be divisible by tp_size ({tp_size})"
        )
        self.head_dim = attention_head_dim
        inner_dim = num_attention_heads * attention_head_dim

        self.norm_q = RMSNorm(attention_head_dim, eps=eps)
        self.norm_k = RMSNorm(attention_head_dim, eps=eps)

        self.to_q = ColumnParallelLinear(
            dim, inner_dim, bias=bias, gather_output=False, prefix=f"{prefix}.to_q"
        )
        self.to_k = ColumnParallelLinear(
            dim, inner_dim, bias=bias, gather_output=False, prefix=f"{prefix}.to_k"
        )
        self.to_v = ColumnParallelLinear(
            dim, inner_dim, bias=bias, gather_output=False, prefix=f"{prefix}.to_v"
        )

        self.attn = USPAttention(
            num_heads=self.num_local_heads,
            global_num_heads=num_attention_heads,
            head_size=attention_head_dim,
            causal=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        num_replicated_prefix: int = 0,
        cos_sin_cache: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, _ = self.to_q(hidden_states)
        k, _ = self.to_k(hidden_states)
        v, _ = self.to_v(hidden_states)
        q = q.unflatten(-1, (self.num_local_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_local_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_local_heads, self.head_dim))

        q, k = _apply_longcat_qknorm_rope(
            q,
            k,
            self.norm_q,
            self.norm_k,
            self.head_dim,
            image_rotary_emb,
            cos_sin_cache,
            positions,
        )

        x = self.attn(q, k, v, num_replicated_prefix=num_replicated_prefix)
        return x.flatten(2, 3).to(q.dtype)


# ---------------------------------------------------------------------------
# Transformer blocks
# ---------------------------------------------------------------------------


class _SingleTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: float = 4.0,
        prefix: str = "",
    ):
        super().__init__()
        self.mlp_hidden_dim = int(dim * mlp_ratio)
        self.norm = _LongCatAdaLayerNormZeroSingle(dim)
        # proj_mlp: ColumnParallelLinear with gather_output=False keeps output
        # head-sharded, consistent with attn_output from _LongCatSingleAttention.
        self.proj_mlp = ColumnParallelLinear(
            dim,
            self.mlp_hidden_dim,
            bias=True,
            gather_output=False,
            prefix=f"{prefix}.proj_mlp",
        )
        self.act_mlp = nn.GELU(approximate="tanh")
        # lossless/high site: proj_mlp GEMM + tanh-GELU epilogue,
        # mounted per batch by the denoising stage; off (bit-exact) by default.
        FUSED_LINEAR_GELU.mark(self, "proj_mlp")
        # each rank consumes independently sharded attention and MLP inputs
        self.proj_out = RowParallelLinear(
            dim + self.mlp_hidden_dim,
            dim,
            input_sizes=[num_attention_heads * attention_head_dim, self.mlp_hidden_dim],
            bias=True,
            input_is_parallel=True,
            prefix=f"{prefix}.proj_out",
        )
        self.attn = _LongCatSingleAttention(
            dim=dim,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            bias=True,
            eps=1e-6,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        text_seq_len: int,
        temb: torch.Tensor,
        image_rotary_emb=None,
        cos_sin_cache=None,
        positions=None,
        modulation_cache=None,
        mod_chunks: Optional[Tuple[torch.Tensor, ...]] = None,
        pending_residual: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
        defer_residual: bool = False,
        output_slice_start: int = 0,
        **kwargs,
    ):
        if pending_residual is not None:
            norm_hidden_states, residual, gate = self.norm(
                hidden_states,
                emb=temb,
                modulation_cache=modulation_cache,
                mod_chunks=mod_chunks,
                pending_residual=pending_residual,
            )
        else:
            residual = hidden_states
            norm_hidden_states, gate = self.norm(
                hidden_states,
                emb=temb,
                modulation_cache=modulation_cache,
                mod_chunks=mod_chunks,
            )
        mlp_input = (
            norm_hidden_states[:, output_slice_start:]
            if output_slice_start > 0
            else norm_hidden_states
        )
        gelu_in_projection = FUSED_LINEAR_GELU.is_enabled(self) and can_use_linear_gelu(
            self.proj_mlp, mlp_input
        )
        sm90_hidden = (
            try_longcat_sm90_single_block_body(
                self,
                norm_hidden_states,
                image_rotary_emb=image_rotary_emb,
                cos_sin_cache=cos_sin_cache,
                positions=positions,
                apply_qknorm_rope_fn=_apply_longcat_qknorm_rope,
                workspace=kwargs.get("sm90_workspace"),
            )
            if (gelu_in_projection and output_slice_start == 0)
            else None
        )
        if sm90_hidden is not None:
            hidden_states = sm90_hidden
        else:
            if gelu_in_projection:
                sm90_mlp = try_longcat_sm90_linear_gelu(mlp_input, self.proj_mlp)
                mlp_hidden_states = (
                    sm90_mlp
                    if sm90_mlp is not None
                    else fused_linear_gelu_tanh(
                        mlp_input, self.proj_mlp.weight, self.proj_mlp.bias
                    )
                )
            else:
                mlp_hidden_states, _ = self.proj_mlp(mlp_input)
            attn_output = self.attn(
                hidden_states=norm_hidden_states,
                image_rotary_emb=image_rotary_emb,
                # Text is replicated per SP rank; keep it out of the all-to-all.
                num_replicated_prefix=text_seq_len,
                cos_sin_cache=cos_sin_cache,
                positions=positions,
            )
            if output_slice_start > 0:
                attn_output = attn_output[:, output_slice_start:]
                residual = residual[:, output_slice_start:]
            if gelu_in_projection:
                hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=2)
            else:
                hidden_states = _longcat_gelu_cat(
                    attn_output, mlp_hidden_states, self.act_mlp
                )
            hidden_states, _ = self.proj_out(hidden_states)
        if defer_residual and hidden_states.dtype is torch.bfloat16:
            return (residual, hidden_states, gate)
        gate = gate.unsqueeze(1)
        hidden_states = residual_gate_add(residual, hidden_states, gate)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return hidden_states


class _TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm_eps: float = 1e-6,
        prefix: str = "",
    ):
        super().__init__()
        self.norm1 = _LongCatAdaLayerNormZero(dim)
        self.norm1_context = _LongCatAdaLayerNormZero(dim)
        self.attn = _LongCatJointAttention(
            dim=dim,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            bias=True,
            eps=qk_norm_eps,
            prefix=f"{prefix}.attn",
        )
        # norm2/norm2_context use eps=1e-6 matching diffusers (not configurable)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = _LongCatFFN(dim=dim, inner_dim=dim * 4, prefix=f"{prefix}.ff")
        self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff_context = _LongCatFFN(
            dim=dim, inner_dim=dim * 4, prefix=f"{prefix}.ff_context"
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb=None,
        cos_sin_cache=None,
        positions=None,
        modulation_cache=None,
        mod_chunks_img: Optional[Tuple[torch.Tensor, ...]] = None,
        mod_chunks_txt: Optional[Tuple[torch.Tensor, ...]] = None,
        pending_hid: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        pending_enc: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        defer_residual: bool = False,
        **kwargs,
    ):
        if pending_hid is not None:
            (
                norm_hidden_states,
                hidden_states,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
            ) = self.norm1(
                hidden_states,
                emb=temb,
                modulation_cache=modulation_cache,
                mod_chunks=mod_chunks_img,
                pending_residual=pending_hid,
            )
        else:
            norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(
                hidden_states,
                emb=temb,
                modulation_cache=modulation_cache,
                mod_chunks=mod_chunks_img,
            )
        if pending_enc is not None:
            (
                norm_encoder_hidden_states,
                encoder_hidden_states,
                c_gate_msa,
                c_shift_mlp,
                c_scale_mlp,
                c_gate_mlp,
            ) = self.norm1_context(
                encoder_hidden_states,
                emb=temb,
                modulation_cache=modulation_cache,
                mod_chunks=mod_chunks_txt,
                pending_residual=pending_enc,
            )
        else:
            (
                norm_encoder_hidden_states,
                c_gate_msa,
                c_shift_mlp,
                c_scale_mlp,
                c_gate_mlp,
            ) = self.norm1_context(
                encoder_hidden_states,
                emb=temb,
                modulation_cache=modulation_cache,
                mod_chunks=mod_chunks_txt,
            )

        attn_output, context_attn_output = self.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            image_rotary_emb=image_rotary_emb,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            sm90_workspace=(
                kwargs.get("sm90_workspace")
                if FUSED_LINEAR_GELU.is_enabled(self.ff.net[0])
                else None
            ),
        )

        norm_hidden_states, hidden_states = _longcat_gated_norm_modulate(
            self.norm2,
            hidden_states,
            attn_output,
            gate_msa,
            scale_mlp,
            shift_mlp,
            write_residual=True,
        )
        ff_output = self.ff(norm_hidden_states)

        norm_encoder_hidden_states, encoder_hidden_states = (
            _longcat_gated_norm_modulate(
                self.norm2_context,
                encoder_hidden_states,
                context_attn_output,
                c_gate_msa,
                c_scale_mlp,
                c_shift_mlp,
                write_residual=True,
            )
        )
        context_ff_output = self.ff_context(norm_encoder_hidden_states)

        if defer_residual and hidden_states.dtype is torch.bfloat16:
            return (
                encoder_hidden_states,
                hidden_states,
                (encoder_hidden_states, context_ff_output, c_gate_mlp),
                (hidden_states, ff_output, gate_mlp),
            )

        hidden_states = residual_gate_add(
            hidden_states, ff_output, gate_mlp.unsqueeze(1)
        )
        encoder_hidden_states = residual_gate_add(
            encoder_hidden_states,
            context_ff_output,
            c_gate_mlp.unsqueeze(1),
        )
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

        return encoder_hidden_states, hidden_states


# ---------------------------------------------------------------------------
# Position embedding
# ---------------------------------------------------------------------------


class _LongCatPosEmbed(nn.Module):
    def __init__(self, theta: int, axes_dim: List[int]):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (freqs_cos, freqs_sin) each of shape [S, head_dim]."""
        cos_out, sin_out = [], []
        pos = ids.float()
        freqs_dtype = (
            torch.float32 if ids.device.type in ("mps", "npu") else torch.float64
        )
        for i, dim in enumerate(self.axes_dim):
            cos, sin = get_1d_rotary_pos_embed(
                dim,
                pos[:, i],
                theta=self.theta,
                repeat_interleave_real=True,
                use_real=True,
                freqs_dtype=freqs_dtype,
            )
            cos_out.append(cos)
            sin_out.append(sin)
        freqs_cos = torch.cat(cos_out, dim=-1).to(ids.device)
        freqs_sin = torch.cat(sin_out, dim=-1).to(ids.device)
        return freqs_cos, freqs_sin


# ---------------------------------------------------------------------------
# Timestep embedding
# ---------------------------------------------------------------------------


class _TimestepEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.time_proj = Timesteps(
            num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.timestep_embedder = TimestepEmbedding(
            in_channels=256, time_embed_dim=embedding_dim
        )

    def forward(self, timestep: torch.Tensor, hidden_dtype) -> torch.Tensor:
        timesteps_proj = self.time_proj(timestep)
        return self.timestep_embedder(timesteps_proj.to(dtype=hidden_dtype))


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class LongCatImageTransformer2DModel(BaseDiT, LayerwiseOffloadableModuleMixin):
    """SGLang implementation of the LongCat-Image transformer.

    Accepts raw scheduler timesteps (in [0, 1000]) and feeds them directly to
    the timestep embedder (no /1000). The diffusers pipeline divides timesteps
    by 1000 before calling its transformer, which multiplies them back by 1000
    internally — so the embedder receives the same value either way.
    """

    _aliases = ["LongCatImageTransformer2DModel"]

    param_names_mapping = {}
    _fsdp_shard_conditions = []
    _compile_conditions = []

    def __init__(self, config, hf_config: dict = None, quant_config=None):
        super().__init__(config=config, hf_config=hf_config or {})
        arch = config.arch_config

        patch_size = arch.patch_size
        in_channels = arch.in_channels
        num_layers = arch.num_layers
        num_single_layers = arch.num_single_layers
        attention_head_dim = arch.attention_head_dim
        num_attention_heads = arch.num_attention_heads
        joint_attention_dim = arch.joint_attention_dim
        axes_dims_rope = arch.axes_dims_rope

        self.config = config
        self.out_channels = in_channels
        self.inner_dim = num_attention_heads * attention_head_dim

        # Required by BaseDiT.__post_init__
        self.hidden_size = self.inner_dim
        self.num_attention_heads = num_attention_heads
        self.num_channels_latents = 16  # unpacked latent channels

        self.pos_embed = _LongCatPosEmbed(theta=10000, axes_dim=axes_dims_rope)
        self.time_embed = _TimestepEmbeddings(embedding_dim=self.inner_dim)
        self.context_embedder = ColumnParallelLinear(
            joint_attention_dim,
            self.inner_dim,
            bias=True,
            gather_output=True,
            prefix="context_embedder",
        )
        self.x_embedder = ColumnParallelLinear(
            in_channels,
            self.inner_dim,
            bias=True,
            gather_output=True,
            prefix="x_embedder",
        )

        self.transformer_blocks = nn.ModuleList(
            [
                _TransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    prefix=f"transformer_blocks.{i}",
                )
                for i in range(num_layers)
            ]
        )

        self.single_transformer_blocks = nn.ModuleList(
            [
                _SingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    prefix=f"single_transformer_blocks.{i}",
                )
                for i in range(num_single_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(
            self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6
        )
        self.proj_out = ColumnParallelLinear(
            self.inner_dim,
            patch_size * patch_size * self.out_channels,
            bias=True,
            gather_output=True,
            prefix="proj_out",
        )

        self.layer_names = ["transformer_blocks", "single_transformer_blocks"]

    def _time_conditioning(self, hidden_states):
        if (
            torch.compiler.is_compiling()
            or torch.is_grad_enabled()
            or not hidden_states.is_cuda
        ):
            return None
        context = get_forward_context_or_none()
        if context is None or context.current_timestep < 0:
            return None
        batch = context.forward_batch
        if (
            batch is None
            or not batch.do_classifier_free_guidance
            or hidden_states.shape[0] != 1
        ):
            return None
        server_args = get_global_server_args()
        if (
            server_args.enable_breakable_cuda_graph
            or server_args.enable_cfg_parallel
            or server_args.sp_degree != 1
            or self.layerwise_offload_managers
            or torch.cuda.is_current_stream_capturing()
            or not all(
                type(block) is _TransformerBlock and "forward" not in vars(block)
                for block in self.transformer_blocks
            )
            or not all(
                type(block) is _SingleTransformerBlock and "forward" not in vars(block)
                for block in self.single_transformer_blocks
            )
        ):
            return None
        # Keep the native one-row projections and reuse each layer's weights
        # across timesteps. The denoising stage clears this request-local state.
        state = batch.extra.setdefault(DENOISING_LOOP_STATE, {}).setdefault(
            "longcat_modulations", {}
        )
        key = (hidden_states.dtype, hidden_states.device)
        entry = state.get(id(self))
        if entry is None or entry[0] is not batch.timesteps or entry[1] != key:
            timesteps = batch.timesteps.to(
                device=hidden_states.device, dtype=hidden_states.dtype
            ).flatten()
            embeddings = [
                self.time_embed(t.reshape(1), hidden_states.dtype) for t in timesteps
            ]
            activations = [torch.nn.functional.silu(value) for value in embeddings]
            by_step = [{} for _ in embeddings]
            norms = [(block.norm1, 6) for block in self.transformer_blocks]
            norms += [(block.norm1_context, 6) for block in self.transformer_blocks]
            norms += [(block.norm, 3) for block in self.single_transformer_blocks]
            for norm, chunks in norms:
                if (
                    type(norm.linear) is nn.Linear
                    and type(norm.silu) is nn.SiLU
                    and not norm.silu.inplace
                    and getattr(norm, "emb", None) is None
                ):
                    for values, activation in zip(by_step, activations):
                        values[id(norm)] = norm.linear(activation).chunk(chunks, dim=1)
            entry = (batch.timesteps, key, embeddings, by_step)
            state[id(self)] = entry
        return entry[2][context.current_timestep], entry[3][context.current_timestep]

    def post_load_weights(self) -> None:
        if hasattr(super(), "post_load_weights"):
            super().post_load_weights()
        warmup_longcat_gated_resnorm(self.inner_dim)

    def _modulation_norms(self) -> list[tuple[nn.Module, int]]:
        norms = [(block.norm1, 6) for block in self.transformer_blocks]
        norms += [(block.norm1_context, 6) for block in self.transformer_blocks]
        norms += [(block.norm, 3) for block in self.single_transformer_blocks]
        norms.append((self.norm_out, 2))
        return norms

    def _can_precompute_step_kwargs(self, hidden_states: torch.Tensor) -> bool:
        if (
            torch.compiler.is_compiling()
            or torch.is_grad_enabled()
            or not hidden_states.is_cuda
            or hidden_states.shape[0] != 1
            or self.layerwise_offload_managers
            or torch.cuda.is_current_stream_capturing()
            or nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
        ):
            return False
        server_args = get_global_server_args()
        if server_args.sp_degree != 1 or server_args.enable_cfg_parallel:
            return False
        if not all(
            type(block) is _TransformerBlock and "forward" not in vars(block)
            for block in self.transformer_blocks
        ):
            return False
        if not all(
            type(block) is _SingleTransformerBlock and "forward" not in vars(block)
            for block in self.single_transformer_blocks
        ):
            return False
        for norm, _ in self._modulation_norms():
            if not (
                type(norm.linear) is nn.Linear
                and "forward" not in vars(norm.linear)
                and not norm.linear._forward_hooks
                and not norm.linear._forward_pre_hooks
                and type(norm.silu) is nn.SiLU
                and not norm.silu.inplace
                and getattr(norm, "emb", None) is None
            ):
                return False
        return True

    def prepare_step_kwargs(self, call_kwargs: dict) -> dict:
        hidden_states = call_kwargs.get("hidden_states")
        timestep = call_kwargs.get("timestep")
        if hidden_states is None or timestep is None:
            return call_kwargs
        if not self._can_precompute_step_kwargs(hidden_states):
            return call_kwargs
        context = get_forward_context_or_none()
        batch = None if context is None else context.forward_batch
        dtype = hidden_states.dtype
        device = hidden_states.device
        quality = (
            getattr(getattr(batch, "sampling_params", None), "quality", "lossless")
            if batch is not None
            else "lossless"
        )
        # Default lossless/exact tiers preserve bit-identical 1-row GEMV reduction
        # while caching across CFG branches (50x instead of 100x); high tier uses
        # a single batched [T, D] projection across all denoising steps.
        use_batched_adaln = quality == "high"

        out_kwargs = dict(call_kwargs)
        norms = self._modulation_norms()

        if (
            batch is not None
            and context is not None
            and context.current_timestep >= 0
            and getattr(batch, "timesteps", None) is not None
            and context.current_timestep < len(batch.timesteps)
        ):
            state = batch.extra.setdefault(DENOISING_LOOP_STATE, {}).setdefault(
                "longcat_step_cache", {}
            )
            key = (dtype, device, use_batched_adaln)
            entry = state.get(id(self))
            if entry is None or entry[0] is not batch.timesteps or entry[1] != key:
                timesteps = batch.timesteps.to(device=device, dtype=dtype).flatten()
                total_mod_dim = sum(norm.linear.out_features for norm, _ in norms)
                if use_batched_adaln:
                    embs = self.time_embed(timesteps, dtype)
                    acts = torch.nn.functional.silu(embs)
                    all_mods = torch.empty(
                        (acts.shape[0], total_mod_dim),
                        device=device,
                        dtype=acts.dtype,
                    )
                    off = 0
                    for norm, _ in norms:
                        lin = norm.linear
                        n = lin.out_features
                        if lin.bias is not None:
                            torch.addmm(
                                lin.bias,
                                acts,
                                lin.weight.t(),
                                out=all_mods[:, off : off + n],
                            )
                        else:
                            torch.mm(
                                acts,
                                lin.weight.t(),
                                out=all_mods[:, off : off + n],
                            )
                        off += n
                else:
                    embs = torch.cat(
                        [self.time_embed(t.reshape(1), dtype) for t in timesteps], dim=0
                    )
                    acts = torch.nn.functional.silu(embs)
                    all_mods = torch.empty(
                        (acts.shape[0], total_mod_dim),
                        device=device,
                        dtype=acts.dtype,
                    )
                    off = 0
                    for norm, _ in norms:
                        lin = norm.linear
                        n = lin.out_features
                        w_t = lin.weight.t()
                        if lin.bias is not None:
                            bias = lin.bias
                            for i in range(acts.shape[0]):
                                torch.addmm(
                                    bias,
                                    acts[i : i + 1],
                                    w_t,
                                    out=all_mods[i : i + 1, off : off + n],
                                )
                        else:
                            for i in range(acts.shape[0]):
                                torch.mm(
                                    acts[i : i + 1],
                                    w_t,
                                    out=all_mods[i : i + 1, off : off + n],
                                )
                        off += n
                entry = (batch.timesteps, key, embs, all_mods)
                state[id(self)] = entry
            step_idx = context.current_timestep
            out_kwargs["precomputed_temb"] = entry[2][step_idx : step_idx + 1]
            out_kwargs["step_modulations"] = entry[3][step_idx : step_idx + 1]
        else:
            temb = self.time_embed(timestep.to(dtype), dtype)
            act = torch.nn.functional.silu(temb)
            out_kwargs["precomputed_temb"] = temb
            out_kwargs["step_modulations"] = torch.cat(
                [norm.linear(act) for norm, _ in norms], dim=-1
            )

        txt_ids = call_kwargs.get("txt_ids")
        img_ids = call_kwargs.get("img_ids")
        if (
            txt_ids is not None
            and img_ids is not None
            and "image_rotary_emb" not in call_kwargs
            and "precomputed_cos_sin_cache" not in call_kwargs
        ):
            rope_cache_dict = (
                batch.extra.setdefault(DENOISING_LOOP_STATE, {}).setdefault(
                    "longcat_rope_cache", {}
                )
                if batch is not None
                else None
            )
            rope_key = (
                txt_ids.data_ptr(),
                img_ids.data_ptr(),
                tuple(txt_ids.shape),
                tuple(img_ids.shape),
                device,
            )
            cached_rope = (
                rope_cache_dict.get(rope_key) if rope_cache_dict is not None else None
            )
            if cached_rope is None:
                cos, sin = self.pos_embed(torch.cat((txt_ids, img_ids), dim=0))
                cos_sin_cache = torch.cat((cos, sin), dim=-1).contiguous()
                positions = torch.arange(
                    cos.shape[0], device=cos.device, dtype=torch.int64
                )
                cached_rope = (cos, sin, cos_sin_cache, positions)
                if rope_cache_dict is not None:
                    rope_cache_dict[rope_key] = cached_rope
            out_kwargs["precomputed_cos"] = cached_rope[0]
            out_kwargs["precomputed_sin"] = cached_rope[1]
            out_kwargs["precomputed_cos_sin_cache"] = cached_rope[2]
            out_kwargs["precomputed_positions"] = cached_rope[3]

        return out_kwargs

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        timestep: torch.Tensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor = None,
        return_dict: bool = False,
        precomputed_temb: Optional[torch.Tensor] = None,
        step_modulations: Optional[torch.Tensor] = None,
        precomputed_cos: Optional[torch.Tensor] = None,
        precomputed_sin: Optional[torch.Tensor] = None,
        precomputed_cos_sin_cache: Optional[torch.Tensor] = None,
        precomputed_positions: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        hidden_states, _ = self.x_embedder(hidden_states)

        mod_slices = None
        if precomputed_temb is not None and step_modulations is not None:
            temb = precomputed_temb
            modulation_cache = None
            dim = self.inner_dim
            n_dbl = len(self.transformer_blocks)
            n_sgl = len(self.single_transformer_blocks)
            sizes = [6 * dim] * (2 * n_dbl) + [3 * dim] * n_sgl + [2 * dim]
            mod_slices = step_modulations.split(sizes, dim=-1)
        else:
            # Raw scheduler timestep in [0, 1000] — fed directly (see module docstring).
            conditioning = self._time_conditioning(hidden_states)
            if conditioning is None:
                temb = self.time_embed(
                    timestep.to(hidden_states.dtype), hidden_states.dtype
                )
                modulation_cache = None
            else:
                temb, modulation_cache = conditioning

        encoder_hidden_states, _ = self.context_embedder(encoder_hidden_states)

        if (
            precomputed_cos is not None
            and precomputed_sin is not None
            and precomputed_cos_sin_cache is not None
            and precomputed_positions is not None
        ):
            image_rotary_emb = (precomputed_cos, precomputed_sin)
            cos_sin_cache = precomputed_cos_sin_cache
            positions = precomputed_positions
        else:
            # RoPE is computed on the fly from txt_ids + img_ids, matching diffusers'
            # transformer (which calls self.pos_embed internally). image_rotary_emb is
            # only passed in for standalone model testing.
            image_rotary_emb = kwargs.get("image_rotary_emb") or self.pos_embed(
                torch.cat((txt_ids, img_ids), dim=0)
            )
            cos, sin = image_rotary_emb
            cos_sin_cache = torch.cat((cos, sin), dim=-1).contiguous()
            positions = torch.arange(cos.shape[0], device=cos.device, dtype=torch.int64)

        n_dbl = len(self.transformer_blocks)
        n_sgl = len(self.single_transformer_blocks)
        can_defer = (
            hidden_states.is_cuda
            and hidden_states.dtype is torch.bfloat16
            and hidden_states.shape[0] == 1
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        sm90_workspace: dict[str, torch.Tensor] = {}
        pending_enc = None
        pending_hid = None
        for idx, block in enumerate(self.transformer_blocks):
            defer_here = can_defer and (idx + 1 < n_dbl)
            mod_img = (
                mod_slices[idx].chunk(6, dim=-1) if mod_slices is not None else None
            )
            mod_txt = (
                mod_slices[n_dbl + idx].chunk(6, dim=-1)
                if mod_slices is not None
                else None
            )
            out_blk = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                cos_sin_cache=cos_sin_cache,
                positions=positions,
                modulation_cache=modulation_cache,
                mod_chunks_img=mod_img,
                mod_chunks_txt=mod_txt,
                pending_hid=pending_hid,
                pending_enc=pending_enc,
                defer_residual=defer_here,
                sm90_workspace=sm90_workspace,
            )
            if defer_here:
                encoder_hidden_states, hidden_states, pending_enc, pending_hid = out_blk
            else:
                encoder_hidden_states, hidden_states = out_blk
                pending_enc = None
                pending_hid = None

        pending_final = None
        if self.single_transformer_blocks:
            text_seq_len = encoder_hidden_states.shape[1]
            joint_states = torch.cat((encoder_hidden_states, hidden_states), dim=1)
            pending_sgl = None
            for idx, block in enumerate(self.single_transformer_blocks):
                is_last = idx + 1 == n_sgl
                defer_here = can_defer
                slice_start = (
                    text_seq_len if (is_last and can_defer and text_seq_len > 0) else 0
                )
                mod_sgl = (
                    mod_slices[2 * n_dbl + idx].chunk(3, dim=-1)
                    if mod_slices is not None
                    else None
                )
                out_sgl = block(
                    hidden_states=joint_states,
                    text_seq_len=text_seq_len,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    cos_sin_cache=cos_sin_cache,
                    positions=positions,
                    modulation_cache=modulation_cache,
                    mod_chunks=mod_sgl,
                    pending_residual=pending_sgl,
                    defer_residual=defer_here,
                    output_slice_start=slice_start,
                    sm90_workspace=sm90_workspace,
                )
                if defer_here:
                    if is_last:
                        pending_final = out_sgl
                    else:
                        pending_sgl = out_sgl
                else:
                    joint_states = out_sgl
                    pending_sgl = None
            if pending_final is None:
                hidden_states = joint_states[:, text_seq_len:]

        if pending_final is not None:
            res_f, upd_f, gate_f = pending_final
            if mod_slices is not None:
                out_scale, out_shift = mod_slices[-1].chunk(2, dim=-1)
            else:
                out_emb = self.norm_out.linear(self.norm_out.silu(temb).to(res_f.dtype))
                out_scale, out_shift = out_emb.chunk(2, dim=1)
            hidden_states, _ = _longcat_gated_norm_modulate(
                self.norm_out.norm,
                res_f,
                upd_f,
                gate_f,
                out_scale,
                out_shift,
                write_residual=False,
            )
        elif mod_slices is not None:
            out_scale, out_shift = mod_slices[-1].chunk(2, dim=-1)
            hidden_states = _longcat_norm_modulate(
                self.norm_out.norm, hidden_states, out_scale, out_shift
            )
        else:
            hidden_states = self.norm_out(hidden_states, temb)
        output, _ = self.proj_out(hidden_states)

        if return_dict:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput

            return Transformer2DModelOutput(sample=output)
        return output


EntryClass = LongCatImageTransformer2DModel
