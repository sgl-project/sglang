# SPDX-License-Identifier: Apache-2.0
"""ConvRot folds of the Z-Image block: glue of ``zimage.py`` computed inside
the kernels of a quantized projection. Each fold returns the bits of the chain
it replaces and declines (``None`` / ``False``) where its kernel does not apply;
only the convrot_fp8 kernels carry these forms, so a convrot_int8 layer declines."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import BitExactFusionGate, tensors_equal
from sglang.kernels.ops.gemm.convrot_fp8 import (
    ZIMAGE_QK_FOLD_HEAD_DIM,
    convrot_fp8_targets_cc103,
)
from sglang.multimodal_gen.runtime.layers.activation import SiluAndMul
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_fp8_config import (
    ConvRotFp8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.convrot import (
    OnePlusScale,
    apply_convrot_rmsnorm_scale_input,
    apply_convrot_silu_mul_input,
    apply_convrot_split_output,
    apply_convrot_zimage_qk_norm_rope,
    convrot_folds_rmsnorm_scale,
    convrot_folds_zimage_qk_norm_rope,
    convrot_folds_zimage_v_batch,
    convrot_fuses_silu_mul_input,
    convrot_splits_output,
    convrot_zimage_qk_fold_unavailable_reason,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.models.dits.zimage import ZImageRMSNorm

logger = init_logger(__name__)
_is_cuda = current_platform.is_cuda()

_QK_FOLD_FUSION = BitExactFusionGate(
    "Z-Image Q/K RMSNorm + RoPE in the convrot_fp8 GEMM epilogue"
)
_V_BATCH_FUSION = BitExactFusionGate(
    "Z-Image V projection as the third batch of the convrot_fp8 Q/K GEMM"
)
_NORM_SCALE_FOLD = BitExactFusionGate(
    "Z-Image RMSNorm scale folded into the convrot_fp8 rotate"
)
# The fold trades the norm kernel's launch for an FFI call, which pays from
# 4096 rows up, where the forward is GPU-bound.
NORM_SCALE_FOLD_MIN_ROWS = 4096
# Per-part qkv GEMMs trade host time for GPU time, which pays on a CC 10.3
# build from 4096 rows up, where the forward is GPU-bound.
SPLIT_QKV_MIN_ROWS = 4096


def keeps_native_norm_fusion(
    quant_config: Optional[QuantizationConfig], norm_cls: type[nn.Module]
) -> bool:
    from sglang.multimodal_gen.runtime.models.dits.zimage import ZImageRMSNorm

    # convrot_fp8 keeps the fused norm kernels (activations only) on CUDA; every
    # other quantization method stays on the eager glue.
    if norm_cls is not ZImageRMSNorm:
        return False
    return quant_config is None or (
        _is_cuda and isinstance(quant_config, ConvRotFp8Config)
    )


def one_plus_scale(block, scale):
    # 1.0 + scale; left to the rotate that folds the norm where one may
    # (never in a compiled graph, where the fold declines).
    if block.norm_scale_may_fold and not torch.compiler.is_compiling():
        return OnePlusScale(scale)
    return 1.0 + scale


def stored_scale(scale):
    # The BF16 factor as a tensor: a OnePlusScale adds on its first use here.
    return scale.stored() if type(scale) is OnePlusScale else scale


def norm_scale_folds_into(layer, sizes, x, scale, norm):
    """Whether ``apply_folded_norm_scale`` reproduces the split projection of
    ``layer`` on ``zimage_rmsnorm_scale(x, scale, norm)``."""
    from sglang.multimodal_gen.runtime.models.dits.zimage import ZImageRMSNorm

    return (
        type(norm) is ZImageRMSNorm
        and not torch.compiler.is_compiling()
        and x.shape[:-1].numel() >= NORM_SCALE_FOLD_MIN_ROWS
        and convrot_folds_rmsnorm_scale(
            layer=layer, sizes=sizes, x=x, weight=norm.weight.data, scale=scale
        )
        and _NORM_SCALE_FOLD.can_attempt_once()
    )


def apply_folded_norm_scale(layer, sizes, x, scale, norm):
    """``layer(zimage_rmsnorm_scale(x, scale, norm))[0].split(sizes, dim=-1)``
    with the norm computed inside the layer's rotate kernel."""
    from sglang.multimodal_gen.runtime.models.dits.zimage import zimage_rmsnorm_scale

    return _NORM_SCALE_FOLD.run(
        lambda: apply_convrot_rmsnorm_scale_input(
            x=x,
            weight=norm.weight.data,
            scale=scale,
            eps=norm.variance_epsilon,
            layer=layer,
            sizes=sizes,
        ),
        lambda: apply_convrot_split_output(
            x=zimage_rmsnorm_scale(x, scale, norm), layer=layer, sizes=sizes
        ),
        equal=tensors_equal,
        logger=logger,
    )


def folded_norm_gate_up(ffn, x, scale, norm):
    # w13(zimage_rmsnorm_scale(x, scale, norm))[0] with the norm inside a
    # convrot_fp8 w13's rotate kernel, or None when w13 does not fold it.
    if not ffn.w13_may_fold_norm:
        return None
    sizes = [ffn.gate_up_size]
    if not norm_scale_folds_into(
        layer=ffn.w13, sizes=sizes, x=x, scale=scale, norm=norm
    ):
        return None
    return apply_folded_norm_scale(
        layer=ffn.w13, sizes=sizes, x=x, scale=scale, norm=norm
    )[0]


def fused_swiglu_down(ffn, gate_up):
    # w2(act(gate_up))[0] with the SwiGLU inside a convrot_fp8 w2's rotate
    # kernel, or None when w2 does not fold it.
    if (
        not ffn.w2_may_fold_swiglu
        # The fold rounds like SiluAndMul; a replaced act (Ming) rounds otherwise.
        or type(ffn.act) is not SiluAndMul
        or torch.compiler.is_compiling()
    ):
        return None
    # Views of the packed w13 output: a contiguous copy would cost the fold.
    gate, up = gate_up.chunk(2, dim=-1)
    if not convrot_fuses_silu_mul_input(
        linear=ffn.w2, gate=gate, up=up, activation_rounding=False
    ):
        return None
    return apply_convrot_silu_mul_input(
        linear=ffn.w2, gate=gate, up=up, activation_rounding=False
    )


def build_qk_fold(attn, sizes):
    # The q / k fold's module is built with the layers, like the method's
    # own, never inside a forward; only a to_qkv that can fold pays for it.
    if (
        attn.qk_norm
        and attn.enable_zimage_qk_fusion
        and attn.use_fused_qkv
        and attn.head_dim == ZIMAGE_QK_FOLD_HEAD_DIM
        and convrot_splits_output(layer=attn.to_qkv, sizes=sizes)
    ):
        reason = convrot_zimage_qk_fold_unavailable_reason()
        if reason is not None and not _QK_FOLD_FUSION.disabled:
            logger.warning("Disabling %s: %s", _QK_FOLD_FUSION.name, reason)
            _QK_FOLD_FUSION.disable()


def project_qk_folded(
    attn,
    hidden_states: torch.Tensor,
    *,
    sizes: List[int],
    rope_cos_sin_cache: Optional[torch.Tensor],
    rope_positions: Optional[torch.Tensor],
    rope_freqs_complex: Optional[torch.Tensor],
    input_norm: Optional[Tuple[torch.Tensor, ZImageRMSNorm]] = None,
    norm_folds: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """(q, k, v) as ``[1, S, H, D]`` with the QK norm and the RoPE applied in
    the epilogue of the convrot_fp8 q + k GEMM; ``None`` keeps the split path."""
    seq_len = hidden_states.shape[1]
    eps = attn.norm_q.variance_epsilon
    q_weight, k_weight = attn.norm_q.weight.data, attn.norm_k.weight.data
    if not (
        # The kernel rotates token s by RoPE table row s: one sample, no positions.
        hidden_states.shape[0] == 1
        and hidden_states.dtype is torch.bfloat16
        and rope_cos_sin_cache is not None
        and rope_positions is None
        and rope_freqs_complex is not None
        and rope_freqs_complex.dtype is torch.complex64
        and rope_freqs_complex.shape == (seq_len, attn.head_dim // 2)
        and rope_freqs_complex.is_contiguous()
        and attn.norm_k.variance_epsilon == eps
        and q_weight.dtype is torch.bfloat16
        and k_weight.dtype is torch.bfloat16
        and q_weight.device == k_weight.device == hidden_states.device
        and _QK_FOLD_FUSION.can_attempt_once()
        and convrot_folds_zimage_qk_norm_rope(
            layer=attn.to_qkv, sizes=sizes, head_dim=attn.head_dim, rows=seq_len
        )
    ):
        return None
    rmsnorm_scale = None
    if input_norm is not None:
        scale, norm = input_norm
        # The norm joins this fold's rotate only once its own first sight
        # passed, so a norm fold that fails there costs this fold nothing.
        if norm_folds and _NORM_SCALE_FOLD.verified:
            rmsnorm_scale = (norm.weight.data, scale, norm.variance_epsilon)
        else:
            from sglang.multimodal_gen.runtime.models.dits.zimage import (
                zimage_rmsnorm_scale,
            )

            hidden_states = zimage_rmsnorm_scale(hidden_states, scale, norm)

    def project(v_batch: bool):
        return apply_convrot_zimage_qk_norm_rope(
            x=hidden_states,
            layer=attn.to_qkv,
            sizes=sizes,
            norm_weights=(q_weight, k_weight),
            rope=rope_freqs_complex,
            eps=eps,
            rmsnorm_scale=rmsnorm_scale,
            v_batch=v_batch,
        )

    try:
        # v joins the q + k launch only once that fold's own first sight
        # passed; its first call also runs the v GEMM and compares.
        if (
            _QK_FOLD_FUSION.verified
            and _V_BATCH_FUSION.can_attempt_once()
            and convrot_folds_zimage_v_batch(
                layer=attn.to_qkv, sizes=sizes, rows=seq_len
            )
        ):
            first_sight = not _V_BATCH_FUSION.verified
            q, k, v = _V_BATCH_FUSION.run(
                lambda: project(True),
                lambda: project(False),
                equal=tensors_equal,
                logger=logger,
            )
            if first_sight and _V_BATCH_FUSION.verified:
                logger.info("%s: verified bit-exact, engaged", _V_BATCH_FUSION.name)
        else:
            q, k, v = project(False)
    except Exception as exc:
        # a failed launch keeps the split path
        _QK_FOLD_FUSION.on_exception(exc, logger=logger)
        return None
    return (
        q.view(1, seq_len, attn.local_num_heads, attn.head_dim),
        k.view(1, seq_len, attn.local_num_kv_heads, attn.head_dim),
        v.view(1, seq_len, attn.local_num_kv_heads, attn.head_dim),
    )


def project_qkv_split(
    attn,
    hidden_states: torch.Tensor,
    *,
    try_native_qk_norm: bool,
    rope_cos_sin_cache: Optional[torch.Tensor],
    rope_positions: Optional[torch.Tensor],
    rope_freqs_complex: Optional[torch.Tensor],
    input_norm: Optional[Tuple[torch.Tensor, ZImageRMSNorm]],
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """(q, k, v) as ``[B, S, H, D]``, q and k normalized and rotated, from a
    convrot_fp8 ``to_qkv`` run as one GEMM per part; ``None`` keeps the packed path."""
    # Only where the native qk-norm reads q and k strided (never in a
    # compiled graph); the eager norm would copy them.
    if not (try_native_qk_norm and attn.use_fused_qkv):
        return None
    q_size = attn.local_num_heads * attn.head_dim
    kv_size = attn.local_num_kv_heads * attn.head_dim
    sizes = [q_size, kv_size, kv_size]
    if not (
        hidden_states.shape[:-1].numel() >= SPLIT_QKV_MIN_ROWS
        and convrot_splits_output(layer=attn.to_qkv, sizes=sizes)
        # This schedule is tuned for the CC 10.3 build of the kernels.
        and convrot_fp8_targets_cc103()
    ):
        return None
    parts = [q_size + kv_size, kv_size]
    norm_folds = input_norm is not None and norm_scale_folds_into(
        layer=attn.to_qkv,
        sizes=parts,
        x=hidden_states,
        scale=input_norm[0],
        norm=input_norm[1],
    )
    folded = project_qk_folded(
        attn,
        hidden_states,
        sizes=sizes,
        rope_cos_sin_cache=rope_cos_sin_cache,
        rope_positions=rope_positions,
        rope_freqs_complex=rope_freqs_complex,
        input_norm=input_norm,
        norm_folds=norm_folds,
    )
    # A verified fold's q and k left their GEMM normalized and rotated; until
    # the fold is verified the path below runs too, as its reference.
    if folded is not None and _QK_FOLD_FUSION.verified:
        return folded
    # A GEMM of its own writes v contiguous, without the packed projection's
    # copy; q and k share one GEMM.
    if norm_folds:
        qk, v = apply_folded_norm_scale(
            layer=attn.to_qkv,
            sizes=parts,
            x=hidden_states,
            scale=input_norm[0],
            norm=input_norm[1],
        )
    else:
        from sglang.multimodal_gen.runtime.models.dits.zimage import _apply_input_norm

        qk, v = apply_convrot_split_output(
            x=_apply_input_norm(hidden_states, input_norm),
            layer=attn.to_qkv,
            sizes=parts,
        )
    q, k = qk.split([q_size, kv_size], dim=-1)
    q = q.view(*q.shape[:-1], attn.local_num_heads, attn.head_dim)
    k = k.view(*k.shape[:-1], attn.local_num_kv_heads, attn.head_dim)
    v = v.view(*v.shape[:-1], attn.local_num_kv_heads, attn.head_dim)
    q, k = attn._qk_norm_rope(
        q=q,
        k=k,
        try_native_qk_norm=try_native_qk_norm,
        rope_cos_sin_cache=rope_cos_sin_cache,
        rope_positions=rope_positions,
        rope_freqs_complex=rope_freqs_complex,
    )
    if folded is not None:
        # First sight: the fold must return the bits of the path above.
        q, k, v = _QK_FOLD_FUSION.accept_or_fallback(
            folded, (q, k, v), equal=tensors_equal, logger=logger
        )
        if _QK_FOLD_FUSION.verified:
            logger.info("%s: verified bit-exact, engaged", _QK_FOLD_FUSION.name)
    return q, k, v
