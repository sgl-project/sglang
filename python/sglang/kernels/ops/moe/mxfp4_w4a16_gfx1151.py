# SPDX-License-Identifier: Apache-2.0
"""Triton MXFP4 W4A16 Fused MoE kernels for AMD RDNA3.5 (gfx115x / Strix Halo).

Consumes native OCP MXFP4 checkpoints directly without load-time weight
repacking or 256-element alignment padding:

- w13_weight: [E, 2 * I, H // 2] uint8 packed E2M1 (low nibble = even k)
- w13_weight_scale: [E, 2 * I, H // 32] uint8 UE8M0 scales (group size 32)
- w2_weight: [E, H, I // 2] uint8 packed E2M1
- w2_weight_scale: [E, H, I // 32] uint8 UE8M0 scales (group size 32)

Dispatches across three hardware-tuned regimes on RDNA3.5 (Wave32, 64 KiB LDS):

1. Direct Wave32 GEMV (M == 1): zero token sorting, two fused kernels total.
   Uses a branchless 4-bit E2M1 LUT (0xC8643210) with the 0.5 factor folded
   into UE8M0 decoding, contiguous vectorized activation loads, K_ROTATE
   K-tile staggering for power-of-2 H strides, and single-wave (num_warps=1,
   zero LDS/barrier) w13 (large-I) / w2 reduction with ROT_EXP expert
   staggering for small-I models.
2. Adaptive 1/2/4-row Grouped Wave32 GEMV (non-128-aligned shapes with M >= 2
   and M * top_k / E <= 1.5): moe_align_block_size(4) with CTA-uniform
   active-row branches and fused w13 gate/up + activation so shared expert
   weights stream once across 1..4 tokens without 16-row WMMA padding waste.
3. Grouped WMMA (128-aligned shapes for M >= 2, and all larger/denser batches):
   Triton tl.dot_scaled(bf16, e2m1) with matrix_instr_nonkdim=16, unmasked
   EVEN_K/EVEN_N fast path, K_ROTATE staggering for K % 1024 == 0
   channel-camping avoidance, and dynamic 16x64x128 / 32x64x{256,128} /
   64x128x128 tiling with GROUP_M L2 swizzling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.utils import use_gfx115_kernels

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig

__all__ = [
    "covered_layer",
    "mxfp4_w4a16_moe_gfx1151",
]

OCP_MX_BLOCK_SIZE = 32
_SUPPORTED_ACTIVATIONS = ("silu", "swiglu")
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


@dataclass(frozen=True)
class _ActivationSpec:
    """Resolved gated activation parameters consumed by the Triton kernels.

    act_type modes:
      - 0: clamped SwiGLU-OAI:
        g * sigmoid(alpha * g) * (u + beta) with g = min(gate, limit)
        and u = clamp(up, -limit, limit).
      - 1: plain SiLU: gate * sigmoid(gate) * up.
      - 2: clamped SiLU (same clamp formula as mode 0 with alpha = 1.0).
    """

    act_type: int
    is_interleaved: bool
    alpha: float
    beta: float
    limit: float


def _resolve_activation_spec(
    *,
    activation: str,
    gate_up_interleaved: bool,
    gemm1_alpha: Optional[float] = None,
    gemm1_beta: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
) -> Optional[_ActivationSpec]:
    """Map SGLang's MoeRunnerConfig activation fields to kernel parameters.

    Returns None when the requested activation mode is not supported by this
    kernel set.
    """
    if activation not in _SUPPORTED_ACTIVATIONS:
        return None
    clamp = float(gemm1_clamp_limit or swiglu_limit or 0.0)
    if gemm1_alpha is not None:
        alpha = float(gemm1_alpha)
        beta = float(gemm1_beta) if gemm1_beta is not None else 1.0
        limit = clamp if clamp > 0.0 else 7.0
        return _ActivationSpec(
            act_type=0,
            is_interleaved=bool(gate_up_interleaved),
            alpha=alpha,
            beta=beta,
            limit=limit,
        )
    if clamp > 0.0:
        beta = float(gemm1_beta) if gemm1_beta is not None else 0.0
        return _ActivationSpec(
            act_type=2,
            is_interleaved=bool(gate_up_interleaved),
            alpha=1.0,
            beta=beta,
            limit=clamp,
        )
    return _ActivationSpec(
        act_type=1,
        is_interleaved=bool(gate_up_interleaved),
        alpha=1.0,
        beta=0.0,
        limit=0.0,
    )


def covered_layer(
    layer: torch.nn.Module,
    moe_runner_config: MoeRunnerConfig,
    *,
    gate_up_interleaved: Optional[bool] = None,
) -> bool:
    """Whether mxfp4_w4a16_moe_gfx1151 covers this MXFP4 MoE layer."""
    if not use_gfx115_kernels():
        return False
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    w13_s = getattr(layer, "w13_weight_scale", None)
    w2_s = getattr(layer, "w2_weight_scale", None)
    if not (
        isinstance(w13, torch.Tensor)
        and isinstance(w2, torch.Tensor)
        and isinstance(w13_s, torch.Tensor)
        and isinstance(w2_s, torch.Tensor)
    ):
        return False
    if (
        w13.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or w13_s.dtype != torch.uint8
        or w2_s.dtype != torch.uint8
    ):
        return False
    if w13.ndim != 3 or w2.ndim != 3 or w13_s.ndim != 3 or w2_s.ndim != 3:
        return False
    e, w13_n, k_half = w13.shape
    h_dim = k_half * 2
    if w13_n % 2 != 0:
        return False
    inter_dim = w13_n // 2
    if h_dim % OCP_MX_BLOCK_SIZE != 0 or inter_dim % OCP_MX_BLOCK_SIZE != 0:
        return False
    if w2.shape != (e, h_dim, inter_dim // 2):
        return False
    if w13_s.shape != (e, w13_n, h_dim // OCP_MX_BLOCK_SIZE):
        return False
    if w2_s.shape != (e, h_dim, inter_dim // OCP_MX_BLOCK_SIZE):
        return False
    if not getattr(moe_runner_config, "is_gated", True):
        return False
    if gate_up_interleaved is None:
        gate_up_interleaved = bool(
            moe_runner_config.gemm1_alpha is not None
            and moe_runner_config.gate_up_interleaved
        )
    spec = _resolve_activation_spec(
        activation=moe_runner_config.activation,
        gate_up_interleaved=gate_up_interleaved,
        gemm1_alpha=moe_runner_config.gemm1_alpha,
        gemm1_beta=moe_runner_config.gemm1_beta,
        gemm1_clamp_limit=moe_runner_config.gemm1_clamp_limit,
        swiglu_limit=moe_runner_config.swiglu_limit,
    )
    return spec is not None


# ---------------------------------------------------------------------------
# Triton device helpers
# ---------------------------------------------------------------------------


@triton.jit
def _decode_e2m1_x2_lut(code):
    """Exact branchless decode of 4-bit E2M1 codes to 2*value in fp32.

    The 8 unsigned magnitudes multiplied by 2 are {0, 1, 2, 3, 4, 6, 8, 12},
    each fitting in 4 bits and packed into 0xC8643210. This eliminates the
    nested tl.where (v_cmp / v_cndmask) chain; the factor of 0.5 is folded once
    per 32-element block into the UE8M0 scale decode.
    """
    mag_x2 = ((0xC8643210 >> ((code & 0x7) << 2)) & 0xF).to(tl.float32)
    sign = (code & 0x8) << 28
    return (mag_x2.to(tl.uint32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit
def _decode_ue8m0_half_to_fp32(s_u32):
    """Exact 0.5 * decode(UE8M0) in fp32 (pairs with _decode_e2m1_x2_lut)."""
    normal = (s_u32 << 23).to(tl.float32, bitcast=True)
    return tl.where(s_u32 == 0, 5.877471754111438e-39, normal) * 0.5


@triton.jit
def _load_dequant_mxfp4_pair(
    w_base,
    s_base,
    kh,
    ks,
    n_mask,
    k_half_dim,
    k_grp_dim,
    BLOCK_N: tl.constexpr,
    GROUPS_K: tl.constexpr,
    HALF_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Load packed MXFP4 weights and UE8M0 scales and decode even/odd lanes."""
    if EVEN_K and EVEN_N:
        p = tl.load(w_base + kh[None, :]).to(tl.uint32)
        s = _decode_ue8m0_half_to_fp32(tl.load(s_base + ks[None, :]).to(tl.uint32))
    else:
        w_mask = (
            (kh[None, :] < k_half_dim)
            if EVEN_N
            else (
                n_mask[:, None]
                if EVEN_K
                else (n_mask[:, None] & (kh[None, :] < k_half_dim))
            )
        )
        s_mask = (
            (ks[None, :] < k_grp_dim)
            if EVEN_N
            else (
                n_mask[:, None]
                if EVEN_K
                else (n_mask[:, None] & (ks[None, :] < k_grp_dim))
            )
        )
        p = tl.load(w_base + kh[None, :], mask=w_mask, other=0).to(tl.uint32)
        s = _decode_ue8m0_half_to_fp32(
            tl.load(s_base + ks[None, :], mask=s_mask, other=127).to(tl.uint32)
        )
    sb = tl.reshape(
        tl.broadcast_to(s[:, :, None], (BLOCK_N, GROUPS_K, 16)),
        (BLOCK_N, HALF_K),
    )
    return (
        _decode_e2m1_x2_lut(p & 0xF) * sb,
        _decode_e2m1_x2_lut((p >> 4) & 0xF) * sb,
    )


@triton.jit
def _load_activation_pair(
    a_base,
    k0,
    k_dim,
    active,
    BLOCK_K: tl.constexpr,
    HALF_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Contiguous vectorized activation load split into even/odd fp32 lanes."""
    k_offs = k0 + tl.arange(0, BLOCK_K)
    if EVEN_K:
        a = tl.load(a_base + k_offs, mask=active, other=0.0).to(tl.float32)
    else:
        a = tl.load(a_base + k_offs, mask=(k_offs < k_dim) & active, other=0.0).to(
            tl.float32
        )
    return tl.split(tl.reshape(a, (HALF_K, 2)))


@triton.jit
def _apply_gated_act_fp32(
    gate,
    up,
    ACT_TYPE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """Apply gated MoE activation in fp32 registers."""
    if ACT_TYPE == 0 or ACT_TYPE == 2:
        g = tl.minimum(gate, LIMIT)
        u = tl.maximum(tl.minimum(up, LIMIT), -LIMIT)
        return g * tl.sigmoid(g * ALPHA) * (u + BETA)
    return gate * tl.sigmoid(gate) * up


@triton.jit
def _finalize_gemv_row(
    acc,
    slot,
    valid,
    eid,
    n_offs,
    n_mask,
    bias_ptr,
    stride_b_e,
    topk_weights_ptr,
    out_ptr,
    stride_o_slot,
    HAS_BIAS: tl.constexpr,
    MUL_TOPK_WEIGHT_IN: tl.constexpr,
    MUL_TOPK_WEIGHT_OUT: tl.constexpr,
):
    """Apply optional router weight, bias, and store a GEMV output row."""
    if MUL_TOPK_WEIGHT_IN:
        acc *= tl.load(topk_weights_ptr + slot, mask=valid, other=0.0).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(
            bias_ptr + eid.to(tl.int64) * stride_b_e + n_offs,
            mask=n_mask,
            other=0.0,
        ).to(tl.float32)
    if MUL_TOPK_WEIGHT_OUT:
        acc *= tl.load(topk_weights_ptr + slot, mask=valid, other=0.0).to(tl.float32)
    if valid:
        tl.store(
            out_ptr + slot.to(tl.int64) * stride_o_slot + n_offs,
            acc.to(out_ptr.dtype.element_ty),
            mask=n_mask,
        )


@triton.jit
def _finalize_w13_act_row(
    acc_g,
    acc_u,
    slot,
    valid,
    eid,
    j_offs,
    j_mask,
    g_rows,
    u_rows,
    bias_ptr,
    stride_b_e,
    topk_weights_ptr,
    out_ptr,
    stride_o_slot,
    HAS_BIAS: tl.constexpr,
    MUL_TOPK_WEIGHT_IN: tl.constexpr,
    ACT_TYPE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """Apply optional router weight, bias, gated activation, and store."""
    if MUL_TOPK_WEIGHT_IN:
        tw = tl.load(topk_weights_ptr + slot, mask=valid, other=0.0).to(tl.float32)
        acc_g *= tw
        acc_u *= tw
    if HAS_BIAS:
        b_base = bias_ptr + eid.to(tl.int64) * stride_b_e
        acc_g += tl.load(b_base + g_rows, mask=j_mask, other=0.0).to(tl.float32)
        acc_u += tl.load(b_base + u_rows, mask=j_mask, other=0.0).to(tl.float32)
    act = _apply_gated_act_fp32(acc_g, acc_u, ACT_TYPE, ALPHA, BETA, LIMIT)
    if valid:
        tl.store(
            out_ptr + slot.to(tl.int64) * stride_o_slot + j_offs,
            act.to(out_ptr.dtype.element_ty),
            mask=j_mask,
        )


# ---------------------------------------------------------------------------
# Regime 1: Direct Wave32 Decode GEMV (zero token sorting, 2D coalesced loads)
# ---------------------------------------------------------------------------


@triton.jit
def _mxfp4_w13_act_gemv_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    expert_map_ptr,
    out_ptr,
    i_dim,
    k_dim,
    stride_a_m,
    stride_w_e,
    stride_w_n,
    stride_s_e,
    stride_s_n,
    stride_b_e,
    stride_o_slot,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    K_ROTATE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    MUL_TOPK_WEIGHT_IN: tl.constexpr,
    ACT_TYPE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """Direct Wave32 GEMV for w13 MXFP4 + bias + fused gated activation."""
    slot = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    tok = slot // TOP_K

    eid = tl.load(topk_ids_ptr + slot).to(tl.int32)
    if HAS_EXPERT_MAP:
        eid = tl.where(
            eid >= 0,
            tl.load(expert_map_ptr + eid, mask=eid >= 0, other=-1),
            -1,
        )

    j_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    j_mask = j_offs < i_dim
    if eid < 0:
        tl.store(
            out_ptr + slot * stride_o_slot + j_offs,
            tl.zeros((BLOCK_N,), dtype=out_ptr.dtype.element_ty),
            mask=j_mask,
        )
        return

    g_rows = 2 * j_offs if INTERLEAVED else j_offs
    u_rows = 2 * j_offs + 1 if INTERLEAVED else j_offs + i_dim

    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 32
    k_half = tl.arange(0, HALF_K)
    k_scale = tl.arange(0, GROUPS_K)
    k_half_dim = k_dim >> 1
    k_grp_dim = k_dim >> 5

    w_e = w_ptr + eid.to(tl.int64) * stride_w_e
    s_e = s_ptr + eid.to(tl.int64) * stride_s_e
    wg_base = w_e + g_rows[:, None].to(tl.int64) * stride_w_n
    wu_base = w_e + u_rows[:, None].to(tl.int64) * stride_w_n
    sg_base = s_e + g_rows[:, None].to(tl.int64) * stride_s_n
    su_base = s_e + u_rows[:, None].to(tl.int64) * stride_s_n
    a_base = a_ptr + tok * stride_a_m

    acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)

    num_k_iter = tl.cdiv(k_dim, BLOCK_K)
    if K_ROTATE:
        k0_rot = (pid_n + slot.to(tl.int32) * 3) % tl.maximum(num_k_iter, 1)

    for k_it in range(0, num_k_iter):
        if K_ROTATE:
            k_idx = k_it + k0_rot
            k_idx = tl.where(k_idx >= num_k_iter, k_idx - num_k_iter, k_idx)
        else:
            k_idx = k_it
        k0 = k_idx * BLOCK_K
        a_lo, a_hi = _load_activation_pair(
            a_base, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
        )
        kh = (k0 >> 1) + k_half
        ks = (k0 >> 5) + k_scale
        wg_lo, wg_hi = _load_dequant_mxfp4_pair(
            wg_base,
            sg_base,
            kh,
            ks,
            j_mask,
            k_half_dim,
            k_grp_dim,
            BLOCK_N,
            GROUPS_K,
            HALF_K,
            EVEN_K,
            EVEN_N,
        )
        acc_g += tl.sum(wg_lo * a_lo[None, :] + wg_hi * a_hi[None, :], axis=1)
        wu_lo, wu_hi = _load_dequant_mxfp4_pair(
            wu_base,
            su_base,
            kh,
            ks,
            j_mask,
            k_half_dim,
            k_grp_dim,
            BLOCK_N,
            GROUPS_K,
            HALF_K,
            EVEN_K,
            EVEN_N,
        )
        acc_u += tl.sum(wu_lo * a_lo[None, :] + wu_hi * a_hi[None, :], axis=1)

    if MUL_TOPK_WEIGHT_IN:
        tw = tl.load(topk_weights_ptr + slot).to(tl.float32)
        acc_g *= tw
        acc_u *= tw
    if HAS_BIAS:
        b_base = bias_ptr + eid.to(tl.int64) * stride_b_e
        acc_g += tl.load(b_base + g_rows, mask=j_mask, other=0.0).to(tl.float32)
        acc_u += tl.load(b_base + u_rows, mask=j_mask, other=0.0).to(tl.float32)

    act = _apply_gated_act_fp32(acc_g, acc_u, ACT_TYPE, ALPHA, BETA, LIMIT)
    tl.store(
        out_ptr + slot * stride_o_slot + j_offs,
        act.to(out_ptr.dtype.element_ty),
        mask=j_mask,
    )


@triton.jit
def _mxfp4_w2_combine_gemv_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    expert_map_ptr,
    out_ptr,
    h_dim,
    i_dim,
    routed_scaling_factor,
    stride_a_slot,
    stride_w_e,
    stride_w_n,
    stride_s_e,
    stride_s_n,
    stride_b_e,
    stride_o_m,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    ROT_EXP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    MUL_TOPK_WEIGHT_OUT: tl.constexpr,
    HAS_ROUTED_SCALING: tl.constexpr,
):
    """Direct Wave32 GEMV for w2 MXFP4 + bias + fused top-k combine."""
    tok = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < h_dim

    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 32
    k_half = tl.arange(0, HALF_K)
    k_scale = tl.arange(0, GROUPS_K)
    k_half_dim = i_dim >> 1
    k_grp_dim = i_dim >> 5

    out_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    # Stagger expert visit order across adjacent N tiles to avoid DRAM/MALL
    # channel camping when w2 has a short power-of-2 row stride (e.g. I=512).
    exp_rot = (pid_n % TOP_K) if ROT_EXP else 0
    for j in range(0, TOP_K):
        k_idx = (j + exp_rot) % TOP_K if ROT_EXP else j
        slot = tok * TOP_K + k_idx
        eid = tl.load(topk_ids_ptr + slot).to(tl.int32)
        if HAS_EXPERT_MAP:
            eid = tl.where(
                eid >= 0,
                tl.load(expert_map_ptr + eid, mask=eid >= 0, other=-1),
                -1,
            )
        if eid >= 0:
            w_base = (
                w_ptr
                + eid.to(tl.int64) * stride_w_e
                + n_offs[:, None].to(tl.int64) * stride_w_n
            )
            s_base = (
                s_ptr
                + eid.to(tl.int64) * stride_s_e
                + n_offs[:, None].to(tl.int64) * stride_s_n
            )
            a_base = a_ptr + slot * stride_a_slot
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

            for k0 in range(0, i_dim, BLOCK_K):
                a_lo, a_hi = _load_activation_pair(
                    a_base, k0, i_dim, True, BLOCK_K, HALF_K, EVEN_K
                )
                w_lo, w_hi = _load_dequant_mxfp4_pair(
                    w_base,
                    s_base,
                    (k0 >> 1) + k_half,
                    (k0 >> 5) + k_scale,
                    n_mask,
                    k_half_dim,
                    k_grp_dim,
                    BLOCK_N,
                    GROUPS_K,
                    HALF_K,
                    EVEN_K,
                    EVEN_N,
                )
                acc += tl.sum(w_lo * a_lo[None, :] + w_hi * a_hi[None, :], axis=1)

            if HAS_BIAS:
                acc += tl.load(
                    bias_ptr + eid.to(tl.int64) * stride_b_e + n_offs,
                    mask=n_mask,
                    other=0.0,
                ).to(tl.float32)
            if MUL_TOPK_WEIGHT_OUT:
                out_acc += tl.load(topk_weights_ptr + slot).to(tl.float32) * acc
            else:
                out_acc += acc

    if HAS_ROUTED_SCALING:
        out_acc *= routed_scaling_factor
    tl.store(
        out_ptr + tok * stride_o_m + n_offs,
        out_acc.to(out_ptr.dtype.element_ty),
        mask=n_mask,
    )


# ---------------------------------------------------------------------------
# Regime 2: Adaptive 1/2/4-row Grouped Wave32 GEMV (with fused w13 activation)
# ---------------------------------------------------------------------------


@triton.jit
def _mxfp4_grouped_w13_act_gemv4_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    topk_weights_ptr,
    sorted_tok_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    out_ptr,
    i_dim,
    k_dim,
    num_valid_slots,
    stride_a_m,
    stride_w_e,
    stride_w_n,
    stride_s_e,
    stride_s_n,
    stride_b_e,
    stride_o_slot,
    TOP_K_DIV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    MUL_TOPK_WEIGHT_IN: tl.constexpr,
    ACT_TYPE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """Grouped 1/2/4-row Wave32 GEMV for w13 + bias + fused gated activation."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if pid_m * 4 >= tl.load(num_tokens_post_padded_ptr):
        return
    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int32)
    if eid < 0:
        return

    j_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    j_mask = j_offs < i_dim
    g_rows = 2 * j_offs if INTERLEAVED else j_offs
    u_rows = 2 * j_offs + 1 if INTERLEAVED else j_offs + i_dim

    t0 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 0).to(tl.int32)
    t1 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 1).to(tl.int32)
    t2 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 2).to(tl.int32)
    t3 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 3).to(tl.int32)
    v0, v1 = t0 < num_valid_slots, t1 < num_valid_slots
    v2, v3 = t2 < num_valid_slots, t3 < num_valid_slots

    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 32
    k_half = tl.arange(0, HALF_K)
    k_scale = tl.arange(0, GROUPS_K)
    k_half_dim = k_dim >> 1
    k_grp_dim = k_dim >> 5

    w_e = w_ptr + eid.to(tl.int64) * stride_w_e
    s_e = s_ptr + eid.to(tl.int64) * stride_s_e
    wg_base = w_e + g_rows[:, None].to(tl.int64) * stride_w_n
    wu_base = w_e + u_rows[:, None].to(tl.int64) * stride_w_n
    sg_base = s_e + g_rows[:, None].to(tl.int64) * stride_s_n
    su_base = s_e + u_rows[:, None].to(tl.int64) * stride_s_n
    a0 = a_ptr + tl.where(v0, t0 // TOP_K_DIV, 0).to(tl.int64) * stride_a_m

    if v1 == 0:
        acc_g0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            a0_lo, a0_hi = _load_activation_pair(
                a0, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            kh = (k0 >> 1) + k_half
            ks = (k0 >> 5) + k_scale
            wg_lo, wg_hi = _load_dequant_mxfp4_pair(
                wg_base,
                sg_base,
                kh,
                ks,
                j_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
                EVEN_K,
                EVEN_N,
            )
            acc_g0 += tl.sum(wg_lo * a0_lo[None, :] + wg_hi * a0_hi[None, :], axis=1)
            wu_lo, wu_hi = _load_dequant_mxfp4_pair(
                wu_base,
                su_base,
                kh,
                ks,
                j_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
                EVEN_K,
                EVEN_N,
            )
            acc_u0 += tl.sum(wu_lo * a0_lo[None, :] + wu_hi * a0_hi[None, :], axis=1)
        _finalize_w13_act_row(
            acc_g0,
            acc_u0,
            t0,
            v0,
            eid,
            j_offs,
            j_mask,
            g_rows,
            u_rows,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            ACT_TYPE,
            ALPHA,
            BETA,
            LIMIT,
        )
    elif v2 == 0:
        a1 = a_ptr + (t1 // TOP_K_DIV).to(tl.int64) * stride_a_m
        acc_g0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_g1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            a0_lo, a0_hi = _load_activation_pair(
                a0, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            a1_lo, a1_hi = _load_activation_pair(
                a1, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            kh = (k0 >> 1) + k_half
            ks = (k0 >> 5) + k_scale
            wg_lo, wg_hi = _load_dequant_mxfp4_pair(
                wg_base,
                sg_base,
                kh,
                ks,
                j_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
                EVEN_K,
                EVEN_N,
            )
            acc_g0 += tl.sum(wg_lo * a0_lo[None, :] + wg_hi * a0_hi[None, :], axis=1)
            acc_g1 += tl.sum(wg_lo * a1_lo[None, :] + wg_hi * a1_hi[None, :], axis=1)
            wu_lo, wu_hi = _load_dequant_mxfp4_pair(
                wu_base,
                su_base,
                kh,
                ks,
                j_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
                EVEN_K,
                EVEN_N,
            )
            acc_u0 += tl.sum(wu_lo * a0_lo[None, :] + wu_hi * a0_hi[None, :], axis=1)
            acc_u1 += tl.sum(wu_lo * a1_lo[None, :] + wu_hi * a1_hi[None, :], axis=1)
        _finalize_w13_act_row(
            acc_g0,
            acc_u0,
            t0,
            True,
            eid,
            j_offs,
            j_mask,
            g_rows,
            u_rows,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            ACT_TYPE,
            ALPHA,
            BETA,
            LIMIT,
        )
        _finalize_w13_act_row(
            acc_g1,
            acc_u1,
            t1,
            True,
            eid,
            j_offs,
            j_mask,
            g_rows,
            u_rows,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            ACT_TYPE,
            ALPHA,
            BETA,
            LIMIT,
        )
    else:
        a1 = a_ptr + (t1 // TOP_K_DIV).to(tl.int64) * stride_a_m
        a2 = a_ptr + (t2 // TOP_K_DIV).to(tl.int64) * stride_a_m
        a3 = a_ptr + tl.where(v3, t3 // TOP_K_DIV, 0).to(tl.int64) * stride_a_m
        acc_g0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_g1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_g2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_g3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            a0_lo, a0_hi = _load_activation_pair(
                a0, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            a1_lo, a1_hi = _load_activation_pair(
                a1, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            a2_lo, a2_hi = _load_activation_pair(
                a2, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            a3_lo, a3_hi = _load_activation_pair(
                a3, k0, k_dim, v3, BLOCK_K, HALF_K, EVEN_K
            )
            kh = (k0 >> 1) + k_half
            ks = (k0 >> 5) + k_scale
            wg_lo, wg_hi = _load_dequant_mxfp4_pair(
                wg_base,
                sg_base,
                kh,
                ks,
                j_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
                EVEN_K,
                EVEN_N,
            )
            acc_g0 += tl.sum(wg_lo * a0_lo[None, :] + wg_hi * a0_hi[None, :], axis=1)
            acc_g1 += tl.sum(wg_lo * a1_lo[None, :] + wg_hi * a1_hi[None, :], axis=1)
            acc_g2 += tl.sum(wg_lo * a2_lo[None, :] + wg_hi * a2_hi[None, :], axis=1)
            acc_g3 += tl.sum(wg_lo * a3_lo[None, :] + wg_hi * a3_hi[None, :], axis=1)
            wu_lo, wu_hi = _load_dequant_mxfp4_pair(
                wu_base,
                su_base,
                kh,
                ks,
                j_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
                EVEN_K,
                EVEN_N,
            )
            acc_u0 += tl.sum(wu_lo * a0_lo[None, :] + wu_hi * a0_hi[None, :], axis=1)
            acc_u1 += tl.sum(wu_lo * a1_lo[None, :] + wu_hi * a1_hi[None, :], axis=1)
            acc_u2 += tl.sum(wu_lo * a2_lo[None, :] + wu_hi * a2_hi[None, :], axis=1)
            acc_u3 += tl.sum(wu_lo * a3_lo[None, :] + wu_hi * a3_hi[None, :], axis=1)
        _finalize_w13_act_row(
            acc_g0,
            acc_u0,
            t0,
            True,
            eid,
            j_offs,
            j_mask,
            g_rows,
            u_rows,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            ACT_TYPE,
            ALPHA,
            BETA,
            LIMIT,
        )
        _finalize_w13_act_row(
            acc_g1,
            acc_u1,
            t1,
            True,
            eid,
            j_offs,
            j_mask,
            g_rows,
            u_rows,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            ACT_TYPE,
            ALPHA,
            BETA,
            LIMIT,
        )
        _finalize_w13_act_row(
            acc_g2,
            acc_u2,
            t2,
            True,
            eid,
            j_offs,
            j_mask,
            g_rows,
            u_rows,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            ACT_TYPE,
            ALPHA,
            BETA,
            LIMIT,
        )
        _finalize_w13_act_row(
            acc_g3,
            acc_u3,
            t3,
            v3,
            eid,
            j_offs,
            j_mask,
            g_rows,
            u_rows,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            ACT_TYPE,
            ALPHA,
            BETA,
            LIMIT,
        )


@triton.jit
def _mxfp4_grouped_gemv4_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    topk_weights_ptr,
    sorted_tok_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    out_ptr,
    n_dim,
    k_dim,
    num_valid_slots,
    stride_a_m,
    stride_w_e,
    stride_w_n,
    stride_s_e,
    stride_s_n,
    stride_b_e,
    stride_o_slot,
    TOP_K_DIV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    MUL_TOPK_WEIGHT_IN: tl.constexpr,
    MUL_TOPK_WEIGHT_OUT: tl.constexpr,
):
    """Grouped 4-row Wave32 GEMV with uniform 1/2/4-row CTA branching."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if pid_m * 4 >= tl.load(num_tokens_post_padded_ptr):
        return
    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int32)
    if eid < 0:
        return

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < n_dim
    t0 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 0).to(tl.int32)
    t1 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 1).to(tl.int32)
    t2 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 2).to(tl.int32)
    t3 = tl.load(sorted_tok_ids_ptr + pid_m * 4 + 3).to(tl.int32)
    v0, v1 = t0 < num_valid_slots, t1 < num_valid_slots
    v2, v3 = t2 < num_valid_slots, t3 < num_valid_slots

    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 32
    k_half = tl.arange(0, HALF_K)
    k_scale = tl.arange(0, GROUPS_K)
    k_half_dim = k_dim >> 1
    k_grp_dim = k_dim >> 5

    w_base = w_ptr + eid.to(tl.int64) * stride_w_e + (n_offs * stride_w_n)[:, None]
    s_base = s_ptr + eid.to(tl.int64) * stride_s_e + (n_offs * stride_s_n)[:, None]
    a0 = a_ptr + tl.where(v0, t0 // TOP_K_DIV, 0).to(tl.int64) * stride_a_m

    if v1 == 0:
        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            a0_lo, a0_hi = _load_activation_pair(
                a0, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            w_lo, w_hi = _load_dequant_mxfp4_pair(
                w_base,
                s_base,
                (k0 >> 1) + k_half,
                (k0 >> 5) + k_scale,
                n_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
                EVEN_K,
                EVEN_N,
            )
            acc0 += tl.sum(w_lo * a0_lo[None, :] + w_hi * a0_hi[None, :], axis=1)
        _finalize_gemv_row(
            acc0,
            t0,
            v0,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
    elif v2 == 0:
        a1 = a_ptr + (t1 // TOP_K_DIV).to(tl.int64) * stride_a_m
        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            a0_lo, a0_hi = _load_activation_pair(
                a0, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            a1_lo, a1_hi = _load_activation_pair(
                a1, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            w_lo, w_hi = _load_dequant_mxfp4_pair(
                w_base,
                s_base,
                (k0 >> 1) + k_half,
                (k0 >> 5) + k_scale,
                n_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
                EVEN_K,
                EVEN_N,
            )
            acc0 += tl.sum(w_lo * a0_lo[None, :] + w_hi * a0_hi[None, :], axis=1)
            acc1 += tl.sum(w_lo * a1_lo[None, :] + w_hi * a1_hi[None, :], axis=1)
        _finalize_gemv_row(
            acc0,
            t0,
            True,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
        _finalize_gemv_row(
            acc1,
            t1,
            True,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
    else:
        a1 = a_ptr + (t1 // TOP_K_DIV).to(tl.int64) * stride_a_m
        a2 = a_ptr + (t2 // TOP_K_DIV).to(tl.int64) * stride_a_m
        a3 = a_ptr + tl.where(v3, t3 // TOP_K_DIV, 0).to(tl.int64) * stride_a_m
        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, k_dim, BLOCK_K):
            a0_lo, a0_hi = _load_activation_pair(
                a0, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            a1_lo, a1_hi = _load_activation_pair(
                a1, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            a2_lo, a2_hi = _load_activation_pair(
                a2, k0, k_dim, True, BLOCK_K, HALF_K, EVEN_K
            )
            a3_lo, a3_hi = _load_activation_pair(
                a3, k0, k_dim, v3, BLOCK_K, HALF_K, EVEN_K
            )
            w_lo, w_hi = _load_dequant_mxfp4_pair(
                w_base,
                s_base,
                (k0 >> 1) + k_half,
                (k0 >> 5) + k_scale,
                n_mask,
                k_half_dim,
                k_grp_dim,
                BLOCK_N,
                GROUPS_K,
                HALF_K,
                EVEN_K,
                EVEN_N,
            )
            acc0 += tl.sum(w_lo * a0_lo[None, :] + w_hi * a0_hi[None, :], axis=1)
            acc1 += tl.sum(w_lo * a1_lo[None, :] + w_hi * a1_hi[None, :], axis=1)
            acc2 += tl.sum(w_lo * a2_lo[None, :] + w_hi * a2_hi[None, :], axis=1)
            acc3 += tl.sum(w_lo * a3_lo[None, :] + w_hi * a3_hi[None, :], axis=1)
        _finalize_gemv_row(
            acc0,
            t0,
            True,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
        _finalize_gemv_row(
            acc1,
            t1,
            True,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
        _finalize_gemv_row(
            acc2,
            t2,
            True,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )
        _finalize_gemv_row(
            acc3,
            t3,
            v3,
            eid,
            n_offs,
            n_mask,
            bias_ptr,
            stride_b_e,
            topk_weights_ptr,
            out_ptr,
            stride_o_slot,
            HAS_BIAS,
            MUL_TOPK_WEIGHT_IN,
            MUL_TOPK_WEIGHT_OUT,
        )


# ---------------------------------------------------------------------------
# Regime 3: Grouped WMMA using Triton tl.dot_scaled (mid-batch and prefill)
# ---------------------------------------------------------------------------


@triton.jit
def _mxfp4_grouped_wmma_kernel(
    a_ptr,
    w_ptr,
    s_ptr,
    bias_ptr,
    topk_weights_ptr,
    sorted_tok_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    out_ptr,
    n_dim,
    k_dim,
    num_valid_slots,
    num_pid_m,
    stride_a_m,
    stride_w_e,
    stride_w_n,
    stride_s_e,
    stride_s_n,
    stride_b_e,
    stride_o_m,
    TOP_K_DIV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    K_ROTATE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FUSE_INTERLEAVED_ACT: tl.constexpr,
    MUL_TOPK_WEIGHT_IN: tl.constexpr,
    MUL_TOPK_WEIGHT_OUT: tl.constexpr,
    ACT_TYPE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """RDNA3.5 MXFP4 grouped WMMA GEMM backed by Triton tl.dot_scaled."""
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(n_dim, BLOCK_N)
    if GROUP_M > 0:
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    if pid_m * BLOCK_M >= tl.load(num_tokens_post_padded_ptr):
        return
    eid = tl.load(expert_ids_ptr + pid_m).to(tl.int32)
    if eid < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    slots = tl.load(sorted_tok_ids_ptr + offs_m).to(tl.int32)
    m_mask = slots < num_valid_slots
    a_row_off = tl.where(m_mask, slots // TOP_K_DIV, 0).to(tl.int64) * stride_a_m

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < n_dim
    w_row_off = offs_n.to(tl.int64) * stride_w_n
    s_row_off = offs_n.to(tl.int64) * stride_s_n

    w_e = w_ptr + eid.to(tl.int64) * stride_w_e
    s_e = s_ptr + eid.to(tl.int64) * stride_s_e
    k_half_dim = k_dim >> 1
    k_grp_dim = k_dim >> 5

    k_offs = tl.arange(0, BLOCK_K)
    kh_offs = tl.arange(0, BLOCK_K // 2)
    ks_offs = tl.arange(0, BLOCK_K // 32)
    num_k_iter = tl.cdiv(k_dim, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if K_ROTATE:
        k0_rot = (pid_n + pid_m * 7) % tl.maximum(num_k_iter, 1)

    for k_it in range(0, num_k_iter):
        if K_ROTATE:
            k_idx = k_it + k0_rot
            k_idx = tl.where(k_idx >= num_k_iter, k_idx - num_k_iter, k_idx)
        else:
            k_idx = k_it
        k0 = k_idx * BLOCK_K
        k_cur = k0 + k_offs
        kh_cur = (k0 >> 1) + kh_offs
        ks_cur = (k0 >> 5) + ks_offs

        a_mask = (
            m_mask[:, None]
            if EVEN_K
            else (m_mask[:, None] & (k_cur[None, :] < k_dim))
        )
        a_tile = tl.load(
            a_ptr + a_row_off[:, None] + k_cur[None, :],
            mask=a_mask,
            other=0.0,
        ).to(tl.bfloat16)

        if EVEN_K and EVEN_N:
            w_nk = tl.load(w_e + w_row_off[:, None] + kh_cur[None, :])
            s_nk = tl.load(s_e + s_row_off[:, None] + ks_cur[None, :])
        else:
            w_mask = (
                (kh_cur[None, :] < k_half_dim)
                if EVEN_N
                else (
                    n_mask[:, None]
                    if EVEN_K
                    else (n_mask[:, None] & (kh_cur[None, :] < k_half_dim))
                )
            )
            s_mask = (
                (ks_cur[None, :] < k_grp_dim)
                if EVEN_N
                else (
                    n_mask[:, None]
                    if EVEN_K
                    else (n_mask[:, None] & (ks_cur[None, :] < k_grp_dim))
                )
            )
            w_nk = tl.load(
                w_e + w_row_off[:, None] + kh_cur[None, :],
                mask=w_mask,
                other=0,
            )
            s_nk = tl.load(
                s_e + s_row_off[:, None] + ks_cur[None, :],
                mask=s_mask,
                other=0,
            )

        acc = tl.dot_scaled(
            a_tile,
            None,
            "bf16",
            tl.trans(w_nk),
            s_nk,
            "e2m1",
            acc=acc,
            fast_math=True,
        )

    # Reload slots after K-loop so 64-bit store offsets do not inflate VGPRs.
    slots_out = tl.load(sorted_tok_ids_ptr + offs_m).to(tl.int64)
    m_mask_out = slots_out < num_valid_slots

    if MUL_TOPK_WEIGHT_IN:
        tw = tl.load(topk_weights_ptr + slots_out, mask=m_mask_out, other=0.0).to(
            tl.float32
        )
        acc = acc * tw[:, None]
    if HAS_BIAS:
        b = tl.load(
            bias_ptr + eid.to(tl.int64) * stride_b_e + offs_n,
            mask=n_mask,
            other=0.0,
        ).to(tl.float32)
        acc = acc + b[None, :]

    if FUSE_INTERLEAVED_ACT:
        gate, up = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N // 2, 2)))
        act_out = _apply_gated_act_fp32(gate, up, ACT_TYPE, ALPHA, BETA, LIMIT)
        out_n = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        tl.store(
            out_ptr + slots_out[:, None] * stride_o_m + out_n[None, :],
            act_out.to(out_ptr.dtype.element_ty),
            mask=m_mask_out[:, None] & (out_n[None, :] < (n_dim // 2)),
        )
    else:
        if MUL_TOPK_WEIGHT_OUT:
            tw = tl.load(topk_weights_ptr + slots_out, mask=m_mask_out, other=0.0).to(
                tl.float32
            )
            acc = acc * tw[:, None]
        tl.store(
            out_ptr + slots_out[:, None] * stride_o_m + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=m_mask_out[:, None] & n_mask[None, :],
        )


@triton.jit
def _mxfp4_gated_act_kernel(
    w13_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    out_ptr,
    inter_dim,
    stride_in_slot,
    stride_out_slot,
    BLOCK_N: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    ACT_TYPE: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """Apply separated [gate; up] gated activation for valid routed slots."""
    pid_n = tl.program_id(0)
    slot = tl.program_id(1).to(tl.int64)
    eid = tl.load(topk_ids_ptr + slot).to(tl.int32)
    if HAS_EXPERT_MAP:
        eid = tl.where(
            eid >= 0,
            tl.load(expert_map_ptr + eid, mask=eid >= 0, other=-1),
            -1,
        )
    if eid < 0:
        return
    j_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    j_mask = j_offs < inter_dim
    row_in = w13_ptr + slot * stride_in_slot
    gate = tl.load(row_in + j_offs, mask=j_mask, other=0.0).to(tl.float32)
    up = tl.load(row_in + inter_dim + j_offs, mask=j_mask, other=0.0).to(tl.float32)
    act = _apply_gated_act_fp32(gate, up, ACT_TYPE, ALPHA, BETA, LIMIT)
    tl.store(
        out_ptr + slot * stride_out_slot + j_offs,
        act.to(out_ptr.dtype.element_ty),
        mask=j_mask,
    )


@triton.jit
def _mxfp4_topk_reduce_kernel(
    w2_out_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    out_ptr,
    h_dim,
    routed_scaling_factor,
    stride_in_slot,
    stride_o_m,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    HAS_ROUTED_SCALING: tl.constexpr,
):
    """Sum TOP_K per-slot weighted w2 outputs into output[tok, :]."""
    pid_n = tl.program_id(0)
    tok = tl.program_id(1).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < h_dim
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k_idx in range(0, TOP_K):
        slot = tok * TOP_K + k_idx
        eid = tl.load(topk_ids_ptr + slot).to(tl.int32)
        if HAS_EXPERT_MAP:
            eid = tl.where(
                eid >= 0,
                tl.load(expert_map_ptr + eid, mask=eid >= 0, other=-1),
                -1,
            )
        valid = eid >= 0
        acc += tl.load(
            w2_out_ptr + slot * stride_in_slot + n_offs,
            mask=n_mask & valid,
            other=0.0,
        ).to(tl.float32)

    if HAS_ROUTED_SCALING:
        acc *= routed_scaling_factor
    tl.store(
        out_ptr + tok * stride_o_m + n_offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=n_mask,
    )


def _select_regime(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    hidden_dim: int,
    inter_dim: int,
) -> int:
    """Choose Regime 1 (direct GEMV), 2 (grouped 1/2/4-row GEMV), or 3 (WMMA).

    Tuned end-to-end on Radeon 8060S (gfx1151, Wave32, 64 KiB LDS) under real
    skewed MoE routing:
      - Regime 1 (zero sorting, 2 fused kernels): M == 1 decode.
      - Regime 3 (16x64x128 WMMA unmasked EVEN_K fast path): 128-aligned shapes
        for M >= 2 (e.g. Qwen3.5 H=2048, I=512), where hot experts accumulate
        multiple tokens per block, plus all denser batches (M * top_k / E > 1.5).
      - Regime 2 (adaptive 1/2/4-row grouped GEMV): non-128-aligned shapes
        (e.g. gpt-oss H=I=2880) for M >= 2 while M * top_k / E <= 1.5,
        deduplicating shared experts without 16-row WMMA padding waste.
    """
    if num_tokens <= 1:
        return 1
    if (hidden_dim % 128 == 0) and (inter_dim % 128 == 0):
        return 3
    est_m_per_expert = (num_tokens * top_k) / max(num_experts, 1)
    if est_m_per_expert <= 1.5:
        return 2
    return 3


def _select_wmma_config(
    est_m_per_expert: float,
    hidden_dim: int,
    inter_dim: int,
) -> tuple[int, int, int, int, int]:
    """Return (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, waves_per_eu) for Regime 3."""
    if est_m_per_expert <= 10.0:
        return 16, 64, 128, 0, 2
    if est_m_per_expert <= 40.0 or min(hidden_dim, inter_dim) < 1024:
        bk = 256 if (hidden_dim % 256 == 0 and inter_dim % 256 == 0) else 128
        return 32, 64, bk, 0, 1
    return 64, 128, 128, 4, 2


def mxfp4_w4a16_moe_gfx1151(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w13_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    activation: str = "silu",
    gate_up_interleaved: bool = False,
    gemm1_alpha: Optional[float] = None,
    gemm1_beta: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    apply_router_weight_on_input: bool = False,
    routed_scaling_factor: Optional[float] = None,
    expert_map: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    force_regime: Optional[int] = None,
) -> torch.Tensor:
    """Execute 3-regime Triton MXFP4 W4A16 Fused MoE on gfx115x.

    Accepts local expert IDs with -1 marking experts owned by other EP ranks
    (SGLang's standard dispatcher contract), or global IDs with expert_map.
    Graph-capturable: no host synchronization on any path.
    """
    num_tokens, hidden_dim = hidden_states.shape
    num_experts, w13_dim, _ = w13_weight.shape
    w2_dim = w2_weight.shape[1]
    if output is None:
        output = torch.empty(
            (num_tokens, w2_dim), dtype=hidden_states.dtype, device=hidden_states.device
        )
    if num_tokens == 0:
        return output

    if hidden_states.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            "mxfp4_w4a16_moe_gfx1151 expects bf16/fp16 activations, "
            f"got {hidden_states.dtype}"
        )

    spec = _resolve_activation_spec(
        activation=activation,
        gate_up_interleaved=gate_up_interleaved,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        swiglu_limit=swiglu_limit,
    )
    if spec is None:
        raise NotImplementedError(
            f"mxfp4_w4a16_moe_gfx1151 does not support activation={activation!r}"
        )

    hidden_states = hidden_states.contiguous()
    top_k = topk_ids.shape[1]
    inter_dim = w13_dim // 2
    num_slots = num_tokens * top_k
    has_w1_bias = w13_bias is not None
    has_w2_bias = w2_bias is not None
    has_emap = expert_map is not None
    scale_val = (
        float(routed_scaling_factor) if routed_scaling_factor is not None else 1.0
    )
    has_routed_scaling = scale_val != 1.0

    topk_ids_i32 = (
        topk_ids.contiguous()
        if topk_ids.dtype == torch.int32
        else topk_ids.to(torch.int32).contiguous()
    )
    topk_ids_flat = topk_ids_i32.reshape(-1)
    topk_w_flat = topk_weights.reshape(-1).contiguous()
    dummy_ptr = hidden_states

    act_buf = torch.empty(
        (num_slots, inter_dim), dtype=hidden_states.dtype, device=hidden_states.device
    )

    regime = (
        force_regime
        if force_regime is not None
        else _select_regime(num_tokens, num_experts, top_k, hidden_dim, inter_dim)
    )

    # Regime 1: Direct Wave32 GEMV (zero token sorting, 2 kernels total).
    if regime == 1:
        # Large-I models (e.g. gpt-oss I=2880) reach ~200 GB/s with single-wave
        # BN=4 CTAs (zero LDS/barrier); small-I models (e.g. Qwen3.5 I=512)
        # prefer BN=8, num_warps=4 to amortize activation loads across 8 rows.
        if inter_dim >= 1024:
            bn_w13, nw_w13 = 4, 1
        elif inter_dim >= 128:
            bn_w13, nw_w13 = 8, 4
        else:
            bn_w13, nw_w13 = 4, 2
        bk_w13 = 512 if hidden_dim >= 512 else (256 if hidden_dim >= 256 else 64)
        _mxfp4_w13_act_gemv_kernel[(num_slots, triton.cdiv(inter_dim, bn_w13))](
            hidden_states,
            w13_weight,
            w13_weight_scale,
            w13_bias if has_w1_bias else dummy_ptr,
            topk_ids_flat,
            topk_w_flat,
            expert_map if has_emap else dummy_ptr,
            act_buf,
            inter_dim,
            hidden_dim,
            hidden_states.stride(0),
            w13_weight.stride(0),
            w13_weight.stride(1),
            w13_weight_scale.stride(0),
            w13_weight_scale.stride(1),
            w13_bias.stride(0) if has_w1_bias else 0,
            act_buf.stride(0),
            TOP_K=top_k,
            BLOCK_N=bn_w13,
            BLOCK_K=bk_w13,
            INTERLEAVED=spec.is_interleaved,
            EVEN_K=(hidden_dim % bk_w13 == 0),
            EVEN_N=(inter_dim % bn_w13 == 0),
            K_ROTATE=(hidden_dim >= 1024 and hidden_dim % 1024 == 0),
            HAS_BIAS=has_w1_bias,
            HAS_EXPERT_MAP=has_emap,
            MUL_TOPK_WEIGHT_IN=apply_router_weight_on_input,
            ACT_TYPE=spec.act_type,
            ALPHA=spec.alpha,
            BETA=spec.beta,
            LIMIT=spec.limit,
            num_warps=nw_w13,
            num_stages=1,
            waves_per_eu=2,
        )
        # Single-wave w2 eliminates cross-warp barrier overhead. For short
        # power-of-2 w2 rows (I <= 512), BN=2 with ROT_EXP doubles grid
        # occupancy and staggers expert reads across memory channels.
        bk_w2 = 512 if inter_dim >= 512 else (256 if inter_dim >= 256 else 64)
        small_i_w2 = inter_dim <= 512 and w2_dim >= 512
        bn_w2 = 2 if small_i_w2 else (4 if w2_dim >= 4 else 2)
        rot_exp_w2 = small_i_w2 and top_k > 1
        _mxfp4_w2_combine_gemv_kernel[(num_tokens, triton.cdiv(w2_dim, bn_w2))](
            act_buf,
            w2_weight,
            w2_weight_scale,
            w2_bias if has_w2_bias else dummy_ptr,
            topk_ids_flat,
            topk_w_flat,
            expert_map if has_emap else dummy_ptr,
            output,
            w2_dim,
            inter_dim,
            scale_val,
            act_buf.stride(0),
            w2_weight.stride(0),
            w2_weight.stride(1),
            w2_weight_scale.stride(0),
            w2_weight_scale.stride(1),
            w2_bias.stride(0) if has_w2_bias else 0,
            output.stride(0),
            TOP_K=top_k,
            BLOCK_N=bn_w2,
            BLOCK_K=bk_w2,
            EVEN_K=(inter_dim % bk_w2 == 0),
            EVEN_N=(w2_dim % bn_w2 == 0),
            ROT_EXP=rot_exp_w2,
            HAS_BIAS=has_w2_bias,
            HAS_EXPERT_MAP=has_emap,
            MUL_TOPK_WEIGHT_OUT=not apply_router_weight_on_input,
            HAS_ROUTED_SCALING=has_routed_scaling,
            num_warps=1,
            num_stages=1,
            waves_per_eu=2,
        )
        return output

    # Map global IDs to local IDs before moe_align_block_size when expert_map is passed.
    if has_emap:
        local_topk_ids = torch.where(
            topk_ids_i32 >= 0,
            expert_map[topk_ids_i32.clamp_min(0)],
            topk_ids_i32,
        ).to(torch.int32)
    else:
        local_topk_ids = topk_ids_i32

    w2_buf = torch.empty(
        (num_slots, w2_dim), dtype=hidden_states.dtype, device=hidden_states.device
    )

    def _run_topk_reduce() -> None:
        reduce_bn = 256 if w2_dim >= 256 else 64
        _mxfp4_topk_reduce_kernel[(triton.cdiv(w2_dim, reduce_bn), num_tokens)](
            w2_buf,
            topk_ids_flat,
            expert_map if has_emap else dummy_ptr,
            output,
            w2_dim,
            scale_val,
            w2_buf.stride(0),
            output.stride(0),
            TOP_K=top_k,
            BLOCK_N=reduce_bn,
            HAS_EXPERT_MAP=has_emap,
            HAS_ROUTED_SCALING=has_routed_scaling,
            num_warps=4,
            num_stages=1,
        )

    # Regime 2: Adaptive 1/2/4-row grouped Wave32 GEMV (fused w13 + activation).
    est_m_per_expert = num_slots / max(num_experts, 1)
    if regime == 2:
        sorted_ids, expert_ids, num_post = moe_align_block_size(
            local_topk_ids,
            4,
            num_experts,
            ignore_invalid_expert=True,
        )
        num_m_blocks = expert_ids.shape[0]

        # When most 4-row blocks have a single active row (est_m <= 0.75),
        # BK=512 saturates DRAM bandwidth; denser blocks prefer BK=256 to keep
        # multi-row VGPR usage below spill thresholds.
        use_wide_k = est_m_per_expert <= 0.75
        bn_w13_g4 = 8 if inter_dim >= 64 else 4
        bk_w13_g4 = (
            512
            if (use_wide_k and hidden_dim >= 512)
            else (256 if hidden_dim >= 256 else 64)
        )
        nw_w13_g4 = 4 if bk_w13_g4 == 512 else 2
        _mxfp4_grouped_w13_act_gemv4_kernel[
            (triton.cdiv(inter_dim, bn_w13_g4), num_m_blocks)
        ](
            hidden_states,
            w13_weight,
            w13_weight_scale,
            w13_bias if has_w1_bias else dummy_ptr,
            topk_w_flat,
            sorted_ids,
            expert_ids,
            num_post,
            act_buf,
            inter_dim,
            hidden_dim,
            num_slots,
            hidden_states.stride(0),
            w13_weight.stride(0),
            w13_weight.stride(1),
            w13_weight_scale.stride(0),
            w13_weight_scale.stride(1),
            w13_bias.stride(0) if has_w1_bias else 0,
            act_buf.stride(0),
            TOP_K_DIV=top_k,
            BLOCK_N=bn_w13_g4,
            BLOCK_K=bk_w13_g4,
            INTERLEAVED=spec.is_interleaved,
            EVEN_K=(hidden_dim % bk_w13_g4 == 0),
            EVEN_N=(inter_dim % bn_w13_g4 == 0),
            HAS_BIAS=has_w1_bias,
            MUL_TOPK_WEIGHT_IN=apply_router_weight_on_input,
            ACT_TYPE=spec.act_type,
            ALPHA=spec.alpha,
            BETA=spec.beta,
            LIMIT=spec.limit,
            num_warps=nw_w13_g4,
            num_stages=1,
            waves_per_eu=2,
        )

        bk_w2_g4 = (
            512
            if (use_wide_k and inter_dim >= 512)
            else (256 if inter_dim >= 256 else 64)
        )
        bn_w2_g4 = 8 if bk_w2_g4 == 512 else 16
        nw_w2_g4 = 2
        _mxfp4_grouped_gemv4_kernel[(triton.cdiv(w2_dim, bn_w2_g4), num_m_blocks)](
            act_buf,
            w2_weight,
            w2_weight_scale,
            w2_bias if has_w2_bias else dummy_ptr,
            topk_w_flat,
            sorted_ids,
            expert_ids,
            num_post,
            w2_buf,
            w2_dim,
            inter_dim,
            num_slots,
            act_buf.stride(0),
            w2_weight.stride(0),
            w2_weight.stride(1),
            w2_weight_scale.stride(0),
            w2_weight_scale.stride(1),
            w2_bias.stride(0) if has_w2_bias else 0,
            w2_buf.stride(0),
            TOP_K_DIV=1,
            BLOCK_N=bn_w2_g4,
            BLOCK_K=bk_w2_g4,
            EVEN_K=(inter_dim % bk_w2_g4 == 0),
            EVEN_N=(w2_dim % bn_w2_g4 == 0),
            HAS_BIAS=has_w2_bias,
            MUL_TOPK_WEIGHT_IN=False,
            MUL_TOPK_WEIGHT_OUT=not apply_router_weight_on_input,
            num_warps=nw_w2_g4,
            num_stages=1,
            waves_per_eu=2,
        )
        _run_topk_reduce()
        return output

    # Regime 3: Grouped WMMA (tl.dot_scaled) with matrix_instr_nonkdim=16 and
    # K_ROTATE staggering for K % 1024 == 0 channel-camping avoidance.
    block_m, block_n, block_k, group_m, wpe = _select_wmma_config(
        est_m_per_expert, hidden_dim, inter_dim
    )

    sorted_ids, expert_ids, num_post = moe_align_block_size(
        local_topk_ids,
        block_m,
        num_experts,
        ignore_invalid_expert=True,
    )
    num_m_blocks = expert_ids.shape[0]

    def _launch_wmma(
        a: torch.Tensor,
        w: torch.Tensor,
        s: torch.Tensor,
        b: Optional[torch.Tensor],
        out_t: torch.Tensor,
        n_dim: int,
        k_dim: int,
        tk_div: int,
        fuse_act: bool,
        mul_in: bool,
        mul_out: bool,
    ) -> None:
        has_b = b is not None
        bk = 64 if k_dim < 128 else (min(block_k, 128) if k_dim < block_k else block_k)
        grid = (triton.cdiv(n_dim, block_n) * num_m_blocks,)
        _mxfp4_grouped_wmma_kernel[grid](
            a,
            w,
            s,
            b if has_b else dummy_ptr,
            topk_w_flat,
            sorted_ids,
            expert_ids,
            num_post,
            out_t,
            n_dim,
            k_dim,
            num_slots,
            num_m_blocks,
            a.stride(0),
            w.stride(0),
            w.stride(1),
            s.stride(0),
            s.stride(1),
            b.stride(0) if has_b else 0,
            out_t.stride(0),
            TOP_K_DIV=tk_div,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=bk,
            GROUP_M=group_m,
            EVEN_K=(k_dim % bk == 0),
            EVEN_N=(n_dim % block_n == 0),
            K_ROTATE=(k_dim >= 1024 and k_dim % 1024 == 0),
            HAS_BIAS=has_b,
            FUSE_INTERLEAVED_ACT=fuse_act,
            MUL_TOPK_WEIGHT_IN=mul_in,
            MUL_TOPK_WEIGHT_OUT=mul_out,
            ACT_TYPE=spec.act_type if fuse_act else 0,
            ALPHA=spec.alpha if fuse_act else 1.0,
            BETA=spec.beta if fuse_act else 0.0,
            LIMIT=spec.limit if fuse_act else 0.0,
            num_warps=4,
            num_stages=1,
            waves_per_eu=wpe,
            matrix_instr_nonkdim=16,
        )

    fuse_interleaved = spec.is_interleaved
    if fuse_interleaved:
        w13_out = act_buf
    else:
        w13_out = torch.empty(
            (num_slots, w13_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

    _launch_wmma(
        hidden_states,
        w13_weight,
        w13_weight_scale,
        w13_bias,
        w13_out,
        w13_dim,
        hidden_dim,
        top_k,
        fuse_interleaved,
        apply_router_weight_on_input,
        False,
    )
    if not fuse_interleaved:
        act_bn = 256 if inter_dim >= 256 else 64
        _mxfp4_gated_act_kernel[(triton.cdiv(inter_dim, act_bn), num_slots)](
            w13_out,
            topk_ids_flat,
            expert_map if has_emap else dummy_ptr,
            act_buf,
            inter_dim,
            w13_out.stride(0),
            act_buf.stride(0),
            BLOCK_N=act_bn,
            HAS_EXPERT_MAP=has_emap,
            ACT_TYPE=spec.act_type,
            ALPHA=spec.alpha,
            BETA=spec.beta,
            LIMIT=spec.limit,
            num_warps=4,
            num_stages=1,
        )

    _launch_wmma(
        act_buf,
        w2_weight,
        w2_weight_scale,
        w2_bias,
        w2_buf,
        w2_dim,
        inter_dim,
        1,
        False,
        False,
        not apply_router_weight_on_input,
    )
    _run_topk_reduce()
    return output
