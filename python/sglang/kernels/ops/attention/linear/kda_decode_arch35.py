"""Ascend 950 (NPU arch35) KDA decode: state-contiguous recurrent kernel.

A dedicated Triton decode kernel for Kimi Delta Attention on Ascend 950,
injected via ``AscendKDAAttnBackend`` (``self.kernel_dispatcher.decode_kernel``)
instead of threading NPU branches through the shared
``fused_sigmoid_gating_recurrent.py``. It covers plain decode only:

- one token per sequence (T=1), no tree attention, no intermediate state
  caching, no ReplaySSM ring writes, no state-update disable;
- the recurrent state tile is oriented ``[BV, BK]``, matching the state
  pool's natural ``[slot, HV, V, K]`` row-major layout, so state
  load/store compile to contiguous bulk copies instead of strided
  gathers (~4x faster measured on Ascend 950, TP8 decode);
- the value tile widens to BV=64 at batch >= 16 (measured optimum,
  GLM-5.3-Flash TP8 microbenchmark, ~17% over the BV=32 generic default
  at bs=64/96); smaller batches keep the narrow default so the halved
  program count does not hurt latency.

K-axis reductions flip axis 0 -> axis 1 relative to the shared kernel, so
outputs are ~1 ulp fp32 from the default orientation, not bit-exact. Target
verify remains on its existing path; this decode-only kernel is never selected
for verify.

Numerics mirror the shared kernel's plain decode path: sigmoid gating
``g = -exp(A_log) * softplus(a + dt_bias)`` (or the safe gate
``lower_bound * sigmoid(exp(A_log) * (a + dt_bias))`` when configured),
``beta = sigmoid(b)``, QK l2-norm in kernel, and the delta-rule recurrence

    h <- exp(g) * h
    v <- beta * (v - h^T k)
    h <- h + k (x) v
    o  <- h^T q
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _kda_decode_arch35_kernel(
    q,
    k,
    v,
    a,
    b,
    o,
    A_log,
    dt_bias,
    h0_source,
    h0_indices,
    cu_seqlens,
    scale,
    lower_bound,
    all_tokens,
    stride_a,
    stride_q,
    stride_k,
    stride_v,
    stride_b,
    stride_h0_source,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    """State-contiguous KDA decode; see the module docstring."""
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_h = i_hv // (HV // H)

    bos, eos = (
        tl.load(cu_seqlens + i_n).to(tl.int64),
        tl.load(cu_seqlens + i_n + 1).to(tl.int64),
    )
    # Zero-token sequences (graph-capture padding) read and write nothing.
    is_active = bos < eos

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + bos * stride_q + i_h * K + o_k
    p_k = k + bos * stride_k + i_h * K + o_k
    p_v = v + bos * stride_v + i_hv * V + o_v
    p_b = b + bos * stride_b + i_hv
    p_o = o + (bos * HV + i_hv) * V + o_v
    p_A_log = A_log + i_hv
    p_a = a + bos * stride_a + i_hv * K + o_k
    p_dt_bias = dt_bias + i_hv * K + o_k

    mask_k = o_k < K
    mask_v = o_v < V
    # State tile [BV, BK]: matches [slot, HV, V, K] row-major.
    mask_h = mask_v[:, None] & mask_k[None, :]

    # Load the committed state (skip -1 padding slots).
    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    idx = tl.load(h0_indices + i_n).to(tl.int64)
    has_state = (idx >= 0) & is_active
    if has_state:
        p_h0 = (
            h0_source
            + idx * stride_h0_source
            + i_hv * K * V
            + o_v[:, None] * K
            + o_k[None, :]
        )
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    # Load this step's inputs (masked off for zero-token sequences).
    b_q = tl.load(p_q, mask=mask_k & is_active, other=0).to(tl.float32)
    b_k = tl.load(p_k, mask=mask_k & is_active, other=0).to(tl.float32)
    b_v = tl.load(p_v, mask=mask_v & is_active, other=0).to(tl.float32)
    b_b = tl.load(p_b, mask=is_active, other=0).to(tl.float32)

    # Load gating parameters
    b_A_log = tl.load(p_A_log).to(tl.float32)
    b_a = tl.load(p_a, mask=mask_k & is_active, other=0).to(tl.float32)
    b_dt_bias = tl.load(p_dt_bias, mask=mask_k & is_active, other=0).to(tl.float32)

    x = b_a + b_dt_bias
    if USE_LOWER_BOUND:
        # KDA safe gate: lower_bound * sigmoid(exp(A_log) * (a + dt_bias))
        b_g = lower_bound * tl.sigmoid(tl.exp(b_A_log) * x)
    else:
        # g = -exp(A_log) * softplus(a + dt_bias), stable for large x.
        softplus_x = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        b_g = -tl.exp(b_A_log) * softplus_x

    # beta = sigmoid(b)
    b_beta = 1.0 / (1.0 + tl.exp(-b_b))

    if USE_QK_L2NORM_IN_KERNEL:
        q_sum_sq = tl.sum(b_q * b_q)
        k_sum_sq = tl.sum(b_k * b_k)
        b_q *= 1.0 / tl.sqrt(q_sum_sq + 1e-6)
        b_k *= 1.0 / tl.sqrt(k_sum_sq + 1e-6)

    b_q = b_q * scale

    # Apply gating to the state: h *= exp(g) per v-head.
    b_h *= tl.exp(b_g[None, :])

    # Delta rule: v -= sum(h * k, over K)
    b_v -= tl.sum(b_h * b_k[None, :], 1)
    # Apply beta gating.
    b_v *= b_beta
    # Update state: h += k (x) v.
    b_h += b_k[None, :] * b_v[:, None]
    # Output: o = sum(h * q, over K).
    b_o = tl.sum(b_h * b_q[None, :], 1)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v & is_active)

    # Write the updated state back to the slot pool.
    if has_state:
        p_h0 = (
            h0_source
            + idx * stride_h0_source
            + i_hv * K * V
            + o_v[:, None] * K
            + o_k[None, :]
        )
        tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)

    # Graph padding has no tokens in cu_seqlens, so the decode above never
    # writes those output rows. Clear the unused tail from the last
    # sequence's programs, without touching real tokens or state slots.
    if i_n == tl.num_programs(1) - 1:
        for pad_token in range(eos.to(tl.int32), all_tokens):
            p_pad = o + (pad_token * HV + i_hv) * V + o_v
            tl.store(p_pad, 0.0, mask=mask_v)


def kda_decode_arch35(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    lower_bound: Optional[float] = None,
    **kwargs,
) -> torch.Tensor:
    """Ascend 950 state-contiguous KDA decode (one token per sequence).

    Accepts either the standard varlen ``[1, total_tokens, ...]`` layout or
    the equivalent ``[num_sequences, 1, ...]`` layout. The latter is retained
    for direct callers; the SGLang backend normally passes the former.
    The remaining ``**kwargs`` (verify-only ones) are accepted and ignored
    because this kernel is only selected for plain decode.
    """
    B, T, H, K = k.shape
    V = v.shape[-1]
    HV = v.shape[2]
    if B != 1 and T != 1:
        raise ValueError(
            "arch35 KDA decode expects [1, total_tokens, ...] or "
            "[num_sequences, 1, ...] input"
        )

    # In varlen layout dim 1 is the token dimension. In the direct packed
    # layout dim 0 is the token dimension because dim 1 is always size one.
    def token_stride(x: torch.Tensor) -> int:
        return x.stride(1) if x.shape[0] == 1 else x.stride(0)

    # BV floor: below n ~ 16 the halved program count hurts latency, so the
    # tile stays at the narrow default. V < 64 caps at its power of two.
    n = len(query_start_loc) - 1
    BV = (
        min(triton.next_power_of_2(V), 64)
        if n >= 16
        else min(triton.next_power_of_2(V), 32)
    )
    BK = triton.next_power_of_2(K)
    NV = triton.cdiv(V, BV)

    o = q.new_empty(B, T, HV, V)

    _kda_decode_arch35_kernel[(NV, n, HV)](
        q,
        k,
        v,
        a,
        b,
        o,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        query_start_loc,
        K**-0.5,
        lower_bound if lower_bound is not None else 0.0,
        B * T,
        token_stride(a),
        token_stride(q),
        token_stride(k),
        token_stride(v),
        token_stride(b),
        ssm_states.stride(0),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        USE_QK_L2NORM_IN_KERNEL=True,
        USE_LOWER_BOUND=lower_bound is not None,
        num_warps=1,
    )
    return o
