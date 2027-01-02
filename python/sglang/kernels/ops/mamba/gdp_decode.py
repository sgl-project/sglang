"""Fused single-token decode kernel for Gated DeltaProduct (GDP) linear attention.

Replaces the per-layer FLA ``chunk_gated_delta_rule`` pipeline for decode
(recompute_w_u / kkt_solve / chunk_fwd_h / ...) with one Triton kernel per
layer: each program owns a (batch, head, V-block) slice of the FP32
``[rows, H, V, K]`` state (tile ``[V, K]``, K contiguous), computes the decay /
Householder gates from the raw ``a``/``b`` inputs,
applies the n beta-gated rank-1 updates in registers and writes the updated
state and the query output back. Semantics match the FLA path configured in
``gdp_backend.gdp_decode_fla``: q/k are L2-normalized (eps 1e-6, rounded to
bf16 like ``l2norm_fwd``), decay applies to the first Householder row only,
and the query reads the state after the last row.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gdp_decode_fused_kernel(
    Q,
    K,
    V,
    A,
    B,
    A_LOG,
    DT_BIAS,
    STATE,
    OUT,
    IDX,
    stride_qb,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_ab,
    stride_ah,
    stride_br,
    stride_bh,
    stride_state_row,
    stride_ob,
    stride_oh,
    N: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
):
    pid_v = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    idx = tl.load(IDX + pid_b).to(tl.int64)
    valid = idx >= 0
    safe_idx = tl.maximum(idx, 0)

    cols_v = pid_v * BV + tl.arange(0, BV)
    vmask = cols_v < V_DIM
    rows_k = tl.arange(0, K_DIM)

    # Gates (FP32, matching gdp_gates / the HF reference).
    a_log_h = tl.load(A_LOG + pid_h).to(tl.float32)
    dt_bias_h = tl.load(DT_BIAS + pid_h).to(tl.float32)
    a_bh = tl.load(A + pid_b * stride_ab + pid_h * stride_ah).to(tl.float32)
    x = a_bh + dt_bias_h
    softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    log_alpha = -tl.exp(a_log_h) * softplus
    alpha = tl.exp(log_alpha)

    # FLA stores the state as [rows, H, V, K]; this tile is [BV, K].
    state_base = safe_idx * stride_state_row + pid_h * V_DIM * K_DIM
    s_ptrs = STATE + state_base + cols_v[:, None] * K_DIM + rows_k[None, :]
    S = tl.load(s_ptrs, mask=vmask[:, None], other=0.0)

    for i in tl.static_range(N):
        b_val = tl.load(B + (pid_b * N + i) * stride_br + pid_h * stride_bh).to(
            tl.float32
        )
        beta = 1.0 / (1.0 + tl.exp(-b_val))
        k_i = tl.load(
            K + pid_b * stride_kb + i * stride_ks + pid_h * stride_kh + rows_k
        ).to(tl.float32)
        k_i = k_i * tl.rsqrt(tl.sum(k_i * k_i) + 1e-6)
        k_i = k_i.to(tl.bfloat16).to(tl.float32)
        if i == 0:
            S = S * alpha
        pred = tl.sum(S * k_i[None, :], axis=1)
        v_i = tl.load(
            V + pid_b * stride_vb + i * stride_vs + pid_h * stride_vh + cols_v,
            mask=vmask,
            other=0.0,
        ).to(tl.float32)
        vn = (v_i - pred) * beta
        S = S + vn[:, None] * k_i[None, :]

    q = tl.load(Q + pid_b * stride_qb + pid_h * stride_qh + rows_k).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q) + 1e-6)
    q = q.to(tl.bfloat16).to(tl.float32)
    o = tl.sum(S * q[None, :], axis=1) * SCALE

    o_ptrs = OUT + pid_b * stride_ob + pid_h * stride_oh + cols_v
    tl.store(o_ptrs, o.to(OUT.dtype.element_ty), mask=vmask & valid)
    s_store_ptrs = (
        STATE
        + idx * stride_state_row
        + pid_h * V_DIM * K_DIM
        + cols_v[:, None] * K_DIM
        + rows_k[None, :]
    )
    tl.store(s_store_ptrs, S, mask=(vmask[:, None] & valid))


def gdp_decode_fused(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> torch.Tensor:
    """Single-token GDP decode. Shapes: query ``[B, H, K]``, key ``[B, n, H, K]``,
    value ``[B, n, H, V]``, a ``[B, H]``, b ``[B * n, H]``, state
    ``[rows, H, V, K]`` FP32; updates ``ssm_states[cache_indices]`` in place."""
    batch, n, num_heads, head_k = key.shape
    head_v = value.shape[-1]
    out = torch.empty(
        (batch, num_heads, head_v), dtype=query.dtype, device=query.device
    )
    if batch == 0:
        return out
    bv = 16 if head_v >= 16 else triton.next_power_of_2(head_v)
    _gdp_decode_fused_kernel[(triton.cdiv(head_v, bv), num_heads, batch)](
        query,
        key,
        value,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        out,
        cache_indices,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        ssm_states.stride(0),
        out.stride(0),
        out.stride(1),
        N=n,
        K_DIM=head_k,
        V_DIM=head_v,
        BV=bv,
        SCALE=head_k**-0.5,
        num_warps=4,
    )
    return out
