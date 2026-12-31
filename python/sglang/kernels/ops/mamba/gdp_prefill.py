"""Fused variable-length prefill kernel for Gated DeltaProduct (GDP) linear attention.

Replaces FLA's chunked ``chunk_gated_delta_rule`` pipeline for prefill on
gfx1151: one program owns a ``(request, head, V-block)`` slice of the FP32
state and scans the request's tokens sequentially in registers, applying the
decay and the ``n`` beta-gated rank-1 Householder updates per token and
writing the query output. q/k are L2-normalized inline (eps 1e-6, rounded to
bf16 like FLA ``l2norm_fwd``) and the output carries FLA's default
``1/sqrt(K)`` scale.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gdp_prefill_fused_kernel(
    Q,
    K,
    V,
    ALPHA,
    BETA,
    STATE,
    OUT,
    IDX,
    CU,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_ki,
    stride_kh,
    stride_vt,
    stride_vi,
    stride_vh,
    stride_at,
    stride_ah,
    stride_bt,
    stride_bh,
    stride_state_row,
    stride_ot,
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

    t0 = tl.load(CU + pid_b).to(tl.int64)
    t1 = tl.load(CU + pid_b + 1).to(tl.int64)
    idx = tl.load(IDX + pid_b).to(tl.int64)
    valid = idx >= 0
    safe_idx = tl.maximum(idx, 0)

    cols_v = pid_v * BV + tl.arange(0, BV)
    vmask = cols_v < V_DIM
    rows_k = tl.arange(0, K_DIM)

    # FLA stores the state as [rows, H, V, K]; this tile is [BV, K].
    state_base = safe_idx * stride_state_row + pid_h * V_DIM * K_DIM
    s_ptrs = STATE + state_base + cols_v[:, None] * K_DIM + rows_k[None, :]
    S = tl.load(s_ptrs, mask=vmask[:, None], other=0.0)

    for t in tl.range(t0, t1):
        t64 = t.to(tl.int64)
        alpha_t = tl.load(ALPHA + t64 * stride_at + pid_h * stride_ah).to(tl.float32)
        for i in tl.static_range(N):
            beta_ti = tl.load(BETA + (t64 * N + i) * stride_bt + pid_h * stride_bh).to(
                tl.float32
            )
            k_i = tl.load(
                K + t64 * stride_kt + i * stride_ki + pid_h * stride_kh + rows_k
            ).to(tl.float32)
            k_i = k_i * tl.rsqrt(tl.sum(k_i * k_i) + 1e-6)
            k_i = k_i.to(tl.bfloat16).to(tl.float32)
            if i == 0:
                S = S * alpha_t
            pred = tl.sum(S * k_i[None, :], axis=1)
            v_i = tl.load(
                V + t64 * stride_vt + i * stride_vi + pid_h * stride_vh + cols_v,
                mask=vmask,
                other=0.0,
            ).to(tl.float32)
            vn = (v_i - pred) * beta_ti
            S = S + vn[:, None] * k_i[None, :]
        q = tl.load(Q + t64 * stride_qt + pid_h * stride_qh + rows_k).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q) + 1e-6)
        q = q.to(tl.bfloat16).to(tl.float32)
        o = tl.sum(S * q[None, :], axis=1) * SCALE
        tl.store(
            OUT + t64 * stride_ot + pid_h * stride_oh + cols_v,
            o.to(OUT.dtype.element_ty),
            mask=vmask,
        )

    tl.store(s_ptrs, S, mask=vmask[:, None] & valid)


def gdp_prefill_fused(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    bv: int = 16,
    num_warps: int = 4,
) -> torch.Tensor:
    """Variable-length prefill. Shapes: query ``[T, H, K]``, key ``[T, n, H, K]``,
    value ``[T, n, H, V]``, alpha ``[T, H]`` linear decay, beta ``[T * n, H]``
    post-sigmoid gate, state ``[rows, H, V, K]`` FP32 updated in place;
    ``cu_seqlens`` is ``[B + 1]`` on GPU (int32/int64)."""
    num_tokens, n, num_heads, head_k = key.shape
    head_v = value.shape[-1]
    out = torch.empty(
        (num_tokens, num_heads, head_v), dtype=query.dtype, device=query.device
    )
    batch = cu_seqlens.shape[0] - 1
    if batch <= 0 or num_tokens == 0:
        return out
    if cu_seqlens.device != query.device:
        cu_seqlens = cu_seqlens.to(query.device)
    cu_seqlens = cu_seqlens.to(torch.int32).contiguous()
    alpha = alpha.contiguous()
    beta = beta.contiguous()
    cache_indices = cache_indices.to(torch.int32).contiguous()
    _gdp_prefill_fused_kernel[(triton.cdiv(head_v, bv), num_heads, batch)](
        query,
        key,
        value,
        alpha,
        beta,
        ssm_states,
        out,
        cache_indices,
        cu_seqlens,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        alpha.stride(0),
        alpha.stride(1),
        beta.stride(0),
        beta.stride(1),
        ssm_states.stride(0),
        out.stride(0),
        out.stride(1),
        N=n,
        K_DIM=head_k,
        V_DIM=head_v,
        BV=bv,
        SCALE=head_k**-0.5,
        num_warps=num_warps,
    )
    return out
