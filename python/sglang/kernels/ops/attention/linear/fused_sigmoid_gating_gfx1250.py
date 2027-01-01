"""Recurrent GDN verify with per-token state snapshots for gfx1250, in Gluon:
``fused_sigmoid_gating_delta_rule_update`` of a speculative target verify.

One wave a [BV, K] tile of the state. The inputs of the whole window are loaded together
with the state, so a wave waits for memory once; the Triton kernel loads a token's inputs
after the token before it. Same recurrence in fp32, the sums over K in another order.

Covers full windows of four tokens in a linear chain, bf16 inputs, states and snapshots,
and heads of 128 x 128.
"""

from typing import Optional

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl

WINDOW = 4
HEAD_DIM = 128
SOFTPLUS_THRESHOLD = 20.0


def supports(
    *,
    q: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    states: Optional[torch.Tensor],
    snapshots: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor],
    softplus_beta: float,
    softplus_threshold: float,
) -> bool:
    return (
        states is not None
        and snapshots is not None
        and cu_seqlens is not None
        # As many tokens as the windows can hold: the others belong to graph padding.
        and q.shape[:2] == (1, (len(cu_seqlens) - 1) * WINDOW)
        and v.shape[2] % q.shape[2] == 0
        and a.ndim == 2
        and states.shape[-2:] == (HEAD_DIM, HEAD_DIM)
        and q.dtype == states.dtype == snapshots.dtype == torch.bfloat16
        and softplus_beta == 1.0
        and softplus_threshold == SOFTPLUS_THRESHOLD
    )


@gluon.jit
def _load_window(p, stride: ttgl.constexpr):
    return (
        ttgl.load(p),
        ttgl.load(p + stride),
        ttgl.load(p + 2 * stride),
        ttgl.load(p + 3 * stride),
    )


@gluon.jit
def _rnorm(x):
    return 1.0 / ttgl.sqrt(ttgl.sum(x * x, axis=0) + 1e-6)


@gluon.jit
def _snapshot_verify_kernel(
    A_log,
    dt_bias,
    q,
    k,
    v,
    a,
    b,
    o,
    states,
    state_indices,
    snapshots,
    snapshot_indices,
    cu_seqlens,
    scale,
    stride_q: ttgl.constexpr,
    stride_k: ttgl.constexpr,
    stride_v: ttgl.constexpr,
    stride_a: ttgl.constexpr,
    stride_b: ttgl.constexpr,
    stride_state: ttgl.constexpr,
    stride_snapshot: ttgl.constexpr,
    HV: ttgl.constexpr,
    R: ttgl.constexpr,
    N: ttgl.constexpr,
    BV: ttgl.constexpr,
    S: ttgl.constexpr,
    THRESHOLD: ttgl.constexpr,
):
    f32: ttgl.constexpr = ttgl.float32
    # A row of K over sixteen threads, eight columns each.
    TILE: ttgl.constexpr = ttgl.BlockedLayout(
        [BV // 2, N // 16], [2, 16], [1, 1], [1, 0]
    )
    ROWS: ttgl.constexpr = ttgl.SliceLayout(1, TILE)
    i_v = ttgl.program_id(0)
    i_n = ttgl.program_id(1)
    i_hv = ttgl.program_id(2)
    i_h = i_hv // R
    o_v = i_v * BV + ttgl.arange(0, BV, layout=ROWS)
    o_k = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, TILE))
    p_o = o + (i_n * S * HV + i_hv) * N + o_v
    bos = ttgl.load(cu_seqlens + i_n).to(ttgl.int64)
    n_tokens = ttgl.load(cu_seqlens + i_n + 1).to(ttgl.int64) - bos
    if n_tokens < S:
        # Graph padding: rows without tokens come last and own the tokens at the end.
        for t in ttgl.static_range(S):
            ttgl.store(p_o + t * (HV * N), ttgl.zeros([BV], o.dtype.element_ty, ROWS))
        return
    slot = ttgl.load(state_indices + i_n).to(ttgl.int64)
    snapshot = ttgl.load(snapshot_indices + i_n).to(ttgl.int64)
    qs = _load_window(q + bos * stride_q + i_h * N + o_k, stride_q)
    ks = _load_window(k + bos * stride_k + i_h * N + o_k, stride_k)
    vs = _load_window(v + bos * stride_v + i_hv * N + o_v, stride_v)
    gs = _load_window(a + bos * stride_a + i_hv, stride_a)
    bs = _load_window(b + bos * stride_b + i_hv, stride_b)
    neg_A = -ttgl.exp(ttgl.load(A_log + i_hv).to(f32))
    bias = ttgl.load(dt_bias + i_hv).to(f32)
    tile = i_hv * N * N + o_v[:, None] * N + o_k[None, :]
    h = ttgl.zeros([BV, N], f32, TILE)
    if slot >= 0:
        h = ttgl.load(states + slot * stride_state + tile).to(f32)

    p_snapshot = snapshots + snapshot * stride_snapshot + tile
    for t in ttgl.static_range(S):
        b_q = qs[t].to(f32)
        b_k = ks[t].to(f32)
        x = gs[t].to(f32) + bias
        softplus = ttgl.where(x <= THRESHOLD, ttgl.log(1.0 + ttgl.exp(x)), x)
        beta = 1.0 / (1.0 + ttgl.exp(-bs[t].to(f32)))
        b_q *= _rnorm(b_q) * scale
        b_k *= _rnorm(b_k)
        h *= ttgl.exp(neg_A * softplus)
        d = (vs[t].to(f32) - ttgl.sum(h * b_k[None, :], axis=1)) * beta
        h += d[:, None] * b_k[None, :]
        out = ttgl.sum(h * b_q[None, :], axis=1)
        ttgl.store(p_o + t * (HV * N), out.to(o.dtype.element_ty))
        if snapshot >= 0:
            ttgl.store(p_snapshot + t * (HV * N * N), h.to(snapshots.dtype.element_ty))


def launch(
    *,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    states: torch.Tensor,
    state_indices: torch.Tensor,
    snapshots: torch.Tensor,
    snapshot_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> None:
    rows, value_heads = len(cu_seqlens) - 1, v.shape[2]
    # Smaller tiles while they still find idle SIMDs.
    block_v = 16 if rows <= 12 else 32
    _snapshot_verify_kernel[(HEAD_DIM // block_v, rows, value_heads)](
        A_log,
        dt_bias,
        q,
        k,
        v,
        a,
        b,
        out,
        states,
        state_indices,
        snapshots,
        snapshot_indices,
        cu_seqlens,
        scale,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        a.stride(0),
        b.stride(0),
        states.stride(0),
        snapshots.stride(0),
        HV=value_heads,
        R=value_heads // k.shape[2],
        N=HEAD_DIM,
        BV=block_v,
        S=WINDOW,
        THRESHOLD=SOFTPLUS_THRESHOLD,
        num_warps=1,
    )
