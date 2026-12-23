# SPDX-License-Identifier: Apache-2.0
"""Ascend GDP recurrence, specialized for packed prefill, decode and chain verify."""

import torch
import triton
import triton.language as tl


@triton.jit
def _softplus(x):
    z = tl.exp(-tl.abs(x))
    # On Ascend, even log1p can lose small tails amplified by exp(A_log).
    # Below 1/32 the fourth-order series has absolute error at most z**5 / 5.
    tail = z * (1.0 + z * (-0.5 + z * (1.0 / 3.0 - 0.25 * z)))
    return tl.maximum(x, 0.0) + tl.where(z < 0.03125, tail, tl.log(1.0 + z))


@triton.jit
def _normalize(x):
    return x * tl.rsqrt(tl.sum(x * x, axis=0) + 1e-6)


@triton.jit
def _gdp_kernel(
    Q,
    Key,
    Value,
    A,
    B,
    A_log,
    Bias,
    State,
    Slots,
    Cu,
    Scratch,
    Rows,
    Out,
    sqt,
    sqh,
    sqk,
    skt,
    skn,
    skh,
    skk,
    svt,
    svn,
    svh,
    svv,
    sat,
    sah,
    sbt,
    sbn,
    sbh,
    state_stride,
    row_stride,
    step_stride,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    seq = tl.program_id(0)
    h = tl.program_id(1)
    v = tl.program_id(2) * BV + tl.arange(0, BV)
    v_mask = v < V
    if Cu is not None:
        bos = tl.load(Cu + seq)
        eos = tl.load(Cu + seq + 1)
    else:
        bos = seq * T
        eos = bos + T

    out = Out + h * V + v
    slot = tl.load(Slots + seq).to(tl.int64)
    if slot < 0:
        for t in range(bos, eos):
            tl.store(out + t * H * V, 0.0, mask=v_mask)
        return

    k = tl.arange(0, BK)
    k_mask = k < K
    offsets = (h * V + v[:, None]) * K + k[None, :]
    mask = v_mask[:, None] & k_mask[None, :]
    live = State + slot * state_stride + offsets
    s = tl.load(live, mask=mask, other=0.0).to(tl.float32)
    if Scratch is not None:
        row = tl.load(Rows + seq).to(tl.int64)
        draft = Scratch + row * row_stride + offsets
    if Cu is None:
        decay = -tl.exp(tl.load(A_log + h).to(tl.float32))
        bias = tl.load(Bias + h).to(tl.float32)

    for t in range(bos, eos):
        alpha = tl.load(A + t * sat + h * sah).to(tl.float32)
        if Cu is None:
            x = alpha + bias
            softplus = _softplus(x)
            alpha = tl.exp(decay * softplus)
        s = s * alpha
        for j in range(N):
            beta = tl.load(B + t * sbt + j * sbn + h * sbh).to(tl.float32)
            if Cu is None:
                beta = tl.sigmoid(beta)
            kp = Key + t * skt + j * skn + h * skh
            vp = Value + t * svt + j * svn + h * svh
            key = _normalize(tl.load(kp + k * skk, k_mask, 0.0).to(tl.float32))
            value = tl.load(vp + v * svv, v_mask, 0.0).to(tl.float32)
            u = tl.sum(s * key[None, :], axis=1)
            s = s + (beta * (value - u))[:, None] * key[None, :]

        q = tl.load(Q + t * sqt + h * sqh + k * sqk, k_mask, 0.0).to(tl.float32)
        q = _normalize(q) * (K**-0.5)
        tl.store(out + t * H * V, tl.sum(s * q[None, :], axis=1), mask=v_mask)
        if Scratch is not None:
            tl.store(draft + (t - bos) * step_stride, s, mask=mask)
    if Scratch is None:
        tl.store(live, s, mask=mask)


def _launch(query, key, value, a, b, pool, slots, *, layer=None, cu=None, verify=None):
    scratch, rows, steps = verify if verify is not None else (None, None, 1)
    tokens, n, heads, k = key.shape
    v = value.shape[-1]
    seqs = cu.numel() - 1 if cu is not None else tokens // steps
    out = query.new_empty((tokens, heads, v))
    # Both the projected b slice and precomputed beta are Householder-major.
    b = b.view(tokens, n, heads)
    bk = triton.next_power_of_2(k)
    # Keep each FP32 state tile within 32 KiB of unified buffer.
    bv = min(32 if bk >= 128 else 64, 8192 // bk)
    _gdp_kernel[(seqs, heads, triton.cdiv(v, bv))](
        query,
        key,
        value,
        a,
        b,
        layer.A_log if layer is not None else None,
        layer.dt_bias if layer is not None else None,
        pool,
        slots,
        cu,
        scratch,
        rows,
        out,
        *query.stride(),
        *key.stride(),
        *value.stride(),
        *a.stride(),
        *b.stride(),
        pool.stride(0),
        scratch.stride(0) if scratch is not None else 0,
        scratch.stride(1) if scratch is not None else 0,
        n,
        heads,
        k,
        v,
        steps,
        bk,
        bv,
    )
    return out


def gdp_decode_npu(
    *, layer, query, key, value, a, b, ssm_states, cache_indices
) -> torch.Tensor:
    return _launch(query, key, value, a, b, ssm_states, cache_indices, layer=layer)


def gdp_verify_npu(
    *,
    layer,
    query,
    key,
    value,
    a,
    b,
    ssm_states,
    cache_indices,
    scratch,
    scratch_rows,
    num_draft_tokens,
) -> torch.Tensor:
    return _launch(
        query,
        key,
        value,
        a,
        b,
        ssm_states,
        cache_indices,
        layer=layer,
        verify=(scratch, scratch_rows, num_draft_tokens),
    )


def gdp_prefill_npu(
    *, query, key, value, alpha, beta, ssm_states, cache_indices, query_start_loc
) -> torch.Tensor:
    return _launch(
        query, key, value, alpha, beta, ssm_states, cache_indices, cu=query_start_loc
    )
