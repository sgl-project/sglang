# Copyright 2026 SGLang Team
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
"""Fused Triton kernels for Gated DeltaProduct (GDP) decode, verify, and prefill.

Provides a portable Triton backend for GPUs without FlashInfer Cake/cuDNN GDP
kernels (SM80, SM89, SM120, and ROCm). Keeps each V-major ``[BV, BK]`` state
tile in FP32 registers across all ``num_householder`` updates per token, reads
strided conv-split views directly without copies, and skips negative padding
slots while zeroing their outputs.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _softplus(x):
    return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))


@triton.jit
def _l2norm(x):
    return x * tl.rsqrt(tl.sum(x * x) + 1e-6)


@triton.jit
def _gdp_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    ssm_states_ptr,
    cache_indices_ptr,
    out_ptr,
    scale,
    q_s0,
    q_s1,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    k_s3,
    v_s0,
    v_s1,
    v_s2,
    v_s3,
    a_s0,
    a_s1,
    b_s0,
    b_s1,
    b_s2,
    s_s0,
    s_s1,
    s_s2,
    s_s3,
    o_s0,
    o_s1,
    o_s2,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
):
    i_b = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_v = tl.program_id(2).to(tl.int64)

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    slot = tl.load(cache_indices_ptr + i_b).to(tl.int64)
    out_base = out_ptr + i_b * o_s0 + i_h * o_s1 + o_v * o_s2
    if slot < 0:
        tl.store(
            out_base,
            tl.zeros([BV], dtype=out_ptr.dtype.element_ty),
            mask=m_v,
        )
        return

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_s = m_v[:, None] & m_k[None, :]

    state_ptrs = (
        ssm_states_ptr
        + slot * s_s0
        + i_h * s_s1
        + o_v[:, None] * s_s2
        + o_k[None, :] * s_s3
    )
    b_s = tl.load(state_ptrs, mask=m_s, other=0.0).to(tl.float32)

    a_val = tl.load(a_ptr + i_b * a_s0 + i_h * a_s1).to(tl.float32)
    A_val = tl.load(A_log_ptr + i_h).to(tl.float32)
    dt_val = tl.load(dt_bias_ptr + i_h).to(tl.float32)
    b_s *= tl.exp(-tl.exp(A_val) * _softplus(a_val + dt_val))

    for j in tl.static_range(NUM_HOUSEHOLDER):
        b_k = tl.load(
            k_ptr + i_b * k_s0 + j * k_s1 + i_h * k_s2 + o_k * k_s3,
            mask=m_k,
            other=0.0,
        ).to(tl.float32)
        b_k = _l2norm(b_k)
        b_v = tl.load(
            v_ptr + i_b * v_s0 + j * v_s1 + i_h * v_s2 + o_v * v_s3,
            mask=m_v,
            other=0.0,
        ).to(tl.float32)
        b_beta = tl.sigmoid(
            tl.load(b_ptr + i_b * b_s0 + j * b_s1 + i_h * b_s2).to(tl.float32)
        )
        delta = b_beta * (b_v - tl.sum(b_s * b_k[None, :], axis=1))
        b_s += delta[:, None] * b_k[None, :]

    b_q = tl.load(
        q_ptr + i_b * q_s0 + i_h * q_s1 + o_k * q_s2,
        mask=m_k,
        other=0.0,
    ).to(tl.float32)
    b_q = _l2norm(b_q) * scale
    b_o = tl.sum(b_s * b_q[None, :], axis=1)

    tl.store(out_base, b_o.to(out_ptr.dtype.element_ty), mask=m_v)
    tl.store(state_ptrs, b_s.to(ssm_states_ptr.dtype.element_ty), mask=m_s)


@triton.jit(do_not_specialize=["num_draft_tokens"])
def _gdp_verify_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    ssm_states_ptr,
    cache_indices_ptr,
    scratch_ptr,
    scratch_rows_ptr,
    out_ptr,
    num_draft_tokens,
    scale,
    q_s0,
    q_s1,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    k_s3,
    v_s0,
    v_s1,
    v_s2,
    v_s3,
    a_s0,
    a_s1,
    b_s0,
    b_s1,
    b_s2,
    s_s0,
    s_s1,
    s_s2,
    s_s3,
    sc_s0,
    sc_s1,
    sc_s2,
    sc_s3,
    sc_s4,
    o_s0,
    o_s1,
    o_s2,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
):
    i_b = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_v = tl.program_id(2).to(tl.int64)

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    slot = tl.load(cache_indices_ptr + i_b).to(tl.int64)
    tok_base = i_b * num_draft_tokens
    if slot < 0:
        zeros = tl.zeros([BV], dtype=out_ptr.dtype.element_ty)
        for t in tl.range(0, num_draft_tokens):
            tok = tok_base + t
            tl.store(
                out_ptr + tok * o_s0 + i_h * o_s1 + o_v * o_s2,
                zeros,
                mask=m_v,
            )
        return

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_s = m_v[:, None] & m_k[None, :]

    state_ptrs = (
        ssm_states_ptr
        + slot * s_s0
        + i_h * s_s1
        + o_v[:, None] * s_s2
        + o_k[None, :] * s_s3
    )
    b_s = tl.load(state_ptrs, mask=m_s, other=0.0).to(tl.float32)

    scratch_row = tl.load(scratch_rows_ptr + i_b).to(tl.int64)
    scratch_base = (
        scratch_ptr
        + scratch_row * sc_s0
        + i_h * sc_s2
        + o_v[:, None] * sc_s3
        + o_k[None, :] * sc_s4
    )
    neg_exp_A = -tl.exp(tl.load(A_log_ptr + i_h).to(tl.float32))
    dt_val = tl.load(dt_bias_ptr + i_h).to(tl.float32)

    for t in tl.range(0, num_draft_tokens):
        tok = tok_base + t
        a_val = tl.load(a_ptr + tok * a_s0 + i_h * a_s1).to(tl.float32)
        b_s *= tl.exp(neg_exp_A * _softplus(a_val + dt_val))

        for j in tl.static_range(NUM_HOUSEHOLDER):
            b_k = tl.load(
                k_ptr + tok * k_s0 + j * k_s1 + i_h * k_s2 + o_k * k_s3,
                mask=m_k,
                other=0.0,
            ).to(tl.float32)
            b_k = _l2norm(b_k)
            b_v = tl.load(
                v_ptr + tok * v_s0 + j * v_s1 + i_h * v_s2 + o_v * v_s3,
                mask=m_v,
                other=0.0,
            ).to(tl.float32)
            b_beta = tl.sigmoid(
                tl.load(b_ptr + tok * b_s0 + j * b_s1 + i_h * b_s2).to(tl.float32)
            )
            delta = b_beta * (b_v - tl.sum(b_s * b_k[None, :], axis=1))
            b_s += delta[:, None] * b_k[None, :]

        b_q = tl.load(
            q_ptr + tok * q_s0 + i_h * q_s1 + o_k * q_s2,
            mask=m_k,
            other=0.0,
        ).to(tl.float32)
        b_q = _l2norm(b_q) * scale
        b_o = tl.sum(b_s * b_q[None, :], axis=1)

        tl.store(
            out_ptr + tok * o_s0 + i_h * o_s1 + o_v * o_s2,
            b_o.to(out_ptr.dtype.element_ty),
            mask=m_v,
        )
        tl.store(
            scratch_base + t * sc_s1,
            b_s.to(scratch_ptr.dtype.element_ty),
            mask=m_s,
        )


@triton.jit
def _gdp_prefill_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    alpha_ptr,
    beta_ptr,
    ssm_states_ptr,
    cache_indices_ptr,
    cu_seqlens_ptr,
    out_ptr,
    scale,
    q_s0,
    q_s1,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    k_s3,
    v_s0,
    v_s1,
    v_s2,
    v_s3,
    al_s0,
    al_s1,
    be_s0,
    be_s1,
    be_s2,
    s_s0,
    s_s1,
    s_s2,
    s_s3,
    o_s0,
    o_s1,
    o_s2,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
):
    i_b = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_v = tl.program_id(2).to(tl.int64)

    bos = tl.load(cu_seqlens_ptr + i_b).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_b + 1).to(tl.int64)
    if eos <= bos:
        return

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    slot = tl.load(cache_indices_ptr + i_b).to(tl.int64)
    if slot < 0:
        zeros = tl.zeros([BV], dtype=out_ptr.dtype.element_ty)
        for tok in tl.range(bos, eos):
            tl.store(
                out_ptr + tok * o_s0 + i_h * o_s1 + o_v * o_s2,
                zeros,
                mask=m_v,
            )
        return

    o_k = tl.arange(0, BK)
    m_k = o_k < K
    m_s = m_v[:, None] & m_k[None, :]

    state_ptrs = (
        ssm_states_ptr
        + slot * s_s0
        + i_h * s_s1
        + o_v[:, None] * s_s2
        + o_k[None, :] * s_s3
    )
    b_s = tl.load(state_ptrs, mask=m_s, other=0.0).to(tl.float32)

    for tok in tl.range(bos, eos):
        alpha_val = tl.load(alpha_ptr + tok * al_s0 + i_h * al_s1).to(tl.float32)
        b_s *= alpha_val

        for j in tl.static_range(NUM_HOUSEHOLDER):
            b_k = tl.load(
                k_ptr + tok * k_s0 + j * k_s1 + i_h * k_s2 + o_k * k_s3,
                mask=m_k,
                other=0.0,
            ).to(tl.float32)
            b_k = _l2norm(b_k)
            b_v = tl.load(
                v_ptr + tok * v_s0 + j * v_s1 + i_h * v_s2 + o_v * v_s3,
                mask=m_v,
                other=0.0,
            ).to(tl.float32)
            b_beta = tl.load(beta_ptr + tok * be_s0 + j * be_s1 + i_h * be_s2).to(
                tl.float32
            )
            delta = b_beta * (b_v - tl.sum(b_s * b_k[None, :], axis=1))
            b_s += delta[:, None] * b_k[None, :]

        b_q = tl.load(
            q_ptr + tok * q_s0 + i_h * q_s1 + o_k * q_s2,
            mask=m_k,
            other=0.0,
        ).to(tl.float32)
        b_q = _l2norm(b_q) * scale
        b_o = tl.sum(b_s * b_q[None, :], axis=1)

        tl.store(
            out_ptr + tok * o_s0 + i_h * o_s1 + o_v * o_s2,
            b_o.to(out_ptr.dtype.element_ty),
            mask=m_v,
        )

    tl.store(state_ptrs, b_s.to(ssm_states_ptr.dtype.element_ty), mask=m_s)


def gdp_decode_triton(
    *,
    layer: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> torch.Tensor:
    """Fused single-token Triton GDP decode; skips negative slots and zeroes their outputs."""
    batch, num_householder, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    out = query.new_empty(batch, num_heads, head_v_dim)
    if batch == 0:
        return out

    b_3d = b.reshape(batch, num_householder, num_heads)
    a_2d = a.reshape(batch, num_heads)
    cache_indices = cache_indices.contiguous()
    A_log = layer.A_log.contiguous()
    dt_bias = layer.dt_bias.contiguous()
    BK = triton.next_power_of_2(head_k_dim)
    BV = min(8, triton.next_power_of_2(head_v_dim))
    grid = (batch, num_heads, triton.cdiv(head_v_dim, BV))
    _gdp_decode_kernel[grid](
        query,
        key,
        value,
        a_2d,
        b_3d,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        out,
        head_k_dim**-0.5,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        value.stride(3),
        a_2d.stride(0),
        a_2d.stride(1),
        b_3d.stride(0),
        b_3d.stride(1),
        b_3d.stride(2),
        ssm_states.stride(0),
        ssm_states.stride(1),
        ssm_states.stride(2),
        ssm_states.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        K=head_k_dim,
        V=head_v_dim,
        BK=BK,
        BV=BV,
        NUM_HOUSEHOLDER=num_householder,
        num_warps=1,
        num_stages=3,
    )
    return out


def gdp_verify_triton(
    *,
    layer: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scratch: torch.Tensor,
    scratch_rows: torch.Tensor,
    num_draft_tokens: int,
) -> torch.Tensor:
    """Fused Triton target verify of ``T`` chained draft tokens per row.

    Reads the live state from ``ssm_states`` without mutating it and writes
    each post-token state directly to ``scratch[scratch_rows[b], t]``.
    """
    num_tokens, num_householder, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    out = query.new_empty(num_tokens, num_heads, head_v_dim)
    if num_tokens == 0 or num_draft_tokens == 0:
        return out

    batch = num_tokens // num_draft_tokens
    b_3d = b.reshape(num_tokens, num_householder, num_heads)
    a_2d = a.reshape(num_tokens, num_heads)
    cache_indices = cache_indices.contiguous()
    scratch_rows = scratch_rows.contiguous()
    A_log = layer.A_log.contiguous()
    dt_bias = layer.dt_bias.contiguous()
    BK = triton.next_power_of_2(head_k_dim)
    BV = min(8, triton.next_power_of_2(head_v_dim))
    grid = (batch, num_heads, triton.cdiv(head_v_dim, BV))
    _gdp_verify_kernel[grid](
        query,
        key,
        value,
        a_2d,
        b_3d,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        scratch,
        scratch_rows,
        out,
        num_draft_tokens,
        head_k_dim**-0.5,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        value.stride(3),
        a_2d.stride(0),
        a_2d.stride(1),
        b_3d.stride(0),
        b_3d.stride(1),
        b_3d.stride(2),
        ssm_states.stride(0),
        ssm_states.stride(1),
        ssm_states.stride(2),
        ssm_states.stride(3),
        scratch.stride(0),
        scratch.stride(1),
        scratch.stride(2),
        scratch.stride(3),
        scratch.stride(4),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        K=head_k_dim,
        V=head_v_dim,
        BK=BK,
        BV=BV,
        NUM_HOUSEHOLDER=num_householder,
        num_warps=1,
        num_stages=3,
    )
    return out


def gdp_prefill_triton(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> torch.Tensor:
    """Fused variable-length Triton GDP prefill; reads and writes pool slots in place."""
    num_tokens, num_householder, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    out = query.new_empty(num_tokens, num_heads, head_v_dim)
    batch = query_start_loc.shape[0] - 1
    if num_tokens == 0 or batch <= 0:
        return out

    beta_3d = beta.reshape(num_tokens, num_householder, num_heads)
    cache_indices = cache_indices.contiguous()
    query_start_loc = query_start_loc.contiguous()
    BK = triton.next_power_of_2(head_k_dim)
    BV = min(8, triton.next_power_of_2(head_v_dim))
    grid = (batch, num_heads, triton.cdiv(head_v_dim, BV))
    _gdp_prefill_kernel[grid](
        query,
        key,
        value,
        alpha,
        beta_3d,
        ssm_states,
        cache_indices,
        query_start_loc,
        out,
        head_k_dim**-0.5,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        value.stride(3),
        alpha.stride(0),
        alpha.stride(1),
        beta_3d.stride(0),
        beta_3d.stride(1),
        beta_3d.stride(2),
        ssm_states.stride(0),
        ssm_states.stride(1),
        ssm_states.stride(2),
        ssm_states.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        K=head_k_dim,
        V=head_v_dim,
        BK=BK,
        BV=BV,
        NUM_HOUSEHOLDER=num_householder,
        num_warps=1,
        num_stages=3,
    )
    return out
