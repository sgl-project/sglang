# SPDX-License-Identifier: Apache-2.0
"""Small-batch BF16 routed MoE Triton kernels (M = 1..16).

Eliminates 16-row moe_align_block_size padding and fuses gate/up + SiLU-and-mul
into one launch.

- M == 1 runs direct per-route SIMT GEMVs without route sorting (all top-k
  routes belong to one token and write to disjoint slots).
- M == 2..16 deduplicates active experts in a single-CTA register sort
  (<= 256 routes, zero host sync) and runs tensor-core grouped GEMMs over exact
  active experts so shared experts across tokens read weights only once.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl

SMALL_BATCH_BF16_MOE_MAX_TOKENS = 16
SMALL_BATCH_BF16_MOE_MAX_ROUTES = 256
_MAX_EXPERTS = (1 << 22) - 1
_MIN_HIDDEN_SIZE = 512
_MIN_INTERMEDIATE_SIZE = 128
_DEDUP_SENTINEL = tl.constexpr(0x7FFFFF)


@triton.jit
def _dedup_routes_kernel(
    topk_ids_ptr,
    group_expert_ptr,
    group_start_ptr,
    group_end_ptr,
    sorted_routes_ptr,
    num_groups_ptr,
    num_experts,
    N_ROUTES: tl.constexpr,
    PAD_ROUTES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    offs = tl.arange(0, PAD_ROUTES)
    valid = offs < N_ROUTES
    eid = tl.load(topk_ids_ptr + offs, mask=valid, other=-1).to(tl.int32)
    is_valid_e = valid & (eid >= 0) & (eid < num_experts)

    key_e = tl.where(is_valid_e, eid, _DEDUP_SENTINEL)
    packed = (key_e << 8) | offs
    sorted_packed = tl.sort(packed)
    sorted_e = sorted_packed >> 8
    sorted_r = sorted_packed & 0xFF
    tl.store(sorted_routes_ptr + offs, sorted_r, mask=valid)

    prev_e = tl.gather(sorted_e, tl.maximum(offs - 1, 0), axis=0)
    next_e = tl.gather(sorted_e, tl.minimum(offs + 1, PAD_ROUTES - 1), axis=0)
    is_valid_s = sorted_e < _DEDUP_SENTINEL
    is_start = is_valid_s & ((offs == 0) | (sorted_e != prev_e))
    is_end = is_valid_s & ((offs == PAD_ROUTES - 1) | (sorted_e != next_e))

    gid = tl.maximum(tl.cumsum(is_start.to(tl.int32), axis=0) - 1, 0)
    egid = tl.maximum(tl.cumsum(is_end.to(tl.int32), axis=0) - 1, 0)
    tl.store(group_expert_ptr + gid, sorted_e, mask=is_start)
    tl.store(group_start_ptr + gid, offs, mask=is_start)
    tl.store(group_end_ptr + egid, offs + 1, mask=is_end)
    tl.store(num_groups_ptr, tl.sum(is_start.to(tl.int32), axis=0))

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _m1_gate_up_silu_gemv_kernel(
    x_ptr,
    w13_ptr,
    topk_ids_ptr,
    act_ptr,
    num_experts,
    H: tl.constexpr,
    I: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    route = tl.program_id(0)
    n_blk = tl.program_id(1)
    expert = tl.load(topk_ids_ptr + route).to(tl.int64)
    if (expert < 0) | (expert >= num_experts):
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n < I

    w_base = w13_ptr + expert * (2 * I * H)
    wg_ptrs = w_base + offs_n[:, None] * H + offs_k[None, :]
    wu_ptrs = w_base + (offs_n[:, None] + I) * H + offs_k[None, :]

    acc_g = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for k in range(0, H, BLOCK_K):
        k_mask = (k + offs_k) < H
        xv = tl.load(
            x_ptr + k + offs_k,
            mask=k_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        wg = tl.load(
            wg_ptrs,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        wu = tl.load(
            wu_ptrs,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc_g += wg * xv[None, :]
        acc_u += wu * xv[None, :]
        wg_ptrs += BLOCK_K
        wu_ptrs += BLOCK_K

    g = tl.sum(acc_g, axis=1).to(tl.bfloat16).to(tl.float32)
    u = tl.sum(acc_u, axis=1).to(tl.bfloat16).to(tl.float32)
    out = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    tl.store(act_ptr + route * I + offs_n, out, mask=n_mask)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _m1_down_gemv_kernel(
    act_ptr,
    w2_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    c3_ptr,
    num_experts,
    H: tl.constexpr,
    I: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    route = tl.program_id(0)
    n_blk = tl.program_id(1)
    expert = tl.load(topk_ids_ptr + route).to(tl.int64)
    if (expert < 0) | (expert >= num_experts):
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    weight = tl.load(topk_weights_ptr + route).to(tl.float32)
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n < H

    w_ptrs = w2_ptr + expert * (H * I) + offs_n[:, None] * I + offs_k[None, :]
    a_row = act_ptr + route * I

    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for k in range(0, I, BLOCK_K):
        k_mask = (k + offs_k) < I
        av = tl.load(
            a_row + k + offs_k,
            mask=k_mask,
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        wv = tl.load(
            w_ptrs,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc += wv * av[None, :]
        w_ptrs += BLOCK_K

    out = (tl.sum(acc, axis=1) * weight).to(tl.bfloat16)
    tl.store(c3_ptr + route * H + offs_n, out, mask=n_mask)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _grouped_gate_up_silu_kernel(
    x_ptr,
    w13_ptr,
    group_expert_ptr,
    group_start_ptr,
    group_end_ptr,
    sorted_routes_ptr,
    num_groups_ptr,
    act_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    TOPK: tl.constexpr,
    MP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    n_blk = tl.program_id(0)
    g = tl.program_id(1)
    if g >= tl.load(num_groups_ptr):
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    expert = tl.load(group_expert_ptr + g).to(tl.int64)
    start = tl.load(group_start_ptr + g)
    end = tl.load(group_end_ptr + g)
    glen = end - start

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n < I
    w_base = w13_ptr + expert * (2 * I * H)

    for m0 in range(0, glen, MP):
        offs_m = m0 + tl.arange(0, MP)
        m_mask = offs_m < glen
        routes = tl.load(sorted_routes_ptr + start + offs_m, mask=m_mask, other=0)
        tokens = routes // TOPK

        wg_ptrs = w_base + offs_n[None, :] * H + offs_k[:, None]
        wu_ptrs = w_base + (offs_n[None, :] + I) * H + offs_k[:, None]
        x_ptrs = x_ptr + tokens[:, None].to(tl.int64) * H + offs_k[None, :]

        acc_g = tl.zeros((MP, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((MP, BLOCK_N), dtype=tl.float32)
        for k in range(0, H, BLOCK_K):
            k_mask = (k + offs_k) < H
            xv = tl.load(
                x_ptrs,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            wg = tl.load(
                wg_ptrs,
                mask=n_mask[None, :] & k_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            wu = tl.load(
                wu_ptrs,
                mask=n_mask[None, :] & k_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc_g = tl.dot(xv, wg, acc=acc_g)
            acc_u = tl.dot(xv, wu, acc=acc_u)
            x_ptrs += BLOCK_K
            wg_ptrs += BLOCK_K
            wu_ptrs += BLOCK_K

        gb = acc_g.to(tl.bfloat16).to(tl.float32)
        ub = acc_u.to(tl.bfloat16).to(tl.float32)
        out = (gb * tl.sigmoid(gb) * ub).to(tl.bfloat16)
        tl.store(
            act_ptr + routes[:, None].to(tl.int64) * I + offs_n[None, :],
            out,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _grouped_down_kernel(
    act_ptr,
    w2_ptr,
    topk_weights_ptr,
    group_expert_ptr,
    group_start_ptr,
    group_end_ptr,
    sorted_routes_ptr,
    num_groups_ptr,
    c3_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    MP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    n_blk = tl.program_id(0)
    g = tl.program_id(1)
    if g >= tl.load(num_groups_ptr):
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    expert = tl.load(group_expert_ptr + g).to(tl.int64)
    start = tl.load(group_start_ptr + g)
    end = tl.load(group_end_ptr + g)
    glen = end - start

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n < H
    w_base = w2_ptr + expert * (H * I)

    for m0 in range(0, glen, MP):
        offs_m = m0 + tl.arange(0, MP)
        m_mask = offs_m < glen
        routes = tl.load(sorted_routes_ptr + start + offs_m, mask=m_mask, other=0)
        weights = tl.load(topk_weights_ptr + routes, mask=m_mask, other=0.0).to(
            tl.float32
        )

        w_ptrs = w_base + offs_n[None, :] * I + offs_k[:, None]
        a_ptrs = act_ptr + routes[:, None].to(tl.int64) * I + offs_k[None, :]

        acc = tl.zeros((MP, BLOCK_N), dtype=tl.float32)
        for k in range(0, I, BLOCK_K):
            k_mask = (k + offs_k) < I
            av = tl.load(
                a_ptrs,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
                eviction_policy="evict_last",
            )
            wv = tl.load(
                w_ptrs,
                mask=n_mask[None, :] & k_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            acc = tl.dot(av, wv, acc=acc)
            a_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

        out = (acc * weights[:, None]).to(tl.bfloat16)
        tl.store(
            c3_ptr + routes[:, None].to(tl.int64) * H + offs_n[None, :],
            out,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _masked_topk_sum_kernel(
    c3_ptr,
    topk_ids_ptr,
    out_ptr,
    num_experts,
    routed_scaling_factor,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    t = tl.program_id(0)
    h_blk = tl.program_id(1)
    offs_h = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs_h < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_c = c3_ptr + t * TOPK * H + offs_h
    base_id = topk_ids_ptr + t * TOPK
    for j in tl.static_range(0, TOPK):
        e = tl.load(base_id + j)
        if (e >= 0) & (e < num_experts):
            acc += tl.load(base_c + j * H, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        acc *= routed_scaling_factor
    tl.store(out_ptr + t * H + offs_h, acc.to(tl.bfloat16), mask=mask)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def can_use_small_batch_bf16_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    """Return whether small_batch_bf16_moe supports and targets these operands."""
    if not (
        hidden_states.is_cuda
        and not torch.compiler.is_compiling()
        and hidden_states.ndim == 2
        and w1.ndim == 3
        and w2.ndim == 3
        and topk_ids.ndim == 2
        and topk_weights.ndim == 2
    ):
        return False

    tokens, hidden_size = hidden_states.shape
    num_experts, w1_n, w1_k = w1.shape
    w2_e, w2_n, inter_size = w2.shape
    top_k = topk_ids.shape[1]

    return (
        0 < tokens <= SMALL_BATCH_BF16_MOE_MAX_TOKENS
        and top_k >= 2
        and tokens * top_k <= SMALL_BATCH_BF16_MOE_MAX_ROUTES
        and 0 < num_experts <= _MAX_EXPERTS
        and w2_e == num_experts
        and w1_k == hidden_size
        and w2_n == hidden_size
        and w1_n == 2 * inter_size
        and hidden_size >= _MIN_HIDDEN_SIZE
        and inter_size >= _MIN_INTERMEDIATE_SIZE
        and hidden_size % 16 == 0
        and inter_size % 16 == 0
        and hidden_states.device
        == w1.device
        == w2.device
        == topk_weights.device
        == topk_ids.device
        and hidden_states.dtype == w1.dtype == w2.dtype == torch.bfloat16
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_weights.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and topk_ids.shape == (tokens, top_k)
        and topk_weights.shape == (tokens, top_k)
        and hidden_states.is_contiguous()
        and w1.is_contiguous()
        and w2.is_contiguous()
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
    )


def small_batch_bf16_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    inplace: bool = False,
    routed_scaling_factor: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute gated SiLU BF16 routed MoE for small decode batches (M = 1..16)."""
    tokens, hidden_size = hidden_states.shape
    num_experts, _, inter_size = w2.shape
    top_k = topk_ids.shape[1]
    n_routes = tokens * top_k
    assert 0 < tokens <= SMALL_BATCH_BF16_MOE_MAX_TOKENS
    assert 0 < n_routes <= SMALL_BATCH_BF16_MOE_MAX_ROUTES
    assert 0 < num_experts <= _MAX_EXPERTS
    assert w1.shape == (num_experts, 2 * inter_size, hidden_size)
    assert w2.shape == (num_experts, hidden_size, inter_size)

    use_pdl = is_arch_support_pdl()
    pdl_kw = {"launch_pdl": True} if use_pdl else {}

    act = torch.empty(
        (n_routes, inter_size),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    c3 = torch.empty(
        (n_routes, hidden_size),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    if out is None:
        out = hidden_states if inplace else torch.empty_like(hidden_states)

    has_scale = routed_scaling_factor is not None and routed_scaling_factor != 1.0
    scale_val = float(routed_scaling_factor) if has_scale else 1.0
    ids_flat = topk_ids.view(-1)
    weights_flat = topk_weights.view(-1)

    if tokens == 1:
        bn1 = 2 if inter_size <= 128 else 4
        bk1 = min(512, triton.next_power_of_2(hidden_size))
        bn2 = 8
        bk2 = min(512, triton.next_power_of_2(inter_size))
        _m1_gate_up_silu_gemv_kernel[(top_k, triton.cdiv(inter_size, bn1))](
            hidden_states,
            w1,
            ids_flat,
            act,
            num_experts,
            H=hidden_size,
            I=inter_size,
            BLOCK_N=bn1,
            BLOCK_K=bk1,
            USE_PDL=use_pdl,
            num_warps=4,
            num_stages=3,
            **pdl_kw,
        )
        _m1_down_gemv_kernel[(top_k, triton.cdiv(hidden_size, bn2))](
            act,
            w2,
            ids_flat,
            weights_flat,
            c3,
            num_experts,
            H=hidden_size,
            I=inter_size,
            BLOCK_N=bn2,
            BLOCK_K=bk2,
            USE_PDL=use_pdl,
            num_warps=4,
            num_stages=3,
            **pdl_kw,
        )
    else:
        pad_routes = max(2, triton.next_power_of_2(n_routes))
        meta = torch.empty(
            (4 * n_routes + 1,), dtype=torch.int32, device=hidden_states.device
        )
        g_expert = meta[0:n_routes]
        g_start = meta[n_routes : 2 * n_routes]
        g_end = meta[2 * n_routes : 3 * n_routes]
        sorted_routes = meta[3 * n_routes : 4 * n_routes]
        num_groups = meta[4 * n_routes :]

        bn1 = 32
        bk1 = min(128, max(16, triton.next_power_of_2(hidden_size)))
        bn2 = 64
        bk2 = min(128, max(16, triton.next_power_of_2(inter_size)))

        _dedup_routes_kernel[(1,)](
            ids_flat,
            g_expert,
            g_start,
            g_end,
            sorted_routes,
            num_groups,
            num_experts,
            N_ROUTES=n_routes,
            PAD_ROUTES=pad_routes,
            USE_PDL=use_pdl,
            num_warps=4,
            **pdl_kw,
        )
        _grouped_gate_up_silu_kernel[(triton.cdiv(inter_size, bn1), n_routes)](
            hidden_states,
            w1,
            g_expert,
            g_start,
            g_end,
            sorted_routes,
            num_groups,
            act,
            H=hidden_size,
            I=inter_size,
            TOPK=top_k,
            MP=16,
            BLOCK_N=bn1,
            BLOCK_K=bk1,
            USE_PDL=use_pdl,
            num_warps=4,
            num_stages=3,
            **pdl_kw,
        )
        _grouped_down_kernel[(triton.cdiv(hidden_size, bn2), n_routes)](
            act,
            w2,
            weights_flat,
            g_expert,
            g_start,
            g_end,
            sorted_routes,
            num_groups,
            c3,
            H=hidden_size,
            I=inter_size,
            MP=16,
            BLOCK_N=bn2,
            BLOCK_K=bk2,
            USE_PDL=use_pdl,
            num_warps=4,
            num_stages=3,
            **pdl_kw,
        )

    _masked_topk_sum_kernel[(tokens, triton.cdiv(hidden_size, 1024))](
        c3,
        ids_flat,
        out,
        num_experts,
        scale_val,
        H=hidden_size,
        TOPK=top_k,
        BLOCK_H=1024,
        HAS_SCALE=has_scale,
        USE_PDL=use_pdl,
        num_warps=8,
        **pdl_kw,
    )
    return out
