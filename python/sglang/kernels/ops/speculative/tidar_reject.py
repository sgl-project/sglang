# SPDX-License-Identifier: Apache-2.0
"""Split-CTA Leviathan rejection sampling directly from target and draft logits.

Computes per-row softmax normalization statistics over vocabulary chunks for
both target verify logits and cached draft logits so full FP32 probability
tensors are never materialized in global memory.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.speculative.dspark.dspark_verify_window import BuildOutTokens
from sglang.srt.utils.device import get_device_core_count

SPLITS = 16
_MIN_UNIFORM = 1e-7
_MAX_UNIFORM = 1.0 - 1e-7
_MIN_UNIFORM_TL = tl.constexpr(1e-7)
_MAX_UNIFORM_TL = tl.constexpr(1.0 - 1e-7)
_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)
_MIX_CTR = tl.constexpr(-1640531527)
_MIX_BATCH = tl.constexpr(-2048144789)
_MIX_STEP = tl.constexpr(0x27D4EB2D)
_MIX_ACCEPT = tl.constexpr(0x517CC1B7)
_MIX_RESIDUAL = tl.constexpr(0x6C8E9CF5)


def _pdl_enabled() -> bool:
    return bool(current_arch().supports_pdl)


@cache_once
def _jit_tidar_reject_vocab(use_pdl: bool):
    args = make_cpp_args(use_pdl)
    return load_jit(
        "tidar_reject_vocab",
        *args,
        cuda_files=["speculative/tidar_reject_vocab.cuh"],
        cuda_wrappers=[
            ("row_stats_argmax", f"tidar_reject_vocab::row_stats_argmax<{args}>"),
            (
                "block_residual_mass",
                f"tidar_reject_vocab::block_residual_mass<{args}>",
            ),
            (
                "block_residual_part_sel0",
                f"tidar_reject_vocab::block_residual_part_sel0<{args}>",
            ),
            (
                "markov_bf16_sample_part",
                f"tidar_reject_vocab::markov_bf16_sample_part<{args}>",
            ),
        ],
    )


def _use_cuda_vocab_jit(t: torch.Tensor) -> bool:
    return (
        torch.version.hip is None
        and t.is_cuda
        and t.dtype in (torch.bfloat16, torch.float16)
    )


def _sm_balanced_splits(
    device: torch.device,
    rows: int,
    max_splits: int,
    target_ctas_per_sm: int = 2,
) -> int:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    num_sms = get_device_core_count(dev_idx)
    raw = triton.cdiv(target_ctas_per_sm * num_sms, max(1, rows))
    return min(max_splits, max(2, triton.next_power_of_2(raw)))


@triton.jit
def _row_stats_argmax_kernel(
    logits_ptr,
    temp_ptr,
    stats_m_ptr,
    stats_z_ptr,
    stats_idx_ptr,
    slot_ptr,
    vocab,
    rows_per_req,
    stride_b,
    row_stride,
    HAS_SLOTS: tl.constexpr,
    COMPUTE_ARGMAX: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0)
    s = tl.program_id(1)
    req = row // rows_per_req
    temp = tl.load(temp_ptr + req).to(tl.float32)
    is_sampled = temp > 0.0
    inv_t = tl.where(is_sampled, 1.0 / temp, 1.0)

    if HAS_SLOTS:
        step = row % rows_per_req
        slot = tl.load(slot_ptr + req).to(tl.int64)
        base = logits_ptr + slot * stride_b + step.to(tl.int64) * row_stride
    else:
        base = logits_ptr + row.to(tl.int64) * row_stride
    chunk = tl.cdiv(vocab, SPLITS)
    start = s * chunk
    end = tl.minimum(start + chunk, vocab)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    m = -float("inf")
    z = 0.0
    best_idx = start
    for v0 in range(start, end, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        mask = offs < end
        x = (
            tl.load(
                base + offs,
                mask=mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            * inv_t
        )
        tile_m = tl.max(x, axis=0)
        if COMPUTE_ARGMAX:
            if tile_m > m:
                tile_best = v0 + tl.argmax(tl.where(mask, x, -float("inf")), axis=0)
                best_idx = tile_best
        m_new = tl.maximum(m, tile_m)
        if is_sampled:
            has_finite = m_new > -float("inf")
            dx = tl.where(x == m_new, 0.0, x - m_new)
            dm = tl.where(m == m_new, 0.0, m - m_new)
            e = tl.where(mask & has_finite, tl.math.exp2(dx * _LOG2E), 0.0)
            scale_prev = tl.where(m > -float("inf"), tl.math.exp2(dm * _LOG2E), 0.0)
            z = z * scale_prev + tl.sum(e, axis=0)
        m = m_new

    out_off = row * SPLITS + s
    tl.store(stats_m_ptr + out_off, m)
    tl.store(stats_z_ptr + out_off, z)
    if COMPUTE_ARGMAX:
        tl.store(stats_idx_ptr + out_off, best_idx.to(tl.int32))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _reduce_row_stats(
    stats_m_ptr, stats_z_ptr, stats_idx_ptr, row, SPLITS: tl.constexpr
):
    offs = tl.arange(0, SPLITS)
    base = row * SPLITS + offs
    ms = tl.load(stats_m_ptr + base)
    zs = tl.load(stats_z_ptr + base)
    m_max = tl.max(ms, axis=0)
    z_sum = tl.sum(tl.where(ms > -float("inf"), zs * tl.exp(ms - m_max), 0.0), axis=0)
    win_chunk = tl.argmax(ms, axis=0)
    best_tok = tl.load(stats_idx_ptr + row * SPLITS + win_chunk)
    return m_max, z_sum, best_tok


@triton.jit
def _load_q_stats(
    q_m_ptr, q_z_ptr, q_s_ptr, q_row, qs_off, HAS_QS: tl.constexpr, QS: tl.constexpr
):
    if HAS_QS:
        return tl.load(q_s_ptr + qs_off), tl.load(q_s_ptr + qs_off + 1)
    offs = tl.arange(0, QS)
    ms = tl.load(q_m_ptr + q_row * QS + offs)
    zs = tl.load(q_z_ptr + q_row * QS + offs)
    m_max = tl.max(ms, axis=0)
    z_sum = tl.sum(tl.where(ms > -float("inf"), zs * tl.exp(ms - m_max), 0.0), axis=0)
    return m_max, z_sum


@triton.jit
def _load_accept_coin(
    uni_accept_ptr,
    u_vec,
    b,
    step,
    stride_ua_b,
    stride_ua_s,
    BLOCK_G: tl.constexpr,
    USE_IN_KERNEL_PRNG: tl.constexpr,
):
    if USE_IN_KERNEL_PRNG:
        return tl.sum(tl.where(tl.arange(0, BLOCK_G) == step, u_vec, 0.0), axis=0)
    coin = tl.load(uni_accept_ptr + b * stride_ua_b + step * stride_ua_s).to(tl.float32)
    return tl.minimum(tl.maximum(coin, _MIN_UNIFORM_TL), _MAX_UNIFORM_TL)


@triton.jit
def _inv_draft_temp(temp, draft_temp_scale):
    q_temp = temp * draft_temp_scale
    return tl.where(q_temp > 0.0, 1.0 / q_temp, 1.0)


@triton.jit
def _tidar_accept_kernel(
    verify_ids_ptr,
    target_logits_ptr,
    draft_logits_ptr,
    draft_slots_ptr,
    temp_ptr,
    draft_temp_scale,
    uni_accept_ptr,
    prng_counter_ptr,
    prng_seed,
    p_m_ptr,
    p_z_ptr,
    p_idx_ptr,
    q_m_ptr,
    q_z_ptr,
    q_idx_ptr,
    q_stats_ptr,
    accept_drafts_ptr,
    greedy_bonus_ptr,
    stride_vid_b,
    stride_vid_s,
    stride_tl_row,
    stride_dl_b,
    stride_dl_s,
    stride_qs_b,
    stride_qs_s,
    stride_ua_b,
    stride_ua_s,
    HAS_DRAFT_SLOTS: tl.constexpr,
    HAS_DRAFT_Q_STATS: tl.constexpr,
    USE_IN_KERNEL_PRNG: tl.constexpr,
    VERIFY_LEN: tl.constexpr,
    GAMMA: tl.constexpr,
    P_SPLITS: tl.constexpr,
    Q_SPLITS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    b = tl.program_id(0)
    d_slot = (
        tl.load(draft_slots_ptr + b).to(tl.int64) if HAS_DRAFT_SLOTS else b.to(tl.int64)
    )
    temp = tl.load(temp_ptr + b).to(tl.float32)
    is_sampled = temp > 0.0
    inv_t = tl.where(is_sampled, 1.0 / temp, 1.0)
    inv_t_q = _inv_draft_temp(temp, draft_temp_scale)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    if USE_IN_KERNEL_PRNG:
        ctr = tl.load(prng_counter_ptr).to(tl.int32)
        seed_b = (
            prng_seed ^ (ctr * _MIX_CTR) ^ (b.to(tl.int32) * _MIX_BATCH) ^ _MIX_ACCEPT
        )
        u_vec = tl.rand(seed_b, tl.arange(0, BLOCK_G))
        u_vec = tl.minimum(tl.maximum(u_vec, _MIN_UNIFORM_TL), _MAX_UNIFORM_TL)

    accepted = 0
    cont = 1
    for step in range(GAMMA):
        if cont == 1:
            tok = tl.load(
                verify_ids_ptr + b * stride_vid_b + (step + 1) * stride_vid_s
            ).to(tl.int64)
            p_row = b * VERIFY_LEN + step
            m_p, z_p, argmax_p = _reduce_row_stats(
                p_m_ptr, p_z_ptr, p_idx_ptr, p_row, P_SPLITS
            )
            if is_sampled:
                qs_off = d_slot * stride_qs_b + tl.cast(step, tl.int64) * stride_qs_s
                m_q, z_q = _load_q_stats(
                    q_m_ptr,
                    q_z_ptr,
                    q_stats_ptr,
                    b * GAMMA + step,
                    qs_off,
                    HAS_DRAFT_Q_STATS,
                    Q_SPLITS,
                )
                x_p = (
                    tl.load(
                        target_logits_ptr + p_row.to(tl.int64) * stride_tl_row + tok
                    ).to(tl.float32)
                    * inv_t
                )
                x_q = (
                    tl.load(
                        draft_logits_ptr
                        + d_slot * stride_dl_b
                        + tl.cast(step, tl.int64) * stride_dl_s
                        + tok
                    ).to(tl.float32)
                    * inv_t_q
                )
                log_p = (x_p - m_p) - tl.log(tl.maximum(z_p, 1e-30))
                log_q = (x_q - m_q) - tl.log(tl.maximum(z_q, 1e-30))
                coin = _load_accept_coin(
                    uni_accept_ptr,
                    u_vec if USE_IN_KERNEL_PRNG else temp,
                    b,
                    step,
                    stride_ua_b,
                    stride_ua_s,
                    BLOCK_G,
                    USE_IN_KERNEL_PRNG,
                )
                if (log_p - log_q) >= tl.log(coin):
                    accepted += 1
                else:
                    cont = 0
            else:
                if tok == argmax_p.to(tl.int64):
                    accepted += 1
                else:
                    cont = 0

    sel_p_row = b * VERIFY_LEN + accepted
    _, _, bonus_argmax = _reduce_row_stats(
        p_m_ptr, p_z_ptr, p_idx_ptr, sel_p_row, P_SPLITS
    )
    tl.store(accept_drafts_ptr + b, accepted)
    tl.store(greedy_bonus_ptr + b, bonus_argmax.to(tl.int64))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _tidar_block_rho_kernel(
    verify_ids_ptr,
    target_logits_ptr,
    draft_logits_ptr,
    draft_slots_ptr,
    temp_ptr,
    draft_temp_scale,
    p_m_ptr,
    p_z_ptr,
    p_idx_ptr,
    q_m_ptr,
    q_z_ptr,
    q_idx_ptr,
    q_stats_ptr,
    p_lse_ptr,
    q_lse_ptr,
    cum_log_rho_ptr,
    p_argmax_ptr,
    accept_drafts_ptr,
    greedy_bonus_ptr,
    rho_scale_ptr,
    need_mass_ptr,
    uni_accept_ptr,
    prng_counter_ptr,
    prng_seed,
    stride_vid_b,
    stride_vid_s,
    stride_tl_row,
    stride_dl_b,
    stride_dl_s,
    stride_qs_b,
    stride_qs_s,
    stride_ua_b,
    stride_ua_s,
    HAS_DRAFT_SLOTS: tl.constexpr,
    HAS_DRAFT_Q_STATS: tl.constexpr,
    HAS_NEED_MASS: tl.constexpr,
    USE_IN_KERNEL_PRNG: tl.constexpr,
    VERIFY_LEN: tl.constexpr,
    GAMMA: tl.constexpr,
    P_SPLITS: tl.constexpr,
    Q_SPLITS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    b = tl.program_id(0)
    d_slot = (
        tl.load(draft_slots_ptr + b).to(tl.int64) if HAS_DRAFT_SLOTS else b.to(tl.int64)
    )
    temp = tl.load(temp_ptr + b).to(tl.float32)
    is_sampled = temp > 0.0
    inv_t = tl.where(is_sampled, 1.0 / temp, 1.0)
    inv_t_q = _inv_draft_temp(temp, draft_temp_scale)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    log_rho = 0.0
    greedy_acc = 0
    greedy_cont = 1
    for step in range(VERIFY_LEN):
        p_row = b * VERIFY_LEN + step
        m_p, z_p, argmax_p = _reduce_row_stats(
            p_m_ptr, p_z_ptr, p_idx_ptr, p_row, P_SPLITS
        )
        log_z_p = tl.log(tl.maximum(z_p, 1e-30))
        tl.store(p_lse_ptr + p_row * 2, m_p)
        tl.store(p_lse_ptr + p_row * 2 + 1, log_z_p)
        tl.store(p_argmax_ptr + p_row, argmax_p.to(tl.int32))
        if step < GAMMA:
            tok = tl.load(
                verify_ids_ptr + b * stride_vid_b + (step + 1) * stride_vid_s
            ).to(tl.int64)
            if is_sampled:
                qs_off = d_slot * stride_qs_b + tl.cast(step, tl.int64) * stride_qs_s
                m_q, z_q = _load_q_stats(
                    q_m_ptr,
                    q_z_ptr,
                    q_stats_ptr,
                    b * GAMMA + step,
                    qs_off,
                    HAS_DRAFT_Q_STATS,
                    Q_SPLITS,
                )
                log_z_q = tl.log(tl.maximum(z_q, 1e-30))
                q_off = (b * GAMMA + step) * 2
                tl.store(q_lse_ptr + q_off, m_q)
                tl.store(q_lse_ptr + q_off + 1, log_z_q)
                x_p = (
                    tl.load(
                        target_logits_ptr + p_row.to(tl.int64) * stride_tl_row + tok
                    ).to(tl.float32)
                    * inv_t
                )
                x_q = (
                    tl.load(
                        draft_logits_ptr
                        + d_slot * stride_dl_b
                        + tl.cast(step, tl.int64) * stride_dl_s
                        + tok
                    ).to(tl.float32)
                    * inv_t_q
                )
                log_p = tl.where(x_p == m_p, 0.0, x_p - m_p) - log_z_p
                log_q = tl.where(x_q == m_q, 0.0, x_q - m_q) - log_z_q
                log_rho = tl.minimum(0.0, log_rho + log_p - log_q)
                tl.store(cum_log_rho_ptr + b * GAMMA + step, log_rho)
            else:
                if greedy_cont == 1:
                    if tok == argmax_p.to(tl.int64):
                        greedy_acc += 1
                    else:
                        greedy_cont = 0

    if not is_sampled:
        bonus_argmax = tl.load(p_argmax_ptr + b * VERIFY_LEN + greedy_acc)
        tl.store(accept_drafts_ptr + b, greedy_acc)
        tl.store(greedy_bonus_ptr + b, bonus_argmax.to(tl.int64))
        tl.store(rho_scale_ptr + b, 1.0)
        if HAS_NEED_MASS:
            for step in range(GAMMA - 1):
                tl.store(
                    need_mass_ptr + b * (GAMMA - 1) + step,
                    tl.cast(0, tl.uint8),
                )
    elif HAS_NEED_MASS:
        if USE_IN_KERNEL_PRNG:
            ctr = tl.load(prng_counter_ptr).to(tl.int32)
            seed_b = (
                prng_seed
                ^ (ctr * _MIX_CTR)
                ^ (b.to(tl.int32) * _MIX_BATCH)
                ^ _MIX_ACCEPT
            )
            u_vec = tl.rand(seed_b, tl.arange(0, BLOCK_G))
            u_vec = tl.minimum(tl.maximum(u_vec, _MIN_UNIFORM_TL), _MAX_UNIFORM_TL)
        min_acc = 0
        for step in range(GAMMA):
            lr = tl.load(cum_log_rho_ptr + b * GAMMA + step)
            if step == GAMMA - 1:
                coin_last = _load_accept_coin(
                    uni_accept_ptr,
                    u_vec if USE_IN_KERNEL_PRNG else temp,
                    b,
                    step,
                    stride_ua_b,
                    stride_ua_s,
                    BLOCK_G,
                    USE_IN_KERNEL_PRNG,
                )
                if coin_last <= tl.exp(lr):
                    min_acc = GAMMA
            else:
                if lr == 0.0:
                    min_acc = step + 1
        for step in range(GAMMA - 1):
            row_id = b * (GAMMA - 1) + step
            if step + 1 <= min_acc:
                need = tl.cast(0, tl.uint8)
            else:
                lr = tl.load(cum_log_rho_ptr + b * GAMMA + step)
                rho_hi = tl.exp(lr) * 1.002 + 1e-5
                coin = _load_accept_coin(
                    uni_accept_ptr,
                    u_vec if USE_IN_KERNEL_PRNG else temp,
                    b,
                    step,
                    stride_ua_b,
                    stride_ua_s,
                    BLOCK_G,
                    USE_IN_KERNEL_PRNG,
                )
                need = tl.where(
                    coin <= rho_hi, tl.cast(1, tl.uint8), tl.cast(0, tl.uint8)
                )
            tl.store(need_mass_ptr + row_id, need)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _tidar_block_residual_chunk_mass(
    p_base,
    q_base,
    inv_t,
    inv_t_q,
    t_m,
    d_m,
    t_shift_log2,
    d_shift_log2,
    start,
    end,
    BLOCK: tl.constexpr,
):
    acc = 0.0
    for v0 in range(start, end, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        mask = offs < end
        x_p = (
            tl.load(
                p_base + offs,
                mask=mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            * inv_t
        )
        x_q = (
            tl.load(
                q_base + offs,
                mask=mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            * inv_t_q
        )
        dx_p = tl.where(x_p == t_m, 0.0, x_p - t_m)
        dx_q = tl.where(x_q == d_m, 0.0, x_q - d_m)
        diff = tl.math.exp2(dx_p * _LOG2E + t_shift_log2) - tl.math.exp2(
            dx_q * _LOG2E + d_shift_log2
        )
        acc += tl.sum(tl.where(mask & (diff > 0.0), diff, 0.0), axis=0)
    return acc


@triton.jit
def _tidar_block_residual_kernel(
    part_sel0_ptr,
    part_mass_ptr,
    accept_drafts_ptr,
    target_logits_ptr,
    draft_logits_ptr,
    draft_slots_ptr,
    temp_ptr,
    draft_temp_scale,
    p_lse_ptr,
    q_lse_ptr,
    cum_log_rho_ptr,
    need_mass_ptr,
    vocab,
    stride_tl_row,
    stride_dl_b,
    stride_dl_s,
    HAS_DRAFT_SLOTS: tl.constexpr,
    HAS_NEED_MASS: tl.constexpr,
    IS_SEL0: tl.constexpr,
    VERIFY_LEN: tl.constexpr,
    GAMMA: tl.constexpr,
    M_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    s_split = tl.program_id(1)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    if IS_SEL0:
        b = tl.program_id(0)
        temp = tl.load(temp_ptr + b).to(tl.float32)
        step = tl.load(accept_drafts_ptr + b).to(tl.int32)
        need_compute = (temp > 0.0) and (step == 0)
        if temp > 0.0 and step > 0 and step < GAMMA and HAS_NEED_MASS:
            need_compute = tl.load(need_mass_ptr + b * (GAMMA - 1) + (step - 1)) == 0
        if not need_compute:
            if ENABLE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
    else:
        row_id = tl.program_id(0)
        num_step_rows = GAMMA - 1
        b = row_id // num_step_rows
        step = (row_id - b * num_step_rows) + 1
        if HAS_NEED_MASS and tl.load(need_mass_ptr + row_id) == 0:
            if ENABLE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        temp = tl.load(temp_ptr + b).to(tl.float32)
        if temp <= 0.0:
            tl.store(part_mass_ptr + row_id * M_SPLITS + s_split, 0.0)
            if ENABLE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

    inv_t = 1.0 / temp
    inv_t_q = _inv_draft_temp(temp, draft_temp_scale)
    d_slot = (
        tl.load(draft_slots_ptr + b).to(tl.int64) if HAS_DRAFT_SLOTS else b.to(tl.int64)
    )
    p_row = b * VERIFY_LEN + step
    q_off = (b * GAMMA + step) * 2
    t_m = tl.load(p_lse_ptr + p_row * 2)
    t_log_z = tl.load(p_lse_ptr + p_row * 2 + 1)
    d_m = tl.load(q_lse_ptr + q_off)
    d_log_z = tl.load(q_lse_ptr + q_off + 1)
    prev_idx = tl.maximum(step - 1, 0)
    log_rho_prev = tl.where(
        step > 0, tl.load(cum_log_rho_ptr + b * GAMMA + prev_idx), 0.0
    )
    t_shift_log2 = (log_rho_prev - t_log_z) * _LOG2E
    d_shift_log2 = (-d_log_z) * _LOG2E

    chunk = tl.cdiv(vocab, M_SPLITS)
    start = s_split * chunk
    end = tl.minimum(start + chunk, vocab)
    p_base = target_logits_ptr + p_row.to(tl.int64) * stride_tl_row
    q_base = (
        draft_logits_ptr + d_slot * stride_dl_b + tl.cast(step, tl.int64) * stride_dl_s
    )
    acc = _tidar_block_residual_chunk_mass(
        p_base,
        q_base,
        inv_t,
        inv_t_q,
        t_m,
        d_m,
        t_shift_log2,
        d_shift_log2,
        start,
        end,
        BLOCK,
    )
    if IS_SEL0:
        if step == 0:
            tl.store(part_sel0_ptr + b * M_SPLITS + s_split, acc)
        else:
            tl.store(
                part_mass_ptr + (b * (GAMMA - 1) + (step - 1)) * M_SPLITS + s_split, acc
            )
    else:
        tl.store(part_mass_ptr + row_id * M_SPLITS + s_split, acc)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _tidar_block_accept_kernel(
    temp_ptr,
    uni_accept_ptr,
    prng_counter_ptr,
    prng_seed,
    cum_log_rho_ptr,
    part_mass_ptr,
    need_mass_ptr,
    p_argmax_ptr,
    accept_drafts_ptr,
    greedy_bonus_ptr,
    rho_scale_ptr,
    u_final_out_ptr,
    stride_ua_b,
    stride_ua_s,
    HAS_NEED_MASS: tl.constexpr,
    USE_IN_KERNEL_PRNG: tl.constexpr,
    VERIFY_LEN: tl.constexpr,
    GAMMA: tl.constexpr,
    M_SPLITS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    EMIT_U_FINAL: tl.constexpr = False,
):
    b = tl.program_id(0)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    temp = tl.load(temp_ptr + b).to(tl.float32)
    if temp <= 0.0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    if USE_IN_KERNEL_PRNG or EMIT_U_FINAL:
        ctr = tl.load(prng_counter_ptr).to(tl.int32)
        seed_b = (
            prng_seed ^ (ctr * _MIX_CTR) ^ (b.to(tl.int32) * _MIX_BATCH) ^ _MIX_ACCEPT
        )
        u_vec = tl.rand(seed_b, tl.arange(0, BLOCK_G))
        u_vec = tl.minimum(tl.maximum(u_vec, _MIN_UNIFORM_TL), _MAX_UNIFORM_TL)
        if EMIT_U_FINAL:
            u_final = tl.sum(
                tl.where(tl.arange(0, BLOCK_G) == GAMMA, u_vec, 0.0), axis=0
            )
            tl.store(u_final_out_ptr + b, u_final)

    offs_m = tl.arange(0, M_SPLITS)
    accepted = 0
    for step in range(GAMMA):
        lr = tl.load(cum_log_rho_ptr + b * GAMMA + step)
        rho_s = tl.exp(lr)
        if step < GAMMA - 1:
            if lr == 0.0:
                h = 1.0
            elif HAS_NEED_MASS:
                row_id = b * (GAMMA - 1) + step
                if tl.load(need_mass_ptr + row_id) != 0:
                    r_next = tl.sum(
                        tl.load(part_mass_ptr + row_id * M_SPLITS + offs_m), axis=0
                    )
                    denom = r_next + (1.0 - rho_s)
                    h = tl.where(denom > 0.0, r_next / denom, 1.0)
                else:
                    h = -1.0
            else:
                row_id = b * (GAMMA - 1) + step
                r_next = tl.sum(
                    tl.load(part_mass_ptr + row_id * M_SPLITS + offs_m), axis=0
                )
                denom = r_next + (1.0 - rho_s)
                h = tl.where(denom > 0.0, r_next / denom, 1.0)
        else:
            h = rho_s
        coin = _load_accept_coin(
            uni_accept_ptr,
            u_vec if (USE_IN_KERNEL_PRNG or EMIT_U_FINAL) else temp,
            b,
            step,
            stride_ua_b,
            stride_ua_s,
            BLOCK_G,
            USE_IN_KERNEL_PRNG,
        )
        accepted = tl.where(coin <= h, step + 1, accepted)

    bonus_argmax = tl.load(p_argmax_ptr + b * VERIFY_LEN + accepted)
    if accepted > 0 and accepted < GAMMA:
        rho_scale = tl.exp(tl.load(cum_log_rho_ptr + b * GAMMA + (accepted - 1)))
    else:
        rho_scale = 1.0
    tl.store(accept_drafts_ptr + b, accepted)
    tl.store(greedy_bonus_ptr + b, bonus_argmax.to(tl.int64))
    tl.store(rho_scale_ptr + b, rho_scale)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _store_finalize_outputs(
    verify_ids_ptr,
    bonus_out_ptr,
    out_tokens_ptr,
    commit_out_ptr,
    b64,
    acc,
    bonus,
    stride_vid_b,
    stride_vid_s,
    VERIFY_LEN: tl.constexpr,
    GAMMA: tl.constexpr,
):
    tl.store(bonus_out_ptr + b64, bonus)
    tl.store(commit_out_ptr + b64, (acc + 1).to(tl.int32))
    for k in range(0, VERIFY_LEN):
        dt_k = tl.load(
            verify_ids_ptr + b64 * stride_vid_b + (k + 1) * stride_vid_s,
            mask=k < GAMMA,
            other=0,
        ).to(tl.int64)
        tok = tl.where(k < acc, dt_k, tl.where(k == acc, bonus, tl.cast(0, tl.int64)))
        tl.store(out_tokens_ptr + b64 * VERIFY_LEN + k, tok)


@triton.jit
def _cdf_split_hit(parts, s, u, SPLITS: tl.constexpr):
    offs = tl.arange(0, SPLITS)
    incl = tl.cumsum(parts, axis=0)
    total = tl.sum(tl.where(offs == SPLITS - 1, incl, 0.0), axis=0)
    my_incl = tl.sum(tl.where(offs == s, incl, 0.0), axis=0)
    my_excl = tl.sum(tl.where(offs == s - 1, incl, 0.0), axis=0)
    last_nz = tl.min(tl.where(incl >= total, offs, SPLITS - 1), axis=0)
    target = u * total
    hit = (
        (total > 0.0)
        & (my_incl > my_excl)
        & (my_excl <= target)
        & ((target < my_incl) | (s == last_nz))
    )
    return total, hit, target - my_excl


@triton.jit
def _tidar_block_icdf_sample_finalize_kernel(
    verify_ids_ptr,
    part_mass_ptr,
    part_sel0_ptr,
    p_m_ptr,
    p_z_ptr,
    p_lse_ptr,
    q_lse_ptr,
    cum_log_rho_ptr,
    accept_drafts_ptr,
    greedy_bonus_ptr,
    u_final_ptr,
    target_logits_ptr,
    draft_logits_ptr,
    draft_slots_ptr,
    temp_ptr,
    draft_temp_scale,
    prng_counter_ptr,
    bonus_out_ptr,
    out_tokens_ptr,
    commit_out_ptr,
    vocab,
    stride_vid_b,
    stride_vid_s,
    stride_tl_row,
    stride_dl_b,
    stride_dl_s,
    HAS_DRAFT_SLOTS: tl.constexpr,
    VERIFY_LEN: tl.constexpr,
    GAMMA: tl.constexpr,
    P_SPLITS: tl.constexpr,
    M_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    INCREMENT_COUNTER: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    b64 = b.to(tl.int64)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    if INCREMENT_COUNTER:
        if b == 0 and s == 0:
            tl.store(prng_counter_ptr, tl.load(prng_counter_ptr) + 1)

    temp = tl.load(temp_ptr + b64).to(tl.float32)
    sel = tl.load(accept_drafts_ptr + b64).to(tl.int32)
    do_store = 0
    bonus_out = tl.load(greedy_bonus_ptr + b64).to(tl.int64)
    if temp <= 0.0:
        if s == 0:
            do_store = 1
    elif sel == GAMMA:
        if s < P_SPLITS:
            p_row = b * VERIFY_LEN + sel
            u = tl.load(u_final_ptr + b64).to(tl.float32)
            offs_p = tl.arange(0, P_SPLITS)
            ms_p = tl.load(p_m_ptr + p_row * P_SPLITS + offs_p)
            zs_p = tl.load(p_z_ptr + p_row * P_SPLITS + offs_p)
            m_p = tl.max(ms_p, axis=0)
            parts_p = tl.where(
                ms_p > -float("inf"), zs_p * tl.math.exp2((ms_p - m_p) * _LOG2E), 0.0
            )
            total_p, hit_p, rem_target_p = _cdf_split_hit(parts_p, s, u, P_SPLITS)
            if not (total_p > 0.0):
                if s == 0:
                    do_store = 1
            elif hit_p:
                inv_t_p = 1.0 / temp
                chunk_p = tl.cdiv(vocab, P_SPLITS)
                start_p = s * chunk_p
                end_p = tl.minimum(start_p + chunk_p, vocab)
                p_base_p = target_logits_ptr + p_row.to(tl.int64) * stride_tl_row
                tok_p = bonus_out.to(tl.int32)
                fallback_p = tok_p
                found_p = 0
                cum_p = 0.0
                for v0 in range(start_p, end_p, BLOCK):
                    if found_p == 0:
                        offs_vp = v0 + tl.arange(0, BLOCK)
                        mask_vp = offs_vp < end_p
                        xp_v = (
                            tl.load(
                                p_base_p + offs_vp,
                                mask=mask_vp,
                                other=-float("inf"),
                                eviction_policy="evict_first",
                            ).to(tl.float32)
                            * inv_t_p
                        )
                        dx_vp = tl.where(xp_v == m_p, 0.0, xp_v - m_p)
                        val_p = tl.where(mask_vp, tl.math.exp2(dx_vp * _LOG2E), 0.0)
                        above_p = (cum_p + tl.cumsum(val_p, axis=0)) > rem_target_p
                        if tl.max(above_p.to(tl.int32), axis=0) > 0:
                            tok_p = v0 + tl.argmax(above_p.to(tl.int32), axis=0)
                            found_p = 1
                        elif tl.max(val_p, axis=0) > 0.0:
                            fallback_p = v0 + tl.max(
                                tl.where(val_p > 0.0, tl.arange(0, BLOCK), 0), axis=0
                            )
                        cum_p += tl.sum(val_p, axis=0)
                bonus_out = tl.where(found_p == 1, tok_p, fallback_p).to(tl.int64)
                do_store = 1
    elif s < M_SPLITS:
        p_row = b * VERIFY_LEN + sel
        u = tl.load(u_final_ptr + b64).to(tl.float32)
        offs_m = tl.arange(0, M_SPLITS)
        if sel == 0:
            parts_m = tl.load(part_sel0_ptr + b * M_SPLITS + offs_m)
        else:
            row_id = b * (GAMMA - 1) + (sel - 1)
            parts_m = tl.load(part_mass_ptr + row_id * M_SPLITS + offs_m)
        total_m, hit_m, rem_target_m = _cdf_split_hit(parts_m, s, u, M_SPLITS)
        if not (total_m > 0.0):
            if s == 0:
                do_store = 1
        elif hit_m:
            inv_t = 1.0 / temp
            inv_t_q = _inv_draft_temp(temp, draft_temp_scale)
            d_slot = (
                tl.load(draft_slots_ptr + b64).to(tl.int64) if HAS_DRAFT_SLOTS else b64
            )
            q_off = (b * GAMMA + sel) * 2
            t_m = tl.load(p_lse_ptr + p_row * 2)
            t_log_z = tl.load(p_lse_ptr + p_row * 2 + 1)
            d_m = tl.load(q_lse_ptr + q_off)
            d_log_z = tl.load(q_lse_ptr + q_off + 1)
            prev_idx = tl.maximum(sel - 1, 0)
            log_rho_prev = tl.where(
                sel > 0, tl.load(cum_log_rho_ptr + b * GAMMA + prev_idx), 0.0
            )
            t_shift_log2 = (log_rho_prev - t_log_z) * _LOG2E
            d_shift_log2 = (-d_log_z) * _LOG2E
            chunk_m = tl.cdiv(vocab, M_SPLITS)
            start_m = s * chunk_m
            end_m = tl.minimum(start_m + chunk_m, vocab)
            p_base = target_logits_ptr + p_row.to(tl.int64) * stride_tl_row
            q_base = (
                draft_logits_ptr + d_slot * stride_dl_b + sel.to(tl.int64) * stride_dl_s
            )
            tok_m = bonus_out.to(tl.int32)
            fallback_m = tok_m
            found_m = 0
            cum_m = 0.0
            for v0 in range(start_m, end_m, BLOCK):
                if found_m == 0:
                    offs_vm = v0 + tl.arange(0, BLOCK)
                    mask_vm = offs_vm < end_m
                    x_p = (
                        tl.load(
                            p_base + offs_vm,
                            mask=mask_vm,
                            other=-float("inf"),
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        * inv_t
                    )
                    x_q = (
                        tl.load(
                            q_base + offs_vm,
                            mask=mask_vm,
                            other=-float("inf"),
                            eviction_policy="evict_first",
                        ).to(tl.float32)
                        * inv_t_q
                    )
                    dx_p = tl.where(x_p == t_m, 0.0, x_p - t_m)
                    dx_q = tl.where(x_q == d_m, 0.0, x_q - d_m)
                    diff_m = tl.math.exp2(dx_p * _LOG2E + t_shift_log2) - tl.math.exp2(
                        dx_q * _LOG2E + d_shift_log2
                    )
                    val_m = tl.where(mask_vm & (diff_m > 0.0), diff_m, 0.0)
                    above_m = (cum_m + tl.cumsum(val_m, axis=0)) > rem_target_m
                    if tl.max(above_m.to(tl.int32), axis=0) > 0:
                        tok_m = v0 + tl.argmax(above_m.to(tl.int32), axis=0)
                        found_m = 1
                    elif tl.max(val_m, axis=0) > 0.0:
                        fallback_m = v0 + tl.max(
                            tl.where(val_m > 0.0, tl.arange(0, BLOCK), 0), axis=0
                        )
                    cum_m += tl.sum(val_m, axis=0)
            bonus_out = tl.where(found_m == 1, tok_m, fallback_m).to(tl.int64)
            do_store = 1

    if do_store == 1:
        _store_finalize_outputs(
            verify_ids_ptr,
            bonus_out_ptr,
            out_tokens_ptr,
            commit_out_ptr,
            b64,
            sel,
            bonus_out,
            stride_vid_b,
            stride_vid_s,
            VERIFY_LEN,
            GAMMA,
        )

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _residual_weight_vec(
    target_logits_ptr,
    draft_logits_ptr,
    offs,
    mask,
    p_row,
    b,
    drow,
    inv_t,
    inv_t_q,
    m_p,
    inv_z_p,
    m_q,
    inv_z_q,
    rho_scale,
    all_accepted,
    stride_tl_row,
    stride_dl_b,
    stride_dl_s,
):
    x_p = (
        tl.load(
            target_logits_ptr + p_row.to(tl.int64) * stride_tl_row + offs,
            mask=mask,
            other=-float("inf"),
            eviction_policy="evict_first",
        ).to(tl.float32)
        * inv_t
    )
    p = tl.where(mask, tl.math.exp2((x_p - m_p) * _LOG2E) * inv_z_p, 0.0)
    need_q = mask & (all_accepted == 0)
    x_q = (
        tl.load(
            draft_logits_ptr
            + b.to(tl.int64) * stride_dl_b
            + drow.to(tl.int64) * stride_dl_s
            + offs,
            mask=need_q,
            other=-float("inf"),
            eviction_policy="evict_first",
        ).to(tl.float32)
        * inv_t_q
    )
    q = tl.where(need_q, tl.math.exp2((x_q - m_q) * _LOG2E) * inv_z_q, 0.0)
    diff = rho_scale * p - q
    return tl.where(all_accepted == 1, p, tl.where(diff > 0.0, diff, 0.0))


@triton.jit
def _tidar_residual_part_kernel(
    part_ptr,
    accept_drafts_ptr,
    rho_scale_ptr,
    target_logits_ptr,
    draft_logits_ptr,
    draft_slots_ptr,
    temp_ptr,
    draft_temp_scale,
    p_m_ptr,
    p_z_ptr,
    p_idx_ptr,
    q_m_ptr,
    q_z_ptr,
    q_idx_ptr,
    q_stats_ptr,
    vocab,
    stride_tl_row,
    stride_dl_b,
    stride_dl_s,
    stride_qs_b,
    stride_qs_s,
    HAS_DRAFT_SLOTS: tl.constexpr,
    HAS_DRAFT_Q_STATS: tl.constexpr,
    HAS_RHO_SCALE: tl.constexpr,
    VERIFY_LEN: tl.constexpr,
    GAMMA: tl.constexpr,
    P_SPLITS: tl.constexpr,
    Q_SPLITS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    temp = tl.load(temp_ptr + b).to(tl.float32)
    if temp <= 0.0:
        tl.store(part_ptr + b * SPLITS + s, 0.0)
        return

    inv_t = 1.0 / temp
    inv_t_q = _inv_draft_temp(temp, draft_temp_scale)
    sel = tl.load(accept_drafts_ptr + b)
    rho_scale = tl.load(rho_scale_ptr + b).to(tl.float32) if HAS_RHO_SCALE else 1.0
    all_accepted = (sel == GAMMA).to(tl.int32)
    drow = tl.minimum(sel, GAMMA - 1)
    p_row = b * VERIFY_LEN + sel
    q_row = b * GAMMA + drow
    d_slot = (
        tl.load(draft_slots_ptr + b).to(tl.int64) if HAS_DRAFT_SLOTS else b.to(tl.int64)
    )

    m_p, z_p, _ = _reduce_row_stats(p_m_ptr, p_z_ptr, p_idx_ptr, p_row, P_SPLITS)
    qs_off = d_slot * stride_qs_b + drow.to(tl.int64) * stride_qs_s
    m_q, z_q = _load_q_stats(
        q_m_ptr, q_z_ptr, q_stats_ptr, q_row, qs_off, HAS_DRAFT_Q_STATS, Q_SPLITS
    )

    inv_z_p = 1.0 / tl.maximum(z_p, 1e-30)
    inv_z_q = 1.0 / tl.maximum(z_q, 1e-30)
    chunk = tl.cdiv(vocab, SPLITS)
    start = s * chunk
    end = tl.minimum(start + chunk, vocab)
    acc = 0.0
    for v0 in range(start, end, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        mask = offs < end
        val = _residual_weight_vec(
            target_logits_ptr,
            draft_logits_ptr,
            offs,
            mask,
            p_row,
            d_slot,
            drow,
            inv_t,
            inv_t_q,
            m_p,
            inv_z_p,
            m_q,
            inv_z_q,
            rho_scale,
            all_accepted,
            stride_tl_row,
            stride_dl_b,
            stride_dl_s,
        )
        acc += tl.sum(val, axis=0)
    tl.store(part_ptr + b * SPLITS + s, acc)


@triton.jit
def _tidar_residual_sample_kernel(
    bonus_ptr,
    greedy_bonus_ptr,
    part_ptr,
    accept_drafts_ptr,
    rho_scale_ptr,
    uni_final_ptr,
    target_logits_ptr,
    draft_logits_ptr,
    draft_slots_ptr,
    temp_ptr,
    draft_temp_scale,
    p_m_ptr,
    p_z_ptr,
    p_idx_ptr,
    q_m_ptr,
    q_z_ptr,
    q_idx_ptr,
    q_stats_ptr,
    vocab,
    stride_tl_row,
    stride_dl_b,
    stride_dl_s,
    stride_qs_b,
    stride_qs_s,
    stride_uf,
    HAS_DRAFT_SLOTS: tl.constexpr,
    HAS_DRAFT_Q_STATS: tl.constexpr,
    HAS_RHO_SCALE: tl.constexpr,
    VERIFY_LEN: tl.constexpr,
    GAMMA: tl.constexpr,
    P_SPLITS: tl.constexpr,
    Q_SPLITS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    temp = tl.load(temp_ptr + b).to(tl.float32)
    if temp <= 0.0:
        if s == 0:
            tl.store(bonus_ptr + b, tl.load(greedy_bonus_ptr + b))
        return

    parts = tl.load(part_ptr + b * SPLITS + tl.arange(0, SPLITS))
    u = tl.load(uni_final_ptr + b * stride_uf).to(tl.float32)
    u = tl.minimum(tl.maximum(u, _MIN_UNIFORM_TL), _MAX_UNIFORM_TL)
    total, hit, rem_target = _cdf_split_hit(parts, s, u, SPLITS)
    if total <= 0.0:
        if s == 0:
            tl.store(bonus_ptr + b, tl.load(greedy_bonus_ptr + b))
        return
    if hit:
        inv_t = 1.0 / temp
        inv_t_q = _inv_draft_temp(temp, draft_temp_scale)
        sel = tl.load(accept_drafts_ptr + b)
        rho_scale = tl.load(rho_scale_ptr + b).to(tl.float32) if HAS_RHO_SCALE else 1.0
        all_accepted = (sel == GAMMA).to(tl.int32)
        drow = tl.minimum(sel, GAMMA - 1)
        p_row = b * VERIFY_LEN + sel
        q_row = b * GAMMA + drow
        d_slot = (
            tl.load(draft_slots_ptr + b).to(tl.int64)
            if HAS_DRAFT_SLOTS
            else b.to(tl.int64)
        )

        m_p, z_p, _ = _reduce_row_stats(p_m_ptr, p_z_ptr, p_idx_ptr, p_row, P_SPLITS)
        qs_off = d_slot * stride_qs_b + drow.to(tl.int64) * stride_qs_s
        m_q, z_q = _load_q_stats(
            q_m_ptr, q_z_ptr, q_stats_ptr, q_row, qs_off, HAS_DRAFT_Q_STATS, Q_SPLITS
        )

        inv_z_p = 1.0 / tl.maximum(z_p, 1e-30)
        inv_z_q = 1.0 / tl.maximum(z_q, 1e-30)
        chunk = tl.cdiv(vocab, SPLITS)
        start = s * chunk
        end = tl.minimum(start + chunk, vocab)
        cum = 0.0
        token = tl.load(greedy_bonus_ptr + b).to(tl.int32)
        last_pos = -1
        found = 0
        for v0 in range(start, end, BLOCK):
            if found == 0:
                offs = v0 + tl.arange(0, BLOCK)
                mask = offs < end
                val = _residual_weight_vec(
                    target_logits_ptr,
                    draft_logits_ptr,
                    offs,
                    mask,
                    p_row,
                    d_slot,
                    drow,
                    inv_t,
                    inv_t_q,
                    m_p,
                    inv_z_p,
                    m_q,
                    inv_z_q,
                    rho_scale,
                    all_accepted,
                    stride_tl_row,
                    stride_dl_b,
                    stride_dl_s,
                )
                pos_idx = tl.where(mask & (val > 0.0), offs, -1)
                blk_last = tl.max(pos_idx, axis=0)
                last_pos = tl.where(blk_last >= 0, blk_last, last_pos)
                above = (cum + tl.cumsum(val, axis=0)) > rem_target
                if tl.max(above.to(tl.int32), axis=0) > 0:
                    token = v0 + tl.argmax(above.to(tl.int32), axis=0)
                    found = 1
                cum += tl.sum(val, axis=0)
        if found == 0 and last_pos >= 0:
            token = last_pos
        tl.store(bonus_ptr + b, token.to(tl.int64))


@triton.jit
def _tidar_residual_exp_race_part_kernel(
    part_score_ptr,
    part_tok_ptr,
    accept_drafts_ptr,
    rho_scale_ptr,
    target_logits_ptr,
    draft_logits_ptr,
    draft_slots_ptr,
    temp_ptr,
    draft_temp_scale,
    prng_counter_ptr,
    prng_seed,
    p_m_ptr,
    p_z_ptr,
    p_idx_ptr,
    q_m_ptr,
    q_z_ptr,
    q_idx_ptr,
    q_stats_ptr,
    vocab,
    stride_tl_row,
    stride_dl_b,
    stride_dl_s,
    stride_qs_b,
    stride_qs_s,
    HAS_DRAFT_SLOTS: tl.constexpr,
    HAS_DRAFT_Q_STATS: tl.constexpr,
    HAS_RHO_SCALE: tl.constexpr,
    VERIFY_LEN: tl.constexpr,
    GAMMA: tl.constexpr,
    P_SPLITS: tl.constexpr,
    Q_SPLITS: tl.constexpr,
    R_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    temp = tl.load(temp_ptr + b).to(tl.float32)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    if temp <= 0.0:
        tl.store(part_score_ptr + b * R_SPLITS + s, -1.0)
        tl.store(part_tok_ptr + b * R_SPLITS + s, 0)
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    inv_t = 1.0 / temp
    inv_t_q = _inv_draft_temp(temp, draft_temp_scale)
    sel = tl.load(accept_drafts_ptr + b)
    rho_scale = tl.load(rho_scale_ptr + b).to(tl.float32) if HAS_RHO_SCALE else 1.0
    all_accepted = (sel == GAMMA).to(tl.int32)
    drow = tl.minimum(sel, GAMMA - 1)
    p_row = b * VERIFY_LEN + sel
    q_row = b * GAMMA + drow
    d_slot = (
        tl.load(draft_slots_ptr + b).to(tl.int64) if HAS_DRAFT_SLOTS else b.to(tl.int64)
    )

    m_p, z_p, _ = _reduce_row_stats(p_m_ptr, p_z_ptr, p_idx_ptr, p_row, P_SPLITS)
    qs_off = d_slot * stride_qs_b + drow.to(tl.int64) * stride_qs_s
    m_q, z_q = _load_q_stats(
        q_m_ptr, q_z_ptr, q_stats_ptr, q_row, qs_off, HAS_DRAFT_Q_STATS, Q_SPLITS
    )

    inv_z_p = 1.0 / tl.maximum(z_p, 1e-30)
    inv_z_q = 1.0 / tl.maximum(z_q, 1e-30)
    ctr = tl.load(prng_counter_ptr).to(tl.int32)
    seed_b = (
        prng_seed ^ (ctr * _MIX_CTR) ^ (b.to(tl.int32) * _MIX_BATCH) ^ _MIX_RESIDUAL
    )

    chunk = tl.cdiv(vocab, R_SPLITS)
    start = s * chunk
    end = tl.minimum(start + chunk, vocab)
    best_score = -1.0
    best_tok = start
    for v0 in range(start, end, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        mask = offs < end
        val = _residual_weight_vec(
            target_logits_ptr,
            draft_logits_ptr,
            offs,
            mask,
            p_row,
            d_slot,
            drow,
            inv_t,
            inv_t_q,
            m_p,
            inv_z_p,
            m_q,
            inv_z_q,
            rho_scale,
            all_accepted,
            stride_tl_row,
            stride_dl_b,
            stride_dl_s,
        )
        if tl.max(val, axis=0) > 0.0:
            u = tl.rand(seed_b, offs, n_rounds=7)
            u = tl.minimum(tl.maximum(u, 1e-10), _MAX_UNIFORM_TL)
            exp1 = -tl.math.log2(u)
            score = tl.where(mask & (val > 0.0), val / exp1, -1.0)
            tile_max = tl.max(score, axis=0)
            if tile_max > best_score:
                best_score = tile_max
                best_tok = v0 + tl.argmax(score, axis=0)

    tl.store(part_score_ptr + b * R_SPLITS + s, best_score)
    tl.store(part_tok_ptr + b * R_SPLITS + s, best_tok.to(tl.int32))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _tidar_residual_finalize_out_kernel(
    verify_ids_ptr,
    part_score_ptr,
    part_tok_ptr,
    accept_drafts_ptr,
    greedy_bonus_ptr,
    temp_ptr,
    prng_counter_ptr,
    bonus_out_ptr,
    out_tokens_ptr,
    commit_out_ptr,
    stride_vid_b,
    stride_vid_s,
    VERIFY_LEN: tl.constexpr,
    GAMMA: tl.constexpr,
    R_SPLITS: tl.constexpr,
    INCREMENT_COUNTER: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    temp = tl.load(temp_ptr + b).to(tl.float32)
    acc = tl.load(accept_drafts_ptr + b).to(tl.int32)
    greedy_tok = tl.load(greedy_bonus_ptr + b).to(tl.int64)
    if temp > 0.0:
        offs = tl.arange(0, R_SPLITS)
        scores = tl.load(part_score_ptr + b * R_SPLITS + offs)
        best_score = tl.max(scores, axis=0)
        win = tl.argmax(scores, axis=0)
        win_tok = tl.load(part_tok_ptr + b * R_SPLITS + win).to(tl.int64)
        bonus = tl.where(best_score > 0.0, win_tok, greedy_tok)
    else:
        bonus = greedy_tok

    _store_finalize_outputs(
        verify_ids_ptr,
        bonus_out_ptr,
        out_tokens_ptr,
        commit_out_ptr,
        b,
        acc,
        bonus,
        stride_vid_b,
        stride_vid_s,
        VERIFY_LEN,
        GAMMA,
    )

    if INCREMENT_COUNTER:
        if b == 0:
            tl.store(prng_counter_ptr, tl.load(prng_counter_ptr) + 1)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _tidar_greedy_accept_kernel(
    verify_ids_ptr,
    top1_ptr,
    accept_out_ptr,
    bonus_out_ptr,
    out_tokens_ptr,
    commit_out_ptr,
    stride_vid_b,
    stride_vid_s,
    stride_top1_b,
    verify_len,
    gamma,
):
    b = tl.program_id(0).to(tl.int64)
    acc = 0
    cont = 1
    for s in range(0, gamma):
        if cont == 1:
            dt = tl.load(verify_ids_ptr + b * stride_vid_b + (s + 1) * stride_vid_s).to(
                tl.int64
            )
            t1 = tl.load(top1_ptr + b * stride_top1_b + s).to(tl.int64)
            if dt == t1:
                acc += 1
            else:
                cont = 0
    bonus = tl.load(top1_ptr + b * stride_top1_b + acc).to(tl.int64)
    tl.store(accept_out_ptr + b, acc.to(tl.int32))
    tl.store(bonus_out_ptr + b, bonus)
    tl.store(commit_out_ptr + b, (acc + 1).to(tl.int32))
    for s in range(0, verify_len):
        dt_s = tl.load(
            verify_ids_ptr + b * stride_vid_b + (s + 1) * stride_vid_s,
            mask=s < gamma,
            other=0,
        ).to(tl.int64)
        tok = tl.where(s < acc, dt_s, tl.where(s == acc, bonus, tl.cast(0, tl.int64)))
        tl.store(out_tokens_ptr + b * verify_len + s, tok)


def _validate_tidar_reject_inputs(
    verify_ids: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: Optional[torch.Tensor],
    temperatures: Optional[torch.Tensor],
    all_greedy: bool,
    draft_temperature_scale: float,
    draft_logit_slots: Optional[torch.Tensor] = None,
    draft_q_stats: Optional[torch.Tensor] = None,
    uniform_accept: Optional[torch.Tensor] = None,
    uniform_final: Optional[torch.Tensor] = None,
) -> tuple[int, int, int, float, Optional[torch.Tensor]]:
    if verify_ids.ndim != 2:
        raise ValueError(
            f"verify_ids must be 2D [bs, verify_len], got shape={tuple(verify_ids.shape)}"
        )
    bs, verify_len = verify_ids.shape
    if verify_len < 2:
        raise ValueError(
            f"verify_ids must have verify_len >= 2 (gamma >= 1), got verify_len={verify_len}"
        )
    gamma = verify_len - 1
    if bs == 0:
        return 0, verify_len, gamma, 1.0, None
    if target_logits.ndim != 2 or target_logits.shape[0] != bs * verify_len:
        raise ValueError(
            f"target_logits must have shape {(bs * verify_len, target_logits.shape[-1] if target_logits.ndim >= 1 else 0)}, got {tuple(target_logits.shape)}"
        )
    vocab = target_logits.shape[-1]
    if vocab <= 0:
        raise ValueError(f"target_logits vocab dimension must be > 0, got {vocab}")
    if all_greedy:
        return bs, verify_len, gamma, 1.0, None
    if draft_logits is None or temperatures is None:
        raise ValueError(
            "draft_logits and temperatures are required when all_greedy=False"
        )
    d_scale = float(draft_temperature_scale)
    if not (d_scale > 0.0 and math.isfinite(d_scale)):
        raise ValueError(
            f"draft_temperature_scale must be finite and > 0, got {draft_temperature_scale}"
        )
    if temperatures.ndim > 2 or temperatures.numel() < bs:
        raise ValueError(
            f"temperatures must have at least {bs} elements, got shape={tuple(temperatures.shape)}"
        )
    temps = temperatures.reshape(-1)[:bs].to(torch.float32)
    if not verify_ids.is_cuda and not bool(torch.isfinite(temps).all().item()):
        raise ValueError("temperatures must be finite")
    if draft_logit_slots is not None:
        if (
            draft_logits.ndim != 3
            or draft_logits.shape[1] != gamma
            or draft_logits.shape[2] != vocab
        ):
            raise ValueError(
                f"draft_logits must have shape (*, {gamma}, {vocab}), got {tuple(draft_logits.shape)}"
            )
        if draft_logit_slots.shape != (bs,) or not draft_logit_slots.is_contiguous():
            raise ValueError(
                f"draft_logit_slots must be contiguous 1D of length {bs}, got {tuple(draft_logit_slots.shape)}"
            )
    elif draft_logits.shape != (bs, gamma, vocab):
        raise ValueError(
            f"draft_logits must have shape {(bs, gamma, vocab)}, got {tuple(draft_logits.shape)}"
        )
    if draft_q_stats is not None and (
        draft_q_stats.ndim != 3
        or draft_q_stats.shape[1] < gamma
        or draft_q_stats.shape[2] != 2
        or (draft_logit_slots is None and draft_q_stats.shape[0] < bs)
    ):
        raise ValueError(
            f"draft_q_stats must have shape ({f'>= {bs}' if draft_logit_slots is None else '*'}, >= {gamma}, 2), got {tuple(draft_q_stats.shape)}"
        )
    if uniform_accept is not None and (
        uniform_accept.ndim != 2
        or uniform_accept.shape[0] < bs
        or uniform_accept.shape[1] < gamma
    ):
        raise ValueError(
            f"uniform_accept must be 2D with shape >= {(bs, gamma)}, got {tuple(uniform_accept.shape)}"
        )
    if uniform_final is not None and (
        uniform_final.ndim != 1 or uniform_final.shape[0] < bs
    ):
        raise ValueError(
            f"uniform_final must be 1D with length >= {bs}, got {tuple(uniform_final.shape)}"
        )
    return bs, verify_len, gamma, d_scale, temps


def _empty_reject_outputs(
    verify_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
    return (
        empty_i32,
        torch.empty((0,), dtype=torch.int64, device=device),
        torch.empty((0, verify_len), dtype=torch.int64, device=device),
        empty_i32,
    )


def _tidar_reject_sample_torch(
    *,
    verify_ids: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: Optional[torch.Tensor],
    temperatures: Optional[torch.Tensor],
    all_greedy: bool,
    uniform_accept: Optional[torch.Tensor],
    uniform_final: Optional[torch.Tensor],
    draft_temperature_scale: float = 1.0,
    use_block_verification: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, verify_len, gamma, d_scale, temps = _validate_tidar_reject_inputs(
        verify_ids,
        target_logits,
        draft_logits,
        temperatures,
        all_greedy,
        draft_temperature_scale,
        uniform_accept=uniform_accept,
        uniform_final=uniform_final,
    )
    device = verify_ids.device
    if bs == 0:
        return _empty_reject_outputs(verify_len, device)
    t_logits = target_logits.view(bs, verify_len, -1)

    if all_greedy:
        top1 = torch.argmax(t_logits, dim=-1)
        draft_tokens = verify_ids[:, 1:]
        matches = draft_tokens == top1[:, :-1]
        accept_drafts = (
            matches.to(torch.int32).cumprod(dim=1).sum(dim=1).to(torch.int32)
        )
        bonus_tokens = top1.gather(1, accept_drafts.to(torch.int64)[:, None]).squeeze(1)
        out_tokens = BuildOutTokens.torch(
            draft_tokens=draft_tokens,
            correct_len=accept_drafts,
            bonus=bonus_tokens,
            verify_num_draft_tokens=verify_len,
            gamma=gamma,
        )
        return accept_drafts, bonus_tokens, out_tokens, accept_drafts + 1

    assert draft_logits is not None and temps is not None
    if uniform_accept is None:
        uniform_accept = torch.rand((bs, gamma), dtype=torch.float32, device=device)
    if uniform_final is None:
        uniform_final = torch.rand((bs,), dtype=torch.float32, device=device)
    uniform_accept = uniform_accept.clamp(_MIN_UNIFORM, _MAX_UNIFORM)
    uniform_final = uniform_final.clamp(_MIN_UNIFORM, _MAX_UNIFORM)

    accept_drafts = torch.zeros((bs,), dtype=torch.int32, device=device)
    bonus_tokens = torch.zeros((bs,), dtype=torch.int64, device=device)

    for b in range(bs):
        t = float(temps[b].item())
        if t <= 0.0:
            top1 = torch.argmax(t_logits[b], dim=-1)
            acc = 0
            for s in range(gamma):
                if int(verify_ids[b, s + 1].item()) == int(top1[s].item()):
                    acc += 1
                else:
                    break
            accept_drafts[b] = acc
            bonus_tokens[b] = top1[acc]
            continue

        t_q = t * d_scale
        rho_scale = 1.0
        if use_block_verification:
            p_list = [
                torch.softmax(t_logits[b, s].float() / t, dim=-1) for s in range(gamma)
            ]
            q_list = [
                torch.softmax(draft_logits[b, s].float() / t_q, dim=-1)
                for s in range(gamma)
            ]
            log_rhos: list[float] = []
            log_rho = 0.0
            for s in range(gamma):
                tok = int(verify_ids[b, s + 1].item())
                lp = torch.log_softmax(t_logits[b, s].float() / t, dim=-1)
                lq = torch.log_softmax(draft_logits[b, s].float() / t_q, dim=-1)
                log_rho = min(
                    0.0, log_rho + float(lp[tok].item()) - float(lq[tok].item())
                )
                log_rhos.append(log_rho)
            acc = 0
            for s in range(gamma):
                rho_s = math.exp(log_rhos[s])
                if s < gamma - 1:
                    r_next = float(
                        (rho_s * p_list[s + 1] - q_list[s + 1])
                        .clamp(min=0.0)
                        .sum()
                        .item()
                    )
                    denom = r_next + (1.0 - rho_s)
                    h = (r_next / denom) if denom > 0.0 else 1.0
                else:
                    h = rho_s
                if float(uniform_accept[b, s].item()) <= h:
                    acc = s + 1
            if 0 < acc < gamma:
                rho_scale = math.exp(log_rhos[acc - 1])
        else:
            acc = 0
            for s in range(gamma):
                tok = int(verify_ids[b, s + 1].item())
                log_p = torch.log_softmax(t_logits[b, s].float() / t, dim=-1)
                log_q = torch.log_softmax(draft_logits[b, s].float() / t_q, dim=-1)
                coin = float(uniform_accept[b, s].item())
                if (float(log_p[tok].item()) - float(log_q[tok].item())) >= math.log(
                    coin
                ):
                    acc += 1
                else:
                    break

        accept_drafts[b] = acc
        p_sel = torch.softmax(t_logits[b, acc].float() / t, dim=-1)
        if acc == gamma:
            weights = p_sel
        else:
            q_sel = torch.softmax(draft_logits[b, acc].float() / t_q, dim=-1)
            weights = (rho_scale * p_sel - q_sel).clamp(min=0.0)
        total = float(weights.sum().item())
        if total <= 0.0:
            bonus_tokens[b] = torch.argmax(t_logits[b, acc], dim=-1)
        else:
            cdf = torch.cumsum(weights, dim=0)
            cdf_end = cdf[-1]
            target_t = torch.minimum(
                uniform_final[b].to(cdf.dtype) * cdf_end,
                torch.nextafter(cdf_end, torch.zeros_like(cdf_end)),
            )
            idx = int(torch.searchsorted(cdf, target_t, right=True).item())
            nonzero = torch.nonzero(weights > 0, as_tuple=False)
            last_pos = int(nonzero[-1].item())
            bonus_tokens[b] = min(idx, last_pos)

    out_tokens = BuildOutTokens.torch(
        draft_tokens=verify_ids[:, 1:],
        correct_len=accept_drafts,
        bonus=bonus_tokens,
        verify_num_draft_tokens=verify_len,
        gamma=gamma,
    )
    return accept_drafts, bonus_tokens, out_tokens, accept_drafts + 1


def tidar_seeded_uniform(
    seeds: torch.Tensor,
    positions: torch.Tensor,
    num_cols: int,
    salt: int,
) -> torch.Tensor:
    """Deterministic float32 uniforms in (0, 1) keyed by (seed, position, col, salt)."""
    device = seeds.device
    cols = torch.arange(num_cols, dtype=torch.int64, device=device)[None, :]
    z = (
        seeds.to(torch.int64)[:, None]
        + (positions.to(torch.int64)[:, None] * (-7046029254386353131))
        + (cols * (-4658895280553007687))
        + int(salt)
    )
    z = (z ^ ((z >> 30) & 0x3FFFFFFFF)) * (-4658895280553007687)
    z = (z ^ ((z >> 27) & 0x1FFFFFFFFF)) * (-7723592293110705685)
    z = z ^ ((z >> 31) & 0x1FFFFFFFF)
    return (((z & 0xFFFFFF).to(torch.float32) + 0.5) * (1.0 / 16777216.0)).clamp(
        max=float.fromhex("0x1.fffffep-1")
    )


def _launch_row_stats(
    vocab_mod,
    use_cuda: bool,
    core: tuple,
    rows: int,
    dims: tuple,
    splits: int,
    has_slots: bool,
    compute_argmax: bool,
    use_pdl: bool,
    pdl_kwargs: dict,
) -> None:
    if use_cuda:
        vocab_mod.row_stats_argmax(
            *core, rows, *dims, splits, has_slots, compute_argmax
        )
        return
    blk = min(2048, triton.next_power_of_2(triton.cdiv(dims[0], splits)))
    _row_stats_argmax_kernel[(rows, splits)](
        *core,
        *dims,
        HAS_SLOTS=has_slots,
        COMPUTE_ARGMAX=compute_argmax,
        SPLITS=splits,
        BLOCK=blk,
        ENABLE_PDL=use_pdl,
        num_warps=4,
        num_stages=1,
        **pdl_kwargs,
    )


def tidar_reject_sample(
    *,
    verify_ids: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: Optional[torch.Tensor] = None,
    draft_logit_slots: Optional[torch.Tensor] = None,
    draft_q_stats: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
    all_greedy: bool = False,
    uniform_accept: Optional[torch.Tensor] = None,
    uniform_final: Optional[torch.Tensor] = None,
    sampling_seed: Optional[torch.Tensor] = None,
    seed_positions: Optional[torch.Tensor] = None,
    prng_counter: Optional[torch.Tensor] = None,
    prng_seed: int = 0x5EED,
    draft_temperature_scale: float = 1.0,
    use_block_verification: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Verify TiDAR draft chains and sample the next bonus or recovered token.

    Returns ``(accept_drafts, bonus_tokens, out_tokens, commit_lens)``.
    When ``draft_logit_slots`` is provided, ``draft_logits`` is indexed directly
    at ``draft_logits[draft_logit_slots[b], s, :]`` without copying the batch
    slice out of the pool. When ``draft_q_stats`` is provided, per-row draft
    softmax normalizers ``(m_q, z_q)`` are read directly without rescanning
    ``draft_logits``. When ``prng_counter`` supplies in-kernel draws, this
    call advances ``prng_counter`` by 1 before returning.
    """
    bs, verify_len, gamma, d_scale, temps = _validate_tidar_reject_inputs(
        verify_ids,
        target_logits,
        draft_logits,
        temperatures,
        all_greedy,
        draft_temperature_scale,
        draft_logit_slots,
        draft_q_stats,
        uniform_accept=uniform_accept,
        uniform_final=uniform_final,
    )
    if bs == 0:
        return _empty_reject_outputs(verify_len, verify_ids.device)

    if not all_greedy and sampling_seed is not None:
        pos = (
            seed_positions.reshape(-1)[:bs].to(verify_ids.device)
            if seed_positions is not None
            else torch.zeros((bs,), dtype=torch.int64, device=verify_ids.device)
        )
        seeds = sampling_seed.reshape(-1)[:bs].to(verify_ids.device)
        if uniform_accept is None:
            uniform_accept = tidar_seeded_uniform(
                seeds, pos, gamma, salt=0x2545F4914F6CDD1D
            )
        if uniform_final is None:
            uniform_final = tidar_seeded_uniform(
                seeds, pos, 1, salt=0x369DEA0F31A53F85
            ).squeeze(1)

    if not verify_ids.is_cuda:
        dl = (
            draft_logits[draft_logit_slots]
            if (draft_logits is not None and draft_logit_slots is not None)
            else draft_logits
        )
        return _tidar_reject_sample_torch(
            verify_ids=verify_ids,
            target_logits=target_logits,
            draft_logits=dl,
            temperatures=temperatures,
            all_greedy=all_greedy,
            uniform_accept=uniform_accept,
            uniform_final=uniform_final,
            draft_temperature_scale=draft_temperature_scale,
            use_block_verification=use_block_verification,
        )

    if all_greedy:
        top1 = sampling_argmax(target_logits).view(bs, verify_len)
        device = verify_ids.device
        accept_drafts = torch.empty((bs,), dtype=torch.int32, device=device)
        bonus_tokens = torch.empty((bs,), dtype=torch.int64, device=device)
        out_tokens = torch.empty((bs, verify_len), dtype=torch.int64, device=device)
        commit_lens = torch.empty((bs,), dtype=torch.int32, device=device)
        _tidar_greedy_accept_kernel[(bs,)](
            verify_ids,
            top1,
            accept_drafts,
            bonus_tokens,
            out_tokens,
            commit_lens,
            verify_ids.stride(0),
            verify_ids.stride(1),
            top1.stride(0),
            verify_len,
            gamma,
            num_warps=1,
        )
        return accept_drafts, bonus_tokens, out_tokens, commit_lens

    assert draft_logits is not None and temps is not None
    device = verify_ids.device
    vocab = target_logits.shape[-1]
    has_draft_slots = draft_logit_slots is not None
    has_draft_q_stats = draft_q_stats is not None
    if has_draft_q_stats and draft_q_stats.stride(-1) != 1:
        draft_q_stats = draft_q_stats.contiguous()
    if target_logits.stride(-1) != 1 or draft_logits.stride(-1) != 1:
        raise ValueError(
            "target_logits and draft_logits must be contiguous on vocab dim"
        )

    temps = temps.contiguous()
    q_temps = temps if d_scale == 1.0 else (temps * d_scale)
    use_pdl = _pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}

    use_exp_race = uniform_final is None and sampling_seed is None
    use_in_kernel_accept_prng = uniform_accept is None and prng_counter is not None
    if not use_in_kernel_accept_prng and uniform_accept is None:
        uniform_accept = torch.rand((bs, gamma), dtype=torch.float32, device=device)

    use_block_icdf = (
        use_block_verification
        and use_exp_race
        and gamma >= 2
        and torch.version.hip is None
    )

    p_rows = bs * verify_len
    q_rows = bs * gamma
    min_p_splits = _sm_balanced_splits(device, bs, 16) if use_block_icdf else 4
    p_splits = max(min_p_splits, _sm_balanced_splits(device, p_rows, 64))
    q_splits = max(4, _sm_balanced_splits(device, q_rows, 64))
    p_m = torch.empty((p_rows, p_splits), dtype=torch.float32, device=device)
    p_z = torch.empty((p_rows, p_splits), dtype=torch.float32, device=device)
    p_idx = torch.empty((p_rows, p_splits), dtype=torch.int32, device=device)
    accept_drafts = torch.empty((bs,), dtype=torch.int32, device=device)
    greedy_bonus = torch.empty((bs,), dtype=torch.int64, device=device)
    slots_arg = draft_logit_slots if has_draft_slots else greedy_bonus
    q_stats_arg = draft_q_stats if has_draft_q_stats else p_m
    qs_stride_b = draft_q_stats.stride(0) if has_draft_q_stats else 0
    qs_stride_s = draft_q_stats.stride(1) if has_draft_q_stats else 0

    use_cuda_p = _use_cuda_vocab_jit(target_logits)
    use_cuda_q = _use_cuda_vocab_jit(draft_logits)
    vocab_mod = _jit_tidar_reject_vocab(use_pdl) if (use_cuda_p or use_cuda_q) else None

    p_core = (target_logits, temps, p_m, p_z, p_idx, slots_arg)
    p_dims = (vocab, verify_len, 0, target_logits.stride(0))
    _launch_row_stats(
        vocab_mod,
        use_cuda_p,
        p_core,
        p_rows,
        p_dims,
        p_splits,
        False,
        True,
        use_pdl,
        pdl_kwargs,
    )
    if not has_draft_q_stats:
        q_m = torch.empty((q_rows, q_splits), dtype=torch.float32, device=device)
        q_z = torch.empty((q_rows, q_splits), dtype=torch.float32, device=device)
        q_src = draft_logits if has_draft_slots else draft_logits.reshape(q_rows, vocab)
        q_s0 = draft_logits.stride(0) if has_draft_slots else 0
        q_s1 = draft_logits.stride(1) if has_draft_slots else q_src.stride(0)
        q_core = (q_src, q_temps, q_m, q_z, p_idx, slots_arg)
        q_dims = (vocab, gamma, q_s0, q_s1)
        _launch_row_stats(
            vocab_mod,
            use_cuda_q,
            q_core,
            q_rows,
            q_dims,
            q_splits,
            has_draft_slots,
            False,
            use_pdl,
            pdl_kwargs,
        )
    else:
        q_m, q_z = p_m, p_z

    if prng_counter is not None:
        counter_arg = prng_counter
        increment_counter = True
    elif use_exp_race:
        counter_arg = torch.randint(0, 1 << 30, (1,), dtype=torch.int64, device=device)
        increment_counter = False
    else:
        counter_arg = greedy_bonus
        increment_counter = False

    ua_arg = uniform_accept if uniform_accept is not None else p_m
    ua_strides = uniform_accept.stride() if uniform_accept is not None else (0, 0)
    block_g = max(1, triton.next_power_of_2(gamma))
    seed_i32 = int(prng_seed) & 0x7FFFFFFF
    res_base = (target_logits, draft_logits, slots_arg, temps, d_scale)
    res_stats = (p_m, p_z, p_idx, q_m, q_z, p_idx, q_stats_arg)
    dl_strides = (
        target_logits.stride(0),
        draft_logits.stride(0),
        draft_logits.stride(1),
    )
    res_strides = (*dl_strides, qs_stride_b, qs_stride_s)
    common_kw = dict(
        VERIFY_LEN=verify_len,
        GAMMA=gamma,
        ENABLE_PDL=use_pdl,
        **pdl_kwargs,
    )
    accept_kw = dict(
        HAS_DRAFT_SLOTS=has_draft_slots,
        HAS_DRAFT_Q_STATS=has_draft_q_stats,
        USE_IN_KERNEL_PRNG=use_in_kernel_accept_prng,
        P_SPLITS=p_splits,
        Q_SPLITS=q_splits,
        num_warps=1,
        **common_kw,
    )

    if use_block_verification:
        p_lse = torch.empty((p_rows, 2), dtype=torch.float32, device=device)
        q_lse = torch.empty((q_rows, 2), dtype=torch.float32, device=device)
        cum_log_rho = torch.empty((q_rows,), dtype=torch.float32, device=device)
        p_argmax = torch.empty((p_rows,), dtype=torch.int32, device=device)
        rho_scale_buf = torch.empty((bs,), dtype=torch.float32, device=device)
        m_rows = bs * max(0, gamma - 1)
        use_need_mass = m_rows > 0 and torch.version.hip is None
        need_mass_buf = torch.empty(
            (m_rows if use_need_mass else 1,), dtype=torch.uint8, device=device
        )
        block_g_accept = (
            max(1, triton.next_power_of_2(gamma + 1)) if use_block_icdf else block_g
        )
        _tidar_block_rho_kernel[(bs,)](
            verify_ids,
            *res_base,
            *res_stats,
            p_lse,
            q_lse,
            cum_log_rho,
            p_argmax,
            accept_drafts,
            greedy_bonus,
            rho_scale_buf,
            need_mass_buf,
            ua_arg,
            counter_arg,
            seed_i32,
            *verify_ids.stride(),
            *res_strides,
            *ua_strides,
            HAS_NEED_MASS=use_need_mass,
            BLOCK_G=block_g_accept,
            **accept_kw,
        )
        m_splits = max(8, _sm_balanced_splits(device, max(1, m_rows), 64))
        blk_args = (*res_base, p_lse, q_lse, cum_log_rho, need_mass_buf)
        m_block = min(2048, triton.next_power_of_2(triton.cdiv(vocab, m_splits)))
        blk_kw = dict(
            HAS_DRAFT_SLOTS=has_draft_slots,
            HAS_NEED_MASS=use_need_mass,
            M_SPLITS=m_splits,
            BLOCK=m_block,
            **common_kw,
        )
        cuda_tail = (
            vocab,
            *dl_strides,
            verify_len,
            gamma,
            m_splits,
            has_draft_slots,
            use_need_mass,
        )
        if m_rows > 0:
            part_mass = torch.empty(
                (m_rows, m_splits), dtype=torch.float32, device=device
            )
            if use_cuda_p and use_cuda_q:
                vocab_mod.block_residual_mass(part_mass, *blk_args, m_rows, *cuda_tail)
            else:
                _tidar_block_residual_kernel[(m_rows, m_splits)](
                    part_mass,
                    part_mass,
                    accept_drafts,
                    *blk_args,
                    vocab,
                    *dl_strides,
                    IS_SEL0=False,
                    num_warps=4 if torch.version.hip is not None else 8,
                    num_stages=1 if torch.version.hip is not None else 3,
                    **blk_kw,
                )
        else:
            part_mass = p_m
        u_final_buf = (
            torch.empty((bs,), dtype=torch.float32, device=device)
            if use_block_icdf
            else rho_scale_buf
        )
        _tidar_block_accept_kernel[(bs,)](
            temps,
            ua_arg,
            counter_arg,
            seed_i32,
            cum_log_rho,
            part_mass,
            need_mass_buf,
            p_argmax,
            accept_drafts,
            greedy_bonus,
            rho_scale_buf,
            u_final_buf,
            *ua_strides,
            HAS_NEED_MASS=use_need_mass,
            USE_IN_KERNEL_PRNG=use_in_kernel_accept_prng,
            M_SPLITS=m_splits,
            BLOCK_G=block_g_accept,
            EMIT_U_FINAL=use_block_icdf,
            num_warps=1,
            **common_kw,
        )
        if use_block_icdf:
            # Reuse part_mass for computed 1 <= sel < gamma rows and compute any
            # missing sel == 0 or pruned exact-rho == 1 selected row here.
            part_sel0 = torch.empty((bs, m_splits), dtype=torch.float32, device=device)
            if use_cuda_p and use_cuda_q:
                vocab_mod.block_residual_part_sel0(
                    part_sel0, part_mass, accept_drafts, *blk_args, bs, *cuda_tail
                )
            else:
                _tidar_block_residual_kernel[(bs, m_splits)](
                    part_sel0,
                    part_mass,
                    accept_drafts,
                    *blk_args,
                    vocab,
                    *dl_strides,
                    IS_SEL0=True,
                    num_warps=8,
                    num_stages=3,
                    **blk_kw,
                )
            bonus_tokens, out_tokens, commit_lens = (
                torch.empty((bs,), dtype=torch.int64, device=device),
                torch.empty((bs, verify_len), dtype=torch.int64, device=device),
                torch.empty((bs,), dtype=torch.int32, device=device),
            )
            s_grid = max(m_splits, p_splits)
            icdf_block = min(
                2048,
                triton.next_power_of_2(triton.cdiv(vocab, min(m_splits, p_splits))),
            )
            _tidar_block_icdf_sample_finalize_kernel[(bs, s_grid)](
                verify_ids,
                part_mass,
                part_sel0,
                p_m,
                p_z,
                p_lse,
                q_lse,
                cum_log_rho,
                accept_drafts,
                greedy_bonus,
                u_final_buf,
                *res_base,
                counter_arg,
                bonus_tokens,
                out_tokens,
                commit_lens,
                vocab,
                *verify_ids.stride(),
                *dl_strides,
                HAS_DRAFT_SLOTS=has_draft_slots,
                P_SPLITS=p_splits,
                M_SPLITS=m_splits,
                BLOCK=icdf_block,
                INCREMENT_COUNTER=increment_counter,
                num_warps=8,
                num_stages=3,
                **common_kw,
            )
            return accept_drafts, bonus_tokens, out_tokens, commit_lens
        has_rho_scale, rho_scale_arg = True, rho_scale_buf
    else:
        _tidar_accept_kernel[(bs,)](
            verify_ids,
            *res_base,
            ua_arg,
            counter_arg,
            seed_i32,
            *res_stats,
            accept_drafts,
            greedy_bonus,
            *verify_ids.stride(),
            *res_strides,
            *ua_strides,
            BLOCK_G=block_g,
            **accept_kw,
        )
        has_rho_scale, rho_scale_arg = False, p_m

    res_kw = dict(
        HAS_DRAFT_SLOTS=has_draft_slots,
        HAS_DRAFT_Q_STATS=has_draft_q_stats,
        HAS_RHO_SCALE=has_rho_scale,
        VERIFY_LEN=verify_len,
        GAMMA=gamma,
        P_SPLITS=p_splits,
        Q_SPLITS=q_splits,
    )
    if use_exp_race:
        r_splits = max(
            8,
            _sm_balanced_splits(
                device,
                bs,
                128,
                target_ctas_per_sm=8 if torch.version.hip is not None else 2,
            ),
        )
        r_block = min(1024, triton.next_power_of_2(triton.cdiv(vocab, r_splits)))
        part_score = torch.empty((bs, r_splits), dtype=torch.float32, device=device)
        part_tok = torch.empty((bs, r_splits), dtype=torch.int32, device=device)
        bonus_tokens = torch.empty((bs,), dtype=torch.int64, device=device)
        out_tokens = torch.empty((bs, verify_len), dtype=torch.int64, device=device)
        commit_lens = torch.empty((bs,), dtype=torch.int32, device=device)
        _tidar_residual_exp_race_part_kernel[(bs, r_splits)](
            part_score,
            part_tok,
            accept_drafts,
            rho_scale_arg,
            *res_base,
            counter_arg,
            seed_i32,
            *res_stats,
            vocab,
            *res_strides,
            R_SPLITS=r_splits,
            BLOCK=r_block,
            ENABLE_PDL=use_pdl,
            num_warps=8,
            **res_kw,
            **pdl_kwargs,
        )
        _tidar_residual_finalize_out_kernel[(bs,)](
            verify_ids,
            part_score,
            part_tok,
            accept_drafts,
            greedy_bonus,
            temps,
            counter_arg,
            bonus_tokens,
            out_tokens,
            commit_lens,
            *verify_ids.stride(),
            VERIFY_LEN=verify_len,
            GAMMA=gamma,
            R_SPLITS=r_splits,
            INCREMENT_COUNTER=increment_counter,
            ENABLE_PDL=use_pdl,
            num_warps=1,
            **pdl_kwargs,
        )
        return accept_drafts, bonus_tokens, out_tokens, commit_lens

    part = torch.empty((bs, SPLITS), dtype=torch.float32, device=device)
    block = min(4096, triton.next_power_of_2(triton.cdiv(vocab, SPLITS)))
    _tidar_residual_part_kernel[(bs, SPLITS)](
        part,
        accept_drafts,
        rho_scale_arg,
        *res_base,
        *res_stats,
        vocab,
        *res_strides,
        SPLITS=SPLITS,
        BLOCK=block,
        num_warps=8,
        **res_kw,
    )
    bonus_tokens = greedy_bonus.clone()
    _tidar_residual_sample_kernel[(bs, SPLITS)](
        bonus_tokens,
        greedy_bonus,
        part,
        accept_drafts,
        rho_scale_arg,
        uniform_final,
        *res_base,
        *res_stats,
        vocab,
        *res_strides,
        uniform_final.stride(0),
        SPLITS=SPLITS,
        BLOCK=block,
        num_warps=8,
        **res_kw,
    )
    if use_in_kernel_accept_prng:
        prng_counter.add_(1)
    out_tokens = BuildOutTokens.execute(
        draft_tokens=verify_ids[:, 1:].contiguous(),
        correct_len=accept_drafts,
        bonus=bonus_tokens,
        verify_num_draft_tokens=verify_len,
        gamma=gamma,
    )
    return accept_drafts, bonus_tokens, out_tokens, accept_drafts + 1


@triton.jit
def _tidar_prepare_sf_step_kernel(
    anchor_ptr,
    draft_pool_ptr,
    req_idx_ptr,
    seq_lens_ptr,
    req_to_token_ptr,
    pos_offsets_ptr,
    verify_ids_ptr,
    packed_ids_ptr,
    packed_pos_ptr,
    packed_locs_ptr,
    s_anc,
    s_ri,
    s_sl,
    s_dp_r,
    s_rtt_r,
    mask_token_id,
    VERIFY_LEN: tl.constexpr,
    FORWARD_WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    SKIP_MASK_KV_LOCS: tl.constexpr = False,
):
    b = tl.program_id(0)
    w = tl.arange(0, BLOCK_W)
    wmask = w < FORWARD_WIDTH

    req_idx = tl.load(req_idx_ptr + b * s_ri).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + b * s_sl).to(tl.int64)
    anchor = tl.load(anchor_ptr + b * s_anc).to(tl.int64)

    draft_col = tl.maximum(w - 1, 0)
    draft_tok = tl.load(
        draft_pool_ptr + req_idx * s_dp_r + draft_col,
        mask=(w >= 1) & (w < VERIFY_LEN),
        other=0,
    ).to(tl.int64)
    tok = tl.where(
        w == 0,
        anchor,
        tl.where(w < VERIFY_LEN, draft_tok, mask_token_id),
    )

    tl.store(verify_ids_ptr + b * VERIFY_LEN + w, tok, mask=w < VERIFY_LEN)
    tl.store(packed_ids_ptr + b * FORWARD_WIDTH + w, tok, mask=wmask)

    pos_off = tl.load(pos_offsets_ptr + w, mask=wmask, other=0).to(tl.int64)
    tl.store(packed_pos_ptr + b * FORWARD_WIDTH + w, seq_len + pos_off, mask=wmask)

    slot_pos = seq_len + w.to(tl.int64)
    loc_mask = (w < VERIFY_LEN) if SKIP_MASK_KV_LOCS else wmask
    loc = tl.load(
        req_to_token_ptr + req_idx * s_rtt_r + slot_pos,
        mask=loc_mask,
        other=0,
    ).to(tl.int64)
    tl.store(packed_locs_ptr + b * FORWARD_WIDTH + w, loc, mask=wmask)


def tidar_prepare_sf_step(
    *,
    anchor_tokens: torch.Tensor,
    draft_tokens_pool: torch.Tensor,
    req_pool_indices: torch.Tensor,
    committed_seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    sf_pos_offsets: torch.Tensor,
    mask_token_id: int,
    verify_len: int,
    forward_width: int,
    skip_mask_kv_locs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble per-step SF decode inputs in a single CUDA kernel launch."""
    bs = committed_seq_lens.shape[0]
    device = committed_seq_lens.device
    verify_ids = torch.empty((bs, verify_len), dtype=torch.int64, device=device)
    packed_input_ids = torch.empty(
        (bs, forward_width), dtype=torch.int64, device=device
    )
    packed_positions = torch.empty(
        (bs, forward_width), dtype=torch.int64, device=device
    )
    packed_locs = torch.empty((bs, forward_width), dtype=torch.int64, device=device)
    if bs == 0:
        return verify_ids, packed_input_ids, packed_positions, packed_locs
    if not committed_seq_lens.is_cuda:
        req_idx = req_pool_indices.to(torch.int64)
        anchor = anchor_tokens.reshape(bs).to(torch.int64)
        prev_drafts = draft_tokens_pool[req_idx]
        verify_ids = torch.cat((anchor[:, None], prev_drafts), dim=1)
        packed_input_ids.fill_(mask_token_id)
        packed_input_ids[:, :verify_len] = verify_ids
        seq_i64 = committed_seq_lens.to(torch.int64)[:, None]
        packed_positions = seq_i64 + sf_pos_offsets[None, :]
        if skip_mask_kv_locs:
            packed_locs.zero_()
            v_pos = (
                seq_i64
                + torch.arange(verify_len, dtype=torch.int64, device=device)[None, :]
            )
            packed_locs[:, :verify_len] = req_to_token[req_idx[:, None], v_pos].to(
                torch.int64
            )
        else:
            slot_pos = (
                seq_i64
                + torch.arange(forward_width, dtype=torch.int64, device=device)[None, :]
            )
            packed_locs = req_to_token[req_idx[:, None], slot_pos].to(torch.int64)
        return verify_ids, packed_input_ids, packed_positions, packed_locs

    anchor_1d = anchor_tokens.reshape(bs)
    req_idx_1d = req_pool_indices.reshape(bs)
    seq_lens_1d = committed_seq_lens.reshape(bs)
    sf_pos_1d = sf_pos_offsets.contiguous()
    if draft_tokens_pool.stride(1) != 1:
        draft_tokens_pool = draft_tokens_pool.contiguous()
    if req_to_token.stride(1) != 1:
        req_to_token = req_to_token.contiguous()

    block_w = triton.next_power_of_2(forward_width)
    _tidar_prepare_sf_step_kernel[(bs,)](
        anchor_1d,
        draft_tokens_pool,
        req_idx_1d,
        seq_lens_1d,
        req_to_token,
        sf_pos_1d,
        verify_ids,
        packed_input_ids,
        packed_positions,
        packed_locs,
        anchor_1d.stride(0),
        req_idx_1d.stride(0),
        seq_lens_1d.stride(0),
        draft_tokens_pool.stride(0),
        req_to_token.stride(0),
        int(mask_token_id),
        VERIFY_LEN=verify_len,
        FORWARD_WIDTH=forward_width,
        BLOCK_W=block_w,
        SKIP_MASK_KV_LOCS=skip_mask_kv_locs,
        num_warps=2,
    )
    return verify_ids, packed_input_ids, packed_positions, packed_locs


@triton.jit
def _tidar_prepare_tf_step_kernel(
    anchor_ptr,
    req_idx_ptr,
    seq_lens_ptr,
    req_to_token_ptr,
    draft_ids_ptr,
    draft_pos_ptr,
    draft_locs_ptr,
    verify_locs_ptr,
    s_anc,
    s_ri,
    s_sl,
    s_rtt_r,
    mask_token_id,
    VERIFY_LEN: tl.constexpr,
    DRAFT_WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    SKIP_MASK_KV_LOCS: tl.constexpr = False,
):
    b = tl.program_id(0)
    w = tl.arange(0, BLOCK_W)
    wmask = w < DRAFT_WIDTH
    vmask = w < VERIFY_LEN

    req_idx = tl.load(req_idx_ptr + b * s_ri).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + b * s_sl).to(tl.int64)
    anchor = tl.load(anchor_ptr + b * s_anc).to(tl.int64)

    tok = tl.where(w == 0, anchor, mask_token_id)
    tl.store(draft_ids_ptr + b * DRAFT_WIDTH + w, tok, mask=wmask)

    pos = seq_len + w.to(tl.int64)
    tl.store(draft_pos_ptr + b * DRAFT_WIDTH + w, pos, mask=wmask)

    need_loc = vmask if SKIP_MASK_KV_LOCS else (wmask | vmask)
    loc = tl.load(
        req_to_token_ptr + req_idx * s_rtt_r + pos,
        mask=need_loc,
        other=0,
    ).to(tl.int64)
    tl.store(verify_locs_ptr + b * VERIFY_LEN + w, loc, mask=vmask)
    draft_loc = tl.where(w == 0, loc, 0) if SKIP_MASK_KV_LOCS else loc
    tl.store(draft_locs_ptr + b * DRAFT_WIDTH + w, draft_loc, mask=wmask)


def tidar_prepare_tf_step(
    *,
    anchor_tokens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    committed_seq_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    mask_token_id: int,
    verify_len: int,
    draft_width: int,
    skip_mask_kv_locs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble TF Pass 1 draft inputs and Pass 2 KV locs in one kernel launch."""
    bs = committed_seq_lens.shape[0]
    device = committed_seq_lens.device
    draft_input_ids = torch.empty((bs, draft_width), dtype=torch.int64, device=device)
    draft_positions = torch.empty((bs, draft_width), dtype=torch.int64, device=device)
    draft_locs = torch.empty((bs, draft_width), dtype=torch.int64, device=device)
    verify_locs = torch.empty((bs, verify_len), dtype=torch.int64, device=device)
    if bs == 0:
        return draft_input_ids, draft_positions, draft_locs, verify_locs
    if not committed_seq_lens.is_cuda:
        req_idx = req_pool_indices.reshape(bs).to(torch.int64)
        anchor = anchor_tokens.reshape(bs).to(torch.int64)
        draft_input_ids.fill_(mask_token_id)
        draft_input_ids[:, 0] = anchor
        seq_i64 = committed_seq_lens.reshape(bs).to(torch.int64)[:, None]
        offs = torch.arange(
            max(draft_width, verify_len), dtype=torch.int64, device=device
        )[None, :]
        draft_positions = seq_i64 + offs[:, :draft_width]
        verify_pos = seq_i64 + offs[:, :verify_len]
        verify_locs = req_to_token[req_idx[:, None], verify_pos].to(torch.int64)
        if skip_mask_kv_locs:
            draft_locs.zero_()
            draft_locs[:, 0] = verify_locs[:, 0]
        else:
            draft_locs = req_to_token[req_idx[:, None], draft_positions].to(torch.int64)
        return draft_input_ids, draft_positions, draft_locs, verify_locs

    anchor_1d = anchor_tokens.reshape(bs)
    req_idx_1d = req_pool_indices.reshape(bs)
    seq_lens_1d = committed_seq_lens.reshape(bs)
    if req_to_token.stride(1) != 1:
        req_to_token = req_to_token.contiguous()

    block_w = triton.next_power_of_2(max(draft_width, verify_len))
    _tidar_prepare_tf_step_kernel[(bs,)](
        anchor_1d,
        req_idx_1d,
        seq_lens_1d,
        req_to_token,
        draft_input_ids,
        draft_positions,
        draft_locs,
        verify_locs,
        anchor_1d.stride(0),
        req_idx_1d.stride(0),
        seq_lens_1d.stride(0),
        req_to_token.stride(0),
        int(mask_token_id),
        VERIFY_LEN=verify_len,
        DRAFT_WIDTH=draft_width,
        BLOCK_W=block_w,
        SKIP_MASK_KV_LOCS=skip_mask_kv_locs,
        num_warps=2,
    )
    return draft_input_ids, draft_positions, draft_locs, verify_locs


@triton.jit
def _tidar_gather_canvas_kernel(
    canvas_ptr,
    accept_ptr,
    out_ptr,
    s_c_b,
    s_c_r,
    s_c_h,
    s_acc,
    s_o_r,
    s_o_h,
    hidden_size,
    LEVELS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GAMMA: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // GAMMA
    s = pid - b * GAMMA
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()

    acc = tl.load(accept_ptr + b.to(tl.int64) * s_acc).to(tl.int64)
    level = tl.minimum(acc, LEVELS - 1)
    row_in_lvl = tl.minimum(acc - level + 1 + s, BLOCK_SIZE - 1)
    src_base = (
        canvas_ptr + b.to(tl.int64) * s_c_b + (level * BLOCK_SIZE + row_in_lvl) * s_c_r
    )
    dst_base = out_ptr + pid.to(tl.int64) * s_o_r

    for h0 in range(0, hidden_size, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        hmask = h < hidden_size
        val = tl.load(src_base + h.to(tl.int64) * s_c_h, mask=hmask, other=0.0)
        tl.store(dst_base + h.to(tl.int64) * s_o_h, val, mask=hmask)


def tidar_gather_canvas(
    *,
    canvas_hs: torch.Tensor,
    accept_drafts: torch.Tensor,
    levels: int,
    block_size: int,
    gamma: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather ``[bs * gamma, hidden_size]`` shifted pre-draft canvas states."""
    bs = accept_drafts.shape[0]
    canvas_len = levels * block_size
    hidden_size = canvas_hs.shape[-1]
    if out is None:
        out = torch.empty(
            (bs * gamma, hidden_size), dtype=canvas_hs.dtype, device=canvas_hs.device
        )
    if bs == 0:
        return out
    if not canvas_hs.is_cuda:
        acc = accept_drafts.to(torch.int64)
        lvl = acc.clamp(max=levels - 1)
        g_off = torch.arange(gamma, dtype=torch.int64, device=canvas_hs.device)[None, :]
        row_in_lvl = ((acc - lvl + 1)[:, None] + g_off).clamp(max=block_size - 1)
        idx = lvl[:, None] * block_size + row_in_lvl
        rows = torch.arange(bs, dtype=torch.int64, device=canvas_hs.device)[:, None]
        c_3d = (
            canvas_hs
            if canvas_hs.ndim == 3
            else canvas_hs.view(bs, canvas_len, hidden_size)
        )
        res = c_3d[rows, idx].reshape(bs * gamma, hidden_size)
        out.copy_(res)
        return out

    if canvas_hs.ndim == 3:
        s_c_b = canvas_hs.stride(0)
        s_c_r = canvas_hs.stride(1)
        s_c_h = canvas_hs.stride(2)
        c_ptr = canvas_hs
    elif canvas_hs.ndim == 2:
        s_c_b = canvas_len * canvas_hs.stride(0)
        s_c_r = canvas_hs.stride(0)
        s_c_h = canvas_hs.stride(1)
        c_ptr = canvas_hs
    else:
        c_flat = canvas_hs.reshape(bs * canvas_len, hidden_size)
        s_c_b = canvas_len * c_flat.stride(0)
        s_c_r = c_flat.stride(0)
        s_c_h = c_flat.stride(1)
        c_ptr = c_flat

    use_pdl = _pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    block_h = min(1024, triton.next_power_of_2(hidden_size))
    _tidar_gather_canvas_kernel[(bs * gamma,)](
        c_ptr,
        accept_drafts,
        out,
        s_c_b,
        s_c_r,
        s_c_h,
        accept_drafts.stride(0),
        out.stride(0),
        out.stride(1),
        hidden_size,
        LEVELS=levels,
        BLOCK_SIZE=block_size,
        GAMMA=gamma,
        BLOCK_H=block_h,
        ENABLE_PDL=use_pdl,
        num_warps=4,
        **pdl_kwargs,
    )
    return out


@triton.jit
def _markov_bf16_sample_part_kernel(
    base_ptr,
    bias_ptr,
    corr_ptr,
    corr_slots_ptr,
    temp_ptr,
    prng_counter_ptr,
    prng_seed,
    step_idx,
    part_score_ptr,
    part_tok_ptr,
    part_m_ptr,
    part_z_ptr,
    s_base_b,
    s_base_v,
    s_bias_b,
    s_bias_v,
    s_corr_b,
    s_corr_s,
    s_corr_v,
    s_slots,
    s_temp,
    vocab,
    bias_scale,
    HAS_BASE: tl.constexpr,
    SCALE_BIAS: tl.constexpr,
    WRITE_CORR: tl.constexpr,
    HAS_CORR_SLOTS: tl.constexpr,
    COMPUTE_Q_STATS: tl.constexpr,
    ALL_GREEDY: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    if WRITE_CORR:
        c_slot = (
            tl.load(corr_slots_ptr + b.to(tl.int64) * s_slots).to(tl.int64)
            if HAS_CORR_SLOTS
            else b.to(tl.int64)
        )
        corr_row = corr_ptr + c_slot * s_corr_b + tl.cast(step_idx, tl.int64) * s_corr_s
    if not ALL_GREEDY:
        temp = tl.load(temp_ptr + b.to(tl.int64) * s_temp).to(tl.float32)
        is_sampled = temp > 0.0
        eff_temp = tl.where(SCALE_BIAS and not HAS_BASE, temp * bias_scale, temp)
        inv_t = tl.where(is_sampled, 1.0 / eff_temp, 1.0)
        ctr = tl.load(prng_counter_ptr).to(tl.int32)
        seed_b = (
            prng_seed
            ^ (ctr * _MIX_CTR)
            ^ (b.to(tl.int32) * _MIX_BATCH)
            ^ (tl.cast(step_idx, tl.int32) * _MIX_STEP)
        )
    else:
        inv_t = 1.0

    chunk = tl.cdiv(vocab, SPLITS)
    start = s * chunk
    end = tl.minimum(start + chunk, vocab)
    best_score = -float("inf")
    best_tok = start
    m_acc = -float("inf")
    z_acc = 0.0
    bias_row = bias_ptr + b.to(tl.int64) * s_bias_b
    base_row = base_ptr + b.to(tl.int64) * s_base_b if HAS_BASE else bias_row
    out_ty = bias_ptr.dtype.element_ty

    for v0 in range(start, end, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        offs64 = offs.to(tl.int64)
        mask = offs < end
        bias_v = tl.load(bias_row + offs64 * s_bias_v, mask=mask, other=0.0).to(
            tl.float32
        )
        if HAS_BASE:
            base_v = tl.load(base_row + offs64 * s_base_v, mask=mask, other=0.0).to(
                tl.float32
            )
            lg_bf16 = (base_v + bias_v).to(out_ty)
        elif SCALE_BIAS and not ALL_GREEDY:
            lg_bf16 = tl.where(is_sampled, bias_v * bias_scale, bias_v).to(out_ty)
        else:
            lg_bf16 = bias_v.to(out_ty)
        if WRITE_CORR and not ALL_GREEDY:
            if is_sampled:
                tl.store(
                    corr_row + offs64 * s_corr_v,
                    lg_bf16,
                    mask=mask,
                    eviction_policy="evict_first",
                )
        x = lg_bf16.to(tl.float32) * inv_t
        x = tl.where(mask, x, -float("inf"))
        if not ALL_GREEDY:
            if is_sampled:
                tile_m = tl.max(x, axis=0)
                m_new = tl.maximum(m_acc, tile_m)
                has_finite = m_new > -float("inf")
                dm = tl.where(m_acc == m_new, 0.0, m_acc - m_new)
                best_score = tl.where(
                    (m_acc > -float("inf")) & (best_score > -float("inf")),
                    best_score + dm,
                    -float("inf"),
                )
                if COMPUTE_Q_STATS:
                    scale_prev = tl.where(
                        m_acc > -float("inf"), tl.math.exp2(dm * _LOG2E), 0.0
                    )
                    dx = tl.where(x == m_new, 0.0, x - m_new)
                    z_acc = z_acc * scale_prev + tl.sum(
                        tl.where(mask & has_finite, tl.math.exp2(dx * _LOG2E), 0.0),
                        axis=0,
                    )
                m_acc = m_new
                u = tl.rand(seed_b, offs, n_rounds=7)
                u = tl.minimum(tl.maximum(u, 1e-10), _MAX_UNIFORM_TL)
                xc = tl.where(x == m_acc, 0.0, x - m_acc)
                score = tl.where(
                    mask, xc - tl.math.log2(-tl.math.log2(u)) * _LN2, -float("inf")
                )
            else:
                score = x
        else:
            score = x
        tile_max = tl.max(score, axis=0)
        if tile_max > best_score:
            best_score = tile_max
            best_tok = v0 + tl.argmax(score, axis=0)

    out_off = b * SPLITS + s
    tl.store(part_score_ptr + out_off, best_score)
    tl.store(part_tok_ptr + out_off, best_tok.to(tl.int32))
    if not ALL_GREEDY:
        tl.store(part_m_ptr + out_off, m_acc)
    if COMPUTE_Q_STATS:
        tl.store(part_z_ptr + out_off, z_acc)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _markov_bf16_sample_reduce_kernel(
    part_score_ptr,
    part_tok_ptr,
    part_m_ptr,
    part_z_ptr,
    corr_slots_ptr,
    temp_ptr,
    tok_out_ptr,
    q_stats_ptr,
    prng_counter_ptr,
    step_idx,
    s_qs_b,
    s_qs_s,
    s_qs_e,
    s_slots,
    s_temp,
    HAS_CORR_SLOTS: tl.constexpr,
    COMPUTE_Q_STATS: tl.constexpr,
    ALL_GREEDY: tl.constexpr,
    SPLITS: tl.constexpr,
    INCREMENT_COUNTER: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    offs = tl.arange(0, SPLITS)
    base = b * SPLITS + offs
    scores = tl.load(part_score_ptr + base)
    if not ALL_GREEDY:
        temp = tl.load(temp_ptr + b * s_temp).to(tl.float32)
        if temp > 0.0:
            ms = tl.load(part_m_ptr + base)
            m_max = tl.max(ms, axis=0)
            dm = tl.where(ms == m_max, 0.0, ms - m_max)
            adj = tl.where(
                (ms > -float("inf")) & (scores > -float("inf")),
                scores + dm,
                -float("inf"),
            )
            win = tl.argmax(adj, axis=0)
            if COMPUTE_Q_STATS:
                zs = tl.load(part_z_ptr + base)
                z_sum = tl.sum(
                    tl.where(ms > -float("inf"), zs * tl.exp(dm), 0.0), axis=0
                )
                c_slot = (
                    tl.load(corr_slots_ptr + b * s_slots).to(tl.int64)
                    if HAS_CORR_SLOTS
                    else b
                )
                qs_off = c_slot * s_qs_b + tl.cast(step_idx, tl.int64) * s_qs_s
                tl.store(q_stats_ptr + qs_off, m_max)
                tl.store(q_stats_ptr + qs_off + s_qs_e, z_sum)
        else:
            win = tl.argmax(scores, axis=0)
    else:
        win = tl.argmax(scores, axis=0)
    tok = tl.load(part_tok_ptr + b * SPLITS + win).to(tl.int64)
    tl.store(tok_out_ptr + b, tok)

    if INCREMENT_COUNTER:
        if b == 0:
            tl.store(prng_counter_ptr, tl.load(prng_counter_ptr) + 1)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _is_aligned_bf16(t: torch.Tensor, ndim: int) -> bool:
    return (
        t.dtype == torch.bfloat16
        and t.ndim == ndim
        and t.stride(-1) == 1
        and all(t.stride(i) % 8 == 0 for i in range(ndim - 1))
        and t.data_ptr() % 16 == 0
    )


def _try_markov_bf16_sample_part_cuda(
    *,
    base_step: Optional[torch.Tensor],
    bias_step: torch.Tensor,
    corrected_out: Optional[torch.Tensor],
    corrected_slots: Optional[torch.Tensor],
    temps: Optional[torch.Tensor],
    prng_counter: torch.Tensor,
    part_score: torch.Tensor,
    part_tok: torch.Tensor,
    part_m: torch.Tensor,
    part_z: torch.Tensor,
    step_idx: int,
    prng_seed: int,
    splits: int,
    compute_q_stats: bool,
    all_greedy: bool,
    bias_scale: float,
    use_pdl: bool,
) -> bool:
    has_base = base_step is not None
    write_corr = (not all_greedy) and (corrected_out is not None)
    has_corr_slots = corrected_slots is not None
    if (
        torch.version.hip is not None
        or not bias_step.is_cuda
        or not _is_aligned_bf16(bias_step, 2)
        or (has_base and not _is_aligned_bf16(base_step, 2))
        or (write_corr and not _is_aligned_bf16(corrected_out, 3))
        or (
            not all_greedy
            and (
                temps is None
                or temps.dtype != torch.float32
                or not temps.is_contiguous()
                or prng_counter.dtype not in (torch.int32, torch.int64)
            )
        )
        or (
            has_corr_slots
            and (
                corrected_slots.dtype not in (torch.int32, torch.int64)
                or not corrected_slots.is_contiguous()
            )
        )
    ):
        return False
    bs, vocab = int(bias_step.shape[0]), int(bias_step.shape[1])
    _jit_tidar_reject_vocab(use_pdl).markov_bf16_sample_part(
        base_step if has_base else bias_step,
        bias_step,
        corrected_out if write_corr else bias_step,
        corrected_slots if has_corr_slots else part_tok,
        temps if temps is not None else part_score,
        prng_counter,
        part_score,
        part_tok,
        part_m,
        part_z,
        bs,
        vocab,
        splits,
        step_idx,
        prng_seed,
        float(bias_scale),
        int(base_step.stride(0)) if has_base else 0,
        int(bias_step.stride(0)),
        int(corrected_out.stride(0)) if write_corr else 0,
        int(corrected_out.stride(1)) if write_corr else 0,
        has_base,
        write_corr,
        has_corr_slots,
        compute_q_stats,
        all_greedy,
    )
    return True


def markov_bf16_sample_step(
    *,
    base_step: Optional[torch.Tensor],
    bias_step: torch.Tensor,
    step_idx: int,
    temps: Optional[torch.Tensor],
    all_greedy: bool,
    corrected_out: Optional[torch.Tensor] = None,
    corrected_slots: Optional[torch.Tensor] = None,
    q_stats_out: Optional[torch.Tensor] = None,
    prng_counter: Optional[torch.Tensor] = None,
    prng_seed: int = 0x5EED,
    bias_scale: float = 1.0,
) -> torch.Tensor:
    """Fused BF16 Markov logit add, indirect pool store, q_stats, and sampling."""
    if bias_step.ndim != 2:
        raise ValueError(
            f"bias_step must be 2D (bs, vocab), got shape {tuple(bias_step.shape)}"
        )
    bs, vocab = bias_step.shape
    if not all_greedy:
        if (
            temps is None
            or temps.ndim not in (1, 2)
            or (temps.ndim == 2 and 1 not in temps.shape)
            or temps.numel() < bs
        ):
            raise ValueError(
                f"temps must be a 1D or singleton-2D tensor with at least {bs} elements when all_greedy=False"
            )
        if temps.ndim == 2:
            temps = temps.squeeze(0 if temps.shape[0] == 1 else 1)
        temps = temps[:bs]
    if step_idx < 0:
        raise ValueError(f"step_idx must be >= 0, got {step_idx}")
    if base_step is not None and base_step.shape != (bs, vocab):
        raise ValueError(
            f"base_step must have shape {(bs, vocab)}, got {tuple(base_step.shape)}"
        )
    has_base = base_step is not None
    write_corr = (not all_greedy) and (corrected_out is not None)
    compute_q_stats = (not all_greedy) and (q_stats_out is not None)
    has_corr_slots = corrected_slots is not None
    if has_corr_slots and (
        corrected_slots.ndim != 1
        or corrected_slots.shape[0] != bs
        or not corrected_slots.is_contiguous()
        or corrected_slots.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            f"corrected_slots must be contiguous 1D int32/int64 of length {bs}, got shape={tuple(corrected_slots.shape)} dtype={corrected_slots.dtype}"
        )
    if write_corr:
        if (
            corrected_out.ndim != 3
            or step_idx >= corrected_out.shape[1]
            or corrected_out.shape[2] != vocab
            or (not has_corr_slots and corrected_out.shape[0] < bs)
        ):
            raise ValueError(
                f"corrected_out shape {tuple(corrected_out.shape)} is incompatible with bs={bs}, step_idx={step_idx}, vocab={vocab}"
            )
    if compute_q_stats:
        if (
            q_stats_out.ndim != 3
            or step_idx >= q_stats_out.shape[1]
            or q_stats_out.shape[2] != 2
            or (not has_corr_slots and q_stats_out.shape[0] < bs)
        ):
            raise ValueError(
                f"q_stats_out shape {tuple(q_stats_out.shape)} is incompatible with bs={bs}, step_idx={step_idx}"
            )

    device = bias_step.device
    splits = _sm_balanced_splits(
        device,
        bs,
        128,
        target_ctas_per_sm=8,
    )
    block = min(1024, triton.next_power_of_2(triton.cdiv(vocab, splits)))
    part_score = torch.empty((bs, splits), dtype=torch.float32, device=device)
    part_tok = torch.empty((bs, splits), dtype=torch.int32, device=device)
    tok_out = torch.empty((bs,), dtype=torch.int64, device=device)
    part_m = (
        torch.empty((bs, splits), dtype=torch.float32, device=device)
        if not all_greedy
        else part_score
    )
    part_z = (
        torch.empty((bs, splits), dtype=torch.float32, device=device)
        if compute_q_stats
        else part_score
    )

    if prng_counter is not None:
        counter_arg = prng_counter
        inc_counter = True
    elif not all_greedy:
        counter_arg = torch.randint(0, 1 << 30, (1,), dtype=torch.int64, device=device)
        inc_counter = False
    else:
        counter_arg = tok_out
        inc_counter = False

    use_pdl = _pdl_enabled()
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    temp_arg = temps if temps is not None else part_score
    slots_arg = corrected_slots if has_corr_slots else tok_out
    corr_arg = corrected_out if write_corr else bias_step
    qs_arg = q_stats_out if compute_q_stats else part_score
    seed_i32 = int(prng_seed) & 0x7FFFFFFF

    if not _try_markov_bf16_sample_part_cuda(
        base_step=base_step,
        bias_step=bias_step,
        corrected_out=corrected_out if write_corr else None,
        corrected_slots=corrected_slots if has_corr_slots else None,
        temps=temps,
        prng_counter=counter_arg,
        part_score=part_score,
        part_tok=part_tok,
        part_m=part_m,
        part_z=part_z,
        step_idx=step_idx,
        prng_seed=seed_i32,
        splits=splits,
        compute_q_stats=compute_q_stats,
        all_greedy=all_greedy,
        bias_scale=bias_scale,
        use_pdl=use_pdl,
    ):
        _markov_bf16_sample_part_kernel[(bs, splits)](
            base_step if has_base else bias_step,
            bias_step,
            corr_arg,
            slots_arg,
            temp_arg,
            counter_arg,
            seed_i32,
            step_idx,
            part_score,
            part_tok,
            part_m,
            part_z,
            *(base_step.stride() if has_base else (0, 0)),
            *bias_step.stride(),
            *(corrected_out.stride() if write_corr else (0, 0, 0)),
            corrected_slots.stride(0) if has_corr_slots else 0,
            temps.stride(0) if temps is not None else 0,
            vocab,
            float(bias_scale),
            HAS_BASE=has_base,
            SCALE_BIAS=(not has_base) and (float(bias_scale) != 1.0),
            WRITE_CORR=write_corr,
            HAS_CORR_SLOTS=has_corr_slots,
            COMPUTE_Q_STATS=compute_q_stats,
            ALL_GREEDY=all_greedy,
            SPLITS=splits,
            BLOCK=block,
            ENABLE_PDL=use_pdl,
            num_warps=4,
            **pdl_kwargs,
        )
    _markov_bf16_sample_reduce_kernel[(bs,)](
        part_score,
        part_tok,
        part_m,
        part_z,
        slots_arg,
        temp_arg,
        tok_out,
        qs_arg,
        counter_arg,
        step_idx,
        *(q_stats_out.stride() if compute_q_stats else (0, 0, 0)),
        corrected_slots.stride(0) if has_corr_slots else 0,
        temps.stride(0) if temps is not None else 0,
        HAS_CORR_SLOTS=has_corr_slots,
        COMPUTE_Q_STATS=compute_q_stats,
        ALL_GREEDY=all_greedy,
        SPLITS=splits,
        INCREMENT_COUNTER=inc_counter,
        ENABLE_PDL=use_pdl,
        num_warps=1,
        **pdl_kwargs,
    )
    return tok_out
