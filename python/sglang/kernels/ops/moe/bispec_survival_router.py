# SPDX-License-Identifier: Apache-2.0
"""BiSpec survival-aware expert selection router and cross-layer budget schedules.

Implements deterministic fixed-point survival-weighted demand aggregation across
TP ranks, O(log E) bitonic expert-pool selection, and zero-leakage in-pool Top-K
routing for narrow-view filter passes.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


def build_survival_expert_schedule(
    *,
    num_layers: int,
    num_experts: int,
    top_k: int,
    avg_budget: float,
    min_budget: int | None = None,
    max_budget: int | None = None,
) -> list[int]:
    """Compute a tri-modal survival-weighted expert budget B_l per MoE layer."""
    if num_layers <= 0:
        return []
    if avg_budget <= 0 or avg_budget >= num_experts:
        return [num_experts] * num_layers

    b_min = max(
        top_k, min_budget if min_budget is not None else int(round(avg_budget * 0.65))
    )
    b_max = min(
        num_experts,
        max(
            b_min,
            max_budget if max_budget is not None else int(round(avg_budget * 1.80)),
        ),
    )
    if num_layers == 1:
        return [max(b_min, min(b_max, int(round(avg_budget))))]

    mid_center = max(1.0, (num_layers // 2) - 1.0)
    raw_weights: list[float] = []
    for layer_idx in range(num_layers):
        x = layer_idx / float(num_layers - 1)
        head = 0.42 * math.exp(-layer_idx / 2.2)
        mid = 0.14 * math.exp(-0.5 * ((layer_idx - mid_center) / 3.0) ** 2)
        tail = 0.65 * (x**5.0)
        raw_weights.append(0.76 + head + mid + tail)

    mean_w = sum(raw_weights) / float(num_layers)
    scale = avg_budget / max(mean_w, 1e-9)
    return [max(b_min, min(b_max, int(round(w * scale)))) for w in raw_weights]


@triton.jit
def _fp32_to_ordered_i64(x):
    """Order-preserving IEEE-754 float32 -> unsigned 32-bit key in non-negative int64."""
    xc = tl.where(x == 0.0, 0.0, x)
    u = xc.to(tl.int32, bitcast=True)
    ord_i32 = tl.where(u < 0, ~u, u ^ (-2147483648))
    return ord_i32.to(tl.int64) & 0xFFFFFFFF


@triton.jit
def _ordered_i64_to_fp32(ord_i64):
    """Exact inverse of _fp32_to_ordered_i64."""
    ord_i32 = (ord_i64 & 0xFFFFFFFF).to(tl.int32)
    orig_u = tl.where(ord_i32 >= 0, ~ord_i32, ord_i32 ^ (-2147483648))
    return orig_u.to(tl.float32, bitcast=True)


@triton.jit
def _stable_log_sigmoid_f64(x):
    """Overflow/underflow-free FP64 log(sigmoid(x)) = -softplus(-x)."""
    x64 = x.to(tl.float64)
    neg_abs_x = -tl.abs(x64)
    softplus_neg = tl.log(1.0 + tl.exp(neg_abs_x))
    return tl.minimum(x64, 0.0) - softplus_neg


@triton.jit
def _survival_pass1_demand_kernel(
    logits_ptr,
    bias_ptr,
    exact_mask_ptr,
    node_weight_ptr,
    pool_mask_ptr,
    demand_i64_ptr,
    c_orig_ptr,
    out_w_ptr,
    out_id_ptr,
    stride_rn,
    stride_wn,
    stride_in,
    routed_scale,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DO_VOTE: tl.constexpr,
    NEED_CORIG: tl.constexpr,
    NORMALIZE: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    is_exact = tl.load(exact_mask_ptr + pid) != 0
    if (not is_exact) and (not DO_VOTE) and (not NEED_CORIG):
        return

    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < TOP_K

    x = tl.load(
        logits_ptr + pid * stride_rn + e_offs, mask=e_mask, other=-float("inf")
    ).to(tl.float32)
    if USE_SIGMOID:
        row_max_f64 = 0.0
        denom_f64 = 1.0
        if HAS_BIAS:
            probs = tl.where(e_mask, tl.sigmoid(x), 0.0)
            bias = tl.load(bias_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
            sel_key = tl.where(e_mask, probs + bias, -float("inf"))
        else:
            sel_key = tl.where(e_mask, x, -float("inf"))
    else:
        if HAS_BIAS or (not NORMALIZE):
            row_max_f64 = tl.max(x, axis=0).to(tl.float64)
            ex_f64 = tl.where(e_mask, tl.exp(x.to(tl.float64) - row_max_f64), 0.0)
            denom_f64 = tl.maximum(tl.sum(ex_f64, axis=0), 1e-300)
        else:
            row_max_f64 = 0.0
            denom_f64 = 1.0
        if HAS_BIAS:
            probs = (ex_f64 / denom_f64).to(tl.float32)
            bias = tl.load(bias_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
            sel_key = tl.where(e_mask, probs + bias, -float("inf"))
        else:
            sel_key = tl.where(e_mask, x, -float("inf"))

    i_vec = tl.zeros((BLOCK_K,), dtype=tl.int32)
    top_x = tl.full((BLOCK_K,), -float("inf"), dtype=tl.float32)
    picked_mask = tl.zeros((BLOCK_E,), dtype=tl.int1)

    if (not HAS_BIAS) and (E <= 65535) and (BLOCK_E >= BLOCK_K):
        # Unbiased fast path: sort directly by signed-order-preserving raw logit
        # key, breaking ties toward lowest expert id. Padded lanes carry -1.
        ord_key = _fp32_to_ordered_i64(tl.where(e_mask, x, -float("inf")))
        key_i64 = tl.where(e_mask, (ord_key << 16) | (E - 1 - e_offs).to(tl.int64), -1)
        sk = tl.sort(key_i64, descending=True)
        k_th = tl.sum(
            tl.where(e_offs == (TOP_K - 1), sk, tl.zeros((BLOCK_E,), dtype=tl.int64)),
            axis=0,
        )
        picked_mask = e_mask & (key_i64 >= k_th)
        sk_2d = tl.reshape(sk, (BLOCK_E // BLOCK_K, BLOCK_K))
        r_offs = tl.arange(0, BLOCK_E // BLOCK_K)[:, None]
        top_keys = tl.sum(
            tl.where(
                r_offs == 0,
                sk_2d,
                tl.zeros((BLOCK_E // BLOCK_K, BLOCK_K), dtype=tl.int64),
            ),
            axis=0,
        )
        valid_k = k_mask & (top_keys >= 0)
        i_vec = tl.where(valid_k, (E - 1 - (top_keys & 0xFFFF)).to(tl.int32), 0)
        top_x = tl.where(valid_k, _ordered_i64_to_fp32(top_keys >> 16), -float("inf"))
    else:
        # Biased (or BLOCK_E < BLOCK_K) selection breaks equal sel_key ties by
        # raw logit before expert id so underflowing rounded probs (e.g. [0, -201,
        # -200] with equal bias) preserve exact mathematical ordering.
        avail = e_mask
        for k in tl.static_range(TOP_K):
            cur_key = tl.where(avail, sel_key, -float("inf"))
            max_key = tl.max(cur_key, axis=0)
            tied = avail & (cur_key == max_key)
            cur_x = tl.where(tied, x, -float("inf"))
            _, idx = tl.max(cur_x, axis=0, return_indices=True)
            hit_tied = tl.sum(tl.where((e_offs == idx) & tied, 1, 0), axis=0) > 0
            fb_tied = tl.min(tl.where(tied, e_offs, E), axis=0)
            fb_avail = tl.min(tl.where(avail, e_offs, E), axis=0)
            chosen_idx = tl.where(
                hit_tied & (idx < E),
                idx,
                tl.where(fb_tied < E, fb_tied, fb_avail),
            )
            valid_pick = chosen_idx < E
            is_idx = (e_offs == chosen_idx) & valid_pick
            i_vec = tl.where(k_offs == k, tl.where(valid_pick, chosen_idx, 0), i_vec)
            avail = avail & (~is_idx)
            picked_mask = picked_mask | is_idx
        top_x = tl.load(
            logits_ptr + pid * stride_rn + i_vec.to(tl.int64),
            mask=k_mask & (i_vec >= 0) & (i_vec < E),
            other=-float("inf"),
        ).to(tl.float32)

    # Compute selected-max FP64 log-domain proportions unconditionally for both
    # sigmoid and softmax, keep routed_scale in log-domain before exp (preventing
    # irreversible underflow like 2^120 * sigmoid(-110) ~= 2.245e-12), and store
    # log(c_orig) in c_orig_ptr so Pass 3 avoids both underflow and overflow.
    valid_sel = k_mask & (i_vec >= 0) & (i_vec < E)
    if USE_SIGMOID:
        sel_log = tl.where(
            valid_sel & (top_x > -float("inf")),
            _stable_log_sigmoid_f64(top_x),
            -float("inf"),
        )
    else:
        sel_log = tl.where(valid_sel, top_x.to(tl.float64), -float("inf"))
    sel_max = tl.max(sel_log, axis=0)
    sel_has_finite = sel_max > -float("inf")
    fb_ex = tl.where(
        valid_sel & sel_has_finite,
        tl.exp(tl.where(valid_sel & sel_has_finite, sel_log - sel_max, -float("inf"))),
        0.0,
    )
    fb_sum = tl.sum(fb_ex, axis=0)
    has_mass = sel_has_finite & (fb_sum > 0.0)
    safe_fb_sum = tl.where(has_mass, fb_sum, 1.0)
    fb_norm = tl.where(has_mass, fb_ex / safe_fb_sum, 0.0)
    safe_sel_max = tl.where(has_mass, sel_max, 0.0)
    safe_row_max = tl.where(has_mass, row_max_f64, 0.0)
    log_denom = (
        0.0 if (USE_SIGMOID or (NORMALIZE and (not HAS_BIAS))) else tl.log(denom_f64)
    )
    if USE_SIGMOID:
        log_c_orig = tl.where(
            has_mass, safe_sel_max + tl.log(safe_fb_sum), -float("inf")
        )
    else:
        log_c_orig = tl.where(
            has_mass,
            tl.minimum(
                (safe_sel_max - safe_row_max) + tl.log(safe_fb_sum) - log_denom,
                0.0,
            ),
            -float("inf"),
        )

    if is_exact:
        tl.atomic_or(pool_mask_ptr + e_offs, 1, mask=picked_mask & e_mask)
        if APPLY_SCALE:
            sc_f64 = tl.full((), routed_scale, dtype=tl.float64)
            abs_sc = tl.abs(sc_f64)
            has_sc = abs_sc > 0.0
            sc_sign = tl.where(sc_f64 < 0.0, -1.0, tl.where(sc_f64 > 0.0, 1.0, 0.0))
            log_sc = tl.log(tl.where(has_sc, abs_sc, 1.0))
        else:
            has_sc = True
            sc_sign = 1.0
            log_sc = 0.0
        if NORMALIZE:
            if APPLY_SCALE:
                slot_ok = valid_sel & has_mass & has_sc & (sel_log > -float("inf"))
                log_w = tl.where(
                    slot_ok,
                    (sel_log - safe_sel_max) - tl.log(safe_fb_sum) + log_sc,
                    -float("inf"),
                )
                w_out = tl.where(slot_ok, sc_sign * tl.exp(log_w), 0.0).to(tl.float32)
            else:
                w_out = fb_norm.to(tl.float32)
        else:
            slot_ok = valid_sel & has_sc & (sel_log > -float("inf"))
            if USE_SIGMOID:
                slot_log = sel_log
            else:
                slot_log = tl.minimum((sel_log - row_max_f64) - log_denom, 0.0)
            log_w = tl.where(slot_ok, slot_log + log_sc, -float("inf"))
            w_out = tl.where(slot_ok, sc_sign * tl.exp(log_w), 0.0).to(tl.float32)
        tl.store(out_w_ptr + pid * stride_wn + k_offs, w_out, mask=k_mask)
        tl.store(out_id_ptr + pid * stride_in + k_offs, i_vec, mask=k_mask)
    else:
        if NEED_CORIG:
            tl.store(c_orig_ptr + pid, log_c_orig.to(tl.float32))
        if DO_VOTE:
            nw = tl.load(node_weight_ptr + pid).to(tl.float32)
            if nw > 0.0:
                w_norm = fb_norm.to(tl.float32)
                # Associative Q18 fixed-point int64 demand prevents aggregate overflow.
                dem_i64 = tl.minimum(
                    tl.maximum((nw * w_norm * 262144.0 + 0.5).to(tl.int64), 0),
                    1 << 24,
                )
                tl.atomic_add(
                    demand_i64_ptr + i_vec,
                    dem_i64,
                    mask=k_mask & (i_vec >= 0) & (i_vec < E),
                )


@triton.jit
def _survival_pass2_select_pool_kernel(
    core_mask_ptr,
    pool_mask_ptr,
    demand_i64_ptr,
    b_target,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    RESET_CORE: tl.constexpr,
):
    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    in_core = tl.load(core_mask_ptr + e_offs, mask=e_mask, other=0) != 0
    if RESET_CORE:
        tl.store(core_mask_ptr + e_offs, 0, mask=e_mask)
    core_cnt = tl.sum(in_core.to(tl.int32), axis=0)

    dem = tl.load(demand_i64_ptr + e_offs, mask=e_mask, other=0).to(tl.int64)
    # Reset demand buffer in place for the next forward pass.
    tl.store(demand_i64_ptr + e_offs, 0, mask=e_mask)

    # Exact-anchor rows always retain their uncompressed top-k experts (soft budget
    # lower-bounded by the anchor union); remaining budget is clamped to positive demand.
    cand_valid = e_mask & (~in_core) & (dem > 0)
    n_pos_cand = tl.sum(cand_valid.to(tl.int32), axis=0)
    eff_budget = tl.minimum(tl.maximum(0, b_target - core_cnt), n_pos_cand)
    dem_capped = tl.minimum(dem, (1 << 46) - 1)
    key = tl.where(
        cand_valid,
        (dem_capped << 16) | (E - 1 - e_offs).to(tl.int64),
        -1,
    )
    sorted_keys = tl.sort(key, descending=True)
    kth_idx = tl.minimum(tl.maximum(eff_budget - 1, 0), BLOCK_E - 1)
    thresh = tl.sum(
        tl.where(e_offs == kth_idx, sorted_keys, tl.zeros((BLOCK_E,), dtype=tl.int64)),
        axis=0,
    )
    selected = (eff_budget > 0) & cand_valid & (key >= thresh) & (thresh >= 0)
    raw_pool = in_core | selected
    # Guarantee a deterministic, nonempty, budget-respecting fallback pool when
    # both exact anchors and positive Q18 votes are empty (e.g. tiny node_weights
    # rounding to 0) so Pass 3 never widens beyond target_budget or pool_mask_buf.
    pool_empty = tl.sum(raw_pool.to(tl.int32), axis=0) == 0
    fb_cnt = tl.minimum(tl.maximum(b_target, 1), E)
    fallback_pool = e_mask & (e_offs < fb_cnt)
    final_pool = tl.where(pool_empty, fallback_pool, raw_pool).to(tl.int32)
    tl.store(pool_mask_ptr + e_offs, final_pool, mask=e_mask)


@triton.jit
def _survival_pass3_in_pool_route_kernel(
    logits_ptr,
    bias_ptr,
    exact_mask_ptr,
    pool_mask_ptr,
    c_orig_ptr,
    out_w_ptr,
    out_id_ptr,
    stride_rn,
    stride_wn,
    stride_in,
    routed_scale,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    K_ACTIVE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NORMALIZE: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    DROP_INACTIVE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if tl.load(exact_mask_ptr + pid) != 0:
        return

    e_offs = tl.arange(0, BLOCK_E)
    e_mask = e_offs < E
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < TOP_K

    in_pool = tl.load(pool_mask_ptr + e_offs, mask=e_mask, other=0) != 0
    # Fallback to all experts if pool is unexpectedly empty.
    any_pool = tl.sum(in_pool.to(tl.int32), axis=0) > 0
    eff_pool = tl.where(any_pool, in_pool, e_mask)

    x = tl.load(
        logits_ptr + pid * stride_rn + e_offs, mask=e_mask, other=-float("inf")
    ).to(tl.float32)
    pool_x = tl.where(eff_pool, x, -float("inf"))

    if USE_SIGMOID:
        if HAS_BIAS:
            probs = tl.where(e_mask, tl.sigmoid(x), 0.0)
            bias = tl.load(bias_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
            sel_key = tl.where(eff_pool, probs + bias, -float("inf"))
        else:
            sel_key = pool_x
    else:
        if HAS_BIAS:
            row_max_f64 = tl.max(x, axis=0).to(tl.float64)
            ex_f64 = tl.where(e_mask, tl.exp(x.to(tl.float64) - row_max_f64), 0.0)
            denom_f64 = tl.maximum(tl.sum(ex_f64, axis=0), 1e-300)
            probs = (ex_f64 / denom_f64).to(tl.float32)
            bias = tl.load(bias_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
            sel_key = tl.where(eff_pool, probs + bias, -float("inf"))
        else:
            sel_key = pool_x

    top_x_p3 = tl.full((BLOCK_K,), -float("inf"), dtype=tl.float32)
    i_vec = tl.full((BLOCK_K,), -1 if DROP_INACTIVE else 0, dtype=tl.int32)
    valid_pick_vec = tl.zeros((BLOCK_K,), dtype=tl.int1)

    if (not HAS_BIAS) and (not USE_SIGMOID) and (E <= 65535) and (BLOCK_E >= BLOCK_K):
        # Sort by signed-order-preserving raw logit key rather than rounded softmax
        # probabilities so tiny logit gaps (e.g. [0, 2^-30]) preserve exact ranking.
        ord_x = _fp32_to_ordered_i64(pool_x)
        key_i64 = tl.where(eff_pool, (ord_x << 16) | (E - 1 - e_offs).to(tl.int64), -1)
        sk = tl.sort(key_i64, descending=True)
        sk_2d = tl.reshape(sk, (BLOCK_E // BLOCK_K, BLOCK_K))
        r_offs = tl.arange(0, BLOCK_E // BLOCK_K)[:, None]
        top_keys = tl.sum(
            tl.where(
                r_offs == 0,
                sk_2d,
                tl.zeros((BLOCK_E // BLOCK_K, BLOCK_K), dtype=tl.int64),
            ),
            axis=0,
        )
        valid_pick_vec = (top_keys >= 0) & (k_offs < K_ACTIVE)
        ids = (E - 1 - (top_keys & 0xFFFF)).to(tl.int32)
        top_x_p3 = tl.where(
            valid_pick_vec, _ordered_i64_to_fp32(top_keys >> 16), -float("inf")
        )
        i_vec = tl.where(valid_pick_vec, ids, -1 if DROP_INACTIVE else 0)
    else:
        avail = eff_pool
        for k in tl.static_range(K_ACTIVE):
            cur_key = tl.where(avail, sel_key, -float("inf"))
            max_key = tl.max(cur_key, axis=0)
            tied = avail & (cur_key == max_key)
            cur_x = tl.where(tied, x, -float("inf"))
            _, idx = tl.max(cur_x, axis=0, return_indices=True)
            hit_tied = tl.sum(tl.where((e_offs == idx) & tied, 1, 0), axis=0) > 0
            fb_tied = tl.min(tl.where(tied, e_offs, E), axis=0)
            fb_avail = tl.min(tl.where(avail, e_offs, E), axis=0)
            chosen_idx = tl.where(
                hit_tied & (idx < E),
                idx,
                tl.where(fb_tied < E, fb_tied, fb_avail),
            )
            step_valid = chosen_idx < E
            is_idx = (e_offs == chosen_idx) & step_valid
            chosen_id = tl.where(step_valid, chosen_idx, -1 if DROP_INACTIVE else 0)
            i_vec = tl.where(k_offs == k, chosen_id, i_vec)
            valid_pick_vec = tl.where(k_offs == k, step_valid, valid_pick_vec)
            avail = avail & (~is_idx)
        top_x_p3 = tl.load(
            logits_ptr + pid * stride_rn + i_vec.to(tl.int64),
            mask=valid_pick_vec & (i_vec >= 0) & (i_vec < E),
            other=-float("inf"),
        ).to(tl.float32)

    # Preserve valid_pick_vec so placeholder ID 0 slots (when pool_size < K_ACTIVE
    # and DROP_INACTIVE=False) never receive positive weight, and evaluate both
    # normalization and routed_scale/c_orig restoration in FP64 log-domain.
    valid_p3 = valid_pick_vec & (k_offs < K_ACTIVE) & (i_vec >= 0) & (i_vec < E)
    if USE_SIGMOID:
        sel_log_p3 = tl.where(
            valid_p3 & (top_x_p3 > -float("inf")),
            _stable_log_sigmoid_f64(top_x_p3),
            -float("inf"),
        )
    else:
        sel_log_p3 = tl.where(valid_p3, top_x_p3.to(tl.float64), -float("inf"))
    sel_max_p3 = tl.max(sel_log_p3, axis=0)
    sel_fin_p3 = sel_max_p3 > -float("inf")
    fb_sel_ex = tl.where(
        valid_p3 & sel_fin_p3,
        tl.exp(tl.where(valid_p3 & sel_fin_p3, sel_log_p3 - sel_max_p3, -float("inf"))),
        0.0,
    )
    fb_sel_sum = tl.sum(fb_sel_ex, axis=0)
    has_p3 = sel_fin_p3 & (fb_sel_sum > 0.0)
    safe_p3_sum = tl.where(has_p3, fb_sel_sum, 1.0)
    if NORMALIZE and (not APPLY_SCALE):
        w_out = tl.where(has_p3, fb_sel_ex / safe_p3_sum, 0.0).to(tl.float32)
    else:
        if APPLY_SCALE:
            sc_f64 = tl.full((), routed_scale, dtype=tl.float64)
            abs_sc = tl.abs(sc_f64)
            has_sc = abs_sc > 0.0
            sc_sign = tl.where(sc_f64 < 0.0, -1.0, tl.where(sc_f64 > 0.0, 1.0, 0.0))
            log_sc = tl.log(tl.where(has_sc, abs_sc, 1.0))
        else:
            has_sc = True
            sc_sign = 1.0
            log_sc = 0.0
        log_c = 0.0 if NORMALIZE else tl.load(c_orig_ptr + pid).to(tl.float64)
        has_c = True if NORMALIZE else (log_c > -float("inf"))
        slot_ok = valid_p3 & has_p3 & has_c & has_sc & (sel_log_p3 > -float("inf"))
        safe_sel_max_p3 = tl.where(has_p3, sel_max_p3, 0.0)
        log_w = tl.where(
            slot_ok,
            (sel_log_p3 - safe_sel_max_p3) - tl.log(safe_p3_sum) + log_c + log_sc,
            -float("inf"),
        )
        w_out = tl.where(slot_ok, sc_sign * tl.exp(log_w), 0.0).to(tl.float32)

    tl.store(out_w_ptr + pid * stride_wn + k_offs, w_out, mask=k_mask)
    tl.store(out_id_ptr + pid * stride_in + k_offs, i_vec, mask=k_mask)


_MAX_SURVIVAL_EXPERTS = 65535


def _tensor_byte_span(t: torch.Tensor) -> Optional[tuple[int, int]]:
    if t.numel() == 0:
        return None
    elem_bytes = t.element_size()
    base = t.untyped_storage().data_ptr()
    start = t.storage_offset() * elem_bytes
    lo = start
    hi = start
    for size, stride in zip(t.shape, t.stride()):
        if size > 1:
            delta = (size - 1) * stride * elem_bytes
            if delta >= 0:
                hi += delta
            else:
                lo += delta
    return base + lo, base + hi + elem_bytes


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    sa = _tensor_byte_span(a)
    sb = _tensor_byte_span(b)
    if sa is None or sb is None:
        return False
    return sa[0] < sb[1] and sb[0] < sa[1]


def _validate_1d_scratch_buf(
    buf: torch.Tensor,
    name: str,
    min_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if (
        buf.ndim != 1
        or buf.shape[0] < min_len
        or buf.dtype != dtype
        or buf.device != device
        or not buf.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be a contiguous 1D {dtype} tensor on {device} "
            f"with length >= {min_len}, got shape={tuple(buf.shape)}, "
            f"dtype={buf.dtype}, device={buf.device}, stride={buf.stride()}"
        )


def _normalize_1d_readonly_buf(
    buf: torch.Tensor,
    name: str,
    min_len: int,
    device: torch.device,
) -> torch.Tensor:
    if buf.ndim != 1 or buf.shape[0] < min_len or buf.device != device:
        raise ValueError(
            f"{name} must be a 1D tensor on {device} with length >= {min_len}, "
            f"got shape={tuple(buf.shape)}, device={buf.device}"
        )
    return buf if buf.is_contiguous() else buf.contiguous()


def _validate_survival_out_buf(
    buf: Optional[torch.Tensor],
    name: str,
    num_tokens: int,
    top_k: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if buf is None:
        return torch.empty((num_tokens, top_k), dtype=dtype, device=device)
    if (
        buf.ndim != 2
        or buf.shape[0] < num_tokens
        or buf.shape[1] != top_k
        or buf.dtype != dtype
        or buf.device != device
        or buf.stride(1) != 1
        or (buf.shape[0] > 1 and buf.stride(0) != top_k)
    ):
        raise ValueError(
            f"{name} must be a contiguous 2D {dtype} tensor on router_logits.device "
            f"with shape (>={num_tokens}, {top_k}) and non-overlapping row stride {top_k}, "
            f"got shape={tuple(buf.shape)}, dtype={buf.dtype}, "
            f"device={buf.device}, stride={buf.stride()}"
        )
    return buf if buf.shape[0] == num_tokens else buf[:num_tokens]


def bispec_survival_route(
    router_logits: torch.Tensor,
    *,
    node_weights: torch.Tensor,
    exact_mask: torch.Tensor,
    pool_mask_buf: torch.Tensor,
    demand_buf: torch.Tensor,
    c_orig_buf: torch.Tensor,
    target_budget: int,
    top_k: int,
    k_active: int = 0,
    renormalize: bool = True,
    scoring_func: str = "softmax",
    correction_bias: Optional[torch.Tensor] = None,
    routed_scaling_factor: Optional[float] = None,
    apply_routed_scaling_factor_on_output: bool = False,
    core_mask_buf: Optional[torch.Tensor] = None,
    reset_buffers: bool = True,
    out_weights: Optional[torch.Tensor] = None,
    out_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select an expert pool of soft size ``target_budget`` and route within that pool.

    Rows with ``exact_mask != 0`` unconditionally retain their exact uncompressed top-k
    experts, so ``target_budget`` is a soft budget lower-bounded by the exact-anchor
    expert union. ``demand_buf`` must be a ``torch.int64`` tensor of shape ``[E]``.
    When ``core_mask_buf`` (a pre-zeroed ``int32 [E]`` scratch buffer distinct from
    ``pool_mask_buf``) and ``reset_buffers=False`` are passed, Pass 2 resets both
    ``core_mask_buf`` and ``demand_buf`` to zero in place, avoiding per-layer memsets.
    Optional ``out_weights`` and ``out_ids`` must be contiguous ``[>=M, top_k]`` buffers
    for zero-allocation CUDA-graph replay; the active ``[:M]`` view is returned.
    Supports ``1 <= num_experts <= 65535`` (16-bit tie-breaking packed sort keys).

    Numerical contract (IEEE-754 FP32 routing):
      ``c_orig_buf`` is a caller-supplied ``torch.float32 [M]`` internal scratch buffer
      storing the log-domain original top-k probability mass (``log_c_orig``, evaluated
      with an FP64 softmax denominator and clamped ``<= 0.0`` for softmax) across Pass 1
      and Pass 3 when ``renormalize=False``; storing ``log_c_orig`` in FP32 incurs
      standard round-to-nearest FP32 rounding (<= 0.5 ULP, ~1e-7 relative spacing)
      whose rounding error propagates through exponentiation in Pass 3.
    """
    if router_logits.ndim != 2:
        raise ValueError(
            f"router_logits must be 2D [num_tokens, num_experts], got shape={tuple(router_logits.shape)}"
        )
    num_tokens, num_experts = router_logits.shape
    dev = router_logits.device
    if num_experts <= 0 or num_experts > _MAX_SURVIVAL_EXPERTS:
        raise ValueError(
            f"num_experts must satisfy 1 <= num_experts <= {_MAX_SURVIVAL_EXPERTS}, "
            f"got {num_experts}"
        )
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(
            f"top_k must satisfy 1 <= top_k <= num_experts ({num_experts}), got {top_k}"
        )
    _validate_1d_scratch_buf(demand_buf, "demand_buf", num_experts, torch.int64, dev)
    _validate_1d_scratch_buf(
        pool_mask_buf, "pool_mask_buf", num_experts, torch.int32, dev
    )
    _validate_1d_scratch_buf(c_orig_buf, "c_orig_buf", num_tokens, torch.float32, dev)
    if core_mask_buf is not None:
        _validate_1d_scratch_buf(
            core_mask_buf, "core_mask_buf", num_experts, torch.int32, dev
        )
    out_weights = _validate_survival_out_buf(
        out_weights, "out_weights", num_tokens, top_k, torch.float32, dev
    )
    out_ids = _validate_survival_out_buf(
        out_ids, "out_ids", num_tokens, top_k, torch.int32, dev
    )
    # Reject storage overlap between mutable output/scratch buffers and live router
    # inputs (or distinct mutable buffers) before Pass 1/2/3 writes occur.
    live_inputs: list[tuple[str, torch.Tensor]] = [
        ("router_logits", router_logits),
        ("node_weights", node_weights),
        ("exact_mask", exact_mask),
    ]
    if correction_bias is not None:
        live_inputs.append(("correction_bias", correction_bias))
    mutables: list[tuple[str, torch.Tensor]] = [
        ("out_weights", out_weights),
        ("out_ids", out_ids),
        ("pool_mask_buf", pool_mask_buf),
        ("demand_buf", demand_buf),
        ("c_orig_buf", c_orig_buf),
    ]
    if core_mask_buf is not None:
        mutables.append(("core_mask_buf", core_mask_buf))
    for m_name, m_buf in mutables:
        for in_name, in_buf in live_inputs:
            if _tensors_overlap(m_buf, in_buf):
                raise ValueError(
                    f"Mutable buffer {m_name} must not alias live input {in_name}"
                )
    for idx_a in range(len(mutables)):
        name_a, buf_a = mutables[idx_a]
        for idx_b in range(idx_a + 1, len(mutables)):
            name_b, buf_b = mutables[idx_b]
            if (
                {name_a, name_b} == {"core_mask_buf", "pool_mask_buf"}
                and buf_a.data_ptr() == buf_b.data_ptr()
                and buf_a.shape == buf_b.shape
            ):
                continue
            if _tensors_overlap(buf_a, buf_b):
                raise ValueError(
                    f"Mutable buffers {name_a} and {name_b} must not alias each other"
                )
    if router_logits.stride(1) != 1:
        router_logits = router_logits.contiguous()
    exact_mask = _normalize_1d_readonly_buf(exact_mask, "exact_mask", num_tokens, dev)
    node_weights = _normalize_1d_readonly_buf(
        node_weights, "node_weights", num_tokens, dev
    )
    if correction_bias is not None:
        correction_bias = _normalize_1d_readonly_buf(
            correction_bias, "correction_bias", num_experts, dev
        )
    if num_tokens == 0:
        return out_weights, out_ids

    block_e = max(16, 1 << (num_experts - 1).bit_length())
    block_k = max(16, 1 << (top_k - 1).bit_length())
    eff_k_active = k_active if (0 < k_active < top_k) else top_k
    use_sigmoid = scoring_func == "sigmoid"
    has_bias = correction_bias is not None
    bias_arg = correction_bias if has_bias else router_logits
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    apply_scale = bool(apply_routed_scaling_factor_on_output and scale != 1.0)
    b_target = max(top_k, min(num_experts, int(target_budget)))

    has_separate_core = (
        core_mask_buf is not None
        and core_mask_buf.data_ptr() != pool_mask_buf.data_ptr()
    )
    core_arg = core_mask_buf if has_separate_core else pool_mask_buf
    if reset_buffers:
        core_arg.zero_()
        demand_buf.zero_()

    row_warps = 1 if block_e <= 128 else (2 if block_e <= 256 else 4)
    pool_warps = 2 if block_e <= 256 else 4

    _survival_pass1_demand_kernel[(num_tokens,)](
        router_logits,
        bias_arg,
        exact_mask,
        node_weights,
        core_arg,
        demand_buf,
        c_orig_buf,
        out_weights,
        out_ids,
        router_logits.stride(0),
        out_weights.stride(0),
        out_ids.stride(0),
        scale,
        E=num_experts,
        BLOCK_E=block_e,
        TOP_K=top_k,
        BLOCK_K=block_k,
        DO_VOTE=(b_target > 0),
        NEED_CORIG=(not renormalize),
        NORMALIZE=renormalize,
        USE_SIGMOID=use_sigmoid,
        HAS_BIAS=has_bias,
        APPLY_SCALE=apply_scale,
        num_warps=row_warps,
    )

    _survival_pass2_select_pool_kernel[(1,)](
        core_arg,
        pool_mask_buf,
        demand_buf,
        b_target,
        E=num_experts,
        BLOCK_E=block_e,
        RESET_CORE=has_separate_core,
        num_warps=pool_warps,
    )

    _survival_pass3_in_pool_route_kernel[(num_tokens,)](
        router_logits,
        bias_arg,
        exact_mask,
        pool_mask_buf,
        c_orig_buf,
        out_weights,
        out_ids,
        router_logits.stride(0),
        out_weights.stride(0),
        out_ids.stride(0),
        scale,
        E=num_experts,
        BLOCK_E=block_e,
        TOP_K=top_k,
        K_ACTIVE=eff_k_active,
        BLOCK_K=block_k,
        NORMALIZE=renormalize,
        USE_SIGMOID=use_sigmoid,
        HAS_BIAS=has_bias,
        APPLY_SCALE=apply_scale,
        DROP_INACTIVE=(eff_k_active < top_k),
        num_warps=row_warps,
    )
    return out_weights, out_ids
