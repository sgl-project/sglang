"""Fused CUDA greedy block-diffusion denoising step for NemotronFastDiffuser."""

import math
import struct

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_DEVICE_PROPS: dict[int, tuple[int, int, int]] = {}
_KERNEL_CACHE: dict[tuple, tuple] = {}


def _get_device_props(device: torch.device) -> tuple[int, int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    props = _DEVICE_PROPS.get(idx)
    if props is None:
        info = torch.cuda.get_device_properties(idx)
        props = (
            int(info.multi_processor_count),
            int(info.warp_size or 32),
            int(info.L2_cache_size or 0),
        )
        _DEVICE_PROPS[idx] = props
    return props


def _choose_split_dd(
    vocab_size: int,
    batch_size: int,
    num_rows: int,
    sm_count: int,
    warp_size: int,
    l2_bytes: int,
    block_v_dd: int = 512,
    dd_warps: int = 8,
) -> int:
    n_chunks_dd = (vocab_size + block_v_dd - 1) // block_v_dd
    max_dd_by_v = max(1, vocab_size // (2 * block_v_dd))
    target_dd = max(1, sm_count // max(batch_size, 1))
    elems_per_lane = max(1, block_v_dd // max(dd_warps * warp_size, 1))
    k5_chunk_fp64_ops = elems_per_lane * 286
    k6_split_fp64_ops = 57
    balance_dd = max(
        1, math.isqrt((k5_chunk_fp64_ops * n_chunks_dd) // k6_split_fp64_ops)
    )
    raw_dd = min(balance_dd, max_dd_by_v, target_dd)
    if l2_bytes > 0:
        max_dd_by_l2 = max(1, (l2_bytes // 4) // max(40 * num_rows, 1))
        raw_dd = min(raw_dd, max_dd_by_l2)
    return 1 << (raw_dd.bit_length() - 1) if raw_dd > 1 else 1


def _f64_bits(val: float):
    return tl.constexpr(struct.unpack("<q", struct.pack("<d", val))[0])


_INV_LN2_B = _f64_bits(1.4426950408889634)
_LN2_HI_B = _f64_bits(0.6931471805599453)
_LN2_LO_B = _f64_bits(2.3190468138462996e-17)
_EXP_UNDERFLOW_B = _f64_bits(-745.1332191019412)
_TWO_M128_B = _f64_bits(2.9387358770557188e-39)
_C18_B = _f64_bits(1.5619206968586225e-16)
_C17_B = _f64_bits(2.8114572543455206e-15)
_C16_B = _f64_bits(4.779477332387385e-14)
_C15_B = _f64_bits(7.647163731819816e-13)
_C14_B = _f64_bits(1.1470745597729725e-11)
_C13_B = _f64_bits(1.6059043836821613e-10)
_C12_B = _f64_bits(2.08767569878681e-09)
_C11_HI = _f64_bits(2.505210838544172e-08)
_C11_LO = _f64_bits(-1.448814070935912e-24)
_C10_HI = _f64_bits(2.755731922398589e-07)
_C10_LO = _f64_bits(2.3767714622250297e-23)
_C09_HI = _f64_bits(2.7557319223985893e-06)
_C09_LO = _f64_bits(-1.858393274046472e-22)
_C08_HI = _f64_bits(2.48015873015873e-05)
_C08_LO = _f64_bits(2.1511947866775882e-23)
_C07_HI = _f64_bits(0.0001984126984126984)
_C07_LO = _f64_bits(1.7209558293420705e-22)
_C06_HI = _f64_bits(0.001388888888888889)
_C06_LO = _f64_bits(-5.300543954373577e-20)
_C05_HI = _f64_bits(0.008333333333333333)
_C05_LO = _f64_bits(1.1564823173178714e-19)
_C04_HI = _f64_bits(0.041666666666666664)
_C04_LO = _f64_bits(2.3129646346357427e-18)
_C03_HI = _f64_bits(0.16666666666666666)
_C03_LO = _f64_bits(9.25185853854297e-18)
_C02_HI = _f64_bits(0.5)
_C01_HI = _f64_bits(1.0)
_ZERO_B = _f64_bits(0.0)


@triton.jit
def _f64c(bits: tl.constexpr):
    return tl.full([], bits, tl.int64).to(tl.float64, bitcast=True)


@triton.jit
def _two_sum(a, b):
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


@triton.jit
def _dd_add_combine(a_hi, a_lo, b_hi, b_lo):
    s = a_hi + b_hi
    v = s - a_hi
    e = (a_hi - (s - v)) + (b_hi - v) + a_lo + b_lo
    hi = s + e
    lo = e - (hi - s)
    return hi, lo


@triton.jit
def _td_renorm(x0, x1, x2):
    s0, e0 = _two_sum(x1, x2)
    h, e1 = _two_sum(x0, s0)
    l, c = _two_sum(e1, e0)
    return h, l, c


@triton.jit
def _td_add_combine(a0, a1, a2, b0, b1, b2):
    s0, e0 = _two_sum(a0, b0)
    s1, e1 = _two_sum(a1, b1)
    t1, f1 = _two_sum(e0, s1)
    r0, r1a = _two_sum(s0, t1)
    u1, g1 = _two_sum(e1, f1)
    r1, r2a = _two_sum(r1a, u1)
    r2 = r2a + (g1 + (a2 + b2))
    return _td_renorm(r0, r1, r2)


@triton.jit
def _td_round_f64(hi, lo, c):
    hi, lo, c = _td_renorm(hi, lo, c)
    hi, lo = _two_sum(hi, lo)
    lo, c = _two_sum(lo, c)
    z = tl.zeros_like(hi)
    s = hi + lo
    two_lo = lo + lo
    hi_plus_2lo = hi + two_lo
    is_even_tie = (lo != z) & (s == hi) & ((hi_plus_2lo - hi) == two_lo)
    is_odd_tie = (lo != z) & ((s - hi) == two_lo)
    same_sign = ((lo > z) & (c > z)) | ((lo < z) & (c < z))
    opp_sign = ((lo > z) & (c < z)) | ((lo < z) & (c > z))
    return tl.where(
        is_even_tie & same_sign,
        hi_plus_2lo,
        tl.where(is_odd_tie & opp_sign, hi, s),
    )


@triton.jit
def _dd_mul(a_hi, a_lo, b_hi, b_lo):
    p = a_hi * b_hi
    e = libdevice.fma(a_hi, b_hi, -p) + a_hi * b_lo + a_lo * b_hi
    hi = p + e
    lo = e - (hi - p)
    return hi, lo


@triton.jit
def _dd_horner(
    acc_hi, acc_lo, r_hi, r_lo, z, c_hi_b: tl.constexpr, c_lo_b: tl.constexpr
):
    acc_hi, acc_lo = _dd_mul(acc_hi, acc_lo, r_hi, r_lo)
    return _dd_add_combine(acc_hi, acc_lo, z + _f64c(c_hi_b), z + _f64c(c_lo_b))


@triton.jit
def _dd_exp_f64(d, scale_shift: tl.constexpr = 0):
    z = tl.zeros_like(d)
    one = z + _f64c(_C01_HI)
    underflow = d < _f64c(_EXP_UNDERFLOW_B)
    zero_in = d == z
    dc = tl.where(underflow | zero_in, z, d)

    ln2_hi = _f64c(_LN2_HI_B)
    ln2_lo = _f64c(_LN2_LO_B)
    k_f = libdevice.rint(dc * _f64c(_INV_LN2_B))
    p_hi = k_f * ln2_hi
    p_lo = libdevice.fma(k_f, ln2_hi + z, -p_hi) + k_f * ln2_lo
    r_hi, r_lo = _dd_add_combine(dc, z, -p_hi, -p_lo)

    tail = libdevice.fma(r_hi, z + _f64c(_C18_B), z + _f64c(_C17_B))
    tail = libdevice.fma(r_hi, tail, z + _f64c(_C16_B))
    tail = libdevice.fma(r_hi, tail, z + _f64c(_C15_B))
    tail = libdevice.fma(r_hi, tail, z + _f64c(_C14_B))
    tail = libdevice.fma(r_hi, tail, z + _f64c(_C13_B))
    tail = libdevice.fma(r_hi, tail, z + _f64c(_C12_B))

    acc_hi = tail
    acc_lo = z
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C11_HI, _C11_LO)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C10_HI, _C10_LO)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C09_HI, _C09_LO)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C08_HI, _C08_LO)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C07_HI, _C07_LO)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C06_HI, _C06_LO)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C05_HI, _C05_LO)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C04_HI, _C04_LO)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C03_HI, _C03_LO)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C02_HI, _ZERO_B)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C01_HI, _ZERO_B)
    acc_hi, acc_lo = _dd_horner(acc_hi, acc_lo, r_hi, r_lo, z, _C01_HI, _ZERO_B)

    k_i = k_f.to(tl.int32) + scale_shift
    m_hi, m_lo = _two_sum(acc_hi, acc_lo)
    is_sub = ((k_i < -1022) | ((k_i == -1022) & (m_hi < one))) & (dc == dc)
    is_sub52 = (((k_i == -1022) & (m_hi < one)) | ((k_i == -1023) & (m_hi >= one))) & (
        dc == dc
    )
    is_near_sub = (k_i <= -968) & (~is_sub) & (dc == dc)
    m_bits = m_hi.to(tl.int64, bitcast=True)
    need_adj = tl.where(is_sub52, (m_bits & 1) != 0, (m_bits & 1) == 0)
    adj = tl.where(need_adj & (m_lo > z), 1, tl.where(need_adj & (m_lo < z), -1, 0))
    m_odd = (m_bits + adj).to(tl.float64, bitcast=True)
    k_norm = tl.where(is_sub, k_i + 128, k_i)
    scale = libdevice.ldexp(one, k_norm)
    e_hi = tl.where(
        is_sub,
        (m_odd * scale) * _f64c(_TWO_M128_B),
        tl.where(is_near_sub, m_hi * scale, acc_hi * scale),
    )
    e_lo = tl.where(is_sub | is_near_sub, z, acc_lo * scale)
    zero_val = libdevice.ldexp(one, tl.full([], scale_shift, tl.int32))
    e_hi = tl.where(zero_in, zero_val, tl.where(underflow, z, e_hi))
    e_lo = tl.where(zero_in | underflow, z, e_lo)
    return e_hi, e_lo


@triton.jit
def _dd_log_f64(s_hi):
    z = tl.zeros_like(s_hi)
    one = z + _f64c(_C01_HI)
    is_pinf = s_hi == tl.full([], float("inf"), tl.float64)
    valid = (s_hi == s_hi) & (s_hi > z) & (~is_pinf)
    sh = tl.where(valid, s_hi, one)
    y0 = libdevice.log(sh)
    em_hi, em_lo = _dd_exp_f64(-y0)
    p_hi, p_lo = _dd_mul(sh, z, em_hi, em_lo)
    r_hi, r_lo = _dd_add_combine(p_hi, p_lo, -one, z)
    r2_hi, r2_lo = _dd_mul(r_hi, r_lo, r_hi, r_lo)
    half = z + _f64c(_C02_HI)
    corr_hi, corr_lo = _dd_add_combine(r_hi, r_lo, -half * r2_hi, -half * r2_lo)
    out_hi, out_lo = _dd_add_combine(y0, z, corr_hi, corr_lo)
    return tl.where(
        is_pinf,
        tl.full([], float("inf"), tl.float64),
        tl.where(valid, out_hi + out_lo, tl.full([], float("nan"), tl.float64)),
    )


@triton.jit
def _xor_combine(a, b):
    return a ^ b


@triton.jit(
    do_not_specialize=[
        "stride_row",
        "stride_vocab",
        "mask_id",
        "num_parts",
        "V",
        "per_split",
    ]
)
def _nemotron_row_stats_split_kernel(
    logits_ptr,
    stride_row,
    stride_vocab,
    blocks_ptr,
    f32_ptr,
    i64_ptr,
    u8_ptr,
    mask_id,
    num_parts,
    V,
    per_split,
    SPLIT_V: tl.constexpr,
    BLOCK_V: tl.constexpr,
    CONTIG_V: tl.constexpr,
):
    row_id = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)
    part_id = row_id * SPLIT_V + split_id
    np = tl.full([], num_parts, tl.int64)

    if tl.load(blocks_ptr + row_id).to(tl.int64) != mask_id:
        tl.store(f32_ptr + part_id, tl.full([], -float("inf"), tl.float32))
        tl.store(f32_ptr + np + part_id, tl.full([], 0.0, tl.float32))
        tl.store(f32_ptr + 2 * np + part_id, tl.full([], -float("inf"), tl.float32))
        tl.store(i64_ptr + part_id, tl.full([], V, tl.int64))
        tl.store(u8_ptr + part_id, tl.full([], 0, tl.uint8))
        return

    row_ptr = logits_ptr + row_id * stride_row
    start_v = split_id * per_split
    end_v = tl.minimum(start_v + per_split, V)

    cur_max = tl.full([], -float("inf"), tl.float32)
    acc = tl.zeros([BLOCK_V], dtype=tl.float32)
    best_val = tl.full([], -float("inf"), tl.float32)
    best_idx = tl.full([], V, tl.int64)
    has_bad = tl.full([], 0, tl.int32)

    for base in range(start_v, end_v, BLOCK_V):
        offs = base + tl.arange(0, BLOCK_V)
        in_b = offs < end_v
        v_offs = offs if CONTIG_V else offs.to(tl.int64) * stride_vocab
        x = tl.load(row_ptr + v_offs, mask=in_b, other=-float("inf")).to(tl.float32)
        bad_el = in_b & ((x != x) | (x == float("inf")))
        has_bad = has_bad | (tl.sum(bad_el.to(tl.int32), axis=0) > 0).to(tl.int32)

        non_mask = in_b & (offs != mask_id)
        x_nm = tl.where(non_mask, x, -float("inf"))
        blk_best = tl.max(x_nm, axis=0)
        if blk_best > best_val:
            blk_idx = tl.min(
                tl.where(non_mask & (x_nm == blk_best), offs, V), axis=0
            ).to(tl.int64)
            best_val = blk_best
            best_idx = blk_idx

        blk_max = tl.max(x, axis=0)
        if blk_max > cur_max:
            if cur_max > -float("inf"):
                acc = acc * tl.exp(cur_max - blk_max)
            cur_max = blk_max
        if cur_max > -float("inf"):
            acc += tl.where(in_b, tl.exp(x - cur_max), 0.0)

    part_sum = tl.sum(acc, axis=0)
    tl.store(f32_ptr + part_id, cur_max)
    tl.store(f32_ptr + np + part_id, part_sum)
    tl.store(f32_ptr + 2 * np + part_id, best_val)
    tl.store(i64_ptr + part_id, best_idx)
    tl.store(u8_ptr + part_id, (has_bad != 0).to(tl.uint8))


@triton.jit(
    do_not_specialize=[
        "mask_id",
        "num_rows",
        "num_parts",
        "i64_base_pr",
        "V",
        "lo",
        "hi",
        "two_eps",
    ]
)
def _nemotron_step_fast_kernel(
    blocks_ptr,
    f32_ptr,
    i64_ptr,
    u8_ptr,
    status_ptr,
    mask_id,
    num_rows,
    num_parts,
    i64_base_pr,
    V,
    lo,
    hi,
    two_eps,
    SPLIT_V: tl.constexpr,
    S: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    nr = tl.full([], num_rows, tl.int64)
    np = tl.full([], num_parts, tl.int64)
    pr_base = tl.full([], i64_base_pr, tl.int64)

    blk_has_exact = tl.full([], 0, tl.int32)
    blk_has_clear = tl.full([], 0, tl.int32)
    blk_has_masked = tl.full([], 0, tl.int32)
    blk_best_p = tl.full([], -1.0, tl.float32)
    blk_best_pos = tl.full([], S, tl.int32)
    blk_second_p = tl.full([], -1.0, tl.float32)

    for s0 in range(0, S, BLOCK_S):
        offs = s0 + tl.arange(0, BLOCK_S)
        in_bounds = offs < S
        base = pid * S + offs

        tok = tl.load(blocks_ptr + base, mask=in_bounds, other=0)
        masked = in_bounds & (tok.to(tl.int64) == mask_id)

        max_val = tl.full([BLOCK_S], -float("inf"), tl.float32)
        best_val = tl.full([BLOCK_S], -float("inf"), tl.float32)
        best_idx = tl.where(mask_id == 0, 1, 0).to(tl.int64) + tl.zeros(
            [BLOCK_S], dtype=tl.int64
        )
        nonfinite = tl.zeros([BLOCK_S], dtype=tl.int32)

        for k in tl.static_range(SPLIT_V):
            p_idx_off = base * SPLIT_V + k
            pm = tl.load(f32_ptr + p_idx_off, mask=masked, other=-float("inf"))
            pb = tl.load(f32_ptr + 2 * np + p_idx_off, mask=masked, other=-float("inf"))
            pi = tl.load(i64_ptr + p_idx_off, mask=masked, other=V)
            pn = tl.load(u8_ptr + p_idx_off, mask=masked, other=0).to(tl.int32)
            max_val = tl.maximum(max_val, pm)
            better = pb > best_val
            best_val = tl.where(better, pb, best_val)
            best_idx = tl.where(better, pi, best_idx)
            nonfinite = nonfinite | pn

        sum_exp = tl.zeros([BLOCK_S], dtype=tl.float32)
        for k in tl.static_range(SPLIT_V):
            p_idx_off = base * SPLIT_V + k
            pm = tl.load(f32_ptr + p_idx_off, mask=masked, other=-float("inf"))
            ps = tl.load(f32_ptr + np + p_idx_off, mask=masked, other=0.0)
            valid_p = masked & (pm > -float("inf")) & (max_val > -float("inf"))
            sum_exp += tl.where(valid_p, ps * tl.exp(pm - max_val), 0.0)

        is_nf = (nonfinite != 0) | (best_val == -float("inf"))
        gap = best_val - max_val
        is_bad = is_nf | (gap < -80.0)
        p = tl.where(
            masked,
            tl.where(is_bad, float("nan"), tl.exp(gap) / sum_exp),
            -1.0,
        )

        tl.store(
            f32_ptr + 3 * np + base, tl.where(masked, best_val, 0.0), mask=in_bounds
        )
        tl.store(
            f32_ptr + 3 * np + nr + base,
            tl.where(masked, max_val, 0.0),
            mask=in_bounds,
        )
        tl.store(
            i64_ptr + pr_base + base, tl.where(masked, best_idx, 0), mask=in_bounds
        )
        tl.store(u8_ptr + np + base, (masked & is_nf).to(tl.uint8), mask=in_bounds)

        finite = (p == p) & (p >= 0.0) & (p <= 1.0)
        exact_slot = masked & ((~finite) | ((p >= lo) & (p <= hi)))
        clear_commit = masked & (~exact_slot) & (p > hi)
        tl.store(u8_ptr + np + nr + base, exact_slot.to(tl.uint8), mask=in_bounds)
        tl.store(u8_ptr + np + 2 * nr + base, clear_commit.to(tl.uint8), mask=in_bounds)

        blk_has_exact = blk_has_exact | (
            tl.sum(exact_slot.to(tl.int32), axis=0) > 0
        ).to(tl.int32)
        blk_has_clear = blk_has_clear | (
            tl.sum(clear_commit.to(tl.int32), axis=0) > 0
        ).to(tl.int32)
        blk_has_masked = blk_has_masked | (tl.sum(masked.to(tl.int32), axis=0) > 0).to(
            tl.int32
        )

        masked_p = tl.where(masked, p, -1.0)
        t_best_p = tl.max(masked_p, axis=0)
        t_best_pos = tl.min(tl.where(masked & (p == t_best_p), offs, S), axis=0)
        t_second_p = tl.max(tl.where(masked & (offs != t_best_pos), p, -1.0), axis=0)
        better_t = t_best_p > blk_best_p
        blk_second_p = tl.where(
            better_t,
            tl.maximum(blk_best_p, t_second_p),
            tl.maximum(blk_second_p, t_best_p),
        )
        blk_best_pos = tl.where(better_t, t_best_pos, blk_best_pos)
        blk_best_p = tl.where(better_t, t_best_p, blk_best_p)

    tl.debug_barrier()
    forced_tie = (
        (blk_has_clear == 0)
        & (blk_has_masked != 0)
        & ((blk_best_p - blk_second_p) <= two_eps)
    )

    if (blk_has_exact != 0) & (blk_has_clear != 0):
        for s0 in range(0, S, BLOCK_S):
            offs = s0 + tl.arange(0, BLOCK_S)
            in_bounds = offs < S
            base = pid * S + offs
            tok = tl.load(blocks_ptr + base, mask=in_bounds, other=0)
            clear_commit = (
                tl.load(u8_ptr + np + 2 * nr + base, mask=in_bounds, other=0) != 0
            )
            best_idx = tl.load(i64_ptr + pr_base + base, mask=clear_commit, other=0)
            new_tok = tl.where(clear_commit, best_idx.to(tok.dtype), tok)
            tl.store(blocks_ptr + base, new_tok, mask=in_bounds)
        tl.store(status_ptr + pid, 3)
    elif (blk_has_exact != 0) | forced_tie:
        tl.store(status_ptr + pid, 2)
    else:
        blk_still_masked = tl.full([], 0, tl.int32)
        for s0 in range(0, S, BLOCK_S):
            offs = s0 + tl.arange(0, BLOCK_S)
            in_bounds = offs < S
            base = pid * S + offs
            tok = tl.load(blocks_ptr + base, mask=in_bounds, other=0)
            masked = in_bounds & (tok.to(tl.int64) == mask_id)
            best_idx = tl.load(i64_ptr + pr_base + base, mask=masked, other=0)
            clear_commit = (
                tl.load(u8_ptr + np + 2 * nr + base, mask=in_bounds, other=0) != 0
            )
            commit = clear_commit | (masked & (offs == blk_best_pos))
            new_tok = tl.where(commit, best_idx.to(tok.dtype), tok)
            tl.store(blocks_ptr + base, new_tok, mask=in_bounds)
            blk_still_masked = blk_still_masked | (
                tl.sum(
                    (in_bounds & (new_tok.to(tl.int64) == mask_id)).to(tl.int32),
                    axis=0,
                )
                > 0
            ).to(tl.int32)
        tl.store(status_ptr + pid, tl.where(blk_still_masked != 0, 0, 1))


@triton.jit(
    do_not_specialize=[
        "stride_row",
        "stride_vocab",
        "mask_id",
        "num_rows",
        "num_parts",
        "V",
        "per_split",
    ]
)
def _nemotron_row_exact_fp64_split_kernel(
    logits_ptr,
    stride_row,
    stride_vocab,
    blocks_ptr,
    f32_ptr,
    i64_ptr,
    f64_ptr,
    u8_ptr,
    status_ptr,
    mask_id,
    num_rows,
    num_parts,
    V,
    per_split,
    SPLIT_V: tl.constexpr,
    S: tl.constexpr,
    BLOCK_V: tl.constexpr,
    CONTIG_V: tl.constexpr,
):
    row_id = tl.program_id(0).to(tl.int64)
    block_id = row_id // S
    if tl.load(status_ptr + block_id) != 2:
        return
    split_id = tl.program_id(1).to(tl.int64)
    part_id = row_id * SPLIT_V + split_id
    nr = tl.full([], num_rows, tl.int64)
    np = tl.full([], num_parts, tl.int64)

    if (tl.load(blocks_ptr + row_id).to(tl.int64) != mask_id) | (
        tl.load(u8_ptr + np + row_id) != 0
    ):
        tl.store(f64_ptr + part_id, tl.full([], 0.0, tl.float64))
        tl.store(f64_ptr + np + part_id, tl.full([], 0.0, tl.float64))
        tl.store(f64_ptr + 2 * np + part_id, tl.full([], 0.0, tl.float64))
        tl.store(i64_ptr + np + part_id, tl.full([], 0, tl.int64))
        tl.store(i64_ptr + 2 * np + part_id, tl.full([], 0, tl.int64))
        return

    row_ptr = logits_ptr + row_id * stride_row
    max_val = tl.load(f32_ptr + 3 * np + nr + row_id).to(tl.float64)
    start_v = split_id * per_split
    end_v = tl.minimum(start_v + per_split, V)

    acc_hi = tl.zeros([BLOCK_V], dtype=tl.float64)
    acc_lo = tl.zeros([BLOCK_V], dtype=tl.float64)
    acc_inex = tl.zeros([BLOCK_V], dtype=tl.float64)
    acc_h1 = tl.zeros([BLOCK_V], dtype=tl.int64)
    acc_h2 = tl.zeros([BLOCK_V], dtype=tl.int64)

    for base in range(start_v, end_v, BLOCK_V):
        offs = base + tl.arange(0, BLOCK_V)
        in_b = offs < end_v
        v_offs = offs if CONTIG_V else offs.to(tl.int64) * stride_vocab
        x = tl.load(row_ptr + v_offs, mask=in_b, other=-float("inf")).to(tl.float64)
        d = (x - max_val) + 0.0
        e = tl.where(in_b, libdevice.exp(d), 0.0)
        s = acc_hi + e
        v = s - acc_hi
        err = (acc_hi - (s - v)) + (e - v) + acc_lo
        acc_hi = s + err
        acc_lo = err - (acc_hi - s)
        acc_inex += tl.where(in_b & (d != 0.0), e, 0.0)

        bits = d.to(tl.int64, bitcast=True)
        shifted = (bits.to(tl.uint64, bitcast=True) >> 17).to(tl.int64, bitcast=True)
        acc_h1 += tl.where(in_b, bits ^ shifted, 0)
        acc_h2 ^= tl.where(in_b, bits, 0)

    part_hi, part_lo = tl.reduce((acc_hi, acc_lo), axis=0, combine_fn=_dd_add_combine)
    part_inex = tl.sum(acc_inex, axis=0)
    part_h1 = tl.sum(acc_h1, axis=0)
    part_h2 = tl.reduce(acc_h2, axis=0, combine_fn=_xor_combine)

    tl.store(f64_ptr + part_id, part_hi)
    tl.store(f64_ptr + np + part_id, part_lo)
    tl.store(f64_ptr + 2 * np + part_id, part_inex)
    tl.store(i64_ptr + np + part_id, part_h1)
    tl.store(i64_ptr + 2 * np + part_id, part_h2)


@triton.jit(
    do_not_specialize=[
        "mask_id",
        "num_rows",
        "num_parts",
        "i64_base_pr",
        "f64_base_sc",
        "thr_bits",
        "log_thr_bits",
    ]
)
def _nemotron_step_exact_kernel(
    blocks_ptr,
    f32_ptr,
    i64_ptr,
    f64_ptr,
    u8_ptr,
    status_ptr,
    mask_id,
    num_rows,
    num_parts,
    i64_base_pr,
    f64_base_sc,
    thr_bits,
    log_thr_bits,
    use_linear_thr: tl.constexpr,
    SPLIT_V: tl.constexpr,
    S: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    if tl.load(status_ptr + pid) != 2:
        return
    nr = tl.full([], num_rows, tl.int64)
    np = tl.full([], num_parts, tl.int64)
    pr_base = tl.full([], i64_base_pr, tl.int64)
    sc_base = tl.full([], f64_base_sc, tl.int64)
    threshold = tl.full([], thr_bits, tl.int64).to(tl.float64, bitcast=True)

    blk_any_clear = tl.full([], 0, tl.int32)
    blk_any_need_dd = tl.full([], 0, tl.int32)
    blk_has_masked = tl.full([], 0, tl.int32)
    blk_has_dev = tl.full([], 0, tl.int32)
    blk_best_score = tl.full([], -float("inf"), tl.float64)
    blk_best_pos = tl.full([], S, tl.int32)
    blk_best_h1 = tl.full([], 0, tl.int64)
    blk_best_h2 = tl.full([], 0, tl.int64)
    blk_best_gap = tl.full([], 0.0, tl.float64)

    for s0 in range(0, S, BLOCK_S):
        offs = s0 + tl.arange(0, BLOCK_S)
        in_bounds = offs < S
        base = pid * S + offs

        tok = tl.load(blocks_ptr + base, mask=in_bounds, other=0)
        masked = in_bounds & (tok.to(tl.int64) == mask_id)
        best_val = tl.load(f32_ptr + 3 * np + base, mask=masked, other=0.0).to(
            tl.float64
        )
        max_val = tl.load(f32_ptr + 3 * np + nr + base, mask=masked, other=0.0).to(
            tl.float64
        )
        is_nf = tl.load(u8_ptr + np + base, mask=masked, other=0) != 0

        sum_hi = tl.zeros([BLOCK_S], dtype=tl.float64)
        sum_lo = tl.zeros([BLOCK_S], dtype=tl.float64)
        inex_sum = tl.zeros([BLOCK_S], dtype=tl.float64)
        h1 = tl.zeros([BLOCK_S], dtype=tl.int64)
        h2 = tl.zeros([BLOCK_S], dtype=tl.int64)
        for k in tl.static_range(SPLIT_V):
            p_off = base * SPLIT_V + k
            phi = tl.load(f64_ptr + p_off, mask=masked, other=0.0)
            plo = tl.load(f64_ptr + np + p_off, mask=masked, other=0.0)
            pinex = tl.load(f64_ptr + 2 * np + p_off, mask=masked, other=0.0)
            ph1 = tl.load(i64_ptr + np + p_off, mask=masked, other=0)
            ph2 = tl.load(i64_ptr + 2 * np + p_off, mask=masked, other=0)
            sum_hi, sum_lo = _dd_add_combine(sum_hi, sum_lo, phi, plo)
            inex_sum += pinex
            h1 += ph1
            h2 ^= ph2

        gap = (best_val - max_val) + 0.0
        log_conf = gap - libdevice.log(sum_hi)
        score = tl.where(log_conf == -float("inf"), -1.7976931348623157e308, log_conf)

        sum_err = 1e-12 * inex_sum
        margin = 4.0 * (tl.abs(sum_lo) + sum_err)
        exact_sum = ((sum_hi + margin) == sum_hi) & ((sum_hi - margin) == sum_hi)
        if use_linear_thr:
            p_fp64 = libdevice.exp(gap) / sum_hi
            above = p_fp64 >= threshold
            exact_p = (gap == 0.0) & exact_sum
            near_thr = (~exact_p) & (
                (tl.abs(p_fp64 - threshold) <= (1e-12 * threshold))
                | ((threshold < 1e-300) & (gap < -690.0))
            )
        else:
            above = masked & False
            near_thr = gap > -746.0

        row_need_dd = masked & (is_nf | near_thr | (sum_hi != sum_hi))
        clear_above = masked & above & (~row_need_dd)
        tl.store(u8_ptr + np + nr + base, row_need_dd.to(tl.uint8), mask=in_bounds)
        tl.store(u8_ptr + np + 2 * nr + base, clear_above.to(tl.uint8), mask=in_bounds)
        tl.store(f64_ptr + sc_base + base, score, mask=in_bounds)
        tl.store(i64_ptr + pr_base + nr + base, h1, mask=in_bounds)
        tl.store(i64_ptr + pr_base + 2 * nr + base, h2, mask=in_bounds)

        blk_any_clear = blk_any_clear | (
            tl.sum(clear_above.to(tl.int32), axis=0) > 0
        ).to(tl.int32)
        blk_any_need_dd = blk_any_need_dd | (
            tl.sum(row_need_dd.to(tl.int32), axis=0) > 0
        ).to(tl.int32)
        blk_has_masked = blk_has_masked | (tl.sum(masked.to(tl.int32), axis=0) > 0).to(
            tl.int32
        )

        dev_masked = masked & (~row_need_dd)
        t_has_dev = tl.sum(dev_masked.to(tl.int32), axis=0) > 0
        t_best_score = tl.max(tl.where(dev_masked, score, -float("inf")), axis=0)
        t_best_pos = tl.min(
            tl.where(dev_masked & (score == t_best_score), offs, S), axis=0
        )
        t_is_best = dev_masked & (offs == t_best_pos)
        t_best_h1 = tl.sum(tl.where(t_is_best, h1, 0), axis=0)
        t_best_h2 = tl.sum(tl.where(t_is_best, h2, 0), axis=0)
        t_best_gap = tl.sum(tl.where(t_is_best, gap, 0.0), axis=0)
        take_t = t_has_dev & ((blk_has_dev == 0) | (t_best_score > blk_best_score))
        blk_best_score = tl.where(take_t, t_best_score, blk_best_score)
        blk_best_pos = tl.where(take_t, t_best_pos, blk_best_pos)
        blk_best_h1 = tl.where(take_t, t_best_h1, blk_best_h1)
        blk_best_h2 = tl.where(take_t, t_best_h2, blk_best_h2)
        blk_best_gap = tl.where(take_t, t_best_gap, blk_best_gap)
        blk_has_dev = blk_has_dev | t_has_dev.to(tl.int32)

    tl.debug_barrier()
    if blk_any_clear != 0:
        blk_still_masked = tl.full([], 0, tl.int32)
        for s0 in range(0, S, BLOCK_S):
            offs = s0 + tl.arange(0, BLOCK_S)
            in_bounds = offs < S
            base = pid * S + offs
            tok = tl.load(blocks_ptr + base, mask=in_bounds, other=0)
            clear_above = (
                tl.load(u8_ptr + np + 2 * nr + base, mask=in_bounds, other=0) != 0
            )
            pr = tl.load(i64_ptr + pr_base + base, mask=clear_above, other=0)
            new_tok = tl.where(clear_above, pr.to(tok.dtype), tok)
            tl.store(blocks_ptr + base, new_tok, mask=in_bounds)
            blk_still_masked = blk_still_masked | (
                tl.sum(
                    (in_bounds & (new_tok.to(tl.int64) == mask_id)).to(tl.int32),
                    axis=0,
                )
                > 0
            ).to(tl.int32)
        if blk_any_need_dd != 0:
            tl.store(status_ptr + pid, 3)
        else:
            tl.store(status_ptr + pid, tl.where(blk_still_masked != 0, 0, 1))
    elif blk_has_masked != 0:
        tol = 1e-12 * tl.maximum(tl.abs(blk_best_score), 1.0)
        blk_has_ambig_tie = tl.full([], 0, tl.int32)
        for s0 in range(0, S, BLOCK_S):
            offs = s0 + tl.arange(0, BLOCK_S)
            in_bounds = offs < S
            base = pid * S + offs
            tok = tl.load(blocks_ptr + base, mask=in_bounds, other=0)
            masked = in_bounds & (tok.to(tl.int64) == mask_id)
            row_need_dd = tl.load(u8_ptr + np + nr + base, mask=in_bounds, other=0) != 0
            dev_masked = masked & (~row_need_dd)
            score = tl.load(f64_ptr + sc_base + base, mask=dev_masked, other=0.0)
            h1 = tl.load(i64_ptr + pr_base + nr + base, mask=dev_masked, other=0)
            h2 = tl.load(i64_ptr + pr_base + 2 * nr + base, mask=dev_masked, other=0)
            best_val = tl.load(f32_ptr + 3 * np + base, mask=dev_masked, other=0.0).to(
                tl.float64
            )
            max_val = tl.load(
                f32_ptr + 3 * np + nr + base, mask=dev_masked, other=0.0
            ).to(tl.float64)
            gap = (best_val - max_val) + 0.0
            ambig_comp = (
                dev_masked
                & (offs != blk_best_pos)
                & ((blk_best_score - score) <= tol)
                & ((h1 != blk_best_h1) | (h2 != blk_best_h2) | (gap != blk_best_gap))
            )
            tl.store(
                u8_ptr + np + 2 * nr + base, ambig_comp.to(tl.uint8), mask=in_bounds
            )
            blk_has_ambig_tie = blk_has_ambig_tie | (
                tl.sum(ambig_comp.to(tl.int32), axis=0) > 0
            ).to(tl.int32)
        tl.debug_barrier()
        if (blk_any_need_dd != 0) | (blk_has_ambig_tie != 0):
            has_dev_b = blk_has_dev != 0
            for s0 in range(0, S, BLOCK_S):
                offs = s0 + tl.arange(0, BLOCK_S)
                in_bounds = offs < S
                base = pid * S + offs
                tok = tl.load(blocks_ptr + base, mask=in_bounds, other=0)
                masked = in_bounds & (tok.to(tl.int64) == mask_id)
                row_need_dd = (
                    tl.load(u8_ptr + np + nr + base, mask=in_bounds, other=0) != 0
                )
                dev_masked = masked & (~row_need_dd)
                ambig_comp = (
                    tl.load(u8_ptr + np + 2 * nr + base, mask=in_bounds, other=0) != 0
                )
                is_best = dev_masked & (offs == blk_best_pos)
                dd_rows = row_need_dd | tl.where(has_dev_b, is_best | ambig_comp, False)
                tl.store(u8_ptr + np + nr + base, dd_rows.to(tl.uint8), mask=in_bounds)
            tl.store(status_ptr + pid, 2)
        else:
            blk_still_masked = tl.full([], 0, tl.int32)
            for s0 in range(0, S, BLOCK_S):
                offs = s0 + tl.arange(0, BLOCK_S)
                in_bounds = offs < S
                base = pid * S + offs
                tok = tl.load(blocks_ptr + base, mask=in_bounds, other=0)
                masked = in_bounds & (tok.to(tl.int64) == mask_id)
                row_need_dd = (
                    tl.load(u8_ptr + np + nr + base, mask=in_bounds, other=0) != 0
                )
                is_best = masked & (~row_need_dd) & (offs == blk_best_pos)
                pr = tl.load(i64_ptr + pr_base + base, mask=is_best, other=0)
                new_tok = tl.where(is_best, pr.to(tok.dtype), tok)
                tl.store(blocks_ptr + base, new_tok, mask=in_bounds)
                blk_still_masked = blk_still_masked | (
                    tl.sum(
                        (in_bounds & (new_tok.to(tl.int64) == mask_id)).to(tl.int32),
                        axis=0,
                    )
                    > 0
                ).to(tl.int32)
            tl.store(status_ptr + pid, tl.where(blk_still_masked != 0, 0, 1))
    else:
        tl.store(status_ptr + pid, 1)


@triton.jit(
    do_not_specialize=[
        "stride_row",
        "stride_vocab",
        "mask_id",
        "num_rows",
        "num_parts",
        "num_dd_parts",
        "split_dd",
        "S",
        "V",
        "per_split_dd",
    ]
)
def _nemotron_row_dd_exact_split_kernel(
    logits_ptr,
    stride_row,
    stride_vocab,
    f32_ptr,
    i64_ptr,
    f64_ptr,
    u8_ptr,
    status_ptr,
    mask_id,
    num_rows,
    num_parts,
    num_dd_parts,
    split_dd,
    S,
    V,
    per_split_dd,
    BLOCK_V: tl.constexpr,
    CONTIG_V: tl.constexpr,
):
    block_id = tl.program_id(0).to(tl.int64)
    st = tl.load(status_ptr + block_id)
    if (st != 2) & (st != 3):
        return
    nr = tl.full([], num_rows, tl.int64)
    np = tl.full([], num_parts, tl.int64)
    np_dd = tl.full([], num_dd_parts, tl.int64)
    s_dd = tl.full([], split_dd, tl.int64)
    split_id = tl.program_id(1).to(tl.int64)
    start_v = split_id * per_split_dd
    end_v = tl.minimum(start_v + per_split_dd, V)
    row_base = block_id * S

    for s_off in range(0, S):
        row_id = row_base + s_off
        if tl.load(u8_ptr + np + nr + row_id) != 0:
            part_id = row_id * s_dd + split_id
            row_ptr = logits_ptr + row_id * stride_row
            if tl.load(u8_ptr + np + row_id) != 0:
                first_nm_nan = tl.full([], V, tl.int64)
                first_nm_pinf = tl.full([], V, tl.int64)
                has_bad = tl.full([], 0, tl.int32)
                for base in range(start_v, end_v, BLOCK_V):
                    offs = base + tl.arange(0, BLOCK_V)
                    in_b = offs < end_v
                    v_offs = offs if CONTIG_V else offs.to(tl.int64) * stride_vocab
                    x = tl.load(row_ptr + v_offs, mask=in_b, other=-float("inf")).to(
                        tl.float64
                    )
                    is_nan = in_b & (x != x)
                    is_pinf = in_b & (x == float("inf"))
                    has_bad = has_bad | (
                        tl.sum((is_nan | is_pinf).to(tl.int32), axis=0) > 0
                    ).to(tl.int32)
                    nm = in_b & (offs != mask_id)
                    blk_nan = tl.min(tl.where(nm & is_nan, offs, V), axis=0).to(
                        tl.int64
                    )
                    blk_pinf = tl.min(tl.where(nm & is_pinf, offs, V), axis=0).to(
                        tl.int64
                    )
                    first_nm_nan = tl.minimum(first_nm_nan, blk_nan)
                    first_nm_pinf = tl.minimum(first_nm_pinf, blk_pinf)
                tl.store(f64_ptr + part_id, tl.where(has_bad != 0, float("nan"), 1.0))
                tl.store(f64_ptr + np_dd + part_id, tl.full([], 0.0, tl.float64))
                tl.store(f64_ptr + 2 * np_dd + part_id, tl.full([], 0.0, tl.float64))
                tl.store(i64_ptr + part_id, first_nm_nan)
                tl.store(i64_ptr + np_dd + part_id, first_nm_pinf)
            else:
                max_val = tl.load(f32_ptr + 3 * np + nr + row_id).to(tl.float64)
                acc_hi = tl.zeros([BLOCK_V], dtype=tl.float64)
                acc_lo = tl.zeros([BLOCK_V], dtype=tl.float64)
                acc_c = tl.zeros([BLOCK_V], dtype=tl.float64)
                for base in range(start_v, end_v, BLOCK_V):
                    offs = base + tl.arange(0, BLOCK_V)
                    in_b = offs < end_v
                    v_offs = offs if CONTIG_V else offs.to(tl.int64) * stride_vocab
                    x = tl.load(row_ptr + v_offs, mask=in_b, other=-float("inf")).to(
                        tl.float64
                    )
                    d = (x - max_val) + 0.0
                    e_hi, e_lo = _dd_exp_f64(tl.where(in_b, d, -1000.0))
                    e_rn = tl.where(in_b, e_hi + e_lo, 0.0)
                    s0, e0 = _two_sum(acc_hi, e_rn)
                    s1, e1 = _two_sum(acc_lo, e0)
                    acc_hi = s0
                    acc_lo = s1
                    acc_c = acc_c + e1

                acc_hi, acc_lo, acc_c = _td_renorm(acc_hi, acc_lo, acc_c)
                part_hi, part_lo, part_c = tl.reduce(
                    (acc_hi, acc_lo, acc_c), axis=0, combine_fn=_td_add_combine
                )
                tl.store(f64_ptr + part_id, part_hi)
                tl.store(f64_ptr + np_dd + part_id, part_lo)
                tl.store(f64_ptr + 2 * np_dd + part_id, part_c)
                tl.store(i64_ptr + part_id, tl.full([], V, tl.int64))
                tl.store(i64_ptr + np_dd + part_id, tl.full([], V, tl.int64))


@triton.jit(
    do_not_specialize=[
        "mask_id",
        "num_rows",
        "num_parts",
        "num_dd_parts",
        "split_dd",
        "i64_base_pr",
        "V",
        "thr_bits",
        "log_thr_bits",
    ]
)
def _nemotron_step_dd_exact_kernel(
    blocks_ptr,
    f32_ptr,
    i64_ptr,
    f64_ptr,
    u8_ptr,
    status_ptr,
    mask_id,
    num_rows,
    num_parts,
    num_dd_parts,
    split_dd,
    i64_base_pr,
    V,
    thr_bits,
    log_thr_bits,
    use_linear_thr: tl.constexpr,
    S: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    st = tl.load(status_ptr + pid)
    if (st != 2) & (st != 3):
        return
    nr = tl.full([], num_rows, tl.int64)
    np = tl.full([], num_parts, tl.int64)
    np_dd = tl.full([], num_dd_parts, tl.int64)
    s_dd = tl.full([], split_dd, tl.int64)
    pr_base = tl.full([], i64_base_pr, tl.int64)
    threshold = tl.full([], thr_bits, tl.int64).to(tl.float64, bitcast=True)
    thr_scaled = tl.full([], log_thr_bits, tl.int64).to(tl.float64, bitcast=True)

    blk_any_above = tl.full([], 0, tl.int32)
    blk_first_masked = tl.full([], S, tl.int32)
    blk_first_is_nan = tl.full([], 0, tl.int32)
    blk_has_valid = tl.full([], 0, tl.int32)
    blk_best_score = tl.full([], -float("inf"), tl.float64)
    blk_best_non_nan = tl.full([], S, tl.int32)

    for s0 in range(0, S, BLOCK_S):
        offs = s0 + tl.arange(0, BLOCK_S)
        in_bounds = offs < S
        base = pid * S + offs

        tok = tl.load(blocks_ptr + base, mask=in_bounds, other=0)
        masked = in_bounds & (tok.to(tl.int64) == mask_id)
        need_dd = masked & (
            tl.load(u8_ptr + np + nr + base, mask=in_bounds, other=0) != 0
        )
        is_nf = need_dd & (tl.load(u8_ptr + np + base, mask=in_bounds, other=0) != 0)
        best_val = tl.load(f32_ptr + 3 * np + base, mask=need_dd, other=0.0).to(
            tl.float64
        )
        max_val = tl.load(f32_ptr + 3 * np + nr + base, mask=need_dd, other=0.0).to(
            tl.float64
        )
        pr = tl.load(i64_ptr + pr_base + base, mask=need_dd, other=0)

        sum_hi = tl.zeros([BLOCK_S], dtype=tl.float64)
        sum_lo = tl.zeros([BLOCK_S], dtype=tl.float64)
        sum_c = tl.zeros([BLOCK_S], dtype=tl.float64)
        first_nm_nan = tl.full([BLOCK_S], V, tl.int64)
        first_nm_pinf = tl.full([BLOCK_S], V, tl.int64)
        for k in range(0, split_dd):
            p_off = base * s_dd + k
            phi = tl.load(f64_ptr + p_off, mask=need_dd, other=0.0)
            plo = tl.load(f64_ptr + np_dd + p_off, mask=need_dd, other=0.0)
            pc = tl.load(f64_ptr + 2 * np_dd + p_off, mask=need_dd, other=0.0)
            pnan = tl.load(i64_ptr + p_off, mask=need_dd, other=V)
            ppinf = tl.load(i64_ptr + np_dd + p_off, mask=need_dd, other=V)
            sum_hi, sum_lo, sum_c = _td_add_combine(sum_hi, sum_lo, sum_c, phi, plo, pc)
            first_nm_nan = tl.minimum(first_nm_nan, pnan)
            first_nm_pinf = tl.minimum(first_nm_pinf, ppinf)

        pr = tl.where(
            is_nf & (first_nm_nan < V),
            first_nm_nan,
            tl.where(is_nf & (first_nm_pinf < V), first_nm_pinf, pr),
        )
        tl.store(i64_ptr + pr_base + base, pr, mask=need_dd)
        nf_nan = is_nf & ((sum_hi != sum_hi) | (max_val == -float("inf")))
        nf_ninf = is_nf & (~nf_nan)

        sum_exp = tl.where(nf_nan, float("nan"), _td_round_f64(sum_hi, sum_lo, sum_c))
        gap = (best_val - max_val) + 0.0

        if use_linear_thr:
            eg_hi, eg_lo = _dd_exp_f64(tl.where(need_dd & (~is_nf), gap, -1000.0))
            p_exact = (eg_hi + eg_lo) / sum_exp
            above = need_dd & (~is_nf) & (p_exact >= threshold)
        else:
            in_sub = need_dd & (~is_nf) & (gap > -746.0)
            eg_hi, eg_lo = _dd_exp_f64(tl.where(in_sub, gap, -1000.0), 200)
            z_s = tl.zeros_like(sum_exp)
            rhs_hi, rhs_lo = _dd_mul(z_s + thr_scaled, z_s, sum_exp, z_s)
            above = in_sub & (
                (eg_hi > rhs_hi) | ((eg_hi == rhs_hi) & (eg_lo >= rhs_lo))
            )
        tl.store(u8_ptr + np + 2 * nr + base, above.to(tl.uint8), mask=in_bounds)

        if st != 3:
            log_sum = _dd_log_f64(sum_exp)
            log_conf = tl.where(
                nf_nan,
                float("nan"),
                tl.where(nf_ninf, -float("inf"), gap - log_sum),
            )
            score = tl.where(
                log_conf == -float("inf"), -1.7976931348623157e308, log_conf
            )
            blk_any_above = blk_any_above | (tl.sum(above.to(tl.int32), axis=0) > 0).to(
                tl.int32
            )
            t_first = tl.min(tl.where(masked, offs, S), axis=0)
            t_first_nan = (
                tl.sum(
                    (need_dd & (offs == t_first) & (score != score)).to(tl.int32),
                    axis=0,
                )
                > 0
            ).to(tl.int32)
            take_first = (t_first < S) & (t_first < blk_first_masked)
            blk_first_masked = tl.where(take_first, t_first, blk_first_masked)
            blk_first_is_nan = tl.where(take_first, t_first_nan, blk_first_is_nan)

            t_valid = need_dd & (score == score)
            t_has_valid = tl.sum(t_valid.to(tl.int32), axis=0) > 0
            t_best_sc = tl.max(tl.where(t_valid, score, -float("inf")), axis=0)
            t_best_nn = tl.min(
                tl.where(t_valid & (score == t_best_sc), offs, S), axis=0
            )
            take_v = t_has_valid & ((blk_has_valid == 0) | (t_best_sc > blk_best_score))
            blk_best_score = tl.where(take_v, t_best_sc, blk_best_score)
            blk_best_non_nan = tl.where(take_v, t_best_nn, blk_best_non_nan)
            blk_has_valid = blk_has_valid | t_has_valid.to(tl.int32)

    tl.debug_barrier()
    use_above = (st == 3) | (blk_any_above != 0)
    blk_best_pos = tl.where(blk_first_is_nan != 0, blk_first_masked, blk_best_non_nan)
    blk_still_masked = tl.full([], 0, tl.int32)
    for s0 in range(0, S, BLOCK_S):
        offs = s0 + tl.arange(0, BLOCK_S)
        in_bounds = offs < S
        base = pid * S + offs
        tok = tl.load(blocks_ptr + base, mask=in_bounds, other=0)
        masked = in_bounds & (tok.to(tl.int64) == mask_id)
        need_dd = masked & (
            tl.load(u8_ptr + np + nr + base, mask=in_bounds, other=0) != 0
        )
        above = tl.load(u8_ptr + np + 2 * nr + base, mask=in_bounds, other=0) != 0
        commit = tl.where(use_above, above, need_dd & (offs == blk_best_pos))
        pr = tl.load(i64_ptr + pr_base + base, mask=commit, other=0)
        new_tok = tl.where(commit, pr.to(tok.dtype), tok)
        tl.store(blocks_ptr + base, new_tok, mask=in_bounds)
        blk_still_masked = blk_still_masked | (
            tl.sum(
                (in_bounds & (new_tok.to(tl.int64) == mask_id)).to(tl.int32),
                axis=0,
            )
            > 0
        ).to(tl.int32)
    tl.store(status_ptr + pid, tl.where(blk_still_masked != 0, 0, 1))


def nemotron_diffusion_step(
    blocks: torch.Tensor,
    logits_2d: torch.Tensor,
    mask_id: int,
    threshold: float,
) -> list[int]:
    """Update contiguous CUDA [B, S] blocks in place and return per-block status."""
    assert blocks.ndim == 2 and logits_2d.ndim == 2
    assert blocks.is_cuda and logits_2d.is_cuda
    assert blocks.is_contiguous()
    assert logits_2d.dtype in (torch.float16, torch.bfloat16, torch.float32)
    batch_size, block_size = blocks.shape
    num_rows = blocks.numel()
    vocab_size = logits_2d.shape[-1]
    assert logits_2d.shape[0] == num_rows
    assert 0.0 < threshold <= 1.0

    dev = blocks.device
    block_v = 4096
    sm_count, warp_size, l2_bytes = _get_device_props(dev)
    max_splits_by_v = max(1, vocab_size // (2 * block_v))
    target_splits = max(1, sm_count // max(num_rows, 1))
    raw_splits = min(4, max_splits_by_v, target_splits)
    split_v = 4 if raw_splits >= 4 else (2 if raw_splits >= 2 else 1)

    block_v_dd = 512
    dd_warps = 8
    split_dd = _choose_split_dd(
        vocab_size,
        batch_size,
        num_rows,
        sm_count,
        warp_size,
        l2_bytes,
        block_v_dd=block_v_dd,
        dd_warps=dd_warps,
    )

    per_split = (
        ((vocab_size + split_v - 1) // split_v + block_v - 1) // block_v * block_v
    )
    if split_v == 1:
        per_split = vocab_size
    per_split_dd = (
        ((vocab_size + split_dd - 1) // split_dd + block_v_dd - 1)
        // block_v_dd
        * block_v_dd
    )
    if split_dd == 1:
        per_split_dd = vocab_size
    chunks_per_split = (per_split + block_v - 1) // block_v
    u = 0.5 * torch.finfo(torch.float32).eps
    raw = (block_v + (chunks_per_split + split_v) * 272 + 540) * u
    eps = (raw / (1.0 - raw)) if raw < 0.25 else 1.0
    lo = threshold - eps
    hi = threshold + eps

    num_parts = num_rows * split_v
    num_dd_parts = num_rows * split_dd
    i64_base_pr = max(3 * num_parts, 2 * num_dd_parts)
    f64_base_sc = max(3 * num_parts, 3 * num_dd_parts)
    f32_buf = torch.empty(
        (3 * num_parts + 2 * num_rows,), dtype=torch.float32, device=dev
    )
    i64_buf = torch.empty((i64_base_pr + 3 * num_rows,), dtype=torch.int64, device=dev)
    f64_buf = torch.empty((f64_base_sc + num_rows,), dtype=torch.float64, device=dev)
    u8_buf = torch.empty(
        (num_parts + 3 * num_rows + batch_size,), dtype=torch.uint8, device=dev
    )
    status = u8_buf[num_parts + 3 * num_rows :]
    block_s = max(min(triton.next_power_of_2(block_size), 1024), 32)
    step_warps = min(4, block_s // 32)

    use_linear = threshold >= torch.finfo(torch.float64).tiny
    log_thr = 0.0 if use_linear else math.ldexp(float(threshold), 200)
    thr_bits = struct.unpack("<q", struct.pack("<d", float(threshold)))[0]
    log_thr_bits = struct.unpack("<q", struct.pack("<d", log_thr))[0]
    blocks_1d = blocks.view(-1)
    stride_row = logits_2d.stride(0)
    stride_vocab = logits_2d.stride(1)
    contig_v = stride_vocab == 1
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cache_key = (
        dev_idx,
        logits_2d.dtype,
        blocks.dtype,
        split_v,
        block_size,
        use_linear,
        contig_v,
        (logits_2d.data_ptr() & 15) == 0,
        (blocks.data_ptr() & 15) == 0,
        (status.data_ptr() & 15) == 0,
    )
    kernels = _KERNEL_CACHE.get(cache_key)
    if kernels is None:
        k1 = _nemotron_row_stats_split_kernel.warmup(
            logits_2d,
            stride_row,
            stride_vocab,
            blocks_1d,
            f32_buf,
            i64_buf,
            u8_buf,
            mask_id,
            num_parts,
            vocab_size,
            per_split,
            SPLIT_V=split_v,
            BLOCK_V=block_v,
            CONTIG_V=contig_v,
            num_warps=16,
            grid=(num_rows, split_v),
        )
        k2 = _nemotron_step_fast_kernel.warmup(
            blocks,
            f32_buf,
            i64_buf,
            u8_buf,
            status,
            mask_id,
            num_rows,
            num_parts,
            i64_base_pr,
            vocab_size,
            float(lo),
            float(hi),
            float(2.0 * eps),
            SPLIT_V=split_v,
            S=block_size,
            BLOCK_S=block_s,
            num_warps=step_warps,
            grid=(batch_size,),
        )
        k3 = _nemotron_row_exact_fp64_split_kernel.warmup(
            logits_2d,
            stride_row,
            stride_vocab,
            blocks_1d,
            f32_buf,
            i64_buf,
            f64_buf,
            u8_buf,
            status,
            mask_id,
            num_rows,
            num_parts,
            vocab_size,
            per_split,
            SPLIT_V=split_v,
            S=block_size,
            BLOCK_V=2048,
            CONTIG_V=contig_v,
            num_warps=16,
            enable_fp_fusion=False,
            grid=(num_rows, split_v),
        )
        k4 = _nemotron_step_exact_kernel.warmup(
            blocks,
            f32_buf,
            i64_buf,
            f64_buf,
            u8_buf,
            status,
            mask_id,
            num_rows,
            num_parts,
            i64_base_pr,
            f64_base_sc,
            thr_bits,
            log_thr_bits,
            use_linear_thr=use_linear,
            SPLIT_V=split_v,
            S=block_size,
            BLOCK_S=block_s,
            num_warps=step_warps,
            enable_fp_fusion=False,
            grid=(batch_size,),
        )
        k5 = _nemotron_row_dd_exact_split_kernel.warmup(
            logits_2d,
            stride_row,
            stride_vocab,
            f32_buf,
            i64_buf,
            f64_buf,
            u8_buf,
            status,
            mask_id,
            num_rows,
            num_parts,
            num_dd_parts,
            split_dd,
            block_size,
            vocab_size,
            per_split_dd,
            BLOCK_V=block_v_dd,
            CONTIG_V=contig_v,
            num_warps=dd_warps,
            enable_fp_fusion=False,
            grid=(batch_size, split_dd),
        )
        k6 = _nemotron_step_dd_exact_kernel.warmup(
            blocks,
            f32_buf,
            i64_buf,
            f64_buf,
            u8_buf,
            status,
            mask_id,
            num_rows,
            num_parts,
            num_dd_parts,
            split_dd,
            i64_base_pr,
            vocab_size,
            thr_bits,
            log_thr_bits,
            use_linear_thr=use_linear,
            S=block_size,
            BLOCK_S=block_s,
            num_warps=step_warps,
            enable_fp_fusion=False,
            grid=(batch_size,),
        )
        kernels = (k1, k2, k3, k4, k5, k6)
        _KERNEL_CACHE[cache_key] = kernels

    k1, k2, k3, k4, k5, k6 = kernels
    g_rows = (num_rows, split_v, 1)
    g_dd_blk = (batch_size, split_dd, 1)
    g_blk = (batch_size, 1, 1)
    k1[g_rows](
        logits_2d,
        stride_row,
        stride_vocab,
        blocks_1d,
        f32_buf,
        i64_buf,
        u8_buf,
        mask_id,
        num_parts,
        vocab_size,
        per_split,
    )
    k2[g_blk](
        blocks,
        f32_buf,
        i64_buf,
        u8_buf,
        status,
        mask_id,
        num_rows,
        num_parts,
        i64_base_pr,
        vocab_size,
        float(lo),
        float(hi),
        float(2.0 * eps),
    )
    k3[g_rows](
        logits_2d,
        stride_row,
        stride_vocab,
        blocks_1d,
        f32_buf,
        i64_buf,
        f64_buf,
        u8_buf,
        status,
        mask_id,
        num_rows,
        num_parts,
        vocab_size,
        per_split,
    )
    k4[g_blk](
        blocks,
        f32_buf,
        i64_buf,
        f64_buf,
        u8_buf,
        status,
        mask_id,
        num_rows,
        num_parts,
        i64_base_pr,
        f64_base_sc,
        thr_bits,
        log_thr_bits,
    )
    k5[g_dd_blk](
        logits_2d,
        stride_row,
        stride_vocab,
        f32_buf,
        i64_buf,
        f64_buf,
        u8_buf,
        status,
        mask_id,
        num_rows,
        num_parts,
        num_dd_parts,
        split_dd,
        block_size,
        vocab_size,
        per_split_dd,
    )
    k6[g_blk](
        blocks,
        f32_buf,
        i64_buf,
        f64_buf,
        u8_buf,
        status,
        mask_id,
        num_rows,
        num_parts,
        num_dd_parts,
        split_dd,
        i64_base_pr,
        vocab_size,
        thr_bits,
        log_thr_bits,
    )
    return status.tolist()
