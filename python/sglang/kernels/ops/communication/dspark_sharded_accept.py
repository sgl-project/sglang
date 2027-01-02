"""
DSpark rejection sampling with the draft logits on the TP vocab shards.

The rule is ``AcceptSampling``'s without block verification: draft token x is
accepted when u * q(x) < p(x), p and q being the target's and the draft's
temperature softmax; the first rejection draws the bonus from max(p - q, 0), a
fully accepted chain from the last row's p.

With ``block_verification`` it is ``reject_sampling``'s block rule (arXiv
2403.10444, Algorithm 2): the longest prefix tau whose coin is below both
w_tau = min(w_(tau-1) * p / q, 1) and h_tau = S_tau / (S_tau + 1 - w_tau),
S_tau = sum max(w_tau * p - q, 0) over row tau; the bonus comes from that
residual (from p after a full block). One more gather carries the ranks' S_tau.

No rank holds the whole draft vocab.

The bonus follows AcceptSampling's distribution.

The target logits are either the whole vocab, read at columns [vocab_start, vocab_start + width), or this rank's vocab
shard (SGLANG_INKLING2_DSPARK_SHARDED_VERIFY), read at columns [0, width): ``target_col_offset``.
"""

from typing import Callable, Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.speculative.dspark.markov_sample import (
    _markov_sample_finish_kernel,
)

_BLOCK = 4096
_ACCEPT_STEP, _BONUS_STEP = tl.constexpr(0xFFFFFFFE), tl.constexpr(0xFFFFFFFF)


@triton.jit
def _fold(m, s, x):
    """Fold block ``x`` into the running (max, sum of exp(v - max))."""
    new_m = tl.maximum(m, tl.max(x, 0))
    ref = tl.where(new_m == -float("inf"), 0.0, new_m)
    return new_m, s * tl.exp(m - ref) + tl.sum(tl.exp(x - ref), 0)


@triton.jit
def _merge(m, s):
    """Merge the ranks' (max, sum-exp) pairs along axis 1."""
    big = tl.max(m, 1)
    ref = tl.where(big == -float("inf"), 0.0, big)
    return big, tl.sum(s * tl.exp(m - ref[:, None]), 1)


@triton.jit
def _philox(KEY, c0, row, step, OFFSET):
    """Philox words at (c0, row, step, block counter), the draft's counters."""
    lane = tl.zeros(c0.shape, tl.int64)
    return tl.philox(
        KEY,
        c0.to(tl.uint32),
        (lane + row).to(tl.uint32),
        (lane + step).to(tl.uint32),
        ((lane + tl.load(OFFSET)) & 0xFFFFFFFF).to(tl.uint32),
    )


@triton.jit
def _target_row(TARGET, row, TARGET_S, TARGET_OFF, T_ALIGN: tl.constexpr):
    """Row ``row`` of the target logits at column TARGET_OFF. T_ALIGN > 1 states that the row's offset is a multiple
    of T_ALIGN elements (true for a vocab shard whose row stride is), so that the shard's loads get the vectorization,
    and with it the reduction order, that the gathered logits get at a 16-aligned vocab_start."""
    if T_ALIGN > 1:
        return TARGET + tl.multiple_of(
            row.to(tl.int64) * TARGET_S + TARGET_OFF, T_ALIGN
        )
    return TARGET + row.to(tl.int64) * TARGET_S + TARGET_OFF


@triton.jit
def _inv_temperatures(TARGET_TEMP, TEMP, b):
    """1 / T of request b's target and draft, 1 where T is 0; only the draft's T is floored."""
    target, draft = tl.load(TARGET_TEMP + b), tl.load(TEMP + b)
    return (
        tl.where(target > 0.0, 1.0 / target, 1.0),
        tl.where(draft > 0.0, 1.0 / tl.maximum(draft, 1e-5), 1.0),
    )


@triton.jit
def _stats_kernel(
    TARGET,
    DRAFT,
    CAND,
    TARGET_TEMP,
    TEMP,
    STATS,
    TARGET_S,
    TARGET_OFF,
    START,
    WIDTH,
    PADDED,
    SLOTS: tl.constexpr,
    GAMMA: tl.constexpr,
    BLOCK: tl.constexpr,
    T_ALIGN: tl.constexpr,
):
    """
    Row r over this rank's vocab slice, logits divided by the temperature,
    target then draft: (max logit, sum-exp, drafted token's logit) padded to
    8 FP32 (32B/row) so NVLinkVocabGather meets 16B alignment. The drafted
    token's logit is -inf when another rank holds it.
    """
    r = tl.program_id(0)
    b, i = r // SLOTS, r % SLOTS
    has_x = i < SLOTS - 1
    inv_t, inv_d = _inv_temperatures(TARGET_TEMP, TEMP, b)
    target = _target_row(TARGET, r, TARGET_S, TARGET_OFF, T_ALIGN)
    draft = DRAFT + (b * GAMMA + i).to(tl.int64) * PADDED
    t_m, t_s, d_m, d_s = -float("inf"), 0.0, -float("inf"), 0.0
    for k in range(0, WIDTH, BLOCK):
        j = k + tl.arange(0, BLOCK)
        t = tl.load(target + j, j < WIDTH, -float("inf")).to(tl.float32)
        d = tl.load(draft + j, has_x & (j < WIDTH), -float("inf")).to(tl.float32)
        t_m, t_s = _fold(t_m, t_s, t * inv_t)
        d_m, d_s = _fold(d_m, d_s, d * inv_d)
    x = tl.load(CAND + r + 1, has_x, -1) - START
    own = has_x & (x >= 0) & (x < WIDTH)
    out = STATS + r * 8
    tl.store(out, t_m)
    tl.store(out + 1, t_s)
    tl.store(out + 2, tl.load(target + x, own, -float("inf")).to(tl.float32) * inv_t)
    tl.store(out + 3, d_m)
    tl.store(out + 4, d_s)
    tl.store(out + 5, tl.load(draft + x, own, -float("inf")).to(tl.float32) * inv_d)
    tl.store(out + 6, 0.0)
    tl.store(out + 7, 0.0)


@triton.jit
def _bonus_race(bits, mass, j, valid, START, part):
    """(max key, its token id) of this block's exponential race over the tokens with mass. A block without one
    reports 0x7FFFFFFF, the finish kernel's "no candidate"; the first block offers token 0 instead, so that a
    row without any mass still gets an id."""
    # Uniform in (0, 1): a zero word would give zero noise and win outright; a word near 2^32 rounds to 1 in
    # FP32, an infinite noise that would tie every key at -inf.
    u = tl.minimum((bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10, 1.0 - 2.0**-24)
    noise = -libdevice.log1p(-u)
    supported = valid & (mass > 0.0)
    key = tl.where(supported, tl.log(mass) - tl.log(noise), -float("inf"))
    top = tl.max(key, 0)
    idx = tl.min(tl.where(supported & (key == top), j + START, 0x7FFFFFFF), 0)
    return top, tl.where((idx == 0x7FFFFFFF) & (part == 0) & (START == 0), 0, idx)


@triton.jit
def _accept_kernel(
    STATS,
    TARGET,
    DRAFT,
    CAND,
    TARGET_TEMP,
    TEMP,
    VERIFY_LENS,
    KEY,
    OFFSET,
    LENS,
    PARTIAL,
    BS,
    TARGET_S,
    TARGET_OFF,
    START,
    WIDTH,
    PADDED,
    PARTS,
    SIM_LEN,
    SLOTS: tl.constexpr,
    SLOTS_P2: tl.constexpr,
    GAMMA: tl.constexpr,
    WORLD: tl.constexpr,
    WORLD_P2: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    HAS_SIM: tl.constexpr,
    SIM_LEN_PER_ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    T_ALIGN: tl.constexpr,
):
    """
    For request b and vocab block ``part``:
    1. merge the ranks' stats into p(x) and q(x)
    2. find the accepted length, capped by VERIFY_LENS; block 0 writes LENS
    3. race this block of the bonus row for one bonus candidate; the mass is
       max(p - q, 0) after a rejection and p after a full chain (or simulated)
    """
    b, part = tl.program_id(0), tl.program_id(1)

    # 1. Merge the ranks' stats into p(x) and q(x).
    slot = tl.arange(0, SLOTS_P2)
    rank = tl.arange(0, WORLD_P2)
    mask = (slot < SLOTS)[:, None] & (rank < WORLD)[None, :]
    stats = STATS + (rank[None, :] * BS * SLOTS + b * SLOTS + slot[:, None]) * 8
    t_m, t_s = _merge(
        tl.load(stats, mask, -float("inf")), tl.load(stats + 1, mask, 0.0)
    )
    d_m, d_s = _merge(
        tl.load(stats + 3, mask, -float("inf")), tl.load(stats + 4, mask, 0.0)
    )
    safe_t_s = tl.where(t_s > 0.0, t_s, 1.0)
    safe_d_s = tl.where(d_s > 0.0, d_s, 1.0)
    p_x = tl.where(
        t_s > 0.0,
        tl.exp(tl.max(tl.load(stats + 2, mask, -float("inf")), 1) - t_m) / safe_t_s,
        0.0,
    )
    q_x = tl.where(
        d_s > 0.0,
        tl.exp(tl.max(tl.load(stats + 5, mask, -float("inf")), 1) - d_m) / safe_d_s,
        0.0,
    )

    # 2. Accepted length, capped by VERIFY_LENS; block 0 writes LENS.
    u, _, _, _ = _philox(KEY, slot, b, _ACCEPT_STEP, OFFSET)
    ok = (q_x > 0.0) & (tl.uint_to_uniform_float(u) * q_x < p_x)
    accepted = tl.min(tl.where((slot < SLOTS - 1) & ~ok, slot, SLOTS - 1), 0)
    if HAS_SIM:
        sim_ptr = SIM_LEN + b if SIM_LEN_PER_ROW else SIM_LEN
        accepted = tl.load(sim_ptr).to(tl.int32)
    capped = accepted
    if HAS_CUTOFF:
        capped = tl.minimum(accepted, tl.load(VERIFY_LENS + b).to(tl.int32) - 1)
    if part == 0:
        # A trimmed chain ends on its accepted draft token, not on a draw.
        fixed = tl.load(CAND + b * SLOTS + capped + 1, capped < accepted, -1)
        tl.store(LENS + b, capped)
        tl.store(LENS + BS + b, accepted - capped)
        tl.store(LENS + 2 * BS + b, fixed.to(tl.int32))

    # 3. Race this block of the bonus row for one bonus candidate.
    at = slot == accepted
    t_m, t_s = tl.sum(tl.where(at, t_m, 0.0), 0), tl.sum(tl.where(at, t_s, 0.0), 0)
    d_m, d_s = tl.sum(tl.where(at, d_m, 0.0), 0), tl.sum(tl.where(at, d_s, 0.0), 0)
    j = part * BLOCK + tl.arange(0, BLOCK)
    valid = j < WIDTH
    inv_t, inv_d = _inv_temperatures(TARGET_TEMP, TEMP, b)
    t_row = _target_row(TARGET, b * SLOTS + accepted, TARGET_S, TARGET_OFF, T_ALIGN)
    t = tl.load(t_row + j, valid, -float("inf")).to(tl.float32)
    p = tl.where(
        t_s > 0.0, tl.exp(t * inv_t - t_m) / tl.where(t_s > 0.0, t_s, 1.0), 0.0
    )
    if HAS_SIM:
        mass = p
    else:
        residual = accepted < SLOTS - 1
        d_row = DRAFT + (b * GAMMA + accepted).to(tl.int64) * PADDED
        d = tl.load(d_row + j, valid & residual, -float("inf")).to(tl.float32)
        q = tl.where(
            d_s > 0.0, tl.exp(d * inv_d - d_m) / tl.where(d_s > 0.0, d_s, 1.0), 0.0
        )
        mass = tl.where(residual, tl.maximum(p - q, 0.0), p)
    # Word k of a Philox call goes to token 4 * quad + k, keyed by global ids.
    quad = (part * BLOCK + START) // 4 + tl.arange(0, BLOCK // 4)
    w0, w1, w2, w3 = _philox(KEY, quad, b, _BONUS_STEP, OFFSET)
    bits = tl.interleave(tl.interleave(w0, w2), tl.interleave(w1, w3))
    top, idx = _bonus_race(bits, mass, j, valid, START, part)
    tl.store(PARTIAL + (b * PARTS + part) * 2, top)
    tl.store(PARTIAL + (b * PARTS + part) * 2 + 1, idx.to(tl.float32, bitcast=True))


@triton.jit
def _block_row_stats(
    STATS,
    BS,
    b,
    SLOTS: tl.constexpr,
    SLOTS_P2: tl.constexpr,
    WORLD: tl.constexpr,
    WORLD_P2: tl.constexpr,
):
    """``_accept_kernel``'s step 1 for request b: per slot, the merged normalizers and p(x), q(x)."""
    slot = tl.arange(0, SLOTS_P2)
    rank = tl.arange(0, WORLD_P2)
    mask = (slot < SLOTS)[:, None] & (rank < WORLD)[None, :]
    stats = STATS + (rank[None, :] * BS * SLOTS + b * SLOTS + slot[:, None]) * 8
    t_m, t_s = _merge(
        tl.load(stats, mask, -float("inf")), tl.load(stats + 1, mask, 0.0)
    )
    d_m, d_s = _merge(
        tl.load(stats + 3, mask, -float("inf")), tl.load(stats + 4, mask, 0.0)
    )
    p_x = tl.exp(tl.max(tl.load(stats + 2, mask, -float("inf")), 1) - t_m) / t_s
    # A masked (d_s = 0) or NaN draft row is a zero proposal, as on the whole vocab.
    q_x = tl.where(
        d_s > 0.0,
        tl.exp(tl.max(tl.load(stats + 5, mask, -float("inf")), 1) - d_m) / d_s,
        0.0,
    )
    return slot, t_m, t_s, d_m, d_s, p_x, q_x


@triton.jit
def _block_weights(slot, p_x, q_x, SLOTS: tl.constexpr):
    """w at each slot: w_0 = 1, w_tau = min(w_(tau-1) * p / q, 1), 0 where q is not positive."""
    w = 1.0
    wv = tl.where(slot == 0, 1.0, 0.0)
    for s in tl.static_range(0, SLOTS - 1):
        p = tl.sum(tl.where(slot == s, p_x, 0.0), 0)
        q = tl.sum(tl.where(slot == s, q_x, 0.0), 0)
        # The merged q of a near one-hot draft can round a few ulp above 1 when
        # logits / T is inexact; as a probability it is 1 (the whole-vocab q never exceeds 1).
        w = tl.where(q > 0.0, tl.minimum(w * p / tl.minimum(q, 1.0), 1.0), 0.0)
        wv = tl.where(slot == s + 1, w, wv)
    return wv


@triton.jit
def _pick(slot, v, i):
    return tl.sum(tl.where(slot == i, v, 0.0), 0)


@triton.jit
def _block_mass_kernel(
    STATS,
    TARGET,
    DRAFT,
    TARGET_TEMP,
    TEMP,
    MASS,
    BS,
    TARGET_S,
    TARGET_OFF,
    WIDTH,
    PADDED,
    PARTS,
    SLOTS: tl.constexpr,
    SLOTS_P2: tl.constexpr,
    GAMMA: tl.constexpr,
    WORLD: tl.constexpr,
    WORLD_P2: tl.constexpr,
    BLOCK: tl.constexpr,
    T_ALIGN: tl.constexpr,
):
    """For request b and vocab block ``part``: this rank's partial S_tau, tau = 1 .. SLOTS - 2,
    at MASS[b, tau * PARTS + part]; columns tau = 0 and SLOTS - 1 hold 0."""
    b, part = tl.program_id(0), tl.program_id(1)
    slot, t_m, t_s, d_m, d_s, p_x, q_x = _block_row_stats(
        STATS, BS, b, SLOTS, SLOTS_P2, WORLD, WORLD_P2
    )
    wv = _block_weights(slot, p_x, q_x, SLOTS)
    j = part * BLOCK + tl.arange(0, BLOCK)
    valid = j < WIDTH
    inv_t, inv_d = _inv_temperatures(TARGET_TEMP, TEMP, b)
    out = MASS + b * (SLOTS * PARTS) + part
    tl.store(out, 0.0)
    tl.store(out + (SLOTS - 1) * PARTS, 0.0)
    for tau in tl.static_range(1, SLOTS - 1):
        w = _pick(slot, wv, tau)
        t_row = _target_row(TARGET, b * SLOTS + tau, TARGET_S, TARGET_OFF, T_ALIGN)
        t = tl.load(t_row + j, valid, -float("inf")).to(tl.float32)
        d_row = DRAFT + (b * GAMMA + tau).to(tl.int64) * PADDED
        d = tl.load(d_row + j, valid, -float("inf")).to(tl.float32)
        p = tl.exp(t * inv_t - _pick(slot, t_m, tau)) / _pick(slot, t_s, tau)
        ds = _pick(slot, d_s, tau)
        q = tl.where(ds > 0.0, tl.exp(d * inv_d - _pick(slot, d_m, tau)) / ds, 0.0)
        residual = tl.where(valid, tl.maximum(w * p - q, 0.0), 0.0)
        tl.store(out + tau * PARTS, tl.sum(residual, 0))


@triton.jit
def _block_accept_kernel(
    STATS,
    MASS,
    TARGET,
    DRAFT,
    CAND,
    TARGET_TEMP,
    TEMP,
    VERIFY_LENS,
    KEY,
    OFFSET,
    LENS,
    PARTIAL,
    BS,
    TARGET_S,
    TARGET_OFF,
    START,
    WIDTH,
    PADDED,
    PARTS,
    SLOTS: tl.constexpr,
    SLOTS_P2: tl.constexpr,
    GAMMA: tl.constexpr,
    WORLD: tl.constexpr,
    WORLD_P2: tl.constexpr,
    PARTS_P2: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    BLOCK: tl.constexpr,
    T_ALIGN: tl.constexpr,
):
    """``_accept_kernel`` with the block rule: every program and rank finds the same
    accepted length, block 0 writes LENS, and block ``part`` races its share of the
    bonus row with mass max(w_tau * p - q, 0), or p after a full block."""
    b, part = tl.program_id(0), tl.program_id(1)
    slot, t_m, t_s, d_m, d_s, p_x, q_x = _block_row_stats(
        STATS, BS, b, SLOTS, SLOTS_P2, WORLD, WORLD_P2
    )
    wv = _block_weights(slot, p_x, q_x, SLOTS)

    # S_tau: the ranks' block partials summed in one fixed order, the same on every rank.
    i = tl.arange(0, WORLD_P2 * PARTS_P2)
    rk, pt = i // PARTS_P2, i % PARTS_P2
    sm = (rk < WORLD) & (pt < PARTS)
    sv = tl.zeros((SLOTS_P2,), dtype=tl.float32)
    for tau in tl.static_range(1, SLOTS - 1):
        s_ptr = MASS + (rk * BS + b) * (SLOTS * PARTS) + tau * PARTS + pt
        sv = tl.where(slot == tau, tl.sum(tl.load(s_ptr, sm, 0.0), 0), sv)
    h = tl.where((wv > 0.0) & (wv < 1.0), sv / (sv + 1.0 - wv), wv)
    h = tl.where(slot == SLOTS - 1, wv, h)
    # Prefix tau takes the token-wise accept's coin of slot tau - 1.
    u, _, _, _ = _philox(KEY, slot - 1, b, _ACCEPT_STEP, OFFSET)
    eta = tl.uint_to_uniform_float(u)
    ok = (slot >= 1) & (slot < SLOTS) & (eta < wv) & (eta < h)
    num_correct = tl.max(tl.where(ok, slot, 0), 0)
    capped = num_correct
    if HAS_CUTOFF:
        capped = tl.minimum(num_correct, tl.load(VERIFY_LENS + b).to(tl.int32) - 1)
    if part == 0:
        fixed = tl.load(CAND + b * SLOTS + capped + 1, capped < num_correct, -1)
        tl.store(LENS + b, capped)
        tl.store(LENS + BS + b, num_correct - capped)
        tl.store(LENS + 2 * BS + b, fixed.to(tl.int32))

    # _accept_kernel's bonus race on row num_correct, its p scaled by w.
    at = slot == num_correct
    t_m, t_s = tl.sum(tl.where(at, t_m, 0.0), 0), tl.sum(tl.where(at, t_s, 0.0), 0)
    d_m, d_s = tl.sum(tl.where(at, d_m, 0.0), 0), tl.sum(tl.where(at, d_s, 0.0), 0)
    w = tl.sum(tl.where(at, wv, 0.0), 0)
    residual = num_correct < SLOTS - 1
    j = part * BLOCK + tl.arange(0, BLOCK)
    valid = j < WIDTH
    inv_t, inv_d = _inv_temperatures(TARGET_TEMP, TEMP, b)
    t_row = _target_row(TARGET, b * SLOTS + num_correct, TARGET_S, TARGET_OFF, T_ALIGN)
    t = tl.load(t_row + j, valid, -float("inf")).to(tl.float32)
    d_row = DRAFT + (b * GAMMA + num_correct).to(tl.int64) * PADDED
    d = tl.load(d_row + j, valid & residual, -float("inf")).to(tl.float32)
    p = tl.exp(t * inv_t - t_m) / t_s
    q = tl.where(d_s > 0.0, tl.exp(d * inv_d - d_m) / d_s, 0.0)
    mass = tl.where(residual, tl.maximum(w * p - q, 0.0), p)
    quad = (part * BLOCK + START) // 4 + tl.arange(0, BLOCK // 4)
    w0, w1, w2, w3 = _philox(KEY, quad, b, _BONUS_STEP, OFFSET)
    bits = tl.interleave(tl.interleave(w0, w2), tl.interleave(w1, w3))
    top, idx = _bonus_race(bits, mass, j, valid, START, part)
    tl.store(PARTIAL + (b * PARTS + part) * 2, top)
    tl.store(PARTIAL + (b * PARTS + part) * 2 + 1, idx.to(tl.float32, bitcast=True))


def _accept_block_sharded(
    *,
    stats: torch.Tensor,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    target_temperatures: torch.Tensor,
    temperatures: torch.Tensor,
    vocab_start: int,
    width: int,
    gather_stacked: Callable[[torch.Tensor], torch.Tensor],
    key: int,
    offset: torch.Tensor,
    verify_lens: Optional[torch.Tensor],
    target_off: int,
    target_row_align: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``accept_sampling_sharded`` with the block rule, from the ranks' gathered ``stats``."""
    bs, slots = candidates.shape
    _, gamma, padded = draft_logits.shape
    device = candidates.device
    parts = triton.cdiv(padded, _BLOCK)
    world = stats.shape[0] // (bs * slots)

    # Per request and prefix length: this rank's residual mass, per vocab block
    mass = torch.empty((bs, slots * parts), dtype=torch.float32, device=device)
    _block_mass_kernel[(bs, parts)](
        stats,
        target_logits,
        draft_logits,
        target_temperatures,
        temperatures,
        mass,
        bs,
        target_logits.stride(0),
        target_off,
        width,
        padded,
        parts,
        slots,
        triton.next_power_of_2(slots),
        gamma,
        world,
        triton.next_power_of_2(world),
        _BLOCK,
        target_row_align,
        num_warps=8,
    )
    mass = gather_stacked(mass)

    # Rows: (correct_len, cap_trim_lens, bonus token_id if capped else -1)
    lens = torch.empty((3, bs), dtype=torch.int32, device=device)
    # Per vocab block: (max key, token_id)
    partial = torch.empty((bs, parts * 2), dtype=torch.float32, device=device)
    _block_accept_kernel[(bs, parts)](
        stats,
        mass,
        target_logits,
        draft_logits,
        candidates,
        target_temperatures,
        temperatures,
        lens if verify_lens is None else verify_lens,  # unread without a cutoff
        key,
        offset,
        lens,
        partial,
        bs,
        target_logits.stride(0),
        target_off,
        vocab_start,
        width,
        padded,
        parts,
        slots,
        triton.next_power_of_2(slots),
        gamma,
        world,
        triton.next_power_of_2(world),
        triton.next_power_of_2(parts),
        verify_lens is not None,
        _BLOCK,
        target_row_align,
        num_warps=8,
    )
    gathered = gather_stacked(partial)
    drawn = torch.empty((bs,), dtype=torch.int64, device=device)
    _markov_sample_finish_kernel[(bs,)](
        gathered,
        drawn,
        bs,
        parts,
        world,
        triton.next_power_of_2(parts * world),
        num_warps=4,
    )
    correct_len, cap_trim_lens, fixed = lens
    return correct_len, torch.where(fixed >= 0, fixed.long(), drawn), cap_trim_lens


def accept_sampling_sharded(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    temperatures: torch.Tensor,
    vocab_start: int,
    width: int,
    gather_stacked: Callable[[torch.Tensor], torch.Tensor],
    key: int,
    offset: torch.Tensor,
    verify_lens: Optional[torch.Tensor] = None,
    target_sharded: bool = False,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    target_col_offset: Optional[int] = None,
    target_row_align: int = 1,
    block_verification: bool = False,
    target_temperatures: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (correct_len int32, bonus int64, cap_trim_lens int32), each [bs].

    candidates     [bs, slots]
    target_logits  [bs * slots, vocab], or [bs * slots, >= width] for a vocab shard
    draft_logits   [bs, gamma, padded]
    temperatures   [bs], the draft's
    target_temperatures  [bs], the target's, which have no 1e-5 floor; default: temperatures
    key, offset    the draft's Philox key and its block counter
    target_col_offset  overrides the default column (0 for target_sharded, otherwise vocab_start)
    target_row_align   > 1: every target row offset is a multiple of it (_target_row)
    block_verification  the block rule instead of the token-wise one (three gathers instead of two)
    """
    bs, slots = candidates.shape
    _, gamma, padded = draft_logits.shape
    assert slots - 1 <= gamma and target_logits.stride(1) == 1
    assert candidates.is_contiguous() and draft_logits.is_contiguous()
    assert vocab_start % 4 == 0, vocab_start
    target_off = (
        (0 if target_sharded else vocab_start)
        if target_col_offset is None
        else target_col_offset
    )
    assert 0 <= target_off <= target_logits.shape[1] - width, target_off
    assert target_row_align >= 1, target_row_align
    assert target_row_align == 1 or (
        target_logits.stride(0) % target_row_align == 0
        and target_off % target_row_align == 0
    )

    if target_temperatures is None:
        target_temperatures = temperatures
    device = candidates.device
    parts = 2 * triton.cdiv(padded, 2 * _BLOCK)

    # Per row, target then draft: (max logit, sum-exp, drafted token's logit),
    # padded to 8 FP32 (32B/row) so NVLinkVocabGather meets 16B alignment.
    stats = torch.empty((bs * slots, 8), dtype=torch.float32, device=device)
    _stats_kernel[(bs * slots,)](
        target_logits,
        draft_logits,
        candidates,
        target_temperatures,
        temperatures,
        stats,
        target_logits.stride(0),
        target_off,
        vocab_start,
        width,
        padded,
        slots,
        gamma,
        _BLOCK,
        target_row_align,
        num_warps=8,
    )
    stats = gather_stacked(stats)
    if block_verification:
        return _accept_block_sharded(
            stats=stats,
            candidates=candidates,
            target_logits=target_logits,
            draft_logits=draft_logits,
            target_temperatures=target_temperatures,
            temperatures=temperatures,
            vocab_start=vocab_start,
            width=width,
            gather_stacked=gather_stacked,
            key=key,
            offset=offset,
            verify_lens=verify_lens,
            target_off=target_off,
            target_row_align=target_row_align,
        )
    world = stats.shape[0] // (bs * slots)

    sim_len_per_row = (
        simulated_num_correct_drafts is not None
        and simulated_num_correct_drafts.numel() > 1
    )
    if sim_len_per_row:
        assert (
            simulated_num_correct_drafts.is_contiguous()
            and simulated_num_correct_drafts.shape[0] >= bs
        )
    # Rows: (correct_len, cap_trim_lens, bonus token_id if capped else -1)
    lens = torch.empty((3, bs), dtype=torch.int32, device=device)
    # Per vocab block: (max key, token_id)
    partial = torch.empty((bs, parts * 2), dtype=torch.float32, device=device)
    _accept_kernel[(bs, parts)](
        stats,
        target_logits,
        draft_logits,
        candidates,
        target_temperatures,
        temperatures,
        lens if verify_lens is None else verify_lens,  # unread without a cutoff
        key,
        offset,
        lens,
        partial,
        bs,
        target_logits.stride(0),
        target_off,
        vocab_start,
        width,
        padded,
        parts,
        (
            offset
            if simulated_num_correct_drafts is None
            else simulated_num_correct_drafts
        ),
        slots,
        triton.next_power_of_2(slots),
        gamma,
        world,
        triton.next_power_of_2(world),
        verify_lens is not None,
        simulated_num_correct_drafts is not None,
        sim_len_per_row,
        _BLOCK,
        target_row_align,
        num_warps=8,
    )
    gathered = gather_stacked(partial)
    drawn = torch.empty((bs,), dtype=torch.int64, device=device)
    _markov_sample_finish_kernel[(bs,)](
        gathered,
        drawn,
        bs,
        parts,
        world,
        triton.next_power_of_2(parts * world),
        num_warps=4,
    )
    correct_len, cap_trim_lens, fixed = lens
    return correct_len, torch.where(fixed >= 0, fixed.long(), drawn), cap_trim_lens
