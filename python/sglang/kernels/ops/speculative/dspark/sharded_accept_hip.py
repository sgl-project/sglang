"""
DSpark rejection sampling with the draft logits on the TP vocab shards.

Under token-wise verification, draft token x is
accepted when u * q(x) < p(x), p and q being the target's and the draft's
temperature softmax; the first rejection draws the bonus from max(p - q, 0), a
fully accepted chain from the last row's p.

Under block verification, the TP group also sums the positive residual mass
after each internal prefix. Each rank then applies the same backward acceptance
scan and draws from the scaled residual using the shared Philox key.

The bonus follows AcceptSampling's distribution.
"""

from typing import Callable, Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
    _assert_supported_bonus,
    _log_positive_difference,
)
from sglang.kernels.ops.speculative.dspark.markov_sample import (
    _exponential_noise_from_word,
    _markov_sample_finish_kernel,
)

_BLOCK = 4096
_ACCEPT_STEP, _BONUS_STEP = tl.constexpr(0xFFFFFFFE), tl.constexpr(0xFFFFFFFF)


@triton.jit
def _fold(m, s, x, temp):
    """Fold block ``x`` into the running (max, sum of exp(v - max))."""
    new_m = tl.maximum(m, tl.max(x, 0))
    ref = tl.where(new_m == -float("inf"), 0.0, new_m)
    return new_m, s * tl.exp((m - ref) / temp) + tl.sum(tl.exp((x - ref) / temp), 0)


@triton.jit
def _merge(m, s, temp):
    """Merge the ranks' (max, sum-exp) pairs along axis 1."""
    big = tl.max(m, 1)
    ref = tl.where(big == -float("inf"), 0.0, big)
    return big, tl.sum(s * tl.exp((m - ref[:, None]) / temp), 1)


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
def _stats_kernel(
    TARGET,
    DRAFT,
    CAND,
    TEMP,
    TARGET_TEMP,
    STATS,
    TARGET_S,
    START,
    WIDTH,
    PADDED,
    SLOTS: tl.constexpr,
    GAMMA: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_VERIFY: tl.constexpr,
):
    """
    Row r over this rank's vocab slice, logits divided by the temperature,
    target then draft: (max logit, sum-exp, drafted token's logit). The drafted
    token's logit is -inf when another rank holds it.
    """
    r = tl.program_id(0)
    b, i = r // SLOTS, r % SLOTS
    has_x = i < SLOTS - 1
    inv_t = 1.0 / tl.maximum(tl.load(TEMP + b), 1e-5)
    t_temp = tl.load(TARGET_TEMP + b)
    d_temp = tl.maximum(tl.load(TEMP + b), 1e-5)
    target = TARGET + r.to(tl.int64) * TARGET_S + START
    draft = DRAFT + (b * GAMMA + i).to(tl.int64) * PADDED
    t_m, t_s, d_m, d_s = -float("inf"), 0.0, -float("inf"), 0.0
    for k in range(0, WIDTH, BLOCK):
        j = k + tl.arange(0, BLOCK)
        t = tl.load(target + j, j < WIDTH, -float("inf")).to(tl.float32)
        d = tl.load(draft + j, has_x & (j < WIDTH), -float("inf")).to(tl.float32)
        if not BLOCK_VERIFY:
            t = t * inv_t
            d = d * inv_t
        t_m, t_s = _fold(t_m, t_s, t, t_temp if BLOCK_VERIFY else 1.0)
        d_m, d_s = _fold(d_m, d_s, d, d_temp if BLOCK_VERIFY else 1.0)
    x = tl.load(CAND + r + 1, has_x, -1) - START
    own = has_x & (x >= 0) & (x < WIDTH)
    out = STATS + r * 6
    tl.store(out, t_m)
    tl.store(out + 1, t_s)
    tx = tl.load(target + x, own, -float("inf")).to(tl.float32)
    dx = tl.load(draft + x, own, -float("inf")).to(tl.float32)
    tl.store(out + 2, tx if BLOCK_VERIFY else tx * inv_t)
    tl.store(out + 3, d_m)
    tl.store(out + 4, d_s)
    tl.store(out + 5, dx if BLOCK_VERIFY else dx * inv_t)


@triton.jit
def _merge_stats(
    STATS,
    b,
    BS,
    t_temp,
    d_temp,
    SLOTS: tl.constexpr,
    SLOTS_P2: tl.constexpr,
    WORLD: tl.constexpr,
    WORLD_P2: tl.constexpr,
    BLOCK_VERIFY: tl.constexpr,
):
    slot = tl.arange(0, SLOTS_P2)
    rank = tl.arange(0, WORLD_P2)
    mask = (slot < SLOTS)[:, None] & (rank < WORLD)[None, :]
    stats = STATS + (rank[None, :] * BS * SLOTS + b * SLOTS + slot[:, None]) * 6
    t_m, t_s = _merge(
        tl.load(stats, mask, -float("inf")), tl.load(stats + 1, mask, 0.0), t_temp
    )
    d_m, d_s = _merge(
        tl.load(stats + 3, mask, -float("inf")), tl.load(stats + 4, mask, 0.0), d_temp
    )
    tx = (tl.max(tl.load(stats + 2, mask, -float("inf")), 1) - t_m) / t_temp
    dx = (tl.max(tl.load(stats + 5, mask, -float("inf")), 1) - d_m) / d_temp
    if BLOCK_VERIFY:
        # Log probabilities avoid underflow at candidate tokens.
        p_x = tx - tl.log(t_s)
        q_x = dx - tl.log(d_s)
    else:
        p_x = tl.exp(tx) / t_s
        q_x = tl.exp(dx) / d_s
    return t_m, t_s, d_m, d_s, p_x, q_x


@triton.jit
def _log_prefix_scales(p_x, q_x, slot, SLOTS: tl.constexpr):
    # The scale behind prefix i is stored in lane i; lane 0 is the empty prefix.
    scale = tl.full((), 0.0, tl.float32)
    scales = tl.full(slot.shape, 0.0, tl.float32)
    for i in tl.static_range(1, SLOTS):
        p = tl.sum(tl.where(slot == i - 1, p_x, 0.0), 0)
        q = tl.sum(tl.where(slot == i - 1, q_x, 0.0), 0)
        scale = tl.where(
            q > -float("inf"), tl.minimum(scale + (p - q), 0.0), -float("inf")
        )
        scales = tl.where(slot == i, scale, scales)
    return scales


@triton.jit
def _block_mass_kernel(
    STATS,
    TARGET,
    DRAFT,
    TEMP,
    TARGET_TEMP,
    MASS,
    BS,
    TARGET_S,
    START,
    WIDTH,
    PADDED,
    PARTS,
    SLOTS: tl.constexpr,
    SLOTS_P2: tl.constexpr,
    GAMMA: tl.constexpr,
    WORLD: tl.constexpr,
    WORLD_P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b, step, part = tl.program_id(0), tl.program_id(1) + 1, tl.program_id(2)
    t_temp = tl.load(TARGET_TEMP + b)
    d_temp = tl.maximum(tl.load(TEMP + b), 1e-5)
    t_m, t_s, d_m, d_s, p_x, q_x = _merge_stats(
        STATS, b, BS, t_temp, d_temp, SLOTS, SLOTS_P2, WORLD, WORLD_P2, True
    )
    slot = tl.arange(0, SLOTS_P2)
    scales = _log_prefix_scales(p_x, q_x, slot, SLOTS)
    at = slot == step
    scale = tl.sum(tl.where(at, scales, 0.0), 0)
    mass = 0.0
    if (scale > -float("inf")) & (scale < 0.0):
        j = part * BLOCK + tl.arange(0, BLOCK)
        t_row = TARGET + (b * SLOTS + step).to(tl.int64) * TARGET_S + START
        d_row = DRAFT + (b * GAMMA + step).to(tl.int64) * PADDED
        t = tl.load(t_row + j, j < WIDTH, -float("inf")).to(tl.float32)
        d = tl.load(d_row + j, j < WIDTH, -float("inf")).to(tl.float32)
        log_p = (t - tl.sum(tl.where(at, t_m, 0.0), 0)) / t_temp - tl.log(
            tl.sum(tl.where(at, t_s, 0.0), 0)
        )
        log_q = (d - tl.sum(tl.where(at, d_m, 0.0), 0)) / d_temp - tl.log(
            tl.sum(tl.where(at, d_s, 0.0), 0)
        )
        log_mass = _log_positive_difference(scale + log_p, log_q)
        mass = tl.sum(tl.where(j < WIDTH, tl.exp(log_mass), 0.0), 0)
    tl.store(MASS + (b * (SLOTS - 2) + step - 1) * PARTS + part, mass)


@triton.jit
def _accept_kernel(
    STATS,
    TARGET,
    DRAFT,
    CAND,
    TEMP,
    TARGET_TEMP,
    BLOCK_MASS,
    VERIFY_LENS,
    KEY,
    OFFSET,
    LENS,
    PARTIAL,
    BS,
    TARGET_S,
    START,
    WIDTH,
    PADDED,
    PARTS,
    SLOTS: tl.constexpr,
    SLOTS_P2: tl.constexpr,
    GAMMA: tl.constexpr,
    WORLD: tl.constexpr,
    WORLD_P2: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    BLOCK_VERIFY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    For request b and vocab block ``part``:
    1. merge the ranks' stats into p(x) and q(x)
    2. find the accepted length, capped by VERIFY_LENS; block 0 writes LENS
    3. race this block of the bonus row for one bonus candidate; the mass is
       max(p - q, 0) after a rejection and p after a full chain
    """
    b, part = tl.program_id(0), tl.program_id(1)

    # 1. Merge the ranks' stats into p(x) and q(x).
    slot = tl.arange(0, SLOTS_P2)
    inv_t = 1.0 / tl.maximum(tl.load(TEMP + b), 1e-5)
    t_m, t_s, d_m, d_s, p_x, q_x = _merge_stats(
        STATS,
        b,
        BS,
        tl.load(TARGET_TEMP + b) if BLOCK_VERIFY else 1.0,
        tl.maximum(tl.load(TEMP + b), 1e-5) if BLOCK_VERIFY else 1.0,
        SLOTS,
        SLOTS_P2,
        WORLD,
        WORLD_P2,
        BLOCK_VERIFY,
    )

    # 2. Accepted length, capped by VERIFY_LENS; block 0 writes LENS.
    u, _, _, _ = _philox(KEY, slot, b, _ACCEPT_STEP, OFFSET)
    cap = SLOTS - 1
    if HAS_CUTOFF:
        cap = tl.maximum(tl.load(VERIFY_LENS + b).to(tl.int32) - 1, 0)
    log_res_scale = 0.0
    if BLOCK_VERIFY:
        top = tl.minimum(cap + 1, SLOTS - 1)
        scales = _log_prefix_scales(p_x, q_x, slot, SLOTS)
        # Each eligible prefix has an independent coin. The longest success wins.
        internal = (slot > 0) & (slot < top) & (scales > -float("inf")) & (scales < 0.0)
        mass = tl.load(BLOCK_MASS + b * (SLOTS - 2) + slot - 1, internal, 0.0)
        probs = tl.where(
            internal, mass / (mass - libdevice.expm1(scales)), tl.exp(scales)
        )
        ok = (slot > 0) & (slot <= top) & (tl.uint_to_uniform_float(u) < probs)
        accepted = tl.max(tl.where(ok, slot, 0), 0)
        log_res_scale = tl.sum(tl.where(slot == accepted, scales, 0.0), 0)
    else:
        ok = (q_x > 0.0) & (tl.uint_to_uniform_float(u) * q_x < p_x)
        accepted = tl.min(tl.where((slot < SLOTS - 1) & ~ok, slot, SLOTS - 1), 0)
    capped = tl.minimum(accepted, cap)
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
    residual = accepted < SLOTS - 1
    j = part * BLOCK + tl.arange(0, BLOCK)
    valid = j < WIDTH
    inv_t = 1.0 / tl.maximum(tl.load(TEMP + b), 1e-5)
    t_row = TARGET + (b * SLOTS + accepted).to(tl.int64) * TARGET_S + START
    t = tl.load(t_row + j, valid, -float("inf")).to(tl.float32)
    d_row = DRAFT + (b * GAMMA + accepted).to(tl.int64) * PADDED
    d = tl.load(d_row + j, valid & residual, -float("inf")).to(tl.float32)
    if BLOCK_VERIFY:
        log_p = (t - t_m) / tl.load(TARGET_TEMP + b) - tl.log(t_s)
        log_q = (d - d_m) / tl.maximum(tl.load(TEMP + b), 1e-5) - tl.log(d_s)
        log_mass = tl.where(
            residual, _log_positive_difference(log_res_scale + log_p, log_q), log_p
        )
    else:
        p = tl.exp(t * inv_t - t_m) / t_s
        q = tl.exp(d * inv_t - d_m) / d_s
        mass = tl.where(residual, tl.maximum(p - q, 0.0), p)
        log_mass = tl.where(mass > 0.0, tl.log(mass), -float("inf"))
    # Word k of a Philox call goes to token 4 * quad + k, keyed by global ids.
    quad = (part * BLOCK + START) // 4 + tl.arange(0, BLOCK // 4)
    w0, w1, w2, w3 = _philox(KEY, quad, b, _BONUS_STEP, OFFSET)
    bits = tl.interleave(tl.interleave(w0, w2), tl.interleave(w1, w3))
    # Uniform in (0, 1]: a zero word would give zero noise and win outright.
    if BLOCK_VERIFY:
        noise = _exponential_noise_from_word(bits)
        valid_chain = tl.min(
            tl.where(slot < SLOTS - 1, q_x > -float("inf"), True).to(tl.int32), 0
        )
        valid = valid & (valid_chain != 0) & (log_mass > -float("inf"))
    else:
        u = (bits.to(tl.float32) + 0.5) * 2.3283064365386963e-10
        noise = -libdevice.log1p(-u)
    key = tl.where(valid, log_mass - tl.log(noise), -float("inf"))
    top = tl.max(key, 0)
    # 0x7FFFFFFF is the finish kernel's "no candidate", for an all-padding block.
    idx = tl.min(tl.where(valid & (key == top), j + START, 0x7FFFFFFF), 0)
    tl.store(PARTIAL + (b * PARTS + part) * 2, top)
    tl.store(PARTIAL + (b * PARTS + part) * 2 + 1, idx.to(tl.float32, bitcast=True))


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
    target_temperatures: Optional[torch.Tensor] = None,
    block_verification: bool = False,
    greedy_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (correct_len int32, bonus int64, cap_trim_lens int32), each [bs].

    candidates     [bs, slots]
    target_logits  [bs * slots, vocab]
    draft_logits   [bs, gamma, padded]
    temperatures   [bs]
    key, offset    the draft's Philox key and its block counter
    """
    bs, slots = candidates.shape
    _, gamma, padded = draft_logits.shape
    assert slots - 1 <= gamma and target_logits.stride(1) == 1
    assert candidates.is_contiguous() and draft_logits.is_contiguous()
    assert vocab_start % 4 == 0, vocab_start

    device = candidates.device
    parts = triton.cdiv(padded, _BLOCK)

    # Per row, target then draft: (max logit, sum-exp, drafted token's logit)
    stats = torch.empty((bs * slots, 6), dtype=torch.float32, device=device)
    target_temps = temperatures if target_temperatures is None else target_temperatures
    target_temps = target_temps.reshape(-1).contiguous()
    _stats_kernel[(bs * slots,)](
        target_logits,
        draft_logits,
        candidates,
        temperatures,
        target_temps,
        stats,
        target_logits.stride(0),
        vocab_start,
        width,
        padded,
        slots,
        gamma,
        _BLOCK,
        block_verification,
        num_warps=8,
    )
    stats = gather_stacked(stats)
    world = stats.shape[0] // (bs * slots)

    # Only the internal prefixes have a residual mass. The global sum is shared
    # by every TP rank; the two vocabulary distributions stay on their owners.
    mass = stats  # unread for a single draft or token-wise verification
    if block_verification and slots > 2:
        partial_mass = torch.empty(
            (bs, slots - 2, parts), dtype=torch.float32, device=device
        )
        _block_mass_kernel[(bs, slots - 2, parts)](
            stats,
            target_logits,
            draft_logits,
            temperatures,
            target_temps,
            partial_mass,
            bs,
            target_logits.stride(0),
            vocab_start,
            width,
            padded,
            parts,
            slots,
            triton.next_power_of_2(slots),
            gamma,
            world,
            triton.next_power_of_2(world),
            _BLOCK,
            num_warps=8,
        )
        mass = (
            gather_stacked(partial_mass.sum(dim=-1))
            .view(world, bs, slots - 2)
            .sum(dim=0)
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
        temperatures,
        target_temps,
        mass,
        lens if verify_lens is None else verify_lens,  # unread without a cutoff
        key,
        offset,
        lens,
        partial,
        bs,
        target_logits.stride(0),
        vocab_start,
        width,
        padded,
        parts,
        slots,
        triton.next_power_of_2(slots),
        gamma,
        world,
        triton.next_power_of_2(world),
        verify_lens is not None,
        block_verification,
        _BLOCK,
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
    bonus = torch.where(fixed >= 0, fixed.long(), drawn)
    if block_verification:
        _assert_supported_bonus(bonus < target_logits.shape[-1], greedy_mask)
    return correct_len, bonus, cap_trim_lens
