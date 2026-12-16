"""Vocabulary-tiled DSpark rejection sampling.

Classic verification tests each candidate against its target/proposal probability
ratio. Joint block verification (Sun et al., Algorithm 2) scans prefix scales
backwards, sums positive scaled residual mass over vocabulary tiles, and samples
a bonus from that same residual. Both use saved pre-temperature proposal logits.
The joint kernel can also read already-normalized target probabilities after the
serving pipeline applies top-k, top-p, min-p or grammar constraints.

Device step counters advance once per eager invocation or graph replay.
"""

from __future__ import annotations

from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.sampling.topk import radix_topk
from sglang.kernels.ops.speculative.dspark.dispatch import inputs_on_cuda
from sglang.kernels.ops.speculative.dspark.markov_sample import (
    _exponential_noise_from_word,
)

# XORed into the server seed so the rejection draws differ from other samplers'.
_REJECTION_NOISE_DOMAIN = 0x5B1E3C7A9D2F4E61
_SPARSE_TOPK_NOISE_MIX = 0x27D4EB2F165667C5
MAX_SPARSE_TOPK = 256
# Odd multiplier mixing the step counter into the per-step seed.
_STEP_SEED_MULT = tl.constexpr(0x632BE59BD9B4E019)
# Smallest positive fp32 value of tl.rand; coins stay in (0, 1).
_TL_RAND_MIN = tl.constexpr(4.6566127342e-10)
_STATS_BLOCK = 8192
_RESAMPLE_BLOCK = 1024


class RejectionNoise(msgspec.Struct, frozen=True):
    """Key of the rejection draws, and a device step counter each call advances."""

    key: int
    counter: torch.Tensor


def rejection_noise_key(random_seed: int) -> int:
    return (int(random_seed) ^ _REJECTION_NOISE_DOMAIN) & 0x7FFFFFFFFFFFFFFF


def make_rejection_noise(random_seed: int, device) -> RejectionNoise:
    return RejectionNoise(
        key=rejection_noise_key(random_seed),
        counter=torch.zeros(1, dtype=torch.int64, device=device),
    )


@triton.jit
def _step_seed(key, counter_ptr):
    return key + tl.load(counter_ptr) * _STEP_SEED_MULT


@triton.jit
def _rotl32(value, shift: tl.constexpr):
    return (value << shift) | (value >> (32 - shift))


@triton.jit
def _murmur3_mix(h, key):
    key *= 0xCC9E2D51
    key = _rotl32(key, 15)
    key *= 0x1B873593
    h ^= key
    h = _rotl32(h, 13)
    return h * 5 + 0xE6546B64


@triton.jit
def _murmur3_uniform32(seed, pos, offset):
    seed = seed.to(tl.int64)
    pos = pos.to(tl.int64)
    offset = offset.to(tl.uint32)
    h = (seed ^ seed).to(tl.uint32)
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(tl.uint32))
    h = _murmur3_mix(h, offset)
    h ^= 16
    h ^= h >> 16
    h *= 0x85EBCA6B
    h ^= h >> 13
    h *= 0xC2B2AE35
    h ^= h >> 16
    # Both 16-bit halves convert exactly: (h + 0.5) * 2**-32 keeps the u -> 0 tail.
    hi16 = (h >> 16).to(tl.int32)
    lo16 = (h & 0xFFFF).to(tl.int32)
    return (
        hi16.to(tl.float32) * 1.52587890625e-05
        + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    )


@triton.jit
def _log1p_neg_stable(value):
    # log(1 - value): series below 0.25 (abs error < 6e-7), direct above.
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + value * polynomial
    polynomial = 1.0 / 6.0 + value * polynomial
    polynomial = 1.0 / 5.0 + value * polynomial
    polynomial = 1.0 / 4.0 + value * polynomial
    polynomial = 1.0 / 3.0 + value * polynomial
    polynomial = 1.0 / 2.0 + value * polynomial
    polynomial = 1.0 + value * polynomial
    series = -value * polynomial
    direct = tl.log(tl.maximum(1.0 - value, 5.960464477539063e-08))
    return tl.where(value < 0.25, series, direct)


@triton.jit
def _max_log_denom(
    max_ptr, sumexp_ptr, row, NUM_BLOCKS: tl.constexpr, PADDED: tl.constexpr, temp=1.0
):
    blocks = tl.arange(0, PADDED)
    mask = blocks < NUM_BLOCKS
    maxes = tl.load(max_ptr + row * NUM_BLOCKS + blocks, mask=mask, other=float("-inf"))
    sumexps = tl.load(sumexp_ptr + row * NUM_BLOCKS + blocks, mask=mask, other=0.0)
    global_max = tl.max(maxes, axis=0)
    return global_max, tl.log(tl.sum(sumexps * tl.exp((maxes - global_max) / temp)))


@triton.jit
def _global_lse(
    max_ptr, sumexp_ptr, row, NUM_BLOCKS: tl.constexpr, PADDED: tl.constexpr
):
    peak, log_denom = _max_log_denom(max_ptr, sumexp_ptr, row, NUM_BLOCKS, PADDED)
    return peak + log_denom


@triton.jit
def _stats_kernel(
    t_max_ptr,
    t_sumexp_ptr,
    d_max_ptr,
    d_sumexp_ptr,
    target_logits_ptr,
    target_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    req_indices_ptr,
    target_vocab,
    draft_vocab,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_REQ_INDICES: tl.constexpr,
    BLOCK_VERIFY: tl.constexpr,
    TARGET_IS_PROBS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req = row // STRIDE
    step = row % STRIDE
    if not BLOCK_VERIFY and step == STRIDE - 1:
        # Bonus row: its resample reads raw logits, no stats.
        return
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64) if HAS_REQ_INDICES else req
    orig_row = orig_req * STRIDE + step
    block_idx = tl.program_id(1)
    offs = block_idx * BLOCK + tl.arange(0, BLOCK)
    if not TARGET_IS_PROBS:
        t_temp = tl.load(target_temp_ptr + orig_req).to(tl.float32)
        if HAS_REQ_INDICES:
            t_temp = tl.maximum(t_temp, 1e-6)
        t = tl.load(
            target_logits_ptr + orig_row * target_stride + offs,
            mask=offs < target_vocab,
            other=float("-inf"),
        ).to(tl.float32)
        if not BLOCK_VERIFY:
            t = t / t_temp
        t_max = tl.max(t, axis=0)
        tl.store(t_max_ptr + row * NUM_BLOCKS + block_idx, t_max)
        tl.store(
            t_sumexp_ptr + row * NUM_BLOCKS + block_idx,
            tl.where(
                t_max > float("-inf"),
                tl.sum(tl.exp((t - t_max) / (t_temp if BLOCK_VERIFY else 1.0))),
                0.0,
            ),
        )
    if HAS_DRAFT_LOGITS and step < STRIDE - 1:
        d_temp = tl.load(draft_temp_ptr + orig_req).to(tl.float32)
        if HAS_REQ_INDICES:
            d_temp = tl.maximum(d_temp, 1e-6)
        d = tl.load(
            draft_logits_ptr + orig_req * draft_stride_0 + step * draft_stride_1 + offs,
            mask=offs < draft_vocab,
            other=float("-inf"),
        ).to(tl.float32)
        if not BLOCK_VERIFY:
            d = d / d_temp
        d_max = tl.max(d, axis=0)
        tl.store(d_max_ptr + row * NUM_BLOCKS + block_idx, d_max)
        tl.store(
            d_sumexp_ptr + row * NUM_BLOCKS + block_idx,
            tl.where(
                d_max > float("-inf"),
                tl.sum(tl.exp((d - d_max) / (d_temp if BLOCK_VERIFY else 1.0))),
                0.0,
            ),
        )


@triton.jit
def _rejection_kernel(
    correct_len_ptr,
    raw_len_ptr,
    trim_ptr,
    rej_lse_ptr,
    candidates_ptr,
    candidates_stride,
    verify_lens_ptr,
    t_max_ptr,
    t_sumexp_ptr,
    d_max_ptr,
    d_sumexp_ptr,
    target_logits_ptr,
    target_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    req_indices_ptr,
    target_vocab,
    draft_vocab,
    bs,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    HAS_REQ_INDICES: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64) if HAS_REQ_INDICES else req
    seed = _step_seed(key, counter_ptr)
    t_temp = tl.load(target_temp_ptr + orig_req).to(tl.float32)
    if HAS_REQ_INDICES:
        t_temp = tl.maximum(t_temp, 1e-6)
    d_temp = 1.0
    if HAS_DRAFT_LOGITS:
        d_temp = tl.load(draft_temp_ptr + orig_req).to(tl.float32)
        if HAS_REQ_INDICES:
            d_temp = tl.maximum(d_temp, 1e-6)
    accepted = tl.zeros((), tl.int32)
    verifying = True
    for i in range(STRIDE - 1):
        if verifying:
            row = req * STRIDE + i
            orig_row = orig_req * STRIDE + i
            token = tl.load(candidates_ptr + orig_req * candidates_stride + i + 1).to(
                tl.int64
            )
            valid = (token >= 0) & (token < target_vocab)
            token = tl.minimum(tl.maximum(token, 0), target_vocab - 1)
            t_lse = _global_lse(t_max_ptr, t_sumexp_ptr, row, NUM_BLOCKS, PADDED_BLOCKS)
            log_p = (
                tl.load(target_logits_ptr + orig_row * target_stride + token).to(
                    tl.float32
                )
                / t_temp
                - t_lse
            )
            log_q = 0.0
            if HAS_DRAFT_LOGITS:
                d_lse = _global_lse(
                    d_max_ptr, d_sumexp_ptr, row, NUM_BLOCKS, PADDED_BLOCKS
                )
                log_q = (
                    tl.load(
                        draft_logits_ptr
                        + orig_req * draft_stride_0
                        + i * draft_stride_1
                        + token,
                        mask=token < draft_vocab,
                        other=float("-inf"),
                    ).to(tl.float32)
                    / d_temp
                    - d_lse
                )
            u = tl.maximum(tl.rand(seed, (req * STRIDE + i).to(tl.int32)), _TL_RAND_MIN)
            # A proposal must have positive draft probability (classic kernel's guard).
            ok = valid & (log_q > float("-inf")) & (log_p > tl.log(u) + log_q)
            verifying = ok
            accepted += ok.to(tl.int32)
    tl.store(raw_len_ptr + req, accepted)
    capped = accepted
    if HAS_CUTOFF:
        cap_idx = orig_req if HAS_REQ_INDICES else req
        cap = tl.maximum(tl.load(verify_lens_ptr + cap_idx).to(tl.int32) - 1, 0)
        capped = tl.minimum(accepted, cap)
    tl.store(correct_len_ptr + req, capped)
    tl.store(trim_ptr + req, accepted - capped)
    t_lse_rej = 0.0
    d_lse_rej = 0.0
    if accepted < STRIDE - 1:
        rej_row = req * STRIDE + accepted
        t_lse_rej = _global_lse(
            t_max_ptr, t_sumexp_ptr, rej_row, NUM_BLOCKS, PADDED_BLOCKS
        )
        if HAS_DRAFT_LOGITS:
            d_lse_rej = _global_lse(
                d_max_ptr, d_sumexp_ptr, rej_row, NUM_BLOCKS, PADDED_BLOCKS
            )
    tl.store(rej_lse_ptr + req, t_lse_rej)
    tl.store(rej_lse_ptr + bs + req, d_lse_rej)


@triton.jit
def _resample_kernel(
    res_max_ptr,
    res_arg_ptr,
    raw_len_ptr,
    rej_lse_ptr,
    candidates_ptr,
    candidates_stride,
    target_logits_ptr,
    target_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    req_indices_ptr,
    target_vocab,
    draft_vocab,
    bs,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_REQ_INDICES: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64) if HAS_REQ_INDICES else req
    block_idx = tl.program_id(1)
    seed = _step_seed(key, counter_ptr)
    r = tl.load(raw_len_ptr + req).to(tl.int64)
    orig_row = orig_req * STRIDE + r
    is_bonus = r == STRIDE - 1
    offs = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = offs < target_vocab
    t_temp = tl.load(target_temp_ptr + orig_req).to(tl.float32)
    if HAS_REQ_INDICES:
        t_temp = tl.maximum(t_temp, 1e-6)
    t = (
        tl.load(
            target_logits_ptr + orig_row * target_stride + offs,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        / t_temp
    )
    if is_bonus:
        residual = t
    else:
        rejected = tl.load(candidates_ptr + orig_req * candidates_stride + r + 1)
        if HAS_DRAFT_LOGITS:
            d_temp = tl.load(draft_temp_ptr + orig_req).to(tl.float32)
            if HAS_REQ_INDICES:
                d_temp = tl.maximum(d_temp, 1e-6)
            log_p = t - tl.load(rej_lse_ptr + req)
            log_q = (
                tl.load(
                    draft_logits_ptr
                    + orig_req * draft_stride_0
                    + r * draft_stride_1
                    + offs,
                    mask=offs < draft_vocab,
                    other=float("-inf"),
                ).to(tl.float32)
                / d_temp
                - tl.load(rej_lse_ptr + bs + req)
            )
            # log max(p - q, 0) = log p + log1p(-q / p), -inf where q >= p.
            ratio = tl.exp(log_q - log_p)
            residual = tl.where(
                ratio < 1.0, log_p + libdevice.log1p(-ratio), float("-inf")
            ).to(tl.float32)
        else:
            # One-hot draft: the residual is p without the rejected token.
            residual = tl.where(offs != rejected, t, float("-inf"))
    u = _murmur3_uniform32(seed, req, offs)
    noised = tl.where(mask, residual - tl.log(-_log1p_neg_stable(u)), float("-inf"))
    value, idx = tl.max(noised, axis=0, return_indices=True)
    tl.store(res_max_ptr + req * NUM_BLOCKS + block_idx, value)
    tl.store(res_arg_ptr + req * NUM_BLOCKS + block_idx, block_idx * BLOCK + idx)


@triton.jit
def _insert_kernel(
    bonus_ptr,
    correct_len_ptr,
    raw_len_ptr,
    res_max_ptr,
    res_arg_ptr,
    candidates_ptr,
    candidates_stride,
    req_indices_ptr,
    counter_ptr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    HAS_REQ_INDICES: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64) if HAS_REQ_INDICES else req
    capped = tl.load(correct_len_ptr + req)
    raw = tl.load(raw_len_ptr + req)
    if capped < raw:
        # Capped by the verify budget: the bonus is the accepted draft after the cap.
        bonus = tl.load(candidates_ptr + orig_req * candidates_stride + capped + 1).to(
            tl.int64
        )
    else:
        blocks = tl.arange(0, PADDED_BLOCKS)
        local_max = tl.load(
            res_max_ptr + req * NUM_BLOCKS + blocks,
            mask=blocks < NUM_BLOCKS,
            other=float("-inf"),
        )
        # NaN would make argmax land in the padded tail.
        local_max = tl.where(local_max != local_max, float("-inf"), local_max)
        best = tl.argmax(local_max, axis=0)
        bonus = tl.load(res_arg_ptr + req * NUM_BLOCKS + best)
    tl.store(bonus_ptr + req, bonus)
    if req == 0:
        # The other kernels of this call have read the counter (stream order).
        tl.store(counter_ptr, tl.load(counter_ptr) + 1)


@triton.jit
def _block_prefix_kernel(
    prefix_ptr,
    lse_ptr,
    candidates_ptr,
    candidates_stride,
    t_max_ptr,
    t_sumexp_ptr,
    d_max_ptr,
    d_sumexp_ptr,
    target_logits_ptr,
    target_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    req_indices_ptr,
    target_vocab,
    draft_vocab,
    bs,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_REQ_INDICES: tl.constexpr,
    TARGET_IS_PROBS: tl.constexpr,
):
    """Block verification's log prefix scales: prefix[req, i] is
    ``min(prefix[req, i - 1] + log p_i(x_i) - log q_i(x_i), 0)`` and prefix[req, 0]
    is 0. Also keeps the target / draft log-sum-exp of every draft row."""
    req = tl.program_id(0).to(tl.int64)
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64) if HAS_REQ_INDICES else req
    t_temp = tl.load(target_temp_ptr + orig_req).to(tl.float32)
    if HAS_REQ_INDICES:
        t_temp = tl.maximum(t_temp, 1e-6)
    d_temp = 1.0
    if HAS_DRAFT_LOGITS:
        d_temp = tl.load(draft_temp_ptr + orig_req).to(tl.float32)
        if HAS_REQ_INDICES:
            d_temp = tl.maximum(d_temp, 1e-6)
    log_scale = tl.zeros((), tl.float32)
    supported = tl.full((), True, tl.int1)
    for i in range(STRIDE - 1):
        row = req * STRIDE + i
        orig_row = orig_req * STRIDE + i
        token = tl.load(candidates_ptr + orig_req * candidates_stride + i + 1).to(
            tl.int64
        )
        valid = (token >= 0) & (token < target_vocab)
        token = tl.minimum(tl.maximum(token, 0), target_vocab - 1)
        target = tl.load(target_logits_ptr + orig_row * target_stride + token).to(
            tl.float32
        )
        t_max, t_denom = 0.0, 0.0
        if TARGET_IS_PROBS:
            log_p = tl.log(target)
        else:
            t_max, t_denom = _max_log_denom(
                t_max_ptr, t_sumexp_ptr, row, NUM_BLOCKS, PADDED_BLOCKS, t_temp
            )
            log_p = ((target - t_max) / t_temp) - t_denom
        d_max, d_denom = 0.0, 0.0
        log_q = 0.0
        if HAS_DRAFT_LOGITS:
            d_max, d_denom = _max_log_denom(
                d_max_ptr, d_sumexp_ptr, row, NUM_BLOCKS, PADDED_BLOCKS, d_temp
            )
            draft = tl.load(
                draft_logits_ptr
                + orig_req * draft_stride_0
                + i * draft_stride_1
                + token,
                mask=token < draft_vocab,
                other=float("-inf"),
            ).to(tl.float32)
            log_q = ((draft - d_max) / d_temp) - d_denom
        # A proposal must have positive draft probability (classic kernel's guard).
        ok = valid & (log_q > float("-inf"))
        supported = supported & ok
        log_scale = tl.where(
            ok, tl.minimum(log_scale + (log_p - log_q), 0.0), float("-inf")
        )
        tl.store(prefix_ptr + req * STRIDE + i + 1, log_scale)
        tl.store(lse_ptr + row, t_denom)
        tl.store(lse_ptr + bs * STRIDE + row, d_denom)
        tl.store(lse_ptr + 2 * bs * STRIDE + row, t_max)
        tl.store(lse_ptr + 3 * bs * STRIDE + row, d_max)
    tl.store(prefix_ptr + req * STRIDE, tl.where(supported, 0.0, float("nan")))
    # Center the bonus logits before the race. They may share a large offset at
    # small temperatures, in which case adding Gumbel noise to them loses bits.
    last = req * STRIDE + STRIDE - 1
    t_max = 0.0
    if not TARGET_IS_PROBS:
        t_max, _ = _max_log_denom(
            t_max_ptr, t_sumexp_ptr, last, NUM_BLOCKS, PADDED_BLOCKS, t_temp
        )
    tl.store(lse_ptr + 2 * bs * STRIDE + last, t_max)


@triton.jit
def _log_positive_difference(log_p, log_q):
    # log(p-q) without rounding exp(log_q-log_p) to one before subtraction.
    return tl.where(
        log_q < log_p, log_p + tl.log(-libdevice.expm1(log_q - log_p)), float("-inf")
    )


@triton.jit
def _block_mass_kernel(
    mass_ptr,
    prefix_ptr,
    lse_ptr,
    candidates_ptr,
    candidates_stride,
    verify_lens_ptr,
    target_logits_ptr,
    target_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    req_indices_ptr,
    target_vocab,
    draft_vocab,
    bs,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    HAS_REQ_INDICES: tl.constexpr,
    TARGET_IS_PROBS: tl.constexpr,
):
    """One vocab block of the residual mass ``sum(max(scale * p - q, 0))`` behind a
    prefix of ``program_id(1) + 1`` drafts; 0 where the accept kernel cannot use it."""
    req = tl.program_id(0).to(tl.int64)
    length = tl.program_id(1).to(tl.int64) + 1
    block_idx = tl.program_id(2)
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64) if HAS_REQ_INDICES else req
    log_scale = tl.load(prefix_ptr + req * STRIDE + length)
    seed = _step_seed(key, counter_ptr)
    u = tl.maximum(
        tl.rand(seed, (req * STRIDE + length - 1).to(tl.int32)), _TL_RAND_MIN
    )
    # The accept probability never exceeds the scale: a coin at or above it rejects
    # without the mass, and a scale of 0 or 1 accepts on the scale alone. The coin
    # test must match _block_accept_kernel's bit for bit, or a skipped mass reads 0.
    needed = (log_scale < 0.0) & (log_scale > float("-inf")) & (u < tl.exp(log_scale))
    if HAS_CUTOFF:
        cap_idx = orig_req if HAS_REQ_INDICES else req
        cap = tl.maximum(tl.load(verify_lens_ptr + cap_idx).to(tl.int64) - 1, 0)
        # Past the verify budget the row behind the prefix was never verified.
        needed = needed & (length <= cap)
    mass = tl.zeros((), tl.float32)
    if needed:
        t_temp = tl.load(target_temp_ptr + orig_req).to(tl.float32)
        if HAS_REQ_INDICES:
            t_temp = tl.maximum(t_temp, 1e-6)
        offs = block_idx * BLOCK + tl.arange(0, BLOCK)
        orig_row = orig_req * STRIDE + length
        row = req * STRIDE + length
        t = tl.load(
            target_logits_ptr + orig_row * target_stride + offs,
            mask=offs < target_vocab,
            other=0.0 if TARGET_IS_PROBS else float("-inf"),
        ).to(tl.float32)
        if TARGET_IS_PROBS:
            log_p = tl.log(t)
        else:
            log_p = ((t - tl.load(lse_ptr + 2 * bs * STRIDE + row)) / t_temp) - tl.load(
                lse_ptr + row
            )
        if HAS_DRAFT_LOGITS:
            d_temp = tl.load(draft_temp_ptr + orig_req).to(tl.float32)
            if HAS_REQ_INDICES:
                d_temp = tl.maximum(d_temp, 1e-6)
            d_val = tl.load(
                draft_logits_ptr
                + orig_req * draft_stride_0
                + length * draft_stride_1
                + offs,
                mask=offs < draft_vocab,
                other=float("-inf"),
            ).to(tl.float32)
            log_q = (
                d_val - tl.load(lse_ptr + 3 * bs * STRIDE + row)
            ) / d_temp - tl.load(lse_ptr + bs * STRIDE + row)
            log_weight = _log_positive_difference(log_scale + log_p, log_q)
        else:
            # One-hot draft: all of q sits on the next draft token.
            proposed = tl.load(
                candidates_ptr + orig_req * candidates_stride + length + 1
            )
            log_weight = tl.where(offs == proposed, float("-inf"), log_scale + log_p)
        mass = tl.sum(tl.exp(log_weight), axis=0)
    tl.store(
        mass_ptr + (req * (STRIDE - 2) + length - 1) * NUM_BLOCKS + block_idx, mass
    )


@triton.jit
def _block_accept_kernel(
    correct_len_ptr,
    raw_len_ptr,
    trim_ptr,
    rej_ptr,
    prefix_ptr,
    lse_ptr,
    mass_ptr,
    verify_lens_ptr,
    req_indices_ptr,
    bs,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
    HAS_REQ_INDICES: tl.constexpr,
):
    """Block verification's backward scan (arXiv:2403.10444, Algorithm 2): from the
    longest prefix down, one coin a prefix length, the first accept wins. Leaves the
    accepted row's log-sum-exps and log scale in rej[0], rej[1], rej[2]."""
    req = tl.program_id(0).to(tl.int64)
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64) if HAS_REQ_INDICES else req
    seed = _step_seed(key, counter_ptr)
    # The longest prefix whose drafts were all verified; it ends the block.
    cap = tl.zeros((), tl.int32) + (STRIDE - 1)
    top = tl.zeros((), tl.int32) + (STRIDE - 1)
    if HAS_CUTOFF:
        cap_idx = orig_req if HAS_REQ_INDICES else req
        cap = tl.maximum(tl.load(verify_lens_ptr + cap_idx).to(tl.int32) - 1, 0)
        top = tl.minimum(cap + 1, STRIDE - 1)
    accepted = tl.zeros((), tl.int32)
    blocks = tl.arange(0, PADDED_BLOCKS)
    for back in range(STRIDE - 1):
        length = (STRIDE - 1) - back
        log_scale = tl.load(prefix_ptr + req * STRIDE + length)
        scale = tl.exp(log_scale)
        u = tl.maximum(
            tl.rand(seed, (req * STRIDE + length - 1).to(tl.int32)), _TL_RAND_MIN
        )
        has_mass = length < top
        mass = tl.sum(
            tl.load(
                mass_ptr + (req * (STRIDE - 2) + length - 1) * NUM_BLOCKS + blocks,
                mask=(blocks < NUM_BLOCKS) & has_mass,
                other=0.0,
            ),
            axis=0,
        )
        partial = has_mass & (log_scale < 0.0) & (log_scale > float("-inf"))
        accept_prob = tl.where(
            partial, mass / (mass - libdevice.expm1(log_scale)), scale
        )
        take = (accepted == 0) & (length <= top) & (u < accept_prob)
        accepted += tl.where(take, length, 0).to(tl.int32)
    tl.store(raw_len_ptr + req, accepted)
    capped = tl.minimum(accepted, cap)
    tl.store(correct_len_ptr + req, capped)
    tl.store(trim_ptr + req, accepted - capped)
    # The bonus row only needs the target maximum for its Gumbel race.
    row = req * STRIDE + accepted
    tl.store(
        rej_ptr + req, tl.load(lse_ptr + row, mask=accepted < STRIDE - 1, other=0.0)
    )
    tl.store(
        rej_ptr + bs + req,
        tl.load(lse_ptr + bs * STRIDE + row, mask=accepted < STRIDE - 1, other=0.0),
    )
    tl.store(rej_ptr + 2 * bs + req, tl.load(prefix_ptr + req * STRIDE + accepted))
    tl.store(rej_ptr + 3 * bs + req, tl.load(lse_ptr + 2 * bs * STRIDE + row))
    tl.store(
        rej_ptr + 4 * bs + req,
        tl.load(lse_ptr + 3 * bs * STRIDE + row, mask=accepted < STRIDE - 1, other=0.0),
    )


@triton.jit
def _block_resample_kernel(
    res_max_ptr,
    res_arg_ptr,
    raw_len_ptr,
    rej_ptr,
    candidates_ptr,
    candidates_stride,
    target_logits_ptr,
    target_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    req_indices_ptr,
    target_vocab,
    draft_vocab,
    bs,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_REQ_INDICES: tl.constexpr,
    TARGET_IS_PROBS: tl.constexpr,
):
    """Draw from the residual behind a partial prefix, or the full bonus row."""
    req = tl.program_id(0).to(tl.int64)
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64) if HAS_REQ_INDICES else req
    block_idx = tl.program_id(1)
    seed = _step_seed(key, counter_ptr)
    r = tl.load(raw_len_ptr + req).to(tl.int64)
    orig_row = orig_req * STRIDE + r
    is_bonus = r == STRIDE - 1
    offs = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = offs < target_vocab
    t_temp = tl.load(target_temp_ptr + orig_req).to(tl.float32)
    if HAS_REQ_INDICES:
        t_temp = tl.maximum(t_temp, 1e-6)
    t = tl.load(
        target_logits_ptr + orig_row * target_stride + offs,
        mask=mask,
        other=0.0 if TARGET_IS_PROBS else float("-inf"),
    ).to(tl.float32)
    if TARGET_IS_PROBS:
        t = tl.log(t)
    else:
        t = (t - tl.load(rej_ptr + 3 * bs + req)) / t_temp
    if is_bonus:
        residual = t
    else:
        log_p = t - tl.load(rej_ptr + req) + tl.load(rej_ptr + 2 * bs + req)
        if HAS_DRAFT_LOGITS:
            d_temp = tl.load(draft_temp_ptr + orig_req).to(tl.float32)
            if HAS_REQ_INDICES:
                d_temp = tl.maximum(d_temp, 1e-6)
            d_val = tl.load(
                draft_logits_ptr
                + orig_req * draft_stride_0
                + r * draft_stride_1
                + offs,
                mask=offs < draft_vocab,
                other=float("-inf"),
            ).to(tl.float32)
            log_q = (d_val - tl.load(rej_ptr + 4 * bs + req)) / d_temp - tl.load(
                rej_ptr + bs + req
            )
            residual = _log_positive_difference(log_p, log_q)
        else:
            # One-hot draft: scale * p <= 1 = q at the rejected token.
            rejected = tl.load(candidates_ptr + orig_req * candidates_stride + r + 1)
            residual = tl.where(offs != rejected, log_p, float("-inf"))
    # Acceptance coins and categorical draws occupy disjoint Philox domains.
    lane = tl.zeros((BLOCK,), tl.uint32)
    bits, _, _, _ = tl.philox(
        seed, offs.to(tl.uint32), (lane + req).to(tl.uint32), lane + 0xFFFFFFFF, lane
    )
    gumbel = -tl.log(_exponential_noise_from_word(bits))
    value, idx = tl.max(
        tl.where(mask, residual + gumbel, float("-inf")), axis=0, return_indices=True
    )
    tl.store(res_max_ptr + req * NUM_BLOCKS + block_idx, value)
    tl.store(res_arg_ptr + req * NUM_BLOCKS + block_idx, block_idx * BLOCK + idx)


@triton.jit
def _block_insert_kernel(
    bonus_ptr,
    correct_len_ptr,
    raw_len_ptr,
    prefix_ptr,
    res_max_ptr,
    res_arg_ptr,
    candidates_ptr,
    candidates_stride,
    req_indices_ptr,
    counter_ptr,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    HAS_REQ_INDICES: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64) if HAS_REQ_INDICES else req
    capped = tl.load(correct_len_ptr + req)
    raw = tl.load(raw_len_ptr + req)
    blocks = tl.arange(0, PADDED_BLOCKS)
    block_mask = blocks < NUM_BLOCKS
    res_max = tl.load(
        res_max_ptr + req * NUM_BLOCKS + blocks, mask=block_mask, other=float("-inf")
    )
    res_max = tl.where(res_max == res_max, res_max, float("-inf"))
    res_token = tl.load(res_arg_ptr + req * NUM_BLOCKS + tl.argmax(res_max, axis=0))
    # A selected zero-mass residual indicates an inconsistent row. Preserve a
    # sentinel for the asynchronous checked result instead of substituting p.
    sampled = tl.where(tl.max(res_max, axis=0) > float("-inf"), res_token, -1)
    # Capped by the verify budget: the bonus is the accepted draft after the cap.
    capped_token = tl.load(
        candidates_ptr + orig_req * candidates_stride + tl.minimum(capped, raw - 1) + 1,
        mask=capped < raw,
        other=0,
    ).to(tl.int64)
    valid_proposal = tl.load(prefix_ptr + req * STRIDE) == 0.0
    bonus = tl.where(capped < raw, capped_token, sampled)
    tl.store(bonus_ptr + req, tl.where(valid_proposal, bonus, -1))
    if req == 0:
        # The other kernels of this call have read the counter (stream order).
        tl.store(counter_ptr, tl.load(counter_ptr) + 1)


@triton.jit
def _sparse_topk_stats_kernel(
    t_max_ptr,
    t_sumexp_ptr,
    d_max_ptr,
    d_sumexp_ptr,
    target_logits_ptr,
    target_stride,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    req_indices_ptr,
    target_vocab,
    draft_vocab,
    STRIDE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_TOP_P: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req = row // STRIDE
    step = row % STRIDE
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64)
    orig_row = orig_req * STRIDE + step
    block_idx = tl.program_id(1)
    offs = block_idx * BLOCK + tl.arange(0, BLOCK)
    if NEED_TOP_P:
        t_temp = tl.maximum(tl.load(target_temp_ptr + orig_req).to(tl.float32), 1e-6)
        t = (
            tl.load(
                target_logits_ptr + orig_row * target_stride + offs,
                mask=offs < target_vocab,
                other=float("-inf"),
            ).to(tl.float32)
            / t_temp
        )
        t_max = tl.max(t, axis=0)
        tl.store(t_max_ptr + row * NUM_BLOCKS + block_idx, t_max)
        tl.store(
            t_sumexp_ptr + row * NUM_BLOCKS + block_idx,
            tl.where(t_max > float("-inf"), tl.sum(tl.exp(t - t_max)), 0.0),
        )
    if HAS_DRAFT_LOGITS and (step < STRIDE - 1):
        d_temp = tl.maximum(tl.load(draft_temp_ptr + orig_req).to(tl.float32), 1e-6)
        d_raw = tl.load(
            draft_logits_ptr
            + orig_req * draft_stride_0
            + step * draft_stride_1
            + offs,
            mask=offs < draft_vocab,
            other=float("-inf"),
        ).to(tl.float32)
        d_raw_max = tl.max(d_raw, axis=0)
        tl.store(d_max_ptr + row * NUM_BLOCKS + block_idx, d_raw_max)
        tl.store(
            d_sumexp_ptr + row * NUM_BLOCKS + block_idx,
            tl.where(
                d_raw_max > float("-inf"),
                tl.sum(tl.exp((d_raw - d_raw_max) / d_temp)),
                0.0,
            ),
        )


@triton.jit
def _draft_shifted_prob_scalar(
    d_val, d_temp, d_max_ptr, d_sumexp_ptr, row, NUM_BLOCKS: tl.constexpr, PADDED: tl.constexpr
):
    blocks = tl.arange(0, PADDED)
    mask = blocks < NUM_BLOCKS
    maxes = tl.load(d_max_ptr + row * NUM_BLOCKS + blocks, mask=mask, other=float("-inf"))
    sumexps = tl.load(d_sumexp_ptr + row * NUM_BLOCKS + blocks, mask=mask, other=0.0)
    g_max = tl.max(maxes, axis=0)
    denom = tl.sum(
        tl.where(maxes > float("-inf"), sumexps * tl.exp((maxes - g_max) / d_temp), 0.0),
        axis=0,
    )
    return tl.where(
        (d_val > float("-inf")) & (denom > 0.0),
        tl.exp((d_val - g_max) / d_temp) / denom,
        0.0,
    )


@triton.jit
def _compute_sparse_probs(
    topk_vals_ptr,
    topk_idx_ptr,
    t_max_ptr,
    t_sumexp_ptr,
    row,
    t_temp,
    req_k,
    req_p,
    max_k,
    PADDED_K: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    NEED_TOP_P: tl.constexpr,
):
    cols = tl.arange(0, PADDED_K)
    k_mask = cols < req_k
    raw_vals = tl.load(
        topk_vals_ptr + row * max_k + cols, mask=k_mask, other=float("-inf")
    ).to(tl.float32)
    idx_vec = tl.load(topk_idx_ptr + row * max_k + cols, mask=k_mask, other=0).to(
        tl.int64
    )
    scaled = tl.where(k_mask, raw_vals / t_temp, float("-inf"))
    row_max = tl.max(scaled, axis=0)
    exp_k = tl.where(k_mask & (row_max > float("-inf")), tl.exp(scaled - row_max), 0.0)
    topk_sum = tl.sum(exp_k, axis=0)
    p_vec = tl.where(topk_sum > 0.0, exp_k / topk_sum, 0.0)
    if NEED_TOP_P:
        blocks = tl.arange(0, PADDED_BLOCKS)
        b_mask = blocks < NUM_BLOCKS
        maxes = tl.load(
            t_max_ptr + row * NUM_BLOCKS + blocks, mask=b_mask, other=float("-inf")
        )
        sumexps = tl.load(
            t_sumexp_ptr + row * NUM_BLOCKS + blocks, mask=b_mask, other=0.0
        )
        full_sum = tl.sum(
            tl.where(
                (maxes > float("-inf")) & (row_max > float("-inf")),
                sumexps * tl.exp(maxes - row_max),
                0.0,
            ),
            axis=0,
        )
        full_over_topk = full_sum / tl.maximum(topk_sum, 1e-30)
        adj_p = tl.minimum(req_p * full_over_topk, 1.0)
        csum = tl.cumsum(p_vec, axis=0)
        base_keep = k_mask & ((cols == 0) | ((csum - p_vec) < adj_p))
        # Retain tokens tied at the pivot probability (matches FlashInfer top-p pivot).
        pivot = tl.min(tl.where(base_keep & (p_vec > 0.0), p_vec, 2.0), axis=0)
        keep_p = k_mask & (p_vec >= pivot) & (p_vec > 0.0)
        p_filt = tl.where(keep_p, p_vec, 0.0)
        p_filt_sum = tl.sum(p_filt, axis=0)
        p_vec = tl.where(
            (req_p < 1.0) & (p_filt_sum > 0.0), p_filt / p_filt_sum, p_vec
        )
    return p_vec, idx_vec


@triton.jit
def _sparse_topk_rejection_kernel(
    correct_len_ptr,
    bonus_ptr,
    trim_ptr,
    topk_vals_ptr,
    topk_idx_ptr,
    candidates_ptr,
    candidates_stride,
    verify_lens_ptr,
    t_max_ptr,
    t_sumexp_ptr,
    d_max_ptr,
    d_sumexp_ptr,
    draft_logits_ptr,
    draft_stride_0,
    draft_stride_1,
    target_temp_ptr,
    draft_temp_ptr,
    top_ks_ptr,
    top_ps_ptr,
    req_indices_ptr,
    target_vocab,
    draft_vocab,
    max_k,
    key,
    counter_ptr,
    STRIDE: tl.constexpr,
    PADDED_K: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    NEED_TOP_P: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_CUTOFF: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    orig_req = tl.load(req_indices_ptr + req).to(tl.int64)
    seed = _step_seed(key, counter_ptr)
    t_temp = tl.maximum(tl.load(target_temp_ptr + orig_req).to(tl.float32), 1e-6)
    d_temp = 1.0
    if HAS_DRAFT_LOGITS:
        d_temp = tl.maximum(tl.load(draft_temp_ptr + orig_req).to(tl.float32), 1e-6)
    req_k = tl.minimum(
        tl.maximum(tl.load(top_ks_ptr + orig_req).to(tl.int32), 1), max_k
    )
    req_p = 1.0
    if NEED_TOP_P:
        req_p = tl.load(top_ps_ptr + orig_req).to(tl.float32)

    cols = tl.arange(0, PADDED_K)
    k_mask = cols < req_k
    accepted = tl.zeros((), tl.int32)
    still_ok = 1
    for i in range(STRIDE - 1):
        row = req * STRIDE + i
        p_vec, idx_vec = _compute_sparse_probs(
            topk_vals_ptr,
            topk_idx_ptr,
            t_max_ptr,
            t_sumexp_ptr,
            row,
            t_temp,
            req_k,
            req_p,
            max_k,
            PADDED_K=PADDED_K,
            NUM_BLOCKS=NUM_BLOCKS,
            PADDED_BLOCKS=PADDED_BLOCKS,
            NEED_TOP_P=NEED_TOP_P,
        )
        c_tok = tl.load(candidates_ptr + orig_req * candidates_stride + i + 1).to(
            tl.int64
        )
        p_c = tl.sum(tl.where(k_mask & (idx_vec == c_tok), p_vec, 0.0), axis=0)
        valid_draft = True
        q_c = 1.0
        if HAS_DRAFT_LOGITS:
            in_range = (c_tok >= 0) & (c_tok < draft_vocab)
            safe_tok = tl.minimum(tl.maximum(c_tok, 0), draft_vocab - 1)
            d_val = tl.load(
                draft_logits_ptr + orig_req * draft_stride_0 + i * draft_stride_1 + safe_tok,
                mask=in_range,
                other=float("-inf"),
            ).to(tl.float32)
            valid_draft = in_range & (d_val > float("-inf"))
            q_c = _draft_shifted_prob_scalar(
                d_val, d_temp, d_max_ptr, d_sumexp_ptr, row, NUM_BLOCKS, PADDED_BLOCKS
            )
        u = tl.maximum(tl.rand(seed, (req * STRIDE + i).to(tl.int32)), _TL_RAND_MIN)
        step_ok = valid_draft & (p_c > 0.0) & (q_c > 0.0) & (u * q_c < p_c)
        still_ok = still_ok & step_ok.to(tl.int32)
        accepted += still_ok

    raw = accepted
    rej_row = req * STRIDE + raw
    p_rej, idx_rej = _compute_sparse_probs(
        topk_vals_ptr,
        topk_idx_ptr,
        t_max_ptr,
        t_sumexp_ptr,
        rej_row,
        t_temp,
        req_k,
        req_p,
        max_k,
        PADDED_K=PADDED_K,
        NUM_BLOCKS=NUM_BLOCKS,
        PADDED_BLOCKS=PADDED_BLOCKS,
        NEED_TOP_P=NEED_TOP_P,
    )
    if raw == STRIDE - 1:
        w_vec = p_rej
    else:
        rej_tok = tl.load(candidates_ptr + orig_req * candidates_stride + raw + 1).to(
            tl.int64
        )
        if HAS_DRAFT_LOGITS:
            blocks = tl.arange(0, PADDED_BLOCKS)
            b_mask = blocks < NUM_BLOCKS
            d_maxes = tl.load(
                d_max_ptr + rej_row * NUM_BLOCKS + blocks,
                mask=b_mask,
                other=float("-inf"),
            )
            d_sumexps = tl.load(
                d_sumexp_ptr + rej_row * NUM_BLOCKS + blocks,
                mask=b_mask,
                other=0.0,
            )
            d_gmax = tl.max(d_maxes, axis=0)
            d_denom = tl.sum(
                tl.where(
                    d_maxes > float("-inf"),
                    d_sumexps * tl.exp((d_maxes - d_gmax) / d_temp),
                    0.0,
                ),
                axis=0,
            )
            in_range = k_mask & (idx_rej >= 0) & (idx_rej < draft_vocab)
            safe_idx = tl.minimum(tl.maximum(idx_rej, 0), draft_vocab - 1)
            d_vals = tl.load(
                draft_logits_ptr
                + orig_req * draft_stride_0
                + raw * draft_stride_1
                + safe_idx,
                mask=in_range,
                other=float("-inf"),
            ).to(tl.float32)
            q_vec = tl.where(
                in_range & (d_vals > float("-inf")) & (d_denom > 0.0),
                tl.exp((d_vals - d_gmax) / d_temp) / d_denom,
                0.0,
            )
            w_vec = tl.maximum(p_rej - q_vec, 0.0)
        else:
            w_vec = tl.where(idx_rej == rej_tok, 0.0, p_rej)

    w_sum = tl.sum(w_vec, axis=0)
    w_vec = tl.where(w_sum > 0.0, w_vec, p_rej)
    w_sum = tl.sum(w_vec, axis=0)
    # Use unused slot req * STRIDE + (STRIDE - 1) so adjacent requests never share draws.
    u_res = tl.maximum(
        tl.rand(seed, (req * STRIDE + (STRIDE - 1)).to(tl.int32)), _TL_RAND_MIN
    )
    thresh = u_res * w_sum
    w_csum = tl.cumsum(w_vec, axis=0)
    cand_pos = tl.where((w_csum > thresh) & (w_vec > 0.0), cols, PADDED_K)
    first_hit = tl.min(cand_pos, axis=0)
    last_pos = tl.max(tl.where(w_vec > 0.0, cols, 0), axis=0)
    chosen_col = tl.where(first_hit < PADDED_K, first_hit, last_pos)
    sampled_bonus = tl.where(
        w_sum > 0.0,
        tl.sum(tl.where(cols == chosen_col, idx_rej, 0), axis=0),
        (target_vocab - 1).to(tl.int64),
    )

    capped = raw
    if HAS_CUTOFF:
        cap = tl.maximum(tl.load(verify_lens_ptr + orig_req).to(tl.int32) - 1, 0)
        capped = tl.minimum(raw, cap)
    capped_tok = tl.load(
        candidates_ptr
        + orig_req * candidates_stride
        + tl.minimum(capped + 1, STRIDE - 1)
    ).to(tl.int64)
    final_bonus = tl.where(capped < raw, capped_tok, sampled_bonus)
    tl.store(correct_len_ptr + req, capped)
    tl.store(bonus_ptr + req, final_bonus)
    tl.store(trim_ptr + req, raw - capped)


class BlockwiseRejection:
    @classmethod
    def execute(
        cls, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if inputs_on_cuda(*args, **kwargs):
            return blockwise_rejection_triton(*args, **kwargs)
        return blockwise_rejection_torch(*args, **kwargs)


class SparseTopKRejection:
    @classmethod
    def execute(
        cls, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if inputs_on_cuda(*args, **kwargs):
            return sparse_topk_rejection_triton(*args, **kwargs)
        return sparse_topk_rejection_torch(*args, **kwargs)


def blockwise_rejection_triton(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: Optional[torch.Tensor],
    target_temperatures: torch.Tensor,
    draft_temperatures: torch.Tensor,
    noise: RejectionNoise,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    req_indices: Optional[torch.Tensor] = None,
    block_verification: bool = False,
    target_is_probs: bool = False,
    greedy_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``draft_logits`` is pre-temperature, or None for a one-hot draft. Returns
    (correct_len int32, bonus int64, cap_trim_lens int32), each [bs].
    ``block_verification`` accepts by arXiv:2403.10444 Algorithm 2 instead."""
    if candidates.stride(-1) != 1:
        candidates = candidates.contiguous()
    full_bs, stride = candidates.shape
    has_req_indices = req_indices is not None
    if has_req_indices:
        req_indices = req_indices.reshape(-1).to(dtype=torch.int64).contiguous()
        bs = int(req_indices.shape[0])
    else:
        bs = int(full_bs)
    target_vocab = target_logits.shape[-1]
    assert (
        target_logits.stride(-1) == 1
        and target_logits.shape[0] == full_bs * stride
    )
    has_draft = draft_logits is not None
    draft_vocab = draft_logits.shape[-1] if has_draft else target_vocab
    if has_draft:
        assert draft_logits.stride(-1) == 1 and draft_logits.shape[1] >= stride - 1
    device = candidates.device
    if bs == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
        )
    target_temperatures = target_temperatures.reshape(-1).contiguous()
    draft_temperatures = draft_temperatures.reshape(-1).contiguous()
    req_idx_ptr = req_indices if has_req_indices else candidates
    num_blocks = triton.cdiv(max(target_vocab, draft_vocab), _STATS_BLOCK)
    padded_blocks = triton.next_power_of_2(num_blocks)
    stats = torch.empty(
        (4, bs * stride, num_blocks), dtype=torch.float32, device=device
    )
    lens = torch.empty((3, bs), dtype=torch.int32, device=device)
    bonus = torch.empty((bs,), dtype=torch.int64, device=device)
    correct_len, raw_len, trim = lens[0], lens[1], lens[2]
    t_max, t_sumexp, d_max, d_sumexp = stats[0], stats[1], stats[2], stats[3]
    d_ptr = draft_logits if has_draft else target_logits
    d_s0 = draft_logits.stride(0) if has_draft else 0
    d_s1 = draft_logits.stride(1) if has_draft else 0
    _stats_kernel[(bs * stride, num_blocks)](
        t_max, t_sumexp, d_max, d_sumexp,
        target_logits, target_logits.stride(0),
        d_ptr, d_s0, d_s1,
        target_temperatures, draft_temperatures, req_idx_ptr,
        target_vocab, draft_vocab,
        STRIDE=stride, NUM_BLOCKS=num_blocks, BLOCK=_STATS_BLOCK,
        HAS_DRAFT_LOGITS=has_draft, HAS_REQ_INDICES=has_req_indices,
        BLOCK_VERIFY=block_verification, TARGET_IS_PROBS=target_is_probs,
    )  # fmt: skip
    has_cutoff = cutoff_verify_lens is not None
    verify_lens = (
        cutoff_verify_lens.to(device=device).contiguous() if has_cutoff else correct_len
    )
    if block_verification:
        _launch_block_verify(
            lens=lens,
            bonus=bonus,
            stats=stats,
            candidates=candidates,
            target_logits=target_logits,
            draft_logits=d_ptr,
            draft_strides=(d_s0, d_s1),
            target_temperatures=target_temperatures,
            draft_temperatures=draft_temperatures,
            req_indices=req_idx_ptr,
            verify_lens=verify_lens,
            noise=noise,
            target_is_probs=target_is_probs,
            stats_blocks=num_blocks,
            vocabs=(target_vocab, draft_vocab),
            has_draft=has_draft,
            has_cutoff=has_cutoff,
            has_req_indices=has_req_indices,
        )
        if has_req_indices and greedy_mask is not None:
            greedy_mask = greedy_mask.index_select(0, req_indices)
        _assert_supported_bonus(bonus >= 0, greedy_mask)
        return correct_len, bonus, trim
    rej_lse = torch.empty((2, bs), dtype=torch.float32, device=device)
    res_blocks = triton.cdiv(target_vocab, _RESAMPLE_BLOCK)
    res_max = torch.empty((bs, res_blocks), dtype=torch.float32, device=device)
    res_arg = torch.empty((bs, res_blocks), dtype=torch.int64, device=device)
    _rejection_kernel[(bs,)](
        correct_len, raw_len, trim, rej_lse,
        candidates, candidates.stride(0), verify_lens,
        t_max, t_sumexp, d_max, d_sumexp,
        target_logits, target_logits.stride(0),
        d_ptr, d_s0, d_s1,
        target_temperatures, draft_temperatures, req_idx_ptr,
        target_vocab, draft_vocab, bs,
        noise.key, noise.counter,
        STRIDE=stride, NUM_BLOCKS=num_blocks, PADDED_BLOCKS=padded_blocks,
        HAS_DRAFT_LOGITS=has_draft, HAS_CUTOFF=has_cutoff,
        HAS_REQ_INDICES=has_req_indices,
        num_warps=1,
    )  # fmt: skip
    _resample_kernel[(bs, res_blocks)](
        res_max, res_arg, raw_len, rej_lse,
        candidates, candidates.stride(0),
        target_logits, target_logits.stride(0),
        d_ptr, d_s0, d_s1,
        target_temperatures, draft_temperatures, req_idx_ptr,
        target_vocab, draft_vocab, bs,
        noise.key, noise.counter,
        STRIDE=stride, NUM_BLOCKS=res_blocks, BLOCK=_RESAMPLE_BLOCK,
        HAS_DRAFT_LOGITS=has_draft, HAS_REQ_INDICES=has_req_indices,
    )  # fmt: skip
    _insert_kernel[(bs,)](
        bonus, correct_len, raw_len, res_max, res_arg,
        candidates, candidates.stride(0), req_idx_ptr, noise.counter,
        NUM_BLOCKS=res_blocks, PADDED_BLOCKS=triton.next_power_of_2(res_blocks),
        HAS_REQ_INDICES=has_req_indices,
        num_warps=1,
    )  # fmt: skip
    return correct_len, bonus, trim


def _launch_block_verify(
    *,
    lens: torch.Tensor,
    bonus: torch.Tensor,
    stats: torch.Tensor,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    draft_strides: tuple[int, int],
    target_temperatures: torch.Tensor,
    draft_temperatures: torch.Tensor,
    req_indices: torch.Tensor,
    verify_lens: torch.Tensor,
    noise: RejectionNoise,
    target_is_probs: bool,
    stats_blocks: int,
    vocabs: tuple[int, int],
    has_draft: bool,
    has_cutoff: bool,
    has_req_indices: bool,
) -> None:
    """Block verification after ``_stats_kernel``; writes ``lens`` [3, bs] (correct,
    raw, trim) and ``bonus`` [bs]. ``draft_logits`` is the target when one-hot."""
    bs = lens.shape[1]
    stride = candidates.shape[1]
    device = candidates.device
    target_vocab, draft_vocab = vocabs
    d_s0, d_s1 = draft_strides
    correct_len, raw_len, trim = lens[0], lens[1], lens[2]
    t_max, t_sumexp, d_max, d_sumexp = stats[0], stats[1], stats[2], stats[3]
    # Prefix log scales and each row's separate raw maxima and shifted log denominators.
    prefix = torch.empty((bs, stride), dtype=torch.float32, device=device)
    lse = torch.empty((4, bs * stride), dtype=torch.float32, device=device)
    # The selected row's two log denominators, prefix log scale and two raw maxima.
    rej = torch.empty((5, bs), dtype=torch.float32, device=device)
    vocab_blocks = triton.cdiv(target_vocab, _RESAMPLE_BLOCK)
    padded_vocab_blocks = triton.next_power_of_2(vocab_blocks)
    # Residual mass behind prefixes 1 .. stride - 2; the full block has none.
    mass = torch.empty(
        (max(bs * (stride - 2), 1), vocab_blocks), dtype=torch.float32, device=device
    )
    draws_max = torch.empty((bs, vocab_blocks), dtype=torch.float32, device=device)
    draws_arg = torch.empty((bs, vocab_blocks), dtype=torch.int64, device=device)
    _block_prefix_kernel[(bs,)](
        prefix, lse,
        candidates, candidates.stride(0),
        t_max, t_sumexp, d_max, d_sumexp,
        target_logits, target_logits.stride(0),
        draft_logits, d_s0, d_s1,
        target_temperatures, draft_temperatures, req_indices,
        target_vocab, draft_vocab, bs,
        STRIDE=stride, NUM_BLOCKS=stats_blocks,
        PADDED_BLOCKS=triton.next_power_of_2(stats_blocks),
        TARGET_IS_PROBS=target_is_probs, HAS_DRAFT_LOGITS=has_draft, HAS_REQ_INDICES=has_req_indices,
        num_warps=1,
    )  # fmt: skip
    if stride > 2:
        _block_mass_kernel[(bs, stride - 2, vocab_blocks)](
            mass, prefix, lse,
            candidates, candidates.stride(0), verify_lens,
            target_logits, target_logits.stride(0),
            draft_logits, d_s0, d_s1,
            target_temperatures, draft_temperatures, req_indices,
            target_vocab, draft_vocab, bs,
            noise.key, noise.counter,
            STRIDE=stride, NUM_BLOCKS=vocab_blocks, BLOCK=_RESAMPLE_BLOCK,
            TARGET_IS_PROBS=target_is_probs, HAS_DRAFT_LOGITS=has_draft, HAS_CUTOFF=has_cutoff,
            HAS_REQ_INDICES=has_req_indices,
        )  # fmt: skip
    _block_accept_kernel[(bs,)](
        correct_len, raw_len, trim, rej,
        prefix, lse, mass, verify_lens, req_indices,
        bs, noise.key, noise.counter,
        STRIDE=stride, NUM_BLOCKS=vocab_blocks, PADDED_BLOCKS=padded_vocab_blocks,
        HAS_CUTOFF=has_cutoff, HAS_REQ_INDICES=has_req_indices,
        num_warps=1,
    )  # fmt: skip
    _block_resample_kernel[(bs, vocab_blocks)](
        draws_max, draws_arg,
        raw_len, rej,
        candidates, candidates.stride(0),
        target_logits, target_logits.stride(0),
        draft_logits, d_s0, d_s1,
        target_temperatures, draft_temperatures, req_indices,
        target_vocab, draft_vocab, bs,
        noise.key, noise.counter,
        STRIDE=stride, NUM_BLOCKS=vocab_blocks, BLOCK=_RESAMPLE_BLOCK,
        TARGET_IS_PROBS=target_is_probs, HAS_DRAFT_LOGITS=has_draft, HAS_REQ_INDICES=has_req_indices,
    )  # fmt: skip
    _block_insert_kernel[(bs,)](
        bonus, correct_len, raw_len, prefix,
        draws_max, draws_arg,
        candidates, candidates.stride(0), req_indices, noise.counter,
        STRIDE=stride, NUM_BLOCKS=vocab_blocks, PADDED_BLOCKS=padded_vocab_blocks,
        HAS_REQ_INDICES=has_req_indices,
        num_warps=1,
    )  # fmt: skip


def sparse_topk_rejection_triton(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: Optional[torch.Tensor],
    target_temperatures: torch.Tensor,
    draft_temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    req_indices: torch.Tensor,
    target_row_indices: Optional[torch.Tensor] = None,
    max_top_k: int,
    need_top_p: bool,
    noise: RejectionNoise,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    identity_rows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact chain speculative rejection for requests with ``1 <= top_k <= 256``
    (and optional ``top_p``) without materializing full-vocabulary probability tensors."""
    if candidates.stride(-1) != 1:
        candidates = candidates.contiguous()
    full_bs, stride = candidates.shape
    req_indices = req_indices.reshape(-1).to(dtype=torch.int64).contiguous()
    bs = int(req_indices.shape[0])
    device = candidates.device
    if bs == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
        )
    max_k = int(max_top_k)
    assert 1 <= max_k <= MAX_SPARSE_TOPK, max_k
    target_vocab = int(target_logits.shape[-1])
    assert (
        target_logits.stride(-1) == 1
        and target_logits.shape[0] == full_bs * stride
    )
    has_draft = draft_logits is not None
    draft_vocab = int(draft_logits.shape[-1]) if has_draft else target_vocab
    if has_draft:
        assert draft_logits.stride(-1) == 1 and draft_logits.shape[1] >= stride - 1

    if identity_rows:
        target_sub = target_logits[: bs * stride]
    else:
        if target_row_indices is None:
            arange_w = torch.arange(stride, device=device, dtype=torch.int64)
            target_row_indices = (req_indices[:, None] * stride + arange_w).reshape(-1)
        target_sub = target_logits.index_select(0, target_row_indices)
    # radix_topk returns descending values directly (FlashInfer sorted=True / torch.topk).
    topk_vals, topk_idx = radix_topk(target_sub, max_k)
    topk_vals = topk_vals.contiguous()
    topk_idx = topk_idx.to(torch.int64).contiguous()

    target_temperatures = target_temperatures.reshape(-1).contiguous()
    draft_temperatures = draft_temperatures.reshape(-1).contiguous()
    top_ks = top_ks.reshape(-1).to(dtype=torch.int32).contiguous()
    use_top_p = bool(need_top_p and top_ps is not None)
    top_ps_ptr = (
        top_ps.reshape(-1).to(dtype=torch.float32).contiguous()
        if use_top_p
        else target_temperatures
    )

    num_blocks = triton.cdiv(max(target_vocab, draft_vocab), _STATS_BLOCK)
    padded_blocks = triton.next_power_of_2(num_blocks)
    stats = torch.empty(
        (4, bs * stride, num_blocks), dtype=torch.float32, device=device
    )
    t_max, t_sumexp, d_max, d_sumexp = stats[0], stats[1], stats[2], stats[3]
    d_ptr = draft_logits if has_draft else target_logits
    d_s0 = draft_logits.stride(0) if has_draft else 0
    d_s1 = draft_logits.stride(1) if has_draft else 0
    if use_top_p or has_draft:
        _sparse_topk_stats_kernel[(bs * stride, num_blocks)](
            t_max, t_sumexp, d_max, d_sumexp,
            target_logits, target_logits.stride(0),
            d_ptr, d_s0, d_s1,
            target_temperatures, draft_temperatures, req_indices,
            target_vocab, draft_vocab,
            STRIDE=stride, NUM_BLOCKS=num_blocks, BLOCK=_STATS_BLOCK,
            NEED_TOP_P=use_top_p, HAS_DRAFT_LOGITS=has_draft,
        )  # fmt: skip

    lens = torch.empty((2, bs), dtype=torch.int32, device=device)
    correct_len, trim = lens[0], lens[1]
    bonus = torch.empty((bs,), dtype=torch.int64, device=device)
    has_cutoff = cutoff_verify_lens is not None
    verify_lens = (
        cutoff_verify_lens.to(device=device).contiguous() if has_cutoff else correct_len
    )
    padded_k = max(triton.next_power_of_2(max_k), 2)
    warps = 1 if padded_k <= 64 else 4
    _sparse_topk_rejection_kernel[(bs,)](
        correct_len, bonus, trim,
        topk_vals, topk_idx,
        candidates, candidates.stride(0), verify_lens,
        t_max, t_sumexp, d_max, d_sumexp,
        d_ptr, d_s0, d_s1,
        target_temperatures, draft_temperatures,
        top_ks, top_ps_ptr, req_indices,
        target_vocab, draft_vocab, max_k,
        noise.key ^ _SPARSE_TOPK_NOISE_MIX, noise.counter,
        STRIDE=stride, PADDED_K=padded_k,
        NUM_BLOCKS=num_blocks, PADDED_BLOCKS=padded_blocks,
        NEED_TOP_P=use_top_p, HAS_DRAFT_LOGITS=has_draft, HAS_CUTOFF=has_cutoff,
        num_warps=warps,
    )  # fmt: skip
    # Advance counter in stream order AFTER all bs CTAs finish reading it (prevents TP CTA race).
    noise.counter.add_(1)
    return correct_len, bonus, trim


def _assert_supported_bonus(valid: torch.Tensor, greedy_mask: Optional[torch.Tensor]):
    # SelectMixedAccept overwrites greedy rows; their proposal logits can be unwritten.
    if greedy_mask is not None:
        valid = valid | greedy_mask.reshape(-1)
    torch._assert_async(valid.all(), "DSpark block verification has no supported bonus token")


def _verify_cap(
    cutoff_verify_lens: Optional[torch.Tensor], *, bs: int, gamma: int, device
) -> torch.Tensor:
    """[bs] int64: the most drafts a request may keep, ``verify_lens - 1`` floored at 0."""
    if cutoff_verify_lens is None:
        return torch.full((bs,), gamma, dtype=torch.int64, device=device)
    return (cutoff_verify_lens.to(device).reshape(-1).long() - 1).clamp_min(0)


def _block_accept_torch(
    *,
    log_p: torch.Tensor,
    log_q: torch.Tensor,
    tokens: torch.Tensor,
    coins: torch.Tensor,
    cap: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return selected prefix lengths and log scales using one coin per length."""
    bs, gamma = tokens.shape
    lp = log_p[:, :gamma].gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    lq = log_q.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    logs = [torch.zeros_like(cap, dtype=log_p.dtype)]
    for i in range(gamma):
        logs.append(
            torch.where(
                torch.isfinite(lq[:, i]),
                (logs[-1] + (lp[:, i] - lq[:, i])).clamp_max(0.0),
                float("-inf"),
            )
        )
    top = torch.clamp_max(cap + 1, gamma)
    lengths = torch.zeros((bs,), dtype=torch.int64, device=log_p.device)
    for length in range(gamma, 0, -1):
        r = logs[length]
        prob = r.exp()
        if length < gamma:
            a = r.unsqueeze(-1) + log_p[:, length]
            b = log_q[:, length]
            weights = torch.where(b < a, a.exp() * (-torch.expm1(b - a)), 0.0)
            mass = weights.sum(-1)
            partial = (length < top) & torch.isfinite(r) & (r < 0.0)
            prob = torch.where(partial, mass / (mass - r.expm1()), prob)
        take = (lengths == 0) & (length <= top) & (coins[:, length - 1] < prob)
        lengths = torch.where(take, length, lengths)
    return lengths.int(), torch.stack(logs,dim=1).gather(1,lengths[:,None]).squeeze(1)


def sparse_topk_rejection_torch(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: Optional[torch.Tensor],
    target_temperatures: torch.Tensor,
    draft_temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    req_indices: torch.Tensor,
    target_row_indices: Optional[torch.Tensor] = None,
    max_top_k: int,
    need_top_p: bool,
    noise: RejectionNoise,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    identity_rows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU/PyTorch reference matching ``sparse_topk_rejection_triton``."""
    del target_row_indices, identity_rows
    full_bs, stride = candidates.shape
    gamma = stride - 1
    vocab = int(target_logits.shape[-1])
    req_indices = req_indices.reshape(-1).to(dtype=torch.int64)
    bs = int(req_indices.shape[0])
    device = candidates.device
    if bs == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
        )
    gen = torch.Generator(device=device)
    gen.manual_seed(
        ((noise.key ^ _SPARSE_TOPK_NOISE_MIX) + int(noise.counter.item()) * 1_000_003)
        % (2**63)
    )
    cand_sub = candidates.index_select(0, req_indices)
    t_sub = target_logits.view(full_bs, stride, vocab).index_select(0, req_indices)
    t_temp = target_temperatures.reshape(-1).index_select(0, req_indices).clamp_min(1e-6)
    k_sub = top_ks.reshape(-1).index_select(0, req_indices).clamp(1, int(max_top_k))
    p_sub = (
        top_ps.reshape(-1).index_select(0, req_indices)
        if (need_top_p and top_ps is not None)
        else torch.ones((bs,), dtype=torch.float32, device=device)
    )
    scaled_t = t_sub.float() / t_temp.view(bs, 1, 1)
    topk_vals, topk_idx = torch.topk(scaled_t, k=int(max_top_k), dim=-1, sorted=True)
    ranks = torch.arange(int(max_top_k), device=device).view(1, 1, -1)
    valid_k = (ranks < k_sub.view(bs, 1, 1)) & torch.isfinite(topk_vals)
    row_max = topk_vals[..., :1]
    exp_k = torch.where(valid_k & torch.isfinite(row_max), torch.exp(topk_vals - row_max), 0.0)
    topk_sum = exp_k.sum(-1, keepdim=True)
    p_vec = torch.where(topk_sum > 0.0, exp_k / topk_sum.clamp_min(1e-30), 0.0)
    if need_top_p and top_ps is not None:
        full_sum = torch.where(
            torch.isfinite(scaled_t) & torch.isfinite(row_max),
            torch.exp(scaled_t - row_max),
            0.0,
        ).sum(-1, keepdim=True)
        adj_p = torch.clamp(p_sub.view(bs, 1, 1) * (full_sum / topk_sum.clamp_min(1e-30)), max=1.0)
        csum = torch.cumsum(p_vec, dim=-1)
        base_keep = valid_k & ((ranks == 0) | ((csum - p_vec) < adj_p))
        pivot = torch.where(base_keep & (p_vec > 0.0), p_vec, torch.full_like(p_vec, 2.0)).amin(dim=-1, keepdim=True)
        keep_p = valid_k & (p_vec >= pivot) & (p_vec > 0.0)
        p_filt = p_vec.masked_fill(~keep_p, 0.0)
        p_filt_sum = p_filt.sum(-1, keepdim=True)
        p_vec = torch.where(
            (p_sub < 1.0).view(bs, 1, 1) & (p_filt_sum > 0.0),
            p_filt / p_filt_sum.clamp_min(1e-30),
            p_vec,
        )
    p_dense = torch.zeros((bs, stride, vocab), dtype=torch.float32, device=device)
    p_dense.scatter_(-1, topk_idx, p_vec)
    if draft_logits is not None:
        d_temp = draft_temperatures.reshape(-1).index_select(0, req_indices).clamp_min(1e-6)
        d_sub = draft_logits.index_select(0, req_indices)[:, :gamma].float()
        d_max = d_sub.amax(dim=-1, keepdim=True)
        d_exp = torch.where(torch.isfinite(d_sub) & torch.isfinite(d_max), torch.exp((d_sub - d_max) / d_temp.view(bs, 1, 1)), 0.0)
        d_denom = d_exp.sum(-1, keepdim=True)
        q_dense = torch.zeros((bs, gamma, vocab), dtype=torch.float32, device=device)
        q_dense[..., : d_sub.shape[-1]] = torch.where(d_denom > 0.0, d_exp / d_denom.clamp_min(1e-30), 0.0)[..., :vocab]
    else:
        q_dense = torch.zeros((bs, gamma, vocab), dtype=torch.float32, device=device)
        q_dense.scatter_(-1, cand_sub[:, 1:].long().unsqueeze(-1), 1.0)

    coins = torch.rand((bs, gamma), generator=gen, device=device).clamp_min(4.6566127342e-10)
    tokens = cand_sub[:, 1:].long()
    pc = p_dense[:, :gamma].gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    qc = q_dense.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    ok = (pc > 0.0) & (qc > 0.0) & (coins * qc < pc)
    raw = torch.cumprod(ok.int(), dim=-1).sum(-1).int()
    rows = torch.arange(bs, device=device)
    p_rej = p_dense[rows, raw.long()]
    q_pad = torch.cat([q_dense, torch.zeros_like(q_dense[:, :1])], dim=1)
    q_rej = q_pad[rows, raw.long()]
    w = torch.where((raw == gamma).unsqueeze(-1), p_rej, (p_rej - q_rej).clamp_min(0.0))
    w_sum = w.sum(-1, keepdim=True)
    w = torch.where(w_sum > 0.0, w, p_rej)
    w_sum = w.sum(-1, keepdim=True)
    empty_support = (w_sum.squeeze(-1) <= 0.0)
    safe_w = w.clone()
    safe_w[:, -1] = torch.where(empty_support, torch.ones_like(safe_w[:, -1]), safe_w[:, -1])
    bonus = torch.multinomial(safe_w, num_samples=1, generator=gen).squeeze(-1).long()
    bonus = torch.where(empty_support, torch.full_like(bonus, vocab - 1), bonus)
    if cutoff_verify_lens is not None:
        cap = (cutoff_verify_lens.to(device).index_select(0, req_indices).int() - 1).clamp_min(0)
        capped = torch.minimum(raw, cap)
    else:
        capped = raw
    capped_bonus = cand_sub.gather(1, (capped.long() + 1).clamp_max(gamma).unsqueeze(-1)).squeeze(-1)
    bonus = torch.where(capped < raw, capped_bonus, bonus)
    noise.counter.add_(1)
    return capped, bonus.long(), raw - capped


def blockwise_rejection_torch(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: Optional[torch.Tensor],
    target_temperatures: torch.Tensor,
    draft_temperatures: torch.Tensor,
    noise: RejectionNoise,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    req_indices: Optional[torch.Tensor] = None,
    block_verification: bool = False,
    target_is_probs: bool = False,
    greedy_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference with the same math; draws from a generator seeded by (key, counter)."""
    if req_indices is not None:
        req_indices = req_indices.reshape(-1).to(dtype=torch.int64)
        if greedy_mask is not None:
            greedy_mask = greedy_mask.index_select(0, req_indices)
        stride_0 = candidates.shape[1]
        arange_w = torch.arange(stride_0, device=candidates.device, dtype=torch.int64)
        row_idx = (req_indices[:, None] * stride_0 + arange_w).reshape(-1)
        candidates = candidates.index_select(0, req_indices)
        target_logits = target_logits.index_select(0, row_idx)
        if draft_logits is not None:
            draft_logits = draft_logits.index_select(0, req_indices)
        target_temperatures = target_temperatures.reshape(-1).index_select(
            0, req_indices
        )
        draft_temperatures = draft_temperatures.reshape(-1).index_select(0, req_indices)
        if cutoff_verify_lens is not None:
            cutoff_verify_lens = cutoff_verify_lens.to(req_indices.device).index_select(
                0, req_indices
            )
    bs, stride = candidates.shape
    gamma = stride - 1
    vocab = target_logits.shape[-1]
    gen = torch.Generator(device=candidates.device)
    gen.manual_seed((noise.key + int(noise.counter.item()) * 1_000_003) % (2**63))
    t_temp = target_temperatures.reshape(bs, 1, 1).float()
    target = target_logits.float().reshape(bs, stride, vocab)
    if block_verification and not target_is_probs:
        target = target - target.amax(dim=-1, keepdim=True)
    log_p = (
        target.log() if target_is_probs else torch.log_softmax(target / t_temp, dim=-1)
    )
    if gamma == 0:
        # Root-only verification. Categorical sampling via exponential race.
        _assert_supported_bonus(torch.isfinite(log_p[:, 0]).any(-1), greedy_mask)
        draws = torch.empty_like(log_p[:, 0]).exponential_(generator=gen)
        bonus = (log_p[:, 0] - draws.log()).argmax(dim=-1)
        zeros = torch.zeros(bs, dtype=torch.int32, device=candidates.device)
        noise.counter.add_(1)
        return zeros, bonus, zeros
    if draft_logits is not None:
        d_temp = draft_temperatures.reshape(bs, 1, 1).float()
        d = draft_logits[:bs, :gamma].float()
        if block_verification:
            d = d - d.amax(dim=-1, keepdim=True)
        d = d / d_temp
        log_q = torch.full((bs, gamma, vocab), float("-inf"), device=d.device)
        log_q[..., : d.shape[-1]] = torch.log_softmax(d, -1)[..., :vocab]
    else:
        log_q = torch.full((bs, gamma, vocab), float("-inf"), device=log_p.device)
        log_q.scatter_(-1, candidates[:, 1:].unsqueeze(-1), 0.0)
    coins = torch.rand((bs, gamma), generator=gen, device=candidates.device)
    if block_verification:
        gumbel = -torch.empty_like(log_p[:, 0]).exponential_(generator=gen).log()
    else:
        gumbel = -torch.log(
            -torch.log(torch.rand((bs, vocab), generator=gen, device=candidates.device))
        )
    tokens = candidates[:, 1:].long()
    coins = coins.clamp_min(4.6566127342e-10)
    cap = _verify_cap(cutoff_verify_lens, bs=bs, gamma=gamma, device=candidates.device)
    if block_verification:
        proposal_log_probs = log_q.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        _assert_supported_bonus(torch.isfinite(proposal_log_probs).all(-1), greedy_mask)
        raw, log_scale = _block_accept_torch(
            log_p=log_p, log_q=log_q, tokens=tokens, coins=coins, cap=cap
        )
    else:
        lp = log_p[:, :gamma].gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        lq = log_q.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        ok = (lq > float("-inf")) & (lp > torch.log(coins) + lq)
        raw = torch.cumprod(ok.int(), dim=-1).sum(-1).int()
        log_scale = torch.zeros((bs,), dtype=log_p.dtype, device=log_p.device)
    rows = torch.arange(bs, device=candidates.device)
    lp_rej = log_p[rows, raw.long()]
    lp_scaled = lp_rej + log_scale.unsqueeze(-1)
    lq_rej = torch.cat([log_q, log_q[:, :1]], 1)[rows, raw.long()]
    if block_verification:
        log_diff = lp_scaled + (-torch.expm1(lq_rej - lp_scaled)).log()
        residual = torch.where(lq_rej < lp_scaled, log_diff, float("-inf"))
        residual = torch.where(raw.unsqueeze(-1) == gamma, lp_rej, residual)
        _assert_supported_bonus(
            (raw > cap) | torch.isfinite(residual).any(-1), greedy_mask
        )
    else:
        residual = torch.where(
            raw.unsqueeze(-1) == gamma,
            lp_rej,
            torch.where(
                lq_rej < lp_scaled,
                lp_scaled + torch.log1p(-torch.exp(lq_rej - lp_scaled)),
                float("-inf"),
            ),
        )
        # fp32 can erase the whole residual of near-identical p and q: sample p instead.
        residual = torch.where(
            torch.isfinite(residual).any(-1, keepdim=True), residual, lp_rej
        )
    bonus = (residual + gumbel).argmax(-1)
    capped = torch.minimum(raw, cap.int())
    capped_bonus = candidates.gather(
        1, (capped.long() + 1).clamp_max(gamma).unsqueeze(-1)
    ).squeeze(-1)
    bonus = torch.where(capped < raw, capped_bonus, bonus)
    noise.counter.add_(1)
    return capped, bonus.long(), raw - capped
