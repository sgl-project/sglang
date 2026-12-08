# SPDX-License-Identifier: Apache-2.0
# Adapted from facebookresearch/textseal's Apache-2.0 selector implementation.

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.sampling.murmur_hash import fmix32, murmur3_mix

_BLOCK_SIZE = 8192
_HISTORY_BLOCK_SIZE = 1024
_CLEAR_BLOCK_SIZE = 1024
_MAX_FAST_TOP_K = 8192
_UINT32_SCALE = tl.constexpr(float(1 << 32))


def watermark_selector_num_splits(vocab_size: int) -> int:
    return triton.cdiv(vocab_size, _BLOCK_SIZE)


def can_use_finite_topk_watermark(max_top_k: int | None, vocab_size: int) -> bool:
    return (
        max_top_k is not None
        and 1 < max_top_k < vocab_size
        and max_top_k <= _MAX_FAST_TOP_K
        and vocab_size >= 64
    )


@triton.jit
def _log_uniform_from_hash(hashed):
    # fp32 (h + 0.5) / 2^32 rounds to 1.0 for h >= 2^32 - 128; log1p of the
    # complement keeps log(u) strictly negative there.
    lower = tl.log((hashed.to(tl.float32) + 0.5) / _UINT32_SCALE)
    complement = (0xFFFFFFFF - hashed).to(tl.float32) + 0.5
    upper = libdevice.log1p(-complement / _UINT32_SCALE)
    return tl.where(hashed < 0x80000000, lower, upper)


@triton.jit
def _canonicalize_topk_kernel(
    probabilities,
    topk_probabilities,
    topk_token_ids,
    vocab_size: tl.constexpr,
    top_k,
    BLOCK_K: tl.constexpr,
    SCAN_BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ranks = tl.arange(0, BLOCK_K)
    rank_mask = ranks < top_k
    row_offset = row * top_k
    candidate_probabilities = tl.load(
        topk_probabilities + row_offset + ranks,
        mask=rank_mask,
        other=float("inf"),
    ).to(tl.float32)
    candidate_token_ids = tl.load(
        topk_token_ids + row_offset + ranks, mask=rank_mask, other=0
    ).to(tl.int64)
    boundary = tl.min(candidate_probabilities, axis=0)
    above_boundary = rank_mask & (candidate_probabilities > boundary)
    above_positions = tl.cumsum(above_boundary.to(tl.int32), axis=0) - 1
    tl.store(
        topk_probabilities + row_offset + above_positions,
        candidate_probabilities,
        mask=above_boundary,
    )
    tl.store(
        topk_token_ids + row_offset + above_positions,
        candidate_token_ids,
        mask=above_boundary,
    )

    num_above = tl.sum(above_boundary.to(tl.int32), axis=0)
    needed_at_boundary = top_k - num_above
    seen_at_boundary = 0
    scan_start = 0
    while scan_start < vocab_size:
        token_ids = scan_start + tl.arange(0, SCAN_BLOCK_SIZE)
        in_bounds = token_ids < vocab_size
        values = tl.load(
            probabilities + row * vocab_size + token_ids,
            mask=in_bounds,
            other=-1.0,
        ).to(tl.float32)
        at_boundary = in_bounds & (values == boundary)
        local_positions = tl.cumsum(at_boundary.to(tl.int32), axis=0) - 1
        selected = at_boundary & (
            seen_at_boundary + local_positions < needed_at_boundary
        )
        output_positions = num_above + seen_at_boundary + local_positions
        tl.store(
            topk_probabilities + row_offset + output_positions,
            boundary,
            mask=selected,
        )
        tl.store(
            topk_token_ids + row_offset + output_positions,
            token_ids,
            mask=selected,
        )
        seen_at_boundary += tl.sum(at_boundary.to(tl.int32), axis=0)
        scan_start += SCAN_BLOCK_SIZE

    tl.debug_barrier()
    corrected_probabilities = tl.load(
        topk_probabilities + row_offset + ranks, mask=rank_mask, other=0.0
    ).to(tl.float32)
    corrected_token_ids = tl.load(
        topk_token_ids + row_offset + ranks, mask=rank_mask, other=0
    ).to(tl.int64)
    probability_bits = corrected_probabilities.to(tl.int32, bitcast=True)
    packed = (probability_bits.to(tl.int64) << 32) | (0xFFFFFFFF - corrected_token_ids)
    packed = tl.where(rank_mask, packed, -1)
    sorted_packed = tl.sort(packed, descending=True)
    sorted_token_ids = 0xFFFFFFFF - (sorted_packed & 0xFFFFFFFF)
    sorted_probabilities = tl.load(
        probabilities + row * vocab_size + sorted_token_ids,
        mask=rank_mask,
        other=0.0,
    )
    tl.store(
        topk_probabilities + row_offset + ranks,
        sorted_probabilities,
        mask=rank_mask,
    )
    tl.store(
        topk_token_ids + row_offset + ranks,
        sorted_token_ids,
        mask=rank_mask,
    )


@triton.jit
def _select_topk_watermark_token(
    topk_probabilities,
    topk_token_ids,
    context_hash,
    top_k,
    top_p,
    min_p,
    key,
    key_b,
    mixing_threshold,
    max_probability_threshold,
    row,
    candidate_count,
    BLOCK_K: tl.constexpr,
    DUAL_KEY: tl.constexpr,
    APPLY_ENTROPY_GATE: tl.constexpr,
):
    ranks = tl.arange(0, BLOCK_K)
    in_bounds = ranks < candidate_count
    offsets = row * candidate_count + ranks
    probabilities = tl.load(topk_probabilities + offsets, mask=in_bounds, other=0.0).to(
        tl.float32
    )
    token_ids = tl.load(topk_token_ids + offsets, mask=in_bounds, other=0).to(tl.uint32)
    cumulative = tl.cumsum(probabilities, axis=0)
    max_probability = tl.load(topk_probabilities + row * candidate_count).to(tl.float32)
    is_candidate = (
        in_bounds
        & (probabilities > 0.0)
        & (ranks < top_k)
        & ((cumulative - probabilities) <= top_p)
        & (probabilities >= max_probability * min_p)
    )
    below_probability_threshold = True
    if APPLY_ENTROPY_GATE:
        candidate_mass = tl.sum(tl.where(is_candidate, probabilities, 0.0), axis=0)
        below_probability_threshold = (
            max_probability / candidate_mass <= max_probability_threshold
        )

    state: tl.uint32 = 0
    state = murmur3_mix(state, (key & 0xFFFFFFFF).to(tl.uint32))
    state = murmur3_mix(state, ((key >> 32) & 0xFFFFFFFF).to(tl.uint32))
    state = murmur3_mix(state, context_hash.to(tl.uint32))
    state = murmur3_mix(state, token_ids)
    hashed = fmix32(state ^ 16)
    if DUAL_KEY:
        mask_state: tl.uint32 = 0
        mask_state = murmur3_mix(mask_state, (key & 0xFFFFFFFF).to(tl.uint32))
        mask_state = murmur3_mix(mask_state, ((key >> 32) & 0xFFFFFFFF).to(tl.uint32))
        mask_state = murmur3_mix(mask_state, (key_b & 0xFFFFFFFF).to(tl.uint32))
        mask_state = murmur3_mix(mask_state, ((key_b >> 32) & 0xFFFFFFFF).to(tl.uint32))
        mask_state = murmur3_mix(mask_state, context_hash.to(tl.uint32))
        use_key_a = fmix32(mask_state ^ 20).to(tl.uint64) < mixing_threshold.to(
            tl.uint64
        )
        state_b: tl.uint32 = 0
        state_b = murmur3_mix(state_b, (key_b & 0xFFFFFFFF).to(tl.uint32))
        state_b = murmur3_mix(state_b, ((key_b >> 32) & 0xFFFFFFFF).to(tl.uint32))
        state_b = murmur3_mix(state_b, context_hash.to(tl.uint32))
        state_b = murmur3_mix(state_b, token_ids)
        hashed = tl.where(use_key_a, hashed, fmix32(state_b ^ 16))
    safe_probabilities = tl.where(is_candidate, probabilities, 1.0)
    scores = tl.where(
        is_candidate,
        _log_uniform_from_hash(hashed) / safe_probabilities,
        -float("inf"),
    )
    max_score = tl.max(scores, axis=0)
    token_id = tl.min(tl.where(scores == max_score, token_ids, 0x7FFFFFFF), axis=0).to(
        tl.int32
    )
    return token_id, below_probability_threshold


@triton.jit
def _force_selected_token(
    logits,
    row,
    token_id,
    eligible,
    vocab_size: tl.constexpr,
    CLEAR_BLOCK_SIZE: tl.constexpr,
):
    clear_start = 0
    while clear_start < vocab_size:
        offsets = clear_start + tl.arange(0, CLEAR_BLOCK_SIZE)
        tl.store(
            logits + row * vocab_size + offsets,
            -float("inf"),
            mask=eligible & (offsets < vocab_size),
        )
        clear_start += CLEAR_BLOCK_SIZE
    tl.debug_barrier()
    tl.store(logits + row * vocab_size + token_id, 0.0, mask=eligible)


@triton.jit
def _watermark_force_topk_kernel(
    logits,
    topk_probabilities,
    topk_token_ids,
    context_hashes,
    eligible,
    top_ks,
    top_ps,
    min_ps,
    keys,
    keys_b,
    mixing_thresholds,
    max_probability_threshold,
    output_token_ids,
    vocab_size: tl.constexpr,
    candidate_count,
    BLOCK_K: tl.constexpr,
    CLEAR_BLOCK_SIZE: tl.constexpr,
    DUAL_KEY: tl.constexpr,
    APPLY_ENTROPY_GATE: tl.constexpr,
    ROWS_PER_CONFIG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    config_row = row // ROWS_PER_CONFIG
    row_eligible = tl.load(eligible + row)
    context_hash = tl.load(context_hashes + row).to(tl.uint32)
    key = tl.load(keys + config_row).to(tl.uint64)
    key_b = tl.load(keys_b + config_row).to(tl.uint64)
    mixing_threshold = tl.load(mixing_thresholds + config_row).to(tl.uint64)
    token_id, below_probability_threshold = _select_topk_watermark_token(
        topk_probabilities,
        topk_token_ids,
        context_hash,
        tl.load(top_ks + config_row),
        tl.load(top_ps + config_row),
        tl.load(min_ps + config_row),
        key,
        key_b,
        mixing_threshold,
        max_probability_threshold,
        row,
        candidate_count,
        BLOCK_K,
        DUAL_KEY,
        APPLY_ENTROPY_GATE,
    )
    row_eligible &= below_probability_threshold
    _force_selected_token(
        logits,
        row,
        token_id,
        row_eligible,
        vocab_size,
        CLEAR_BLOCK_SIZE,
    )
    tl.store(output_token_ids + row, tl.where(row_eligible, token_id, -1))


@triton.jit
def _prepare_watermark_contexts_kernel(
    token_ids,
    lengths,
    write_positions,
    watermarked_context_hashes,
    num_watermarked_contexts,
    req_pool_indices,
    context_windows,
    watermark_enabled,
    top_ks,
    output_context_hashes,
    output_eligible,
    context_window: tl.constexpr,
    max_contexts_per_req: tl.constexpr,
    HISTORY_BLOCK_SIZE: tl.constexpr,
    RECORD_CONTEXT: tl.constexpr,
):
    row = tl.program_id(0)
    pool_index = tl.load(req_pool_indices + row).to(tl.int64)
    length = tl.load(lengths + pool_index)
    write_position = tl.load(write_positions + pool_index)
    requested_window = tl.load(context_windows + row)
    context_length = tl.minimum(length, requested_window)
    start = tl.where(length == context_window, write_position, 0)
    source_start = length - context_length

    state = tl.full((), 0, tl.uint32)
    for index in range(context_window):
        ring_index = (start + source_start + index) % context_window
        token = tl.load(token_ids + pool_index * context_window + ring_index).to(
            tl.uint32
        )
        mixed = murmur3_mix(state, token).to(tl.uint32)
        state = tl.where(index < context_length, mixed, state).to(tl.uint32)
    context_hash = fmix32(state ^ (context_length * 4).to(tl.uint32))

    count = tl.load(num_watermarked_contexts + pool_index)
    eligible = (
        tl.load(watermark_enabled + row)
        & (tl.load(top_ks + row) > 1)
        & (context_length > 0)
        & (count < max_contexts_per_req)
    )
    repeated = False
    offset = 0
    while (offset < count) & eligible:
        positions = offset + tl.arange(0, HISTORY_BLOCK_SIZE)
        mask = positions < count
        previous_hashes = tl.load(
            watermarked_context_hashes + pool_index * max_contexts_per_req + positions,
            mask=mask,
            other=0,
        )
        repeated |= (
            tl.sum((previous_hashes == context_hash.to(tl.int32)) & mask, axis=0) > 0
        )
        offset += HISTORY_BLOCK_SIZE
    eligible &= ~repeated

    tl.store(output_context_hashes + row, context_hash.to(tl.int64))
    tl.store(output_eligible + row, eligible)
    if RECORD_CONTEXT:
        tl.store(
            watermarked_context_hashes + pool_index * max_contexts_per_req + count,
            context_hash.to(tl.int32),
            mask=eligible,
        )
        tl.store(num_watermarked_contexts + pool_index, count + 1, mask=eligible)


@triton.jit
def _watermark_force_topk_with_state_kernel(
    logits,
    topk_probabilities,
    topk_token_ids,
    token_history,
    lengths,
    write_positions,
    watermarked_context_hashes,
    num_watermarked_contexts,
    req_pool_indices,
    context_windows,
    watermark_enabled,
    top_ks,
    top_ps,
    min_ps,
    keys,
    keys_b,
    mixing_thresholds,
    max_probability_threshold,
    output_context_hashes,
    output_eligible,
    output_token_ids,
    context_window: tl.constexpr,
    max_contexts_per_req: tl.constexpr,
    vocab_size: tl.constexpr,
    candidate_count,
    BLOCK_K: tl.constexpr,
    HISTORY_BLOCK_SIZE: tl.constexpr,
    CLEAR_BLOCK_SIZE: tl.constexpr,
    DUAL_KEY: tl.constexpr,
    APPLY_ENTROPY_GATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pool_index = tl.load(req_pool_indices + row).to(tl.int64)
    length = tl.load(lengths + pool_index)
    write_position = tl.load(write_positions + pool_index)
    requested_window = tl.load(context_windows + row)
    context_length = tl.minimum(length, requested_window)
    start = tl.where(length == context_window, write_position, 0)
    source_start = length - context_length

    state = tl.full((), 0, tl.uint32)
    for index in range(context_window):
        ring_index = (start + source_start + index) % context_window
        token = tl.load(token_history + pool_index * context_window + ring_index).to(
            tl.uint32
        )
        mixed = murmur3_mix(state, token).to(tl.uint32)
        state = tl.where(index < context_length, mixed, state).to(tl.uint32)
    context_hash = fmix32(state ^ (context_length * 4).to(tl.uint32))

    count = tl.load(num_watermarked_contexts + pool_index)
    eligible = (
        tl.load(watermark_enabled + row)
        & (tl.load(top_ks + row) > 1)
        & (context_length > 0)
        & (count < max_contexts_per_req)
    )
    repeated = False
    history_offset = 0
    while (history_offset < count) & eligible:
        positions = history_offset + tl.arange(0, HISTORY_BLOCK_SIZE)
        mask = positions < count
        previous_hashes = tl.load(
            watermarked_context_hashes + pool_index * max_contexts_per_req + positions,
            mask=mask,
            other=0,
        )
        repeated |= (
            tl.sum((previous_hashes == context_hash.to(tl.int32)) & mask, axis=0) > 0
        )
        history_offset += HISTORY_BLOCK_SIZE
    eligible &= ~repeated

    key = tl.load(keys + row).to(tl.uint64)
    key_b = tl.load(keys_b + row).to(tl.uint64)
    mixing_threshold = tl.load(mixing_thresholds + row).to(tl.uint64)
    token_id, below_probability_threshold = _select_topk_watermark_token(
        topk_probabilities,
        topk_token_ids,
        context_hash,
        tl.load(top_ks + row),
        tl.load(top_ps + row),
        tl.load(min_ps + row),
        key,
        key_b,
        mixing_threshold,
        max_probability_threshold,
        row,
        candidate_count,
        BLOCK_K,
        DUAL_KEY,
        APPLY_ENTROPY_GATE,
    )
    eligible &= below_probability_threshold
    _force_selected_token(
        logits,
        row,
        token_id,
        eligible,
        vocab_size,
        CLEAR_BLOCK_SIZE,
    )
    tl.store(output_context_hashes + row, context_hash.to(tl.int64))
    tl.store(output_eligible + row, eligible)
    tl.store(output_token_ids + row, tl.where(eligible, token_id, -1))
    tl.store(
        watermarked_context_hashes + pool_index * max_contexts_per_req + count,
        context_hash.to(tl.int32),
        mask=eligible,
    )
    tl.store(num_watermarked_contexts + pool_index, count + 1, mask=eligible)


@triton.jit
def _append_watermark_tokens_kernel(
    token_history,
    lengths,
    write_positions,
    req_pool_indices,
    next_token_ids,
    context_window: tl.constexpr,
):
    row = tl.program_id(0)
    pool_index = tl.load(req_pool_indices + row).to(tl.int64)
    write_position = tl.load(write_positions + pool_index)
    next_token_id = tl.load(next_token_ids + row)
    tl.store(
        token_history + pool_index * context_window + write_position,
        next_token_id.to(tl.int32),
    )
    tl.store(
        write_positions + pool_index,
        (write_position + 1) % context_window,
    )
    length = tl.load(lengths + pool_index)
    tl.store(lengths + pool_index, tl.minimum(length + 1, context_window))


@triton.jit
def _speculative_context_hash_kernel(
    token_history,
    lengths,
    write_positions,
    req_pool_indices,
    draft_tokens,
    custom_mask,
    positions,
    context_windows,
    output_context_hashes,
    output_context_lengths,
    context_window: tl.constexpr,
    draft_token_num: tl.constexpr,
    FULL_MASK: tl.constexpr,
):
    row = tl.program_id(0)
    request_row = row // draft_token_num
    draft_position = row % draft_token_num
    pool_index = tl.load(req_pool_indices + request_row).to(tl.int64)
    length = tl.load(lengths + pool_index)
    write_position = tl.load(write_positions + pool_index)
    requested_window = tl.load(context_windows + request_row)
    base_length = tl.minimum(length, requested_window)
    start = tl.where(length == context_window, write_position, 0)
    source_start = length - base_length

    if FULL_MASK:
        prefix_length = tl.load(positions + request_row * draft_token_num).to(tl.int64)
        request_offset = tl.full((), 0, tl.int64)
        prior_request = 0
        while prior_request < request_row:
            prior_prefix_length = tl.load(
                positions + prior_request * draft_token_num
            ).to(tl.int64)
            request_offset += draft_token_num * (prior_prefix_length + draft_token_num)
            prior_request += 1
        mask_row_offset = (
            request_offset
            + draft_position * (prefix_length + draft_token_num)
            + prefix_length
        )
    else:
        mask_row_offset = row * draft_token_num

    ancestor_count = 0
    for candidate in range(1, draft_token_num):
        ancestor_count += tl.load(custom_mask + mask_row_offset + candidate).to(
            tl.int32
        )
    total_length = base_length + ancestor_count
    context_length = tl.minimum(total_length, requested_window)
    skip = total_length - context_length

    state = tl.full((), 0, tl.uint32)
    rank = 0
    for candidate in range(context_window):
        valid = candidate < base_length
        ring_index = (start + source_start + candidate) % context_window
        token = tl.load(token_history + pool_index * context_window + ring_index).to(
            tl.uint32
        )
        mixed = murmur3_mix(state, token).to(tl.uint32)
        state = tl.where(valid & (rank >= skip), mixed, state).to(tl.uint32)
        rank += valid
    for candidate in range(1, draft_token_num):
        valid = tl.load(custom_mask + mask_row_offset + candidate)
        token = tl.load(draft_tokens + request_row * draft_token_num + candidate).to(
            tl.uint32
        )
        mixed = murmur3_mix(state, token).to(tl.uint32)
        state = tl.where(valid & (rank >= skip), mixed, state).to(tl.uint32)
        rank += valid

    context_hash = fmix32(state ^ (context_length * 4).to(tl.uint32))
    tl.store(output_context_hashes + row, context_hash.to(tl.int64))
    tl.store(output_context_lengths + row, context_length)


@triton.jit
def _speculative_context_eligible_kernel(
    watermarked_context_hashes,
    num_watermarked_contexts,
    req_pool_indices,
    context_hashes,
    context_lengths,
    watermark_enabled,
    top_ks,
    output_eligible,
    draft_token_num: tl.constexpr,
    max_contexts_per_req: tl.constexpr,
    HISTORY_BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    request_row = row // draft_token_num
    draft_position = row % draft_token_num
    pool_index = tl.load(req_pool_indices + request_row).to(tl.int64)
    context_hash = tl.load(context_hashes + row).to(tl.int32)
    count = tl.load(num_watermarked_contexts + pool_index)
    eligible = (
        tl.load(watermark_enabled + request_row)
        & (tl.load(top_ks + request_row) > 1)
        & (tl.load(context_lengths + row) > 0)
        & (count < max_contexts_per_req)
    )

    repeated = False
    history_offset = 0
    while (history_offset < count) & eligible:
        history_positions = history_offset + tl.arange(0, HISTORY_BLOCK_SIZE)
        history_mask = history_positions < count
        previous_hashes = tl.load(
            watermarked_context_hashes
            + pool_index * max_contexts_per_req
            + history_positions,
            mask=history_mask,
            other=0,
        )
        repeated |= tl.sum((previous_hashes == context_hash) & history_mask, axis=0) > 0
        history_offset += HISTORY_BLOCK_SIZE
    for prior_position in range(draft_token_num):
        prior_hash = tl.load(
            context_hashes + request_row * draft_token_num + prior_position
        ).to(tl.int32)
        repeated |= (prior_position < draft_position) & (prior_hash == context_hash)
    tl.store(output_eligible + row, eligible & ~repeated)


@triton.jit
def _record_speculative_contexts_kernel(
    watermarked_context_hashes,
    num_watermarked_contexts,
    req_pool_indices,
    context_hashes,
    selected,
    accept_indices,
    accept_lens,
    max_contexts_per_req: tl.constexpr,
    max_accept_tokens: tl.constexpr,
):
    request_row = tl.program_id(0)
    pool_index = tl.load(req_pool_indices + request_row).to(tl.int64)
    count = tl.load(num_watermarked_contexts + pool_index)
    accept_length = tl.load(accept_lens + request_row)
    for position in range(max_accept_tokens):
        row = tl.load(accept_indices + request_row * max_accept_tokens + position).to(
            tl.int64
        )
        row = tl.maximum(row, 0)
        should_record = (
            (position < accept_length)
            & tl.load(selected + row)
            & (count < max_contexts_per_req)
        )
        context_hash = tl.load(context_hashes + row).to(tl.int32)
        tl.store(
            watermarked_context_hashes + pool_index * max_contexts_per_req + count,
            context_hash,
            mask=should_record,
        )
        count += should_record
    tl.store(num_watermarked_contexts + pool_index, count)


@triton.jit
def _append_speculative_watermark_tokens_kernel(
    token_history,
    lengths,
    write_positions,
    req_pool_indices,
    accept_tokens,
    accept_lens,
    context_window: tl.constexpr,
    max_accept_tokens: tl.constexpr,
):
    request_row = tl.program_id(0)
    pool_index = tl.load(req_pool_indices + request_row).to(tl.int64)
    write_position = tl.load(write_positions + pool_index)
    length = tl.load(lengths + pool_index)
    accept_length = tl.load(accept_lens + request_row)
    for position in range(max_accept_tokens):
        valid = position < accept_length
        token = tl.load(accept_tokens + request_row * max_accept_tokens + position)
        tl.store(
            token_history + pool_index * context_window + write_position,
            token.to(tl.int32),
            mask=valid,
        )
        write_position = tl.where(
            valid, (write_position + 1) % context_window, write_position
        )
        length = tl.where(valid, tl.minimum(length + 1, context_window), length)
    tl.store(write_positions + pool_index, write_position)
    tl.store(lengths + pool_index, length)


@triton.jit
def _watermark_force_partial_argmax_kernel(
    logits,
    sorted_probabilities,
    sorted_token_ids,
    cumulative_probabilities,
    context_hashes,
    eligible,
    top_ks,
    top_ps,
    min_ps,
    keys,
    keys_b,
    mixing_thresholds,
    partial_scores,
    partial_token_ids,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DUAL_KEY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    ranks = split * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = ranks < vocab_size
    sorted_offsets = row * vocab_size + ranks
    probabilities = tl.load(
        sorted_probabilities + sorted_offsets, mask=in_bounds, other=0.0
    ).to(tl.float32)
    cumulative = tl.load(
        cumulative_probabilities + sorted_offsets, mask=in_bounds, other=0.0
    ).to(tl.float32)
    token_ids = tl.load(sorted_token_ids + sorted_offsets, mask=in_bounds, other=0).to(
        tl.uint32
    )
    row_eligible = tl.load(eligible + row)
    top_k = tl.load(top_ks + row)
    top_p = tl.load(top_ps + row)
    min_p = tl.load(min_ps + row)
    max_probability = tl.load(sorted_probabilities + row * vocab_size).to(tl.float32)
    is_candidate = (
        row_eligible
        & in_bounds
        & (probabilities > 0.0)
        & (ranks < top_k)
        & ((cumulative - probabilities) <= top_p)
        & (probabilities >= max_probability * min_p)
    )

    key = tl.load(keys + row).to(tl.uint64)
    state: tl.uint32 = 0
    state = murmur3_mix(state, (key & 0xFFFFFFFF).to(tl.uint32))
    state = murmur3_mix(state, ((key >> 32) & 0xFFFFFFFF).to(tl.uint32))
    context_hash = tl.load(context_hashes + row).to(tl.uint32)
    state = murmur3_mix(state, context_hash)
    state = murmur3_mix(state, token_ids)
    hashed = fmix32(state ^ 16)
    if DUAL_KEY:
        key_b = tl.load(keys_b + row).to(tl.uint64)
        mask_state: tl.uint32 = 0
        mask_state = murmur3_mix(mask_state, (key & 0xFFFFFFFF).to(tl.uint32))
        mask_state = murmur3_mix(mask_state, ((key >> 32) & 0xFFFFFFFF).to(tl.uint32))
        mask_state = murmur3_mix(mask_state, (key_b & 0xFFFFFFFF).to(tl.uint32))
        mask_state = murmur3_mix(mask_state, ((key_b >> 32) & 0xFFFFFFFF).to(tl.uint32))
        mask_state = murmur3_mix(mask_state, context_hash)
        use_key_a = fmix32(mask_state ^ 20).to(tl.uint64) < tl.load(
            mixing_thresholds + row
        ).to(tl.uint64)
        state_b: tl.uint32 = 0
        state_b = murmur3_mix(state_b, (key_b & 0xFFFFFFFF).to(tl.uint32))
        state_b = murmur3_mix(state_b, ((key_b >> 32) & 0xFFFFFFFF).to(tl.uint32))
        state_b = murmur3_mix(state_b, context_hash)
        state_b = murmur3_mix(state_b, token_ids)
        hashed = tl.where(use_key_a, hashed, fmix32(state_b ^ 16))
    safe_probabilities = tl.where(is_candidate, probabilities, 1.0)
    scores = tl.where(
        is_candidate,
        _log_uniform_from_hash(hashed) / safe_probabilities,
        -float("inf"),
    )
    local_score = tl.max(scores, axis=0)
    local_token = tl.min(tl.where(scores == local_score, token_ids, 0xFFFFFFFF), axis=0)
    output_offset = row * num_splits + split
    tl.store(partial_scores + output_offset, local_score)
    tl.store(partial_token_ids + output_offset, local_token.to(tl.int32))
    tl.store(
        logits + row * vocab_size + ranks,
        -float("inf"),
        mask=row_eligible & in_bounds,
    )


@triton.jit
def _watermark_key_prefix(key, key_b, mix_threshold, ctx_hash, DUAL_KEY: tl.constexpr):
    if DUAL_KEY:
        ms = tl.full((), 0, tl.uint32)
        ms = murmur3_mix(ms, (key & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
        ms = murmur3_mix(ms, ((key >> 32) & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
        ms = murmur3_mix(ms, (key_b & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
        ms = murmur3_mix(ms, ((key_b >> 32) & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
        ms = murmur3_mix(ms, ctx_hash).to(tl.uint32)
        key = tl.where(fmix32(ms ^ 20).to(tl.uint64) < mix_threshold, key, key_b)
    pref = tl.full((), 0, tl.uint32)
    pref = murmur3_mix(pref, (key & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
    pref = murmur3_mix(pref, ((key >> 32) & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
    return murmur3_mix(pref, ctx_hash).to(tl.uint32)


@triton.jit
def _f2u(x):
    u = x.to(tl.uint32, bitcast=True)
    return tl.where((u & 0x80000000) != 0, u ^ 0xFFFFFFFF, u ^ 0x80000000)


@triton.jit
def _u2f(k):
    raw = tl.where((k & 0x80000000) == 0, k ^ 0xFFFFFFFF, k ^ 0x80000000)
    return raw.to(tl.float32, bitcast=True)


@triton.jit
def _load_scaled_u(
    logits,
    logits_row_stride,
    row,
    s_idx,
    inv_t,
    vocab_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offs = s_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_b = offs < vocab_size
    v = (
        tl.load(
            logits + row * logits_row_stride + offs, mask=in_b, other=-float("inf")
        ).to(tl.float32)
        * inv_t
    )
    ok = in_b & (v == v) & (v > -float("inf"))
    sc = tl.where(ok, tl.where(v == 0.0, 0.0, v), -float("inf"))
    uv = tl.where(ok, _f2u(sc).to(tl.uint32).to(tl.int64), tl.full((), 0, tl.int64))
    return offs, ok, sc, uv


@triton.jit
def _watermark_pivot_stats_kernel(
    logits,
    logits_row_stride,
    eligible,
    wm_any,
    temperatures,
    split_max,
    split_max_u,
    split_sum_exp,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_CONFIG: tl.constexpr,
    HAS_WM_ANY: tl.constexpr,
):
    if HAS_WM_ANY:
        if tl.load(wm_any) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    out_off = row * num_splits + split
    if tl.load(eligible + row) != 0:
        cfg_row = row // ROWS_PER_CONFIG
        temp = tl.load(temperatures + cfg_row).to(tl.float32)
        inv_t = tl.where(temp > 0.0, 1.0 / temp, 1.0)
        offs_s, ok, sc, _uv_s = _load_scaled_u(
            logits, logits_row_stride, row, split, inv_t, vocab_size, BLOCK_SIZE
        )
        smax = tl.max(sc, axis=0)
        smax_safe = tl.where(smax > -float("inf"), smax, 0.0)
        smax_u = tl.where(smax > -float("inf"), _f2u(smax), tl.full((), 0, tl.uint32))
        sexp = tl.sum(tl.where(ok, tl.exp(sc - smax_safe), 0.0), axis=0)
        tl.store(split_max + out_off, smax)
        tl.store(split_max_u + out_off, smax_u.to(tl.int32))
        tl.store(split_sum_exp + out_off, sexp)
    else:
        tl.store(split_max + out_off, -float("inf"))
        tl.store(split_max_u + out_off, 0)
        tl.store(split_sum_exp + out_off, 0.0)


@triton.jit
def _watermark_pivot_search_kernel(
    logits,
    logits_row_stride,
    eligible,
    wm_any,
    temperatures,
    top_ks,
    top_ps,
    min_ps,
    split_max,
    split_max_u,
    split_sum_exp,
    max_probability,
    out_tau_u,
    out_max_tie,
    out_row_max,
    out_active,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    NUM_SPLITS_POW2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_CONFIG: tl.constexpr,
    HAS_TOP_K: tl.constexpr,
    HAS_TOP_P: tl.constexpr,
    HAS_MIN_P: tl.constexpr,
    APPLY_ENTROPY_GATE: tl.constexpr,
    HAS_WM_ANY: tl.constexpr,
):
    if HAS_WM_ANY:
        if tl.load(wm_any) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    if tl.load(eligible + row) != 0:
        cfg_row = row // ROWS_PER_CONFIG
        sp = tl.arange(0, NUM_SPLITS_POW2)
        sp_mask = sp < num_splits
        smax_v = tl.load(
            split_max + row * num_splits + sp, mask=sp_mask, other=-float("inf")
        )
        sexp_v = tl.load(split_sum_exp + row * num_splits + sp, mask=sp_mask, other=0.0)
        row_max = tl.max(smax_v, axis=0)
        row_max_safe = tl.where(row_max > -float("inf"), row_max, 0.0)
        row_z = tl.sum(
            tl.where(
                sp_mask & (smax_v > -float("inf")),
                sexp_v * tl.exp(smax_v - row_max_safe),
                0.0,
            ),
            axis=0,
        )
        has_valid = (row_max > -float("inf")) & (row_z > 0.0)
        if APPLY_ENTROPY_GATE:
            has_valid = has_valid & (
                (1.0 / tl.where(row_z > 0.0, row_z, 1.0)) <= max_probability
            )
        if has_valid:
            temp = tl.load(temperatures + cfg_row).to(tl.float32)
            inv_t = tl.where(temp > 0.0, 1.0 / temp, 1.0)
            raw_k = (
                tl.load(top_ks + cfg_row).to(tl.int32)
                if HAS_TOP_K
                else tl.full((), vocab_size, tl.int32)
            )
            eff_k = tl.where(raw_k <= 0, vocab_size, tl.minimum(raw_k, vocab_size))
            top_p = (
                tl.load(top_ps + cfg_row).to(tl.float32)
                if HAS_TOP_P
                else tl.full((), 1.0, tl.float32)
            )
            min_p = (
                tl.load(min_ps + cfg_row).to(tl.float32)
                if HAS_MIN_P
                else tl.full((), 0.0, tl.float32)
            )
            min_p_t = tl.where(
                min_p > 0.0,
                row_max + tl.log(tl.where(min_p > 0.0, min_p, 1.0)),
                -float("inf"),
            )
            min_p_u = tl.where(
                min_p > 0.0,
                _f2u(tl.where(min_p_t == 0.0, 0.0, min_p_t)).to(tl.uint32).to(tl.int64),
                tl.full((), 0, tl.int64),
            )
            floor_t = row_max - 103.0
            floor_u = (
                _f2u(tl.where(floor_t == 0.0, 0.0, floor_t)).to(tl.uint32).to(tl.int64)
            )
            base_u = tl.maximum(min_p_u, floor_u)
            hi_u = (
                _f2u(tl.where(row_max == 0.0, 0.0, row_max)).to(tl.uint32).to(tl.int64)
            )
            tau_u = base_u
            max_tie = tl.full((), vocab_size, tl.int32)
            kept_mass = row_z

            if (eff_k < vocab_size) | (top_p < 1.0):
                p_lim = top_p * row_z
                lo = tl.maximum(base_u - 1, 0)
                hi = hi_u
                if top_p >= 1.0:
                    c_above = tl.full((), 0, tl.int32)
                    bins = tl.arange(0, 256)
                    for _iter in range(4):
                        if hi - lo > 1:
                            span = hi - lo
                            step = (span + 255) // 256
                            hist = tl.zeros((256,), dtype=tl.int32)
                            for s_idx in range(num_splits):
                                smax_u_i = (
                                    tl.load(split_max_u + row * num_splits + s_idx)
                                    .to(tl.uint32)
                                    .to(tl.int64)
                                )
                                if smax_u_i > lo:
                                    _offs_h, ok, _sc_h, uv = _load_scaled_u(
                                        logits,
                                        logits_row_stride,
                                        row,
                                        s_idx,
                                        inv_t,
                                        vocab_size,
                                        BLOCK_SIZE,
                                    )
                                    in_r = ok & (uv > lo) & (uv <= hi)
                                    b = tl.where(
                                        in_r, ((hi - uv) // step).to(tl.int32), 0
                                    )
                                    hist += tl.histogram(b, 256, mask=in_r)
                            cum = tl.cumsum(hist, axis=0)
                            hit = (c_above + cum) >= eff_k
                            k_hit = tl.min(tl.where(hit, bins, 256), axis=0)
                            if k_hit == 256:
                                hi = lo
                            else:
                                c_above = c_above + tl.sum(
                                    tl.where(bins < k_hit, hist, 0), axis=0
                                )
                                hi = hi - k_hit.to(tl.int64) * step
                                lo = tl.maximum(lo, hi - step)
                else:
                    probe_t = row_max - 12.0
                    probe_u = (
                        _f2u(tl.where(probe_t == 0.0, 0.0, probe_t))
                        .to(tl.uint32)
                        .to(tl.int64)
                    )
                    if (probe_u > lo) & (probe_u < hi):
                        c_pr = tl.full((), 0, tl.int32)
                        m_pr = tl.full((), 0.0, tl.float32)
                        for s_idx in range(num_splits):
                            smax_u_i = (
                                tl.load(split_max_u + row * num_splits + s_idx)
                                .to(tl.uint32)
                                .to(tl.int64)
                            )
                            if smax_u_i > probe_u:
                                offs_pr, ok, sc, uv = _load_scaled_u(
                                    logits,
                                    logits_row_stride,
                                    row,
                                    s_idx,
                                    inv_t,
                                    vocab_size,
                                    BLOCK_SIZE,
                                )
                                ap = ok & (uv > probe_u)
                                c_pr += tl.sum(ap.to(tl.int32), axis=0)
                                m_pr += tl.sum(
                                    tl.where(ap, tl.exp(sc - row_max), 0.0), axis=0
                                )
                        pr_th = (c_pr < eff_k) & (m_pr <= p_lim)
                        lo = tl.where(pr_th, lo, probe_u)
                        hi = tl.where(pr_th, probe_u, hi)
                    for _iter in range(16):
                        if hi - lo > 1:
                            span = hi - lo
                            p1 = lo + span // 4
                            p2 = lo + span // 2
                            p3 = lo + (span * 3) // 4
                            c1 = tl.full((), 0, tl.int32)
                            c2 = tl.full((), 0, tl.int32)
                            c3 = tl.full((), 0, tl.int32)
                            m1 = tl.full((), 0.0, tl.float32)
                            m2 = tl.full((), 0.0, tl.float32)
                            m3 = tl.full((), 0.0, tl.float32)
                            for s_idx in range(num_splits):
                                smax_u_i = (
                                    tl.load(split_max_u + row * num_splits + s_idx)
                                    .to(tl.uint32)
                                    .to(tl.int64)
                                )
                                if smax_u_i > p1:
                                    offs_p, ok, sc, uv = _load_scaled_u(
                                        logits,
                                        logits_row_stride,
                                        row,
                                        s_idx,
                                        inv_t,
                                        vocab_size,
                                        BLOCK_SIZE,
                                    )
                                    a1, a2, a3 = (
                                        ok & (uv > p1),
                                        ok & (uv > p2),
                                        ok & (uv > p3),
                                    )
                                    c1 += tl.sum(a1.to(tl.int32), axis=0)
                                    c2 += tl.sum(a2.to(tl.int32), axis=0)
                                    c3 += tl.sum(a3.to(tl.int32), axis=0)
                                    ev = tl.where(a1, tl.exp(sc - row_max), 0.0)
                                    m1 += tl.sum(ev, axis=0)
                                    m2 += tl.sum(tl.where(a2, ev, 0.0), axis=0)
                                    m3 += tl.sum(tl.where(a3, ev, 0.0), axis=0)
                            th1 = (c1 < eff_k) & (m1 <= p_lim)
                            th2 = (c2 < eff_k) & (m2 <= p_lim)
                            th3 = (c3 < eff_k) & (m3 <= p_lim)
                            lo = tl.where(th1, lo, p1)
                            lo = tl.where(th2, lo, p2)
                            lo = tl.where(th3, lo, p3)
                            hi = tl.where(th3, p3, hi)
                            hi = tl.where(th2, p2, hi)
                            hi = tl.where(th1, p1, hi)
                tau_u = tl.maximum(hi, base_u)
                c_s = tl.full((), 0, tl.int32)
                m_s = tl.full((), 0.0, tl.float32)
                e_t = tl.full((), 0, tl.int32)
                for s_idx in range(num_splits):
                    smax_u_i = (
                        tl.load(split_max_u + row * num_splits + s_idx)
                        .to(tl.uint32)
                        .to(tl.int64)
                    )
                    if smax_u_i >= tau_u:
                        offs_f, ok, sc, uv = _load_scaled_u(
                            logits,
                            logits_row_stride,
                            row,
                            s_idx,
                            inv_t,
                            vocab_size,
                            BLOCK_SIZE,
                        )
                        st, eq = ok & (uv > tau_u), ok & (uv == tau_u)
                        c_s += tl.sum(st.to(tl.int32), axis=0)
                        if APPLY_ENTROPY_GATE:
                            m_s += tl.sum(
                                tl.where(st, tl.exp(sc - row_max), 0.0), axis=0
                            )
                        elif top_p < 1.0:
                            m_s += tl.sum(
                                tl.where(st, tl.exp(sc - row_max), 0.0), axis=0
                            )
                        e_t += tl.sum(eq.to(tl.int32), axis=0)
                p_tie = tl.exp(_u2f(tau_u.to(tl.uint32)) - row_max)
                ratio = tl.minimum(
                    (p_lim - m_s) / tl.maximum(p_tie, 1e-38), float(vocab_size)
                )
                p_rem = tl.where(
                    top_p >= 1.0,
                    vocab_size,
                    tl.floor(tl.maximum(ratio, 0.0)).to(tl.int32) + 1,
                )
                rem = tl.minimum(eff_k - c_s, p_rem)
                kept_ties = tl.maximum(tl.minimum(rem, e_t), 0)
                kept_mass = m_s + kept_ties.to(tl.float32) * p_tie
                if rem <= 0:
                    max_tie = tl.full((), -1, tl.int32)
                elif rem < e_t:
                    seen = tl.full((), 0, tl.int32)
                    found = tl.full((), vocab_size, tl.int32)
                    for s_idx in range(num_splits):
                        smax_u_i = (
                            tl.load(split_max_u + row * num_splits + s_idx)
                            .to(tl.uint32)
                            .to(tl.int64)
                        )
                        if (smax_u_i >= tau_u) & (seen < rem):
                            offs_t, ok, sc_t, uv = _load_scaled_u(
                                logits,
                                logits_row_stride,
                                row,
                                s_idx,
                                inv_t,
                                vocab_size,
                                BLOCK_SIZE,
                            )
                            eq = ok & (uv == tau_u)
                            cnt = tl.sum(eq.to(tl.int32), axis=0)
                            if seen + cnt >= rem:
                                cs = tl.cumsum(eq.to(tl.int32), axis=0)
                                found = tl.min(
                                    tl.where(
                                        eq & (cs == (rem - seen)),
                                        offs_t.to(tl.int32),
                                        vocab_size,
                                    ),
                                    axis=0,
                                )
                            seen += cnt
                    max_tie = found
            elif APPLY_ENTROPY_GATE:
                if min_p > 0.0:
                    m_mp = tl.full((), 0.0, tl.float32)
                    for s_idx in range(num_splits):
                        smax_u_i = (
                            tl.load(split_max_u + row * num_splits + s_idx)
                            .to(tl.uint32)
                            .to(tl.int64)
                        )
                        if smax_u_i >= base_u:
                            offs_mp, ok, sc, uv = _load_scaled_u(
                                logits,
                                logits_row_stride,
                                row,
                                s_idx,
                                inv_t,
                                vocab_size,
                                BLOCK_SIZE,
                            )
                            m_mp += tl.sum(
                                tl.where(
                                    ok & (uv >= base_u), tl.exp(sc - row_max), 0.0
                                ),
                                axis=0,
                            )
                    kept_mass = m_mp

            keep_row = tl.full((), True, tl.int1)
            if APPLY_ENTROPY_GATE:
                keep_row = (kept_mass > 0.0) & (
                    (1.0 / tl.where(kept_mass > 0.0, kept_mass, 1.0)) <= max_probability
                )
            tl.store(out_tau_u + row, tau_u.to(tl.uint32).to(tl.int32))
            tl.store(out_max_tie + row, max_tie)
            tl.store(out_row_max + row, row_max)
            tl.store(out_active + row, keep_row)
        else:
            tl.store(out_active + row, False)
    else:
        tl.store(out_active + row, False)


@triton.jit
def _watermark_pivot_select_kernel(
    logits,
    logits_row_stride,
    context_hashes,
    active,
    wm_any,
    temperatures,
    split_max_u,
    tau_u_ptr,
    max_tie_ptr,
    row_max_ptr,
    keys,
    keys_b,
    mixing_thresholds,
    partial_scores,
    partial_token_ids,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DUAL_KEY: tl.constexpr,
    ROWS_PER_CONFIG: tl.constexpr,
    HAS_WM_ANY: tl.constexpr,
    FORCE_LOGITS: tl.constexpr = True,
):
    if HAS_WM_ANY:
        if tl.load(wm_any) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    out_off = row * num_splits + split
    if tl.load(active + row) != 0:
        tau_u = tl.load(tau_u_ptr + row).to(tl.uint32).to(tl.int64)
        if not FORCE_LOGITS:
            smax_u_i = tl.load(split_max_u + out_off).to(tl.uint32).to(tl.int64)
            if smax_u_i < tau_u:
                tl.store(partial_scores + out_off, -float("inf"))
                tl.store(partial_token_ids + out_off, 0)
                return
        cfg_row = row // ROWS_PER_CONFIG
        temp = tl.load(temperatures + cfg_row).to(tl.float32)
        inv_t = tl.where(temp > 0.0, 1.0 / temp, 1.0)
        offs, valid, sc, uv = _load_scaled_u(
            logits, logits_row_stride, row, split, inv_t, vocab_size, BLOCK_SIZE
        )
        in_bounds = offs < vocab_size
        max_tie = tl.load(max_tie_ptr + row).to(tl.int32)
        row_max = tl.load(row_max_ptr + row).to(tl.float32)
        is_cand = (
            valid
            & (tl.exp(sc - row_max) > 0.0)
            & ((uv > tau_u) | ((uv == tau_u) & (offs.to(tl.int32) <= max_tie)))
        )
        key = tl.load(keys + cfg_row).to(tl.uint64)
        key_b = tl.load(keys_b + cfg_row).to(tl.uint64) if DUAL_KEY else key
        mix_t = (
            tl.load(mixing_thresholds + cfg_row).to(tl.uint64)
            if DUAL_KEY
            else tl.full((), 0, tl.uint64)
        )
        ctx_hash = tl.load(context_hashes + row).to(tl.uint32)
        pref = _watermark_key_prefix(key, key_b, mix_t, ctx_hash, DUAL_KEY)
        hashed = fmix32(murmur3_mix(pref, offs.to(tl.uint32)) ^ 16)
        scores = tl.where(
            is_cand, sc - tl.log(-_log_uniform_from_hash(hashed)), -float("inf")
        )
        local_score = tl.max(scores, axis=0)
        local_tok = tl.min(
            tl.where(scores == local_score, offs.to(tl.uint32), 0xFFFFFFFF), axis=0
        )
        tl.store(partial_scores + out_off, local_score)
        tl.store(partial_token_ids + out_off, local_tok.to(tl.int32))
        if FORCE_LOGITS:
            tl.store(
                logits + row * logits_row_stride + offs, -float("inf"), mask=in_bounds
            )
    else:
        tl.store(partial_scores + out_off, -float("inf"))
        tl.store(partial_token_ids + out_off, 0)


@triton.jit
def _record_watermark_contexts_kernel(
    watermarked_context_hashes,
    num_watermarked_contexts,
    req_pool_indices,
    context_hashes,
    selected,
    max_contexts_per_req: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(selected + row) != 0:
        pool_index = tl.load(req_pool_indices + row).to(tl.int64)
        count = tl.load(num_watermarked_contexts + pool_index)
        if count < max_contexts_per_req:
            tl.store(
                watermarked_context_hashes + pool_index * max_contexts_per_req + count,
                tl.load(context_hashes + row).to(tl.int32),
            )
            tl.store(num_watermarked_contexts + pool_index, count + 1)


@triton.jit
def _watermark_force_unsorted_partial_kernel(
    logits,
    logits_row_stride,
    context_hashes,
    eligible,
    temperatures,
    keys,
    keys_b,
    mixing_thresholds,
    partial_scores,
    partial_token_ids,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DUAL_KEY: tl.constexpr,
    ROWS_PER_CONFIG: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    output_offset = row * num_splits + split
    row_eligible = tl.load(eligible + row)
    if row_eligible:
        config_row = row // ROWS_PER_CONFIG
        token_ids = split * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        in_bounds = token_ids < vocab_size
        raw_logits = tl.load(
            logits + row * logits_row_stride + token_ids,
            mask=in_bounds,
            other=-float("inf"),
        ).to(tl.float32)
        temp = tl.load(temperatures + config_row).to(tl.float32)
        inv_t = tl.where(temp > 0.0, 1.0 / temp, 1.0)
        scaled = raw_logits * inv_t
        is_candidate = in_bounds & (scaled > -float("inf")) & (scaled == scaled)

        key = tl.load(keys + config_row).to(tl.uint64)
        key_b = tl.load(keys_b + config_row).to(tl.uint64) if DUAL_KEY else key
        mix_t = (
            tl.load(mixing_thresholds + config_row).to(tl.uint64)
            if DUAL_KEY
            else tl.full((), 0, tl.uint64)
        )
        context_hash = tl.load(context_hashes + row).to(tl.uint32)
        prefix_state = _watermark_key_prefix(key, key_b, mix_t, context_hash, DUAL_KEY)
        hashed = fmix32(murmur3_mix(prefix_state, token_ids.to(tl.uint32)) ^ 16)
        scores = tl.where(
            is_candidate,
            scaled - tl.log(-_log_uniform_from_hash(hashed)),
            -float("inf"),
        )
        local_score = tl.max(scores, axis=0)
        local_token = tl.min(
            tl.where(scores == local_score, token_ids.to(tl.uint32), 0xFFFFFFFF),
            axis=0,
        )
        tl.store(partial_scores + output_offset, local_score)
        tl.store(partial_token_ids + output_offset, local_token.to(tl.int32))
        tl.store(
            logits + row * logits_row_stride + token_ids,
            -float("inf"),
            mask=in_bounds,
        )
    else:
        tl.store(partial_scores + output_offset, -float("inf"))
        tl.store(partial_token_ids + output_offset, 0)


@triton.jit
def _watermark_finalize_and_write_kernel(
    logits,
    logits_row_stride,
    eligible,
    wm_any,
    partial_scores,
    partial_token_ids,
    output_token_ids,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_WM_ANY: tl.constexpr = False,
):
    if HAS_WM_ANY:
        if tl.load(wm_any) == 0:
            return
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_splits
    scores = tl.load(
        partial_scores + row * num_splits + offsets,
        mask=mask,
        other=-float("inf"),
    )
    max_score = tl.max(scores, axis=0)
    token_ids = tl.load(
        partial_token_ids + row * num_splits + offsets, mask=mask, other=-1
    )
    token_id = tl.min(
        tl.where(mask & (scores == max_score), token_ids, 0x7FFFFFFF), axis=0
    )
    row_eligible = tl.load(eligible + row)
    valid_write = row_eligible & (max_score > -float("inf"))
    safe_tok = tl.where(valid_write, token_id, 0)
    tl.store(logits + row * logits_row_stride + safe_tok, 0.0, mask=valid_write)
    tl.store(output_token_ids + row, tl.where(valid_write, token_id, -1))


@triton.jit
def _stage_draft_watermark_kernel(
    token_history,
    lengths,
    write_positions,
    num_watermarked_contexts,
    req_pool_indices,
    context_windows,
    watermark_enabled,
    top_ks,
    keys,
    keys_b,
    mixing_thresholds,
    out_hist,
    out_len,
    out_win,
    out_key,
    out_key_b,
    out_mix,
    out_active,
    context_window: tl.constexpr,
    max_contexts_per_req: tl.constexpr,
    DUAL_KEY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pool_index = tl.load(req_pool_indices + row).to(tl.int64)
    length = tl.load(lengths + pool_index)
    write_position = tl.load(write_positions + pool_index)
    req_win = tl.load(context_windows + row)
    base_len = tl.minimum(length, req_win)
    start = tl.where(length == context_window, write_position, 0)
    source_start = length - base_len
    count = tl.load(num_watermarked_contexts + pool_index)
    active = (
        tl.load(watermark_enabled + row)
        & (tl.load(top_ks + row) > 1)
        & (base_len > 0)
        & (count < max_contexts_per_req)
    )
    for c in range(context_window):
        ring_idx = (start + source_start + c) % context_window
        tok = tl.load(token_history + pool_index * context_window + ring_idx)
        tl.store(out_hist + row * context_window + c, tok, mask=(c < base_len))
    tl.store(out_len + row, base_len)
    tl.store(out_win + row, req_win)
    tl.store(out_key + row, tl.load(keys + row))
    if DUAL_KEY:
        tl.store(out_key_b + row, tl.load(keys_b + row))
        tl.store(out_mix + row, tl.load(mixing_thresholds + row))
    tl.store(out_active + row, active.to(tl.uint8))


@triton.jit
def _compute_draft_watermark_prefix_kernel(
    hist,
    base_len_ptr,
    win_ptr,
    key_ptr,
    key_b_ptr,
    mix_ptr,
    active_ptr,
    drafted_ptr,
    drafted_stride,
    out_prefix,
    STEP: tl.constexpr,
    context_window: tl.constexpr,
    DUAL_KEY: tl.constexpr,
    HAS_DRAFTED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(active_ptr + row) != 0:
        base_len = tl.load(base_len_ptr + row)
        req_win = tl.load(win_ptr + row)
        total_len = base_len + STEP
        ctx_len = tl.minimum(total_len, req_win)
        skip = total_len - ctx_len
        state = tl.full((), 0, tl.uint32)
        for c in range(context_window):
            valid = (c < base_len) & (c >= skip)
            tok = tl.load(hist + row * context_window + c).to(tl.uint32)
            mixed = murmur3_mix(state, tok).to(tl.uint32)
            state = tl.where(valid, mixed, state).to(tl.uint32)
        if HAS_DRAFTED:
            for c in range(STEP):
                valid = (base_len + c) >= skip
                tok = tl.load(drafted_ptr + row * drafted_stride + c).to(tl.uint32)
                mixed = murmur3_mix(state, tok).to(tl.uint32)
                state = tl.where(valid, mixed, state).to(tl.uint32)
        ctx_hash = fmix32(state ^ (ctx_len * 4).to(tl.uint32)).to(tl.uint32)
        key = tl.load(key_ptr + row).to(tl.uint64)
        if DUAL_KEY:
            key_b = tl.load(key_b_ptr + row).to(tl.uint64)
            ms = tl.full((), 0, tl.uint32)
            ms = murmur3_mix(ms, (key & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
            ms = murmur3_mix(ms, ((key >> 32) & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
            ms = murmur3_mix(ms, (key_b & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
            ms = murmur3_mix(ms, ((key_b >> 32) & 0xFFFFFFFF).to(tl.uint32)).to(
                tl.uint32
            )
            ms = murmur3_mix(ms, ctx_hash).to(tl.uint32)
            use_a = fmix32(ms ^ 20).to(tl.uint64) < tl.load(mix_ptr + row).to(tl.uint64)
            key = tl.where(use_a, key, key_b)
        pref = tl.full((), 0, tl.uint32)
        pref = murmur3_mix(pref, (key & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
        pref = murmur3_mix(pref, ((key >> 32) & 0xFFFFFFFF).to(tl.uint32)).to(tl.uint32)
        pref = murmur3_mix(pref, ctx_hash).to(tl.uint32)
        tl.store(out_prefix + row, pref.to(tl.int32))
    else:
        tl.store(out_prefix + row, 0)


def prepare_watermark_contexts_triton(
    token_ids: torch.Tensor,
    lengths: torch.Tensor,
    write_positions: torch.Tensor,
    watermarked_context_hashes: torch.Tensor,
    num_watermarked_contexts: torch.Tensor,
    req_pool_indices: torch.Tensor,
    context_windows: torch.Tensor,
    watermark_enabled: torch.Tensor,
    top_ks: torch.Tensor,
    output_context_hashes: torch.Tensor,
    output_eligible: torch.Tensor,
    *,
    record_context: bool = True,
) -> None:
    batch_size = req_pool_indices.shape[0]
    if batch_size == 0:
        return
    context_window = token_ids.shape[1]
    max_contexts_per_req = watermarked_context_hashes.shape[1]
    _prepare_watermark_contexts_kernel[(batch_size,)](
        token_ids,
        lengths,
        write_positions,
        watermarked_context_hashes,
        num_watermarked_contexts,
        req_pool_indices,
        context_windows,
        watermark_enabled,
        top_ks,
        output_context_hashes,
        output_eligible,
        context_window=context_window,
        max_contexts_per_req=max_contexts_per_req,
        HISTORY_BLOCK_SIZE=_HISTORY_BLOCK_SIZE,
        RECORD_CONTEXT=record_context,
        num_warps=8,
    )


def append_watermark_tokens_triton(
    token_history: torch.Tensor,
    lengths: torch.Tensor,
    write_positions: torch.Tensor,
    req_pool_indices: torch.Tensor,
    next_token_ids: torch.Tensor,
) -> None:
    batch_size = req_pool_indices.shape[0]
    if batch_size == 0:
        return
    _append_watermark_tokens_kernel[(batch_size,)](
        token_history,
        lengths,
        write_positions,
        req_pool_indices,
        next_token_ids,
        context_window=token_history.shape[1],
        num_warps=1,
    )


def prepare_speculative_watermark_contexts_triton(
    token_history: torch.Tensor,
    lengths: torch.Tensor,
    write_positions: torch.Tensor,
    watermarked_context_hashes: torch.Tensor,
    num_watermarked_contexts: torch.Tensor,
    req_pool_indices: torch.Tensor,
    draft_tokens: torch.Tensor,
    custom_mask: torch.Tensor,
    positions: torch.Tensor,
    context_windows: torch.Tensor,
    watermark_enabled: torch.Tensor,
    top_ks: torch.Tensor,
    output_context_hashes: torch.Tensor,
    output_context_lengths: torch.Tensor,
    output_eligible: torch.Tensor,
    draft_token_num: int,
    full_mask: bool,
) -> None:
    batch_size = req_pool_indices.shape[0]
    num_rows = batch_size * draft_token_num
    if num_rows == 0:
        return
    _speculative_context_hash_kernel[(num_rows,)](
        token_history,
        lengths,
        write_positions,
        req_pool_indices,
        draft_tokens,
        custom_mask,
        positions,
        context_windows,
        output_context_hashes,
        output_context_lengths,
        context_window=token_history.shape[1],
        draft_token_num=draft_token_num,
        FULL_MASK=full_mask,
        num_warps=1,
    )
    _speculative_context_eligible_kernel[(num_rows,)](
        watermarked_context_hashes,
        num_watermarked_contexts,
        req_pool_indices,
        output_context_hashes,
        output_context_lengths,
        watermark_enabled,
        top_ks,
        output_eligible,
        draft_token_num=draft_token_num,
        max_contexts_per_req=watermarked_context_hashes.shape[1],
        HISTORY_BLOCK_SIZE=_HISTORY_BLOCK_SIZE,
        num_warps=8,
    )


def record_speculative_watermark_contexts_triton(
    watermarked_context_hashes: torch.Tensor,
    num_watermarked_contexts: torch.Tensor,
    req_pool_indices: torch.Tensor,
    context_hashes: torch.Tensor,
    selected: torch.Tensor,
    accept_indices: torch.Tensor,
    accept_lens: torch.Tensor,
) -> None:
    batch_size = req_pool_indices.shape[0]
    if batch_size == 0:
        return
    _record_speculative_contexts_kernel[(batch_size,)](
        watermarked_context_hashes,
        num_watermarked_contexts,
        req_pool_indices,
        context_hashes,
        selected,
        accept_indices,
        accept_lens,
        max_contexts_per_req=watermarked_context_hashes.shape[1],
        max_accept_tokens=accept_indices.shape[1],
        num_warps=1,
    )


def append_speculative_watermark_tokens_triton(
    token_history: torch.Tensor,
    lengths: torch.Tensor,
    write_positions: torch.Tensor,
    req_pool_indices: torch.Tensor,
    accept_tokens: torch.Tensor,
    accept_lens: torch.Tensor,
) -> None:
    batch_size = req_pool_indices.shape[0]
    if batch_size == 0:
        return
    _append_speculative_watermark_tokens_kernel[(batch_size,)](
        token_history,
        lengths,
        write_positions,
        req_pool_indices,
        accept_tokens,
        accept_lens,
        context_window=token_history.shape[1],
        max_accept_tokens=accept_tokens.shape[1],
        num_warps=1,
    )


def _topk_probabilities(
    probabilities: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    topk_probabilities, topk_token_ids = torch.topk(
        probabilities, top_k, dim=-1, largest=True, sorted=True
    )
    _canonicalize_topk_kernel[(probabilities.shape[0],)](
        probabilities,
        topk_probabilities,
        topk_token_ids,
        vocab_size=probabilities.shape[1],
        top_k=top_k,
        BLOCK_K=triton.next_power_of_2(top_k),
        SCAN_BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=8,
    )
    return topk_probabilities, topk_token_ids


def force_speculative_watermark_tokens_triton(
    logits: torch.Tensor,
    context_hashes: torch.Tensor,
    eligible: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    keys: torch.Tensor,
    keys_b: torch.Tensor | None,
    mixing_thresholds: torch.Tensor | None,
    draft_token_num: int,
    max_top_k: int,
    output_token_ids: torch.Tensor,
    max_probability: float = 1.0,
) -> torch.Tensor:
    batch_size = temperatures.shape[0]
    num_rows, vocab_size = logits.shape
    if num_rows != batch_size * draft_token_num:
        raise ValueError("speculative watermark rows do not match the batch layout")
    if not can_use_finite_topk_watermark(max_top_k, vocab_size):
        raise ValueError("speculative watermark fast path requires finite top-k")
    if (keys_b is None) != (mixing_thresholds is None):
        raise ValueError(
            "dual-key watermark selection requires both key B and mixing thresholds"
        )
    dual_key = keys_b is not None
    keys_b = keys if keys_b is None else keys_b
    mixing_thresholds = (
        context_hashes[:batch_size] if mixing_thresholds is None else mixing_thresholds
    )
    output_token_ids = output_token_ids[:num_rows]
    if num_rows == 0:
        return output_token_ids
    probabilities = torch.softmax(
        logits.view(batch_size, draft_token_num, vocab_size)
        / temperatures.view(batch_size, 1, 1),
        dim=-1,
    ).view(num_rows, vocab_size)
    topk_probabilities, topk_token_ids = _topk_probabilities(probabilities, max_top_k)
    _watermark_force_topk_kernel[(num_rows,)](
        logits,
        topk_probabilities,
        topk_token_ids,
        context_hashes,
        eligible,
        top_ks,
        top_ps,
        min_ps,
        keys,
        keys_b,
        mixing_thresholds,
        max_probability,
        output_token_ids,
        vocab_size=vocab_size,
        candidate_count=max_top_k,
        BLOCK_K=triton.next_power_of_2(max_top_k),
        CLEAR_BLOCK_SIZE=_CLEAR_BLOCK_SIZE,
        DUAL_KEY=dual_key,
        APPLY_ENTROPY_GATE=max_probability < 1.0,
        ROWS_PER_CONFIG=draft_token_num,
        num_warps=8,
    )
    return output_token_ids


def force_watermark_tokens_with_state_triton(
    logits: torch.Tensor,
    token_history: torch.Tensor,
    lengths: torch.Tensor,
    write_positions: torch.Tensor,
    watermarked_context_hashes: torch.Tensor,
    num_watermarked_contexts: torch.Tensor,
    req_pool_indices: torch.Tensor,
    context_windows: torch.Tensor,
    watermark_enabled: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    keys: torch.Tensor,
    keys_b: torch.Tensor | None,
    mixing_thresholds: torch.Tensor | None,
    output_context_hashes: torch.Tensor,
    output_eligible: torch.Tensor,
    output_token_ids: torch.Tensor,
    max_top_k: int,
    max_probability: float = 1.0,
) -> None:
    batch_size, vocab_size = logits.shape
    if batch_size == 0:
        return
    if not can_use_finite_topk_watermark(max_top_k, vocab_size):
        raise ValueError("finite top-k watermark forcing requires 1 < top_k < vocab")
    if (keys_b is None) != (mixing_thresholds is None):
        raise ValueError(
            "dual-key watermark selection requires both key B and mixing thresholds"
        )
    dual_key = keys_b is not None
    keys_b = keys if keys_b is None else keys_b
    mixing_thresholds = (
        output_context_hashes if mixing_thresholds is None else mixing_thresholds
    )
    probabilities = torch.softmax(logits / temperatures, dim=-1)
    topk_probabilities, topk_token_ids = _topk_probabilities(probabilities, max_top_k)
    _watermark_force_topk_with_state_kernel[(batch_size,)](
        logits,
        topk_probabilities,
        topk_token_ids,
        token_history,
        lengths,
        write_positions,
        watermarked_context_hashes,
        num_watermarked_contexts,
        req_pool_indices,
        context_windows,
        watermark_enabled,
        top_ks,
        top_ps,
        min_ps,
        keys,
        keys_b,
        mixing_thresholds,
        max_probability,
        output_context_hashes,
        output_eligible,
        output_token_ids,
        context_window=token_history.shape[1],
        max_contexts_per_req=watermarked_context_hashes.shape[1],
        vocab_size=vocab_size,
        candidate_count=max_top_k,
        BLOCK_K=triton.next_power_of_2(max_top_k),
        HISTORY_BLOCK_SIZE=_HISTORY_BLOCK_SIZE,
        CLEAR_BLOCK_SIZE=_CLEAR_BLOCK_SIZE,
        DUAL_KEY=dual_key,
        APPLY_ENTROPY_GATE=max_probability < 1.0,
        num_warps=8,
    )


def stage_draft_watermark_triton(
    token_history: torch.Tensor,
    lengths: torch.Tensor,
    write_positions: torch.Tensor,
    num_watermarked_contexts: torch.Tensor,
    req_pool_indices: torch.Tensor,
    context_windows: torch.Tensor,
    watermark_enabled: torch.Tensor,
    top_ks: torch.Tensor,
    keys: torch.Tensor,
    keys_b: torch.Tensor | None,
    mixing_thresholds: torch.Tensor | None,
    out_hist: torch.Tensor,
    out_len: torch.Tensor,
    out_win: torch.Tensor,
    out_key: torch.Tensor,
    out_key_b: torch.Tensor,
    out_mix: torch.Tensor,
    out_active: torch.Tensor,
    max_contexts_per_req: int,
) -> None:
    batch_size = req_pool_indices.shape[0]
    if batch_size == 0:
        return
    dual_key = keys_b is not None
    keys_b = keys if keys_b is None else keys_b
    mixing_thresholds = keys if mixing_thresholds is None else mixing_thresholds
    _stage_draft_watermark_kernel[(batch_size,)](
        token_history,
        lengths,
        write_positions,
        num_watermarked_contexts,
        req_pool_indices,
        context_windows,
        watermark_enabled,
        top_ks,
        keys,
        keys_b,
        mixing_thresholds,
        out_hist,
        out_len,
        out_win,
        out_key,
        out_key_b,
        out_mix,
        out_active,
        context_window=token_history.shape[1],
        max_contexts_per_req=max_contexts_per_req,
        DUAL_KEY=dual_key,
        num_warps=1,
    )


def compute_draft_watermark_prefix_triton(
    wm_buffers,
    drafted_tokens: torch.Tensor | None,
    step: int,
    out_prefix: torch.Tensor,
    bs: int | None = None,
) -> None:
    if bs is None:
        bs = out_prefix.shape[0]
    if bs == 0:
        return
    if step > 0 and drafted_tokens is None:
        raise ValueError("drafted_tokens is required when step > 0")
    has_drafted = step > 0
    _compute_draft_watermark_prefix_kernel[(bs,)](
        wm_buffers.hist,
        wm_buffers.base_len,
        wm_buffers.win,
        wm_buffers.key,
        wm_buffers.key_b,
        wm_buffers.mix,
        wm_buffers.active,
        drafted_tokens if has_drafted else out_prefix,
        drafted_tokens.stride(0) if has_drafted else 0,
        out_prefix,
        STEP=step,
        context_window=wm_buffers.hist.shape[1],
        DUAL_KEY=bool(wm_buffers.dual_key),
        HAS_DRAFTED=has_drafted,
        num_warps=1,
    )


def record_watermark_contexts_triton(
    watermarked_context_hashes: torch.Tensor,
    num_watermarked_contexts: torch.Tensor,
    req_pool_indices: torch.Tensor,
    context_hashes: torch.Tensor,
    selected: torch.Tensor,
) -> None:
    batch_size = req_pool_indices.shape[0]
    if batch_size == 0:
        return
    _record_watermark_contexts_kernel[(batch_size,)](
        watermarked_context_hashes,
        num_watermarked_contexts,
        req_pool_indices,
        context_hashes,
        selected,
        max_contexts_per_req=watermarked_context_hashes.shape[1],
        num_warps=1,
    )


def force_watermark_tokens_pivot_triton(
    logits: torch.Tensor,
    context_hashes: torch.Tensor,
    eligible: torch.Tensor,
    temperatures: torch.Tensor,
    keys: torch.Tensor,
    keys_b: torch.Tensor | None = None,
    mixing_thresholds: torch.Tensor | None = None,
    *,
    top_ks: torch.Tensor | None = None,
    top_ps: torch.Tensor | None = None,
    min_ps: torch.Tensor | None = None,
    max_probability: float = 1.0,
    rows_per_config: int = 1,
    partial_scores: torch.Tensor | None = None,
    partial_token_ids: torch.Tensor | None = None,
    output_token_ids: torch.Tensor | None = None,
    split_max: torch.Tensor | None = None,
    split_max_u: torch.Tensor | None = None,
    split_sum_exp: torch.Tensor | None = None,
    tau_u_buf: torch.Tensor | None = None,
    max_tie_buf: torch.Tensor | None = None,
    row_max_buf: torch.Tensor | None = None,
    active_out: torch.Tensor | None = None,
    wm_any: torch.Tensor | None = None,
) -> torch.Tensor:
    assert logits.stride(1) == 1, "watermark logits must be contiguous along vocab"
    if (keys_b is None) != (mixing_thresholds is None):
        raise ValueError(
            "dual-key watermark selection requires both key B and mixing thresholds"
        )
    dual_key = keys_b is not None
    keys_b = keys if keys_b is None else keys_b
    mixing_thresholds = (
        context_hashes[: keys.shape[0]]
        if mixing_thresholds is None
        else mixing_thresholds
    )
    num_rows, vocab_size = logits.shape
    if num_rows != keys.shape[0] * rows_per_config:
        raise ValueError("watermark rows do not match the batch layout")
    device = logits.device
    if output_token_ids is None:
        output_token_ids = torch.empty(num_rows, dtype=torch.int32, device=device)
    else:
        output_token_ids = output_token_ids[:num_rows]
    if num_rows == 0:
        return output_token_ids

    num_splits = watermark_selector_num_splits(vocab_size)
    partial_size = num_rows * num_splits
    partial_scores = (
        torch.empty(partial_size, dtype=torch.float32, device=device)
        if partial_scores is None
        else partial_scores[:partial_size]
    )
    partial_token_ids = (
        torch.empty(partial_size, dtype=torch.int32, device=device)
        if partial_token_ids is None
        else partial_token_ids[:partial_size]
    )
    split_max = (
        torch.empty(partial_size, dtype=torch.float32, device=device)
        if split_max is None
        else split_max[:partial_size]
    )
    split_max_u = (
        torch.empty(partial_size, dtype=torch.int32, device=device)
        if split_max_u is None
        else split_max_u[:partial_size]
    )
    split_sum_exp = (
        torch.empty(partial_size, dtype=torch.float32, device=device)
        if split_sum_exp is None
        else split_sum_exp[:partial_size]
    )
    tau_u_buf = (
        torch.empty(num_rows, dtype=torch.int32, device=device)
        if tau_u_buf is None
        else tau_u_buf[:num_rows]
    )
    max_tie_buf = (
        torch.empty(num_rows, dtype=torch.int32, device=device)
        if max_tie_buf is None
        else max_tie_buf[:num_rows]
    )
    row_max_buf = (
        torch.empty(num_rows, dtype=torch.float32, device=device)
        if row_max_buf is None
        else row_max_buf[:num_rows]
    )
    active = (
        torch.empty(num_rows, dtype=torch.bool, device=device)
        if active_out is None
        else active_out[:num_rows]
    )
    flat_temps = temperatures.reshape(-1)
    has_wm_any = wm_any is not None
    wm_any_ptr = wm_any if has_wm_any else eligible
    row_stride = logits.stride(0)
    _watermark_pivot_stats_kernel[(num_rows, num_splits)](
        logits,
        row_stride,
        eligible,
        wm_any_ptr,
        flat_temps,
        split_max,
        split_max_u,
        split_sum_exp,
        vocab_size=vocab_size,
        num_splits=num_splits,
        BLOCK_SIZE=_BLOCK_SIZE,
        ROWS_PER_CONFIG=rows_per_config,
        HAS_WM_ANY=has_wm_any,
        num_warps=8,
    )
    _watermark_pivot_search_kernel[(num_rows,)](
        logits,
        row_stride,
        eligible,
        wm_any_ptr,
        flat_temps,
        top_ks if top_ks is not None else flat_temps,
        top_ps if top_ps is not None else flat_temps,
        min_ps if min_ps is not None else flat_temps,
        split_max,
        split_max_u,
        split_sum_exp,
        max_probability,
        tau_u_buf,
        max_tie_buf,
        row_max_buf,
        active,
        vocab_size=vocab_size,
        num_splits=num_splits,
        NUM_SPLITS_POW2=triton.next_power_of_2(num_splits),
        BLOCK_SIZE=_BLOCK_SIZE,
        ROWS_PER_CONFIG=rows_per_config,
        HAS_TOP_K=top_ks is not None,
        HAS_TOP_P=top_ps is not None,
        HAS_MIN_P=min_ps is not None,
        APPLY_ENTROPY_GATE=max_probability < 1.0,
        HAS_WM_ANY=has_wm_any,
        num_warps=8,
    )
    _watermark_pivot_select_kernel[(num_rows, num_splits)](
        logits,
        row_stride,
        context_hashes,
        active,
        wm_any_ptr,
        flat_temps,
        split_max_u,
        tau_u_buf,
        max_tie_buf,
        row_max_buf,
        keys,
        keys_b,
        mixing_thresholds,
        partial_scores,
        partial_token_ids,
        vocab_size=vocab_size,
        num_splits=num_splits,
        BLOCK_SIZE=_BLOCK_SIZE,
        DUAL_KEY=dual_key,
        ROWS_PER_CONFIG=rows_per_config,
        HAS_WM_ANY=has_wm_any,
        num_warps=8,
    )
    _watermark_finalize_and_write_kernel[(num_rows,)](
        logits,
        row_stride,
        active,
        wm_any_ptr,
        partial_scores,
        partial_token_ids,
        output_token_ids,
        vocab_size=vocab_size,
        num_splits=num_splits,
        BLOCK_SIZE=triton.next_power_of_2(num_splits),
        HAS_WM_ANY=has_wm_any,
        num_warps=1,
    )
    return output_token_ids


def force_watermark_tokens_unsorted_triton(
    logits: torch.Tensor,
    context_hashes: torch.Tensor,
    eligible: torch.Tensor,
    temperatures: torch.Tensor,
    keys: torch.Tensor,
    keys_b: torch.Tensor | None = None,
    mixing_thresholds: torch.Tensor | None = None,
    *,
    rows_per_config: int = 1,
    partial_scores: torch.Tensor | None = None,
    partial_token_ids: torch.Tensor | None = None,
    output_token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    if (keys_b is None) != (mixing_thresholds is None):
        raise ValueError(
            "dual-key watermark selection requires both key B and mixing thresholds"
        )
    dual_key = keys_b is not None
    keys_b = keys if keys_b is None else keys_b
    mixing_thresholds = (
        context_hashes[: keys.shape[0]]
        if mixing_thresholds is None
        else mixing_thresholds
    )
    num_rows, vocab_size = logits.shape
    if num_rows != keys.shape[0] * rows_per_config:
        raise ValueError("watermark rows do not match the batch layout")
    if output_token_ids is None:
        output_token_ids = torch.empty(
            num_rows, dtype=torch.int32, device=logits.device
        )
    elif output_token_ids.numel() < num_rows:
        raise ValueError("output token buffer is smaller than the watermark batch")
    else:
        output_token_ids = output_token_ids[:num_rows]
    if num_rows == 0:
        return output_token_ids

    num_splits = watermark_selector_num_splits(vocab_size)
    partial_size = num_rows * num_splits
    if partial_scores is None:
        partial_scores = torch.empty(
            partial_size, dtype=torch.float32, device=logits.device
        )
    elif partial_scores.numel() < partial_size:
        raise ValueError("partial score buffer is smaller than the watermark grid")
    else:
        partial_scores = partial_scores[:partial_size]
    if partial_token_ids is None:
        partial_token_ids = torch.empty(
            partial_size, dtype=torch.int32, device=logits.device
        )
    elif partial_token_ids.numel() < partial_size:
        raise ValueError("partial token buffer is smaller than the watermark grid")
    else:
        partial_token_ids = partial_token_ids[:partial_size]

    assert logits.stride(1) == 1, "watermark logits must be contiguous along vocab"
    flat_temperatures = temperatures.reshape(-1)
    row_stride = logits.stride(0)
    _watermark_force_unsorted_partial_kernel[(num_rows, num_splits)](
        logits,
        row_stride,
        context_hashes,
        eligible,
        flat_temperatures,
        keys,
        keys_b,
        mixing_thresholds,
        partial_scores,
        partial_token_ids,
        vocab_size=vocab_size,
        num_splits=num_splits,
        BLOCK_SIZE=_BLOCK_SIZE,
        DUAL_KEY=dual_key,
        ROWS_PER_CONFIG=rows_per_config,
        num_warps=8,
    )
    _watermark_finalize_and_write_kernel[(num_rows,)](
        logits,
        row_stride,
        eligible,
        eligible,
        partial_scores,
        partial_token_ids,
        output_token_ids,
        vocab_size=vocab_size,
        num_splits=num_splits,
        BLOCK_SIZE=triton.next_power_of_2(num_splits),
        HAS_WM_ANY=False,
        num_warps=1,
    )
    return output_token_ids


def force_watermark_tokens_triton(
    logits: torch.Tensor,
    context_hashes: torch.Tensor,
    eligible: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    keys: torch.Tensor,
    keys_b: torch.Tensor | None = None,
    mixing_thresholds: torch.Tensor | None = None,
    *,
    max_top_k: int | None = None,
    partial_scores: torch.Tensor | None = None,
    partial_token_ids: torch.Tensor | None = None,
    output_token_ids: torch.Tensor | None = None,
    max_probability: float = 1.0,
) -> torch.Tensor:
    if (keys_b is None) != (mixing_thresholds is None):
        raise ValueError(
            "dual-key watermark selection requires both key B and mixing thresholds"
        )
    dual_key = keys_b is not None
    keys_b = keys if keys_b is None else keys_b
    mixing_thresholds = (
        context_hashes if mixing_thresholds is None else mixing_thresholds
    )
    batch_size, vocab_size = logits.shape
    if output_token_ids is None:
        output_token_ids = torch.empty(
            batch_size, dtype=torch.int32, device=logits.device
        )
    elif output_token_ids.numel() < batch_size:
        raise ValueError("output token buffer is smaller than the watermark batch")
    else:
        output_token_ids = output_token_ids[:batch_size]
    if batch_size == 0:
        return output_token_ids

    probabilities = torch.softmax(logits / temperatures, dim=-1)
    if can_use_finite_topk_watermark(max_top_k, vocab_size):
        topk_probabilities, topk_token_ids = _topk_probabilities(
            probabilities, max_top_k
        )
        _watermark_force_topk_kernel[(batch_size,)](
            logits,
            topk_probabilities,
            topk_token_ids,
            context_hashes,
            eligible,
            top_ks,
            top_ps,
            min_ps,
            keys,
            keys_b,
            mixing_thresholds,
            max_probability,
            output_token_ids,
            vocab_size=vocab_size,
            candidate_count=max_top_k,
            BLOCK_K=triton.next_power_of_2(max_top_k),
            CLEAR_BLOCK_SIZE=_CLEAR_BLOCK_SIZE,
            DUAL_KEY=dual_key,
            APPLY_ENTROPY_GATE=max_probability < 1.0,
            ROWS_PER_CONFIG=1,
            num_warps=8,
        )
        return output_token_ids

    sorted_probabilities, sorted_token_ids = probabilities.sort(dim=-1, descending=True)
    cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)
    if max_probability < 1.0:
        ranks = torch.arange(vocab_size, device=logits.device).view(1, -1)
        keep = ranks < top_ks.view(-1, 1)
        keep &= (cumulative_probabilities - sorted_probabilities) <= top_ps.view(-1, 1)
        keep &= sorted_probabilities >= (
            sorted_probabilities[:, :1] * min_ps.view(-1, 1)
        )
        candidate_mass = torch.where(keep, sorted_probabilities, 0.0).sum(dim=-1)
        eligible &= sorted_probabilities[:, 0] / candidate_mass <= max_probability

    num_splits = watermark_selector_num_splits(vocab_size)
    partial_size = batch_size * num_splits
    if partial_scores is None:
        partial_scores = torch.empty(
            partial_size, dtype=torch.float32, device=logits.device
        )
    elif partial_scores.numel() < partial_size:
        raise ValueError("partial score buffer is smaller than the watermark grid")
    else:
        partial_scores = partial_scores[:partial_size]
    if partial_token_ids is None:
        partial_token_ids = torch.empty(
            partial_size, dtype=torch.int32, device=logits.device
        )
    elif partial_token_ids.numel() < partial_size:
        raise ValueError("partial token buffer is smaller than the watermark grid")
    else:
        partial_token_ids = partial_token_ids[:partial_size]
    _watermark_force_partial_argmax_kernel[(batch_size, num_splits)](
        logits,
        sorted_probabilities,
        sorted_token_ids,
        cumulative_probabilities,
        context_hashes,
        eligible,
        top_ks,
        top_ps,
        min_ps,
        keys,
        keys_b,
        mixing_thresholds,
        partial_scores,
        partial_token_ids,
        vocab_size=vocab_size,
        num_splits=num_splits,
        BLOCK_SIZE=_BLOCK_SIZE,
        DUAL_KEY=dual_key,
        num_warps=8,
    )
    _watermark_finalize_and_write_kernel[(batch_size,)](
        logits,
        logits.stride(0),
        eligible,
        eligible,
        partial_scores,
        partial_token_ids,
        output_token_ids,
        vocab_size=vocab_size,
        num_splits=num_splits,
        BLOCK_SIZE=triton.next_power_of_2(num_splits),
        HAS_WM_ANY=False,
        num_warps=1,
    )
    return output_token_ids
