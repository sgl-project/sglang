"""Shared feature contract for ML latency prediction and offline training."""

import math
from bisect import bisect_left
from collections.abc import Sequence
from typing import Optional

ML_FEATURE_NAMES = (
    "batch_size",
    "sum_extend",
    "max_extend",
    "min_extend",
    "sum_past",
    "max_past",
    "min_past",
    "sum_extend_x_past",
    "sum_extend_squared",
    "sum_past_squared",
    "sum_attn_flops",
    "sum_extend_x_max_past",
    "log1p_sum_past",
    "log1p_sum_attn_flops",
    "batch_size_x_sum_extend",
    "max_past_minus_min_past",
    "is_decode",
    "is_prefill",
)

ML_FEATURE_NAMES_V2 = ML_FEATURE_NAMES + (
    "num_decode_reqs",
    "num_prefill_reqs",
    "sum_decode_past",
    "sum_prefill_extend",
    "sum_prefill_past",
    "is_mixed",
)

SUPPORTED_ML_FEATURE_SCHEMAS = (ML_FEATURE_NAMES, ML_FEATURE_NAMES_V2)


def extract_ml_features(
    extend_lengths: Sequence[int],
    past_kv_lengths: Sequence[int],
    *,
    is_decode: bool | None = None,
) -> list[float]:
    """Build the ordered 18-feature vector consumed by ``MLTimePredictor``."""
    return extract_ml_features_for_schema(
        extend_lengths,
        past_kv_lengths,
        ML_FEATURE_NAMES,
        prefill=None if is_decode is None else not is_decode,
    )


def extract_ml_features_for_schema(
    extend_lengths: Sequence[int],
    past_kv_lengths: Sequence[int],
    feature_names: Sequence[str],
    *,
    prefill: Optional[bool] = None,
    prefill_count: Optional[int] = None,
) -> list[float]:
    """Build the ordered feature vector for a supported batch ML feature schema."""
    if not extend_lengths:
        raise ValueError("cannot extract ML features from an empty batch")
    if len(extend_lengths) != len(past_kv_lengths):
        raise ValueError("extend and past-KV length vectors must have equal size")
    if any(value < 0 for value in (*extend_lengths, *past_kv_lengths)):
        raise ValueError("token lengths must be non-negative")

    schema = tuple(feature_names)
    if schema not in SUPPORTED_ML_FEATURE_SCHEMAS:
        raise ValueError(f"Unsupported ML feature schema: {list(feature_names)}")

    batch_size = len(extend_lengths)
    sum_extend = sum(extend_lengths)
    sum_past = sum(past_kv_lengths)
    sum_extend_x_past = sum(
        extend * past for extend, past in zip(extend_lengths, past_kv_lengths)
    )
    sum_extend_squared = sum(value * value for value in extend_lengths)
    sum_past_squared = sum(value * value for value in past_kv_lengths)
    sum_attn_flops = sum(
        extend * (past + extend / 2)
        for extend, past in zip(extend_lengths, past_kv_lengths)
    )
    max_extend = max(extend_lengths)
    max_past = max(past_kv_lengths)
    min_extend = min(extend_lengths)
    min_past = min(past_kv_lengths)

    if prefill_count is not None:
        is_decode = int(prefill_count == 0)
        is_prefill = int(prefill_count > 0)
    elif prefill is not None:
        is_decode = int(not prefill)
        is_prefill = int(prefill)
    else:
        is_decode = int(all(value == 1 for value in extend_lengths))
        is_prefill = int(any(value > 1 for value in extend_lengths))

    base = [
        batch_size,
        sum_extend,
        max_extend,
        min_extend,
        sum_past,
        max_past,
        min_past,
        sum_extend_x_past,
        sum_extend_squared,
        sum_past_squared,
        sum_attn_flops,
        sum_extend * max_past,
        math.log1p(sum_past),
        math.log1p(sum_attn_flops),
        batch_size * sum_extend,
        max_past - min_past,
        is_decode,
        is_prefill,
    ]
    if schema == ML_FEATURE_NAMES:
        return base

    if prefill_count is not None:
        # SGLang schedules prefill rows first, followed by decode rows.
        n_prefill = max(0, min(int(prefill_count), batch_size))
        num_prefill_reqs = n_prefill
        num_decode_reqs = batch_size - n_prefill
        sum_prefill_extend = sum(extend_lengths[:n_prefill])
        sum_prefill_past = sum(past_kv_lengths[:n_prefill])
        sum_decode_past = sum(past_kv_lengths[n_prefill:])
    elif prefill is False:
        num_decode_reqs = batch_size
        num_prefill_reqs = 0
        sum_decode_past = sum_past
        sum_prefill_extend = 0
        sum_prefill_past = 0
    elif prefill is True:
        num_decode_reqs = 0
        num_prefill_reqs = batch_size
        sum_decode_past = 0
        sum_prefill_extend = sum_extend
        sum_prefill_past = sum_past
    else:
        num_decode_reqs = 0
        num_prefill_reqs = 0
        sum_decode_past = 0
        sum_prefill_extend = 0
        sum_prefill_past = 0
        for ext, past in zip(extend_lengths, past_kv_lengths):
            if ext <= 1:
                num_decode_reqs += 1
                sum_decode_past += past
            else:
                num_prefill_reqs += 1
                sum_prefill_extend += ext
                sum_prefill_past += past
    is_mixed = int(num_decode_reqs > 0 and num_prefill_reqs > 0)
    return base + [
        num_decode_reqs,
        num_prefill_reqs,
        sum_decode_past,
        sum_prefill_extend,
        sum_prefill_past,
        is_mixed,
    ]


STEP_FEATURE_NAMES = (
    "sum_extend",
    "max_rank_tokens",
    "sum_attn_work",
    "max_rank_attn_work",
    "batch_size",
    "is_decode",
)


def extract_step_features(
    rank_lengths: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    is_decode: bool,
    cuda_graph_bs: Sequence[int] = (),
) -> list[float]:
    """Shared MoE work and the busiest attention replica of a native DP step."""
    total = peak = batch_size = 0
    attn = peak_attn = 0.0
    replay = bool(cuda_graph_bs)
    for exts, pasts in rank_lengths:
        batch_size += len(exts)
        # Native DECODE traces count each request once. Simulation may put
        # the speculative verification width in each request's extend length.
        count = len(exts) if is_decode else sum(exts)
        total += count
        peak = max(peak, count)
        if is_decode:
            # Count cached tokens once per request, independent of draft width.
            work = sum(pasts)
        else:
            work = sum(e * (p + e / 2) for e, p in zip(exts, pasts, strict=True))
            # Prefill votes before DP padding. Idle ranks and chunks below
            # the first bucket are exempt from the 2x padding limit.
            if replay and count >= cuda_graph_bs[0]:
                idx = bisect_left(cuda_graph_bs, count)
                replay = idx < len(cuda_graph_bs) and cuda_graph_bs[idx] <= 2 * count
        attn += work
        peak_attn = max(peak_attn, work)
    if not batch_size:
        raise ValueError("cannot extract features from an empty DP step")
    # Only the busiest rank's count is bucketed, in requests for Decode
    # and new tokens for Prefill.
    if replay and peak <= cuda_graph_bs[-1]:
        peak = cuda_graph_bs[bisect_left(cuda_graph_bs, peak)]
    return [total, peak, attn, peak_attn, batch_size, int(is_decode)]
