"""Shared feature contract for ML latency prediction and offline training."""

import math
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
    *ML_FEATURE_NAMES,
    "attn_dp_size",
    "active_ranks",
    "max_rank_tokens",
    "max_rank_attn_flops",
    "max_rank_batch_size",
)


def extract_step_features(
    rank_lengths: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    is_decode: bool | None = None,
) -> list[float]:
    """Global token work for the shared MoE plus the busiest attention replica."""
    extend, past = [], []
    tokens, flops, sizes = [], [], []
    for exts, pasts in rank_lengths:
        extend.extend(exts)
        past.extend(pasts)
        tokens.append(sum(exts))
        flops.append(sum(e * (p + e / 2) for e, p in zip(exts, pasts, strict=True)))
        sizes.append(len(exts))
    return extract_ml_features(extend, past, is_decode=is_decode) + [
        len(sizes),
        sum(size > 0 for size in sizes),
        max(tokens),
        max(flops),
        max(sizes),
    ]
