"""Adaptive decode-interval calculation for chunked prefills during decode."""

from typing import Optional


def remaining_chunked_prefill_tokens(chunked_req) -> int:
    if chunked_req is None:
        return 0
    return max(len(chunked_req.full_untruncated_fill_ids) - chunked_req.extend_end, 0)


def compute_prefill_decode_interval(
    *,
    base_interval: int,
    remaining_prefill_tokens: int,
    chunked_prefill_size: Optional[int],
    waiting_queue_len: int,
    attn_dp_enabled: bool,
) -> int:
    """Scale down ``base_interval`` by remaining chunks and waiting queue depth.

    Under DP attention (``attn_dp_enabled``), peer ranks can hold different
    local queues and chunk state, so return ``base_interval`` unchanged.
    """
    if attn_dp_enabled:
        return base_interval
    if chunked_prefill_size is not None and chunked_prefill_size > 0:
        remaining_chunks = (
            remaining_prefill_tokens + chunked_prefill_size - 1
        ) // chunked_prefill_size
    else:
        # A Mamba branch cut can leave one continuation even without chunking.
        remaining_chunks = int(remaining_prefill_tokens > 0)
    divisor = 1 + remaining_chunks + waiting_queue_len
    return max(min(8, base_interval), (base_interval + divisor - 1) // divisor)
