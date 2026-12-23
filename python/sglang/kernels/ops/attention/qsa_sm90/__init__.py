# SPDX-License-Identifier: Apache-2.0
"""JIT QSA operators for BF16 SM90 paged prefill."""

# Profiles numerically validated and benchmarked on H20 (SM90).
PREFILL_HEAD_PROFILES = frozenset({(24, 2), (16, 2), (12, 1), (8, 1), (6, 1), (3, 1)})

# Minimum GQA group size for the current 64-bit quad mask packing in
# paged_quad_metadata.py: with heads_per_kv >= 3, a 64-row flattened Q tile
# spans at most ceil((64 + 3 - 1) / 3) = 22 query rows (at most 4 eight-row
# groups), keeping all 16-bit group shifts (offset * 16 <= 48) within uint64.
# heads_per_kv == 2 yields 33 rows / 5 groups and would overflow << 64.
MIN_PREFILL_HEADS_PER_KV = 3


def is_supported_prefill_head_profile(q_heads: int, kv_heads: int) -> bool:
    """Return True if the SM90 BF16 prefill kernel mechanically supports the shape."""
    return (
        q_heads > 0
        and kv_heads > 0
        and q_heads % kv_heads == 0
        and (q_heads // kv_heads) >= MIN_PREFILL_HEADS_PER_KV
    )
