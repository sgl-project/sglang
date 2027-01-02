# Copyright (c) 2026, SGLang Team.
"""Pure workload qualification shared by the SM120 FA4 host and kernel."""

from typing import Optional

LOW_HD_DECODE_SHAPES = frozenset({(64, 64), (128, 128)})
LOW_HD_DECODE_TILE_N = 64
LOW_HD_DECODE_MIN_VISIBLE_K = 256
LOW_HD_DECODE_SHORT_VISIBLE_K = 512
LOW_HD_DECODE_MAX_SPLITS = 8
LOW_HD_DECODE_SHORT_MIN_TILES_PER_CTA = 2
LOW_HD_DECODE_LONG_MIN_TILES_PER_CTA = 8
LOW_HD_VERIFY_MAX_SEQLEN_Q = 32
LOW_HD_VERIFY_MAX_TILE_M = 64


def low_hd_verify_target_ctas(num_sms: int) -> int:
    return (2 * num_sms + 2) // 3


def low_hd_verify_split_batch_limit(
    *, num_sms: int, num_q_heads: int, num_kv_heads: int, query_len: int
) -> int:
    packed_rows = query_len * (num_q_heads // num_kv_heads)
    blocks_per_head = (
        packed_rows + LOW_HD_VERIFY_MAX_TILE_M - 1
    ) // LOW_HD_VERIFY_MAX_TILE_M
    return low_hd_verify_target_ctas(num_sms) // (2 * num_kv_heads * blocks_per_head)


def use_direct_uniform_batch(
    *,
    batch_size: int,
    paged_kv: bool,
    has_cu_seqlens_q: bool,
    has_seqused_q: bool,
    total_q: int,
    max_seqlen_q: int,
    num_m_blocks: int,
) -> bool:
    return (
        batch_size > 0
        and paged_kv
        and has_cu_seqlens_q
        and not has_seqused_q
        and 1 <= max_seqlen_q <= LOW_HD_VERIFY_MAX_SEQLEN_Q
        and total_q == batch_size * max_seqlen_q
        and num_m_blocks >= 1
    )


def is_low_hd_small_paged_query(
    *,
    head_dim: int,
    head_dim_v: int,
    paged_kv: bool,
    seqlen_q: int | None,
) -> bool:
    return (
        paged_kv
        and seqlen_q is not None
        and 1 <= seqlen_q <= LOW_HD_VERIFY_MAX_SEQLEN_Q
        and (head_dim, head_dim_v) in LOW_HD_DECODE_SHAPES
    )


def visible_decode_seqlen_k(
    max_seqlen_k: int,
    *,
    is_local: bool,
    window_size_left: Optional[int],
    window_size_right: Optional[int],
) -> int:
    """Return the exact KV span visible to a single query position."""
    if not is_local:
        return max(0, max_seqlen_k)
    left = max_seqlen_k if window_size_left is None else max(0, window_size_left)
    right = max_seqlen_k if window_size_right is None else max(0, window_size_right)
    return max(0, min(max_seqlen_k, left + 1 + right))


def low_hd_paged_decode_tile_m(
    *,
    head_dim: int,
    head_dim_v: int,
    paged_kv: bool,
    seqlen_q: Optional[int],
    visible_seqlen_k: Optional[int],
    qhead_per_kvhead: Optional[int],
    num_sms: Optional[int] = None,
    total_mblocks: Optional[int] = None,
) -> Optional[int]:
    if (
        not is_low_hd_small_paged_query(
            head_dim=head_dim,
            head_dim_v=head_dim_v,
            paged_kv=paged_kv,
            seqlen_q=seqlen_q,
        )
        or visible_seqlen_k is None
        or visible_seqlen_k <= LOW_HD_DECODE_MIN_VISIBLE_K
    ):
        return None
    qhead_ratio = 1 if qhead_per_kvhead is None else qhead_per_kvhead
    if seqlen_q > 1:
        packed_q_rows = seqlen_q * qhead_ratio
        if packed_q_rows <= 16:
            return 16
        if packed_q_rows <= 32:
            return 32
        return None
    if (
        (head_dim, head_dim_v) == (64, 64)
        and qhead_ratio >= 8
        and visible_seqlen_k <= LOW_HD_DECODE_SHORT_VISIBLE_K
    ):
        if num_sms is not None and total_mblocks is not None:
            num_n_blocks = (
                visible_seqlen_k + LOW_HD_DECODE_TILE_N - 1
            ) // LOW_HD_DECODE_TILE_N
            max_short_splits = min(
                LOW_HD_DECODE_MAX_SPLITS,
                num_n_blocks // LOW_HD_DECODE_SHORT_MIN_TILES_PER_CTA,
            )
            # Use the one-warp M16 CTA only when bounded SplitKV can fill an
            # SM wave without reducing each partition below two KV tiles.
            if total_mblocks * max_short_splits >= num_sms:
                return 16
        return None
    if qhead_ratio >= 8 and visible_seqlen_k <= LOW_HD_DECODE_SHORT_VISIBLE_K:
        return 32
    return 16


def is_low_hd_paged_decode_tile(
    *,
    head_dim: int,
    head_dim_v: int,
    paged_kv: bool,
    seqlen_q: int,
    tile_m: int,
    tile_n: int,
) -> bool:
    """Return whether a selected tile belongs to the qualified low-HD path."""
    if (
        not is_low_hd_small_paged_query(
            head_dim=head_dim,
            head_dim_v=head_dim_v,
            paged_kv=paged_kv,
            seqlen_q=seqlen_q,
        )
        or tile_n != LOW_HD_DECODE_TILE_N
    ):
        return False
    if seqlen_q == 1:
        return tile_m in (16, 32)
    return tile_m in (16, 32, LOW_HD_VERIFY_MAX_TILE_M)
