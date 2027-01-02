"""Cache side of DeepSeek-V4 SWA recompute: bind fresh SWA rows to a FULL
prefix that outlived its window, for the worker's replay to fill."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.mem_cache.prefill_budget import estimate_swa_kv_tokens
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from collections.abc import Mapping

    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

# A replay costs about a prefill of swa_recompute_len tokens; prefixes that
# save less than twice that are prefilled again instead.
_MIN_GAIN_RATIO = 2


def swa_recompute_len(*, sliding_window: int, num_layers: int, page_size: int) -> int:
    """Tokens to replay so every layer's last window is exact: layer ``l`` reads
    window rows built from layer ``l - 1`` outputs, one window further back each."""
    return ceil_align(
        ceil_align(sliding_window, page_size) + (num_layers - 1) * sliding_window,
        page_size,
    )


def swa_recompute_fits_chunk(
    chunk_tokens: int | None, replay_len: int, page_size: int
) -> bool:
    return chunk_tokens is None or chunk_tokens >= replay_len + page_size


class SWARecompute(msgspec.Struct):
    # First prefix position the worker replays; page-aligned.
    start: int
    # FULL ids from ``start`` whose SWA rows only the replay reads; freed after the forward.
    workspace: torch.Tensor
    # The SWA rows allocated for ``workspace``, row for row.
    workspace_swa: torch.Tensor
    # FULL-pinned until release: a retracted request's workspace rows stay mapped.
    pinned_node: NodeId
    # False once a batch took the replay.
    pending: bool = True

    def take_start(self) -> int | None:
        pending, self.pending = self.pending, False
        return self.start if pending else None


def validate_swa_recompute(
    allocator,
    *,
    is_swa_enabled: bool,
    replay_len: int,
    sliding_window: int,
    page_size: int,
) -> None:
    if not (
        is_swa_enabled
        and isinstance(allocator, SWATokenToKVPoolAllocator)
        and not allocator.swa_req_ring
    ):
        raise ValueError(
            "--enable-swa-recompute needs a sliding-window tree on a separate "
            "SWA pool without a per-request ring"
        )
    # A replay, a decode window and one page of extend must fit the drained
    # pool; any SWA rows pinned by the matched prefix are charged at admission.
    min_pool_tokens = page_size + estimate_swa_kv_tokens(
        page_size,
        sliding_window,
        sliding_window_size=sliding_window,
        page_size=page_size,
        host_hit_length=replay_len,
    )
    if allocator.size_swa < min_pool_tokens:
        raise ValueError(
            f"--enable-swa-recompute needs an SWA pool of at least {min_pool_tokens} "
            f"tokens, got {allocator.size_swa}; raise --swa-full-tokens-ratio"
        )


def _recomputable_full_len(
    cache: UnifiedRadixCache, key: RadixKey, matched_len: int
) -> tuple[int, NodeId | None]:
    """Device FULL length a replay can reach from ``matched_len``, else ``matched_len``."""
    replay_len = cache.swa_recompute_len
    window = ceil_align(cache.sliding_window_size, cache.page_size)
    full_len, node_id, _ = cache.tree_core.match_full_device_prefix(key)
    full_len = full_len // cache.page_size * cache.page_size
    if full_len - matched_len < _MIN_GAIN_RATIO * replay_len:
        return matched_len, None
    window_start = full_len - window
    if cache.tree_core.swa_tombstone_ranges(
        key, window_start, full_len, component_type=cache.slot_id(TREE_WINDOW)
    ) != [(window_start, full_len)]:
        return matched_len, None
    return full_len, node_id


def _window_sub_pool(cache: UnifiedRadixCache) -> str:
    return cache.window_sub_pool_of_slot(cache.slot_id(TREE_WINDOW))


def replay_window_host_hits(
    cache: UnifiedRadixCache, window_host_hit_lengths: Mapping[str, int]
) -> dict[str, int]:
    """Window host hits plus the replayed span, which needs window rows too."""
    sub_pool = _window_sub_pool(cache)
    return {
        **window_host_hit_lengths,
        sub_pool: window_host_hit_lengths.get(sub_pool, 0) + cache.swa_recompute_len,
    }


def swa_recompute_hit_length(
    cache: UnifiedRadixCache, key: RadixKey, matched_len: int, full_kv_hit_length: int
) -> int:
    # full_kv_hit_length also counts host FULL, so it only bounds the gain.
    if full_kv_hit_length - matched_len < _MIN_GAIN_RATIO * cache.swa_recompute_len:
        return 0
    full_len, _ = _recomputable_full_len(cache, key, matched_len)
    return full_len - matched_len


def init_swa_recompute(
    cache: UnifiedRadixCache, req: Req, key: RadixKey
) -> tuple[int, NodeId, SWARecompute] | None:
    """Bind fresh SWA rows behind the FULL prefix and publish its last window;
    it holds no data until the replay runs, so the request must join this batch."""
    matched_len = req.prefix_len
    full_len, node_id = _recomputable_full_len(cache, key, matched_len)
    if node_id is None:
        return None
    window = ceil_align(cache.sliding_window_size, cache.page_size)

    cache.tree_core.inc_full_pin(node_id)
    bound = None
    try:
        bound = _bind_replay_rows(
            cache, req=req, key=key, node_id=node_id, full_len=full_len
        )
    finally:
        if bound is None:
            cache.tree_core.dec_full_pin(node_id)
    if bound is None:
        return None
    replayed, swa_indices = bound

    match = cache.match_prefix(MatchPrefixParams(key=key))
    assert match.device_prefix_len == full_len, (
        f"SWA recompute published [{full_len - window}, {full_len}) but the "
        f"prefix matches {match.device_prefix_len} tokens"
    )
    recompute = SWARecompute(
        start=full_len - cache.swa_recompute_len,
        workspace=replayed[:-window],
        workspace_swa=swa_indices[:-window],
        pinned_node=node_id,
    )
    cache.swa_recompute_held_tokens += recompute.workspace.numel()
    return full_len - matched_len, match.last_device_node, recompute


def _bind_replay_rows(
    cache: UnifiedRadixCache, *, req: Req, key: RadixKey, node_id: NodeId, full_len: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Map fresh SWA rows to the replayed FULL rows and publish the last window."""
    replay_len = cache.swa_recompute_len
    window = ceil_align(cache.sliding_window_size, cache.page_size)
    allocator = cache.token_to_kv_pool_allocator
    tree_core = cache.tree_core
    gained = tree_core.collect_full_device_indices(node_id, req.last_node)[
        : full_len - req.prefix_len
    ]
    replayed = gained[-replay_len:]
    # Host sync, bind path only: another request's unreleased replay may map
    # these rows, and re-pointing them would send its writes to our rows.
    if allocator.full_to_swa_index_mapping[replayed].any():
        return None
    if allocator.swa_available_size() < replay_len:
        cache.evict_for_alloc(
            KVDemand(window_tokens={_window_sub_pool(cache): replay_len})
        )
    if allocator.swa_available_size() < replay_len:
        return None
    swa_indices = allocator.swa_attn_allocator.alloc(replay_len)
    assert swa_indices is not None
    allocator.set_full_to_swa_mapping(replayed, swa_indices)
    for action in tree_core.attach_swa_window(
        key,
        full_len - window,
        full_len,
        swa_indices[-window:].to(torch.int64),
        component_type=cache.slot_id(TREE_WINDOW),
    ):
        cache._apply_cache_action(action)
    return replayed, swa_indices


def release_swa_recompute_workspace(cache: UnifiedRadixCache, req: Req) -> None:
    recompute = req.swa_recompute
    if recompute is None:
        return
    req.swa_recompute = None
    # An overlapped insert can re-point workspace rows at its own window, so
    # free the replay's rows by their SWA ids, not through the mapping.
    cache.token_to_kv_pool_allocator.free_swa_rows(
        full_indices=recompute.workspace, swa_indices=recompute.workspace_swa
    )
    cache.swa_recompute_held_tokens -= recompute.workspace.numel()
    cache.tree_core.dec_full_pin(recompute.pinned_node)
