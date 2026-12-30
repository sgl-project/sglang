from __future__ import annotations

import logging
from array import array
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Optional, cast

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.layers.cp.utils import (
    get_cp_sharded_padded,
    get_cp_sharded_padded_cache_indices,
)
from sglang.srt.managers.mm_cache_proof import is_mm_page_proof_namespace
from sglang.srt.mem_cache.allocator.page_interleave import (
    PageInterleavePoolAllocator,
    page_interleave_shard_size,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    EvictParams,
    EvictResult,
    MatchPrefixParams,
    MatchResult,
    zero_match_result,
)
from sglang.srt.mem_cache.hicache_storage import PoolTransfer
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.page_seal import (
    PageSealViolation,
    compute_mamba_slot_digest,
    compute_req_chain_seal,
    compute_slots_digest,
    extract_seal_mod_length,
    kv_lifecycle_checksum_mode,
    should_raise_seal_violation,
    verify_node_page_digests,
)
from sglang.srt.mem_cache.prefill_match import MatchScope, PrefixMatchMode
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode
from sglang.srt.runtime_context import get_disagg, get_memory, get_serving, get_spec
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)


def get_cp_sharded_padded_kv_segments(value):
    """Return physical page segments for release for sharded CP storage."""
    return [
        (
            get_cp_sharded_padded_cache_indices(indices),
            get_cp_sharded_padded(start_pos),
        )
        for indices, start_pos in value
    ]


class RetractionBackup(NamedTuple):
    cpu_tensors: Any = None
    host_indices: Optional[torch.Tensor] = None
    pool_transfers: Optional[list[PoolTransfer]] = None
    # Set when the KV pool leaves the recurrent state to the caller.
    mamba_cpu: Any = None
    # Finish events of the copies still filling the host slots.
    copy_events: tuple = ()
    # Request-owned snapshots: the existing CPU discard path drops these too.
    draft_cpu_tensors: tuple[Any, ...] = ()
    chain_seal: int = 0
    content_digest: int = 0
    sealed_len: int = 0


def kv_to_page_indices(
    kv_indices: torch.Tensor, page_size: int, *, on_device: bool = False
) -> np.ndarray | torch.Tensor:
    pages = kv_indices[::page_size] // page_size
    return pages if on_device else pages.cpu().numpy()


def suffix_page_indices(
    req_to_token: torch.Tensor,
    req_pool_idx: int,
    prefix_len: int,
    seq_len: int,
    page_size: int,
    *,
    on_device: bool = False,
) -> np.ndarray | torch.Tensor:
    """Pages of a request's tokens [prefix_len, seq_len).

    PD prefill and decode both call this with the same page-aligned prefix
    (decode_prefix_len), so their lists pair up page by page even though their
    rows point at different physical pages.
    """
    return kv_to_page_indices(
        req_to_token[req_pool_idx, prefix_len:seq_len], page_size, on_device=on_device
    )


def kv_to_page_num(num_kv_indices: int, page_size: int):
    return (num_kv_indices + page_size - 1) // page_size


def page_align_floor(length: int, page_size: int) -> int:
    return (length // page_size) * page_size


def free_kv_row_segments(
    allocator: BaseTokenToKVPoolAllocator,
    segments: list[tuple[torch.Tensor, int]],
    *,
    window_evicted_seqlen: int,
    window_dead_lo: int = 0,
    rotation_base: Optional[int] = None,
) -> None:
    """Free ascending disjoint ``(kv_indices, start_pos)`` segments of one
    request's kv row; ``[window_dead_lo, window_evicted_seqlen)`` goes back full-side only.
    ``rotation_base``: the row's rotation base under logical-page KV sharding
    (see ``PageInterleavePoolAllocator.free_segment``)."""
    dead_lo, dead_hi = window_dead_lo, max(window_evicted_seqlen, window_dead_lo)
    swa_dead: list[tuple[torch.Tensor, int]] = []
    swa_alive: list[tuple[torch.Tensor, int]] = []
    for kv_indices, start_pos in segments:
        end_pos = start_pos + kv_indices.numel()
        lo = min(max(dead_lo, start_pos), end_pos)
        hi = min(max(dead_hi, start_pos), end_pos)
        # start_pos <= lo <= hi <= end_pos
        # inside [lo, hi) is the swa dead segment
        if hi <= lo:
            swa_alive.append((kv_indices, start_pos))
            continue
        swa_dead.append((kv_indices[lo - start_pos : hi - start_pos], lo))

        if lo > start_pos:
            swa_alive.append((kv_indices[: lo - start_pos], start_pos))
        if end_pos > hi:
            swa_alive.append((kv_indices[hi - start_pos :], hi))

    if swa_dead and swa_alive:
        # The two sides are separate calls, so neither one's page-disjointness
        # check sees a boundary that splits a page between them.
        assert window_evicted_seqlen % allocator.page_size == 0, (
            f"SWA eviction cursor {window_evicted_seqlen} splits a page "
            f"(page_size {allocator.page_size})"
        )
    if swa_dead:
        if is_cp_sharded_padded():
            swa_dead = get_cp_sharded_padded_kv_segments(swa_dead)
        allocator.free_full_segments(swa_dead)
    if swa_alive:
        if is_cp_sharded_padded():
            swa_alive = get_cp_sharded_padded_kv_segments(swa_alive)
        if rotation_base is not None and isinstance(
            allocator, PageInterleavePoolAllocator
        ):
            allocator.free_segments(swa_alive, rotation_base=rotation_base)
        else:
            allocator.free_segments(swa_alive)


def _req_radix_key(
    tree_cache: BasePrefixCache,
    req: Req,
    token_ids: array[int],
    max_prefix_len: Optional[int] = None,
    *,
    shared_only: bool = False,
) -> RadixKey:
    # A reused prefix may carry stale or unwritten SWA (the unified_kv ring, decoder
    # bounded replay); cap the match so the window is re-prefilled.
    reprefill_tail = tree_cache.window_reprefill_tail_tokens(
        None if shared_only else req
    )
    key_limit = max(0, len(token_ids) - reprefill_tail) if reprefill_tail else None
    if max_prefix_len is not None:
        key_limit = (
            max_prefix_len if key_limit is None else min(key_limit, max_prefix_len)
        )
    # Avoid a factory call and keyword dispatch on each prefix probe.
    if is_mm_page_proof_namespace(req.cache_salt):
        token_ids = req.cache_key_token_ids(token_ids)
    return RadixKey(
        token_ids,
        req.extra_key,
        False,  # is_bigram
        key_limit,
        req.cache_salt,
        req._user_cache_salt,
        req.media_prefix_identity,
    )


def storage_prefetch_end(
    tree_cache: BasePrefixCache,
    req: Req,
    max_prefix_len: int,
) -> int:
    """Raw-token end of the L3 prefetch span for ``req`` (before page alignment).

    Even when a private match can use a longer key, stop at the shared
    replay limit so the last prefetched page carries the SWA window
    that admission can consume.

    ``prefetch_from_storage`` still floors the result to ``page_size``.
    """
    token_ids = req.full_untruncated_fill_ids
    # Storage can only restore shared tree rows, even on a private miss.
    return len(
        _req_radix_key(tree_cache, req, token_ids, max_prefix_len, shared_only=True)
    )


def prefill_load_tokens(
    seqlen: int, matched: int, storage_span: Optional[tuple[int, int]]
) -> int:
    """Prefill tokens a waiting request adds to the load: its sequence less the
    matched prefix and the storage hit its prefetch has confirmed, in flight or
    staged. Ranking counts a storage hit only once it is staged; the load counts
    it from confirmation, and a revoked or failed prefetch drops its span, so
    the next reading charges the full work."""
    uncached = max(0, seqlen - matched)
    if storage_span is not None:
        start, end = storage_span
        uncached -= max(0, min(end, seqlen) - max(start, matched))
    return uncached


def touch_waiting_prefix(req: Req, tree_cache: BasePrefixCache) -> None:
    tree_cache.touch_prefix(
        _req_radix_key(
            tree_cache, req, req.origin_input_ids + req.output_ids, shared_only=True
        )
    )


def match_kv_cache(
    req: Req,
    tree_cache: BasePrefixCache,
    token_ids: Optional[array] = None,
    *,
    match_mode: PrefixMatchMode = PrefixMatchMode.PROBE,
    match_scope: MatchScope | None = None,
    max_prefix_len: Optional[int] = None,
    probe_external: bool = True,
) -> MatchResult:
    """Adopt the matched prefix. Only prefill modes stage a working copy."""
    if token_ids is None:
        token_ids = req.origin_input_ids + req.output_ids

    req.session_cut = None
    match_result = tree_cache.match_prefix(
        MatchPrefixParams(
            key=_req_radix_key(tree_cache, req, token_ids, max_prefix_len),
            cow_mamba=match_mode is not PrefixMatchMode.PROBE
            and tree_cache.supports_mamba(),
            defer_cow_slot=match_mode is PrefixMatchMode.PREFILL_DEFERRED_SLOT,
            req=req,
            probe_external=probe_external,
            is_probe=match_mode is PrefixMatchMode.PROBE,
            match_scope=match_scope,
        )
    )
    if envs.SGLANG_RADIX_FORCE_MISS.get():
        match_result = zero_match_result(
            tree_cache, match_result, extra_key=req.extra_key
        )
    if req.bidir_prefix_len >= 0:
        # The state block attends to itself in full, so a partial match is a miss.
        state_hit = max(
            match_result.full_kv_hit_length,
            match_result.device_prefix_len + match_result.host_hit_length,
        )
        if 0 < state_hit < req.bidir_prefix_len:
            match_result = zero_match_result(
                tree_cache=tree_cache,
                match_result=match_result,
                extra_key=req.extra_key,
            )._replace(mamba_branching_seqlen=None, cache_protected_len=None)
            # A deferred CoW can be staged before the request holds a slot.
            req.kv.mamba_cow_src_index = None
            if req.kv.holds_mamba:
                req.kv.mamba_needs_clear = True
    if match_result.device_prefix_len > 0 and envs.SGLANG_ENABLE_KV_PAGE_SEAL.get():
        last_node = match_result.last_device_node
        node_seal = (
            last_node.chain_seal
            if isinstance(last_node, (TreeNode, UnifiedTreeNode))
            else 0
        )
        if node_seal != 0:
            seal_len = extract_seal_mod_length(node_seal)
            # Compare directly when prefix length fits within the 24-bit modulus.
            check_len = (
                match_result.device_prefix_len
                if (match_result.device_prefix_len & 0xFFFFFF) == seal_len
                else seal_len
            )
            if check_len <= match_result.device_prefix_len:
                expected_seal = compute_req_chain_seal(req, token_ids, check_len)
                if expected_seal != 0 and expected_seal != node_seal:
                    msg = (
                        f"KV prefix chain seal mismatch on match_kv_cache for req={req.rid}: "
                        f"expected={expected_seal:#x}, got={node_seal:#x}"
                    )
                    if should_raise_seal_violation():
                        raise PageSealViolation(msg)
                    logger.error(msg)
                    match_result = zero_match_result(
                        tree_cache, match_result, extra_key=req.extra_key
                    )
        if (
            match_result.device_prefix_len > 0
            and kv_lifecycle_checksum_mode() == "strict"
            and isinstance(tree_cache, RadixCache)
            and tree_cache.token_to_kv_pool_allocator is not None
        ):
            kvcache = tree_cache.token_to_kv_pool_allocator.get_kvcache()
            if kvcache is not None:
                cur = match_result.last_device_node
                root = tree_cache.root_node
                while isinstance(cur, TreeNode) and cur is not root:
                    if cur.page_digests and cur.value is not None:
                        if not verify_node_page_digests(
                            kvcache,
                            cur.value,
                            cur.page_digests,
                            tree_cache.page_size,
                            mode="strict",
                            stage="radix_reuse",
                        ):
                            match_result = zero_match_result(
                                tree_cache, match_result, extra_key=req.extra_key
                            )
                            break
                    cur = cur.parent
    req.prefix_len = match_result.device_prefix_len
    (
        req.last_node,
        req.last_host_node,
        req.best_match_node,
        req.host_hit_length,
        req.mamba_host_hit_length,
    ) = (
        match_result.last_device_node,
        match_result.last_host_node,
        match_result.best_match_node,
        match_result.host_hit_length,
        match_result.mamba_host_hit_length,
    )
    if req.prefix_len > 0 and kv_lifecycle_checksum_mode() == "strict":
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        if isinstance(
            tree_cache, UnifiedRadixCache
        ) and not tree_cache.verify_matched_device_prefix(req, token_ids):
            match_result = zero_match_result(
                tree_cache, match_result, extra_key=req.extra_key
            )
            req.prefix_len = 0
            req.last_node = match_result.last_device_node
            req.last_host_node = match_result.last_host_node
            req.best_match_node = match_result.best_match_node
            req.host_hit_length = 0
            req.mamba_host_hit_length = 0
    req.matched_window_host_hit_lengths = dict(match_result.window_host_hit_lengths)
    max_len = req._compute_max_prefix_len(len(token_ids))
    req.num_matched_prefix_tokens = min(req.prefix_len + req.host_hit_length, max_len)
    req.swa_branching_seqlen = match_result.swa_branching_seqlen
    # A probe match keeps what it did not report; a new round resets both.
    if match_result.mamba_branching_seqlen is not None:
        req.mamba_branching_seqlen = match_result.mamba_branching_seqlen
    if match_result.cache_protected_len is not None:
        req.kv.protect_prefix(match_result.cache_protected_len)
    return match_result


def has_unprotected_window_branch(req: Req) -> bool:
    branch = req.swa_branching_seqlen
    return branch is not None and branch > req.kv.cache_protected_len


def checkpoint_prebuilt_kv_cache(req: Req, tree_cache: BasePrefixCache) -> None:
    """A prebuilt row has no locally materialized branching window."""
    if req.swa_branching_seqlen is not None:
        req.swa_branching_seqlen = None
    checkpoint_kv_cache(req, tree_cache)


def checkpoint_kv_cache(req: Req, tree_cache: BasePrefixCache) -> None:
    """Publish what the running request has computed so far, unless it is
    barred from the tree."""
    # The tree reads req.finished() to tell a checkpoint from the final
    # insert; a finished request belongs in release_kv_cache.
    assert not req.finished(), f"checkpointing finished request {req.rid}"
    up_to = req.extend_end
    if get_disagg().disaggregation_decode_radix_cache_prompt_only:
        # As Req.owned_kv_len: the tree keeps only the prompt KV prefill sent. A
        # retracted or rebootstrapped request resumes with its decode-computed
        # output KV committed; inserting it would protect slots the finish frees.
        up_to = min(up_to, len(req.origin_input_ids))
    if not req.skip_radix_cache_insert:
        tree_cache.checkpoint(req, up_to=up_to)
    # The next extend resumes after this one, published or not.
    req.prefix_len = req.extend_end


def evict_from_tree_cache(
    tree_cache: BasePrefixCache | None, num_tokens: int
) -> bool | None:
    if tree_cache is not None and tree_cache.supports_prefix_sharing():
        from sglang.srt.mem_cache.capacity import evict_to_free_tokens

        return evict_to_free_tokens(
            tree_cache, tree_cache.token_to_kv_pool_allocator, num_tokens
        )


def _evict_until_allocatable(
    tree_cache: BasePrefixCache, allocator, num_tokens: int
) -> EvictResult:
    """Keep evicting until `num_tokens` are allocatable; return all evicted counts.

    Under classed page sharding available_size() reports the MIN-CLASS
    capacity floor, so a single evict() sized in tokens can raise that floor by
    less than the number of tokens it freed: the evicted pages spread across
    all owner classes. Looping is deterministic, so it stays mirrored across
    the ranks of a shard group. Stock allocators need no extra pass.
    """
    total = EvictResult()
    if page_interleave_shard_size(allocator) <= 1:
        return total
    while True:
        available_size = allocator.available_size()
        if available_size >= num_tokens:
            return total
        shortfall = num_tokens - available_size
        result = tree_cache.evict(
            EvictParams(num_tokens=max(shortfall, allocator.page_size))
        )
        total.add(result)
        if result.num_tokens_evicted == 0:
            return total


def retraction_needs_rebootstrap(
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
) -> bool:
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
    from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    if isinstance(token_to_kv_pool_allocator, HiSparseTokenToKVPoolAllocator):
        return True
    pool = token_to_kv_pool_allocator.get_kvcache()
    # Ascend split KV stores main KV at the indexer's physical token IDs.
    # Freeing those pages also releases the host KV for reuse.
    return isinstance(pool, DeepSeekV4TokenToKVPool) or (
        isinstance(pool, NPUMLATokenToKVPool) and pool.pd_host_pool is not None
    )


def decode_retraction_max_tokens(req_to_token_pool, kv_cache) -> int:
    return ceil_align(
        min(req_to_token_pool.row_width - 1, kv_cache.size), kv_cache.page_size
    )


def register_cpu_retraction_draft_pools(
    *, allocator, draft_runners, exclude_pools: tuple[object, ...] = ()
) -> None:
    disagg = get_disagg()
    # Only PD decode with cpu_tensor backup copies KV to CPU; a rebootstrap
    # pool recomputes it instead.
    if not (
        disagg.disaggregation_mode == "decode"
        and disagg.disaggregation_decode_retraction_backup == "cpu_tensor"
        and not get_memory().enable_unified_memory
        and not retraction_needs_rebootstrap(allocator)
    ):
        return
    excluded = {id(pool) for pool in exclude_pools}
    draft_pools = tuple(
        runner.token_to_kv_pool
        for runner in draft_runners
        if runner.owns_kv_pool and id(runner.token_to_kv_pool) not in excluded
    )
    if draft_pools:
        allocator.register_cpu_retraction_draft_pools(draft_pools)


def decode_retraction_strategy(
    allocator: BaseTokenToKVPoolAllocator, backend: str
) -> Literal["abort", "rebootstrap", "snapshot"]:
    """Select the pool's backup path before checking individual requests."""
    state = allocator.state
    if backend == "none" or (state is not None and not state.backs_up_state):
        return "abort"
    if retraction_needs_rebootstrap(allocator):
        return "rebootstrap"
    if backend not in ("cpu_tensor", "host_pool"):
        raise ValueError(f"Unknown retraction backup backend: {backend}")
    return "snapshot"


def _mamba_pool_needing_backup(req_to_token_pool, allocator):
    if allocator.cpu_copy_carries_mamba:
        return None
    if not req_to_token_pool.holds_state_slots:
        return None
    return allocator.state.pool


def backup_to_cpu(req: Req, req_to_token_pool, token_to_kv_pool_allocator) -> None:
    token_indices = req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, : req.seqlen - 1
    ]
    mamba_pool = _mamba_pool_needing_backup(
        req_to_token_pool, token_to_kv_pool_allocator
    )
    req.kv.retraction_backup = RetractionBackup(
        cpu_tensors=token_to_kv_pool_allocator.get_cpu_copy(
            token_indices,
            mamba_indices=req.kv.mamba_pool_idx,
            req_pool_index=req.kv.req_pool_idx,
            kv=req.kv,
        ),
        mamba_cpu=(
            mamba_pool.get_cpu_copy(req.kv.mamba_pool_idx.unsqueeze(0))
            if mamba_pool is not None and req.kv.holds_mamba
            else None
        ),
        draft_cpu_tensors=tuple(
            pool.get_cpu_copy(
                token_indices,
                mamba_indices=req.kv.mamba_pool_idx if owns_state else None,
                req_pool_index=req.kv.req_pool_idx,
            )
            for pool, owns_state in zip(
                token_to_kv_pool_allocator.cpu_retraction_draft_pools,
                token_to_kv_pool_allocator.cpu_retraction_draft_owns_state,
                strict=True,
            )
        ),
    )


def restore_from_cpu(req: Req, req_to_token_pool, token_to_kv_pool_allocator) -> None:
    assert req.kv.retraction_backup is not None
    token_indices = req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, : req.seqlen - 1
    ]
    mamba_cpu = req.kv.retraction_backup.mamba_cpu
    if mamba_cpu is not None and req.kv.holds_mamba:
        token_to_kv_pool_allocator.state.pool.load_cpu_copy(
            mamba_cpu, req.kv.mamba_pool_idx.unsqueeze(0)
        )
    token_to_kv_pool_allocator.load_cpu_copy(
        req.kv.retraction_backup.cpu_tensors,
        token_indices,
        mamba_indices=req.kv.mamba_pool_idx,
        req_pool_index=req.kv.req_pool_idx,
    )
    for pool, owns_state, cpu_tensors in zip(
        token_to_kv_pool_allocator.cpu_retraction_draft_pools,
        token_to_kv_pool_allocator.cpu_retraction_draft_owns_state,
        req.kv.retraction_backup.draft_cpu_tensors,
        strict=True,
    ):
        pool.load_cpu_copy(
            cpu_tensors,
            token_indices,
            mamba_indices=req.kv.mamba_pool_idx if owns_state else None,
            req_pool_index=req.kv.req_pool_idx,
        )
    req.kv.retraction_backup = None


def _compute_req_physical_digest(
    req: Req,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    sealed_len: int,
    *,
    mode: str,
) -> int:
    if mode == "off":
        return 0
    kvcache = token_to_kv_pool_allocator.get_kvcache()
    digest = 0
    if sealed_len > 0 and req.kv.req_pool_idx is not None:
        kv_indices = req_to_token_pool.req_to_token[req.kv.req_pool_idx, :sealed_len]
        digest = compute_slots_digest(kvcache, kv_indices, mode=mode)
    if req.kv.holds_mamba and kvcache is not None:
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        if isinstance(kvcache, HybridLinearKVPool):
            mamba_dig = compute_mamba_slot_digest(
                kvcache.mamba_pool, req.kv.mamba_pool_idx, mode=mode
            )
            if mamba_dig != 0:
                combined = ((digest * 1315423911) ^ mamba_dig) & 0xFFFFFFFF
                digest = combined if combined != 0 else 1
    return digest


def _compute_retraction_backup_seals(
    req: Req,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
) -> tuple[int, int, int]:
    sealed_len = max(0, req.seqlen - 1)
    chain_seal = compute_req_chain_seal(
        req, req.origin_input_ids + req.output_ids, sealed_len
    )
    mode = kv_lifecycle_checksum_mode()
    digest = _compute_req_physical_digest(
        req,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        sealed_len,
        mode=mode,
    )
    return chain_seal, digest, sealed_len


def backup_kv_cache(
    req: Req,
    tree_cache: BasePrefixCache,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    backend: str,
) -> bool:
    """Returns False when the request can be neither backed up nor recomputed;
    the caller aborts it."""
    strategy = decode_retraction_strategy(
        allocator=token_to_kv_pool_allocator, backend=backend
    )
    if strategy == "abort":
        return False
    if strategy == "rebootstrap":
        if not req.resumable_by_rebootstrap:
            return False
        # Drain the in-flight forward before its slots can receive recomputed KV.
        device = token_to_kv_pool_allocator.get_kvcache().device
        torch.get_device_module(device).synchronize(device)
        return True
    assert req.inflight_steps == 0, "Cannot snapshot a request with a pending result"
    if backend == "cpu_tensor":
        chain_seal, digest, sealed_len = _compute_retraction_backup_seals(
            req, req_to_token_pool, token_to_kv_pool_allocator
        )
        req.offload_kv_cache(req_to_token_pool, token_to_kv_pool_allocator)
        if req.kv.retraction_backup is not None:
            req.kv.retraction_backup = req.kv.retraction_backup._replace(
                chain_seal=chain_seal,
                content_digest=digest,
                sealed_len=sealed_len,
            )
        return True
    if req.seqlen <= 1:
        return True

    token_to_kv_pool_allocator.get_kvcache().prepare_backup([req])
    chain_seal, digest, sealed_len = _compute_retraction_backup_seals(
        req, req_to_token_pool, token_to_kv_pool_allocator
    )
    unified_cache = cast("UnifiedRadixCache", tree_cache)
    backup = unified_cache.backup_kv_cache(req)
    if backup is not None:
        backup = backup._replace(
            chain_seal=chain_seal,
            content_digest=digest,
            sealed_len=sealed_len,
        )
    req.kv.retraction_backup = backup
    return req.kv.retraction_backup is not None


def _verify_retraction_backup_chain_seal(req: Req, backup: RetractionBackup) -> None:
    if backup.chain_seal == 0 or not envs.SGLANG_ENABLE_KV_PAGE_SEAL.get():
        return
    expected = compute_req_chain_seal(
        req, req.origin_input_ids + req.output_ids, backup.sealed_len
    )
    if expected != 0 and expected != backup.chain_seal:
        msg = (
            f"RetractionBackup chain seal mismatch for req={req.rid}: "
            f"expected={expected:#x}, backup={backup.chain_seal:#x}"
        )
        if should_raise_seal_violation():
            raise PageSealViolation(msg)
        logger.error(msg)


def _verify_restored_retraction_digest(
    req: Req,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    expected_digest: int,
    sealed_len: int,
) -> None:
    mode = kv_lifecycle_checksum_mode()
    if expected_digest == 0 or mode == "off" or sealed_len <= 0:
        return
    actual = _compute_req_physical_digest(
        req,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        sealed_len,
        mode=mode,
    )
    if actual != expected_digest:
        msg = (
            f"RetractionBackup content digest mismatch after restore for req={req.rid}: "
            f"expected={expected_digest:#x}, got={actual:#x}"
        )
        if should_raise_seal_violation():
            raise PageSealViolation(msg)
        logger.error(msg)


def restore_kv_cache(
    req: Req,
    tree_cache: BasePrefixCache,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
    backend: str,
) -> None:
    if backend == "cpu_tensor":
        backup = req.kv.retraction_backup
        if backup is not None:
            _verify_retraction_backup_chain_seal(req, backup)
        req.load_kv_cache(req_to_token_pool, token_to_kv_pool_allocator)
        if backup is not None:
            _verify_restored_retraction_digest(
                req,
                req_to_token_pool,
                token_to_kv_pool_allocator,
                backup.content_digest,
                backup.sealed_len,
            )
        return
    if backend != "host_pool":
        raise ValueError(f"Unknown retraction backup backend: {backend}")
    if req.seqlen <= 1:
        return

    unified_cache = cast("UnifiedRadixCache", tree_cache)
    backup = req.kv.retraction_backup
    assert backup is not None
    _verify_retraction_backup_chain_seal(req, backup)
    unified_cache.restore_kv_cache(req, backup)
    req.kv.retraction_backup = None
    _verify_restored_retraction_digest(
        req,
        req_to_token_pool,
        token_to_kv_pool_allocator,
        backup.content_digest,
        backup.sealed_len,
    )


def start_restore_kv_cache(
    req: Req, tree_cache: BasePrefixCache, *, copy_stream=None
) -> None:
    """``restore_kv_cache`` from the host pool without ordering later work after
    the copy: ``req`` may run once ``req.kv.restore_done_event`` has completed.
    The copy alone runs on ``copy_stream`` when given (see
    `UnifiedRadixCache.start_restore_kv_cache`)."""
    if req.seqlen <= 1:
        return

    unified_cache = cast("UnifiedRadixCache", tree_cache)
    backup = req.kv.retraction_backup
    assert backup is not None
    _verify_retraction_backup_chain_seal(req, backup)
    req.kv.pending_restore_digest = backup.content_digest
    req.kv.pending_restore_len = backup.sealed_len
    unified_cache.start_restore_kv_cache(req, backup, copy_stream=copy_stream)
    req.kv.retraction_backup = None


def finish_restore_kv_cache(req: Req, tree_cache: BasePrefixCache) -> None:
    """Return the host slots of ``req``'s restore once its copy has finished."""
    unified_cache = cast("UnifiedRadixCache", tree_cache)
    unified_cache.finish_restore_kv_cache(req)
    if req.kv.pending_restore_digest != 0:
        _verify_restored_retraction_digest(
            req,
            tree_cache.req_to_token_pool,
            tree_cache.token_to_kv_pool_allocator,
            req.kv.pending_restore_digest,
            req.kv.pending_restore_len,
        )
        req.kv.pending_restore_digest = 0
        req.kv.pending_restore_len = 0


def discard_kv_cache_backup(req: Req, tree_cache: BasePrefixCache) -> None:
    backup = req.kv.retraction_backup
    if backup is None:
        return
    # A host-pool backup holds host pages; a cpu_tensor one only CPU tensors.
    if backup.host_indices is not None:
        cast("UnifiedRadixCache", tree_cache).discard_kv_cache_backup(backup)
    req.kv.retraction_backup = None


def holds_kv_resources(req: Req) -> bool:
    """State can outlive the token row during partial allocation or release."""
    return req.kv.holds_kv or req.kv.holds_mamba


def release_kv_cache(req: Req, tree_cache: BasePrefixCache, *, checkpoint: bool):
    """Give the request's kv row back; with ``checkpoint`` the tree first keeps
    what it can key."""
    # A mamba-capable cache may alloc mamba state before alloc KV cache
    if not req.kv.holds_kv:
        assert req.kv.is_kv_released
        assert tree_cache.supports_mamba(), (
            "Only a mamba-capable tree cache allows freeing before alloc"
        )
        # TODO (csy, hanming): clean up this early allocation logic
        if req.kv.holds_mamba:
            kv_storage_of(
                tree_cache.req_to_token_pool, tree_cache.token_to_kv_pool_allocator
            ).release_state_slot(req)
        return
    # A session can lend an empty row and be cancelled before its first write.
    assert not req.kv.is_kv_released or tree_cache.is_session_owned(req)
    req_pool_idx = req.kv.req_pool_idx
    if tree_cache.claim_kv_row(req):
        # A streaming session can keep its logical row between decode turns.
        lifecycle = getattr(
            tree_cache.req_to_token_pool, "resident_row_lifecycle", None
        )
        if lifecycle is not None:
            lifecycle.release(req_pool_idx)
        # A streaming session detached the kv record to keep the row; the
        # request's network transfers end here as they would with the row.
        assert not req.kv.holds_kv
        kv_storage_of(
            tree_cache.req_to_token_pool, tree_cache.token_to_kv_pool_allocator
        ).end_network_transfer(req)
        return

    owned_kv_len = req.owned_kv_len()
    if trims_inflight_sampled_tail(tree_cache):
        owned_kv_len = drop_inflight_sampled_tail(req, owned_kv_len)
    checkpoint = checkpoint and not req.skip_radix_cache_insert
    if checkpoint:
        # A tree that takes over component state (mamba) must see the request
        # finished, or the insert forks the state and the slot leaks.
        assert req.finished() or not tree_cache.supports_mamba(), (
            f"releasing unfinished request {req.rid} into a mamba tree"
        )
        # The fill-id array lags output_ids until the next prepare_for_decode.
        req.refresh_fill_ids()
        tree_cache.checkpoint(req, up_to=owned_kv_len)
    if req.kv_rotation_base is not None and req.last_node is not None:
        # The frees below type the row's pages by this base, so it must still
        # be the base of the chain the row sits on (host-only check).
        node_base = tree_cache.rotation_base_of(req.last_node)
        assert node_base is None or node_base == req.kv_rotation_base, (
            f"req.kv_rotation_base ({req.kv_rotation_base}) out of sync with "
            f"req.last_node rotation base ({node_base})"
        )
    # The protected prefix is not this req's to free.
    tree_cache.free_kv_row(
        req.kv,
        [(req.kv.cache_protected_len, owned_kv_len)],
        rotation_base=req.kv_rotation_base,
    )
    tree_cache.unlock(req.lock)
    req.lock = None
    _release_overallocated_kv_indices(
        req, owned_kv_len, req.kv.kv_allocated_len, tree_cache
    )
    tree_cache.on_release(req, checkpointed=checkpoint)

    kv_storage_of(
        tree_cache.req_to_token_pool, tree_cache.token_to_kv_pool_allocator
    ).release_row(req)
    req.kv.mark_kv_released()


def drop_inflight_sampled_tail(req: Req, kv_len: int) -> int:
    """Under the overlap scheduler, a request that stops on its last sampled
    token still runs one more decode row, which forwards that token; so does a
    length finish in a loop that does not skip a finishing decode (PD decode).
    Without overlap its KV is never computed and the next turn prefills it.
    Leave it out of what the request keeps, so later turns read the same KV
    under either scheduler. Spec decoding commits whole
    verified runs and keeps its own. Callers check trims_inflight_sampled_tail."""
    if (
        not req.finished_len
        or req.finished_len != len(req.output_ids)
        or kv_len != len(req.origin_input_ids) + req.finished_len
        or get_spec().speculative_algorithm is not None
    ):
        return kv_len
    return kv_len - 1


def trims_inflight_sampled_tail(tree_cache: BasePrefixCache) -> bool:
    """Whether release may leave out (and free) the slot the in-flight decode row
    still writes. Not for mamba trees, whose recurrent state cannot give back one
    token, nor for caches whose loads into a freed slot are not ordered behind
    the forward stream."""
    return not tree_cache.supports_mamba() and tree_cache.fences_loads_behind_forward


def _release_overallocated_kv_indices(
    req: Req, start_p: int, end_p: int, tree_cache: BasePrefixCache
) -> None:
    # Logical token alignment width: one allocator page, or a full CP group.
    page_size = tree_cache.logical_page_size
    spec_algo = get_spec().speculative_algorithm

    # strip_thinking_cache intentionally reports output tokens as overallocated
    # so they fall into the free path below (#22373), and so does a prompt-only
    # PD decode radix cache (Req.owned_kv_len).
    if (
        spec_algo is None
        and not get_serving().strip_thinking_cache
        and not get_disagg().disaggregation_decode_radix_cache_prompt_only
    ):
        # A stop landing before the last committed token does the same, via
        # effective_kv_committed_len(), and so does a finish whose last token the
        # overlap scheduler's next decode row forwarded (drop_inflight_sampled_tail
        # then starts the free one token early).
        finished_end = (
            None
            if req.finished_len is None
            else len(req.origin_input_ids) + req.finished_len
        )
        assert (
            start_p == end_p
            or (finished_end is not None and finished_end < req.kv.kv_committed_len)
            or (finished_end == req.kv.kv_committed_len and start_p == finished_end - 1)
        ), (
            f"Unexpected overallocated KV cache, {req.kv.kv_committed_len=}, {req.kv.kv_allocated_len=}"
        )

    # Align to the ALLOCATOR's page, which under DCP is wider than the kernel
    # page: paged free() releases the whole page containing any freed index, so
    # a boundary aligned only to the kernel page could free a widened page whose
    # head rows are still live.
    if page_size > 1:
        start_p = ceil_align(start_p, page_size)

    if start_p < end_p:
        # start_p is aligned to the allocator's page above, so it never shares a
        # page with the tail free_kv_row in this group.
        tree_cache.free_kv_row(
            req.kv, [(start_p, end_p)], rotation_base=req.kv_rotation_base
        )


def available_and_evictable_str(tree_cache: BasePrefixCache) -> str:
    return tree_cache.available_and_evictable_str()
