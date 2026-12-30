"""HiCache integration mixins for the decode side of PD disaggregation"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, List, Optional

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestOutcome,
    InitLoadBackParams,
    MatchPrefixParams,
    TreeLock,
)
from sglang.srt.mem_cache.common import _req_radix_key

if TYPE_CHECKING:
    from sglang.srt.disaggregation.decode import DecodeRequest
    from sglang.srt.managers.req import Req

logger = logging.getLogger(__name__)


@dataclass
class DecodePrefixMatch:
    prefix_indices: torch.Tensor
    l2_host_hit_length: int
    l3_storage_hit_length: int
    last_device_node: Any
    last_host_node: Any = None
    prefetch_registered: bool = False
    # Where the L2 span ends, and the host pin on it from admission until
    # load-back takes the span over.
    best_match_node: Any = None
    host_lock: Optional[TreeLock] = None

    @property
    def l1_prefix_len(self) -> int:
        return len(self.prefix_indices)

    @property
    def decode_prefix_len(self) -> int:
        return self.l1_prefix_len + self.l2_host_hit_length + self.l3_storage_hit_length

    @property
    def needs_local_restore(self) -> bool:
        return self.decode_prefix_len > self.l1_prefix_len

    @property
    def restore_token_count(self) -> int:
        """Number of tokens that need L2/L3 load_back to device."""
        return self.decode_prefix_len - self.l1_prefix_len


def restore_span_len(tree_cache, req: Req, result: Any) -> int:
    """Tokens from the device anchor to the matched node, where a restore ends.

    ``host_hit_length`` counts the ones with a host copy. A page past the anchor
    can also be on the device alone: splitting a leaf leaves its recurrent
    checkpoint on the tail, so under write_back the head stays resident without
    a state to anchor at."""
    if result.host_hit_length <= 0:
        return result.host_hit_length
    path = tree_cache.tree_core.collect_path_info([result.best_match_node])[0]
    matched_len = path[-1].path_end if path else 0
    return max(result.host_hit_length, matched_len - req.prefix_len)


def lock_matched_prefix(tree_cache, req: Req, result: Any) -> Optional[TreeLock]:
    """Lock the device pages the match relies on: also those past the anchor when
    one of them has no host copy to restore from."""
    if restore_span_len(tree_cache, req, result) > result.host_hit_length:
        return tree_cache.lock(result.best_match_node)
    return tree_cache.lock(result.last_device_node)


def pin_promised_host_prefix(tree_cache, prefix_match) -> None:
    """Pin the L2 span of an admitted request, before anything is evicted for it.

    A write_back backup into a full host pool takes the matched leaf with it,
    and the prefill is promised these tokens. A request that finds no room
    evicts nothing and rematches next tick, so it takes no pin."""
    if prefix_match is not None and prefix_match.l2_host_hit_length > 0:
        prefix_match.host_lock = tree_cache.host_lock(prefix_match.best_match_node)


def release_promised_host_prefix(tree_cache, prefix_match) -> None:
    """Drop the pin the match took on the promised L2 anchor, once."""
    if prefix_match is not None and prefix_match.host_lock is not None:
        tree_cache.host_unlock(prefix_match.host_lock)
        prefix_match.host_lock = None


class HiCacheRestoreResult(Enum):
    """Outcome of one tick of the HiCache local-restore state machine."""

    PENDING = "pending"
    READY = "ready"
    FAILED = "failed"


def _bigram_boundary_tokens(tree_cache) -> int:
    # An EAGLE tree keys N bigrams with N + 1 token ids; prefix lengths count bigrams.
    return int(tree_cache.tree_core.is_eagle)


class DecodeHiCachePreallocMixin:
    """HiCache hooks for ``DecodePreallocQueue``: issue prefetch + reserve tokens."""

    def _take_whole_promised_prefix(self) -> None:
        """Let a load-back run however few tokens it moves.

        Admission promises the prefill the whole L1 + L2 prefix, so the host
        part has to reach the device whatever its size. The cache's default
        size gate refuses a short one, and the restore then fails the request
        after the prefill has already computed its prompt.
        """
        if self.scheduler.enable_decode_hicache:
            self.tree_cache.load_back_threshold = 1

    def _build_decode_prefix_match(
        self, req: Req, result: Any, *, max_prefix_len: Optional[int] = None
    ) -> DecodePrefixMatch:
        """Convert a ``match_kv_cache`` result into ``DecodePrefixMatch``.

        Performs the optional L3 storage hit length query when decode-side
        HiCache is enabled and the last host node is backed up.
        """
        prefix_indices = self.tree_cache.prefix_device_indices(req)
        l1_prefix_len = len(prefix_indices)
        l2_host_hit_length = restore_span_len(self.tree_cache, req, result)

        l3_storage_hit_length = 0
        last_host_node = None
        if self.scheduler.enable_decode_hicache and self.tree_cache.enable_storage:
            last_host_node = result.last_host_node
            if self.tree_cache.is_backuped(last_host_node) or self.tree_cache.is_root(
                last_host_node
            ):
                matched_len = l1_prefix_len + l2_host_hit_length
                suffix_tokens = req.origin_input_ids[matched_len:max_prefix_len]
                last_hash = self.tree_cache.get_last_hash_value(last_host_node)
                prefix_keys = (
                    self.tree_cache.get_prefix_hash_values(last_host_node)
                    if self.tree_cache.hicache_storage_pass_prefix_keys
                    else None
                )
                l3_storage_hit_length = self.tree_cache.query_storage_hit_length(
                    result.last_host_node,
                    suffix_tokens,
                    last_hash,
                    prefix_keys,
                    extra_key=req.extra_key,
                    cache_salt=req.cache_salt,
                    kv_hints=req.kv_hints,
                    # Only a namespaced binding reads the matched prefix.
                    matched_prefix_tokens=(
                        req.origin_input_ids[:matched_len]
                        if (req.extra_key is not None or req.cache_salt is not None)
                        and self.tree_cache.forwards_kv_hint_actions(req.kv_hints)
                        else None
                    ),
                )

        return DecodePrefixMatch(
            prefix_indices=prefix_indices,
            l2_host_hit_length=l2_host_hit_length,
            l3_storage_hit_length=l3_storage_hit_length,
            last_device_node=result.last_device_node,
            last_host_node=(
                result.last_host_node if l3_storage_hit_length > 0 else None
            ),
            best_match_node=(
                result.best_match_node if l2_host_hit_length > 0 else None
            ),
        )

    def _start_hicache_prefetch(
        self, req: Req, prefix_match: Optional[DecodePrefixMatch]
    ) -> None:
        """Issue L3 storage prefetch after admission succeeds.

        Clears the L3 span unless the prefetch was taken, so prefill is never
        promised tokens nothing will load.
        """
        if (
            prefix_match is None
            or prefix_match.l3_storage_hit_length <= 0
            or prefix_match.last_host_node is None
        ):
            return
        try:
            matched_len = prefix_match.l1_prefix_len + prefix_match.l2_host_hit_length
            last_hash = self.tree_cache.get_last_hash_value(prefix_match.last_host_node)
            prefix_keys = (
                self.tree_cache.get_prefix_hash_values(prefix_match.last_host_node)
                if self.tree_cache.hicache_storage_pass_prefix_keys
                else None
            )
            # Same span as the prefill scheduler: the queried hit end, plus the
            # bigram boundary token, with no second storage query.
            ticketed = self.tree_cache.prefetch_from_storage(
                req.cache_request_handle,
                prefix_match.last_host_node,
                req.origin_input_ids[matched_len:],
                last_hash,
                prefix_keys,
                matched_prefix_tokens=req.origin_input_ids[:matched_len],
                extra_key=req.extra_key,
                cache_salt=req.cache_salt,
                storage_hit_end=matched_len + prefix_match.l3_storage_hit_length,
                kv_hints=req.kv_hints,
                request_cache_salt=req._user_cache_salt,
            )
            prefix_match.prefetch_registered = self.tree_cache.has_ongoing_prefetch(
                req.cache_request_handle
            )
            if not (prefix_match.prefetch_registered or ticketed):
                # Declined (below prefetch_threshold or rate limited): nothing loads.
                prefix_match.l3_storage_hit_length = 0
        except Exception as e:
            logger.warning(
                "HiCache L3 prefetch failed for rid=%s: %s; falling back to L2-only LoadingBack",
                req.rid,
                e,
            )
            prefix_match.l3_storage_hit_length = 0
            prefix_match.prefetch_registered = False

    def _hicache_pending_restore_tokens(self) -> int:
        """Total device tokens reserved for pending HiCache L2/L3 load_back."""
        if not self.scheduler.enable_decode_hicache:
            return 0
        return sum(
            dr.prefix_match.restore_token_count
            for dr in self.transfer_queue.queue.items()
            if dr.prefix_match is not None and dr.hicache_restore_lock is None
        )


class HiCacheRestoreGatedKVReceiver:
    """Wraps a kv_receiver so the HiCache restore outcome enters the KV poll."""

    def __init__(self, decode_req: DecodeRequest):
        self.decode_req = decode_req

    def poll(self) -> KVPoll:
        poll = self.decode_req.kv_receiver.poll()
        if poll == KVPoll.Success:
            restore_status = self.decode_req.hicache_restore_status
            if restore_status == HiCacheRestoreResult.PENDING:
                return KVPoll.Transferring
            if restore_status == HiCacheRestoreResult.FAILED:
                return KVPoll.Failed
        return poll


class DecodeHiCacheTransferMixin:
    """HiCache hooks for ``DecodeTransferQueue``: drive restore state machine."""

    def _clean_hicache_prefetch_resources(self, decode_req: DecodeRequest) -> None:
        release_promised_host_prefix(self.tree_cache, decode_req.prefix_match)
        if (
            decode_req.prefix_match is not None
            and decode_req.prefix_match.prefetch_registered
        ):
            self.tree_cache.finish(
                decode_req.req.cache_request_handle, CacheRequestOutcome.ABORT
            )
        self.tree_cache.unlock(decode_req.hicache_restore_lock)
        decode_req.hicache_restore_lock = None

    def _try_hicache_queue_load_back(self, dr: DecodeRequest) -> bool:
        """Prepare the promised prefix and hold its lock until commit/abort.

        On success, ``dr.hicache_restore_lock`` and ``hicache_restored_kv_indices``
        are populated; the lock is held until commit/abort. Device-visible indices
        can still have DMA in flight, so readiness is decided by the load-back
        event even when this request queues no copy.
        """
        pm = dr.prefix_match

        # Wait for L3 -> L2 prefetch to drain (skip when no L3 hit).
        if pm.l3_storage_hit_length > 0:
            if not self.tree_cache.check_prefetch_progress(dr.req.cache_request_handle):
                return False

        # The transfer suffix is already allocated: rematch only promised tokens,
        # without overwriting the request's preallocation state or lock receipt.
        rematch_token_len = pm.decode_prefix_len + _bigram_boundary_tokens(
            self.tree_cache
        )
        rematch = self.tree_cache.match_prefix(
            MatchPrefixParams(
                key=_req_radix_key(
                    self.tree_cache,
                    dr.req,
                    dr.req.origin_input_ids,
                    rematch_token_len,
                ),
                cow_mamba=False,
                req=dr.req,
            )
        )
        owned_node = dr.req.last_node
        load_back_refusals = dr.req.load_back_refusals
        try:
            dr.req.last_node = rematch.last_device_node
            load_back = self.tree_cache.init_load_back(
                InitLoadBackParams(
                    best_match_node=rematch.best_match_node,
                    host_hit_length=rematch.host_hit_length,
                    req=dr.req,
                    # Prefill writes this request's state slot and nothing
                    # orders the two writes, so the restore takes the cache's
                    # copy of the prefix checkpoint and leaves the slot alone.
                    load_request_state=False,
                )
            )
        finally:
            dr.req.last_node = owned_node
        if load_back is None and dr.req.load_back_refusals == load_back_refusals:
            # A deferred load did not refuse admission; retry next tick.
            return False
        # Consume the L3 span only once load-back is queued, not on deferred retries.
        if load_back is not None and pm.l3_storage_hit_length > 0:
            dr.req.storage_hit_length, dr.req.storage_hit_start = (
                self.tree_cache.pop_prefetch_loaded_span(dr.req.cache_request_handle)
            )
        loaded_len, restored_node = load_back or (0, None)
        # Failback: total coverage < required prefix means device alloc likely failed.
        if (
            load_back is None
            or rematch.device_prefix_len + loaded_len < pm.decode_prefix_len
        ):
            logger.warning(
                "HiCache load_back failed for rid=%s: device_indices=%d, "
                "new_indices=%d, expected decode_prefix_len=%d (l1=%d, l2=%d, l3=%d)",
                dr.req.rid,
                rematch.device_prefix_len,
                loaded_len,
                pm.decode_prefix_len,
                pm.l1_prefix_len,
                pm.l2_host_hit_length,
                pm.l3_storage_hit_length,
            )
            dr.hicache_restore_status = HiCacheRestoreResult.FAILED
            return False

        # The load published its span: the restored path holds the whole prefix.
        dr.req.host_loaded_length = max(
            0, pm.decode_prefix_len - rematch.device_prefix_len
        )
        dr.hicache_restored_kv_indices = self.tree_cache.path_device_indices(
            restored_node
        )[pm.l1_prefix_len : pm.decode_prefix_len]
        dr.hicache_restore_lock = self.tree_cache.lock(restored_node)
        # The restored path holds the span now, and the load's own host anchor
        # covers the copy still in flight.
        release_promised_host_prefix(self.tree_cache, pm)

        return True

    def _process_hicache_local_restores(self, decode_reqs: List[DecodeRequest]) -> None:
        if not hasattr(self.tree_cache, "is_load_back_event_done"):
            return

        # L1 followers can see indices published before the restoring DMA ends.
        active = [
            dr
            for dr in decode_reqs
            if dr.hicache_restore_status == HiCacheRestoreResult.PENDING
        ]
        if not active:
            return

        # Poll each local event once; transfer polling synchronizes request readiness.
        done = {
            index: self.tree_cache.is_load_back_event_done(index)
            for index in sorted({dr.hicache_load_consumer_index for dr in active})
            if index >= 0
        }
        for dr in active:
            if done.get(dr.hicache_load_consumer_index, False):
                dr.hicache_restore_status = HiCacheRestoreResult.READY

        # Phase B: queue new load_back ops if the next slot is free on every rank.
        if not self.tree_cache.has_free_load_back_slot():
            return
        queued = [
            dr
            for dr in active
            if dr.hicache_restore_status == HiCacheRestoreResult.PENDING
            and dr.hicache_load_consumer_index < 0
            and (
                dr.prefix_match is None
                or not dr.prefix_match.needs_local_restore
                or self._try_hicache_queue_load_back(dr)
            )
        ]
        if not queued:
            return

        counter = self.tree_cache.cache_controller.layer_done_counter
        consumer_index = self.tree_cache.ready_to_load_host_cache()
        if consumer_index < 0:
            # No new copy: earlier copies on the load stream still protect L1 hits.
            consumer_index = counter.producer_index
        ready = self.tree_cache.is_load_back_event_done(consumer_index)
        for dr in queued:
            dr.hicache_load_consumer_index = consumer_index
            if ready:
                dr.hicache_restore_status = HiCacheRestoreResult.READY

    def _commit_hicache_local_restore_to_req(self, decode_req: DecodeRequest) -> None:
        prefix_match = decode_req.prefix_match
        if prefix_match is None:
            return
        release_promised_host_prefix(self.tree_cache, prefix_match)
        if not prefix_match.needs_local_restore:
            return

        req = decode_req.req
        restore_lock = decode_req.hicache_restore_lock
        assert restore_lock is not None
        self.tree_cache.unlock(req.lock)

        self.tree_cache.req_to_token_pool.write(
            (
                decode_req.req.kv.req_pool_idx,
                slice(prefix_match.l1_prefix_len, prefix_match.decode_prefix_len),
            ),
            decode_req.hicache_restored_kv_indices,
        )
        req.prefix_len = prefix_match.decode_prefix_len
        req.last_node = restore_lock.node
        req.lock = restore_lock
        # Prevent abort cleanup from releasing the transferred lock.
        decode_req.hicache_restore_lock = None
