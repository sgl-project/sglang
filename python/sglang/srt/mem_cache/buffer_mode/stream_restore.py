"""Chunked streaming for oversized buffer-mode L3 storage restores.

When a storage hit exceeds an empty host bounce arena, this module streams
intermediate FULL-KV chunks through the bounce pool onto device and finishes
with a final staged chunk carrying any trailing sidecars (SWA window, Mamba).

H2D visibility invariant: an intermediate chunk is never inserted into the
device radix tree until its H2D copy completes (`finish_load_back`, called
after `ack.finish_event.synchronize()`). While H2D is in flight the previous
anchor stays pinned and the chunk's device slots remain private to the
in-flight load-back, so neither a `best_effort` request nor a concurrent
shared-prefix request can read un-copied rows. `_try_launch_load` also defers
while `cc.load_queue` is non-empty so `cc.start_loading()` never drains
unrelated admission loads queued for a forward batch.
"""

from __future__ import annotations

import logging
from array import array
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, InsertParams
from sglang.srt.mem_cache.events import slice_mm_routing_spans
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    PrefetchOperation as HybridPrefetchOperation,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
from sglang.srt.multimodal.cache.prefix_identity import MediaPrefixIdentity

if TYPE_CHECKING:
    from sglang.srt.mem_cache.buffer_mode.pipeline import (
        BufferModePipeline,
        _OngoingBufferLoadBack,
    )
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        PrefetchOperation,
    )
    from sglang.srt.mem_cache.unified_radix_cache import _OngoingPrefetch

logger = logging.getLogger(__name__)


class StreamPrefetchState(msgspec.Struct):
    """Per-request state for an oversized buffer-mode storage hit streamed in chunks."""

    request: CacheRequestHandle
    stream_storage_start: int
    total_hit_tokens: int
    requested_tokens: int
    materialized_tokens: int
    all_hashes: list[str]
    remaining_hashes: list[str]
    next_prefix_keys: Optional[list[str]]
    remaining_key: RadixKey
    remaining_tokens: int
    tail_comp_xfers: dict[ComponentType, list[PoolTransfer]]
    tail_sidecar_xfers: list[PoolTransfer]
    storage_read_metadata: Optional[dict]
    kv_event_metadata: Optional[dict] = None
    media_identity: MediaPrefixIdentity = MediaPrefixIdentity()
    mm_routing_spans: tuple[tuple[int, int, str], ...] = ()
    in_flight_is_intermediate: bool = True


class PendingStreamLoad(msgspec.Struct):
    """A completed intermediate chunk awaiting a free load-back slot, empty
    admission load queue, or device KV capacity before H2D launch."""

    request: CacheRequestHandle
    key_tokens: array
    extra_key: Optional[str]
    cache_salt: Optional[str]
    request_cache_salt: str | None | msgspec.UnsetType
    matched_len: int
    num_tokens: int
    occupied_tokens: int
    host_indices: torch.Tensor
    aux_xfers: list[PoolTransfer]
    hash_values: list[str]
    operation_id: int
    media_identity: MediaPrefixIdentity = MediaPrefixIdentity()
    mm_routing_spans: tuple[tuple[int, int, str], ...] = ()
    defers: int = 0


class InFlightStreamMeta(msgspec.Struct):
    """Device-publication metadata carried across an intermediate chunk's H2D.

    Consumed in `finish_load_back` once the copy event has synchronized so the
    chunk becomes visible in the radix tree only after its rows are populated.
    """

    stream: StreamPrefetchState
    key_tokens: array
    extra_key: Optional[str]
    cache_salt: Optional[str]
    request_cache_salt: str | None | msgspec.UnsetType
    matched_len: int
    chunk_end: int
    rotation_base: Optional[int]
    media_identity: MediaPrefixIdentity = MediaPrefixIdentity()
    mm_routing_spans: tuple[tuple[int, int, str], ...] = ()


class BufferStreamRestore:
    """Manages chunked streaming restores on behalf of `BufferModePipeline`."""

    def __init__(self, pipeline: BufferModePipeline) -> None:
        self._pipeline = pipeline
        self._states: dict[CacheRequestHandle, StreamPrefetchState] = {}
        self._pending_loads: deque[PendingStreamLoad] = deque()

    # ---- state queries ----

    def is_idle(self) -> bool:
        return not self._states and not self._pending_loads

    def has_active(self, request: CacheRequestHandle) -> bool:
        return request in self._states

    def active_requests(self) -> tuple[CacheRequestHandle, ...]:
        return tuple(self._states)

    def requested_tokens(self, request: CacheRequestHandle) -> int:
        return self._states[request].requested_tokens

    def has_pending_loads(self) -> bool:
        return bool(self._pending_loads)

    def materialized_tokens(self, request: CacheRequestHandle) -> int:
        stream = self._states.get(request)
        return stream.materialized_tokens if stream is not None else 0

    def holds_staging(self, request: CacheRequestHandle) -> bool:
        return any(p.request == request for p in self._pending_loads) or any(
            lb.stream_meta is not None and lb.request == request
            for lb in self._pipeline.ongoing_buffer_load_back.values()
        )

    def waiting_span(self, request: CacheRequestHandle) -> Optional[tuple[int, int]]:
        stream = self._states.get(request)
        if stream is None:
            return None
        return (
            stream.stream_storage_start,
            stream.stream_storage_start + stream.total_hit_tokens,
        )

    def mark_final_in_flight(self, request: CacheRequestHandle) -> None:
        stream = self._states.get(request)
        if stream is not None:
            stream.in_flight_is_intermediate = False

    def pop_state(self, request: CacheRequestHandle) -> Optional[StreamPrefetchState]:
        return self._states.pop(request, None)

    # ---- shared cleanup & accounting helpers ----

    @staticmethod
    def _clone_unallocated_transfer(transfer: PoolTransfer) -> PoolTransfer:
        return replace(
            transfer,
            host_indices=None,
            device_indices=None,
            keys=list(transfer.keys) if transfer.keys is not None else None,
        )

    @staticmethod
    def has_trailing_sidecars(stream: StreamPrefetchState) -> bool:
        return bool(stream.tail_comp_xfers) or any(
            t.indices_from_pool != PoolName.KV for t in stream.tail_sidecar_xfers
        )

    def report_materialized_prefix(
        self,
        request: CacheRequestHandle,
        stream: Optional[StreamPrefetchState],
        *,
        device_covered: bool = False,
    ) -> None:
        """A hybrid prefix is usable only if a joint match covers its sidecars."""
        cache = self._pipeline._cache
        if (
            stream is not None
            and stream.materialized_tokens > 0
            and (device_covered or not self.has_trailing_sidecars(stream))
        ):
            cache.prefetch_loaded_tokens_by_reqid[request] = stream.materialized_tokens
            cache.prefetch_loaded_storage_start_by_reqid[request] = (
                stream.stream_storage_start
            )
        else:
            cache.prefetch_loaded_tokens_by_reqid[request] = 0
            cache.prefetch_loaded_storage_start_by_reqid.pop(request, None)

    def _release_pending_bounce(self, pending: PendingStreamLoad) -> None:
        pipeline = self._pipeline
        pipeline.release_anchor_lock(pending.request)
        pipeline._free_staging_now(pending.host_indices, pending.aux_xfers)
        pipeline._cache.cache_controller.prefetch_tokens_occupied -= (
            pending.occupied_tokens
        )

    def _drop_pending_chunk(
        self,
        pending: PendingStreamLoad,
        *,
        reason: str,
        refetch: bool = False,
        report_materialized: bool = False,
    ) -> None:
        cache = self._pipeline._cache
        stream = self._states.pop(pending.request, None)
        self._release_pending_bounce(pending)
        cache._finish_storage_prefetch(
            pending.request, fulfilled_tokens=0, reason=reason
        )
        if report_materialized:
            self.report_materialized_prefix(pending.request, stream)
        if refetch and stream is not None:
            cache.storage_prefetch_retries.refetch(
                pending.request.rid,
                stream.stream_storage_start + stream.total_hit_tokens,
            )

    def _free_device_indices(self, device_indices: torch.Tensor) -> None:
        """Release FULL-only device slots allocated by `cc.load`."""
        if device_indices.numel() == 0:
            return
        cache = self._pipeline._cache
        cc = cache.cache_controller
        if cc.kv_storage is not None:
            _, give_back = cc.kv_storage.owner_load_alloc()
            give_back(device_indices)
            return
        allocator = cc.mem_pool_device_allocator
        full_allocator = (
            allocator.full_attn_allocator if cache.supports_swa() else allocator
        )
        full_allocator.free(device_indices)

    def _build_chunk_key(
        self,
        *,
        key_tokens: array,
        extra_key: Optional[str],
        cache_salt: Optional[str],
        request_cache_salt: str | None | msgspec.UnsetType,
        media_identity: MediaPrefixIdentity,
        mm_routing_spans: tuple[tuple[int, int, str], ...] = (),
    ) -> RadixKey:
        cache = self._pipeline._cache
        return RadixKey(
            key_tokens,
            extra_key=extra_key,
            is_bigram=cache.tree_core.is_eagle,
            cache_salt=cache_salt,
            media_identity=media_identity,
            request_cache_salt=request_cache_salt,
            mm_routing_spans=mm_routing_spans,
        )

    # ---- planning & staging ----

    @staticmethod
    def can_stream(operation: PrefetchOperation) -> bool:
        """KV + KV-derived pools and trailing-page sidecars (SWA/Mamba) can
        stream chunk-by-chunk; non-trailing independent pools cannot."""
        for transfer in operation.pool_transfers or ():
            if transfer.indices_from_pool == PoolName.KV:
                continue
            if transfer.hit_policy != PoolHitPolicy.TRAILING_PAGES:
                return False
        return True

    def plan_chunk_tokens(
        self,
        operation: PrefetchOperation,
        hit_tokens: int,
        write_staging_fraction: float,
    ) -> int:
        """Return page-aligned FULL token count for the next intermediate chunk
        of an oversized hit, or 0 if streaming cannot fit an empty host arena."""
        if hit_tokens <= 0 or not self.can_stream(operation):
            return 0
        cache = self._pipeline._cache
        cc = cache.cache_controller
        page_size = cache.page_size
        hit_pages = hit_tokens // page_size
        if hit_pages <= 0 or not cc.can_fit_prefetch_host_buffers(operation, page_size):
            return 0

        kv_derived = [
            self._clone_unallocated_transfer(t)
            for t in (operation.pool_transfers or ())
            if t.indices_from_pool == PoolName.KV
        ]
        kv_probe_op = HybridPrefetchOperation(
            operation.handle,
            operation.token_ids,
            operation.last_hash,
            prefix_keys=operation.prefix_keys,
            pool_transfers=kv_derived or None,
        )
        if not cc.can_fit_prefetch_host_buffers(kv_probe_op, page_size):
            return 0

        max_kv_only = self._max_fitting_pages(kv_probe_op, hit_pages) * page_size
        max_final = self._max_fitting_pages(operation, hit_pages) * page_size
        usable_kv = (
            int(max_kv_only * (1.0 - write_staging_fraction)) // page_size * page_size
        )
        max_chunk = max(page_size, min(max_kv_only, usable_kv))
        target_final = min(max_final, max_chunk)
        chunk_tokens = min(max_chunk, hit_tokens - target_final)
        return chunk_tokens if chunk_tokens >= page_size else 0

    def _max_fitting_pages(self, op: PrefetchOperation, max_pages: int) -> int:
        cache = self._pipeline._cache
        cc = cache.cache_controller
        page_size = cache.page_size
        low, high = 1, max_pages
        while low < high:
            mid = (low + high + 1) // 2
            if cc.can_fit_prefetch_host_buffers(op, mid * page_size):
                low = mid
            else:
                high = mid - 1
        return low

    def allocate_and_queue_chunk(
        self,
        operation: PrefetchOperation,
        info: _OngoingPrefetch,
        hit_tokens: int,
        aux_hit_tokens: int,
        chunk_tokens: int,
    ) -> bool:
        """Allocate and launch one intermediate KV-only chunk without mutating
        ``operation`` until staging allocation succeeds."""
        pipeline = self._pipeline
        cache = pipeline._cache
        cc = cache.cache_controller
        page_size = cache.page_size
        request = operation.handle

        kv_derived = [
            self._clone_unallocated_transfer(t)
            for t in (operation.pool_transfers or ())
            if t.indices_from_pool == PoolName.KV
        ]
        probe_op = HybridPrefetchOperation(
            request,
            operation.token_ids,
            operation.last_hash,
            prefix_keys=operation.prefix_keys,
            pool_transfers=kv_derived or None,
        )
        host_indices, alloc_len = pipeline._allocate_prefetch_host_indices(
            probe_op, chunk_tokens
        )
        if host_indices is None:
            return pipeline._defer_prefetch_for_host_capacity(
                request, max(alloc_len, aux_hit_tokens)
            )

        chunk_pages = chunk_tokens // page_size
        chunk_hashes = list(operation.hash_value[:chunk_pages])
        remaining_hashes = list(operation.hash_value[chunk_pages:])
        next_prefix_keys = cc.extend_storage_prefix(operation.prefix_keys, chunk_hashes)

        old_key = info.prefetch_key
        chunk_raw_len = chunk_tokens + int(old_key.is_bigram)
        old_spans = () if old_key.is_bigram else old_key.mm_routing_spans
        chunk_key = RadixKey(
            old_key.raw_token_ids()[:chunk_raw_len],
            extra_key=old_key.extra_key,
            is_bigram=old_key.is_bigram,
            cache_salt=old_key.cache_salt,
            media_identity=old_key.media_identity.slice(0, chunk_raw_len),
            request_cache_salt=old_key.request_cache_salt,
            mm_routing_spans=slice_mm_routing_spans(old_spans, 0, chunk_tokens),
        )
        remaining_key = RadixKey(
            old_key.raw_token_ids()[chunk_tokens:],
            extra_key=old_key.extra_key,
            is_bigram=old_key.is_bigram,
            cache_salt=old_key.cache_salt,
            media_identity=old_key.media_identity.slice(
                chunk_tokens, old_key._raw_len()
            ),
            request_cache_salt=old_key.request_cache_salt,
            mm_routing_spans=slice_mm_routing_spans(
                old_spans, chunk_tokens, old_key._raw_len()
            ),
        )
        remaining_tokens = hit_tokens - chunk_tokens
        self._record_stream_state(
            request=request,
            operation=operation,
            info=info,
            hit_tokens=hit_tokens,
            remaining_hashes=remaining_hashes,
            next_prefix_keys=next_prefix_keys,
            remaining_key=remaining_key,
            remaining_tokens=remaining_tokens,
        )

        operation.pool_transfers = kv_derived or None
        operation.pool_transfers_done = not bool(operation.pool_transfers)
        operation.sidecar_hash_values = None
        operation.sidecar_hit_pages = 0
        operation.hash_value = chunk_hashes
        chunk_info = info._replace(prefetch_key=chunk_key, comp_xfers={})
        pipeline._queue_prefetch(
            operation,
            chunk_info,
            chunk_tokens,
            host_indices,
            alloc_len,
            span_tokens=chunk_tokens,
        )
        return True

    def _record_stream_state(
        self,
        *,
        request: CacheRequestHandle,
        operation: PrefetchOperation,
        info: _OngoingPrefetch,
        hit_tokens: int,
        remaining_hashes: list[str],
        next_prefix_keys: Optional[list[str]],
        remaining_key: RadixKey,
        remaining_tokens: int,
    ) -> None:
        existing = self._states.get(request)
        if existing is not None:
            existing.remaining_hashes = remaining_hashes
            existing.next_prefix_keys = next_prefix_keys
            existing.remaining_key = remaining_key
            existing.remaining_tokens = remaining_tokens
            existing.in_flight_is_intermediate = True
            return

        prefix_ctx = self._pipeline._prefetch_prefix_ctx.get(request)
        media_identity = (
            prefix_ctx[3] if prefix_ctx is not None else MediaPrefixIdentity()
        )
        routing_spans = getattr(self._pipeline, "_prefetch_routing_spans", {}).get(
            request, ()
        )
        self._states[request] = StreamPrefetchState(
            request=request,
            stream_storage_start=operation.storage_start,
            total_hit_tokens=hit_tokens,
            requested_tokens=operation.stats_requested_tokens,
            materialized_tokens=0,
            all_hashes=list(operation.sidecar_hash_values or operation.hash_value),
            remaining_hashes=remaining_hashes,
            next_prefix_keys=next_prefix_keys,
            remaining_key=remaining_key,
            remaining_tokens=remaining_tokens,
            tail_comp_xfers={
                ct: [self._clone_unallocated_transfer(t) for t in xfers]
                for ct, xfers in info.comp_xfers.items()
            },
            tail_sidecar_xfers=[
                self._clone_unallocated_transfer(t)
                for t in (operation.pool_transfers or ())
                if t.indices_from_pool is not None
            ],
            storage_read_metadata=operation.storage_read_metadata,
            kv_event_metadata=operation.kv_event_metadata,
            media_identity=media_identity,
            mm_routing_spans=routing_spans,
            in_flight_is_intermediate=True,
        )

    def stage_intermediate_chunk(
        self,
        *,
        request: CacheRequestHandle,
        stream: StreamPrefetchState,
        info: _OngoingPrefetch,
        prefix_tokens: Optional[list[int]],
        num_tokens: int,
        hash_value: list[str],
        aux_xfers: list[PoolTransfer],
        occupied_tokens: int,
        media_identity: MediaPrefixIdentity,
        mm_routing_spans: tuple[tuple[int, int, str], ...] = (),
    ) -> bool:
        pipeline = self._pipeline
        cache = pipeline._cache
        operation = info.operation
        expected_tokens = len(info.host_indices)
        chunk_hashes = hash_value[: num_tokens // cache.page_size]
        if chunk_hashes:
            pipeline._record_fetched_beliefs(chunk_hashes, aux_xfers)

        if num_tokens < expected_tokens or prefix_tokens is None:
            return self._handle_short_intermediate_chunk(
                request=request,
                stream=stream,
                info=info,
                prefix_tokens=prefix_tokens,
                num_tokens=num_tokens,
                hash_value=hash_value,
                aux_xfers=aux_xfers,
                occupied_tokens=occupied_tokens,
                media_identity=media_identity,
                mm_routing_spans=mm_routing_spans,
            )

        key = info.prefetch_key
        raw_len = len(prefix_tokens) + num_tokens + int(key.is_bigram)
        pending = PendingStreamLoad(
            request=request,
            key_tokens=array(
                "q",
                prefix_tokens + list(key.token_ids[: num_tokens + int(key.is_bigram)]),
            ),
            extra_key=key.extra_key,
            cache_salt=key.cache_salt,
            request_cache_salt=key.request_cache_salt,
            matched_len=len(prefix_tokens),
            num_tokens=num_tokens,
            occupied_tokens=occupied_tokens,
            host_indices=info.host_indices[:num_tokens],
            aux_xfers=aux_xfers,
            hash_values=chunk_hashes,
            operation_id=operation.id,
            media_identity=media_identity.slice(0, raw_len),
            mm_routing_spans=pipeline._resolve_staged_routing_spans(
                key, len(prefix_tokens), num_tokens, mm_routing_spans
            ),
        )
        if not self._try_launch_load(pending):
            self._pending_loads.append(pending)
        return False

    def _handle_short_intermediate_chunk(
        self,
        *,
        request: CacheRequestHandle,
        stream: StreamPrefetchState,
        info: _OngoingPrefetch,
        prefix_tokens: Optional[list[int]],
        num_tokens: int,
        hash_value: list[str],
        aux_xfers: list[PoolTransfer],
        occupied_tokens: int,
        media_identity: MediaPrefixIdentity,
        mm_routing_spans: tuple[tuple[int, int, str], ...] = (),
    ) -> bool:
        pipeline = self._pipeline
        cache = pipeline._cache
        self._states.pop(request, None)
        reason = "deadline" if info.operation.deadline_expired else "storage_transfer"
        has_trailing = self.has_trailing_sidecars(stream)
        if not has_trailing and num_tokens > 0 and prefix_tokens is not None:
            cache._resolve_storage_prefetch_tokens(
                request, stream.remaining_tokens, reason=reason
            )
            staged = pipeline._build_staged_prefetch(
                request,
                info,
                prefix_tokens,
                num_tokens,
                hash_value,
                aux_xfers,
                occupied_tokens,
                media_identity=media_identity,
                mm_routing_spans=mm_routing_spans,
                stream_loaded_tokens=stream.materialized_tokens,
                stream_storage_start=stream.stream_storage_start,
            )
            assert staged is not None
            pipeline.staged_prefetches[request] = staged
            cache.prefetch_loaded_tokens_by_reqid[request] = (
                staged.stream_loaded_tokens + staged.num_tokens
            )
            cache.prefetch_loaded_storage_start_by_reqid[request] = (
                stream.stream_storage_start
            )
            return True

        cache._finish_storage_prefetch(request, fulfilled_tokens=0, reason=reason)
        pipeline.release_anchor_lock(request)
        pipeline._free_staging_now(info.host_indices[:num_tokens], aux_xfers)
        cache.cache_controller.prefetch_tokens_occupied -= occupied_tokens
        self.report_materialized_prefix(request, stream)
        return True

    # ---- H2D launch (hidden until completion) & post-sync publication ----

    def _validate_pending_anchor(
        self,
        pending: PendingStreamLoad,
        chunk_key: RadixKey,
    ) -> Optional[tuple[int, Optional[int]]]:
        """Validate the live device anchor before H2D launch.

        Returns `(matched_full, rotation_base)` when the chunk should launch
        H2D, or `None` when the pending chunk was already handled (dropped on
        shrink/rotation, or advanced past a sibling-covered span).
        """
        pipeline = self._pipeline
        cache = pipeline._cache
        request = pending.request
        matched_full, anchor_node = pipeline._match_full_device_anchor(chunk_key)
        chunk_end = pending.matched_len + pending.num_tokens

        if matched_full < pending.matched_len:
            logger.warning(
                "HiCache streamed chunk aborted req=%s reason=shrunk "
                "matched=%d now=%d tokens=%d",
                request.rid,
                pending.matched_len,
                matched_full,
                pending.num_tokens,
            )
            self._drop_pending_chunk(pending, reason="shrunk", refetch=True)
            return None

        rotation_base = pipeline._rotation_base_of_bounce(
            pending.host_indices, pending.matched_len
        )
        if (
            rotation_base is not None
            and matched_full > 0
            and cache.tree_core.rotation_base_of(anchor_node) != rotation_base
        ):
            logger.warning(
                "HiCache streamed chunk aborted req=%s reason=rotation "
                "matched=%d tokens=%d",
                request.rid,
                pending.matched_len,
                pending.num_tokens,
            )
            self._drop_pending_chunk(pending, reason="rotation", refetch=True)
            return None

        if matched_full >= chunk_end:
            self._release_pending_bounce(pending)
            cache._resolve_storage_prefetch_tokens(
                request, pending.num_tokens, reason="device_covered"
            )
            self._enqueue_next_chunk(
                request,
                chunk_prefix_tokens=list(pending.key_tokens[:chunk_end]),
                anchor_node_id=anchor_node,
            )
            return None

        return matched_full, rotation_base

    def _try_launch_load(self, pending: PendingStreamLoad) -> bool:
        """Queue and start H2D for one intermediate chunk without publishing it
        to the device tree yet (publication happens in `finish_load_back` after
        the copy event synchronizes)."""
        pipeline = self._pipeline
        cache = pipeline._cache
        cc = cache.cache_controller
        request = pending.request
        stream = self._states.get(request)
        if stream is None:
            self._release_pending_bounce(pending)
            return True

        # Never drain admission loads queued for a forward batch's
        # ready_to_load_host_cache() consumer index.
        if cc.load_queue:
            return False

        chunk_key = self._build_chunk_key(
            key_tokens=pending.key_tokens,
            extra_key=pending.extra_key,
            cache_salt=pending.cache_salt,
            request_cache_salt=pending.request_cache_salt,
            media_identity=pending.media_identity,
        )
        validated = self._validate_pending_anchor(pending, chunk_key)
        if validated is None:
            return True
        matched_full, rotation_base = validated
        chunk_end = pending.matched_len + pending.num_tokens
        trim_tokens = matched_full - pending.matched_len
        load_tokens = pending.num_tokens - trim_tokens
        if not cache.has_free_load_back_slot() or not pipeline._ensure_full_capacity(
            load_tokens
        ):
            return False

        load_back_id = -(pending.operation_id) - 1
        load_xfers = list(pending.aux_xfers)
        device_indices = cc.load(
            host_indices=pending.host_indices[trim_tokens:],
            node_id=load_back_id,
            extra_pools=load_xfers or None,
        )
        if device_indices is None:
            return False

        if trim_tokens > 0:
            cache._resolve_storage_prefetch_tokens(
                request, trim_tokens, reason="device_covered"
            )

        from sglang.srt.mem_cache.buffer_mode.pipeline import _OngoingBufferLoadBack

        pipeline.ongoing_buffer_load_back[load_back_id] = _OngoingBufferLoadBack(
            request=request,
            num_tokens=load_tokens,
            occupied_tokens=pending.occupied_tokens,
            aux_xfers=pending.aux_xfers,
            host_indices=pending.host_indices,
            hash_values=pending.hash_values,
            aux_device_releases=[],
            device_indices=device_indices,
            load_transfers=load_xfers,
            load_contexts=[],
            stream_meta=InFlightStreamMeta(
                stream=stream,
                key_tokens=pending.key_tokens,
                extra_key=pending.extra_key,
                cache_salt=pending.cache_salt,
                request_cache_salt=pending.request_cache_salt,
                matched_len=matched_full,
                chunk_end=chunk_end,
                rotation_base=rotation_base,
                media_identity=pending.media_identity,
                mm_routing_spans=pending.mm_routing_spans,
            ),
        )
        cc.start_loading()
        return True

    def flush_pending_loads(self) -> None:
        """Retry parked intermediate chunks in TP lockstep inside
        `check_hicache_events`."""
        if not self._pending_loads:
            return
        pipeline = self._pipeline
        remaining: deque[PendingStreamLoad] = deque()
        while self._pending_loads:
            pending = self._pending_loads.popleft()
            if self._try_launch_load(pending):
                continue
            pending.defers += 1
            if pending.defers < pipeline.max_staged_admission_defers:
                remaining.append(pending)
                continue
            logger.warning(
                "HiCache streamed chunk dropped after %d device_capacity "
                "deferrals req=%s tokens=%d",
                pending.defers,
                pending.request.rid,
                pending.num_tokens,
            )
            self._drop_pending_chunk(
                pending, reason="device_capacity", report_materialized=True
            )
        self._pending_loads = remaining

    def finish_load_back(self, f: _OngoingBufferLoadBack) -> None:
        """Publish a completed intermediate stream chunk after its H2D copy
        event has synchronized, or free its private device rows if cancelled."""
        pipeline = self._pipeline
        cache = pipeline._cache
        meta = f.stream_meta
        assert meta is not None

        stream = self._states.get(f.request)
        if stream is not meta.stream:
            self._free_device_indices(f.device_indices)
            return

        chunk_key = self._build_chunk_key(
            key_tokens=meta.key_tokens,
            extra_key=meta.extra_key,
            cache_salt=meta.cache_salt,
            request_cache_salt=meta.request_cache_salt,
            media_identity=meta.media_identity,
            mm_routing_spans=meta.mm_routing_spans,
        )
        matched_now, anchor_node = pipeline._match_full_device_anchor(chunk_key)
        if matched_now < meta.matched_len or (
            meta.rotation_base is not None
            and matched_now > 0
            and cache.tree_core.rotation_base_of(anchor_node) != meta.rotation_base
        ):
            reason = "shrunk" if matched_now < meta.matched_len else "rotation"
            self._free_device_indices(f.device_indices)
            self._states.pop(f.request, None)
            pipeline.release_anchor_lock(f.request)
            cache._finish_storage_prefetch(f.request, fulfilled_tokens=0, reason=reason)
            cache.storage_prefetch_retries.refetch(
                f.request.rid, stream.stream_storage_start + stream.total_hit_tokens
            )
            return

        if matched_now >= meta.chunk_end:
            self._free_device_indices(f.device_indices)
            pipeline.release_anchor_lock(f.request)
            cache._resolve_storage_prefetch_tokens(
                f.request, f.num_tokens, reason="device_covered"
            )
            self._enqueue_next_chunk(
                f.request,
                chunk_prefix_tokens=list(meta.key_tokens[: meta.chunk_end]),
                anchor_node_id=anchor_node,
            )
            return

        self._publish_completed_chunk(
            f, stream, meta, chunk_key, matched_now, anchor_node
        )

    def _publish_completed_chunk(
        self,
        f: _OngoingBufferLoadBack,
        stream: StreamPrefetchState,
        meta: InFlightStreamMeta,
        chunk_key: RadixKey,
        matched_now: int,
        anchor_node: NodeId,
    ) -> None:
        pipeline = self._pipeline
        cache = pipeline._cache
        cc = cache.cache_controller
        extra_trim = matched_now - meta.matched_len
        if extra_trim > 0:
            self._free_device_indices(f.device_indices[:extra_trim])
            cache._resolve_storage_prefetch_tokens(
                f.request, extra_trim, reason="device_covered"
            )
            live_device = f.device_indices[extra_trim:]
        else:
            live_device = f.device_indices

        root = cache.root_node_handle(meta.extra_key)
        prefix_indices = cache.tree_core.collect_full_device_indices(anchor_node, root)[
            :matched_now
        ]
        shard_kwargs = (
            {"rotation_base": meta.rotation_base}
            if meta.rotation_base is not None
            else {}
        )
        cache.insert(
            InsertParams(
                key=chunk_key,
                value=torch.cat([prefix_indices, live_device]),
                prev_prefix_len=matched_now,
                component_evicted_seqlens={
                    comp.component_type: meta.chunk_end
                    for comp in pipeline._swa_components()
                },
                allow_missing_mamba=True,
                **shard_kwargs,
            )
        )
        _, chunk_node, _ = cache.tree_core.match_full_device_prefix(chunk_key)
        pipeline.release_anchor_lock(f.request)

        live_tokens = len(live_device)
        cache._resolve_storage_prefetch_tokens(f.request, live_tokens, reason=None)
        stream.materialized_tokens += live_tokens
        logger.info(
            "HiCache streamed chunk committed req=%s filled=%d "
            "materialized=%d remaining=%d occupied=%d locked=%d",
            f.request.rid,
            live_tokens,
            stream.materialized_tokens,
            stream.remaining_tokens,
            cc.prefetch_tokens_occupied,
            pipeline.anchor_locked_tokens_,
        )
        self._enqueue_next_chunk(
            f.request,
            chunk_prefix_tokens=list(meta.key_tokens[: meta.chunk_end]),
            anchor_node_id=chunk_node,
        )

    def _enqueue_next_chunk(
        self,
        request: CacheRequestHandle,
        *,
        chunk_prefix_tokens: list[int],
        anchor_node_id: NodeId,
    ) -> None:
        """Park the remaining tail at the front of `pending_hit_allocs` so the
        same tick's drain launches it next."""
        stream = self._states.get(request)
        if stream is None:
            return
        from sglang.srt.mem_cache.unified_radix_cache import _OngoingPrefetch

        pipeline = self._pipeline
        cache = pipeline._cache
        next_comp_xfers = {
            ct: [self._clone_unallocated_transfer(t) for t in xfers]
            for ct, xfers in stream.tail_comp_xfers.items()
        }
        next_pool_transfers = [t for xfers in next_comp_xfers.values() for t in xfers]
        next_pool_transfers.extend(
            self._clone_unallocated_transfer(t) for t in stream.tail_sidecar_xfers
        )

        next_op = HybridPrefetchOperation(
            request,
            list(stream.remaining_key.token_ids),
            None,
            prefix_keys=(
                list(stream.next_prefix_keys)
                if stream.next_prefix_keys is not None
                else None
            ),
            pool_transfers=next_pool_transfers or None,
            storage_read_metadata=stream.storage_read_metadata,
        )
        next_op.kv_event_metadata = stream.kv_event_metadata
        next_op.storage_start = len(chunk_prefix_tokens)
        next_op.storage_hit_count = stream.remaining_tokens
        next_op.stats_requested_tokens = stream.requested_tokens
        next_op.hash_value = list(stream.remaining_hashes)

        max_trailing_pages = max(
            (
                len(t.keys) if t.keys else 1
                for t in next_pool_transfers
                if t.indices_from_pool != PoolName.KV
                and t.hit_policy == PoolHitPolicy.TRAILING_PAGES
            ),
            default=0,
        )
        if max_trailing_pages > len(stream.remaining_hashes):
            next_op.sidecar_hash_values = list(stream.all_hashes)
            next_op.sidecar_hit_pages = len(stream.all_hashes)

        pipeline.set_prefix_ctx(
            request,
            chunk_prefix_tokens,
            extra_key=stream.remaining_key.extra_key,
            cache_salt=stream.remaining_key.cache_salt,
            media_identity=stream.media_identity,
            mm_routing_spans=stream.mm_routing_spans,
        )
        cache.ongoing_prefetch[request] = _OngoingPrefetch(
            anchor_node_id,
            stream.remaining_key,
            None,
            next_op,
            None,
            next_comp_xfers,
        )
        pipeline.pending_hit_allocs.appendleft(next_op)

    def cancel(
        self, request: CacheRequestHandle, *, reason: Optional[str] = None
    ) -> bool:
        """Abort any active streamed restore for ``request``, freeing parked
        chunks and releasing anchor pins. Any in-flight H2D frees its bounce
        and private device slots cleanly in `finish_load_back` upon ack."""
        stream = self._states.pop(request, None)
        found = stream is not None
        if self._pending_loads:
            kept: deque[PendingStreamLoad] = deque()
            for pending in self._pending_loads:
                if pending.request == request:
                    found = True
                    self._release_pending_bounce(pending)
                else:
                    kept.append(pending)
            self._pending_loads = kept
        if found:
            self._pipeline.release_anchor_lock(request)
        if found and reason is not None:
            self._pipeline._cache._finish_storage_prefetch(
                request, fulfilled_tokens=0, reason=reason
            )
            self.report_materialized_prefix(
                request, stream, device_covered=reason == "device_covered"
            )
        return found
