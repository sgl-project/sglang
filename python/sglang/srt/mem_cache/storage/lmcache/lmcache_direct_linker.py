"""LMCache MP backend for the UnifiedRadixCache external linker."""

from __future__ import annotations

import logging
import time
from collections import OrderedDict, deque
from concurrent.futures import Future
from typing import Any, Optional

import torch
from lmcache.integration.sglang.lmcache_mp_metadata import (
    LMCacheLinkerCollectedPrefix,
    LMCacheLinkerPendingStore,
    LMCacheLinkerQueuedLoad,
    LMCacheLinkerStartedLoadBatch,
    LMCacheLoadOperation,
    LMCacheLookupOperation,
)
from lmcache.integration.sglang.unified_lmcache_mp_connector import (
    UnifiedLMCacheMPConnector,
    pack_token_prefix,
)

from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    UnifiedCacheLinker,
)
from sglang.srt.runtime_context import get_memory, get_parallel
from sglang.srt.utils import get_device_module

logger = logging.getLogger(__name__)
device_module = get_device_module()

_CACHED_PREFIX_LIMIT = 64


class _LookupFuture(Future[list[int]]):
    """Poll an LMCache lookup without blocking the scheduler thread."""

    def __init__(self, linker, rid: str, operation: Any) -> None:
        super().__init__()
        self._linker = linker
        self._rid = rid
        self._operation = operation

    def cancel(self) -> bool:
        if super().done():
            self._linker._discard_completed_lookup(self._rid, self._operation)
            return False
        # No device transfer has started, so the client can retire its session
        # immediately. The server releases any late lookup locks with it.
        self._linker._finish_lookup(self._rid, self._operation)
        del self._linker._lookup_futures[self._rid]
        return super().cancel()

    def done(self) -> bool:
        if not super().done():
            try:
                total_hit = self._linker.connector.poll_lookup(self._operation)
            except Exception:
                logger.exception("LMCache lookup poll failed for rid=%s", self._rid)
                self._complete(None)
            else:
                if total_hit is not None:
                    self._complete(total_hit)
        return super().done()

    def result(self, timeout=None) -> list[int]:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.done():
            if deadline is not None and time.monotonic() >= deadline:
                logger.warning(
                    "LMCache lookup timed out after %gs for rid=%s", timeout, self._rid
                )
                self._complete(None)
                break
            time.sleep(0.001)
        return super().result(timeout=0)

    def _complete(self, total_hit: Optional[int]) -> None:
        if total_hit is None:
            self._linker._finish_lookup(self._rid, self._operation)
            restorable = []
        else:
            restorable = self._linker._consume_lookup_result(
                self._rid, self._operation, total_hit
            )
        del self._linker._lookup_futures[self._rid]
        self.set_result(restorable)


class _LoadFuture(Future[bool]):
    """Adapt an LMCache retrieve operation to the linker Future contract."""

    def __init__(
        self,
        linker: LMCacheDirectLinker,
        operation: LMCacheLoadOperation,
        started_at: float,
    ) -> None:
        super().__init__()
        self._linker = linker
        self._operation = operation
        self._started_at = started_at

    def cancel(self) -> bool:
        # The H2D is already submitted and still owns its destination slots.
        return False

    def done(self) -> bool:
        if not super().done() and self._operation.query():
            self._complete()
        return super().done()

    def result(self, timeout=None) -> bool:
        if not super().done():
            self._operation.future.result(timeout=timeout)
            self._complete()
        return super().result(timeout=0)

    def _complete(self) -> None:
        linker = self._linker
        operation = self._operation
        success = linker.connector.complete_load(operation, synchronize=False)
        elapsed = time.perf_counter() - self._started_at
        if success:
            linker.total_prefetch_tokens += operation.end - operation.local_hit_tokens
            linker.total_prefetch_busy_us += max(1, int(elapsed * 1e6))
            linker.total_prefetch_reqs += 1
        self.set_result(bool(success))


class LMCacheDirectLinker(UnifiedCacheLinker):
    """Connect UnifiedRadixCache device pools to an LMCache MP server."""

    def __init__(
        self,
        server_args,
        params: CacheInitParams,
        *,
        cache,
        extra_config=None,
        forward_stream=None,
    ) -> None:
        if cache.tree_core.is_eagle:
            raise NotImplementedError(
                "The LMCache external linker does not support EAGLE/bigram trees"
            )
        self.cache = cache
        self.forward_stream = forward_stream
        self._mamba_component = cache.components.get(ComponentType.MAMBA)
        if (
            self._mamba_component is not None
            and params.req_to_token_pool.mamba_ckpt_pool is not None
        ):
            raise NotImplementedError(
                "The LMCache external linker does not support int8 Mamba checkpoints"
            )
        tp_group = params.tp_cache_group
        if tp_group is None:
            parallel = get_parallel()
            tp_size, tp_rank = parallel.tp_size, parallel.tp_rank
        else:
            # With DP attention, the cache group belongs to a single DP replica.
            tp_size = torch.distributed.get_world_size(group=tp_group)
            tp_rank = torch.distributed.get_rank(group=tp_group)
        self.connector = UnifiedLMCacheMPConnector(
            config_file=get_memory().lmcache_config_file,
            model_config=model_config_of(server_args),
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_group,
            pp_size=params.pp_size,
            pp_rank=params.pp_rank,
            pp_group=params.pp_cache_group,
            page_size=cache.page_size,
            token_to_kv_pool_allocator=params.token_to_kv_pool_allocator,
            req_to_token_pool=params.req_to_token_pool,
            tree_components=cache.tree_components,
            mamba_component=self._mamba_component,
            sliding_window_size=cache.sliding_window_size,
        )

        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self.pools = {PoolName.KV: kvcache}
        if ComponentType.SWA in cache.tree_components:
            self.pools[PoolName.SWA] = kvcache
        if self._mamba_component is not None:
            self.pools[PoolName.MAMBA] = params.req_to_token_pool.mamba_pool
        self.num_layers = self._resolve_num_layers(kvcache, params.req_to_token_pool)
        self.layer_done_counter = LayerWiseLoadCounter(self.num_layers)

        self._lookups: dict[str, Any] = {}
        self._lookup_futures: dict[str, _LookupFuture] = {}
        self._queued_loads: dict[str, LMCacheLinkerQueuedLoad] = {}
        self._load_batches: dict[int, LMCacheLinkerStartedLoadBatch] = {}
        self._prefetch_futures: dict[str, Future[bool]] = {}
        self._pending_stores: deque[LMCacheLinkerPendingStore] = deque()
        self._completed_stores: deque[bool] = deque()
        self._offload_sequence = 0
        self._cached_prefixes: OrderedDict[
            tuple[int, str | None], LMCacheLinkerCollectedPrefix
        ] = OrderedDict()

    def lookup(
        self,
        rid: str,
        transfers: list[PoolTransfer],
        key: Optional[RadixKey] = None,
        device_hit_len: Optional[int] = None,
    ) -> list[int]:
        del transfers
        operation = self._submit_lookup(rid, key, device_hit_len)
        if operation is None:
            return []
        timeout = self.connector.operation_timeout
        deadline = time.monotonic() + timeout
        total_hit = self.connector.poll_lookup(operation)
        while total_hit is None:
            timed_out = torch.tensor(
                [int(time.monotonic() >= deadline)], dtype=torch.int32, device="cpu"
            )
            self.connector.parallel_all_reduce(
                timed_out, torch.distributed.ReduceOp.MAX
            )
            if timed_out.item():
                break
            time.sleep(0.001)
            total_hit = self.connector.poll_lookup(operation)
        if total_hit is None:
            if self.connector.is_lookup_leader:
                logger.warning(
                    "LMCache lookup timed out after %gs for rid=%s", timeout, rid
                )
            self._finish_lookup(rid, operation)
            return []

        return self._consume_lookup_result(rid, operation, total_hit)

    def submit_lookup(
        self,
        rid: str,
        transfers: list[PoolTransfer],
        key: Optional[RadixKey] = None,
        device_hit_len: Optional[int] = None,
        peer_hint: Optional[str] = None,
    ) -> Optional[Future[list[int]]]:
        del transfers
        operation = self._submit_lookup(rid, key, device_hit_len)
        if operation is None:
            return None
        future = _LookupFuture(self, rid, operation)
        self._lookup_futures[rid] = future
        return future

    def _submit_lookup(
        self, rid: str, key: Optional[RadixKey], device_hit_len: Optional[int]
    ) -> Optional[LMCacheLookupOperation]:
        if key is None or device_hit_len is None:
            logger.warning("LMCache lookup missing required parameters for rid=%s", rid)
            return None

        if self.load_mode == "prefetch":
            # A retry must wait for the previous retrieve to finish on all ranks.
            busy = torch.tensor(
                [int(rid in self._prefetch_futures)], dtype=torch.int32, device="cpu"
            )
            self.connector.parallel_all_reduce(busy, torch.distributed.ReduceOp.MAX)
            if busy.item():
                logger.debug(
                    "LMCache lookup deferred for rid=%s: retrieve in flight", rid
                )
                return None

        previous = self._lookups.get(rid)
        if previous is not None:
            logger.debug("Replacing unused LMCache lookup for rid=%s", rid)
            self._finish_lookup(rid, previous)

        try:
            token_bytes = pack_token_prefix(key.token_ids, end=len(key))
        except OverflowError:
            # Multimodal radix keys can contain int64 sentinels.
            return None

        return self.connector.submit_lookup(
            rid,
            token_bytes,
            local_hit_tokens=device_hit_len,
            cache_salt=self.connector.build_cache_salt(key.cache_salt, key.extra_key),
        )

    def _consume_lookup_result(
        self, rid: str, operation: Any, total_hit: int
    ) -> list[int]:
        local_hit = operation.local_hit_tokens
        release_end = min(
            total_hit,
            local_hit // self.connector.chunk_size * self.connector.chunk_size,
        )
        if release_end > operation.lock_start:
            self.connector.free_lookup_locks(
                rid, start=operation.lock_start, end=release_end
            )

        external_tokens = total_hit - local_hit
        if external_tokens <= 0:
            self._finish_lookup(rid, operation)
            return []
        if external_tokens % self.cache.page_size:
            self._finish_lookup(rid, operation)
            return []

        self._lookups[rid] = operation
        return [external_tokens // self.cache.page_size]

    def prefetch(
        self, rid: str, transfers: list[PoolTransfer]
    ) -> Optional[Future[bool]]:
        operation = self._lookups.pop(rid, None)
        if operation is None:
            return None

        try:
            prepared = self._prepare_load(operation, transfers)
            stream = self.forward_stream or device_module.current_stream()
            started_at = time.perf_counter()
            load = self.connector.submit_load(
                operation,
                prepared.group_indices,
                local_hit_tokens=prepared.local_hit_tokens,
                owned_device_indices=prepared.owned_device_indices,
                producer_stream=stream,
            )
        except Exception:
            logger.exception("LMCache prefetch setup failed for rid=%s", rid)
            self._finish_lookup(rid, operation)
            return None

        future = _LoadFuture(self, load, started_at)
        self._prefetch_futures[rid] = future
        return future

    def finish_prefetch(self, rid: str) -> None:
        if self._prefetch_futures.pop(rid, None) is not None:
            self.connector.finish_request(rid)
        elif (operation := self._lookups.get(rid)) is not None:
            self._finish_lookup(rid, operation)

    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        operation = self._lookups.pop(rid, None)
        if operation is None:
            return False
        try:
            self._queued_loads[rid] = self._prepare_load(operation, transfers)
        except BaseException:
            self._finish_lookup(rid, operation)
            raise
        return True

    def start_layer_wise_loading(self) -> int:
        if not self._queued_loads:
            return -1

        pending, self._queued_loads = self._queued_loads, {}
        counter_index = self.layer_done_counter.update_producer()
        stream = self.forward_stream or device_module.current_stream()
        operations = []
        error: Optional[RuntimeError] = None

        # Propagate setup errors so ranks cannot enter prepare's collective
        # for different requests.
        for rid, queued in pending.items():
            operation = self.connector.submit_load(
                queued.lookup,
                queued.group_indices,
                local_hit_tokens=queued.local_hit_tokens,
                owned_device_indices=queued.owned_device_indices,
                producer_stream=stream,
            )
            operations.append(operation)
            if not self.connector.prepare_load_on_stream(operation, stream):
                error = RuntimeError(f"LMCache server rejected retrieve for {rid}")

        if error is None:
            for layer in range(self.num_layers):
                self.layer_done_counter.complete(counter_index, layer)
        else:
            self.layer_done_counter.fail(counter_index, error)

        self._load_batches[counter_index] = LMCacheLinkerStartedLoadBatch(
            rids=list(pending), operations=operations, submitted=error is None
        )
        return counter_index

    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        if counter_index == -1:
            return True
        batch = self._load_batches[counter_index]

        success = batch.submitted
        for operation in batch.operations:
            if operation.result is False:
                # Prepare sets False on every rank even if draining the retrieve
                # timed out locally. The slots are safe to release only once the
                # underlying future is done on every rank.
                drain_error = None
                try:
                    drained = operation.future.query()
                except Exception as exc:
                    drained = False
                    drain_error = exc
                all_drained = torch.tensor([drained], dtype=torch.int32, device="cpu")
                self.connector.parallel_all_reduce(
                    all_drained, torch.distributed.ReduceOp.MIN
                )
                if not all_drained.item():
                    raise RuntimeError(
                        f"LMCache layer-wise retrieve did not drain for {operation.request_id}"
                    ) from drain_error
            success = self.connector.complete_load(operation) and success
        for rid in batch.rids:
            self.connector.finish_request(rid)
        del self._load_batches[counter_index]
        return self.layer_done_counter.finish(counter_index) and success

    def cancel_queued_load(self, rid: str) -> bool:
        queued = self._queued_loads.pop(rid, None)
        if queued is None:
            return False
        self._finish_lookup(rid, queued.lookup)
        return True

    def offload(
        self,
        node_id: int,
        transfers: list[PoolTransfer],
        session_id: Optional[str] = None,
    ) -> bool:
        del session_id
        chunk_size = self.connector.chunk_size
        try:
            collected = self._collect_prefix(node_id)
        except OverflowError:
            # The LMCache wire format can only represent uint32 tokens.
            return False
        if collected is None:
            return False
        node_end = collected.node_end
        by_pool = {transfer.name: transfer for transfer in transfers}
        # PD decode may trim the KV transfer at the prefill boundary.
        transfer_start = node_end - len(by_pool[PoolName.KV].device_indices)
        store_start = transfer_start // chunk_size * chunk_size
        aligned_end = node_end // chunk_size * chunk_size
        if aligned_end <= store_start:
            return False

        mamba = by_pool.get(PoolName.MAMBA)
        if self._mamba_component is not None:
            if mamba is None or mamba.device_indices is None or aligned_end != node_end:
                return False

        full_indices = self.cache.path_device_indices(node_id)[store_start:aligned_end]
        if len(full_indices) != aligned_end - store_start:
            return False

        self._offload_sequence += 1
        request_id = f"sglang-linker-{self._offload_sequence}-{collected.terminal_hash}"
        try:
            stream = device_module.current_stream()
            self.record_transfer_ready().wait(stream)
            operation = self.connector.submit_store(
                request_id,
                collected.token_bytes,
                self.connector.device_indices_by_group(
                    full_indices,
                    mamba_value=None if mamba is None else mamba.device_indices,
                    mamba_transfer_tokens=aligned_end - store_start,
                ),
                device_indices_start=store_start,
                store_start=store_start,
                cache_salt=self.connector.build_cache_salt(
                    collected.cache_salt, collected.extra_key
                ),
            )
        except Exception:
            logger.exception("LMCache offload submission failed for node=%s", node_id)
            self.connector.finish_request(request_id)
            return False
        if operation is None:
            return False

        self._pending_stores.append(LMCacheLinkerPendingStore(request_id, operation))
        return True

    def num_completed_offloads(self) -> int:
        if self.connector.pp_size == 1:
            # The wrapper reduces readiness across TP before draining this queue.
            # A nested collective here would skip ranks with no local entries.
            ready = 0
            for pending in self._pending_stores:
                try:
                    if not pending.operation.query():
                        break
                except Exception:
                    logger.exception(
                        "LMCache offload readiness polling failed for %s",
                        pending.request_id,
                    )
                ready += 1
            return ready
        if self._pending_stores:
            ready = self.connector.ready_prefix_count(
                [pending.operation for pending in self._pending_stores]
            )
            for _ in range(ready):
                pending = self._pending_stores.popleft()
                success = self.connector.complete_store(pending.operation)
                self.connector.finish_request(pending.request_id)
                self._completed_stores.append(success)
        return len(self._completed_stores)

    def pop_completed_offload(self) -> bool:
        if self.connector.pp_size == 1:
            pending = self._pending_stores.popleft()
            # The wrapper also votes on success before marking the node stored.
            success = self.connector.complete_store(
                pending.operation, synchronize=False
            )
            self.connector.finish_request(pending.request_id)
            return success
        return self._completed_stores.popleft()

    def reset(self) -> None:
        # Drain before changing the pending queues. If a wait fails, the
        # wrapper still owns the allocations and can retry this reset.
        timeout = self.connector.operation_timeout
        for future in self._prefetch_futures.values():
            future.result(timeout=timeout)
        for batch in self._load_batches.values():
            for operation in batch.operations:
                operation.future.result(timeout=timeout)
        for pending in self._pending_stores:
            pending.operation.future.result(timeout=timeout)

        for rid in list(self._prefetch_futures):
            self.finish_prefetch(rid)

        for future in list(self._lookup_futures.values()):
            future.cancel()

        for rid, queued in self._queued_loads.items():
            self._finish_lookup(rid, queued.lookup)
        self._queued_loads.clear()

        for batch in self._load_batches.values():
            for rid in batch.rids:
                self.connector.finish_request(rid)
        self._load_batches.clear()

        for pending in self._pending_stores:
            self.connector.finish_request(pending.request_id)
        self._pending_stores.clear()

        for rid, operation in list(self._lookups.items()):
            self._finish_lookup(rid, operation)
        self._completed_stores.clear()
        self.layer_done_counter.reset()
        self._cached_prefixes.clear()

    def close(self) -> None:
        self.reset()
        self.connector.close()

    def _prepare_load(
        self, operation: Any, transfers: list[PoolTransfer]
    ) -> LMCacheLinkerQueuedLoad:
        by_pool = {transfer.name: transfer for transfer in transfers}
        full = by_pool[PoolName.KV]
        swa = by_pool.get(PoolName.SWA)
        mamba = by_pool.get(PoolName.MAMBA)
        # The wrapper allocates exactly the tail reported by this lookup.
        local_hit = operation.local_hit_tokens
        load_start = local_hit // self.connector.chunk_size * self.connector.chunk_size
        group_indices = self.connector.device_indices_for_linker_load(
            full.device_indices,
            swa_indices=None if swa is None else swa.device_indices,
            mamba_indices=None if mamba is None else mamba.device_indices,
            mamba_transfer_tokens=operation.total_hit_tokens - load_start,
        )
        return LMCacheLinkerQueuedLoad(
            lookup=operation,
            group_indices=group_indices,
            local_hit_tokens=local_hit,
            owned_device_indices=full.device_indices,
        )

    def _collect_prefix(self, node_id: int) -> Optional[LMCacheLinkerCollectedPrefix]:
        current_node = self.cache.tree_core.snapshot_buffer_backup(
            node_id, pass_prefix_keys=False
        )
        if current_node is None:
            return None

        node_key = current_node.key
        node_len = len(node_key)
        chunks = [pack_token_prefix(node_key.token_ids, end=node_len)]
        node_start = 0
        snapshot = current_node
        while not snapshot.parent_is_root:
            parent = (snapshot.parent_node_id, snapshot.parent_last_hash)
            cached_prefix = self._cached_prefixes.get(parent)
            if cached_prefix is not None:
                self._cached_prefixes.move_to_end(parent)
                chunks.append(cached_prefix.token_bytes)
                node_start += cached_prefix.node_end
                break
            snapshot = self.cache.tree_core.snapshot_buffer_backup(
                snapshot.parent_node_id, pass_prefix_keys=False
            )
            if snapshot is None:
                return None
            key = snapshot.key
            key_len = len(key)
            chunks.append(pack_token_prefix(key.token_ids, end=key_len))
            node_start += key_len

        terminal_hash = current_node.hash_values[-1]
        prefix = LMCacheLinkerCollectedPrefix(
            token_bytes=b"".join(reversed(chunks)),
            node_start=node_start,
            node_end=node_start + node_len,
            extra_key=node_key.extra_key,
            cache_salt=node_key.cache_salt,
            terminal_hash=terminal_hash,
        )
        cache_key = (node_id, terminal_hash)
        self._cached_prefixes[cache_key] = prefix
        self._cached_prefixes.move_to_end(cache_key)
        if len(self._cached_prefixes) > _CACHED_PREFIX_LIMIT:
            self._cached_prefixes.popitem(last=False)
        return prefix

    def _finish_lookup(self, rid: str, operation: Any) -> None:
        self._lookups.pop(rid, None)
        if operation.locks_held:
            self.connector.free_lookup_locks(
                rid, start=operation.lock_start, end=operation.total_hit_tokens
            )
        self.connector.finish_request(rid)

    def _discard_completed_lookup(self, rid: str, operation: Any) -> None:
        if self._lookups.get(rid) is operation:
            self._finish_lookup(rid, operation)

    def _resolve_num_layers(self, kvcache: Any, req_to_token_pool: Any) -> int:
        if self._mamba_component is None:
            return kvcache.layer_num

        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        if isinstance(kvcache, HybridLinearKVPool):
            attention_layers = kvcache.full_attention_layer_id_mapping
        elif isinstance(kvcache, SWAKVPool):
            attention_layers = kvcache.layers_mapping
        else:
            raise NotImplementedError(
                "LMCache Mamba linker does not support KV pool "
                f"{type(kvcache).__name__}"
            )

        layer_ids = {
            *attention_layers,
            *req_to_token_pool.mamba_map,
            *req_to_token_pool.short_conv_pool.layer_map,
        }
        if not layer_ids:
            raise ValueError("LMCache Mamba linker has no local model layers")
        return max(layer_ids) - kvcache.start_layer + 1
