"""Opt-in fused KV and DSA index reads for native Mooncake Store.

The hybrid controller holds the host layout lease for planning, I/O and
acknowledgements. Each batch pairs the main KV pages with their index pages.
A short read stops the usable prefix at the first incomplete pair.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from operator import index

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def _offload_allowed(store):
    # A separate offload worker can serve an ordinary client. Only the
    # client-side offload setting requires a second explicit opt-in.
    enabled = getattr(store.config, "enable_ssd_offload", None)
    return enabled is False or (
        enabled is True and envs.SGLANG_MOONCAKE_PREFETCH_SSD.get()
    )


def _regions(store, host):
    ranges = []
    for tensor in store._iter_host_pool_buffers(host):
        if tensor.device.type == "cpu" and tensor.is_contiguous():
            ptr = tensor.data_ptr()
            ranges.append((ptr, ptr + tensor.numel() * tensor.element_size()))
    return ranges


def _plan(store, operation, transfer, batch_pages):
    """Check all destinations before issuing any I/O under the layout lease."""
    name = transfer.name
    main = store.mem_pool_host
    side = store.registered_pools.get(name)
    if (
        side is None
        or main.kv_buffer is None
        or any(p.page_size != 64 or p.layout != "page_first" for p in (main, side))
    ):
        return None
    slots = operation.host_indices
    hashes = list(operation.hash_value)
    if (
        slots is None
        or slots.device.type != "cpu"
        or slots.ndim != 1
        or len(slots) != len(hashes) * 64
    ):
        return None
    heads = slots[::64].tolist()
    if len(set(heads)) != len(hashes) or any(h < 0 or h % 64 for h in heads):
        return None
    regions = [_regions(store, p) for p in (main, side)]
    if not all(regions):
        return None
    work = []
    spans = []
    for start in range(0, len(hashes), batch_pages):
        stop = min(start + batch_pages, len(hashes))
        batch = hashes[start:stop]
        indices = slots[start * 64 : stop * 64]
        primary = store._batch_preprocess(store._tag_keys(batch), indices)
        index_keys, multiplier = store._get_hybrid_page_component_keys(batch, transfer)
        if multiplier != 1:
            return None
        index_keys = store._tag_keys(index_keys)
        index_ptrs, index_sizes = store._build_pool_buffer_meta(
            side, indices, index_keys, multiplier, None
        )
        # The first half holds KV pages, the second half the matching index pages.
        secondary = (index_keys, index_ptrs, index_sizes)
        keys, pointers, lengths = [], [], []
        for allowed, metadata in zip(regions, (primary, secondary)):
            pool_keys, addresses, sizes = metadata
            if not (len(pool_keys) == len(addresses) == len(sizes) == len(batch)):
                return None
            for key, address, size in zip(pool_keys, addresses, sizes):
                if isinstance(address, (list, tuple)) or isinstance(
                    size, (list, tuple)
                ):
                    return None
                address, size = index(address), index(size)
                end = address + size
                if (
                    address <= 0
                    or size <= 0
                    or not any(lo <= address and end <= hi for lo, hi in allowed)
                ):
                    return None
                spans.append((address, end))
                keys.append(key)
                pointers.append(address)
                lengths.append(size)
        work.append((keys, pointers, lengths))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        return None
    return work


def _read(store, task, stopped, context):
    if stopped():
        return 0, 0.0
    keys, ptrs, sizes = task
    n = len(keys) // 2
    start = time.perf_counter()
    # The native client carries request and trace metadata in thread-local state.
    with store.request_context(**context):
        result = store._get_batch_zero_copy_impl(keys, ptrs, sizes)
    elapsed = time.perf_counter() - start
    if len(result) != 2 * n:
        raise ValueError("Mooncake incomplete size vector")
    verified = n
    for i in range(n):
        if result[i] != sizes[i] or result[i + n] != sizes[i + n]:
            verified = i
            break
    return verified, elapsed


class ReaderPool:
    """Lazy executor owned by one controller's single prefetch I/O worker."""

    def __init__(self):
        self._executor: ThreadPoolExecutor | None = None
        self._window = 0

    def get(self, window: int) -> ThreadPoolExecutor:
        # Size for the configured window even when the first request is short.
        if self._executor is None or self._window != window:
            self.close()
            self._executor = ThreadPoolExecutor(
                max_workers=window, thread_name_prefix="mc-read"
            )
            self._window = window
        return self._executor

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None


def _run(readers, store, work, stopped, priority, window, context):
    """Refill on ANY completion. Drain all writers before publishing progress."""
    results = [(0, 0.0)] * len(work)
    pending = {}
    next_batch = 0
    limit = len(work)
    width = min(window, limit)
    try:
        pool = readers.get(window)
        while not stopped():
            # Priority mode serializes just the first batch. In normal
            # mode a slow batch never blocks refilling another slot.
            slots = 1 if priority and next_batch == 0 else width
            while next_batch < limit and len(pending) < slots and not stopped():
                f = pool.submit(_read, store, work[next_batch], stopped, context)
                pending[f] = next_batch
                next_batch += 1
            if not pending or stopped():
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                i = pending.pop(f)
                try:
                    results[i] = f.result()
                except Exception:
                    logger.exception("Mooncake fused read failed in batch %d", i)
                if results[i][0] != len(work[i][0]) // 2:
                    limit = min(limit, i)
            # After a short read only earlier batches can extend the
            # prefix. Drain later reads below before releasing host pages.
            if next_batch >= limit and not any(i < limit for i in pending.values()):
                break
    except Exception:
        # submit() can fail after enqueueing work but before returning a
        # Future. Retire the executor to drain even those untracked writes.
        readers.close()
        logger.exception(
            "Mooncake fused submission failed, keeping only the verified prefix"
        )
    finally:
        # The pool outlives this request. Cancel queued work and wait for
        # running writes before any ACK or release of the host layout lease.
        if pending:
            wait([f for f in pending if not f.cancel()])
    for i, (count, _) in enumerate(results):
        if count != len(work[i][0]) // 2:
            return results[: i + 1]
    return results


def try_read(ctrl, operation, *, batch_pages, ack_cls, make_extra_info) -> int | None:
    """Return contiguous pages, or None for a safe fallback before submission."""
    mode = envs.SGLANG_MOONCAKE_PREFETCH.get()
    if mode not in ("parallel", "priority"):
        return None
    setting = envs.SGLANG_MOONCAKE_PREFETCH_WINDOW.get()
    if setting not in ("2", "4", "8"):
        return None
    window = int(setting)
    trace = envs.SGLANG_MOONCAKE_PREFETCH_TRACE.get()
    start = time.perf_counter() if trace else 0.0
    store = ctrl.storage_backend
    transfers = operation.pool_transfers or []
    if (
        ctrl.storage_backend_type != "mooncake"
        or ctrl.page_get_func != ctrl._page_get_zero_copy
        or ctrl.page_size != 64
        or batch_pages != 128
        or not 256 <= len(operation.hash_value) <= 2048
        or len(transfers) != 1
        or transfers[0].name != "indexer"
        or transfers[0].indices_from_pool != "kv"
        or transfers[0].hit_policy != "all_pages"
        or not store.is_mla_backend
        or store.dcp_size != 1
        or store.unified_suffixes is not None
        or store.enable_group_semantics
        or store.config.standalone_storage
        or store.config.protocol != "rdma"
        or store.config.global_segment_size != 0
        or not _offload_allowed(store)
    ):
        return None
    try:
        work = _plan(store, operation, transfers[0], batch_pages)
        if not work:
            return None
        context = store._request_context_from_extra_info(make_extra_info(operation))
    except Exception:
        logger.exception(
            "Mooncake layout check failed before submit, using normal transfer"
        )
        return None

    def stopped():
        return operation.is_terminated() or ctrl.storage_stop_event.is_set()

    if ctrl._mooncake_readers is None:
        ctrl._mooncake_readers = ReaderPool()
    results = _run(
        ctrl._mooncake_readers,
        store,
        work,
        stopped,
        mode == "priority",
        window,
        context,
    )
    total = 0
    # The outer prefetch loop issues the final completed_req ACK. Keep exactly
    # one in-order progress ACK per original batch for the rank synchronizer.
    for i in range(len(work)):
        if i < len(results) and not stopped():
            count, elapsed = results[i]
            total += count
            # Account for the usable prefix only, in order. A speculative
            # batch past a short read must never inflate hit metrics.
            if count and store.enable_storage_metrics:
                sizes = work[i][2]
                n = len(sizes) // 2
                size = sum(sizes[:count]) + sum(sizes[n : n + count])
                store.prefetch_pgs.append(count)
                store.prefetch_bandwidth.append(size / (1 << 30) / max(elapsed, 1e-9))
        ctrl.prefetch_sync_queue.put(
            ack_cls(
                rid=operation.request_id,
                completed_tokens=ctrl.page_size * total,
                operation=operation,
            )
        )
    if trace:
        logger.info(
            "Mooncake prefetch mode=%s pages=%d/%d batches=%d elapsed_ms=%.3f window=%d",
            mode,
            total,
            len(operation.hash_value),
            len(work),
            (time.perf_counter() - start) * 1000,
            window,
        )
    return total
