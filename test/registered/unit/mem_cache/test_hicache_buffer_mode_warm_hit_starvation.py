"""Unit tests preventing long warm-hit starvation under buffer-mode write backlog."""

import unittest
from array import array
from collections import defaultdict
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefParams,
    MatchResult,
)
from sglang.srt.mem_cache.buffer_mode.pipeline import (
    BufferModePipeline,
    _UnifiedBackupIntent,
    _UnifiedBufferBackupEntry,
)
from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
    StorageExistenceCache,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    BufferBackupSnapshot,
    BufferBackupState,
)
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    _OngoingPrefetch,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _SimpleHostPool:
    """Minimal host token pool tracking allocated and free slots."""

    def __init__(self, size: int, page_size: int = 100):
        self.size = size
        self.logical_size = size
        self.page_size = page_size
        self._free = list(range(size))
        self.shared_allocation_domain = None
        self.anchor_entry = SimpleNamespace(host_pool=self)
        self.entry_map = {PoolName.KV: self.anchor_entry}

    def available_size(self) -> int:
        return len(self._free)

    def alloc(self, need_size: int):
        if need_size == 0:
            return torch.empty(0, dtype=torch.int64)
        if need_size > len(self._free):
            return None
        out = self._free[:need_size]
        del self._free[:need_size]
        return torch.tensor(out, dtype=torch.int64)

    def free(self, indices: torch.Tensor, pool=None):
        if indices is not None and indices.numel() > 0:
            self._free.extend(indices.tolist())


def _make_buffer_cache(page_size: int = 100, pool_size: int = 1000):
    host_pool = _SimpleHostPool(size=pool_size, page_size=page_size)

    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tree_core = SimpleNamespace(
        page_size=page_size,
        is_eagle=False,
        match_full_device_prefix=Mock(return_value=(0, 0, 0)),
    )
    cache.host_memory_mode = "buffer_only"
    cache.pp_size = 1
    cache._all_reduce = Mock()
    cache.prefetch_threshold = page_size
    cache.enable_storage = True
    cache.enable_storage_metrics = False
    cache.storage_metrics_collector = None
    cache.storage_prefetch_retries = StoragePrefetchRetries()
    cache.storage_existence_cache = StorageExistenceCache()
    cache._heals_storage_swa_gap = False
    cache._prefetch_outcome_stats = defaultdict(int)
    cache._storage_prefetch_hit_remaining_by_reqid = {}
    cache.ongoing_prefetch = {}
    cache.components = {}
    cache.tree_components = []
    cache.evict_host = Mock(return_value=0)
    cache.inc_lock_ref = Mock(
        return_value=SimpleNamespace(to_dec_params=lambda: DecLockRefParams())
    )
    cache.dec_lock_ref = Mock()
    cache._record_storage_prefetch_hit = Mock()
    cache._resolve_storage_prefetch_tokens = Mock()
    cache._finish_storage_prefetch = Mock()
    cache._log_storage_prefetch_deferred = Mock()
    cache._alloc_prefetch_aux_staging = Mock(return_value=True)
    cache.discard_storage_prefetch_accounting = Mock()
    cache._retire_ongoing_prefetch = Mock(
        side_effect=lambda req, *a, **kw: cache.ongoing_prefetch.pop(req, None)
    )
    cache.match_prefix = Mock(return_value=MatchResult(0, 0, 0, 0))

    cc = HybridCacheController.__new__(HybridCacheController)
    cc.host_memory_mode = "buffer_only"
    cc.page_size = page_size
    cc.mem_pool_host = host_pool
    cc.storage_backend = None
    cc.storage_config = SimpleNamespace(is_storage_writer=True)
    cc.prefetch_tokens_occupied = 0
    cc.prefetch_capacity_limit = int(0.9 * pool_size)
    cc.prefetch_hit_queue = Queue()
    cc.ack_prefetch_queue = Queue()
    cc.ack_backup_queue = Queue()
    cc.host_mem_release_queue = Queue()
    cc.extra_host_mem_release_queues = {}
    cc.prefetch_buffer = Queue()
    cc.start_writing = Mock()
    cache.cache_controller = cc

    pipeline = BufferModePipeline.__new__(BufferModePipeline)
    pipeline._cache = cache
    pipeline.reset()
    cache.buffer_pipeline = pipeline
    cc.host_write_staged_tokens_fn = lambda: pipeline.write_staged_tokens_
    return cache, cc, pipeline, host_pool


def _make_hit_op(
    cache: UnifiedRadixCache,
    pipeline: BufferModePipeline,
    rid: str,
    hit_tokens: int,
    page_size: int = 100,
) -> PrefetchOperation:
    handle = CacheRequestHandle(rid, 0)
    n_pages = hit_tokens // page_size
    op = PrefetchOperation(handle, [1] * hit_tokens)
    op.storage_hit_count = hit_tokens
    op.hash_value = [f"{rid}_p{k}" for k in range(n_pages)]
    op.all_hash_values = list(op.hash_value)
    op.query_pool_hit_pages = {PoolName.KV: n_pages}
    op.stats_requested_tokens = hit_tokens
    op.storage_start = 0
    cache.ongoing_prefetch[handle] = _OngoingPrefetch(
        0, RadixKey(array("q", [1] * hit_tokens)), None, op, None, {}
    )
    pipeline.set_prefix_ctx(handle, [])
    return op


class TestBufferModeWarmHitStarvation(CustomTestCase):
    def test_long_warm_hit_not_starved_under_write_backlog(self):
        """A parked hit larger than the 10% margin (and >50% floor) must not be
        starved by continuous write-queue refills."""
        page_size = 100
        cache, cc, pipeline, host_pool = _make_buffer_cache(
            page_size=page_size, pool_size=1000
        )

        # Fill 900/1000 tokens with in-flight writes (leaving only 100 free).
        active_write_ids = []
        for i in range(9):
            op_id = 1000 + i
            hi = host_pool.alloc(100)
            snap = BufferBackupSnapshot(
                node_id=i + 1,
                parent_node_id=0,
                parent_is_root=True,
                parent_last_hash=None,
                hash_values=[f"w_active_{i}"],
                key=RadixKey(array("q", [i] * 100)),
                prefix_keys=None,
            )
            intent = _UnifiedBackupIntent(
                snapshot=snap, pool=PoolName.KV, keys=[f"w_active_{i}"]
            )
            pipeline.ongoing_backup[op_id] = _UnifiedBufferBackupEntry(
                intent=intent,
                host_indices=hi,
                aux_xfers=[],
                lock_params=DecLockRefParams(),
                occupied_units=100,
                keys_by_pool={PoolName.KV: [f"w_active_{i}"]},
            )
            pipeline.write_staged_tokens_ += 100
            active_write_ids.append(op_id)

        # Queue 20 more cold writes waiting to refill staging.
        next_op_id = [2000]
        pending_nodes = {}
        for j in range(20):
            nid = 100 + j
            key_hash = f"w_backlog_{j}"
            snap = BufferBackupSnapshot(
                node_id=nid,
                parent_node_id=0,
                parent_is_root=True,
                parent_last_hash=None,
                hash_values=[key_hash],
                key=RadixKey(array("q", [100 + j] * 100)),
                prefix_keys=None,
            )
            pending_nodes[nid] = snap
            pipeline.pending_write_queue.append(
                _UnifiedBackupIntent(snapshot=snap, pool=PoolName.KV, keys=[key_hash])
            )

        pipeline._refresh_pending_backup_intents = lambda: {
            nid: BufferBackupState(
                parent_node_id=0, parent_is_root=True, parent_last_hash=None
            )
            for nid in pending_nodes
        }
        pipeline._backup_parent_covered = lambda state, nid: True
        pipeline._launch_transfers = lambda intent: (
            torch.arange(100, dtype=torch.int64),
            {PoolName.KV: list(intent.keys)},
            [],
        )
        pipeline._backup_oversize = lambda kv_tokens, sizing_xfers: False

        def fake_stage_backup_intent(intent, device_value, transfers, keys_by_pool):
            hi = host_pool.alloc(len(device_value))
            if hi is None:
                return False
            op_id = next_op_id[0]
            next_op_id[0] += 1
            pipeline.ongoing_backup[op_id] = _UnifiedBufferBackupEntry(
                intent=intent,
                host_indices=hi,
                aux_xfers=[],
                lock_params=DecLockRefParams(),
                occupied_units=len(device_value),
                keys_by_pool=keys_by_pool,
            )
            pipeline.write_staged_tokens_ += len(device_value)
            active_write_ids.append(op_id)
            return True

        pipeline._stage_backup_intent = fake_stage_backup_intent

        # Enqueue a 600-token warm hit (> 50% HICACHE_WRITE_STAGING_POOL_FRACTION
        # and > 10% margin) followed by a 100-token hit.
        cc.prefetch_hit_queue.put(_make_hit_op(cache, pipeline, "warm_long_600", 600))
        cc.prefetch_hit_queue.put(_make_hit_op(cache, pipeline, "warm_small_100", 100))

        launched_rids = []
        for _ in range(10):
            # Retire one in-flight write per tick.
            if active_write_ids:
                done_id = active_write_ids.pop(0)
                cc.ack_backup_queue.put(
                    SimpleNamespace(id=done_id, completed_tokens=100)
                )
            cache._drain_storage_control_queues_impl(
                n_storage_hit=cc.prefetch_hit_queue.qsize(),
                n_ack_prefetch=cc.ack_prefetch_queue.qsize(),
                n_backup=cc.ack_backup_queue.qsize(),
                n_release=cc.host_mem_release_queue.qsize(),
                extra_release_counts={},
                log_metrics=False,
            )
            pipeline.flush_pending_writes()
            while not cc.prefetch_buffer.empty():
                launched_rids.append(cc.prefetch_buffer.get().request_id)

        self.assertEqual(launched_rids, ["warm_long_600", "warm_small_100"])

    def test_parked_hit_still_allows_writes_within_surplus_staging(self):
        """When a parked hit fits well below pool capacity (e.g. parked on anchor
        cap), writes may still consume surplus staging outside the reserved span."""
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        cc.prefetch_tokens_occupied = 100

        parked_op = PrefetchOperation(CacheRequestHandle("parked_200", 0), [1] * 200)
        parked_op.storage_hit_count = 200
        pipeline.pending_hit_allocs.append(parked_op)

        snap = BufferBackupSnapshot(
            node_id=1,
            parent_node_id=0,
            parent_is_root=True,
            parent_last_hash=None,
            hash_values=["w1"],
            key=RadixKey(array("q", [1] * 100)),
            prefix_keys=None,
        )
        pipeline.pending_write_queue.append(
            _UnifiedBackupIntent(snapshot=snap, pool=PoolName.KV, keys=["w1"])
        )
        pipeline._refresh_pending_backup_intents = lambda: {
            1: BufferBackupState(
                parent_node_id=0, parent_is_root=True, parent_last_hash=None
            )
        }
        pipeline._backup_parent_covered = lambda state, nid: True
        pipeline._launch_transfers = lambda intent: (
            torch.arange(100, dtype=torch.int64),
            {PoolName.KV: ["w1"]},
            [],
        )
        pipeline._backup_oversize = lambda kv_tokens, sizing_xfers: False
        staged = []
        pipeline._stage_backup_intent = lambda intent, dv, xfers, kbp: (
            staged.append(intent.keys) or True
        )

        pipeline.flush_pending_writes()
        self.assertEqual(staged, [["w1"]])

    def test_drain_frees_released_staging_before_allocating_parked_hit(self):
        """Host buffers returned in host_mem_release_queue must be available to
        parked hits within the same control-queue drain tick."""
        cache, cc, pipeline, host_pool = _make_buffer_cache(
            page_size=100, pool_size=400
        )
        # Occupy the whole pool, then queue a release of 300 tokens.
        held = host_pool.alloc(400)
        self.assertEqual(host_pool.available_size(), 0)
        cc.host_mem_release_queue.put(held[:300])

        parked_op = _make_hit_op(cache, pipeline, "parked_300", 300)
        pipeline.pending_hit_allocs.append(parked_op)

        cache._drain_storage_control_queues_impl(
            n_storage_hit=0,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=1,
            extra_release_counts={},
            log_metrics=False,
        )

        self.assertEqual(len(pipeline.pending_hit_allocs), 0)
        self.assertEqual(cc.prefetch_buffer.qsize(), 1)
        self.assertEqual(cc.prefetch_buffer.get().request_id, "parked_300")


if __name__ == "__main__":
    unittest.main()
