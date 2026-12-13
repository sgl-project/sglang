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
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.pool_host import HostKVCache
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
        self.size_per_token = 1
        self.pool_label = "kv"
        self._free = list(range(size))
        self.shared_allocation_domain = None
        self.anchor_entry = SimpleNamespace(name=PoolName.KV, host_pool=self)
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
    pipeline._swa_component = None
    pipeline._further_window_components = ()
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

    def test_same_tick_older_miss_does_not_erase_newly_acked_backup_belief(self):
        """Freeing backup staging before hit allocation must not let an older
        miss in the same drain tick erase the newly completed write's belief."""
        cache, cc, pipeline, host_pool = _make_buffer_cache(
            page_size=100, pool_size=400
        )
        # Occupy 400 tokens with an in-flight backup of parent hash "p0" (300)
        # plus 100 unrelated tokens.
        parent_hi = host_pool.alloc(300)
        _other = host_pool.alloc(100)
        self.assertEqual(host_pool.available_size(), 0)

        parent_keys = ["p0", "p1", "p2"]
        parent_snap = BufferBackupSnapshot(
            node_id=1,
            parent_node_id=0,
            parent_is_root=True,
            parent_last_hash=None,
            hash_values=parent_keys,
            key=RadixKey(array("q", [1] * 300)),
            prefix_keys=None,
        )
        parent_intent = _UnifiedBackupIntent(
            snapshot=parent_snap, pool=PoolName.KV, keys=list(parent_keys)
        )
        cache.storage_existence_cache.pool(PoolName.KV).track_inflight(parent_keys)
        pipeline.inflight_backup_pools[1] = {PoolName.KV}
        pipeline.ongoing_backup[77] = _UnifiedBufferBackupEntry(
            intent=parent_intent,
            host_indices=parent_hi,
            aux_xfers=[],
            lock_params=DecLockRefParams(),
            occupied_units=300,
            keys_by_pool={PoolName.KV: list(parent_keys)},
        )
        pipeline.write_staged_tokens_ = 300

        # A parked hit needs the 300 tokens freed by backup 77 in the same tick.
        parked_op = _make_hit_op(cache, pipeline, "parked_300", 300)
        pipeline.pending_hit_allocs.append(parked_op)

        # An older prefetch query missed "p0" just before backup 77 finished.
        miss_handle = CacheRequestHandle("older_miss", 0)
        miss_op = PrefetchOperation(miss_handle, [1] * 300)
        miss_op.storage_hit_count = 0
        miss_op.all_hash_values = list(parent_keys)
        miss_op.query_pool_hit_pages = {PoolName.KV: 0}
        miss_op.stats_requested_tokens = 300
        miss_op.mark_terminate()
        cache.ongoing_prefetch[miss_handle] = _OngoingPrefetch(
            0, RadixKey(array("q", [1] * 300)), None, miss_op, None, {}
        )

        cc.ack_backup_queue.put(SimpleNamespace(id=77, completed_tokens=300))
        cc.prefetch_hit_queue.put(miss_op)

        cache._drain_storage_control_queues_impl(
            n_storage_hit=1,
            n_ack_prefetch=0,
            n_backup=1,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )

        # Parked hit reclaimed the staging in the same tick.
        self.assertEqual(len(pipeline.pending_hit_allocs), 0)
        self.assertEqual(cc.prefetch_buffer.qsize(), 1)
        self.assertEqual(cc.prefetch_buffer.get().request_id, "parked_300")
        # Parent beliefs survived the older miss in the same tick.
        self.assertTrue(
            cache.storage_existence_cache.pool(PoolName.KV).contains_all(parent_keys)
        )
        # A child depending on parent_last_hash="p2" stays covered.
        child_state = BufferBackupState(
            parent_node_id=1, parent_is_root=False, parent_last_hash="p2"
        )
        self.assertTrue(pipeline._backup_parent_covered(child_state, 2))

    def test_private_pool_write_gate_includes_incoming_size_while_hit_parked(self):
        """With 2 pages staged and a parked-hit write cap of 3 pages, a 5-page
        incoming write must be deferred while a 1-page write still fits."""
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        # Parked hit needs 700 tokens -> live_cap = 1000 - 0 - 700 = 300.
        parked_op = PrefetchOperation(CacheRequestHandle("parked_700", 0), [1] * 700)
        parked_op.storage_hit_count = 700
        pipeline.pending_hit_allocs.append(parked_op)
        pipeline.write_staged_tokens_ = 200

        def _make_intent(nid: int, n_pages: int):
            keys = [f"n{nid}_p{k}" for k in range(n_pages)]
            snap = BufferBackupSnapshot(
                node_id=nid,
                parent_node_id=0,
                parent_is_root=True,
                parent_last_hash=None,
                hash_values=keys,
                key=RadixKey(array("q", [nid] * (n_pages * 100))),
                prefix_keys=None,
            )
            return _UnifiedBackupIntent(snapshot=snap, pool=PoolName.KV, keys=keys)

        large_intent = _make_intent(1, 5)
        pipeline.pending_write_queue.append(large_intent)
        pipeline._refresh_pending_backup_intents = lambda: {
            intent.snapshot.node_id: BufferBackupState(
                parent_node_id=0, parent_is_root=True, parent_last_hash=None
            )
            for intent in pipeline.pending_write_queue
        }
        pipeline._backup_parent_covered = lambda state, nid: True
        launch_calls = []
        pipeline._launch_transfers = lambda intent: (
            launch_calls.append(intent.snapshot.node_id)
            or (
                torch.arange(len(intent.keys) * 100, dtype=torch.int64),
                {PoolName.KV: list(intent.keys)},
                [],
            )
        )
        pipeline._backup_oversize = lambda kv_tokens, sizing_xfers: False
        staged = []
        pipeline._stage_backup_intent = lambda intent, dv, xfers, kbp: (
            staged.append(len(intent.keys)) or True
        )

        # 200 staged + 500 incoming = 700 > live_cap (300): blocked before
        # _launch_transfers() so retries do not rebuild transfers.
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        self.assertEqual(launch_calls, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)

        # Replace head with a 1-page write: 200 + 100 <= 300: admitted.
        pipeline.pending_write_queue.clear()
        pipeline.pending_write_queue.append(_make_intent(2, 1))
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [1])
        self.assertEqual(launch_calls, [2])

        # With no parked hit and write_staged_tokens_ < live_cap, the ordinary
        # private-pool gate stays lazy and does not call _host_request_units.
        pipeline.pending_hit_allocs.clear()
        pipeline.write_staged_tokens_ = 200
        pipeline.pending_write_queue.append(_make_intent(3, 1))
        host_units_spy = Mock(side_effect=pipeline._host_request_units)
        pipeline._host_request_units = host_units_spy
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [1, 1])
        host_units_spy.assert_not_called()

    def test_covered_large_head_retired_before_surplus_gate_blocks_smaller_tail(self):
        """A 5-page KV head confirmed covered before flush must be retired before
        the surplus gate breaks, unless a riding sidecar is still uncovered."""
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        # Parked hit needs 700 -> live_cap = 300; 200 already staged -> 100 surplus.
        parked_op = PrefetchOperation(CacheRequestHandle("parked_700", 0), [1] * 700)
        parked_op.storage_hit_count = 700
        pipeline.pending_hit_allocs.append(parked_op)
        pipeline.write_staged_tokens_ = 200

        def _make_intent(nid: int, n_pages: int):
            keys = [f"cov_{nid}_p{k}" for k in range(n_pages)]
            snap = BufferBackupSnapshot(
                node_id=nid,
                parent_node_id=0,
                parent_is_root=True,
                parent_last_hash=None,
                hash_values=keys,
                key=RadixKey(array("q", [nid] * (n_pages * 100))),
                prefix_keys=None,
            )
            return _UnifiedBackupIntent(snapshot=snap, pool=PoolName.KV, keys=keys)

        head_5 = _make_intent(1, 5)
        tail_1 = _make_intent(2, 1)
        pipeline.pending_write_queue.extend([head_5, tail_1])
        pipeline._retain_queued_span(head_5)
        pipeline._retain_queued_span(tail_1)
        pipeline.inflight_backup_pools[1] = {PoolName.KV}
        pipeline.inflight_backup_pools[2] = {PoolName.KV}
        pipeline._refresh_pending_backup_intents = lambda: {
            intent.snapshot.node_id: BufferBackupState(
                parent_node_id=0, parent_is_root=True, parent_last_hash=None
            )
            for intent in pipeline.pending_write_queue
        }
        pipeline._backup_parent_covered = lambda state, nid: True
        launch_calls = []
        pipeline._launch_transfers = lambda intent: (
            launch_calls.append(intent.snapshot.node_id)
            or (
                torch.arange(len(intent.keys) * 100, dtype=torch.int64),
                {PoolName.KV: list(intent.keys)},
                [],
            )
        )
        pipeline._backup_oversize = lambda kv_tokens, sizing_xfers: False
        staged = []
        pipeline._stage_backup_intent = lambda intent, dv, xfers, kbp: (
            staged.append(intent.snapshot.node_id) or True
        )

        # Confirm KV pages of head_5, but keep a riding sidecar uncovered:
        # head_5 must NOT be retired and must yield before _launch_transfers().
        cache.sidecar_pool_specs = (
            SimpleNamespace(
                pool_name=PoolName.DRAFT_INDEXER, indices_from_pool=PoolName.KV
            ),
        )
        cache.storage_existence_cache.pool(PoolName.KV).add(head_5.keys)
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        self.assertEqual(launch_calls, [])
        self.assertEqual(len(pipeline.pending_write_queue), 2)

        # Once the riding sidecar is also covered, head_5 is retired before the
        # surplus gate and tail_1 stages immediately.
        cache.storage_existence_cache.pool(PoolName.DRAFT_INDEXER).add(head_5.keys)
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [2])
        self.assertEqual(launch_calls, [2])
        self.assertEqual(len(pipeline.pending_write_queue), 0)

    def test_shared_arena_parked_hit_reserves_full_and_swa_footprint(self):
        """On a shared Full/SWA arena, parked-hit reservation must include both
        Full KV and SWA window tokens."""

        class _FakeSharedDomain:
            def __init__(self, cap_bytes: int):
                self.cap_bytes = cap_bytes
                self.used_bytes = 0
                self.reserves_checked = []

            def can_fit_many_then(self, requests, reserve, *, empty=False):
                self.reserves_checked.append(dict(reserve))
                req_bytes = sum(tokens for _, tokens in requests)
                res_bytes = sum(tokens for _, tokens in reserve)
                used = 0 if empty else self.used_bytes
                return used + req_bytes + res_bytes <= self.cap_bytes

        class _FakeSharedHostPool(HostKVCache):
            def __init__(self, domain, label: str, size: int, page_size: int = 100):
                self.shared_allocation_domain = domain
                self.pool_label = label
                self.size = size
                self.page_size = page_size
                self.size_per_token = 1

            def backup_from_device_all_layer(self, *args):
                pass

            def init_kv_buffer(self):
                raise NotImplementedError

            def get_size_per_token(self):
                return self.size_per_token

            def load_to_device_per_layer(self, *args, **kwargs):
                raise NotImplementedError

            def get_data_page(self, *args, **kwargs):
                raise NotImplementedError

            def get_dummy_flat_data_page(self):
                raise NotImplementedError

            def set_from_flat_data_page(self, *args):
                raise NotImplementedError

        domain = _FakeSharedDomain(cap_bytes=10000)
        full_pool = _FakeSharedHostPool(domain, "full", size=10000, page_size=100)
        swa_pool = _FakeSharedHostPool(domain, "swa", size=10000, page_size=100)
        group = SimpleNamespace(
            size=10000,
            logical_size=10000,
            anchor_entry=SimpleNamespace(name=PoolName.KV, host_pool=full_pool),
            entry_map={
                PoolName.KV: SimpleNamespace(name=PoolName.KV, host_pool=full_pool),
                PoolName.SWA: SimpleNamespace(name=PoolName.SWA, host_pool=swa_pool),
            },
        )

        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=10000)
        cc.mem_pool_host = group
        pipeline._swa_component = SimpleNamespace(
            pool_name=PoolName.SWA, full_window_pages=20
        )

        # Parked hit needs 60 Full pages (6000) + 20 SWA pages (2000) = 8000.
        parked_op = PrefetchOperation(
            CacheRequestHandle("parked_shared", 0), [1] * 6000
        )
        parked_op.storage_hit_count = 6000
        parked_op.pool_transfers = [
            PoolTransfer(
                name=PoolName.SWA,
                keys=[f"swa_{k}" for k in range(20)],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]
        pipeline.pending_hit_allocs.append(parked_op)

        self.assertEqual(pipeline._parked_hit_units(parked_op), 8000)
        # Live reserves check the minimum reserve and the parked hit separately.
        self.assertEqual(
            [dict(r) for r in pipeline._shared_live_load_reserves()],
            [{"full": 100, "swa": 2000}, {"full": 6000, "swa": 2000}],
        )

        # With 1500 already staged, a 1000-token write would leave only 7500 < 8000:
        # both live_cap (10000 - 8000 = 2000) and _shared_backup_fits must reject it.
        pipeline.write_staged_tokens_ = 1500
        domain.used_bytes = 1500
        snap = BufferBackupSnapshot(
            node_id=1,
            parent_node_id=0,
            parent_is_root=True,
            parent_last_hash=None,
            hash_values=[f"w{k}" for k in range(10)],
            key=RadixKey(array("q", [1] * 1000)),
            prefix_keys=None,
        )
        pipeline.pending_write_queue.append(
            _UnifiedBackupIntent(
                snapshot=snap, pool=PoolName.KV, keys=[f"w{k}" for k in range(10)]
            )
        )
        pipeline._refresh_pending_backup_intents = lambda: {
            intent.snapshot.node_id: BufferBackupState(
                parent_node_id=0, parent_is_root=True, parent_last_hash=None
            )
            for intent in pipeline.pending_write_queue
        }
        pipeline._backup_parent_covered = lambda state, nid: True
        pipeline._launch_transfers = lambda intent: (
            torch.arange(len(intent.keys) * 100, dtype=torch.int64),
            {PoolName.KV: list(intent.keys)},
            [],
        )
        staged = []
        pipeline._stage_backup_intent = lambda intent, dv, xfers, kbp: (
            staged.append(intent.keys) or True
        )

        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        domain.reserves_checked.clear()
        self.assertFalse(pipeline._shared_backup_fits([("full", 1000)], empty=False))
        self.assertEqual(
            domain.reserves_checked,
            [{"full": 100, "swa": 2000}, {"full": 6000, "swa": 2000}],
        )

        # Separate-read check: 10-page arena (1000), min reserve = 1 Full + 8 SWA
        # (900), parked hit = 4 Full + 4 SWA (800). A 1-page write leaves 9 pages
        # free, which fits either read (would have failed under 4+8=12 per-pool max).
        # Also verify parked-hit transfer sizing runs once per flush across 2 writes.
        small_domain = _FakeSharedDomain(cap_bytes=1100)
        small_full = _FakeSharedHostPool(small_domain, "full", size=1100, page_size=100)
        small_swa = _FakeSharedHostPool(small_domain, "swa", size=1100, page_size=100)
        cc.mem_pool_host = SimpleNamespace(
            size=1100,
            logical_size=1100,
            anchor_entry=SimpleNamespace(name=PoolName.KV, host_pool=small_full),
            entry_map={
                PoolName.KV: SimpleNamespace(name=PoolName.KV, host_pool=small_full),
                PoolName.SWA: SimpleNamespace(name=PoolName.SWA, host_pool=small_swa),
            },
        )
        cache.prefetch_threshold = 100
        pipeline._swa_component = SimpleNamespace(
            pool_name=PoolName.SWA, full_window_pages=8
        )
        short_parked = PrefetchOperation(
            CacheRequestHandle("parked_short", 0), [1] * 400
        )
        short_parked.storage_hit_count = 400
        short_parked.pool_transfers = [
            PoolTransfer(
                name=PoolName.SWA,
                keys=[f"swa_{k}" for k in range(4)],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]
        pipeline.pending_hit_allocs.clear()
        pipeline.pending_hit_allocs.append(short_parked)
        pipeline.write_staged_tokens_ = 0
        small_domain.used_bytes = 0
        pipeline.pending_write_queue.clear()
        for nid in (2, 3):
            s = BufferBackupSnapshot(
                node_id=nid,
                parent_node_id=0,
                parent_is_root=True,
                parent_last_hash=None,
                hash_values=[f"w_{nid}"],
                key=RadixKey(array("q", [nid] * 100)),
                prefix_keys=None,
            )
            pipeline.pending_write_queue.append(
                _UnifiedBackupIntent(snapshot=s, pool=PoolName.KV, keys=[f"w_{nid}"])
            )

        orig_parked_reqs = pipeline._parked_hit_shared_requests
        parked_req_calls = []

        def spy_parked_reqs(op):
            parked_req_calls.append(op)
            return orig_parked_reqs(op)

        pipeline._parked_hit_shared_requests = spy_parked_reqs

        def stage_and_charge(intent, dv, xfers, kbp):
            staged.append(intent.keys)
            pipeline.write_staged_tokens_ += len(dv)
            small_domain.used_bytes += len(dv)
            return True

        pipeline._stage_backup_intent = stage_and_charge
        pipeline.flush_pending_writes()
        # Both 1-page writes fit (leaving 900 >= max(900 min reserve, 800 parked)).
        self.assertEqual(staged, [["w_2"], ["w_3"]])
        # Parked hit transfers were walked only once for the whole flush.
        self.assertEqual(len(parked_req_calls), 1)

        # Shared SWA write exceeding remaining 1-page surplus must yield before
        # _launch_transfers() (avoiding device-index rebuilds on every retry),
        # and still retire before yielding if already covered.
        # live_cap = 1100 - 800 = 300; staged = 200 -> 100 surplus; 2-page SWA = 200.
        swa_snap = BufferBackupSnapshot(
            node_id=4,
            parent_node_id=0,
            parent_is_root=True,
            parent_last_hash=None,
            hash_values=["swa_a", "swa_b"],
            key=RadixKey(array("q", [4] * 200)),
            prefix_keys=None,
        )
        swa_intent = _UnifiedBackupIntent(
            snapshot=swa_snap, pool=PoolName.SWA, keys=["swa_a", "swa_b"]
        )
        pipeline.pending_write_queue.append(swa_intent)
        pipeline._retain_queued_span(swa_intent)
        swa_launches = []
        pipeline._launch_transfers = lambda intent: (
            swa_launches.append(intent.pool)
            or (
                torch.empty(0, dtype=torch.int64),
                {PoolName.SWA: list(intent.keys)},
                [PoolTransfer(name=PoolName.SWA, keys=list(intent.keys))],
            )
        )
        pipeline.flush_pending_writes()
        self.assertEqual(swa_launches, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)

        cache.storage_existence_cache.pool(PoolName.SWA).add(swa_intent.keys)
        pipeline.flush_pending_writes()
        self.assertEqual(swa_launches, [])
        self.assertEqual(len(pipeline.pending_write_queue), 0)

    def test_fitting_kv_write_checks_coverage_once_per_flush(self):
        """A KV write that fits below live_cap checks _pool_covered once, not twice."""
        cache, _, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        snap = BufferBackupSnapshot(
            node_id=1,
            parent_node_id=0,
            parent_is_root=True,
            parent_last_hash=None,
            hash_values=["k0", "k1"],
            key=RadixKey(array("q", [1] * 200)),
            prefix_keys=None,
        )
        pipeline.pending_write_queue.append(
            _UnifiedBackupIntent(snapshot=snap, pool=PoolName.KV, keys=["k0", "k1"])
        )
        pipeline._refresh_pending_backup_intents = lambda: {
            1: BufferBackupState(
                parent_node_id=0, parent_is_root=True, parent_last_hash=None
            )
        }
        pipeline._backup_parent_covered = lambda state, nid: True
        pipeline._launch_transfers = lambda intent: (
            torch.arange(200, dtype=torch.int64),
            {PoolName.KV: list(intent.keys)},
            [],
        )
        pipeline._backup_oversize = lambda kv_tokens, sizing_xfers: False
        staged = []
        pipeline._stage_backup_intent = lambda intent, dv, xfers, kbp: (
            staged.append(intent.keys) or True
        )

        orig_pool_covered = pipeline._pool_covered
        covered_calls = []

        def spy_pool_covered(pool, keys):
            covered_calls.append((pool, list(keys)))
            return orig_pool_covered(pool, keys)

        pipeline._pool_covered = spy_pool_covered
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [["k0", "k1"]])
        self.assertEqual(covered_calls, [(PoolName.KV, ["k0", "k1"])])


if __name__ == "__main__":
    unittest.main()
