"""Unit tests preventing warm-hit starvation under buffer-mode write backlog."""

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
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    SidecarPoolSpec,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.pool_host import HostKVCache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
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

    def __init__(self, size: int, page_size: int = 100, label: str = "kv"):
        self.size = size
        self.logical_size = size
        self.page_size = page_size
        self.size_per_token = 1
        self.pool_label = label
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


def _make_snapshot(node_id: int, keys: list[str], page_size: int = 100):
    return BufferBackupSnapshot(
        node_id=node_id,
        parent_node_id=0,
        parent_is_root=True,
        parent_last_hash=None,
        hash_values=list(keys),
        key=RadixKey(array("q", [node_id] * (len(keys) * page_size))),
        prefix_keys=None,
    )


def _make_buffer_cache(page_size: int = 100, pool_size: int = 1000):
    host_pool = _SimpleHostPool(size=pool_size, page_size=page_size)

    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tree_core = SimpleNamespace(
        page_size=page_size,
        is_eagle=False,
        match_full_device_prefix=Mock(return_value=(0, 0, 0)),
        get_component_device_value=Mock(return_value=torch.arange(page_size)),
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
    cache.sidecar_pool_specs = ()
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
    pool_transfers: list[PoolTransfer] | None = None,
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
    if pool_transfers:
        op.pool_transfers = list(pool_transfers)
    cache.ongoing_prefetch[handle] = _OngoingPrefetch(
        0, RadixKey(array("q", [1] * hit_tokens)), None, op, None, {}
    )
    pipeline.set_prefix_ctx(handle, [])
    return op


def _stub_flush_helpers(pipeline, staged_keys: list, *, page_size: int = 100):
    pipeline._refresh_pending_backup_intents = lambda: {
        intent.snapshot.node_id: BufferBackupState(
            parent_node_id=0, parent_is_root=True, parent_last_hash=None
        )
        for intent in pipeline.pending_write_queue
    }
    pipeline._backup_parent_covered = lambda state, nid: True
    pipeline._backup_oversize = lambda kv_tokens, sizing_xfers: False
    pipeline._launch_transfers = lambda intent: (
        (
            torch.arange(len(intent.keys) * page_size, dtype=torch.int64)
            if intent.pool == PoolName.KV
            else torch.empty(0, dtype=torch.int64)
        ),
        {intent.pool: list(intent.keys)},
        (
            []
            if intent.pool == PoolName.KV
            else [PoolTransfer(name=intent.pool, keys=list(intent.keys))]
        ),
    )
    pipeline._stage_backup_intent = lambda intent, dv, xfers, kbp: (
        staged_keys.append((intent.pool, list(intent.keys))) or True
    )


class TestBufferModeWarmHitStarvation(CustomTestCase):
    def test_long_warm_hit_not_starved_under_write_backlog(self):
        """A 900-token parked hit (> 80% remaining above the 20% write floor
        and > 10% margin) must not be starved by continuous write refills."""
        cache, cc, pipeline, host_pool = _make_buffer_cache(
            page_size=100, pool_size=1000
        )

        active_write_ids = []
        for i in range(9):
            op_id = 1000 + i
            hi = host_pool.alloc(100)
            snap = _make_snapshot(i + 1, [f"w_active_{i}"])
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

        for j in range(20):
            snap = _make_snapshot(100 + j, [f"w_backlog_{j}"])
            pipeline.pending_write_queue.append(
                _UnifiedBackupIntent(
                    snapshot=snap, pool=PoolName.KV, keys=[f"w_backlog_{j}"]
                )
            )

        next_op_id = [2000]
        _stub_flush_helpers(pipeline, [])

        def fake_stage(intent, device_value, transfers, keys_by_pool):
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

        pipeline._stage_backup_intent = fake_stage

        # 900 tokens exceeds pool_size - 20% write floor (800), so without
        # dropping the write floor while a hit is parked this would starve.
        cc.prefetch_hit_queue.put(_make_hit_op(cache, pipeline, "warm_long_900", 900))

        launched_rids = []
        for _ in range(12):
            if active_write_ids:
                cc.ack_backup_queue.put(
                    SimpleNamespace(id=active_write_ids.pop(0), completed_tokens=100)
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

        self.assertEqual(launched_rids, ["warm_long_900"])

    def test_incoming_size_gate_blocks_oversize_head_below_cap_while_allowing_fit(
        self,
    ):
        """At 500/600 staged (100 surplus), a 200-token head yields even though
        current occupancy is below cap, while a 100-token write launches."""
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        pipeline.pending_hit_allocs.append(
            _make_hit_op(cache, pipeline, "parked_400", 400)
        )
        # live_cap = 1000 - max(100, 400) = 600; 500 staged -> 100 surplus.
        pipeline.write_staged_tokens_ = 500

        big = _UnifiedBackupIntent(
            snapshot=_make_snapshot(1, ["k_big_0", "k_big_1"]),
            pool=PoolName.KV,
            keys=["k_big_0", "k_big_1"],
        )
        pipeline.pending_write_queue.append(big)
        staged = []
        _stub_flush_helpers(pipeline, staged)
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)

        # Replace head with a fitting 100-token write: launches into surplus.
        pipeline.pending_write_queue.clear()
        small = _UnifiedBackupIntent(
            snapshot=_make_snapshot(2, ["k_small"]),
            pool=PoolName.KV,
            keys=["k_small"],
        )
        pipeline.pending_write_queue.append(small)
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [(PoolName.KV, ["k_small"])])

    def test_covered_and_evicted_swa_heads_retire_while_uncovered_sidecar_stays(self):
        """Under surplus gating, fully covered heads and SWA-evicted heads
        retire so smaller writes behind them launch; a covered KV head whose
        riding sidecar is still uncovered must NOT retire."""
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        pipeline._swa_component = SimpleNamespace(
            pool_name=PoolName.SWA,
            component_type=ComponentType.SWA,
            full_window_pages=2,
        )
        cache.sidecar_pool_specs = (
            SidecarPoolSpec(pool_name=PoolName.INDEXER, indices_from_pool=PoolName.KV),
        )
        cc.mem_pool_host.entry_map[PoolName.SWA] = SimpleNamespace(
            name=PoolName.SWA, host_pool=cc.mem_pool_host
        )
        pipeline.pending_hit_allocs.append(
            _make_hit_op(cache, pipeline, "parked_400", 400)
        )
        pipeline.write_staged_tokens_ = 500

        # Head 1: both KV and riding sidecar covered -> retires.
        covered_head = _UnifiedBackupIntent(
            snapshot=_make_snapshot(1, ["cov_0", "cov_1"]),
            pool=PoolName.KV,
            keys=["cov_0", "cov_1"],
        )
        cache.storage_existence_cache.pool(PoolName.KV).add(["cov_0", "cov_1"])
        cache.storage_existence_cache.pool(PoolName.INDEXER).add(["cov_0", "cov_1"])

        # Head 2: SWA device value evicted while FULL KV kept node alive -> retires.
        evicted_swa_head = _UnifiedBackupIntent(
            snapshot=_make_snapshot(2, ["swa_0", "swa_1"]),
            pool=PoolName.SWA,
            keys=["swa_0", "swa_1"],
        )
        cache.tree_core.get_component_device_value = Mock(
            side_effect=lambda nid, ct: (
                None if (nid == 2 and ct == ComponentType.SWA) else torch.arange(100)
            )
        )

        # Head 3: fitting 1-page tail launches after Heads 1 & 2 retire.
        small_tail = _UnifiedBackupIntent(
            snapshot=_make_snapshot(3, ["tail_0"]),
            pool=PoolName.KV,
            keys=["tail_0"],
        )
        for intent in (covered_head, evicted_swa_head, small_tail):
            pipeline.pending_write_queue.append(intent)
            pipeline._retain_queued_span(intent)

        staged = []
        _stub_flush_helpers(pipeline, staged)
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [(PoolName.KV, ["tail_0"])])
        self.assertEqual(len(pipeline.pending_write_queue), 0)

        # Negative sidecar check: KV covered, riding INDEXER uncovered -> stays queued.
        uncovered_sidecar_head = _UnifiedBackupIntent(
            snapshot=_make_snapshot(4, ["sc_0", "sc_1"]),
            pool=PoolName.KV,
            keys=["sc_0", "sc_1"],
        )
        cache.storage_existence_cache.pool(PoolName.KV).add(["sc_0", "sc_1"])
        pipeline.pending_write_queue.append(uncovered_sidecar_head)
        pipeline._retain_queued_span(uncovered_sidecar_head)
        pipeline.flush_pending_writes()
        self.assertEqual(
            [i.keys for i in pipeline.pending_write_queue], [["sc_0", "sc_1"]]
        )

    def test_small_independent_mamba_pool_reserves_parked_checkpoint_slot(self):
        """With an 8-slot independent Mamba host pool (where 10% margin rounds
        to 0), a parked hit needing 1 checkpoint slot must reserve it against
        incoming Mamba writes."""
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        mamba_pool = _SimpleHostPool(size=8, page_size=1, label="mamba")
        cc.mem_pool_host.entry_map[PoolName.MAMBA] = SimpleNamespace(
            name=PoolName.MAMBA, host_pool=mamba_pool
        )
        # 7 of 8 Mamba slots occupied -> 1 slot left.
        mamba_pool.alloc(7)

        parked_mamba = _make_hit_op(
            cache,
            pipeline,
            "parked_mamba",
            100,
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=["__placeholder__"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ],
        )
        pipeline.pending_hit_allocs.append(parked_mamba)

        mamba_write = _UnifiedBackupIntent(
            snapshot=_make_snapshot(1, ["m_0"]),
            pool=PoolName.MAMBA,
            keys=["m_0"],
        )
        pipeline.pending_write_queue.append(mamba_write)

        staged = []
        _stub_flush_helpers(pipeline, staged)
        pipeline.flush_pending_writes()

        # The last free Mamba slot is reserved for parked_mamba, so the write yields.
        self.assertEqual(staged, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)

        # Free one more slot (2 available -> 1 surplus): write now proceeds.
        mamba_pool.free(torch.tensor([0], dtype=torch.int64))
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [(PoolName.MAMBA, ["m_0"])])

    def test_shared_arena_parked_hit_reserves_full_and_swa_independently(self):
        """Shared Full/SWA arena with unequal byte costs reserves base minimum
        load and parked hit separately, and enforces the larger parked reserve."""

        class _FakeSharedDomain:
            def __init__(self, cap_bytes: int, byte_costs: dict[str, int]):
                self.cap_bytes = cap_bytes
                self.byte_costs = byte_costs
                self.used_bytes = 0
                self.reserves_checked = []

            def can_fit_many_then(self, requests, reserve, *, empty=False):
                self.reserves_checked.append(dict(reserve))
                req_b = sum(t * self.byte_costs[k] for k, t in requests)
                res_b = sum(t * self.byte_costs[k] for k, t in reserve)
                used = 0 if empty else self.used_bytes
                return used + req_b + res_b <= self.cap_bytes

        class _FakeSharedHostPool(HostKVCache):
            def __init__(self, domain, label: str, size: int, size_per_token: int):
                self.shared_allocation_domain = domain
                self.pool_label = label
                self.size = size
                self.page_size = 100
                self.size_per_token = size_per_token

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

        # Byte costs: full=2, swa=1. Arena cap = 2000 bytes (1000 anchor units,
        # >= 2 * min transfer of 1 Full(200B) + 4 SWA(400B) = 600B).
        # Parked hit needs 6 Full(1200B) + 4 SWA(400B) = 1600B (800 anchor units),
        # strictly larger than the 600B min reserve.
        byte_costs = {"full": 2, "swa": 1}
        domain = _FakeSharedDomain(cap_bytes=2000, byte_costs=byte_costs)
        full_pool = _FakeSharedHostPool(domain, "full", size=1000, size_per_token=2)
        swa_pool = _FakeSharedHostPool(domain, "swa", size=2000, size_per_token=1)
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        cc.mem_pool_host = SimpleNamespace(
            size=1000,
            logical_size=1000,
            anchor_entry=SimpleNamespace(name=PoolName.KV, host_pool=full_pool),
            entry_map={
                PoolName.KV: SimpleNamespace(name=PoolName.KV, host_pool=full_pool),
                PoolName.SWA: SimpleNamespace(name=PoolName.SWA, host_pool=swa_pool),
            },
        )
        pipeline._swa_component = SimpleNamespace(
            pool_name=PoolName.SWA,
            component_type=ComponentType.SWA,
            full_window_pages=4,
        )

        parked_op = PrefetchOperation(CacheRequestHandle("parked_shared", 0), [1] * 600)
        parked_op.storage_hit_count = 600
        parked_op.pool_transfers = [
            PoolTransfer(
                name=PoolName.SWA,
                keys=[f"swa_{k}" for k in range(4)],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]
        pipeline.pending_hit_allocs.append(parked_op)

        self.assertEqual(pipeline._parked_hit_units(parked_op), 800)
        # 600 Full / 400 SWA dominates 100 Full / 400 SWA, so only the parked
        # vector is checked per write (one arena lock / extent scan, not two).
        self.assertEqual(
            [dict(r) for r in pipeline._shared_live_load_reserves()],
            [{"full": 600, "swa": 400}],
        )

        # 400 bytes (200 anchor units) surplus above parked hit (1600B):
        # two 1-page KV writes (200B each) fit; the third must yield solely
        # because of the parked reserve (min reserve would still allow 5 more).
        for nid in (1, 2, 3):
            pipeline.pending_write_queue.append(
                _UnifiedBackupIntent(
                    snapshot=_make_snapshot(nid, [f"w_{nid}"]),
                    pool=PoolName.KV,
                    keys=[f"w_{nid}"],
                )
            )

        staged = []
        _stub_flush_helpers(pipeline, staged)
        pipeline._queued_aux_intent_host_units = Mock(
            side_effect=AssertionError("KV heads should reuse intent_tokens")
        )

        def stage_and_charge(intent, dv, xfers, kbp):
            staged.append(list(intent.keys))
            pipeline.write_staged_tokens_ += len(dv)
            domain.used_bytes += len(dv) * byte_costs["full"]
            return True

        pipeline._stage_backup_intent = stage_and_charge
        pipeline.flush_pending_writes()

        self.assertEqual(staged, [["w_1"], ["w_2"]])
        self.assertEqual([i.keys for i in pipeline.pending_write_queue], [["w_3"]])
        self.assertEqual(
            domain.reserves_checked,
            [{"full": 600, "swa": 400}, {"full": 600, "swa": 400}],
        )

        # Incomparable vectors (600 Full / 200 SWA vs 100 Full / 400 SWA) keep both.
        incomparable_op = PrefetchOperation(
            CacheRequestHandle("parked_incomparable", 0), [1] * 600
        )
        incomparable_op.storage_hit_count = 600
        incomparable_op.pool_transfers = [
            PoolTransfer(
                name=PoolName.SWA,
                keys=[f"swa_{k}" for k in range(2)],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]
        pipeline.pending_hit_allocs.clear()
        pipeline.pending_hit_allocs.append(incomparable_op)
        self.assertEqual(
            [dict(r) for r in pipeline._shared_live_load_reserves()],
            [{"full": 100, "swa": 400}, {"full": 600, "swa": 200}],
        )

        # Base-dominated parked hit (100 Full / 200 SWA vs 100 Full / 400 SWA) keeps base only.
        small_op = PrefetchOperation(CacheRequestHandle("parked_small", 0), [1] * 100)
        small_op.storage_hit_count = 100
        small_op.pool_transfers = [
            PoolTransfer(
                name=PoolName.SWA,
                keys=[f"swa_{k}" for k in range(2)],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]
        pipeline.pending_hit_allocs.clear()
        pipeline.pending_hit_allocs.append(small_op)
        self.assertEqual(
            [dict(r) for r in pipeline._shared_live_load_reserves()],
            [{"full": 100, "swa": 400}],
        )

    def test_large_active_and_parked_hits_do_not_starve_small_backups(self):
        """With 6,144-token hits queued on a 10,240-token pool, active + parked
        cannot coexist anyway; backups use the leftover headroom (preserving the
        10% load margin and the next hit's 6,144-token reservation), and the
        parked hit allocates immediately once the active hit releases."""
        cache, cc, pipeline, host_pool = _make_buffer_cache(
            page_size=1024, pool_size=10240
        )
        active_hit_slots = host_pool.alloc(6144)
        self.assertIsNotNone(active_hit_slots)
        cc.prefetch_tokens_occupied = 6144

        parked_hit = _make_hit_op(
            cache, pipeline, "warm_6144_next", 6144, page_size=1024
        )
        pipeline.pending_hit_allocs.append(parked_hit)

        for nid in range(1, 5):
            pipeline.pending_write_queue.append(
                _UnifiedBackupIntent(
                    snapshot=_make_snapshot(nid, [f"w_{nid}"], page_size=1024),
                    pool=PoolName.KV,
                    keys=[f"w_{nid}"],
                )
            )

        staged = []
        _stub_flush_helpers(pipeline, staged, page_size=1024)

        def stage_real(intent, dv, xfers, kbp):
            hi = host_pool.alloc(len(dv))
            if hi is None:
                return False
            staged.append(list(intent.keys))
            pipeline.write_staged_tokens_ += len(dv)
            return True

        pipeline._stage_backup_intent = stage_real
        pipeline.flush_pending_writes()

        # Leftover cap = min(10240 - 6144 - 1024, 10240 - 6144) = 3072 -> three
        # 1,024-token backups launch while the fourth yields to keep the 10% margin.
        self.assertEqual(staged, [["w_1"], ["w_2"], ["w_3"]])
        self.assertEqual(pipeline.write_staged_tokens_, 3072)
        self.assertEqual([i.keys for i in pipeline.pending_write_queue], [["w_4"]])

        # As soon as the active 6,144-token hit releases, the parked 6,144-token
        # hit fits immediately alongside the 3,072 staged backup tokens.
        host_pool.free(active_hit_slots)
        cc.prefetch_tokens_occupied = 0
        self.assertGreaterEqual(host_pool.available_size(), 6144)
        cache._drain_storage_control_queues_impl(
            n_storage_hit=0,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )
        self.assertEqual(len(pipeline.pending_hit_allocs), 0)
        self.assertEqual(cc.prefetch_buffer.get().request_id, "warm_6144_next")

    def test_shared_arena_failed_alloc_passes_requests_to_flush_without_rewalk(self):
        """A shared-arena allocation failure passes its already-built request
        list to flush_pending_writes so the flush does not walk transfers a
        third time, and invalidates the cache on trim or launch."""

        class _FakeSharedDomain:
            def __init__(self, cap_bytes: int, byte_costs: dict[str, int]):
                self.cap_bytes = cap_bytes
                self.byte_costs = byte_costs
                self.used_bytes = 0

            def can_fit_many_then(self, requests, reserve, *, empty=False):
                req_b = sum(t * self.byte_costs[k] for k, t in requests)
                res_b = sum(t * self.byte_costs[k] for k, t in reserve)
                used = 0 if empty else self.used_bytes
                return used + req_b + res_b <= self.cap_bytes

        class _FakeSharedHostPool(HostKVCache):
            def __init__(self, domain, label: str, size: int, size_per_token: int):
                self.shared_allocation_domain = domain
                self.pool_label = label
                self.size = size
                self.page_size = 100
                self.size_per_token = size_per_token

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

        byte_costs = {"full": 2, "swa": 1}
        domain = _FakeSharedDomain(cap_bytes=2000, byte_costs=byte_costs)
        full_pool = _FakeSharedHostPool(domain, "full", size=1000, size_per_token=2)
        swa_pool = _FakeSharedHostPool(domain, "swa", size=2000, size_per_token=1)
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        cc.mem_pool_host = SimpleNamespace(
            size=1000,
            logical_size=1000,
            anchor_entry=SimpleNamespace(name=PoolName.KV, host_pool=full_pool),
            entry_map={
                PoolName.KV: SimpleNamespace(name=PoolName.KV, host_pool=full_pool),
                PoolName.SWA: SimpleNamespace(name=PoolName.SWA, host_pool=swa_pool),
            },
        )
        pipeline._swa_component = SimpleNamespace(
            pool_name=PoolName.SWA,
            component_type=ComponentType.SWA,
            full_window_pages=4,
        )
        cc._alloc_shared_host_requests_with_reclaim = Mock(return_value=None)
        walk_calls = []
        orig_shared_reqs = cc._shared_prefetch_requests

        def tracked_shared_reqs(operation, need_size):
            walk_calls.append(need_size)
            return orig_shared_reqs(operation, need_size)

        cc._shared_prefetch_requests = tracked_shared_reqs

        op = _make_hit_op(
            cache,
            pipeline,
            "shared_fail",
            600,
            page_size=100,
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=[f"swa_{k}" for k in range(4)],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ],
        )
        info = cache.ongoing_prefetch[op.handle]
        self.assertFalse(pipeline.allocate_and_queue_prefetch(op, info, 600, 600))
        pipeline.pending_hit_allocs.append(op)
        # can_fit_prefetch_host_buffers + alloc_prefetch_host_buffers walked twice;
        # flush_pending_writes must reuse the failed attempt's requests (0 extra walks).
        self.assertEqual(len(walk_calls), 2)
        self.assertIsNone(cc._last_failed_prefetch_requests)

        pipeline.pending_write_queue.append(
            _UnifiedBackupIntent(
                snapshot=_make_snapshot(1, ["w_1"]),
                pool=PoolName.KV,
                keys=["w_1"],
            )
        )
        staged = []
        _stub_flush_helpers(pipeline, staged)
        pipeline.flush_pending_writes()
        self.assertEqual(len(walk_calls), 2)
        self.assertEqual(staged, [(PoolName.KV, ["w_1"])])

        # Trimming storage_hit_count invalidates the cached key and recomputes.
        op.storage_hit_count = 400
        self.assertEqual(
            pipeline._parked_hit_requests(op), [(PoolName.KV, 400), (PoolName.SWA, 400)]
        )
        self.assertEqual(len(walk_calls), 3)

        # Trimming sidecar_hit_pages invalidates the cached key as well.
        op.sidecar_hash_values = ["h0", "h1"]
        op.sidecar_hit_pages = 2
        self.assertEqual(
            pipeline._parked_hit_requests(op), [(PoolName.KV, 400), (PoolName.SWA, 200)]
        )
        self.assertEqual(len(walk_calls), 4)

        # A second failing op while op is still head must not clobber head's cache.
        op2 = _make_hit_op(cache, pipeline, "shared_fail_2", 300, page_size=100)
        info2 = cache.ongoing_prefetch[op2.handle]
        self.assertFalse(pipeline.allocate_and_queue_prefetch(op2, info2, 300, 300))
        self.assertEqual(len(walk_calls), 6)
        self.assertIs(pipeline._parked_hit_requests_cache[0], op)
        pipeline.flush_pending_writes()
        self.assertEqual(len(walk_calls), 6)

        # Successful launch clears _parked_hit_requests_cache for the launched op.
        cc._alloc_shared_host_requests_with_reclaim = Mock(
            return_value=[
                torch.arange(400, dtype=torch.int64),
                torch.arange(200, dtype=torch.int64),
            ]
        )
        self.assertTrue(pipeline.allocate_and_queue_prefetch(op, info, 400, 400))
        self.assertIsNone(pipeline._parked_hit_requests_cache)

    def test_partial_release_of_multiple_active_hits_preserves_parked_reservation(self):
        """With two 3,072-token prefetches active and a 6,144-token hit parked on
        a 10,240-token pool, writes are capped at 1,024 so releasing either
        active prefetch immediately admits the parked hit."""
        cache, cc, pipeline, host_pool = _make_buffer_cache(
            page_size=1024, pool_size=10240
        )
        slots_a = host_pool.alloc(3072)
        slots_b = host_pool.alloc(3072)
        op_a = _make_hit_op(cache, pipeline, "active_a", 3072, page_size=1024)
        op_b = _make_hit_op(cache, pipeline, "active_b", 3072, page_size=1024)
        op_a.buffer_host_occupied_units = 3072
        op_b.buffer_host_occupied_units = 3072
        cache.ongoing_prefetch[op_a.handle] = cache.ongoing_prefetch[
            op_a.handle
        ]._replace(host_indices=slots_a)
        cache.ongoing_prefetch[op_b.handle] = cache.ongoing_prefetch[
            op_b.handle
        ]._replace(host_indices=slots_b)
        cc.prefetch_tokens_occupied = 6144

        parked_hit = _make_hit_op(cache, pipeline, "parked_6144", 6144, page_size=1024)
        pipeline.pending_hit_allocs.append(parked_hit)

        for nid in (1, 2, 3):
            pipeline.pending_write_queue.append(
                _UnifiedBackupIntent(
                    snapshot=_make_snapshot(nid, [f"w_{nid}"], page_size=1024),
                    pool=PoolName.KV,
                    keys=[f"w_{nid}"],
                )
            )

        staged = []
        _stub_flush_helpers(pipeline, staged, page_size=1024)

        def stage_real(intent, dv, xfers, kbp):
            hi = host_pool.alloc(len(dv))
            if hi is None:
                return False
            staged.append(list(intent.keys))
            pipeline.write_staged_tokens_ += len(dv)
            return True

        pipeline._stage_backup_intent = stage_real
        pipeline.flush_pending_writes()

        # Only 1,024 tokens of backups launch (10240 - 3072 remaining - 6144 parked).
        self.assertEqual(staged, [["w_1"]])
        self.assertEqual(pipeline.write_staged_tokens_, 1024)

        # Releasing JUST active_a (3,072) leaves active_b (3,072) + backup (1,024)
        # = 4,096 occupied -> 6,144 free, so parked_6144 launches immediately.
        cache.ongoing_prefetch.pop(op_a.handle)
        host_pool.free(slots_a)
        cc.prefetch_tokens_occupied = 3072
        cache._drain_storage_control_queues_impl(
            n_storage_hit=0,
            n_ack_prefetch=0,
            n_backup=0,
            n_release=0,
            extra_release_counts={},
            log_metrics=False,
        )
        self.assertEqual(len(pipeline.pending_hit_allocs), 0)
        self.assertEqual(cc.prefetch_buffer.get().request_id, "parked_6144")

    def test_independent_aux_pool_non_coexisting_reads_allow_small_backup(self):
        """On a 10-page independent aux pool with a 6-page active read and a
        6-page parked hit, a 1-page backup uses leftover headroom (up to 3
        pages, preserving the 10% margin and 6-page parked reservation)."""
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        aux_pool = _SimpleHostPool(size=10, page_size=1, label="mamba")
        cc.mem_pool_host.entry_map[PoolName.MAMBA] = SimpleNamespace(
            name=PoolName.MAMBA, host_pool=aux_pool
        )
        active_aux_slots = aux_pool.alloc(6)
        active_op = _make_hit_op(
            cache,
            pipeline,
            "active_aux_6",
            100,
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=[f"a_{k}" for k in range(6)],
                    host_indices=active_aux_slots,
                )
            ],
        )
        cache.ongoing_prefetch[active_op.handle] = cache.ongoing_prefetch[
            active_op.handle
        ]._replace(host_indices=torch.arange(100, dtype=torch.int64))

        parked_op = _make_hit_op(
            cache,
            pipeline,
            "parked_aux_6",
            600,
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=[f"p_{k}" for k in range(6)],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ],
        )
        pipeline.pending_hit_allocs.append(parked_op)

        for nid in range(1, 5):
            pipeline.pending_write_queue.append(
                _UnifiedBackupIntent(
                    snapshot=_make_snapshot(nid, [f"m_{nid}"]),
                    pool=PoolName.MAMBA,
                    keys=[f"m_{nid}"],
                )
            )

        staged = []
        _stub_flush_helpers(pipeline, staged)

        def stage_aux(intent, dv, xfers, kbp):
            hi = aux_pool.alloc(1)
            if hi is None:
                return False
            staged.append(list(intent.keys))
            return True

        pipeline._stage_backup_intent = stage_aux
        orig_aux_sizes = pipeline._active_aux_prefetch_sizes
        aux_scan_calls = []

        def tracked_aux_sizes(pool_name):
            aux_scan_calls.append(pool_name)
            return orig_aux_sizes(pool_name)

        pipeline._active_aux_prefetch_sizes = tracked_aux_sizes
        pipeline.flush_pending_writes()

        # 10 - 6 active - 1 margin = 3 pages usable; 4th yields to keep 10% margin.
        self.assertEqual(staged, [["m_1"], ["m_2"], ["m_3"]])
        self.assertEqual([i.keys for i in pipeline.pending_write_queue], [["m_4"]])
        # Active aux footprint is computed once per pool per flush, not per write.
        self.assertEqual(aux_scan_calls, [PoolName.MAMBA])
        # Releasing the active 6-page read leaves 7 >= 6 pages for parked_aux_6.
        aux_pool.free(active_aux_slots)
        self.assertGreaterEqual(aux_pool.available_size(), 6)

    def test_shared_arena_exact_byte_coexistence_prevents_rounding_overadmit(self):
        """40-byte shared arena (Full=2B, SWA=1B): active reads of 23B and 5B
        plus a 17B parked hit must leave 0B for writes, because releasing the
        5B read leaves 23B + 17B = 40B with zero slack for any 2B write."""

        class _FakeSharedDomain:
            def __init__(self, cap_bytes: int, byte_costs: dict[str, int]):
                self.cap_bytes = cap_bytes
                self.byte_costs = byte_costs
                self.used_bytes = 0

            def can_fit_many_then(self, requests, reserve, *, empty=False):
                req_b = sum(t * self.byte_costs[k] for k, t in requests)
                res_b = sum(t * self.byte_costs[k] for k, t in reserve)
                used = 0 if empty else self.used_bytes
                return used + req_b + res_b <= self.cap_bytes

        class _FakeSharedHostPool(HostKVCache):
            def __init__(self, domain, label: str, size: int, size_per_token: int):
                self.shared_allocation_domain = domain
                self.pool_label = label
                self.size = size
                self.page_size = 1
                self.size_per_token = size_per_token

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

        domain = _FakeSharedDomain(cap_bytes=40, byte_costs={"full": 2, "swa": 1})
        domain.used_bytes = 28  # 23B + 5B active reads
        full_pool = _FakeSharedHostPool(domain, "full", size=20, size_per_token=2)
        swa_pool = _FakeSharedHostPool(domain, "swa", size=40, size_per_token=1)
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=1, pool_size=20)
        cc.mem_pool_host = SimpleNamespace(
            size=20,
            logical_size=20,
            anchor_entry=SimpleNamespace(name=PoolName.KV, host_pool=full_pool),
            entry_map={
                PoolName.KV: SimpleNamespace(name=PoolName.KV, host_pool=full_pool),
                PoolName.SWA: SimpleNamespace(name=PoolName.SWA, host_pool=swa_pool),
            },
        )
        pipeline._swa_component = SimpleNamespace(
            pool_name=PoolName.SWA,
            component_type=ComponentType.SWA,
            full_window_pages=1,
        )

        # Active A: 10 Full (20B) + 3 SWA (3B) = 23B (rounded up to 12 units).
        op_a = _make_hit_op(
            cache,
            pipeline,
            "active_23b",
            10,
            page_size=1,
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=["sa0", "sa1", "sa2"],
                    host_indices=torch.arange(3, dtype=torch.int64),
                )
            ],
        )
        op_a.buffer_host_occupied_units = 12
        cache.ongoing_prefetch[op_a.handle] = cache.ongoing_prefetch[
            op_a.handle
        ]._replace(host_indices=torch.arange(10, dtype=torch.int64))

        # Active B: 2 Full (4B) + 1 SWA (1B) = 5B (rounded up to 3 units).
        op_b = _make_hit_op(
            cache,
            pipeline,
            "active_5b",
            2,
            page_size=1,
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=["sb0"],
                    host_indices=torch.arange(1, dtype=torch.int64),
                )
            ],
        )
        op_b.buffer_host_occupied_units = 3
        cache.ongoing_prefetch[op_b.handle] = cache.ongoing_prefetch[
            op_b.handle
        ]._replace(host_indices=torch.arange(2, dtype=torch.int64))
        cc.prefetch_tokens_occupied = 15

        # Parked hit: 8 Full (16B) + 1 SWA (1B) = 17B (rounded up to 9 units).
        parked = _make_hit_op(
            cache,
            pipeline,
            "parked_17b",
            8,
            page_size=1,
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.SWA,
                    keys=["sp0"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ],
        )
        pipeline.pending_hit_allocs.append(parked)

        # Even a single 1-token (2B) write must yield so releasing B leaves 40B exact.
        pipeline.pending_write_queue.append(
            _UnifiedBackupIntent(
                snapshot=_make_snapshot(1, ["w_2b"], page_size=1),
                pool=PoolName.KV,
                keys=["w_2b"],
            )
        )
        staged = []
        _stub_flush_helpers(pipeline, staged, page_size=1)
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)

    def test_permanently_oversized_head_dropped_under_parked_hit(self):
        """A permanently oversized head blocked by early_blocked while a hit is
        parked must be dropped so smaller writes behind it can launch."""
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        pipeline.pending_hit_allocs.append(
            _make_hit_op(cache, pipeline, "parked_400", 400)
        )
        oversized = _UnifiedBackupIntent(
            snapshot=_make_snapshot(1, [f"huge_{i}" for i in range(11)]),
            pool=PoolName.KV,
            keys=[f"huge_{i}" for i in range(11)],
        )
        small = _UnifiedBackupIntent(
            snapshot=_make_snapshot(2, ["ok_0"]),
            pool=PoolName.KV,
            keys=["ok_0"],
        )
        for intent in (oversized, small):
            pipeline.pending_write_queue.append(intent)
            pipeline._retain_queued_span(intent)

        staged = []
        _stub_flush_helpers(pipeline, staged)
        # Restore real _backup_oversize so the 1,100-token head is detected.
        pipeline._backup_oversize = BufferModePipeline._backup_oversize.__get__(
            pipeline
        )
        pipeline.flush_pending_writes()

        self.assertEqual(staged, [(PoolName.KV, ["ok_0"])])
        self.assertEqual(len(pipeline.pending_write_queue), 0)


if __name__ == "__main__":
    unittest.main()
