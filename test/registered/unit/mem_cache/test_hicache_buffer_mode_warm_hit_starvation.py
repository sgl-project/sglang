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


class _FakeSharedDomain:
    """Minimal shared Full/SWA byte-arena domain for buffer-mode reservation tests."""

    def __init__(self, cap_bytes: int, byte_costs: dict[str, int]):
        self.cap_bytes = cap_bytes
        self.byte_costs = byte_costs
        self.used_bytes = 0
        self.reserves_checked: list[dict[str, int]] = []

    def can_fit_many_then(self, requests, reserve, *, empty=False):
        self.reserves_checked.append(dict(reserve))
        req_b = sum(t * self.byte_costs[k] for k, t in requests)
        res_b = sum(t * self.byte_costs[k] for k, t in reserve)
        used = 0 if empty else self.used_bytes
        return used + req_b + res_b <= self.cap_bytes


class _FakeSharedHostPool(HostKVCache):
    """Minimal HostKVCache backed by _FakeSharedDomain."""

    def __init__(
        self, domain, label: str, size: int, size_per_token: int, page_size: int = 100
    ):
        self.shared_allocation_domain = domain
        self.pool_label = label
        self.size = size
        self.page_size = page_size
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


def _make_shared_buffer_cache(
    *,
    cap_bytes: int = 2000,
    page_size: int = 100,
    full_cost: int = 2,
    swa_cost: int = 1,
    full_window_pages: int = 4,
):
    domain = _FakeSharedDomain(
        cap_bytes=cap_bytes, byte_costs={"full": full_cost, "swa": swa_cost}
    )
    full_size = cap_bytes // full_cost
    swa_size = cap_bytes // swa_cost
    full_pool = _FakeSharedHostPool(
        domain, "full", size=full_size, size_per_token=full_cost, page_size=page_size
    )
    swa_pool = _FakeSharedHostPool(
        domain, "swa", size=swa_size, size_per_token=swa_cost, page_size=page_size
    )
    cache, cc, pipeline, _ = _make_buffer_cache(
        page_size=page_size, pool_size=full_size
    )
    cc.mem_pool_host = SimpleNamespace(
        size=full_size,
        logical_size=full_size,
        anchor_entry=SimpleNamespace(name=PoolName.KV, host_pool=full_pool),
        entry_map={
            PoolName.KV: SimpleNamespace(name=PoolName.KV, host_pool=full_pool),
            PoolName.SWA: SimpleNamespace(name=PoolName.SWA, host_pool=swa_pool),
        },
    )
    pipeline._swa_component = SimpleNamespace(
        pool_name=PoolName.SWA,
        component_type=ComponentType.SWA,
        full_window_pages=full_window_pages,
    )
    return cache, cc, pipeline, domain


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
        # Byte costs: full=2, swa=1. Arena cap = 2000 bytes (1000 anchor units,
        # >= 2 * min transfer of 1 Full(200B) + 4 SWA(400B) = 600B).
        # Parked hit needs 6 Full(1200B) + 4 SWA(400B) = 1600B (800 anchor units),
        # strictly larger than the 600B min reserve.
        cache, cc, pipeline, domain = _make_shared_buffer_cache(
            cap_bytes=2000, page_size=100, full_window_pages=4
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
            domain.used_bytes += len(dv) * domain.byte_costs["full"]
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
        cache, cc, pipeline, _ = _make_shared_buffer_cache(
            cap_bytes=2000, page_size=100, full_window_pages=4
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
        cache, cc, pipeline, domain = _make_shared_buffer_cache(
            cap_bytes=40, page_size=1, full_window_pages=1
        )
        domain.used_bytes = 28  # 23B + 5B active reads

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

    def test_partial_prefetch_retained_size_blocks_writes_for_parked_hit(self):
        """A 6,144-token KV read that stages 4,096 tokens (tail freed at ACK)
        on a 10,240-token pool must report its retained 4,096-token bounce in
        both staged and load-back states so writes cannot claim the 6,144-token
        space a parked hit needs."""
        cache, cc, pipeline, host_pool = _make_buffer_cache(
            page_size=1024, pool_size=10240
        )
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}
        active_op = _make_hit_op(cache, pipeline, "partial_read", 6144, page_size=1024)
        active_slots = host_pool.alloc(6144)
        pipeline._queue_prefetch(
            active_op,
            cache.ongoing_prefetch[active_op.handle],
            hit_tokens=6144,
            host_indices=active_slots,
            alloc_len=6144,
        )
        # Complete only 4,096 of the 6,144 tokens and free the unused 2,048 tail.
        pipeline.stage_completed_prefetch(
            active_op.handle, 4096, active_op.hash_value[:4]
        )
        host_pool.free(active_slots[4096:])
        staged_hold = pipeline.staged_prefetches[active_op.handle]
        self.assertEqual(staged_hold.occupied_tokens, 6144)
        self.assertEqual(staged_hold.retained_units, 4096)

        parked = _make_hit_op(cache, pipeline, "parked_6144", 6144, page_size=1024)
        pipeline.pending_hit_allocs.append(parked)
        pipeline.pending_write_queue.append(
            _UnifiedBackupIntent(
                snapshot=_make_snapshot(1, ["w_0"], page_size=1024),
                pool=PoolName.KV,
                keys=["w_0"],
                oversize_checked=True,
            )
        )
        staged = []
        _stub_flush_helpers(pipeline, staged, page_size=1024)

        # Staged partial read (4,096 retained) + parked (6,144) fills all 10,240.
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)

        # Moving the same partial read into ongoing_buffer_load_back through
        # _allocate_and_queue_load_back must propagate retained_units=4,096.
        pipeline._ensure_full_capacity = Mock(return_value=True)
        cc.load = Mock(return_value=torch.arange(4096, dtype=torch.int64))
        plan = SimpleNamespace(full_tokens=4096, device_prefix_len=0)
        load_back_state, failure_pool = pipeline._allocate_and_queue_load_back(
            SimpleNamespace(rid="partial_read"), staged_hold, plan, -1, []
        )
        self.assertEqual(failure_pool, "")
        self.assertIsNotNone(load_back_state)
        self.assertEqual(load_back_state.retained_units, 4096)
        del pipeline.staged_prefetches[active_op.handle]
        pipeline.ongoing_buffer_load_back[-1] = load_back_state
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)

    def test_margin_exhausted_skips_active_prefetch_scan_and_subset_sum(self):
        """At 9,216 occupied tokens on a 10,240-token pool (10% margin already
        makes live_cap zero), flush skips walking active prefetches and running
        subset-sum on every retry."""
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=1024, pool_size=10240)
        cc.prefetch_tokens_occupied = 9216
        pipeline.pending_hit_allocs.append(
            _make_hit_op(cache, pipeline, "parked_6144", 6144, page_size=1024)
        )
        pipeline.pending_write_queue.append(
            _UnifiedBackupIntent(
                snapshot=_make_snapshot(1, ["w_0"], page_size=1024),
                pool=PoolName.KV,
                keys=["w_0"],
                oversize_checked=True,
            )
        )
        staged = []
        _stub_flush_helpers(pipeline, staged, page_size=1024)
        pipeline._active_prefetch_unit_sizes = Mock(
            side_effect=AssertionError("should not scan active prefetches")
        )
        pipeline._max_coexisting_active_units = Mock(
            side_effect=AssertionError("should not run subset-sum")
        )

        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)

    def test_shared_arena_reuses_cached_read_bytes_without_rewalking_transfers(self):
        """Launching Full/SWA reads via _queue_prefetch and staging them caches
        their exact byte footprints so retry flushes do not re-walk transfers."""
        cache, cc, pipeline, _ = _make_shared_buffer_cache(
            cap_bytes=40, page_size=1, full_window_pages=1
        )
        cache.prefetch_loaded_tokens_by_reqid = {}
        cache.prefetch_loaded_storage_start_by_reqid = {}

        swa_a = PoolTransfer(
            name=PoolName.SWA,
            keys=["sa0", "sa1", "sa2"],
            host_indices=torch.arange(3, dtype=torch.int64),
        )
        op_a = _make_hit_op(
            cache, pipeline, "active_a", 10, page_size=1, pool_transfers=[swa_a]
        )
        pipeline._queue_prefetch(
            op_a,
            cache.ongoing_prefetch[op_a.handle],
            hit_tokens=10,
            host_indices=torch.arange(10, dtype=torch.int64),
            alloc_len=10,
        )
        self.assertEqual(op_a.buffer_host_occupied_bytes, 23)

        swa_b = PoolTransfer(
            name=PoolName.SWA,
            keys=["sb0"],
            host_indices=torch.arange(1, dtype=torch.int64),
        )
        op_b = _make_hit_op(
            cache, pipeline, "staged_b", 2, page_size=1, pool_transfers=[swa_b]
        )
        cache.ongoing_prefetch[op_b.handle] = cache.ongoing_prefetch[
            op_b.handle
        ]._replace(comp_xfers={ComponentType.SWA: [swa_b]})
        pipeline._queue_prefetch(
            op_b,
            cache.ongoing_prefetch[op_b.handle],
            hit_tokens=2,
            host_indices=torch.arange(2, dtype=torch.int64),
            alloc_len=2,
        )
        pipeline._host_staging_sizes = Mock(
            side_effect=AssertionError("should reuse cached read byte sizes")
        )
        pipeline.stage_completed_prefetch(op_b.handle, 2, op_b.hash_value)
        staged_b = pipeline.staged_prefetches[op_b.handle]
        self.assertIs(staged_b.host_indices, op_b.host_indices)
        self.assertEqual(staged_b.retained_units, op_b.buffer_host_occupied_units)
        self.assertEqual(staged_b.retained_bytes, 5)
        self.assertEqual(pipeline._host_request_units(4, []), 4)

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
        pipeline.pending_write_queue.append(
            _UnifiedBackupIntent(
                snapshot=_make_snapshot(1, ["w_2b"], page_size=1),
                pool=PoolName.KV,
                keys=["w_2b"],
                oversize_checked=True,
            )
        )
        staged = []
        _stub_flush_helpers(pipeline, staged, page_size=1)

        pipeline.flush_pending_writes()
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)

    def test_early_blocked_reuses_admission_and_split_repair_oversize_check(self):
        """Admitted and split-repaired intents reuse their oversize check so
        retries behind a parked hit do not re-run _backup_oversize, while an
        oversize split piece is dropped during queue refresh."""
        cache, cc, pipeline, _ = _make_buffer_cache(page_size=100, pool_size=1000)
        pipeline.pending_hit_allocs.append(
            _make_hit_op(cache, pipeline, "parked_900", 900)
        )

        # 1) Admitted intent sets oversize_checked=True and skips _backup_oversize on retries.
        cache.hicache_storage_pass_prefix_keys = False
        pipeline.write_backlog_cap = 10000
        snap_ok = _make_snapshot(1, ["k0", "k1"])
        cache.tree_core.snapshot_buffer_backup = Mock(return_value=snap_ok)
        pipeline._write_intents = Mock(return_value=[(PoolName.KV, ["k0", "k1"])])
        pipeline._backup_parent_covered = Mock(return_value=True)
        oversize_calls = []
        orig_oversize = BufferModePipeline._backup_oversize.__get__(pipeline)

        def tracked_oversize(kv_tokens, aux_xfers):
            oversize_calls.append((kv_tokens, len(aux_xfers)))
            return orig_oversize(kv_tokens, aux_xfers)

        pipeline._backup_oversize = tracked_oversize
        pipeline.enqueue_backup_intent(1)
        self.assertEqual(len(oversize_calls), 1)
        self.assertTrue(pipeline.pending_write_queue[0].oversize_checked)

        staged = []
        _stub_flush_helpers(pipeline, staged)
        pipeline._backup_oversize = tracked_oversize
        pipeline.flush_pending_writes()
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)
        self.assertEqual(len(oversize_calls), 1)

        # 2) Split repair inherits oversize_checked for non-growing pieces in the
        # same pool, while still checking and dropping a piece that grew oversize.
        pipeline.pending_write_queue.clear()
        pipeline.inflight_backup_pools.clear()
        pipeline._queued_span_refs.clear()
        pipeline.write_backlog_tokens_ = 0
        orig_intent = _UnifiedBackupIntent(
            snapshot=_make_snapshot(10, ["orig_0", "orig_1"]),
            pool=PoolName.KV,
            keys=["orig_0", "orig_1"],
            oversize_checked=True,
        )
        pipeline.pending_write_queue.append(orig_intent)
        pipeline.inflight_backup_pools[10] = {PoolName.KV}
        pipeline._retain_queued_span(orig_intent)

        piece_ok = _make_snapshot(11, ["p_ok_0", "p_ok_1"])
        piece_huge = _make_snapshot(12, [f"p_huge_{i}" for i in range(11)])
        pipeline._validate_backup_intent = Mock(return_value=None)
        pipeline._split_pieces = Mock(return_value=[piece_ok, piece_huge])
        pipeline._write_intents = Mock(
            side_effect=lambda snap: [(PoolName.KV, list(snap.hash_values))]
        )
        pipeline._refresh_pending_backup_intents = (
            BufferModePipeline._refresh_pending_backup_intents.__get__(pipeline)
        )

        oversize_calls.clear()
        states = pipeline._refresh_pending_backup_intents()
        self.assertEqual(oversize_calls, [(1100, 0)])
        self.assertEqual(len(pipeline.pending_write_queue), 1)
        self.assertEqual(pipeline.pending_write_queue[0].snapshot.node_id, 11)
        self.assertTrue(pipeline.pending_write_queue[0].oversize_checked)
        self.assertIn(11, states)
        self.assertNotIn(12, states)

        # Retrying the repaired survivor while early_blocked must not re-run _backup_oversize.
        pipeline._refresh_pending_backup_intents = lambda: states
        pipeline.flush_pending_writes()
        pipeline.flush_pending_writes()
        self.assertEqual(staged, [])
        self.assertEqual(len(pipeline.pending_write_queue), 1)
        self.assertEqual(oversize_calls, [(1100, 0)])

    def test_independent_aux_pool_avail_ge_parked_need_skips_prefetch_scan(self):
        """With avail >= parked_need on an independent aux pool, active reads
        and the parked hit already coexist so blocking the backup skips
        scanning active prefetches (both avail == parked_need and avail > parked_need)."""
        for pool_size, write_keys in ((2, ["m_0"]), (3, ["m_0", "m_1"])):
            with self.subTest(pool_size=pool_size, write_keys=write_keys):
                cache, cc, pipeline, _ = _make_buffer_cache(
                    page_size=100, pool_size=1000
                )
                aux_pool = _SimpleHostPool(size=pool_size, page_size=1, label="mamba")
                cc.mem_pool_host.entry_map[PoolName.MAMBA] = SimpleNamespace(
                    name=PoolName.MAMBA, host_pool=aux_pool
                )
                # 1 slot held by active read -> avail is 1 (== parked_need) or 2 (> parked_need).
                active_aux_slots = aux_pool.alloc(1)
                active_op = _make_hit_op(
                    cache,
                    pipeline,
                    "active_mamba_1",
                    100,
                    pool_transfers=[
                        PoolTransfer(
                            name=PoolName.MAMBA,
                            keys=["a_0"],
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
                    "parked_mamba_1",
                    100,
                    pool_transfers=[
                        PoolTransfer(
                            name=PoolName.MAMBA,
                            keys=["p_0"],
                            hit_policy=PoolHitPolicy.TRAILING_PAGES,
                        )
                    ],
                )
                pipeline.pending_hit_allocs.append(parked_op)
                pipeline.pending_write_queue.append(
                    _UnifiedBackupIntent(
                        snapshot=_make_snapshot(1, write_keys),
                        pool=PoolName.MAMBA,
                        keys=list(write_keys),
                        oversize_checked=True,
                    )
                )
                staged = []
                _stub_flush_helpers(pipeline, staged)
                pipeline._active_aux_prefetch_sizes = Mock(
                    side_effect=AssertionError(
                        "should not scan aux prefetches when avail >= parked_need"
                    )
                )

                pipeline.flush_pending_writes()
                self.assertEqual(staged, [])
                self.assertEqual(len(pipeline.pending_write_queue), 1)


if __name__ == "__main__":
    unittest.main()
