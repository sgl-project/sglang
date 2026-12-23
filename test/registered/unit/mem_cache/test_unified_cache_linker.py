import ctypes
import sys
import threading
import unittest
from array import array
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import product
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    EvictParams,
    InitLoadBackParams,
    InsertParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolEntry,
    DevicePoolGroup,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import (
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
)
from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    ExternalCacheHitMarker,
    LayerWiseLoadCounter,
    TransferReady,
    UnifiedCacheLinker,
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.observability.metrics_collector import RadixCacheMetricsCollector
from sglang.srt.runtime_context import get_context, get_disagg
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.kits.unified_radix_cache import fixtures as shared_cache_suite
from sglang.test.kits.unified_radix_cache.config import (
    CacheConfig,
)
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    node_children,
    node_device_lock_ref,
    node_device_value,
)
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import FAMILY_OF

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=18, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")
from sglang.test.unified_cache_linker_utils import (
    _InMemoryUnifiedCacheLinker,
    _TreeCoreBackendTestMixin,
)


class _RecordedSeries:
    """In-memory stand-in for a prometheus Counter/Gauge/Histogram."""

    def __init__(self, *args, **kwargs):
        self.values = defaultdict(float)
        self.observations = defaultdict(list)

    def labels(self, **labels):
        return _RecordedChild(self, tuple(sorted(labels.items())))


class _RecordedChild:
    def __init__(self, series, key):
        self.series, self.key = series, key

    def inc(self, value=1):
        self.series.values[self.key] += value

    def set(self, value):
        self.series.values[self.key] = value

    def observe(self, value):
        self.series.observations[self.key].append(value)


class _RecordingRadixCacheMetrics(RadixCacheMetricsCollector):
    _counter_cls = _RecordedSeries
    _gauge_cls = _RecordedSeries
    _histogram_cls = _RecordedSeries

    def __init__(self):
        super().__init__(labels={"model_name": "test"})

    @staticmethod
    def value(series, **labels):
        key = tuple(sorted({"model_name": "test", **labels}.items()))
        return series.values.get(key, 0.0)

    @staticmethod
    def observations(series):
        return series.observations.get((("model_name", "test"),), [])


class _FakeLinker(UnifiedCacheLinker):
    def __init__(self):
        self.layer_done_counter = object()
        self.restorable = []
        self.queued_loads = {}
        self.queued_offloads = []
        self.offload_sessions = []
        self.load_landed = True
        self.completed_offloads = []
        self.reset_count = 0
        self.closed = False
        self.pools = {}

    def lookup(self, rid, transfers):
        return list(self.restorable)

    def load(self, rid, transfers):
        self.queued_loads[rid] = list(transfers)
        return True

    def prefetch(self, transfers):
        return None

    def start_layer_wise_loading(self):
        return 3

    def cancel_queued_load(self, rid):
        if rid not in self.queued_loads:
            return False
        del self.queued_loads[rid]
        return True

    def finish_layer_wise_loading(self, counter_index):
        return self.load_landed

    def offload(self, transfers, session_id=None):
        self.queued_offloads.append(list(transfers))
        self.offload_sessions.append(session_id)
        return True

    def num_completed_offloads(self):
        return len(self.completed_offloads)

    def pop_completed_offload(self):
        return self.completed_offloads.pop(0)

    def reset(self):
        self.reset_count += 1

    def close(self):
        self.closed = True


class _FakeExternalTreeCore:
    def __init__(self, nodes=None, offload_transfers=None):
        self.enable_external_cache_linker = False
        self.nodes = nodes or {}
        self.offload_transfers = offload_transfers or [
            PoolTransfer(name=PoolName.KV, keys=["page"])
        ]

    def build_external_linker_offload_transfers(self, node_id):
        node = self.nodes[node_id]
        if node.external_cache_stored or node.write_through_pending_id is not None:
            return None
        return list(self.offload_transfers)

    def mark_external_linker_offload_pending(self, node_id):
        node = self.nodes[node_id]
        assert (
            not node.external_cache_stored and node.write_through_pending_id is None
        ), "invalid external offload state"
        node.write_through_pending_id = node_id

    def finish_external_linker_offload(self, node_ids, ack_id, success):
        nodes = [self.nodes[node_id] for node_id in node_ids]
        assert all(node.write_through_pending_id == ack_id for node in nodes), (
            "invalid external offload state"
        )
        for node in nodes:
            node.write_through_pending_id = None
            node.external_cache_stored |= success


def _cache_for_wrapper(**kwargs):
    defaults = {
        "_components_tuple": (),
        "components": {},
        "tree_core": SimpleNamespace(enable_external_cache_linker=False),
        "tree_components": (ComponentType.FULL,),
        "write_through_threshold": 256,
        "pp_size": 1,
        "pp_group": None,
        "metrics_collector": None,
        "token_to_kv_pool_allocator": None,
        "prefetch_rejected_tokens_by_reqid": {},
    }
    defaults.update(kwargs)
    # The stand-in's window slots, as a tree with these slots reports them.
    windows = tuple(
        dict.fromkeys(
            ct
            for ct in (*defaults["tree_components"], *defaults["components"])
            if FAMILY_OF.get(ct) == TREE_WINDOW
        )
    )
    defaults.setdefault("window_slots", lambda: windows)
    return SimpleNamespace(**defaults)


class TestMooncakePrefetch(CustomTestCase):
    def test_lookup_runs_on_dedicated_worker(self):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.load_mode = "prefetch"
        linker.lookup_queue = Queue()
        linker.lookup = MagicMock(return_value=[1, 3])
        linker.lookup_thread = threading.Thread(target=linker.lookup_thread_func)
        linker.lookup_thread.start()

        def stop():
            linker.lookup_queue.put(None)
            linker.lookup_thread.join(5)
            assert not linker.lookup_thread.is_alive()

        self.addCleanup(stop)

        future = linker.submit_lookup(
            "rid", [PoolTransfer(name=PoolName.KV, keys=["page"])]
        )

        assert future is not None
        assert future.result(timeout=5) == [1, 3]
        linker.lookup.assert_called_once()

    def _linker(self, read):
        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.load_mode = "prefetch"
        linker.staging = None
        linker.num_layers = 2
        linker.page_size = 2
        linker.layer_done_counter = LayerWiseLoadCounter(2)
        linker.gc_frozen = True
        linker.pending_loads, linker.broadcast_loads = {}, {}
        (
            linker.lookup_queue,
            linker.load_queue,
            linker.offload_queue,
            linker.offload_results,
        ) = (Queue() for _ in range(4))
        buffers = [torch.zeros((8, 2), dtype=torch.uint8) for _ in range(2)]
        pool = DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            components=[buffers],
            layer_mapping={0: 0, 1: 1},
            page_size=2,
            rows_are_pages=False,
        )
        linker.pools = {PoolName.KV: pool}
        linker.pool_group = DevicePoolGroup([pool], 2, page_size=2)
        # Keep real pointer packing and byte-count validation; fake only transport.
        linker.storage = MooncakeStore.__new__(MooncakeStore)
        linker.storage.registered_pools = linker.pools
        linker.storage.config_prefix = None
        linker.storage.unified_suffixes = None
        linker.storage.mla_suffix = "cp0_pp0"
        linker.storage.store = SimpleNamespace(batch_get_into_multi_buffers=read)
        linker.load_thread = threading.Thread(target=linker.load_thread_func)
        linker.load_thread.start()
        linker._evict_offload_executor = ThreadPoolExecutor(max_workers=1)

        def stop():
            linker.load_queue.put(None)
            linker.load_thread.join(5)
            linker._evict_offload_executor.shutdown(wait=True)
            assert not linker.load_thread.is_alive()

        self.addCleanup(stop)
        return linker, buffers

    def _prefetch(self, linker, synchronize=lambda: None, indices=(4, 5)):
        transfer = PoolTransfer(
            name=PoolName.KV, keys=["page"], device_indices=torch.tensor(indices)
        )
        ready = TransferReady(SimpleNamespace(synchronize=synchronize))
        with patch.object(linker, "record_transfer_ready", return_value=ready):
            return linker.prefetch([transfer])

    def test_all_layers_and_queued_cancellation_quiesce_before_reset(self):
        """Neither publication nor reset may overtake the final device write."""
        ready, waiting, last_layer, release = (threading.Event() for _ in range(4))

        def synchronize():
            waiting.set()
            assert ready.wait(5)

        def read(keys, pointers, sizes):
            assert threading.current_thread() is linker.load_thread
            for layer, (pointer, size) in enumerate(zip(pointers[0], sizes[0])):
                if layer == 1:
                    last_layer.set()
                    assert release.wait(5)
                ctypes.memset(pointer, layer + 1, size)
            return [sum(sizes[0])]

        linker, buffers = self._linker(read)
        self.addCleanup(ready.set)
        self.addCleanup(release.set)
        future = self._prefetch(linker, synchronize)
        assert waiting.wait(5)
        assert not future.done()
        assert not any(torch.any(buffer) for buffer in buffers)
        ready.set()
        assert last_layer.wait(5)
        assert not future.done()
        assert buffers[0][4:6].tolist() == [[1, 1], [1, 1]]
        assert not torch.any(buffers[1])
        canceled = self._prefetch(linker, indices=(2, 3))
        later = self._prefetch(linker, indices=(6, 7))
        assert canceled.cancel() and not future.cancel()
        joining = threading.Event()
        join = linker.load_queue.join

        def wait_for_writer():
            joining.set()
            join()

        with (
            patch.object(linker.load_queue, "join", wait_for_writer),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            reset = executor.submit(linker.reset)
            try:
                assert joining.wait(5)
                assert not reset.done()
            finally:
                release.set()
            reset.result(timeout=5)
        assert future.result(timeout=5) and later.result(timeout=5)
        assert canceled.cancelled()
        assert linker.layer_done_counter.producer_index == -1
        for layer, buffer in enumerate(buffers):
            assert buffer[4:].tolist() == [[layer + 1] * 2] * 4
            assert not torch.any(buffer[:4])

    def test_short_read_or_exception_returns_failure(self):
        for failure in ("short", "exception"):
            with self.subTest(failure=failure):

                def read(keys, pointers, sizes, failure=failure):
                    ctypes.memset(pointers[0][0], 1, sizes[0][0])
                    if failure == "exception":
                        raise RuntimeError("Store lost the final layer")
                    return [sizes[0][0]]

                linker, buffers = self._linker(read)
                assert not self._prefetch(linker).result(timeout=5)
                assert torch.any(buffers[0])
                assert not torch.any(buffers[1])


class _StagedLayerPool:
    def __init__(self, rows, row_bytes, mapped_layers):
        self.row = row_bytes
        self.mapped = mapped_layers
        self.layers = {
            layer: torch.zeros(rows * row_bytes, dtype=torch.uint8, device="cuda")
            for layer in mapped_layers
        }

    def prepare_locations(self, host_indices):
        return list(host_indices)

    def get_prepared_layers_range_meta(self, locations, layers):
        layers = [layer for layer in layers if layer in self.mapped]
        ptrs = [
            [self.layers[layer].data_ptr() + row * self.row for layer in layers]
            for row in locations
        ]
        offsets = [[i * self.row for i in range(len(layers))] for _ in locations]
        return ptrs, [[self.row] * len(layers) for _ in locations], offsets


class _StagedObjectStore:
    def __init__(self, objects, staging):
        self.objects = objects
        self.staging = staging
        self.calls = []
        self.open_sessions = set()

    def batch_get_session_start(self, keys):
        self.open_sessions.update(keys)
        return [0] * len(keys)

    def batch_get_session_end(self, keys):
        self.open_sessions.difference_update(keys)

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        self.calls.append(len(keys))
        for key, (ptr,), (size,), (offset,) in zip(keys, ptrs, sizes, offsets):
            assert key in self.open_sessions
            start = ptr - self.staging.data_ptr()
            self.staging[start : start + size] = self.objects[key][
                offset : offset + size
            ]
        return [sum(s) for s in sizes]


class TestFullComponentSuicidalEvictionGuard(CustomTestCase):
    """A LOAD transfer that even full eviction cannot fit must not evict."""

    def _component(self, available, evictable, fit):
        from sglang.srt.mem_cache.unified_cache.components.full import FullComponent

        storage = SimpleNamespace(
            units_fit=lambda sub_pool, count: fit,
            available_units=lambda sub_pool: available,
            take_units=MagicMock(return_value=torch.arange(8, dtype=torch.int64)),
        )
        slot = SimpleNamespace(component="FULL")
        params = SimpleNamespace(tree_slots=(slot,))
        cache = SimpleNamespace(
            page_size=1,
            enable_session_radix_cache=False,
            token_to_kv_pool_allocator=SimpleNamespace(),
            evictable_size=lambda: evictable,
            evict_for_alloc=MagicMock(),
        )
        comp = FullComponent(cache, params, slot)
        comp.storage_and_sub_pool = lambda: (storage, "full")
        return comp, storage

    def test_impossible_fit_returns_none_without_evicting(self):
        comp, storage = self._component(available=4, evictable=2, fit=False)
        with patch(
            "sglang.srt.mem_cache.unified_cache.components.full.shares_memory",
            return_value=False,
        ):
            result = comp.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, ["k"] * 8
            )
        self.assertIsNone(result)
        comp.cache.evict_for_alloc.assert_not_called()
        storage.take_units.assert_not_called()

    def test_possible_fit_evicts_and_allocates(self):
        comp, storage = self._component(available=4, evictable=6, fit=False)
        with patch(
            "sglang.srt.mem_cache.unified_cache.components.full.shares_memory",
            return_value=False,
        ):
            result = comp.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, ["k"] * 8
            )
        self.assertIsNotNone(result)
        comp.cache.evict_for_alloc.assert_called_once()
        storage.take_units.assert_called_once()

    def test_shared_memory_pool_still_evicts(self):
        # On shared-memory allocators eviction is the allocator's own decision.
        comp, storage = self._component(available=0, evictable=0, fit=False)
        with patch(
            "sglang.srt.mem_cache.unified_cache.components.full.shares_memory",
            return_value=True,
        ):
            result = comp.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, ["k"] * 8
            )
        self.assertIsNotNone(result)
        comp.cache.evict_for_alloc.assert_called_once()


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestStagedLoad(CustomTestCase):
    def setUp(self):
        self.rows = [5, 0, 3, 6, 1, 4, 2]
        self.pools = {
            PoolName.KV: _StagedLayerPool(
                rows=8, row_bytes=40, mapped_layers=[0, 1, 2]
            ),
            PoolName.INDEXER: _StagedLayerPool(
                rows=8, row_bytes=24, mapped_layers=[0, 2]
            ),
        }
        self.keys = {
            name: [f"{name.value}{i}" for i in range(7)] for name in self.pools
        }
        self.objects = {
            key: torch.randint(
                0,
                256,
                (len(pool.mapped) * pool.row,),
                dtype=torch.uint8,
                device="cuda",
            )
            for name, pool in self.pools.items()
            for key in self.keys[name]
        }
        linker = object.__new__(MooncakeDirectLinker)
        linker.num_layers = 3
        linker.device = torch.cuda.current_device()
        linker.load_stream = torch.cuda.Stream()
        linker.staging = torch.zeros(3 * 128, dtype=torch.uint8, device="cuda")
        self.store = _StagedObjectStore(self.objects, linker.staging)
        linker.storage = SimpleNamespace(
            store=self.store,
            _get_hybrid_page_component_keys=lambda keys, transfer: (keys, None),
            _tag_keys=lambda keys: keys,
        )
        linker.pools = self.pools
        linker.load_layer_group = 1
        linker.layer_done_counter = LayerWiseLoadCounter(3)
        self.linker = linker
        self.transfers = [
            PoolTransfer(name=name, keys=self.keys[name], host_indices=self.rows)
            for name in self.pools
        ]

    def assert_rows_landed(self):
        self.assertGreater(len(self.store.calls), 1)
        self.assertFalse(self.store.open_sessions)
        for name, pool in self.pools.items():
            for key, row in zip(self.keys[name], self.rows):
                for i, layer in enumerate(pool.mapped):
                    self.assertTrue(
                        torch.equal(
                            pool.layers[layer][row * pool.row : (row + 1) * pool.row],
                            self.objects[key][i * pool.row : (i + 1) * pool.row],
                        ),
                        (key, layer),
                    )

    def test_layer_wise_chunks_mixing_pools_land_every_row(self):
        index = self.linker.layer_done_counter.update_producer()
        self.linker.load_layer_wise(index, [self.transfers])
        self.assertTrue(self.linker.layer_done_counter.finish(index))
        self.assert_rows_landed()

    def test_prefetch_lands_every_row_and_closes_sessions(self):
        self.assertTrue(self.linker.load_all_layers(self.transfers))
        self.assert_rows_landed()


class TestLinkerDevicePrefetch(CustomTestCase):
    def _fixture(
        self,
        *,
        swa=False,
        mamba=False,
        policy="wait_complete",
        session=False,
        metrics=None,
        load_mode="prefetch",
        async_lookup=True,
    ):
        cfg = CacheConfig(
            page_size=1 if mamba else 2,
            components=(ComponentType.FULL,)
            + ((ComponentType.SWA,) if swa else ())
            + ((ComponentType.MAMBA,) if mamba else ()),
            sliding_window_size=2 if swa else None,
            kv_size=32,
            num_layers=2,
            full_attention_layer_ids=(0,),
        )
        with patch.object(shared_cache_suite, "get_device", return_value="cpu"):
            cache, allocator, _ = build_fixture(
                cfg, enable_session_radix_cache=session, tree_core_backend="python"
            )
        cache.metrics_collector = metrics
        backend = _FakeLinker()
        if swa:
            backend.pools[PoolName.SWA] = object()
        backend.load_mode = load_mode
        backend.prefetch_policy = policy
        if async_lookup:
            backend.prefetch_async_lookup = True
        backend.lookup_futures = []
        backend.prefetch_futures = []

        def submit_lookup(rid, transfers):
            future = Future()
            backend.lookup_futures.append(future)
            return future

        def submit(transfers):
            future = Future()
            backend.prefetch_futures.append(future)
            return future

        backend.submit_lookup = MagicMock(side_effect=submit_lookup)
        backend.prefetch = MagicMock(side_effect=submit)
        backend.lookup = MagicMock(wraps=backend.lookup)
        backend.restorable = list(range(1, 6 // cfg.page_size + 1))
        with get_context().override_server_args(
            hicache_storage_prefetch_policy="best_effort",
            unified_cache_external_linker_config={
                "load_mode": "prefetch",
                "prefetch_policy": policy,
                "prefetch_timeout_base": 1,
                "prefetch_timeout_per_ki_token": 512,
            },
        ):
            cache.init_cache_linker(backend)
        self.addCleanup(cache.linker.close)
        self.addCleanup(
            lambda: [
                f.set_result(False) for f in backend.prefetch_futures if not f.done()
            ]
        )
        self.addCleanup(
            lambda: [f.set_result([]) for f in backend.lookup_futures if not f.done()]
        )
        return cache, backend, self._request(), allocator

    def _request(self, rid="prefetch", start=1, attempt=0):
        req = Req(
            rid=rid,
            origin_input_text=None,
            origin_input_ids=array("q", range(start, start + 7)),
            sampling_params=SamplingParams(max_new_tokens=1),
        )
        req.cache_request_handle = CacheRequestHandle(rid, attempt)
        return req

    def _match(self, cache, req):
        return cache.match_prefix(
            MatchPrefixParams(key=RadixKey(req.origin_input_ids[:-1]))
        )

    def _assert_balanced(self, cache, allocator):
        full = getattr(allocator, "full_attn_allocator", allocator)
        free = full.available_size()
        assert free + cache.full_evictable_size() + cache.full_protected_size() == 32
        if ComponentType.SWA in cache.components:
            free = allocator.swa_attn_allocator.available_size()
            window = cache.window_sub_pool_of_slot(ComponentType.SWA)
            assert (
                free
                + cache.window_evictable_size(window)
                + cache.window_protected_size(window)
                == 32
            )
        if ComponentType.MAMBA in cache.components:
            free = allocator.state_slots.available_size()
            assert (
                free + cache.mamba_evictable_size() + cache.mamba_protected_size() == 20
            )

    def _enqueue(self, cache, req, *, complete_lookup=True):
        # Exercise the real scheduler hook without simulating its entire loop.
        backend = cache.linker.cache_linker
        submitted = len(backend.lookup_futures)
        scheduler = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            enable_hicache_storage=False,
            enable_lmcache=False,
            tree_cache=cache,
        )
        Scheduler._prefetch_kvcache(scheduler, req)
        if complete_lookup and len(backend.lookup_futures) > submitted:
            backend.lookup_futures[-1].set_result(list(backend.restorable))
            cache.linker.check_prefetch_events()

    def test_prefetch_lookup_is_non_blocking_and_allocates_only_after_hit(self):
        cache, backend, req, allocator = self._fixture()
        available = allocator.available_size()

        self._enqueue(cache, req, complete_lookup=False)

        assert len(backend.lookup_futures) == 1
        assert not backend.lookup.called
        assert not backend.prefetch_futures
        assert allocator.available_size() == available
        assert not cache.check_prefetch_progress(req.cache_request_handle)

        backend.lookup_futures[0].set_result(list(backend.restorable))
        cache.linker.check_prefetch_events()

        assert len(backend.prefetch_futures) == 1
        assert allocator.available_size() == available - 6

    def test_layer_wise_hit_needs_this_rank_to_hold_the_agreed_prefix(self):
        """A layer-wise hit agreed below this rank's longest hit is kept only if this rank can lease it; agreeing ranks pay no extra collective."""
        for peer_pages, relookup, hit_tokens, reduced_sizes in (
            (2, [2, 3], 4, [5, 1]),
            (2, [], 0, [5, 1]),
            (3, None, 6, [5]),
        ):
            with self.subTest(peer_pages=peer_pages, relookup=relookup):
                cache, backend, req, _ = self._fixture(swa=True, load_mode="layer_wise")
                results = iter(([2, 3], relookup))
                leased = set()
                reduced = []

                def lookup(rid, transfers):
                    pages = len(
                        next(t for t in transfers if t.name == PoolName.KV).keys
                    )
                    hits = [p for p in next(results) if p <= pages]
                    leased.update(hits[-1:])
                    return hits

                def peer_restores(value, op):
                    reduced.append(value.numel())
                    if value.numel() > 1:
                        num_pages = value.numel() - 2
                        value[peer_pages + 1 : -1] = 0
                        value[-1] = min(int(value[-1]), num_pages - peer_pages)

                backend.lookup = lookup
                cache._all_reduce_attn_groups = peer_restores
                match = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(req.origin_input_ids[:-1]), req=req)
                )
                assert match.host_hit_length == hit_tokens
                assert not hit_tokens or hit_tokens // 2 in leased
                assert reduced == reduced_sizes

    def test_prefetch_starts_load_immediately_with_default_sync_lookup(self):
        cache, backend, req, allocator = self._fixture(async_lookup=False)
        available = allocator.available_size()

        self._enqueue(cache, req, complete_lookup=False)

        assert backend.lookup.call_count == 1
        assert not backend.lookup_futures
        assert len(backend.prefetch_futures) == 1
        assert allocator.available_size() == available - 6

        backend.prefetch_futures[0].set_result(True)
        cache.linker.check_prefetch_events()

        assert self._match(cache, req).device_prefix_len == 6

    def test_publication_owns_swa_and_mamba_slots_and_frees_racing_duplicates(self):
        for mamba in (False, True):
            with self.subTest(mamba=mamba):
                cache, backend, req, allocator = self._fixture(swa=True, mamba=mamba)
                requests = (req, self._request("duplicate"))
                for request in requests:
                    self._enqueue(cache, request)
                transfers = [
                    {t.name: t for t in submitted.args[0]}
                    for submitted in backend.prefetch.call_args_list
                ]
                if mamba:
                    state = allocator.state
                    storage = cache.kv_storage()
                    sub_pool = storage.tree_sub_pool(ComponentType.MAMBA.name)
                    states = state.pool.mamba_cache
                    # The recycled slot's replay cursor is not stored state.
                    state.pool.replayssm_write_pos = torch.full((21,), 7)
                    for i, transfer in enumerate(transfers, 1):
                        mamba_transfer = transfer[PoolName.MAMBA]
                        assert mamba_transfer.keys == transfer[PoolName.KV].keys[-1:]
                        for buffer in [*states.conv, states.temporal]:
                            buffer[:, mamba_transfer.device_indices] = 11 * i
                    assert not any(r.kv.holds_mamba for r in requests)
                    assert cache.mamba_protected_size() == 2
                loaded = transfers[0][PoolName.KV].device_indices
                assert not cache.check_prefetch_progress(req.cache_request_handle)
                assert self._match(cache, req).device_prefix_len == 0
                assert allocator.full_to_swa_index_mapping[loaded].tolist() == [0] * 6
                self._assert_balanced(cache, allocator)
                for future in backend.prefetch_futures:
                    future.set_result(True)
                    cache.check_hicache_events()
                    self._assert_balanced(cache, allocator)
                assert cache.check_prefetch_progress(req.cache_request_handle)
                result = cache.match_prefix(
                    MatchPrefixParams(
                        key=RadixKey(req.origin_input_ids[:-1]),
                        req=req,
                        cow_mamba=mamba,
                    )
                )
                assert result.device_prefix_len == 6
                assert torch.equal(
                    cache.path_device_indices(result.last_device_node), loaded
                )
                assert torch.equal(
                    allocator.translate_loc_from_full_to_swa(loaded[-2:]),
                    transfers[0][PoolName.SWA].device_indices,
                )
                if mamba:
                    source = transfers[0][PoolName.MAMBA].device_indices
                    assert torch.equal(req.kv.mamba_cow_src_index, source)
                    assert int(req.kv.mamba_pool_idx) != int(source)
                    assert not req.kv.mamba_needs_clear
                    dst = req.kv.mamba_pool_idx.unsqueeze(0)
                    storage.copy_state(sub_pool, req.kv.mamba_cow_src_index, dst)
                    assert all(
                        torch.all(b[:, dst] == 11)
                        for b in [*states.conv, states.temporal]
                    )
                    assert state.pool.replayssm_write_pos[source].item() == 0
                    storage.release_state(sub_pool, req)
                    assert allocator.state_slots.available_size() == 19
                cache.linker.release_request(req.cache_request_handle)
                assert self._match(cache, req).device_prefix_len == 6
                assert allocator.full_attn_allocator.available_size() == 26
                assert allocator.swa_attn_allocator.available_size() == 30
                assert not backend.queued_loads
                cache.evict(
                    EvictParams(
                        num_tokens=6,
                        window_num_tokens={
                            cache.window_sub_pool_of_slot(ComponentType.SWA): 2
                        },
                        mamba_num=int(mamba),
                    )
                )
                assert allocator.full_attn_allocator.available_size() == 32
                assert allocator.swa_attn_allocator.available_size() == 32
                if mamba:
                    assert allocator.state_slots.available_size() == 20
                self._assert_balanced(cache, allocator)
                cache.sanity_check()

    def test_failure_falls_back_but_pending_peer_keeps_private_slots(self):
        for outcome, mamba in product(
            ("local-failure", "peer-failure", "peer-pending"), (False, True)
        ):
            with self.subTest(outcome=outcome, mamba=mamba):
                cache, backend, req, allocator = self._fixture(swa=True, mamba=mamba)
                self._enqueue(cache, req)
                backend.prefetch_futures[-1].set_result(outcome != "local-failure")

                def reduce(verdict, op, outcome=outcome):
                    if outcome == "peer-failure":
                        verdict[..., 1] = 0
                    elif outcome == "peer-pending":
                        verdict[..., 0] = 0

                cache._all_reduce_attn_groups = reduce
                cache.linker.check_prefetch_events()
                assert self._match(cache, req).device_prefix_len == 0
                pending = outcome == "peer-pending"
                assert (
                    cache.check_prefetch_progress(req.cache_request_handle) != pending
                )
                assert allocator.full_attn_allocator.available_size() == (
                    26 if pending else 32
                )
                assert allocator.swa_attn_allocator.available_size() == (
                    30 if pending else 32
                )
                self._assert_balanced(cache, allocator)
                if pending:
                    cache._all_reduce_attn_groups = lambda value, op: None
                    cache.linker.check_prefetch_events()
                    assert self._match(cache, req).device_prefix_len == 6
                else:
                    assert cache.linker.load_back(req) == (0, req.last_node)
                cache.sanity_check()

    def test_admission_policy_and_timeout_begin_at_first_blocked_poll(self):
        """Stopping admission cannot recycle an in-flight writer's private slots."""
        for (policy, outcome), mamba in product(
            (
                ("best_effort", "queued"),
                ("best_effort", "running"),
                ("best_effort", "ready"),
                ("wait_complete", "running"),
                ("timeout", "local"),
                ("timeout", "peer"),
            ),
            (False, True),
        ):
            with self.subTest(policy=policy, outcome=outcome, mamba=mamba):
                cache, backend, req, allocator = self._fixture(
                    swa=True, mamba=mamba, policy=policy
                )
                self._enqueue(cache, req)
                handle, future = req.cache_request_handle, backend.prefetch_futures[-1]
                if outcome != "queued":
                    assert future.set_running_or_notify_cancel()
                if outcome == "ready":
                    future.set_result(True)
                state = cache.linker.prefetches[handle]
                assert state.wait_started is None and state.timeout_s == 4
                clock = SimpleNamespace(now=1000.0, peer=False, verdicts=[])

                def reduce(verdict, op, clock=clock):
                    if op == torch.distributed.ReduceOp.MAX:
                        clock.verdicts.append(verdict.item())
                        if clock.peer:
                            verdict.fill_(1)

                cache._all_reduce_attn_groups = reduce
                with patch(
                    "sglang.srt.mem_cache.unified_cache.unified_cache_linker.time",
                    SimpleNamespace(perf_counter=lambda clock=clock: clock.now),
                ):
                    assert cache.check_prefetch_progress(handle) == (
                        policy == "best_effort"
                    )
                    if policy == "timeout":
                        assert state.wait_started == 1000.0
                        clock.now, clock.peer = 1000.1, outcome == "peer"
                        assert cache.check_prefetch_progress(handle) == clock.peer
                        if not clock.peer:
                            clock.now = 1004.1
                            assert cache.check_prefetch_progress(handle)
                        assert clock.verdicts[-1] == (outcome == "local")
                    elif policy == "wait_complete":
                        clock.now = 10000.0
                        assert not cache.check_prefetch_progress(handle)
                assert allocator.available_size() == 26
                self._assert_balanced(cache, allocator)
                if not future.done():
                    future.set_result(True)
                cache.linker.check_prefetch_events()
                assert cache.check_prefetch_progress(handle)
                hit = policy == "wait_complete" or outcome == "ready"
                assert self._match(cache, req).device_prefix_len == (6 if hit else 0)
                assert allocator.available_size() == (26 if hit else 32)
                self._assert_balanced(cache, allocator)
                cache.sanity_check()

    def test_out_of_order_completions_isolate_rids_and_reused_attempts(self):
        cache, backend, old, allocator = self._fixture()
        prefix = allocator.alloc(2)
        cache.insert(
            InsertParams(
                key=RadixKey(old.origin_input_ids[:2]), value=prefix, inserted_len=2
            )
        )
        other, new = self._request("other", start=11), self._request(attempt=1)
        for req in (old, other, new):
            self._enqueue(cache, req)
            assert backend.prefetch_futures[-1].set_running_or_notify_cancel()
        first, second, third = backend.prefetch_futures
        new_slots = backend.prefetch.call_args.args[0][0].device_indices.clone()
        anchor = old.last_node
        cache.linker.release_request(old.cache_request_handle)
        cache.linker.check_prefetch_events()
        self._enqueue(cache, new)
        assert len(backend.prefetch_futures) == 3
        assert len(cache.linker.prefetches) == 3 and allocator.available_size() == 16
        assert cache.check_prefetch_progress(old.cache_request_handle)
        assert node_device_lock_ref(cache, anchor, ComponentType.FULL) == 2
        self._assert_balanced(cache, allocator)
        third.set_result(True)
        cache.linker.check_prefetch_events()
        result = self._match(cache, new)
        assert torch.equal(
            cache.path_device_indices(result.last_device_node),
            torch.cat([prefix, new_slots]),
        )
        assert node_device_lock_ref(cache, anchor, ComponentType.FULL) == 1
        assert not cache.check_prefetch_progress(other.cache_request_handle)
        first.set_result(True)
        cache.linker.check_prefetch_events()
        assert old.cache_request_handle not in cache.prefetch_loaded_tokens_by_reqid
        assert cache.prefetch_loaded_tokens_by_reqid[new.cache_request_handle] == 4
        assert node_device_lock_ref(cache, anchor, ComponentType.FULL) == 0
        self._assert_balanced(cache, allocator)
        assert torch.equal(
            cache.path_device_indices(result.last_device_node),
            torch.cat([prefix, new_slots]),
        )
        second.set_result(True)
        cache.linker.check_prefetch_events()
        assert not cache.linker.prefetches
        assert self._match(cache, other).device_prefix_len == 6
        assert allocator.available_size() == 20
        cache.evict(EvictParams(num_tokens=12))
        assert allocator.available_size() == 32
        cache.sanity_check()

    def test_prefetch_marks_restored_prefix_stored_and_skips_reoffload(self):
        cache, backend, req, allocator = self._fixture()
        offloaded = []
        backend.offload = lambda transfers, session_id=None: (
            offloaded.append(transfers) or True
        )

        self._enqueue(cache, req)
        backend.prefetch_futures[-1].set_result(True)
        cache.linker.check_prefetch_events()

        match = self._match(cache, req)
        assert match.device_prefix_len == 6
        assert cache.tree_core.is_external_cache_stored(match.last_device_node)
        assert offloaded == []

        prefix = cache.path_device_indices(match.last_device_node)
        new_slots = allocator.alloc(2)
        extended = array("q", range(1, 9))
        cache.insert(
            InsertParams(
                key=RadixKey(extended),
                value=torch.cat([prefix, new_slots]),
                prev_prefix_len=6,
                inserted_len=6,
            )
        )
        assert len(offloaded) == 1
        (kv_offload,) = offloaded[0]
        assert len(kv_offload.keys) == 1
        self._assert_balanced(cache, allocator)

    def test_select_prefetch_path_receives_empty_list_on_lookup_error_and_reduces(self):
        cache, backend, req, allocator = self._fixture(async_lookup=True)
        seen_results = []
        reduce_calls = []

        def select_path(result, num_pages, prefetch_size, reduce):
            seen_results.append(result)
            mask = torch.zeros(num_pages + 1, dtype=torch.int)
            if isinstance(result, tuple):
                for page in result[0]:
                    mask[page] = 1
            reduce(mask, torch.distributed.ReduceOp.MIN)
            reduce_calls.append(mask.tolist())
            return int(mask.sum().item()), backend.prefetch

        backend.select_prefetch_path = select_path

        self._enqueue(cache, req, complete_lookup=False)
        backend.lookup_futures[-1].set_exception(RuntimeError("lookup boom"))
        with self.assertLogs(
            "sglang.srt.mem_cache.unified_cache.unified_cache_linker",
            level="WARNING",
        ):
            cache.linker.check_prefetch_events()

        assert seen_results == [[]]
        assert len(reduce_calls) == 1
        assert all(v == 0 for v in reduce_calls[0])
        assert not backend.prefetch.called
        assert not cache.linker.prefetches
        self._assert_balanced(cache, allocator)

    def test_publish_inserted_kv_locks_until_sync_and_cleans_up_on_error_or_reset(self):
        """publish_inserted_kv must hold a tree lock until the packed all-reduce
        drains completion, and release the lock on error or reset."""
        cache, backend, _, allocator = self._fixture(async_lookup=True)
        backend.offload = lambda transfers, session_id=None: False
        backend.publishes_inserted_kv = True
        pub_futures: list[Future] = []
        fail_next = {"value": False}

        def publish_fn(transfers):
            if fail_next["value"]:
                raise RuntimeError("publish boom")
            fut: Future = Future()
            pub_futures.append(fut)
            return fut

        backend.publish_inserted_kv = publish_fn

        slots = allocator.alloc(4)
        res = cache.insert(
            InsertParams(key=RadixKey(array("q", range(1, 5))), value=slots)
        )
        assert len(pub_futures) == 1
        assert len(cache.linker.pending_publications) == 1
        # Node stays locked while publication is in flight.
        assert cache.evictable_size() == 0

        cache.linker.check_prefetch_events()
        assert len(cache.linker.pending_publications) == 1

        pub_futures[0].set_result(None)
        cache.linker.check_prefetch_events()
        assert len(cache.linker.pending_publications) == 0
        assert cache.evictable_size() == 4

        # Exception during publish must not leak lock ref.
        fail_next["value"] = True
        with self.assertRaisesRegex(RuntimeError, "publish boom"):
            cache.linker.publish_inserted_kv(res.last_device_node)
        assert len(cache.linker.pending_publications) == 0
        assert cache.evictable_size() == 4

        # Reset must release locks for still-pending publications.
        fail_next["value"] = False
        cache.linker.publish_inserted_kv(res.last_device_node)
        assert len(cache.linker.pending_publications) == 1
        cache.linker.reset()
        assert len(cache.linker.pending_publications) == 0
        assert cache.evictable_size() == 4
        self._assert_balanced(cache, allocator)

    def test_unsupported_load_mode_rejected_by_wrapper(self):
        cache, backend, _, _ = self._fixture()
        backend.supported_load_modes = ("prefetch",)
        backend.load_mode = "layer_wise"
        with self.assertRaisesRegex(ValueError, "does not support load_mode"):
            UnifiedCacheLinkerWrapper(cache, backend)

    def test_peer_hint_forwarded_only_when_supported_and_header_bounded(self):
        from sglang.srt.entrypoints.openai.serving_chat import (
            _inject_supernode_peer_hint,
        )

        # Header injection honors <= 256 byte cap and ignores oversized headers.
        params_ok: dict = {}
        _inject_supernode_peer_hint(
            SimpleNamespace(headers={"x-sgl-supernode-peer": "http://peer:8000"}),
            params_ok,
        )
        assert params_ok["custom_params"]["supernode_peer"] == "http://peer:8000"
        params_too_long: dict = {}
        _inject_supernode_peer_hint(
            SimpleNamespace(headers={"x-sgl-supernode-peer": "x" * 257}),
            params_too_long,
        )
        assert "custom_params" not in params_too_long

        for supported, expected_hint in ((False, None), (True, "http://peer:8000")):
            with self.subTest(supported=supported):
                cache, backend, req, allocator = self._fixture(async_lookup=True)
                backend.supports_peer_hint = supported
                req.sampling_params = SimpleNamespace(
                    custom_params={"supernode_peer": "http://peer:8000"}
                )
                seen_hints = []
                orig_submit = backend.submit_lookup

                def record_submit(rid, transfers, peer_hint=None):
                    seen_hints.append(peer_hint)
                    return orig_submit(rid, transfers)

                backend.submit_lookup = record_submit
                self._enqueue(cache, req, complete_lookup=False)
                assert seen_hints == [expected_hint]
                backend.lookup_futures[-1].set_result([])
                cache.linker.reset()
                self._assert_balanced(cache, allocator)

    def test_miss_refusal_or_no_capacity_can_retry_but_active_read_is_deduplicated(
        self,
    ):
        for async_lookup, unavailable in product(
            (False, True), ("miss", "refusal", "capacity")
        ):
            with self.subTest(async_lookup=async_lookup, unavailable=unavailable):
                cache, backend, req, allocator = self._fixture(
                    async_lookup=async_lookup
                )
                occupied = allocator.alloc(28) if unavailable == "capacity" else None
                if unavailable == "miss":
                    backend.restorable = []
                available = allocator.available_size()
                with patch.object(backend, "prefetch", return_value=None):
                    self._enqueue(cache, req)
                assert cache.check_prefetch_progress(req.cache_request_handle)
                assert not cache.linker.prefetches
                assert not backend.prefetch.called
                assert not backend.queued_loads
                assert allocator.available_size() == available
                if occupied is not None:
                    allocator.free(occupied)
                backend.restorable = [1, 2, 3]
                self._enqueue(cache, req)
                self._enqueue(cache, req)
                lookup = backend.submit_lookup if async_lookup else backend.lookup
                assert lookup.call_count == 2
                assert len(backend.prefetch_futures) == 1
                backend.prefetch_futures[-1].set_result(True)
                cache.check_hicache_events()
                assert self._match(cache, req).device_prefix_len == 6
                self._assert_balanced(cache, allocator)
                cache.sanity_check()

    def test_published_prefetch_is_covered_by_its_session_while_queued(self):
        cache, backend, req, allocator = self._fixture(session=True)
        req.session_id = "s"
        req.session_generation = cache.ensure_session_generation("s")
        self._enqueue(cache, req)
        backend.prefetch_futures[-1].set_result(True)
        cache.linker.check_prefetch_events()
        published = self._match(cache, req).last_device_node
        full = cache.components[ComponentType.FULL]
        assert full.session_ref(cache.tree_core.node_by_id(published)) == 1

        # Newer and unreferenced, so plain LRU would evict the prefetch first.
        cache.write_through_threshold = sys.maxsize
        other = self._request("other", start=11)
        cache.insert(
            InsertParams(
                key=RadixKey(other.origin_input_ids[:6]),
                value=allocator.alloc(6),
                inserted_len=6,
            )
        )
        cache.evict(EvictParams(num_tokens=6))
        assert self._match(cache, req).device_prefix_len == 6
        assert self._match(cache, other).device_prefix_len == 0

        cache.release_radix_session("s")
        assert full.session_ref(cache.tree_core.node_by_id(published)) == 0
        self._assert_balanced(cache, allocator)
        cache.sanity_check()

    def test_alloc_failure_records_rejected_tokens(self):
        cache, backend, req, allocator = self._fixture()
        # The transfer builder bails out before allocating when HBM cannot fit.
        component = cache.linker._components[0]
        captured = {}
        real_build = component.build_external_linker_transfer

        def refuse(phase, node, keys):
            # Only the LOAD allocation is impossible; LOOKUP/OFFLOAD must
            # still build or the prefetch never starts.
            if phase != LinkerTransferPhase.LOAD:
                return real_build(phase, node, keys)
            captured["keys"] = list(keys) if keys else keys
            return None

        component.build_external_linker_transfer = MagicMock(side_effect=refuse)
        self._enqueue(cache, req, complete_lookup=True)

        self.assertFalse(backend.prefetch_futures)
        self.assertNotIn(req.cache_request_handle, cache.linker.prefetches)
        rejected = cache.pop_prefetch_rejected_tokens(req.cache_request_handle)
        self.assertGreater(rejected, 0)
        self.assertEqual(rejected, len(captured["keys"]) * cache.page_size)
        # Popped once, gone the second time.
        self.assertEqual(
            cache.pop_prefetch_rejected_tokens(req.cache_request_handle), 0
        )

    def test_backend_rejection_does_not_record_rejected_tokens(self):
        cache, backend, req, allocator = self._fixture()
        # Transfers build fine, but the backend refuses the submission.
        backend.prefetch = MagicMock(return_value=None)
        self._enqueue(cache, req, complete_lookup=True)

        self.assertNotIn(req.cache_request_handle, cache.linker.prefetches)
        self.assertEqual(
            cache.pop_prefetch_rejected_tokens(req.cache_request_handle), 0
        )

    def test_lease_exception_runs_collective_without_alloc_rejection(self):
        cache, backend, req, allocator = self._fixture()
        cache.linker._lease_agreed_prefix = MagicMock(
            side_effect=RuntimeError("re-lookup failed")
        )
        self._enqueue(cache, req, complete_lookup=True)

        self.assertNotIn(req.cache_request_handle, cache.linker.prefetches)
        self.assertEqual(
            cache.pop_prefetch_rejected_tokens(req.cache_request_handle), 0
        )

    def test_two_rank_asymmetric_availability_prevents_divergent_eviction(self):
        """When rank 1 cannot fit even after evicting, rank 0 must not evict."""
        from sglang.srt.mem_cache.unified_cache.components import FullComponent

        def make_rank(avail: int, evictable: int):
            evicted = []
            storage = SimpleNamespace(
                units_fit=lambda sp, n: avail >= n,
                available_units=lambda sp: avail,
                take_units=MagicMock(return_value=torch.arange(8, dtype=torch.int64)),
            )
            slot = SimpleNamespace(component="FULL")
            params = SimpleNamespace(tree_slots=(slot,))
            cache = _cache_for_wrapper(
                page_size=1,
                enable_session_radix_cache=False,
                token_to_kv_pool_allocator=SimpleNamespace(pools_share_memory=False),
                evictable_size=lambda: evictable,
                evict=lambda ep: evicted.append(ep.num_tokens),
                evict_for_alloc=MagicMock(),
            )
            comp = FullComponent(cache, params, slot)
            comp.storage_and_sub_pool = lambda: (storage, "full")
            cache._components_tuple = (comp,)
            cache.components = {ComponentType.FULL: comp}
            wrapper = UnifiedCacheLinkerWrapper(cache, _FakeLinker())
            return wrapper, cache, evicted

        w0, c0, ev0 = make_rank(avail=4, evictable=4)
        w1, c1, ev1 = make_rank(avail=3, evictable=4)
        c0._all_reduce_attn_groups = lambda v, op: v.copy_(
            torch.minimum(v, torch.tensor([1, 0, 0, 1, 3, 4, 0, 0], dtype=torch.int64))
        )
        c1._all_reduce_attn_groups = lambda v, op: v.copy_(
            torch.minimum(v, torch.tensor([1, 1, 0, 1, 4, 4, 0, 0], dtype=torch.int64))
        )
        self.assertEqual(w0._prefetch_pre_evict_consensus(True, 8), (True, False))
        self.assertEqual(w1._prefetch_pre_evict_consensus(True, 8), (True, False))
        self.assertEqual(ev0, [])
        self.assertEqual(ev1, [])

        # When both can fit (rank 0 avail=5, rank 1 avail=3, evictable=6, need 8),
        # both evict the identical shortfall of 5 tokens.
        r0_state = {"avail": 5, "evictable": 6}
        r1_state = {"avail": 3, "evictable": 6}
        ev_r0, ev_r1 = [], []

        def make_evicting_rank(st, log):
            storage = SimpleNamespace(
                units_fit=lambda sp, n: st["avail"] >= n,
                available_units=lambda sp: st["avail"],
            )
            slot = SimpleNamespace(component="FULL")
            params = SimpleNamespace(tree_slots=(slot,))

            def do_evict(ep):
                log.append(ep.num_tokens)
                st["avail"] += ep.num_tokens
                st["evictable"] -= ep.num_tokens

            cache = _cache_for_wrapper(
                page_size=1,
                enable_session_radix_cache=False,
                token_to_kv_pool_allocator=SimpleNamespace(pools_share_memory=False),
                evictable_size=lambda: st["evictable"],
                evict=do_evict,
            )
            comp = FullComponent(cache, params, slot)
            comp.storage_and_sub_pool = lambda: (storage, "full")
            cache._components_tuple = (comp,)
            cache.components = {ComponentType.FULL: comp}
            wrapper = UnifiedCacheLinkerWrapper(cache, _FakeLinker())
            return wrapper, cache

        w0, c0 = make_evicting_rank(r0_state, ev_r0)
        w1, c1 = make_evicting_rank(r1_state, ev_r1)
        steps0 = [
            torch.tensor([1, 1, 0, 1, 3, 6, 0, 0], dtype=torch.int64),
            torch.tensor([1, 1, 1, 1, 8, 1, 0, 0], dtype=torch.int64),
        ]
        steps1 = [
            torch.tensor([1, 1, 0, 1, 3, 6, 0, 0], dtype=torch.int64),
            torch.tensor([1, 1, 1, 1, 8, 1, 0, 0], dtype=torch.int64),
        ]
        c0._all_reduce_attn_groups = lambda v, op: v.copy_(steps0.pop(0))
        c1._all_reduce_attn_groups = lambda v, op: v.copy_(steps1.pop(0))
        self.assertEqual(w0._prefetch_pre_evict_consensus(True, 8), (True, True))
        self.assertEqual(w1._prefetch_pre_evict_consensus(True, 8), (True, True))
        self.assertEqual(ev_r0, [5])
        self.assertEqual(ev_r1, [5])

    def test_partial_rejection_publishes_immediately_and_release_prevents_late_leak(
        self,
    ):
        cache, backend, req, allocator = self._fixture()
        orig_reduce = cache._all_reduce_attn_groups

        def peer_alloc_failed(tensor, op):
            if tensor.numel() == 3 and tensor.dtype == torch.int:
                tensor.copy_(torch.tensor([0, 0, 0], dtype=torch.int))
            else:
                orig_reduce(tensor, op)

        cache._all_reduce_attn_groups = peer_alloc_failed
        orig_prefetch = backend.prefetch

        def running_prefetch(transfers):
            fut = orig_prefetch(transfers)
            self.assertTrue(fut.set_running_or_notify_cancel())
            return fut

        backend.prefetch = running_prefetch
        self._enqueue(cache, req, complete_lookup=True)

        # Rejection is published immediately while the local load is still draining.
        self.assertIn(req.cache_request_handle, cache.linker.prefetches)
        self.assertGreater(
            cache.pop_prefetch_rejected_tokens(req.cache_request_handle), 0
        )
        # Releasing the request while the Future is running must not leak a second entry.
        cache.linker.release_request(req.cache_request_handle)
        backend.prefetch_futures[-1].set_result(True)
        cache._all_reduce_attn_groups = lambda t, op: None
        cache.linker.check_prefetch_events()
        self.assertEqual(
            cache.pop_prefetch_rejected_tokens(req.cache_request_handle), 0
        )


@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures need CUDA")
class TestUnifiedCacheLinkerPythonBackend(
    _TreeCoreBackendTestMixin, UnifiedRadixCacheFixtures, CustomTestCase
):
    def _bind_loaded_request(self, cache, req_to_token_pool, req, tokens, loaded):
        """Leave ``req`` as admission does: loaded tail written, owned by ``req``."""
        req.kv.cache_protected_len = req.prefix_len
        req.prefix_len += len(loaded)
        prefix = cache.prefix_device_indices(req)
        self.assertTrue(torch.equal(prefix[-len(loaded) :], loaded))
        req_to_token_pool.write((req.kv.req_pool_idx, slice(0, len(prefix))), prefix)
        req.origin_input_ids, req.output_ids = array("q", tokens), array("q")
        req.full_untruncated_fill_ids = array("q", tokens)
        req.extend_end = len(tokens)
        req.kv.kv_committed_len = len(prefix)
        req.kv.kv_allocated_len = len(prefix)
        req.extra_key = None
        req.lock = cache.lock(req.last_node)

    def test_full_offload_load_round_trip_and_dedup(self):
        cfg = CacheConfig(page_size=2, kv_size=64, max_context_len=64)
        self.cfg = cfg
        stored_keys = defaultdict(set)

        producer, producer_allocator, producer_req_pool = build_fixture(cfg)
        producer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        producer.init_cache_linker(producer_linker)
        tokens = list(range(1, 9))

        inserted = self._insert(producer, producer_allocator, producer_req_pool, tokens)
        self.assertEqual(len(producer_linker.offload_calls), 1)
        (kv_offload,) = producer_linker.offload_calls[0]
        self.assertEqual(kv_offload.name, PoolName.KV)
        self.assertEqual(
            kv_offload.keys,
            producer.tree_core.get_hash_values(inserted.last_device_node),
        )
        self.assertTrue(
            torch.equal(
                kv_offload.device_indices,
                node_device_value(
                    producer, inserted.last_device_node, ComponentType.FULL
                ),
            )
        )
        self.assertEqual(
            node_device_lock_ref(
                producer, inserted.last_device_node, ComponentType.FULL
            ),
            1,
        )
        self.assertFalse(
            producer.tree_core.is_external_cache_stored(inserted.last_device_node)
        )
        self.assertEqual(
            producer.tree_core.get_write_through_pending_id(inserted.last_device_node),
            inserted.last_device_node,
        )

        self._insert(producer, producer_allocator, producer_req_pool, tokens)
        self.assertEqual(len(producer_linker.offload_calls), 1)

        producer_linker.complete_next_offload(True)
        producer.check_hicache_events()
        self.assertEqual(
            node_device_lock_ref(
                producer, inserted.last_device_node, ComponentType.FULL
            ),
            0,
        )
        self.assertTrue(
            producer.tree_core.is_external_cache_stored(inserted.last_device_node)
        )
        self._insert(producer, producer_allocator, producer_req_pool, tokens)
        self.assertEqual(len(producer_linker.offload_calls), 1)

        consumer, _, consumer_req_pool = build_fixture(cfg)
        consumer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        consumer.init_cache_linker(consumer_linker)
        req = self._make_req(consumer_req_pool)
        match = consumer.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)), req=req)
        )
        self.assertEqual(match.device_prefix_len, 0)
        self.assertEqual(match.host_hit_length, len(tokens))
        self._apply_match_to_req(req, match)

        loaded_len, loaded_node = consumer.init_load_back(
            InitLoadBackParams(
                best_match_node=match.best_match_node,
                host_hit_length=match.host_hit_length,
                req=req,
            )
        )
        self.assertEqual(loaded_len, len(tokens))
        loaded = consumer.linker.private_load_indices[req.rid]
        # The tail is request-private: nothing is published until it lands.
        self.assertEqual(loaded_node, req.last_node)
        (kv_load,) = consumer_linker.queued_loads[req.rid]
        self.assertEqual(kv_load.name, PoolName.KV)
        self.assertEqual(kv_load.keys, kv_offload.keys)
        self.assertTrue(torch.equal(kv_load.device_indices, loaded))

        self.assertGreaterEqual(consumer.ready_to_load_host_cache(), 0)
        self._bind_loaded_request(consumer, consumer_req_pool, req, tokens, loaded)
        self.assertEqual(consumer.finish_external_linker_loads([req]), [])
        consumer.checkpoint(req, up_to=req.extend_end)
        consumer.unlock(req.lock)
        req.lock = None
        final_match = consumer.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        )
        self.assertTrue(
            torch.equal(
                consumer.path_device_indices(final_match.last_device_node), loaded
            )
        )
        consumer_linker.complete_next_offload(True)
        consumer.check_hicache_events()
        consumer.sanity_check()

    def test_offload_skips_prefix_stored_by_prefill(self):
        cfg = CacheConfig(page_size=2, kv_size=64, max_context_len=64)
        self.cfg = cfg
        cache, allocator, req_pool = build_fixture(cfg)
        linker = _InMemoryUnifiedCacheLinker()
        cache.init_cache_linker(linker)
        tokens = list(range(1, 9))

        with cache.linker.skip_offload_prefix(4):
            inserted = self._insert(cache, allocator, req_pool, tokens)
        self.assertEqual(cache.linker.offload_skip_prefix_len, 0)
        (kv_offload,) = linker.offload_calls[0]
        node = inserted.last_device_node
        self.assertEqual(kv_offload.keys, cache.tree_core.get_hash_values(node)[2:])
        self.assertTrue(
            torch.equal(
                kv_offload.device_indices,
                node_device_value(cache, node, ComponentType.FULL)[4:],
            )
        )
        linker.complete_next_offload(True)
        cache.check_hicache_events()
        self.assertTrue(cache.tree_core.is_external_cache_stored(node))

    def test_node_inside_skip_offload_prefix_is_marked_stored(self):
        cfg = CacheConfig(page_size=2, kv_size=64, max_context_len=64)
        self.cfg = cfg
        cache, allocator, req_pool = build_fixture(cfg)
        linker = _InMemoryUnifiedCacheLinker()
        cache.init_cache_linker(linker)
        tokens = list(range(1, 9))

        with cache.linker.skip_offload_prefix(4):
            prompt = self._insert(cache, allocator, req_pool, tokens[:4])
        self.assertEqual(linker.offload_calls, [])
        self.assertTrue(
            cache.tree_core.is_external_cache_stored(prompt.last_device_node)
        )

        full = self._insert(cache, allocator, req_pool, tokens)
        (kv_offload,) = linker.offload_calls[0]
        self.assertEqual(
            kv_offload.keys, cache.tree_core.get_hash_values(full.last_device_node)
        )
        self.assertEqual(len(kv_offload.keys), 2)

    def test_decode_match_skips_linker_lookup(self):
        cfg = CacheConfig(page_size=2, kv_size=64, max_context_len=64)
        self.cfg = cfg
        stored_keys = defaultdict(set)
        producer, producer_allocator, producer_req_pool = build_fixture(cfg)
        producer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        producer.init_cache_linker(producer_linker)
        tokens = list(range(1, 9))
        self._insert(producer, producer_allocator, producer_req_pool, tokens)
        producer_linker.complete_next_offload(True)
        producer.check_hicache_events()

        consumer, _, consumer_req_pool = build_fixture(cfg)
        consumer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        consumer.init_cache_linker(consumer_linker)
        key = RadixKey(array("q", tokens))
        with get_disagg().override(disaggregation_mode="decode"):
            req = self._make_req(consumer_req_pool)
            match = consumer.match_prefix(MatchPrefixParams(key=key, req=req))
        self.assertEqual(match.host_hit_length, 0)
        self.assertEqual(consumer_linker.lookup_calls, [])
        self.assertFalse(consumer.linker.has_hit(req.rid))

        req = self._make_req(consumer_req_pool)
        match = consumer.match_prefix(MatchPrefixParams(key=key, req=req))
        self.assertEqual(match.host_hit_length, len(tokens))
        consumer.linker.release_request(req.cache_request_handle)

    def test_pp_published_boundary_loads_only_the_probed_store_range(self):
        cfg = CacheConfig(page_size=2, kv_size=64, max_context_len=64)
        self.cfg = cfg
        stored_keys = defaultdict(set)
        producer, producer_allocator, producer_req_pool = build_fixture(cfg)
        producer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        producer.init_cache_linker(producer_linker)
        tokens = list(range(1, 9))
        self._insert(producer, producer_allocator, producer_req_pool, tokens)
        producer_linker.complete_next_offload(True)
        producer.check_hicache_events()

        consumer, _, consumer_req_pool = build_fixture(cfg)
        consumer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        consumer.init_cache_linker(consumer_linker)
        consumer.pp_size, consumer.pp_rank = 2, 1
        key = RadixKey(array("q", tokens))
        for store_start, host_hit_length in ((None, 0), (4, 0), (0, len(tokens))):
            req = self._make_req(consumer_req_pool)
            req.external_cache_hit_length = len(tokens)
            req.external_cache_store_start = store_start
            match = consumer.match_prefix(MatchPrefixParams(key=key, req=req))
            self.assertEqual(match.device_prefix_len, 0)
            self.assertEqual(match.host_hit_length, host_hit_length)
            self.assertEqual(consumer.linker.has_hit(req.rid), bool(host_hit_length))
            self.assertEqual(req.pp_linker_verdict_end, 0)
            consumer.linker.release_request(req.cache_request_handle)
        self.assertEqual(consumer_linker.lookup_calls, [])

    def test_failed_split_offload_retries_and_reset_releases_locks(self):
        cfg = CacheConfig(page_size=1, kv_size=64, max_context_len=64)
        self.cfg = cfg
        cache, allocator, req_to_token_pool = build_fixture(cfg)
        linker = _InMemoryUnifiedCacheLinker()
        cache.init_cache_linker(linker)
        tokens = [1, 2, 3, 4]

        inserted = self._insert(cache, allocator, req_to_token_pool, tokens)
        original_node = inserted.last_device_node
        self.assertEqual(len(linker.offload_calls), 1)
        original_keys = linker.offload_calls[0][0].keys

        self._insert(cache, allocator, req_to_token_pool, tokens[:2])
        (parent,) = node_children(cache, cache.root_node_handle())
        (child,) = node_children(cache, parent)
        self.assertEqual(child, original_node)
        self.assertEqual(
            cache.linker.pending_offloads[0].publish_node_ids, [parent, child]
        )
        self.assertEqual(cache.tree_core.get_write_through_pending_id(parent), child)
        self.assertEqual(cache.tree_core.get_write_through_pending_id(child), child)
        self.assertFalse(cache.tree_core.is_external_cache_stored(parent))
        self.assertFalse(cache.tree_core.is_external_cache_stored(child))

        linker.complete_next_offload(False)
        cache.check_hicache_events()
        for node_id in (parent, child):
            self.assertIsNone(cache.tree_core.get_write_through_pending_id(node_id))
            self.assertFalse(cache.tree_core.is_external_cache_stored(node_id))
            self.assertEqual(
                node_device_lock_ref(cache, node_id, ComponentType.FULL), 0
            )

        self._insert(cache, allocator, req_to_token_pool, tokens)
        retry_calls = linker.offload_calls[1:]
        self.assertEqual(len(retry_calls), 2)
        self.assertEqual(
            [key for transfers in retry_calls for key in transfers[0].keys],
            original_keys,
        )
        for _ in retry_calls:
            linker.complete_next_offload(True)
        cache.check_hicache_events()
        for node_id in (parent, child):
            self.assertIsNone(cache.tree_core.get_write_through_pending_id(node_id))
            self.assertTrue(cache.tree_core.is_external_cache_stored(node_id))
            self.assertEqual(
                node_device_lock_ref(cache, node_id, ComponentType.FULL), 0
            )

        self._insert(cache, allocator, req_to_token_pool, tokens)
        self.assertEqual(len(linker.offload_calls), 3)

        extended = self._insert(cache, allocator, req_to_token_pool, tokens + [5, 6])
        pending_node = extended.last_device_node
        self.assertEqual(len(cache.linker.pending_offloads), 1)
        self.assertEqual(
            cache.tree_core.get_write_through_pending_id(pending_node), pending_node
        )
        self.assertEqual(
            node_device_lock_ref(cache, pending_node, ComponentType.FULL), 1
        )

        cache.linker.reset()
        self.assertEqual(cache.linker.pending_offloads, [])
        self.assertIsNone(cache.tree_core.get_write_through_pending_id(pending_node))
        self.assertEqual(
            node_device_lock_ref(cache, pending_node, ComponentType.FULL), 0
        )
        cache.sanity_check()
        cache.reset()
        cache.sanity_check()

    def test_swa_hit_loads_private_tail_and_dedups_on_insert(self):
        self._run_swa_hit(load_landed=True)

    def test_swa_failed_load_frees_private_slots_unpublished(self):
        self._run_swa_hit(load_landed=False)

    def _run_swa_hit(self, load_landed):
        cfg = CacheConfig(
            page_size=1,
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=2,
            kv_size=64,
            max_context_len=64,
        )
        self.cfg = cfg
        stored_keys = defaultdict(set)
        tokens = list(range(1, 7))

        producer, producer_allocator, producer_req_pool = build_fixture(cfg)
        producer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        producer.init_cache_linker(producer_linker)
        self._insert(producer, producer_allocator, producer_req_pool, tokens)
        self.assertGreaterEqual(len(producer_linker.offload_calls), 1)
        all_keys = []
        for transfers in producer_linker.offload_calls:
            offloads = {transfer.name: transfer for transfer in transfers}
            self.assertEqual(set(offloads), {PoolName.KV, PoolName.SWA})
            self.assertEqual(offloads[PoolName.KV].keys, offloads[PoolName.SWA].keys)
            all_keys.extend(offloads[PoolName.KV].keys)
            producer_linker.complete_next_offload(True)
        producer.check_hicache_events()

        stored_keys[PoolName.KV].difference_update(all_keys[-2:])

        consumer, consumer_allocator, consumer_req_pool = build_fixture(cfg)
        consumer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        consumer.init_cache_linker(consumer_linker)
        consumer.write_through_threshold = sys.maxsize
        self._insert(consumer, consumer_allocator, consumer_req_pool, tokens[:2])

        req = self._make_req(consumer_req_pool)
        match = consumer.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)), req=req)
        )
        self.assertEqual(match.device_prefix_len, 2)
        self.assertEqual(match.host_hit_length, 2)
        self.assertEqual(
            match.window_host_hit_lengths.get(
                consumer.window_sub_pool_of_slot(ComponentType.SWA), 0
            ),
            2,
        )
        self._apply_match_to_req(req, match)

        self._insert(consumer, consumer_allocator, consumer_req_pool, tokens[:3])
        raced_match = consumer.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens[:3])))
        )
        raced_full = consumer.path_device_indices(raced_match.last_device_node)[
            -1:
        ].clone()

        loaded_len, loaded_node = consumer.init_load_back(
            InitLoadBackParams(
                best_match_node=match.best_match_node,
                host_hit_length=match.host_hit_length,
                req=req,
            )
        )
        self.assertEqual(loaded_len, 2)
        loaded = consumer.linker.private_load_indices[req.rid]
        load_by_pool = {
            transfer.name: transfer
            for transfer in consumer_linker.queued_loads[req.rid]
        }
        self.assertEqual(set(load_by_pool), {PoolName.KV, PoolName.SWA})
        for transfer in load_by_pool.values():
            self.assertEqual(transfer.keys, all_keys[2:4])
        translated = consumer_allocator.id_spaces()[IdSpaceKind.SLIDING_WINDOW].ids(
            loaded
        )
        self.assertTrue(
            torch.equal(translated, load_by_pool[PoolName.SWA].device_indices)
        )

        full_free = consumer_allocator.full_attn_allocator.available_size
        swa_free = consumer_allocator.swa_attn_allocator.available_size
        before = (full_free(), swa_free())
        self.assertGreaterEqual(consumer.ready_to_load_host_cache(), 0)
        self._bind_loaded_request(consumer, consumer_req_pool, req, tokens[:4], loaded)
        if load_landed:
            self.assertEqual(consumer.finish_external_linker_loads([req]), [])
            consumer.checkpoint(req, up_to=req.extend_end)
            consumer.unlock(req.lock)
            req.lock = None
            final = consumer.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", tokens[:4])))
            )
            # The raced page stays; the request's duplicate of it is freed.
            self.assertTrue(
                torch.equal(
                    consumer.path_device_indices(final.last_device_node)[2:3],
                    raced_full,
                )
            )
            self.assertTrue(
                torch.equal(
                    consumer.path_device_indices(final.last_device_node)[3:], loaded[1:]
                )
            )
        else:
            consumer_linker.load_landed = False
            self.assertEqual(consumer.finish_external_linker_loads([req]), [req])
            self.assertEqual(req.discard_output_reason.status_code, 503)
            self.assertTrue(req.skip_radix_cache_insert)
            release_kv_cache(req, consumer, checkpoint=False)
            self.assertFalse(req.kv.holds_kv)
            self.assertTrue(req.kv.is_kv_released)
            self.assertIsNone(req.lock)
            for component in (ComponentType.FULL, ComponentType.SWA):
                self.assertEqual(
                    node_device_lock_ref(consumer, loaded_node, component), 0
                )
            self.assertEqual((full_free(), swa_free()), (before[0] + 2, before[1] + 2))
            unpublished = consumer.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", tokens[:4])))
            )
            self.assertEqual(unpublished.device_prefix_len, 3)
        consumer.sanity_check()

    def _mamba_linker_consumer(self, tokens):
        self.cfg = CacheConfig(
            page_size=1,
            components=(ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
            sliding_window_size=2,
            kv_size=64,
            max_context_len=64,
        )
        stored_keys = defaultdict(set)

        producer, producer_allocator, producer_req_pool = build_fixture(self.cfg)
        producer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        producer.init_cache_linker(producer_linker)
        inserted = self._insert(producer, producer_allocator, producer_req_pool, tokens)
        # Ancestors of the chain carry no state; only the checkpoint node does.
        *ancestors, offload = producer_linker.offload_calls
        for transfers in ancestors:
            self.assertEqual(
                {transfer.name for transfer in transfers}, {PoolName.KV, PoolName.SWA}
            )
        offloads = {transfer.name: transfer for transfer in offload}
        self.assertEqual(set(offloads), {PoolName.KV, PoolName.SWA, PoolName.MAMBA})
        mamba_offload = offloads[PoolName.MAMBA]
        self.assertEqual(mamba_offload.keys, offloads[PoolName.KV].keys[-1:])
        self.assertEqual(mamba_offload.hit_policy, PoolHitPolicy.TRAILING_PAGES)
        self.assertTrue(
            torch.equal(
                mamba_offload.device_indices,
                node_device_value(
                    producer, inserted.last_device_node, ComponentType.MAMBA
                ),
            )
        )
        for _ in producer_linker.offload_calls:
            producer_linker.complete_next_offload(True)
        producer.check_hicache_events()

        consumer, _, consumer_req_pool = build_fixture(self.cfg)
        consumer_linker = _InMemoryUnifiedCacheLinker(stored_keys)
        consumer.init_cache_linker(consumer_linker)

        return consumer, consumer_req_pool, consumer_linker

    def test_mamba_state_round_trips_only_at_its_checkpoint(self):
        tokens = list(range(1, 7))
        consumer, consumer_req_pool, consumer_linker = self._mamba_linker_consumer(
            tokens
        )

        # Every KV and SWA page is stored, but only the full prefix has a state.
        short = consumer.match_prefix(
            MatchPrefixParams(
                key=RadixKey(array("q", tokens[:5])),
                req=self._make_req(consumer_req_pool),
            )
        )
        self.assertEqual(short.host_hit_length, 0)

        req = self._make_req(consumer_req_pool)
        match = consumer.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)), req=req)
        )
        self.assertEqual(match.host_hit_length, len(tokens))
        self.assertEqual(match.mamba_host_hit_length, 1)
        self._apply_match_to_req(req, match)
        loaded, _ = consumer.init_load_back(
            InitLoadBackParams(
                best_match_node=match.best_match_node,
                host_hit_length=match.host_hit_length,
                req=req,
            )
        )
        self.assertEqual(loaded, len(tokens))
        loads = {
            transfer.name: transfer
            for transfer in consumer_linker.queued_loads[req.rid]
        }
        self.assertEqual(set(loads), {PoolName.KV, PoolName.SWA, PoolName.MAMBA})
        self.assertEqual(loads[PoolName.MAMBA].keys, loads[PoolName.KV].keys[-1:])
        loaded_state = loads[PoolName.MAMBA].device_indices
        self.assertEqual(int(req.kv.mamba_pool_idx), int(loaded_state))
        self.assertFalse(req.kv.mamba_needs_clear)

        loaded_indices = consumer.linker.private_load_indices[req.rid]
        self.assertGreaterEqual(consumer.ready_to_load_host_cache(), 0)
        self._bind_loaded_request(
            consumer, consumer_req_pool, req, tokens, loaded_indices
        )
        self.assertEqual(consumer.finish_external_linker_loads([req]), [])
        consumer.checkpoint(req, up_to=req.extend_end)
        consumer.unlock(req.lock)
        req.lock = None
        final_match = consumer.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        )
        self.assertEqual(final_match.device_prefix_len, len(tokens))
        for _ in consumer_linker.offload_calls:
            consumer_linker.complete_next_offload(True)
        consumer.check_hicache_events()
        consumer.sanity_check()

    def test_mamba_load_supersedes_a_shorter_device_cow(self):
        tokens = list(range(1, 7))
        consumer, consumer_req_pool, consumer_linker = self._mamba_linker_consumer(
            tokens
        )
        self._insert(
            consumer,
            consumer.token_to_kv_pool_allocator,
            consumer_req_pool,
            tokens[:3],
        )
        req = self._make_req(consumer_req_pool)
        match = consumer.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)), req=req, cow_mamba=True)
        )
        self.assertEqual(match.device_prefix_len, 3)
        self.assertEqual(match.host_hit_length, 3)
        self.assertIsNotNone(req.kv.mamba_cow_src_index)
        self._apply_match_to_req(req, match)
        allocator = consumer_req_pool.mamba_allocator
        before = allocator.available_size()

        consumer.init_load_back(
            InitLoadBackParams(
                best_match_node=match.best_match_node,
                host_hit_length=match.host_hit_length,
                req=req,
            )
        )
        # The CoW from the shorter checkpoint would overwrite the loaded state.
        loaded_state = next(
            transfer.device_indices
            for transfer in consumer_linker.queued_loads[req.rid]
            if transfer.name == PoolName.MAMBA
        )
        self.assertEqual(int(req.kv.mamba_pool_idx), int(loaded_state))
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertEqual(allocator.available_size(), before)

        self.assertGreaterEqual(consumer.ready_to_load_host_cache(), 0)
        self.assertEqual(consumer.finish_external_linker_loads([req]), [])
        consumer.sanity_check()


@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures need CUDA")
class TestUnifiedCacheLinkerTreeCorePythonBackend(
    _TreeCoreBackendTestMixin,
    UnifiedRadixCacheFixtures,
    CustomTestCase,
):
    """TreeCore linker contracts shared by the Python and Rust inspectors."""

    def test_external_state_updates_are_atomic_and_path_scoped(self):
        cfg = CacheConfig(page_size=1, kv_size=64, max_context_len=64)
        self.cfg = cfg
        cache, allocator, req_to_token_pool = build_fixture(cfg)
        core = cache.tree_core
        core.enable_external_cache_linker = True

        anchor = self._insert(cache, allocator, req_to_token_pool, [1]).last_device_node
        middle = self._insert(
            cache, allocator, req_to_token_pool, [1, 2]
        ).last_device_node
        tail = self._insert(
            cache, allocator, req_to_token_pool, [1, 2, 3, 4]
        ).last_device_node
        unrelated = self._insert(
            cache, allocator, req_to_token_pool, [9]
        ).last_device_node
        self.assertEqual(core.get_parent_node_id(middle), anchor)
        self.assertEqual(core.get_parent_node_id(tail), middle)

        with self.assertRaisesRegex(RuntimeError, "not an ancestor"):
            core.mark_external_cache_stored_path(tail, unrelated)
        self.assertFalse(core.is_external_cache_stored(middle))
        self.assertFalse(core.is_external_cache_stored(tail))

        core.mark_external_cache_stored_path(tail, anchor)
        self.assertTrue(core.is_external_cache_stored(tail))
        self.assertTrue(core.is_external_cache_stored(middle))
        self.assertFalse(core.is_external_cache_stored(anchor))
        self.assertFalse(core.is_external_cache_stored(unrelated))
        with self.assertRaisesRegex(AssertionError, "invalid external offload state"):
            core.mark_external_linker_offload_pending(tail)

        split_tail = self._insert(
            cache, allocator, req_to_token_pool, [9, 10, 11]
        ).last_device_node
        self.assertEqual(core.get_parent_node_id(split_tail), unrelated)
        core.mark_external_linker_offload_pending(split_tail)
        self._insert(cache, allocator, req_to_token_pool, [9, 10])
        split_parent = core.get_parent_node_id(split_tail)
        self.assertIsNotNone(split_parent)
        self.assertNotEqual(split_parent, unrelated)
        self.assertEqual(core.get_parent_node_id(split_parent), unrelated)
        for node_id in (split_parent, split_tail):
            self.assertEqual(core.get_write_through_pending_id(node_id), split_tail)
            self.assertFalse(core.is_external_cache_stored(node_id))

        independent = self._insert(
            cache, allocator, req_to_token_pool, [20]
        ).last_device_node
        core.mark_external_linker_offload_pending(independent)
        with self.assertRaisesRegex(AssertionError, "invalid external offload state"):
            core.finish_external_linker_offload(
                [independent, split_parent], independent, success=False
            )
        self.assertEqual(core.get_write_through_pending_id(independent), independent)
        for node_id in (split_parent, split_tail):
            self.assertEqual(core.get_write_through_pending_id(node_id), split_tail)
            self.assertFalse(core.is_external_cache_stored(node_id))

        core.finish_external_linker_offload([independent], independent, success=False)
        core.finish_external_linker_offload(
            [split_parent, split_tail], split_tail, success=False
        )
        for node_id in (split_parent, split_tail):
            self.assertIsNone(core.get_write_through_pending_id(node_id))
            self.assertFalse(core.is_external_cache_stored(node_id))
        self.assertTrue(core.is_external_cache_stored(middle))
        self.assertTrue(core.is_external_cache_stored(tail))

    def test_failed_offload_preserves_independently_confirmed_state(self):
        cfg = CacheConfig(page_size=1, kv_size=64, max_context_len=64)
        self.cfg = cfg
        cache, allocator, req_to_token_pool = build_fixture(cfg)
        core = cache.tree_core
        core.enable_external_cache_linker = True

        anchor = self._insert(cache, allocator, req_to_token_pool, [1]).last_device_node
        node_id = self._insert(
            cache, allocator, req_to_token_pool, [1, 2]
        ).last_device_node
        core.mark_external_linker_offload_pending(node_id)

        core.mark_external_cache_stored_path(node_id, anchor)
        self.assertEqual(core.get_write_through_pending_id(node_id), node_id)
        self.assertTrue(core.is_external_cache_stored(node_id))

        core.finish_external_linker_offload([node_id], node_id, success=False)
        self.assertIsNone(core.get_write_through_pending_id(node_id))
        self.assertTrue(core.is_external_cache_stored(node_id))


class TestUnifiedCacheLinkerRustBackend(TestUnifiedCacheLinkerPythonBackend):
    tree_core_backend = "rust"


class TestUnifiedCacheLinkerTreeCoreRustBackend(
    TestUnifiedCacheLinkerTreeCorePythonBackend
):
    tree_core_backend = "rust"


def test_restorable_prefix_intersects_sparse_rank_results():
    remote_mask = torch.tensor([0, 0, 1, 0, 0, 2], dtype=torch.int)

    def intersect_remote_mask(mask, op):
        assert op == torch.distributed.ReduceOp.MIN
        mask.copy_(torch.minimum(mask, remote_mask))

    cache = _cache_for_wrapper(_all_reduce_attn_groups=intersect_remote_mask)
    wrapper = UnifiedCacheLinkerWrapper(cache, _FakeLinker())

    assert wrapper._sync_restorable_prefix([2, 4], num_pages=4, device_hit_pages=0) == (
        2,
        4,
    )


def test_restorable_prefix_ignores_candidates_outside_the_tail():
    cache = _cache_for_wrapper(_all_reduce_attn_groups=lambda mask, op: None)
    wrapper = UnifiedCacheLinkerWrapper(cache, _FakeLinker())

    # Candidates at or below the device hit and beyond the tail are dropped.
    assert wrapper._sync_restorable_prefix(
        [1, 2, 3, 5, 9], num_pages=5, device_hit_pages=2
    ) == (5, 5)
    assert wrapper._sync_restorable_prefix(
        [1, 2, 9], num_pages=5, device_hit_pages=2
    ) == (0, 0)
    assert wrapper._sync_restorable_prefix([], num_pages=5, device_hit_pages=0) == (
        0,
        0,
    )


def test_async_offload_pins_node_until_completion():
    linker = _FakeLinker()
    lock_params = object()
    locks = []
    unlocks = []

    def inc_lock_ref(node):
        locks.append(node)
        return SimpleNamespace(to_dec_params=lambda: lock_params)

    node_id = 7
    node = SimpleNamespace(
        id=node_id,
        external_cache_stored=False,
        write_through_pending_id=None,
        last_access_time=123.0,
    )
    cache = _cache_for_wrapper(
        tree_core=_FakeExternalTreeCore({node_id: node}),
        inc_lock_ref=inc_lock_ref,
        dec_lock_ref=lambda node, params: unlocks.append((node, params)),
    )
    wrapper = UnifiedCacheLinkerWrapper(cache, linker)

    wrapper.offload_nodes([node_id])

    assert locks == [node_id]
    assert not node.external_cache_stored
    assert node.write_through_pending_id == node_id
    assert not unlocks

    linker.completed_offloads.append(False)
    completed = wrapper.take_completed_offloads(finish_count=1)
    wrapper.commit_completed_offloads(completed)

    assert not node.external_cache_stored
    assert node.write_through_pending_id is None
    assert node.last_access_time == 123.0
    assert unlocks == [(node_id, lock_params)]


def test_write_back_insert_threshold_and_sync_offload_node():
    class _SyncLinker(_FakeLinker):
        def __init__(self):
            super().__init__()
            self.sync_calls = []

        def offload_sync(self, transfers, wait_ready=True):
            self.sync_calls.append((list(transfers), wait_ready))
            return True

    node = SimpleNamespace(
        id=7, external_cache_stored=False, write_through_pending_id=None
    )
    cache = _cache_for_wrapper(
        tree_core=_FakeExternalTreeCore({node.id: node}), write_through_threshold=5
    )
    linker = _SyncLinker()
    linker.write_policy = "write_back"
    wrapper = UnifiedCacheLinkerWrapper(cache, linker)

    assert wrapper.is_write_back
    assert wrapper.write_back_headroom_ratio == pytest.approx(0.08)
    assert cache.write_through_threshold == 1 << 30
    assert wrapper.offload_sync_node(node.id)
    assert linker.sync_calls == [
        (
            [PoolTransfer(name=PoolName.KV, keys=["page"])],
            not wrapper._tracks_write_back_ready(),
        )
    ]
    assert linker.queued_offloads == []  # no insert/write-through style async queue


class _InsertReadyEvent:
    def __init__(self, done):
        self.done = done
        self.sync_count = 0

    def query(self):
        return self.done

    def synchronize(self):
        self.sync_count += 1
        self.done = True


class _InsertReadyLinker(_FakeLinker):
    def __init__(self):
        super().__init__()
        self.next_insert_done = True
        self.insert_events = []
        self.sync_calls = []

    def record_transfer_ready(self):
        event = _InsertReadyEvent(self.next_insert_done)
        self.insert_events.append(event)
        return TransferReady(event)

    def offload_sync(self, transfers, wait_ready=True):
        self.sync_calls.append((list(transfers), wait_ready))
        return True


def _write_back_ready_wrapper(paths, hashes):
    nodes = {
        node_id: SimpleNamespace(
            id=node_id, external_cache_stored=False, write_through_pending_id=None
        )
        for path in paths.values()
        for node_id, _ in path
    }
    tree = _FakeExternalTreeCore(nodes)
    tree.collect_path_info = lambda node_ids: (
        tuple(
            SimpleNamespace(node_id=node_id, path_end=path_end)
            for node_id, path_end in paths[node_ids[0]]
        ),
    )
    tree.get_hash_values = lambda node_id: list(hashes[node_id])
    cache = _cache_for_wrapper(tree_core=tree, page_size=1)
    linker = _InsertReadyLinker()
    linker.write_policy = "write_back"
    wrapper = UnifiedCacheLinkerWrapper(cache, linker)
    return wrapper, linker


def _prepared_write_back(keys):
    return [
        (
            [PoolTransfer(name=PoolName.KV, keys=list(keys), device_indices=None)],
            [],
        )
    ]


def test_write_back_insert_ready_done_evicts_without_insert_sync():
    wrapper, linker = _write_back_ready_wrapper({7: ((7, 4),)}, {7: ["k3", "k4"]})
    linker.next_insert_done = True
    wrapper.note_write_back_insert(7, prev_prefix_len=2)

    assert not wrapper._write_back_inflight_ready
    assert wrapper.offload_sync_batch(_prepared_write_back(["k3", "k4"]))
    assert linker.insert_events[0].sync_count == 0
    assert linker.sync_calls[0][1] is False


def test_write_back_hot_insert_after_split_syncs_exact_event_once():
    paths = {7: ((5, 2), (7, 4))}
    hashes = {5: ["k1"], 7: ["k3", "k4"]}
    wrapper, linker = _write_back_ready_wrapper(paths, hashes)
    linker.next_insert_done = False
    wrapper.note_write_back_insert(7, prev_prefix_len=2)

    assert len(wrapper._write_back_inflight_ready) == 1
    assert wrapper._write_back_inflight_ready[0][0] == frozenset({"k3", "k4"})
    assert wrapper.offload_sync_batch(_prepared_write_back(["k3", "k4"]))
    assert linker.insert_events[0].sync_count == 1
    assert linker.sync_calls[0][1] is False
    assert not wrapper._write_back_inflight_ready


def test_write_back_disjoint_inflight_insert_is_not_synchronized():
    paths = {7: ((7, 2),), 8: ((8, 2),)}
    hashes = {7: ["victim"], 8: ["unrelated"]}
    wrapper, linker = _write_back_ready_wrapper(paths, hashes)
    linker.next_insert_done = True
    wrapper.note_write_back_insert(7, prev_prefix_len=0)
    linker.next_insert_done = False
    wrapper.note_write_back_insert(8, prev_prefix_len=0)

    assert len(wrapper._write_back_inflight_ready) == 1
    assert wrapper.offload_sync_batch(_prepared_write_back(["victim"]))
    assert linker.insert_events[1].sync_count == 0
    assert len(wrapper._write_back_inflight_ready) == 1
    assert linker.sync_calls[0][1] is False


def test_evict_device_leaf_write_back_prepares_syncs_then_frees():
    order = []
    item = ([PoolTransfer(name=PoolName.KV, keys=["page"])], [])
    result = SimpleNamespace(
        unbacked_tokens=0,
        tracker={},
        backup_kv=None,
    )

    def evict_leaf(node_id, is_write_back):
        order.append(("evict", node_id, is_write_back))
        return result

    cache = SimpleNamespace(
        linker=SimpleNamespace(
            is_write_back=True,
            _write_back_skip_keys=set(),
            prepare_write_back_eviction=lambda node_id: (
                order.append(("prepare", node_id)) or item
            ),
            offload_sync_batch=lambda prepared: (
                order.append(("sync", list(prepared))) or True
            ),
        ),
        _linker_evicted_keys=lambda node_id: None,
        tree_core=SimpleNamespace(evict_device_leaf=evict_leaf),
        is_write_back=False,
        _apply_eviction_result=lambda got: order.append(("apply", got)),
        _tracks_write_through_unbacked_evictions=lambda: False,
        _accumulate_tracker=lambda tracker, delta: tracker.update(delta),
    )
    cache._linker_is_write_back = lambda: UnifiedRadixCache._linker_is_write_back(cache)
    cache._evict_device_leaf_for_linker_write_back = lambda *args, **kwargs: (
        UnifiedRadixCache._evict_device_leaf_for_linker_write_back(
            cache, *args, **kwargs
        )
    )
    cache._flush_linker_write_back_evictions = lambda pending: (
        UnifiedRadixCache._flush_linker_write_back_evictions(cache, pending)
    )

    tracker = {}
    assert UnifiedRadixCache._evict_device_leaf(cache, 7, tracker) is None
    assert order == [
        ("prepare", 7),
        ("evict", 7, False),
        ("sync", [item]),
        ("apply", result),
    ]


def test_alloc_consensus_prevents_asymmetric_prefetch_submit(full_linker_component):
    backend = _FakeLinker()
    submit = MagicMock(return_value=Future())
    reduce_calls = []

    def reduce_alloc(tensor, op):
        reduce_calls.append(tensor.clone())
        if len(reduce_calls) == 2:
            tensor.fill_(0)  # a peer failed allocation: nobody may submit

    cache = _cache_for_wrapper(
        _components_tuple=(full_linker_component,),
        components={ComponentType.FULL: full_linker_component},
        page_size=2,
        _all_reduce_attn_groups=reduce_alloc,
        prefetch_rejected_tokens_by_reqid={},
    )
    wrapper = UnifiedCacheLinkerWrapper(cache, backend)
    wrapper._cancel_prefetch = lambda request, reason="": None
    finishes = []
    wrapper._finish_prefetch = lambda request, publish: finishes.append(publish)
    state = SimpleNamespace(
        hashes=["h0", "h1"],
        key=list(range(4)),
        device_hit_len=0,
        component_transfers=[],
        load_future=None,
        lookup_future=None,
        stop_reason="",
        hbm_alloc_rejected=False,
        discard=False,
        released=False,
        rejection_published=False,
    )
    request = CacheRequestHandle("rid", 0)

    wrapper._start_prefetch_load(request, state, 2, [1, 2], submit=submit)

    submit.assert_not_called()
    assert state.load_future is None
    assert len(reduce_calls) == 3  # pre-evict gate, alloc consensus, submit consensus
    assert finishes == [False]


def test_alloc_consensus_runs_unconditionally_on_local_lease_or_build_failure(
    full_linker_component,
):
    for mode in ("lease_false", "build_raises"):
        backend = _FakeLinker()
        submit = MagicMock(return_value=Future())
        backend.prefetch = submit
        shapes = []

        def record_reduce(tensor, op):
            shapes.append((tensor.numel(), tensor.dtype))

        comp = SimpleNamespace(**vars(full_linker_component))
        if mode == "build_raises":
            comp.build_external_linker_transfer = MagicMock(
                side_effect=AssertionError("mamba checkpoint missing")
            )
        cache = _cache_for_wrapper(
            _components_tuple=(comp,),
            components={ComponentType.FULL: comp},
            page_size=2,
            _all_reduce_attn_groups=record_reduce,
            prefetch_rejected_tokens_by_reqid={},
        )
        wrapper = UnifiedCacheLinkerWrapper(cache, backend)
        if mode == "lease_false":
            wrapper._lease_agreed_prefix = lambda **kw: False
        wrapper._cancel_prefetch = lambda request, reason="": None
        wrapper._finish_prefetch = lambda request, publish: None
        state = SimpleNamespace(
            hashes=["h0", "h1"],
            key=list(range(4)),
            device_hit_len=0,
            component_transfers=[],
            load_future=None,
            lookup_future=None,
            stop_reason="",
            hbm_alloc_rejected=False,
            discard=False,
            released=False,
            rejection_published=False,
        )
        wrapper._start_prefetch_load(
            CacheRequestHandle("rid", 0), state, 2, [1, 2], submit=None
        )
        submit.assert_not_called()
        # Collective layout is identical across every failure mode (no rank skew).
        assert shapes == [(1, torch.int), (2, torch.int), (3, torch.int)]
        if mode == "build_raises":
            assert state.hbm_alloc_rejected is True


def test_offload_carries_the_inserting_session():
    linker = _FakeLinker()
    nodes = {
        node_id: SimpleNamespace(
            id=node_id, external_cache_stored=False, write_through_pending_id=None
        )
        for node_id in (7, 8)
    }
    cache = _cache_for_wrapper(
        tree_core=_FakeExternalTreeCore(nodes),
        inc_lock_ref=lambda node_id: SimpleNamespace(to_dec_params=lambda: None),
        insert_session_id="session-a",
    )
    wrapper = UnifiedCacheLinkerWrapper(cache, linker)

    wrapper.offload_nodes([7])
    cache.insert_session_id = None
    wrapper.offload_nodes([8])

    assert linker.offload_sessions == ["session-a", None]


def test_offload_skips_node_already_stored_by_tree_core():
    linker = _FakeLinker()
    node = SimpleNamespace(
        id=7,
        external_cache_stored=True,
        write_through_pending_id=None,
    )
    cache = _cache_for_wrapper(
        tree_core=_FakeExternalTreeCore({node.id: node}),
        inc_lock_ref=lambda node_id: pytest.fail("stored node must not be locked"),
    )
    wrapper = UnifiedCacheLinkerWrapper(cache, linker)

    wrapper.offload_nodes([node.id])

    assert linker.queued_offloads == []


class _ScriptedRangeStore:
    def __init__(self, *gets):
        self.gets = list(gets)
        self.get_calls = []
        self.renewed = []

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        self.get_calls.append(list(keys))
        return self.gets.pop(0)

    def batch_get_session_start(self, keys):
        self.renewed.append(sorted(keys))
        return [0] * len(keys)


def _range_linker(store):
    linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
    linker.storage = SimpleNamespace(store=store)
    return linker


def test_range_get_renews_leases_of_keys_shared_across_requests():
    store = _ScriptedRangeStore([-707, -707, -600, -600], [4, 4, 4, 4])
    keys = ["a", "b", "a", "b"]

    result = _range_linker(store)._get_layer_ranges(
        keys, [[0]] * 4, [[4]] * 4, [[0]] * 4
    )

    assert result == [4, 4, 4, 4]
    assert store.renewed == [["a", "b"]]
    assert store.get_calls == [keys, keys]


def test_range_get_renews_keys_another_read_already_reported():
    store = _ScriptedRangeStore([-600, -600, 4, 4], [4, 4])

    result = _range_linker(store)._get_layer_ranges(
        ["a", "b", "c", "d"], [[0]] * 4, [[4]] * 4, [[0]] * 4
    )

    assert result == [4, 4, 4, 4]
    assert store.renewed == [["a", "b"]]
    assert store.get_calls[1] == ["a", "b"]


def test_layer_counter_reports_failure_after_the_forward():
    ready = []
    counter = LayerWiseLoadCounter(2, lambda index, layer: ready.append(layer))
    index = counter.update_producer()
    counter.set_consumer(index)
    counter.complete(index, 0)
    counter.fail(index, RuntimeError("storage read failed"))

    counter.wait_until(0)
    counter.wait_until(1)  # does not raise into the forward

    assert ready == [0, 1]  # an MLA dedup source still broadcasts layer 1
    assert counter.finish(index) is False


def test_layer_counter_finish_waits_for_layers_still_loading():
    counter = LayerWiseLoadCounter(1)
    index = counter.update_producer()
    loader = threading.Timer(0.05, counter.complete, (index, 0))
    loader.start()

    assert counter.finish(index) is True  # the forward never waited on layer 0
    loader.join()


def test_finish_loads_adopts_a_peer_rank_failure():
    reduce = MagicMock(side_effect=lambda value, op: value.fill_(0))
    wrapper = UnifiedCacheLinkerWrapper(
        _cache_for_wrapper(_all_reduce_attn_groups=reduce), _FakeLinker()
    )
    wrapper.inflight_load_rids = ["a", "b"]
    wrapper.start_layer_wise_loading()

    assert wrapper.finish_loads() == ["a", "b"]  # this rank landed, a peer did not
    assert wrapper.finish_loads() == []  # nothing loaded: no collective
    reduce.assert_called_once()


@pytest.mark.parametrize("device_len", [0, 2])
@pytest.mark.parametrize("tail_len", [0, 4])
def test_prefix_device_indices_includes_private_linker_tail(device_len, tail_len):
    path = torch.arange(device_len, dtype=torch.int64)
    tail = torch.arange(10, 10 + tail_len, dtype=torch.int64)
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tree_core = SimpleNamespace(
        root_node_handle=lambda extra_key: 0,
        collect_full_device_indices=lambda node, root: path,
    )
    cache.linker = SimpleNamespace(
        private_load_indices={"rid": tail} if tail_len else {}
    )
    req = SimpleNamespace(
        rid="rid", extra_key=None, last_node=1, prefix_len=device_len + tail_len
    )

    expected = torch.cat([path, tail])
    assert torch.equal(cache.prefix_device_indices(req), expected)
    assert torch.equal(cache.prefix_device_indices(req), expected)
    assert len(path) == device_len


@pytest.mark.parametrize("landed", [True, False])
@pytest.mark.parametrize("metrics_enabled", [True, False])
@pytest.mark.parametrize("peer_landed", [True, False])
def test_finish_loads_releases_private_index_references(
    landed, metrics_enabled, peer_landed, caplog
):
    """Completed batches release private indices and wait records even without metrics."""
    backend = _FakeLinker()
    backend.load_landed = landed
    backend.layer_done_counter = counter = LayerWiseLoadCounter(1)
    metrics = _RecordingRadixCacheMetrics() if metrics_enabled else None

    def reduce_landed(value, op):
        value.fill_(int(bool(value.item()) and peer_landed))

    wrapper = UnifiedCacheLinkerWrapper(
        _cache_for_wrapper(
            _all_reduce_attn_groups=reduce_landed, metrics_collector=metrics
        ),
        backend,
    )
    wrapper.inflight_load_rids = ["rid"]
    wrapper.private_load_indices["rid"] = torch.arange(4)
    index = wrapper.start_layer_wise_loading()
    # The forward recorded a blocked layer wait for this batch.
    counter.blocked_seconds[index] = 0.25

    succeeded = landed and peer_landed
    assert wrapper.finish_loads() == ([] if succeeded else ["rid"])
    # Consuming an already completed batch must not count its tokens again.
    assert wrapper.finish_loads() == []
    assert wrapper.private_load_indices == {}
    assert counter.blocked_seconds == {}
    if metrics is not None:
        assert metrics.observations(metrics.linker_forward_wait_seconds) == [0.25]
        assert metrics.value(metrics.linker_load_tokens, mode="layer_wise") == (
            4 if succeeded else 0
        )
    assert ("External linker load failed" in caplog.text) is (not succeeded)


@pytest.mark.parametrize("operation", ["reset", "close"])
def test_linker_lifecycle_releases_private_index_references(operation):
    wrapper = UnifiedCacheLinkerWrapper(_cache_for_wrapper(), _FakeLinker())
    wrapper.private_load_indices["rid"] = torch.arange(4)

    getattr(wrapper, operation)()

    assert wrapper.private_load_indices == {}


def test_release_request_cancels_queued_load():
    linker = _FakeLinker()
    metrics = _RecordingRadixCacheMetrics()
    wrapper = UnifiedCacheLinkerWrapper(
        _cache_for_wrapper(metrics_collector=metrics), linker
    )
    wrapper.hit_markers["rid"] = object()
    wrapper.inflight_load_rids = ["rid"]
    linker.queued_loads["rid"] = [object()]
    wrapper.private_load_indices["rid"] = torch.arange(4)

    wrapper.release_request(CacheRequestHandle("rid", 0))

    assert wrapper.hit_markers == {}
    assert wrapper.inflight_load_rids == []
    assert "rid" not in linker.queued_loads
    assert wrapper.private_load_indices == {}
    assert wrapper.finish_loads() == []
    assert metrics.value(metrics.linker_load_tokens, mode="layer_wise") == 0


def test_failed_offload_rolls_back_split_fragments():
    linker = _FakeLinker()
    lock_params = object()
    unlocks = []
    child = SimpleNamespace(
        id=7,
        external_cache_stored=False,
        write_through_pending_id=None,
    )
    parent = SimpleNamespace(
        id=8,
        external_cache_stored=False,
        write_through_pending_id=None,
    )
    nodes = {child.id: child, parent.id: parent}

    cache = _cache_for_wrapper(
        tree_core=_FakeExternalTreeCore(nodes),
        inc_lock_ref=lambda node_id: SimpleNamespace(to_dec_params=lambda: lock_params),
        dec_lock_ref=lambda node_id, params: unlocks.append((node_id, params)),
    )
    wrapper = UnifiedCacheLinkerWrapper(cache, linker)
    wrapper.offload_nodes([child.id])

    parent.external_cache_stored = child.external_cache_stored
    parent.write_through_pending_id = child.write_through_pending_id
    wrapper.replace_pending_offload_node(child.id, child.id, [parent.id, child.id])
    linker.completed_offloads.append(False)
    wrapper.commit_completed_offloads(wrapper.take_completed_offloads(finish_count=1))

    assert not parent.external_cache_stored
    assert not child.external_cache_stored
    assert parent.write_through_pending_id is None
    assert child.write_through_pending_id is None
    assert unlocks == [(child.id, lock_params)]


def test_reset_quiesces_backend_before_releasing_pending_locks():
    events = []

    class _QuiescentFakeLinker(_FakeLinker):
        def reset(self):
            events.append("backend")
            super().reset()

    linker = _QuiescentFakeLinker()
    node = SimpleNamespace(
        id=7,
        external_cache_stored=False,
        write_through_pending_id=None,
    )
    cache = _cache_for_wrapper(
        tree_core=_FakeExternalTreeCore({node.id: node}),
        inc_lock_ref=lambda node_id: SimpleNamespace(to_dec_params=object),
        dec_lock_ref=lambda node_id, params: events.append(("unlock", node_id)),
    )
    wrapper = UnifiedCacheLinkerWrapper(cache, linker)
    wrapper.inflight_load_rids = ["rid"]
    wrapper.offload_nodes([node.id])

    wrapper.reset()

    assert events == ["backend", ("unlock", node.id)]
    assert wrapper.inflight_load_rids == []
    assert wrapper.pending_offloads == []
    assert not node.external_cache_stored
    assert node.write_through_pending_id is None


def test_check_hicache_events_commits_common_rank_results():
    committed = []
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.pp_size = 1
    cache.linker = SimpleNamespace(
        is_write_back=False,
        pending_offloads=[object()] * 3,
        num_completed_offloads=lambda: 3,
        take_completed_offloads=lambda count: [True] * count,
        commit_completed_offloads=committed.append,
        check_prefetch_events=lambda: None,
    )

    reduce_calls = 0

    def reduce_to_common_state(value, op):
        nonlocal reduce_calls
        assert op == torch.distributed.ReduceOp.MIN
        reduce_calls += 1
        if reduce_calls == 1:
            value.copy_(torch.tensor([1]))
        else:
            value.fill_(0)

    cache._all_reduce_attn_groups = reduce_to_common_state

    cache.check_hicache_events()

    assert committed == [[False]]


def test_check_hicache_events_skips_the_reduction_without_pending_offloads():
    """The per-step CPU all-reduce costs every decode step when idle."""
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.pp_size = 1
    prefetch_checks = []
    cache.linker = SimpleNamespace(
        is_write_back=False,
        pending_offloads=[],
        check_prefetch_events=lambda: prefetch_checks.append(True),
    )

    def fail_reduce(value, op):
        raise AssertionError("no offload is in flight on any rank")

    cache._all_reduce_attn_groups = fail_reduce

    cache.check_hicache_events()

    assert prefetch_checks == [True]


@pytest.mark.parametrize("swa_stored", [True, False])
def test_skip_swa_when_linker_store_lacks_swa(swa_stored):
    """A store without SWA pages must tombstone restored tails, not mark them hit."""
    linker = _FakeLinker()
    if swa_stored:
        linker.pools[PoolName.SWA] = object()
    swa = SimpleNamespace(pool_name=PoolName.SWA)
    cache = _cache_for_wrapper(
        components={ComponentType.SWA: swa},
        _components_tuple=(swa,),
        tree_components=(ComponentType.FULL, ComponentType.SWA),
    )
    wrapper = UnifiedCacheLinkerWrapper(cache, linker)
    assert (swa in wrapper._skipped_windows) is (not swa_stored)
    assert (swa in wrapper._components) is swa_stored


@pytest.fixture
def full_linker_component():
    def build_transfer(phase, node, keys):
        keys = ["offload"] if phase == LinkerTransferPhase.OFFLOAD else list(keys)
        return PoolTransfer(
            name=PoolName.KV,
            keys=keys,
            device_indices=(
                None
                if phase == LinkerTransferPhase.LOOKUP
                else torch.arange(len(keys) * 2)
            ),
        )

    return SimpleNamespace(
        component_type=ComponentType.FULL,
        build_external_linker_transfer=MagicMock(side_effect=build_transfer),
        update_external_linker_load=lambda phase, req, full_transfer, transfer, prefix_len, **kwargs: (
            transfer
        ),
    )


def test_linker_filters_unstored_swa_from_lookup(full_linker_component):
    full = full_linker_component
    swa = SWAComponent.__new__(SWAComponent)
    swa.__dict__["_window_sub_pool"] = "swa"
    swa.build_external_linker_transfer = MagicMock(
        side_effect=AssertionError("excluded SWA reached linker")
    )
    node = SimpleNamespace(id=1, external_cache_stored=False)
    cache = _cache_for_wrapper(
        _components_tuple=(full, swa),
        components={ComponentType.FULL: full, ComponentType.SWA: swa},
        tree_core=SimpleNamespace(enable_external_cache_linker=False, is_eagle=False),
        page_size=2,
        _all_reduce_attn_groups=lambda value, op: None,
        get_last_hash_value=lambda node: None,
        resolve_node_handle=lambda node_id: node,
        inc_lock_ref=lambda node_id: SimpleNamespace(to_dec_params=lambda: object()),
        dec_lock_ref=MagicMock(),
    )
    backend = _FakeLinker()
    backend.restorable = [2]
    wrapper = UnifiedCacheLinkerWrapper(cache, backend)
    assert wrapper._components == (full,)
    result = MatchResult(
        device_prefix_len=0,
        last_device_node=0,
        last_host_node=0,
        best_match_node=0,
    )
    matched = wrapper.match(
        RadixKey(array("q", [1, 2, 3, 4])),
        SimpleNamespace(rid="match", bidir_prefix_len=-1),
        result,
    )
    assert matched.host_hit_length == 4
    assert [c.args[0] for c in full.build_external_linker_transfer.call_args_list] == [
        LinkerTransferPhase.LOOKUP,
    ]
    swa.build_external_linker_transfer.assert_not_called()


@pytest.mark.parametrize("swa_stored", [True, False], ids=["stored", "unstored"])
@pytest.mark.parametrize(
    "completion", [True, False, None], ids=["success", "failure", "reset"]
)
def test_offload_filters_tree_core_swa_transfers_and_preserves_lifecycle(
    swa_stored, completion
):
    node = SimpleNamespace(
        id=7, external_cache_stored=False, write_through_pending_id=None
    )
    transfers = [
        PoolTransfer(name=PoolName.KV, keys=["page"]),
        PoolTransfer(name=PoolName.SWA, keys=["page"]),
    ]
    core = _FakeExternalTreeCore({node.id: node}, transfers)
    swa = SWAComponent.__new__(SWAComponent)
    lock_params = object()
    cache = _cache_for_wrapper(
        components={ComponentType.SWA: swa},
        _components_tuple=(swa,),
        tree_core=core,
        inc_lock_ref=MagicMock(
            return_value=SimpleNamespace(to_dec_params=lambda: lock_params)
        ),
        dec_lock_ref=MagicMock(),
    )
    backend = _FakeLinker()
    if swa_stored:
        backend.pools[PoolName.SWA] = object()
    wrapper = UnifiedCacheLinkerWrapper(cache, backend)

    wrapper.offload_nodes([node.id, node.id])
    expected = transfers if swa_stored else transfers[:1]
    assert backend.queued_offloads == [expected]
    assert core.offload_transfers == transfers
    assert node.write_through_pending_id == node.id
    assert not node.external_cache_stored
    cache.inc_lock_ref.assert_called_once_with(node.id)
    cache.dec_lock_ref.assert_not_called()

    if completion is None:
        wrapper.reset()
        assert backend.reset_count == 1
    else:
        backend.completed_offloads.append(completion)
        wrapper.commit_completed_offloads(wrapper.take_completed_offloads(1))
    assert not wrapper.pending_offloads
    assert node.write_through_pending_id is None
    assert node.external_cache_stored is (completion is True)
    cache.dec_lock_ref.assert_called_once_with(node.id, lock_params)
    if completion is True:
        wrapper.offload_nodes([node.id])
        assert backend.queued_offloads == [expected]
    else:
        wrapper.offload_nodes([node.id])
        assert backend.queued_offloads == [expected, expected]
        wrapper.reset()


@pytest.mark.parametrize(
    "swa_stored,previous_boundary,expected_boundary",
    [
        pytest.param(False, None, 4, id="unstored-tombstones"),
        pytest.param(False, 8, 8, id="preserve-existing-boundary"),
        pytest.param(True, None, 2, id="stored-prepare-boundary"),
    ],
)
@pytest.mark.parametrize("load_refused", [False, True], ids=["queued", "refused"])
def test_linker_load_preserves_swa_boundaries(
    full_linker_component,
    swa_stored,
    previous_boundary,
    expected_boundary,
    load_refused,
):
    full = full_linker_component
    swa = SWAComponent.__new__(SWAComponent)
    swa.__dict__["_window_sub_pool"] = "swa"
    participates = swa_stored

    def prepare(phase, req, full_transfer, transfer, prefix_len, **kwargs):
        if phase == ExternalLinkerLoadPhase.PREPARE:
            req.kv.set_evicted_seqlen("swa", prefix_len - 2)
        return transfer

    swa.build_external_linker_transfer = MagicMock(
        return_value=PoolTransfer(
            name=PoolName.SWA, keys=["a", "b"], device_indices=torch.arange(20, 24)
        )
    )
    swa.update_external_linker_load = MagicMock(side_effect=prepare)
    cache = _cache_for_wrapper(
        _components_tuple=(full, swa),
        page_size=2,
        components={ComponentType.FULL: full, ComponentType.SWA: swa},
        insert=MagicMock(side_effect=AssertionError("the tail must stay private")),
    )
    backend = _FakeLinker()
    backend.load = MagicMock(return_value=not load_refused)
    if swa_stored:
        backend.pools[PoolName.SWA] = object()
    wrapper = UnifiedCacheLinkerWrapper(cache, backend)
    wrapper.hit_markers["rid"] = ExternalCacheHitMarker(
        tail_hashes=["a", "b"],
        device_hit_len=0,
    )
    kv = (
        ReqKvInfo()
        if previous_boundary is None
        else ReqKvInfo(
            kv_allocated_len=previous_boundary,
            window_evicted_seqlens={"swa": previous_boundary},
        )
    )
    req = SimpleNamespace(
        rid="rid",
        kv=kv,
        prefix_len=0,
        last_node=0,
        priority=0,
        swa_branching_seqlen=2,  # inside the loaded tail
    )
    restored_len, last_node = wrapper.load_back(req)

    assert last_node == 0
    if load_refused:
        # Refused before PREPARE: allocations undone, request untouched, recompute.
        assert restored_len == 0 and req.kv is kv
        assert wrapper.inflight_load_rids == []
        assert wrapper.private_load_indices == {}
        phases = [c.args[0] for c in swa.update_external_linker_load.call_args_list]
        assert phases == ([ExternalLinkerLoadPhase.ABORT] if participates else [])
        return
    assert restored_len == 4
    restored = wrapper.private_load_indices["rid"]
    assert restored.tolist() == list(range(4))
    assert wrapper.inflight_load_rids == ["rid"]
    assert torch.equal(wrapper.private_load_indices["rid"], restored)
    assert req.swa_branching_seqlen is None
    assert req.kv.get_evicted_seqlen("swa") == expected_boundary
    assert req.kv.kv_allocated_len == (previous_boundary or 0)
    assert [c.args[0] for c in full.build_external_linker_transfer.call_args_list] == [
        LinkerTransferPhase.LOAD
    ]
    if not participates:
        swa.build_external_linker_transfer.assert_not_called()
        swa.update_external_linker_load.assert_not_called()


def test_bidir_linker_rejects_partial_and_preserves_complete_split_state(
    full_linker_component,
):
    full = full_linker_component
    cache = _cache_for_wrapper(
        _components_tuple=(full,),
        components={ComponentType.FULL: full},
        tree_core=SimpleNamespace(enable_external_cache_linker=False, is_eagle=False),
        page_size=2,
        disable=False,
        prefetch_timeout_base=1.0,
        prefetch_timeout_per_page=0.1,
        _all_reduce_attn_groups=lambda _value, _op: None,
        get_last_hash_value=lambda _node: "prev",
        inc_lock_ref=lambda _node: SimpleNamespace(to_dec_params=lambda: object()),
    )
    backend = _FakeLinker()
    wrapper = UnifiedCacheLinkerWrapper(cache=cache, cache_linker=backend)
    key = RadixKey(array("q", [1, 2, 3, 4]))

    with patch(
        "sglang.srt.mem_cache.unified_cache.unified_cache_linker.get_storage_hash_str",
        return_value=["h0", "h1"],
    ):
        backend.restorable = [1]
        partial_res = MatchResult(
            device_prefix_len=0,
            last_device_node=0,
            last_host_node=0,
            best_match_node=0,
        )
        req_partial = SimpleNamespace(rid="bidir-partial", bidir_prefix_len=4)
        out_partial = wrapper.match(key=key, req=req_partial, result=partial_res)
        assert out_partial.host_hit_length == 0
        assert "bidir-partial" not in wrapper.hit_markers

        split_res = MatchResult(
            device_prefix_len=2,
            last_device_node=1,
            last_host_node=1,
            best_match_node=1,
        )
        req_split = SimpleNamespace(rid="bidir-split", bidir_prefix_len=4)
        out_split = wrapper.match(key=key, req=req_split, result=split_res)
        assert out_split.host_hit_length == 2
        assert out_split.full_kv_hit_length == 4
        assert "bidir-split" in wrapper.hit_markers

        wrapper.load_mode = "prefetch"
        prefetch_req = SimpleNamespace(
            rid="bidir-prefetch",
            cache_request_handle=CacheRequestHandle(rid="bidir-prefetch", attempt_id=0),
            bidir_prefix_len=4,
            prefix_len=0,
            last_node=0,
            positional_embed_overrides=None,
            full_untruncated_fill_ids=array("q", [1, 2, 3, 4, 5, 6]),
            extra_key=None,
            cache_salt=None,
            _user_cache_salt=None,
            media_prefix_identity=None,
            init_next_round_input=lambda *_args, **_kwargs: None,
            _compute_max_prefix_len=lambda _n: 4,
        )
        wrapper.prefetch(prefetch_req)
        assert prefetch_req.cache_request_handle not in wrapper.prefetches


def test_check_prefetch_progress_does_not_promote_unrelated_async_lookups():
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        _ExternalCachePrefetch,
    )

    cache = _cache_for_wrapper(
        prefetch_stop_policy="best_effort",
        _all_reduce_attn_groups=lambda _t, _op: None,
        dec_lock_ref=lambda *_args, **_kwargs: None,
    )
    backend = _FakeLinker()
    backend.prefetch_async_lookup = True
    wrapper = UnifiedCacheLinkerWrapper(cache=cache, cache_linker=backend)
    req_a = CacheRequestHandle(rid="a", attempt_id=0)
    req_b = CacheRequestHandle(rid="b", attempt_id=0)
    load_fut = Future()
    lookup_fut = Future()
    lookup_fut.set_result([1])
    wrapper.prefetches[req_a] = _ExternalCachePrefetch(
        req=SimpleNamespace(rid="a", bidir_prefix_len=-1),
        key=RadixKey(array("q", [1, 2])),
        device_hit_len=0,
        anchor_node_id=0,
        anchor_lock=None,
        hashes=["h0"],
        lookup_future=None,
        load_future=load_fut,
        component_transfers=[],
    )
    wrapper.prefetches[req_b] = _ExternalCachePrefetch(
        req=SimpleNamespace(rid="b", bidir_prefix_len=-1),
        key=RadixKey(array("q", [3, 4])),
        device_hit_len=0,
        anchor_node_id=0,
        anchor_lock=None,
        hashes=["h1"],
        lookup_future=lookup_fut,
        load_future=None,
        component_transfers=[],
    )
    promoted = []
    wrapper._finish_prefetch_lookup = lambda req: promoted.append(req)

    assert wrapper.check_prefetch_progress(req_a) is True
    assert promoted == []
    assert wrapper.prefetches[req_b].lookup_future is lookup_fut

    wrapper.check_prefetch_events()
    assert promoted == [req_b]


def test_prefetch_pre_evict_consensus_covers_mamba_state_slots():
    from sglang.srt.mem_cache.unified_cache.components import MambaComponent

    state_avail = [0]
    evict_calls = []

    def fake_evict(params):
        evict_calls.append(params)
        if params.mamba_num > 0:
            state_avail[0] += params.mamba_num

    allocator = SimpleNamespace(
        pools_share_memory=False,
        state_slots=SimpleNamespace(available_size=lambda: state_avail[0]),
    )
    cache = _cache_for_wrapper(
        page_size=1,
        token_to_kv_pool_allocator=allocator,
        mamba_evictable_size=lambda include_pinned=True: (
            1 if state_avail[0] == 0 else 0
        ),
        evict=fake_evict,
        _all_reduce_attn_groups=lambda _t, _op: None,
    )
    wrapper = UnifiedCacheLinkerWrapper(cache=cache, cache_linker=_FakeLinker())
    mamba_stub = object.__new__(MambaComponent)
    wrapper._components = [mamba_stub]

    all_can_load, all_can_fit = wrapper._prefetch_pre_evict_consensus(True, 1)
    assert (all_can_load, all_can_fit) == (True, True)
    assert len(evict_calls) == 1
    assert evict_calls[0].mamba_num == 1


class _AsyncEvictLinker(_InsertReadyLinker):
    def __init__(self, async_supported=True):
        super().__init__()
        self.async_supported = async_supported
        self.async_calls = []
        self.touch_calls = []
        self.unpublish_events = []
        self.wants_prefix_touch = True

    def offload_async_evict(self, transfers, wait_ready=True):
        if not self.async_supported:
            return None
        future = Future()
        future.set_running_or_notify_cancel()
        keys = list(next(t.keys for t in transfers if t.name == PoolName.KV) or [])
        self.async_calls.append((keys, wait_ready, future))
        return future

    def touch_prefix(self, keys):
        self.touch_calls.append(list(keys))

    def unpublishing_evicted_keys(self, keys):
        from contextlib import contextmanager

        @contextmanager
        def manager():
            self.unpublish_events.append(("enter", list(keys)))
            try:
                yield
            finally:
                self.unpublish_events.append(("exit", list(keys)))

        return manager()


def _async_write_back_wrapper(linker=None, ratio=0.08):
    cache = _cache_for_wrapper(tree_core=_FakeExternalTreeCore({}))
    cache.applied = []
    cache._apply_eviction_result = lambda result: cache.applied.append(result)
    linker = linker or _AsyncEvictLinker()
    linker.write_policy = "write_back"
    linker.write_back_headroom_ratio = ratio
    wrapper = UnifiedCacheLinkerWrapper(cache, linker)
    return wrapper, linker, cache


def _async_evict_batch(key="victim", touch_key="victim", result=None):
    item = (
        [PoolTransfer(name=PoolName.KV, keys=[key], device_indices=None)],
        [touch_key],
    )
    return [(item, [key], result if result is not None else object())]


def test_async_eviction_submit_defers_free_until_consensus_and_touches_prefix():
    wrapper, linker, cache = _async_write_back_wrapper()
    result = object()

    assert wrapper.supports_async_evict_write_back()
    assert wrapper.submit_async_write_back_evictions(
        _async_evict_batch(result=result), 2
    )

    assert len(linker.async_calls) == 1
    assert wrapper.pending_eviction_tokens() == 2
    assert cache.applied == []
    assert wrapper.ready_eviction_offload_seq() == 0

    linker.async_calls[0][2].set_result(True)
    assert wrapper.ready_eviction_offload_seq() == 1
    freed = wrapper.commit_eviction_offloads_through(1)

    assert freed == 2
    assert cache.applied == [result]
    assert linker.touch_calls == [["victim"]]
    assert linker.unpublish_events == [
        ("enter", ["victim"]),
        ("exit", ["victim"]),
    ]
    assert not wrapper.pending_eviction_offloads
    assert wrapper.pending_eviction_tokens() == 0


def test_async_eviction_seq_consensus_tolerates_one_rank_draining_early():
    wrapper, linker, cache = _async_write_back_wrapper()
    first = object()
    second = object()
    assert wrapper.submit_async_write_back_evictions(
        _async_evict_batch("k1", result=first), 2
    )
    assert wrapper.submit_async_write_back_evictions(
        _async_evict_batch("k2", result=second), 2
    )

    # Out-of-order completion alone cannot skip the earlier sequence.
    linker.async_calls[1][2].set_result(True)
    assert wrapper.ready_eviction_offload_seq() == 0
    linker.async_calls[0][2].set_result(True)
    assert wrapper.ready_eviction_offload_seq() == 2

    # An allocation emergency on this rank finalizes the first entry early.
    assert wrapper.drain_eviction_offloads_for_tokens(1) == 2
    assert cache.applied == [first]
    assert wrapper._local_finalized_evict_seq == 1

    # The group consensus later finalizes exactly the remaining prefix.
    assert wrapper.commit_eviction_offloads_through(2) == 2
    assert cache.applied == [first, second]
    assert not wrapper.pending_eviction_offloads


def test_async_eviction_fallback_syncs_and_commits_on_consensus():
    linker = _AsyncEvictLinker(async_supported=False)
    wrapper, linker, cache = _async_write_back_wrapper(linker)
    result = object()

    assert wrapper.supports_async_evict_write_back()
    assert not wrapper.submit_async_write_back_evictions(
        _async_evict_batch(result=result), 2
    )
    assert len(linker.sync_calls) == 1
    # Sequence stays aligned and immediately ready for rank consensus commit.
    assert wrapper.ready_eviction_offload_seq() == 1
    assert wrapper.has_uncommitted_eviction_offloads()
    assert cache.applied == []
    assert wrapper.commit_eviction_offloads_through(1) == 2
    assert cache.applied == [result]
    assert linker.touch_calls == [["victim"]]
    assert not wrapper.pending_eviction_offloads
    assert not wrapper.has_uncommitted_eviction_offloads()


def test_two_rank_async_eviction_fallback_early_drain_and_pause_stay_locked():
    w0, l0, c0 = _async_write_back_wrapper(_AsyncEvictLinker(async_supported=False))
    w1, l1, c1 = _async_write_back_wrapper(_AsyncEvictLinker(async_supported=True))
    r0_a, r1_a = object(), object()

    # Batch 1: rank 0 falls back synchronously while rank 1 submits async.
    assert not w0.submit_async_write_back_evictions(
        _async_evict_batch("k1", result=r0_a), 2
    )
    assert w1.submit_async_write_back_evictions(
        _async_evict_batch("k1", result=r1_a), 2
    )
    assert w0.ready_eviction_offload_seq() == 1
    assert w1.ready_eviction_offload_seq() == 0
    assert min(w0.ready_eviction_offload_seq(), w1.ready_eviction_offload_seq()) == 0
    l1.async_calls[0][2].set_result(True)
    min_seq = min(w0.ready_eviction_offload_seq(), w1.ready_eviction_offload_seq())
    assert min_seq == 1
    assert w0.commit_eviction_offloads_through(min_seq) == 2
    assert w1.commit_eviction_offloads_through(min_seq) == 2
    assert c0.applied == [r0_a] and c1.applied == [r1_a]

    # Batch 2: rank 0 emergency-drains early before pause, rank 1 stays pending.
    w0_async, l0_b, c0_b = _async_write_back_wrapper(
        _AsyncEvictLinker(async_supported=True)
    )
    w1_async, l1_b, c1_b = _async_write_back_wrapper(
        _AsyncEvictLinker(async_supported=True)
    )
    assert w0_async.submit_async_write_back_evictions(_async_evict_batch("k2"), 10)
    assert w1_async.submit_async_write_back_evictions(_async_evict_batch("k2"), 10)
    l0_b.async_calls[0][2].set_result(True)
    assert w0_async.drain_eviction_offloads_for_tokens(1) == 10
    # Both ranks agree uncommitted evictions exist during pause so neither skips collectives.
    assert w0_async.has_uncommitted_eviction_offloads()
    assert w1_async.has_uncommitted_eviction_offloads()

    # Post-commit alignment: both ranks compute the identical deficit even though
    # rank 0 drained early (freed=0 on commit) and rank 1 freed 10 on commit.
    l1_b.async_calls[0][2].set_result(True)
    drains0, drains1 = [], []
    avail = [30, 20]

    def make_step_cache(idx, wrapper, drain_log):
        c = SimpleNamespace(
            linker=wrapper,
            page_size=1,
            token_to_kv_pool_allocator=SimpleNamespace(size=1000),
            _pool_available=lambda ct: avail[idx],
            full_evictable_size=lambda: 500,
            _drain_for_linker_write_back=lambda n: drain_log.append(n) or n,
        )
        orig_apply = wrapper.cache._apply_eviction_result

        def on_apply(res):
            orig_apply(res)
            avail[idx] += 10

        wrapper.cache._apply_eviction_result = on_apply
        return c

    sc0 = make_step_cache(0, w0_async, drains0)
    sc1 = make_step_cache(1, w1_async, drains1)
    # Run the two collectives in lockstep between rank 0 and rank 1.
    step_t0 = torch.tensor(
        [w0_async.ready_eviction_offload_seq(), 1 << 62, avail[0], 500, 0, 0],
        dtype=torch.int64,
    )
    step_t1 = torch.tensor(
        [
            w1_async.ready_eviction_offload_seq(),
            w1_async.pending_eviction_offloads[0].seq,
            avail[1],
            500,
            -w1_async.pending_eviction_tokens(),
            -len(w1_async.pending_eviction_offloads),
        ],
        dtype=torch.int64,
    )
    merged1 = torch.minimum(step_t0, step_t1)
    merged2 = torch.tensor([30, 500, 0, 0], dtype=torch.int64)
    q0 = [merged1.clone(), merged2.clone()]
    q1 = [merged1.clone(), merged2.clone()]
    sc0._all_reduce_attn_groups = lambda t, op: t.copy_(q0.pop(0))
    sc1._all_reduce_attn_groups = lambda t, op: t.copy_(q1.pop(0))
    UnifiedRadixCache._step_linker_write_back_evictions(sc0)
    UnifiedRadixCache._step_linker_write_back_evictions(sc1)
    assert drains0 == drains1 == [40]
    assert not w0_async.has_uncommitted_eviction_offloads()
    assert not w1_async.has_uncommitted_eviction_offloads()


def test_write_back_rejects_backend_without_sync_evict_offload():
    cache = _cache_for_wrapper(tree_core=_FakeExternalTreeCore({}))
    linker = _FakeLinker()
    linker.write_policy = "write_back"
    with pytest.raises(ValueError, match="write_policy='write_back'"):
        UnifiedCacheLinkerWrapper(cache, linker)


def test_write_back_preserves_skip_offload_prefix_for_full_and_partial_nodes():
    n1 = SimpleNamespace(
        id=1, external_cache_stored=False, write_through_pending_id=None
    )
    n2 = SimpleNamespace(
        id=2, external_cache_stored=False, write_through_pending_id=None
    )
    tree = _FakeExternalTreeCore({1: n1, 2: n2})
    marked = []
    tree.collect_path_info = lambda ids: (
        (
            SimpleNamespace(node_id=1, parent_id=0, path_end=4),
            SimpleNamespace(node_id=2, parent_id=1, path_end=8),
        ),
    )
    tree.get_hash_values = lambda nid: ["h0", "h1"] if nid == 1 else ["h2", "h3"]
    tree.mark_external_cache_stored_path = lambda nid, pid: (
        marked.append((nid, pid))
        or setattr(tree.nodes[nid], "external_cache_stored", True)
    )
    tree.build_external_linker_offload_transfers = lambda nid: (
        None
        if tree.nodes[nid].external_cache_stored
        else [
            PoolTransfer(
                name=PoolName.KV,
                keys=tree.get_hash_values(nid),
                device_indices=torch.tensor([10, 11, 12, 13], dtype=torch.int64),
                start_owner=1,
            )
        ]
    )
    cache = _cache_for_wrapper(tree_core=tree, page_size=2)
    linker = _InsertReadyLinker()
    linker.write_policy = "write_back"
    wrapper = UnifiedCacheLinkerWrapper(cache, linker)

    # First 6 tokens (pages h0, h1, h2) delegated to prefill; h3 stays local.
    with wrapper.skip_offload_prefix(6):
        wrapper.note_write_back_insert(2, prev_prefix_len=0)

    assert marked == [(1, 0)]
    assert wrapper.prepare_write_back_eviction(1) is None
    prepared = wrapper.prepare_write_back_eviction(2)
    assert prepared is not None
    (kv_transfer,) = prepared[0]
    assert kv_transfer.keys == ["h3"]
    assert kv_transfer.device_indices.tolist() == [12, 13]
    assert kv_transfer.start_owner == 2


def test_emergency_drain_rechecks_target_component_availability():
    avail = {ComponentType.MAMBA: 0}
    drained = []

    def drain_one(_tokens):
        step = len(drained)
        drained.append(step)
        if step == 1:
            avail[ComponentType.MAMBA] = 2
        return 128

    pending = [object(), object()]

    def drain_pop(tokens):
        pending.pop(0)
        return drain_one(tokens)

    cache = SimpleNamespace(
        is_write_back=False,
        _linker_is_write_back=lambda: True,
        linker=SimpleNamespace(
            pending_eviction_offloads=pending,
            drain_eviction_offloads_for_tokens=drain_pop,
        ),
        _pool_available=lambda ct: avail[ct],
        tree_core=SimpleNamespace(
            evict_device_start=lambda *a: None,
            evict_device_end=lambda *a: None,
        ),
    )
    UnifiedRadixCache._evict_device_walk(
        cache,
        ComponentType.MAMBA,
        walk_quota=2,
        request_cnt=2,
        tracker={ComponentType.MAMBA: 0},
        target_reached=lambda ct: avail[ct] >= 2,
        demand={ComponentType.MAMBA: 2},
        satisfied=None,
    )
    # Must drain past the first batch (0 Mamba slots freed, 128 FULL tokens) to the second.
    assert drained == [0, 1]


def test_pd_decode_polls_external_linker_events_without_pending_offloads():
    from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin

    polled = []
    fake = SimpleNamespace(
        enable_decode_hicache=False,
        tree_cache=SimpleNamespace(
            linker=SimpleNamespace(pending_offloads=[]),
            check_hicache_events=lambda: polled.append(True),
        ),
        disagg_decode_transfer_queue=SimpleNamespace(
            resolve_deferred_releases=lambda: None,
            publish_pending_metadata=lambda: None,
            pop_transferred=lambda: [],
            queue=[],
        ),
        disagg_decode_prealloc_queue=SimpleNamespace(
            publish_pending_destinations=lambda: None,
            move_resumed=lambda q: None,
            retracted_queue=[],
            pop_preallocated=lambda: [],
            queue=[],
        ),
        waiting_queue=[],
        polling_count=0,
        polling_interval=999,
        scheduler_stage_metrics=None,
    )
    with patch(
        "sglang.srt.disaggregation.decode.get_disagg",
        return_value=SimpleNamespace(
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_decode_polling_interval=999,
        ),
    ):
        SchedulerDisaggregationDecodeMixin.process_decode_queue(fake)
    assert polled == [True]


def test_zero_write_back_headroom_disables_async_eviction_path():
    wrapper, linker, cache = _async_write_back_wrapper(ratio=0.0)
    assert wrapper.is_write_back
    assert not wrapper.supports_async_evict_write_back()


def test_invalid_write_back_headroom_ratio_is_rejected():
    cache = _cache_for_wrapper(tree_core=_FakeExternalTreeCore({}))
    linker = _AsyncEvictLinker()
    linker.write_policy = "write_back"
    linker.write_back_headroom_ratio = 0.26
    with pytest.raises(ValueError, match="write_back_headroom_ratio"):
        UnifiedCacheLinkerWrapper(cache, linker)


def test_clear_state_drains_pending_eviction_offloads_and_resets_sequence():
    wrapper, linker, cache = _async_write_back_wrapper()
    result = object()
    assert wrapper.submit_async_write_back_evictions(
        _async_evict_batch(result=result), 2
    )
    linker.async_calls[0][2].set_result(True)

    wrapper._clear_state()

    assert cache.applied == [result]
    assert not wrapper.pending_eviction_offloads
    assert wrapper._next_evict_offload_seq == 0
    assert wrapper._local_finalized_evict_seq == 0


def test_write_back_headroom_step_commits_consensus_and_drains_deficit():
    cache = SimpleNamespace()
    calls = []
    avail = {"value": 20}
    pending = [SimpleNamespace(seq=7)]

    def commit(seq):
        calls.append(("commit", seq))
        pending.clear()
        avail["value"] += 10
        return 10

    linker = SimpleNamespace(
        ready_eviction_offload_seq=lambda: 7,
        commit_eviction_offloads_through=commit,
        write_back_headroom_ratio=0.04,
        pending_eviction_tokens=lambda: 10 if pending else 0,
        pending_eviction_offloads=pending,
    )
    cache.linker = linker
    cache._pool_available = lambda ct: avail["value"]
    cache.token_to_kv_pool_allocator = SimpleNamespace(size=1000)
    cache.tree_core = SimpleNamespace(page_size=1, full_evictable_size=lambda: 500)
    cache.page_size = 1
    cache.full_evictable_size = lambda: cache.tree_core.full_evictable_size()
    cache._all_reduce_attn_groups = lambda tensor, op: None
    cache._drain_for_linker_write_back = lambda tokens: (
        calls.append(("drain", tokens)) or tokens
    )

    UnifiedRadixCache._step_linker_write_back_evictions(cache)

    # headroom is 40; commit frees 10 of the 20 initially free tokens, leaving a deficit of 10.
    assert calls == [("commit", 7), ("drain", 10)]


def test_write_back_headroom_step_preserves_evictable_floor_under_high_utilization():
    cache = SimpleNamespace()
    calls = []
    evictable = {"value": 40}
    linker = SimpleNamespace(
        ready_eviction_offload_seq=lambda: 3,
        commit_eviction_offloads_through=lambda seq: calls.append(("commit", seq)) or 0,
        write_back_headroom_ratio=0.04,
        pending_eviction_tokens=lambda: 0,
        pending_eviction_offloads=[],
    )
    cache.linker = linker
    cache._pool_available = lambda ct: 0
    cache.token_to_kv_pool_allocator = SimpleNamespace(size=1000)
    cache.tree_core = SimpleNamespace(
        page_size=1,
        full_evictable_size=lambda: evictable["value"],
    )
    cache.page_size = 1
    cache.full_evictable_size = lambda: cache.tree_core.full_evictable_size()
    cache._all_reduce_attn_groups = lambda tensor, op: None
    cache._drain_for_linker_write_back = lambda tokens: (
        calls.append(("drain", tokens)) or tokens
    )

    for value in (30, 40):
        calls.clear()
        evictable["value"] = value
        UnifiedRadixCache._step_linker_write_back_evictions(cache)

        # headroom is 40; evictable tokens at or below it are not drainable.
        assert calls == [("commit", 3)]

    calls.clear()
    evictable["value"] = 55
    UnifiedRadixCache._step_linker_write_back_evictions(cache)

    # The high-utilization deficit is 40, but only 15 tokens are above the evictable floor.
    assert calls == [("commit", 3), ("drain", 15)]


def test_flush_write_back_empty_evicted_keys_still_unpublishes():
    from contextlib import contextmanager

    events = []

    class Linker:
        def offload_sync_batch(self, prepared):
            raise AssertionError(f"unexpected prepared offload: {prepared}")

        def unpublishing_evicted_keys(self, keys):
            @contextmanager
            def manager():
                events.append(("enter", list(keys)))
                try:
                    yield
                finally:
                    events.append(("exit", list(keys)))

            return manager()

    cache = SimpleNamespace()
    cache.linker = Linker()
    applied = []
    cache._apply_eviction_result = lambda result: applied.append(result)
    result = object()
    pending = [(None, [], result)]

    UnifiedRadixCache._flush_linker_write_back_evictions(cache, pending)

    assert events == [("enter", []), ("exit", [])]
    assert applied == [result]
    assert pending == []


def test_submit_async_write_back_empty_evicted_keys_still_unpublishes_without_prepared():
    wrapper, linker, cache = _async_write_back_wrapper()
    result = object()

    assert wrapper.submit_async_write_back_evictions([(None, [], result)], 1)

    assert cache.applied == [result]
    assert linker.unpublish_events == [("enter", []), ("exit", [])]


def test_submit_async_write_back_fallback_empty_evicted_keys_still_unpublishes():
    linker = _AsyncEvictLinker(async_supported=False)
    wrapper, linker, cache = _async_write_back_wrapper(linker)
    result = object()
    batch = _async_evict_batch(result=result)
    batch[0] = (batch[0][0], [], result)

    assert not wrapper.submit_async_write_back_evictions(batch, 1)
    assert wrapper.commit_eviction_offloads_through(1) == 1

    assert cache.applied == [result]
    assert linker.unpublish_events == [("enter", []), ("exit", [])]


def test_finalize_async_write_back_empty_evicted_keys_still_unpublishes():
    wrapper, linker, cache = _async_write_back_wrapper()
    result = object()
    batch = _async_evict_batch(result=result)
    batch[0] = (batch[0][0], [], result)

    assert wrapper.submit_async_write_back_evictions(batch, 1)
    linker.async_calls[0][2].set_result(True)
    assert wrapper.commit_eviction_offloads_through(1) == 1

    assert cache.applied == [result]
    assert linker.unpublish_events == [("enter", []), ("exit", [])]


def test_write_back_headroom_high_ratio_drains_above_capped_evictable_floor():
    cache = SimpleNamespace()
    calls = []
    linker = SimpleNamespace(
        ready_eviction_offload_seq=lambda: 3,
        commit_eviction_offloads_through=lambda seq: calls.append(("commit", seq)) or 0,
        write_back_headroom_ratio=0.12,
        pending_eviction_tokens=lambda: 0,
        pending_eviction_offloads=[],
    )
    cache.linker = linker
    cache._pool_available = lambda ct: 0
    cache.token_to_kv_pool_allocator = SimpleNamespace(size=1000)
    cache.tree_core = SimpleNamespace(page_size=1, full_evictable_size=lambda: 100)
    cache.page_size = 1
    cache.full_evictable_size = lambda: cache.tree_core.full_evictable_size()
    cache._all_reduce_attn_groups = lambda tensor, op: None
    cache._drain_for_linker_write_back = lambda tokens: (
        calls.append(("drain", tokens)) or tokens
    )

    UnifiedRadixCache._step_linker_write_back_evictions(cache)

    # headroom is 120, but the non-drainable evictable floor is capped at 40;
    # min(120 deficit, 60 step cap, 100 - 40 drainable) therefore drains 60.
    assert calls == [("commit", 3), ("drain", 60)]


def test_drain_for_linker_write_back_skips_already_backed_prefetched_leaves():
    def step_result(node_id, made_progress=True):
        return SimpleNamespace(
            mamba_backup_node_id=None,
            swa_backup_node_id=None,
            device_frees=[],
            host_frees=[],
            tracker={},
            cache_actions=[],
            node_id=node_id,
            made_progress=made_progress,
        )

    def run_drain(
        nodes, values, prepared_by_node, token_counts, target, reduce_any_work=None
    ):
        cache = SimpleNamespace()
        sequence = list(nodes)
        prepare_calls = []
        evict_leaf_calls = []
        submit_calls = []
        applied = []
        starts = []
        ends = []

        def next_node(ct, tracker):
            if sequence:
                return step_result(sequence.pop(0))
            return step_result(None, made_progress=False)

        def evict_leaf(node_id, is_write_back):
            evict_leaf_calls.append((node_id, is_write_back))
            return SimpleNamespace(
                unbacked_tokens=0,
                tracker={ComponentType.FULL: token_counts[node_id]},
                backup_kv=None,
            )

        def prepare(node_id):
            prepare_calls.append(node_id)
            return prepared_by_node[node_id]

        tree_core = SimpleNamespace(
            evict_device_start=lambda ct, tokens: starts.append((ct, tokens)),
            evict_device_next_node=next_node,
            evict_device_end=lambda ct: ends.append(ct),
            get_component_device_value=lambda node_id, ct: values.get(node_id),
            evict_device_leaf=evict_leaf,
        )

        def submit(batch, drained):
            submit_calls.append((batch, drained))
            return True

        linker = SimpleNamespace(
            prepare_write_back_eviction=prepare,
            submit_async_write_back_evictions=submit,
            _write_back_skip_keys=set(),
        )
        cache.linker = linker
        cache.tree_core = tree_core
        cache._linker_evicted_keys = lambda node_id: None
        cache._apply_eviction_result = lambda result: applied.append(result)
        cache._tracks_write_through_unbacked_evictions = lambda: False
        cache._accumulate_tracker = lambda tracker, delta: tracker.update(delta)
        cache._all_reduce_attn_groups = reduce_any_work or (lambda tensor, op: None)
        cache._evict_device_next_node = lambda *args, **kwargs: (
            UnifiedRadixCache._evict_device_next_node(cache, *args, **kwargs)
        )
        cache._evict_device_leaf_for_linker_write_back = lambda *args, **kwargs: (
            UnifiedRadixCache._evict_device_leaf_for_linker_write_back(
                cache, *args, **kwargs
            )
        )

        drained = UnifiedRadixCache._drain_for_linker_write_back(cache, target)
        return dict(
            drained=drained,
            prepare_calls=prepare_calls,
            evict_leaf_calls=evict_leaf_calls,
            submit_calls=submit_calls,
            starts=starts,
            ends=ends,
        )

    backed_only = run_drain(
        [101],
        values={101: [0] * 12},
        prepared_by_node={101: None},
        token_counts={101: 12},
        target=10,
    )
    assert backed_only["drained"] == 0
    assert backed_only["prepare_calls"] == [101]
    assert backed_only["evict_leaf_calls"] == []
    # When every rank has only already-backed leaves, skip creating a synthetic
    # empty pending sequence so normal scheduling can still reach idle/flush.
    assert backed_only["submit_calls"] == []
    assert backed_only["starts"] == [(ComponentType.FULL, 10)]
    assert backed_only["ends"] == [ComponentType.FULL]

    # When another rank has real work (MAX all-reduce == 1), the empty rank
    # still submits an empty placeholder to keep cross-rank sequence IDs locked.
    peer_has_work = run_drain(
        [101],
        values={101: [0] * 12},
        prepared_by_node={101: None},
        token_counts={101: 12},
        target=10,
        reduce_any_work=lambda tensor, op: tensor.fill_(1),
    )
    assert peer_has_work["drained"] == 0
    assert peer_has_work["submit_calls"] == [([], 0)]

    prepared_item = object()
    mixed = run_drain(
        [201, 202],
        values={201: [0] * 4, 202: [0] * 6},
        prepared_by_node={201: None, 202: prepared_item},
        token_counts={201: 4, 202: 6},
        target=5,
    )
    assert mixed["drained"] == 6
    assert mixed["prepare_calls"] == [201, 202]
    assert mixed["evict_leaf_calls"] == [(202, False)]
    assert len(mixed["submit_calls"]) == 1
    batch, submitted_tokens = mixed["submit_calls"][0]
    assert submitted_tokens == 6
    assert len(batch) == 1
    assert batch[0][0] is prepared_item


def test_pending_async_eviction_slots_count_as_protected_until_commit():
    wrapper, linker, _ = _async_write_back_wrapper()
    result = SimpleNamespace(
        tracker={
            ComponentType.FULL: 2,
            ComponentType.SWA: 3,
            ComponentType.MAMBA: 1,
        }
    )
    assert wrapper.submit_async_write_back_evictions(
        _async_evict_batch(result=result), 2
    )

    cache = SimpleNamespace(
        linker=wrapper,
        tree_core=SimpleNamespace(
            full_protected_size=lambda: 10,
            component_protected_size=lambda component: 20,
            mamba_protected_size=lambda: 30,
        ),
        components={
            ComponentType.SWA: SimpleNamespace(pool_name=PoolName.SWA),
        },
        window_slot_of=lambda sub_pool: ComponentType.SWA,
    )
    cache.full_protected_size = lambda: UnifiedRadixCache.full_protected_size(cache)

    assert UnifiedRadixCache.full_protected_size(cache) == 12
    assert UnifiedRadixCache.protected_size(cache) == 12
    # The detached leaves close the pool-conservation gap while their copies drain:
    # available(18) + evictable(2) + protected(12) == total(32).
    assert 18 + 2 + UnifiedRadixCache.full_protected_size(cache) == 32
    assert UnifiedRadixCache.window_protected_size(cache, "window") == 23
    assert UnifiedRadixCache.mamba_protected_size(cache) == 31

    linker.async_calls[0][2].set_result(True)
    assert wrapper.commit_eviction_offloads_through(1) == 2

    assert UnifiedRadixCache.full_protected_size(cache) == 10
    assert UnifiedRadixCache.protected_size(cache) == 10
    assert UnifiedRadixCache.window_protected_size(cache, "window") == 20
    assert UnifiedRadixCache.mamba_protected_size(cache) == 30


def test_scheduler_waits_for_and_polls_pending_async_eviction_offloads():
    wrapper, linker, _ = _async_write_back_wrapper()
    result = SimpleNamespace(tracker={ComponentType.FULL: 2})
    assert wrapper.submit_async_write_back_evictions(
        _async_evict_batch(result=result), 2
    )

    tree_cache = SimpleNamespace(
        linker=wrapper,
        check_hicache_events=MagicMock(),
    )
    scheduler = SimpleNamespace(
        running_batch=SimpleNamespace(is_empty=lambda: True),
        last_batch=None,
        _pp_microbatches_drained=lambda: True,
        pause_state=SimpleNamespace(paused=False),
        request_receiver=SimpleNamespace(has_pending=lambda: False),
        uocr_runtime=None,
        disaggregation_mode=None,
        decode_offload_manager=None,
        enable_hierarchical_cache=False,
        enable_lmcache=False,
        enable_unified_cache_external_linker=True,
        tree_cache=tree_cache,
        request_lists=lambda: {},
    )

    with get_context().override_server_args(disable_overlap_schedule=True):
        assert not Scheduler.is_fully_idle(scheduler)

    Scheduler.process_paused_linker_io(scheduler)
    tree_cache.check_hicache_events.assert_called_once_with(allow_proactive_drain=False)

    linker.async_calls[0][2].set_result(True)
    assert wrapper.commit_eviction_offloads_through(1) == 2
    tree_cache.check_hicache_events.reset_mock()
    Scheduler.process_paused_linker_io(scheduler)
    tree_cache.check_hicache_events.assert_not_called()

    with get_context().override_server_args(disable_overlap_schedule=True):
        assert Scheduler.is_fully_idle(scheduler)


def test_empty_async_write_back_batch_still_advances_seq_for_consensus():
    w0, l0, _ = _async_write_back_wrapper()
    w1, _, _ = _async_write_back_wrapper()

    assert w0.submit_async_write_back_evictions(_async_evict_batch("k1"), 2)
    assert w1.submit_async_write_back_evictions([], 0)
    assert w0._next_evict_offload_seq == 1
    assert w1._next_evict_offload_seq == 1
    assert w1.ready_eviction_offload_seq() == 1
    assert w1.has_uncommitted_eviction_offloads()

    l0.async_calls[0][2].set_result(True)
    assert min(w0.ready_eviction_offload_seq(), w1.ready_eviction_offload_seq()) == 1
    w0.commit_eviction_offloads_through(1)
    w1.commit_eviction_offloads_through(1)
    assert not w0.has_uncommitted_eviction_offloads()
    assert not w1.has_uncommitted_eviction_offloads()


def test_touch_prefix_exception_still_finalizes_and_advances_seq():
    wrapper, linker, cache = _async_write_back_wrapper()
    linker.touch_prefix = MagicMock(side_effect=RuntimeError("touch failed"))
    result = object()
    assert wrapper.submit_async_write_back_evictions(
        _async_evict_batch("k1", result=result), 2
    )
    linker.async_calls[0][2].set_result(True)
    assert wrapper.commit_eviction_offloads_through(1) == 2
    assert cache.applied == [result]
    assert wrapper._local_finalized_evict_seq == 1
    assert not wrapper.has_uncommitted_eviction_offloads()


def test_close_drains_pending_eviction_offloads_before_closing_linker():
    wrapper, linker, cache = _async_write_back_wrapper()
    events = []
    result = object()
    cache._apply_eviction_result = lambda r: events.append(("apply", r))
    linker.close = lambda: events.append(("close", None))
    assert wrapper.submit_async_write_back_evictions(
        _async_evict_batch("k1", result=result), 2
    )
    linker.async_calls[0][2].set_result(True)

    wrapper.close()
    assert events == [("apply", result), ("close", None)]


def test_prepare_failure_in_submit_async_eviction_still_releases_and_advances_seq():
    wrapper, linker, cache = _async_write_back_wrapper()
    linker.publish_generation = MagicMock(side_effect=RuntimeError("boom"))
    result = object()
    assert not wrapper.submit_async_write_back_evictions(
        _async_evict_batch("k1", result=result), 2
    )
    assert cache.applied == [result]
    assert wrapper._next_evict_offload_seq == 1
    assert wrapper.ready_eviction_offload_seq() == 1


def test_discard_write_back_skip_keys_reclaims_evicted_keys():
    wrapper, _, _ = _async_write_back_wrapper()
    wrapper._write_back_skip_keys.update(["k1", "k2", "k3"])
    wrapper.discard_write_back_skip_keys(["k1", "k2"])
    assert wrapper._write_back_skip_keys == {"k3"}


def test_offload_sync_batch_catches_per_group_exception_and_continues():
    """A recoverable storage exception in one sync write-back group must not skip remaining groups."""
    wrapper, linker, _ = _async_write_back_wrapper()
    linker.wants_prefix_touch = True
    linker.touch_prefix = MagicMock()
    seen = []

    def offload_sync(group, *, wait_ready=True):
        seen.append(group[0].keys[0])
        if len(seen) == 1:
            raise OSError("transient storage failure on group 0")
        return True

    linker.offload_sync = offload_sync
    g0 = [
        PoolTransfer(
            name=PoolName.KV,
            keys=["k0"],
            host_indices=torch.tensor([0]),
            device_indices=torch.tensor([0]),
        ),
        PoolTransfer(
            name=PoolName.MAMBA,
            keys=["m0"],
            host_indices=torch.tensor([0]),
            device_indices=torch.tensor([0]),
        ),
    ]
    g1 = [
        PoolTransfer(
            name=PoolName.KV,
            keys=["k1"],
            host_indices=torch.tensor([1]),
            device_indices=torch.tensor([1]),
        ),
        PoolTransfer(
            name=PoolName.MAMBA,
            keys=["m1"],
            host_indices=torch.tensor([1]),
            device_indices=torch.tensor([1]),
        ),
    ]

    ok = wrapper.offload_sync_batch([(g0, ["k0"]), (g1, ["k1"])])
    assert not ok
    assert seen == ["k0", "k1"]
    linker.touch_prefix.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
