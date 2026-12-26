"""Unit tests for the Mooncake direct linker's grouped, concurrent layer loads."""

import threading
import time
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError, wait
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolEntry,
    DevicePoolGroup,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    PrefetchStatus,
    TransferReady,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

SLICE = 10


class FakePool:
    def __init__(self, skip_layers=()):
        self.skip_layers = set(skip_layers)

    def prepare_locations(self, host_indices):
        return list(host_indices)

    def get_prepared_layers_range_meta(self, locations, layers):
        layers = [layer for layer in layers if layer not in self.skip_layers]
        if not layers:
            return None
        ptrs = [[(row, layer) for layer in layers] for row in locations]
        sizes = [[SLICE] * len(layers) for _ in locations]
        offsets = [[layer * SLICE for layer in layers] for _ in locations]
        return ptrs, sizes, offsets


class FakeStore:
    def __init__(self, delay=None, fail_key=None):
        self.delay = delay or (lambda keys: 0)
        self.fail_key = fail_key
        self.lock = threading.Lock()
        self.ranges = []
        self.calls = []
        self.events = []

    def batch_get_session_start(self, keys):
        return [0] * len(keys)

    def batch_get_session_end(self, keys):
        with self.lock:
            self.events.append(("end", time.monotonic()))

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        time.sleep(self.delay(keys))
        with self.lock:
            self.calls.append(list(keys))
            for key, key_ptrs, key_sizes, key_offsets in zip(
                keys, ptrs, sizes, offsets
            ):
                assert len(key_ptrs) == len(key_sizes) == len(key_offsets)
                assert all(size == SLICE for size in key_sizes)
                for ptr, offset in zip(key_ptrs, key_offsets):
                    self.ranges.append((key, ptr, offset))
            self.events.append(("get", time.monotonic()))
        if self.fail_key in keys:
            return [0] * len(keys)
        return [sum(item) for item in sizes]


class FakeStorage:
    def __init__(self, store):
        self.store = store

    def _get_hybrid_page_component_keys(self, keys, transfer):
        return keys, None

    def _tag_keys(self, keys):
        return keys


class RecordingCounter(LayerWiseLoadCounter):
    def __init__(self, num_layers):
        super().__init__(num_layers)
        self.order = []

    def complete(self, index, layer):
        self.order.append(layer)
        super().complete(index, layer)


def make_linker(store, *, num_layers, layer_group, threads, pools):
    linker = object.__new__(MooncakeDirectLinker)
    linker.num_layers = num_layers
    linker.load_layer_group = layer_group
    linker.load_threads = threads
    linker.load_io_executor = ThreadPoolExecutor(threads)
    linker.pools = pools
    linker.storage = FakeStorage(store)
    linker.layer_done_counter = RecordingCounter(num_layers)
    linker.staging = None
    return linker


def transfer(name, keys):
    return PoolTransfer(name=name, keys=keys, host_indices=list(range(len(keys))))


def load(linker, request_transfers):
    index = linker.layer_done_counter.update_producer()
    linker.load_layer_wise(index, request_transfers)
    return index


class TestGroupedLoad(CustomTestCase):
    def test_every_layer_range_is_read_once_per_key(self):
        store = FakeStore()
        linker = make_linker(
            store,
            num_layers=5,
            layer_group=2,
            threads=2,
            pools={PoolName.KV: FakePool(), PoolName.INDEXER: FakePool({1, 2})},
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        keys = [f"k{i}" for i in range(3)]
        index = load(
            linker,
            [[transfer(PoolName.KV, keys), transfer(PoolName.INDEXER, keys[:2])]],
        )
        self.assertTrue(linker.layer_done_counter.finish(index))
        expected = [
            (key, (row, layer), layer * SLICE)
            for row, key in enumerate(keys)
            for layer in range(5)
        ] + [
            (key, (row, layer), layer * SLICE)
            for row, key in enumerate(keys[:2])
            for layer in (0, 3, 4)
        ]
        self.assertCountEqual(store.ranges, expected)
        # Groups of two layers carry two ranges per key; keys split over two threads.
        self.assertTrue(all(len(call) <= 2 for call in store.calls))
        self.assertEqual(linker.layer_done_counter.order, [0, 1, 2, 3, 4])

    def test_layers_complete_in_order_when_later_groups_finish_first(self):
        store = FakeStore(delay=lambda keys: 0.05 if keys == ["k0"] else 0)
        linker = make_linker(
            store,
            num_layers=4,
            layer_group=1,
            threads=4,
            pools={PoolName.KV: FakePool()},
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        index = load(linker, [[transfer(PoolName.KV, ["k0"])]])
        self.assertTrue(linker.layer_done_counter.finish(index))
        self.assertEqual(linker.layer_done_counter.order, [0, 1, 2, 3])

    def test_landed_groups_complete_before_later_groups_are_submitted(self):
        submitted = []
        last_submit = threading.Event()
        release = threading.Event()

        linker = make_linker(
            FakeStore(),
            num_layers=3,
            layer_group=1,
            threads=2,
            pools={PoolName.KV: FakePool()},
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        submit = linker.load_io_executor.submit

        def recording_submit(*args):
            if len(submitted) == 1:
                # Group 0's reads land while group 1 is being submitted.
                wait(list(submitted), timeout=5)
            elif len(submitted) == 2:
                last_submit.set()
                if not release.wait(5):
                    raise TimeoutError("Last group was not released")
            future = submit(*args)
            submitted.append(future)
            return future

        counter = linker.layer_done_counter
        index = counter.update_producer()
        with patch.object(linker.load_io_executor, "submit", recording_submit):
            with ThreadPoolExecutor(1) as loader:
                loading = loader.submit(
                    linker.load_layer_wise, index, [[transfer(PoolName.KV, ["k0"])]]
                )
                try:
                    self.assertTrue(last_submit.wait(5))
                    # Layer 0 completes while the load thread still submits layer 2.
                    counter.futures[index][0].result(timeout=5)
                    self.assertFalse(counter.futures[index][2].done())
                finally:
                    release.set()
                loading.result(timeout=5)
        self.assertTrue(counter.finish(index))
        self.assertEqual(counter.order, [0, 1, 2])

    def test_failed_group_keeps_later_groups_unpublished(self):
        store = FakeStore(
            delay=lambda keys: 0.05 if keys == ["k0"] else 0, fail_key="k0"
        )
        linker = make_linker(
            store,
            num_layers=3,
            layer_group=1,
            threads=3,
            pools={
                PoolName.KV: FakePool(skip_layers={1, 2}),
                PoolName.INDEXER: FakePool({0}),
            },
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        index = load(
            linker,
            [[transfer(PoolName.KV, ["k0"]), transfer(PoolName.INDEXER, ["i0"])]],
        )
        # Layers 1-2 land before layer 0 fails, but never complete ahead of it.
        self.assertFalse(linker.layer_done_counter.finish(index))
        self.assertEqual(linker.layer_done_counter.order, [])

    def test_failure_waits_for_inflight_reads_before_releasing_consumers(self):
        """Failed loads must stop writing before consumers can recycle their rows."""
        # Range-building failures happen before any read; see TestLoadFence.
        for failure in ("read", "submit"):
            with self.subTest(failure=failure):
                self._check_failure_drains_reads(failure)

    def _check_failure_drains_reads(self, failure):
        slow_started = threading.Event()
        release_slow = threading.Event()
        failure_triggered = threading.Event()

        def fail():
            if not slow_started.wait(5):
                raise TimeoutError("Slow read did not start")
            failure_triggered.set()
            raise RuntimeError("Injected load failure")

        class BlockingStore(FakeStore):
            def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
                if keys == ["slow"]:
                    slow_started.set()
                    if not release_slow.wait(5):
                        raise TimeoutError("Slow read was not released")
                else:
                    fail()
                return super().batch_get_into_multi_buffer_ranges(
                    keys, ptrs, sizes, offsets
                )

        store = BlockingStore()
        pools = {PoolName.KV: FakePool()}
        keys = ["bad", "slow"] if failure == "read" else ["slow", "bad"]
        transfers = [transfer(PoolName.KV, keys)]
        linker = make_linker(store, num_layers=1, layer_group=1, threads=2, pools=pools)
        self.addCleanup(linker.load_io_executor.shutdown)
        submit = linker.load_io_executor.submit

        def submit_or_fail(fn, name, keys, *args):
            if failure == "submit" and keys == ["bad"]:
                fail()
            return submit(fn, name, keys, *args)

        index = linker.layer_done_counter.update_producer()
        with patch.object(linker.load_io_executor, "submit", submit_or_fail):
            with ThreadPoolExecutor(2) as consumers:
                loading = consumers.submit(linker.load_layer_wise, index, [transfers])
                finishing = consumers.submit(linker.finish_layer_wise_loading, index)
                try:
                    self.assertTrue(failure_triggered.wait(5))
                    # The failed request still owns rows that the slow read writes.
                    with self.assertRaises(TimeoutError):
                        finishing.result(timeout=0.1)
                    self.assertFalse(any(kind == "end" for kind, _ in store.events))
                finally:
                    release_slow.set()
                loading.result(timeout=5)
                self.assertFalse(finishing.result(timeout=5))

        self.assertEqual(linker.layer_done_counter.order, [])
        last_get = max(t for kind, t in store.events if kind == "get")
        first_end = min(t for kind, t in store.events if kind == "end")
        self.assertGreater(first_end, last_get)


class TestLoadFence(CustomTestCase):
    def test_locations_resolve_before_the_forward_and_reads_follow_it(self):
        order = []

        class Event:
            def __init__(self, name):
                self.name = name

            def synchronize(self):
                order.append(self.name)

        class Pool(FakePool):
            def prepare_locations(self, host_indices):
                order.append("prepare")
                return super().prepare_locations(host_indices)

        class Store(FakeStore):
            def batch_get_session_start(self, keys):
                order.append("start")
                return super().batch_get_session_start(keys)

            def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
                order.append("get")
                return super().batch_get_into_multi_buffer_ranges(
                    keys, ptrs, sizes, offsets
                )

        linker = make_linker(
            Store(),
            num_layers=2,
            layer_group=1,
            threads=1,
            pools={PoolName.KV: Pool(), PoolName.INDEXER: Pool()},
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        index = linker.layer_done_counter.update_producer()
        linker.load_layer_wise(
            index,
            [[transfer(PoolName.KV, ["k0", "k1"]), transfer(PoolName.INDEXER, ["i0"])]],
            TransferReady(Event("indices"), Event("forward")),
        )
        self.assertTrue(linker.layer_done_counter.finish(index))
        # Locations wait only for the indices; sessions and reads wait for the forward.
        self.assertEqual(order[:3], ["indices", "prepare", "prepare"])
        forward = order.index("forward")
        self.assertEqual(order[forward + 1 :], ["start"] + ["get"] * 4)

    def test_range_building_finishes_before_the_forward_fence(self):
        """Reads are built before the fence; a build failure reads nothing."""
        for fail_layer in (None, 2):
            with self.subTest(fail_layer=fail_layer):
                events = []

                class Event:
                    def __init__(self, name):
                        self.name = name

                    def synchronize(self):
                        events.append(self.name)

                class Pool(FakePool):
                    def get_prepared_layers_range_meta(self, locations, layers):
                        events.append("build")
                        if fail_layer in layers:
                            raise RuntimeError("Injected range build failure")
                        return super().get_prepared_layers_range_meta(locations, layers)

                class Store(FakeStore):
                    def batch_get_session_start(self, keys):
                        events.append("start")
                        return super().batch_get_session_start(keys)

                    def batch_get_session_end(self, keys):
                        events.append("end")
                        super().batch_get_session_end(keys)

                store = Store()
                linker = make_linker(
                    store,
                    num_layers=3,
                    layer_group=1,
                    threads=2,
                    pools={PoolName.KV: Pool()},
                )
                self.addCleanup(linker.load_io_executor.shutdown)
                index = linker.layer_done_counter.update_producer()
                linker.load_layer_wise(
                    index,
                    [[transfer(PoolName.KV, ["k0", "k1"])]],
                    TransferReady(Event("indices"), Event("forward")),
                )
                landed = linker.layer_done_counter.finish(index)
                if fail_layer is None:
                    self.assertTrue(landed)
                    # The fence waits on the indices again, then the forward.
                    self.assertEqual(
                        events,
                        ["indices"]
                        + ["build"] * 3
                        + ["indices", "forward", "start", "end"],
                    )
                    self.assertEqual(len(store.calls), 6)
                else:
                    # Nothing was read or opened, and every layer is failed.
                    self.assertFalse(landed)
                    self.assertEqual(events, ["indices"] + ["build"] * 3)
                    self.assertEqual(store.calls, [])
                    self.assertEqual(linker.layer_done_counter.order, [])


class TestOffloadOrder(CustomTestCase):
    def test_offloads_with_nothing_to_write_ack_after_earlier_offloads(self):
        """An offload with nothing to write on this rank used to ACK before earlier
        queued offloads, so the cross-rank count released nodes still being written."""
        linker = object.__new__(MooncakeDirectLinker)
        linker.offload_queue, linker.offload_results = Queue(), Queue()
        linker.offload_pools = {PoolName.MAMBA}
        linker.page_size, linker.stats = 1, {"offload": 0}
        linker.freeze_gc_once = lambda: None
        linker.record_transfer_ready = lambda: SimpleNamespace(synchronize=lambda: None)
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers, allow_partial: transfers
        )
        linker.storage = MagicMock()
        linker.storage.batch_set_v2.return_value = {PoolName.MAMBA: [False]}
        kv = PoolTransfer(PoolName.KV, keys=["k"])
        mamba = PoolTransfer(PoolName.MAMBA, keys=["k"])
        self.assertTrue(linker.offload([kv, mamba]))
        self.assertTrue(linker.offload([kv]))
        self.assertEqual(linker.offload_results.qsize(), 0)
        linker.offload_queue.put(None)
        linker.offload_thread_func()
        self.assertEqual(
            [linker.pop_completed_offload() for _ in range(2)], [False, True]
        )
        linker.storage.batch_set_v2.assert_called_once_with([mamba], None)


class TestPPLookup(CustomTestCase):
    def test_later_stage_lookup_queries_only_its_own_keys(self):
        linker = object.__new__(MooncakeDirectLinker)
        linker.pp_rank = 1
        linker.pp_stage_suffixes = [{}, {}]
        linker.stats = defaultdict(int)
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers: transfers
        )
        queried = []

        def batch_exists_v2(keys, transfers):
            queried.append(list(keys))
            return SimpleNamespace(restorable_prefix_pages=[1, 2])

        linker.storage = SimpleNamespace(batch_exists_v2=batch_exists_v2)
        kv = transfer(PoolName.KV, ["k0", "k1"])
        self.assertEqual(linker.lookup("rid", [kv]), [1, 2])
        self.assertEqual(queried, [["k0", "k1"]])


class _FakeReplicaDesc:
    def __init__(self, *, memory: bool, status: int = 3, dfs: bool = False):
        self._memory = memory
        self._local_disk = not memory and not dfs
        self.status = status

    def is_memory_replica(self) -> bool:
        return self._memory

    def is_local_disk_replica(self) -> bool:
        return self._local_disk


class TestMooncakeStoreMemoryPrefetch(CustomTestCase):
    COMPLETE = 3
    PROCESSING = 2
    FAILED = 5

    def _make_linker_with_storage(
        self,
        replicas_by_key,
        *,
        exist_options_cls=None,
        with_probe: bool = False,
        missing_keys=(),
    ):
        import torch

        missing = set(missing_keys)
        calls = {"exist": [], "probe": [], "replicas": []}

        class _StoreClient:
            def batch_is_exist(self, keys, *args):
                calls["exist"].append((list(keys), args))
                return [0 if k in missing else 1 for k in keys]

            def batch_get_replica_desc(self, keys):
                calls["replicas"].append(list(keys))
                return {k: replicas_by_key[k] for k in keys if k in replicas_by_key}

        if with_probe:

            class _ProbingStoreClient(_StoreClient):
                def batch_probe_key(self, keys):
                    calls["probe"].append(list(keys))
                    return [0 if k in missing else 1 for k in keys]

            client = _ProbingStoreClient()
        else:
            client = _StoreClient()

        storage = MooncakeStore.__new__(MooncakeStore)
        storage.store = client
        storage.use_probe_key = with_probe
        storage.config_prefix = "model"
        storage.unified_suffixes = None
        storage.mla_suffix = "tp0_cp0_pp0"
        storage.mha_suffix = "tp0_cp0_pp0"
        storage._replica_complete_status = self.COMPLETE
        storage._replica_terminal_statuses = (self.FAILED,)
        if exist_options_cls is not None:
            opts = exist_options_cls()
            opts.prefetch_to_memory = True
            storage._prefetch_exist_options = opts

        kv_pool = DevicePoolEntry(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            components=[[torch.zeros((8, 4), dtype=torch.uint8)]],
            layer_mapping={0: 0},
            page_size=1,
            rows_are_pages=False,
        )
        swa_pool = DevicePoolEntry(
            name=PoolName.SWA,
            indices_from_pool=PoolName.SWA,
            device_pool=None,
            components=[[torch.zeros((8, 4), dtype=torch.uint8)]],
            layer_mapping={0: 0},
            page_size=1,
            rows_are_pages=False,
        )
        pool_group = DevicePoolGroup([kv_pool, swa_pool], num_layers=1, page_size=1)
        storage.mem_pool_host = pool_group
        storage.registered_pools = pool_group.entry_map

        linker = MooncakeDirectLinker.__new__(MooncakeDirectLinker)
        linker.load_mode = "layer_wise"
        linker.pool_group = pool_group
        linker.pools = pool_group.entry_map
        linker.storage = storage
        linker.pending_loads = {}
        linker.pending_prefetches = {}
        linker.broadcast_loads = {}
        linker.stats = {"lookup": 0, "load": 0, "offload": 0}
        return linker, calls

    def test_lookup_prefetch_passes_exist_options_and_prunes_promoted_keys(self):
        """Subsequent readiness polls must query only keys not yet in COMPLETE MEMORY."""

        class _ExistOptions:
            def __init__(self):
                self.prefetch_to_memory = False

        k0 = "model_p0_tp0_cp0_pp0_k"
        k1 = "model_p1_tp0_cp0_pp0_k"
        k2 = "model_p2_tp0_cp0_pp0_k"
        s0 = "model_p0_tpshared_v1_cp0_pp0_swa"
        s1 = "model_p1_tpshared_v1_cp0_pp0_swa"
        s2 = "model_p2_tpshared_v1_cp0_pp0_swa"
        transfers = [
            PoolTransfer(name=PoolName.KV, keys=["p0", "p1", "p2"]),
            PoolTransfer(
                name=PoolName.SWA,
                keys=["p2"],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            ),
        ]
        for with_probe in (False, True):
            with self.subTest(with_probe=with_probe):
                replicas = {
                    k0: [_FakeReplicaDesc(memory=True, status=self.COMPLETE)],
                    k1: [
                        _FakeReplicaDesc(memory=False, status=self.COMPLETE),
                        _FakeReplicaDesc(memory=True, status=self.PROCESSING),
                    ],
                    k2: [_FakeReplicaDesc(memory=False, status=self.COMPLETE)],
                    s1: [_FakeReplicaDesc(memory=True, status=self.COMPLETE)],
                    s2: [_FakeReplicaDesc(memory=False, status=self.COMPLETE)],
                }
                linker, calls = self._make_linker_with_storage(
                    replicas,
                    exist_options_cls=_ExistOptions,
                    with_probe=with_probe,
                    missing_keys={k2, s2},
                )
                linker.storage.pool_suffixes = {PoolName.SWA: "tpshared_v1_cp0_pp0"}
                # Restrict restorable boundary to 2 pages so p2 keys are not tracked,
                # and trailing SWA window of 1 page selects only p1 (s1), not p0.
                restorable = linker.lookup("r1", transfers, prefetch=True)

                self.assertEqual(restorable, [1, 2])
                if with_probe:
                    # #53586: probe SWA without leasing/promoting s0, then promote [s1].
                    self.assertEqual(calls["probe"], [[s0, s1, s2]])
                    self.assertEqual(len(calls["exist"]), 2)
                    self.assertEqual(calls["exist"][0][0], [k0, k1, k2])
                    self.assertEqual(calls["exist"][1][0], [s1])
                    for _, exist_args in calls["exist"]:
                        self.assertEqual(len(exist_args), 1)
                        self.assertTrue(exist_args[0].prefetch_to_memory)
                else:
                    self.assertEqual(len(calls["exist"]), 1)
                    _, exist_args = calls["exist"][0]
                    self.assertEqual(len(exist_args), 1)
                    self.assertTrue(exist_args[0].prefetch_to_memory)
                # Tracked keys at 2-page boundary: KV [k0, k1] + trailing SWA [s1].
                self.assertEqual(linker.pending_prefetches["r1"], [k0, k1, s1])

                # Poll 1: k0 and s1 are COMPLETE MEMORY -> pruned; k1 is PROCESSING -> kept.
                self.assertEqual(linker.prefetch_status("r1"), PrefetchStatus.PENDING)
                self.assertEqual(calls["replicas"][-1], [k0, k1, s1])
                self.assertEqual(linker.pending_prefetches["r1"], [k1])

                # Poll 2: queries ONLY k1; once k1 becomes COMPLETE MEMORY, rid retires.
                replicas[k1] = [_FakeReplicaDesc(memory=True, status=self.COMPLETE)]
                self.assertEqual(linker.prefetch_status("r1"), PrefetchStatus.READY)
                self.assertEqual(calls["replicas"][-1], [k1])
                self.assertNotIn("r1", linker.pending_prefetches)

                # Non-prefetch lookup does not pass ExistOptions or record pending_prefetches.
                linker.lookup("r2", transfers, prefetch=False)
                self.assertEqual(calls["exist"][-1][1], ())
                self.assertNotIn("r2", linker.pending_prefetches)

    def test_disk_hits_are_ready_without_native_prefetch(self):
        """Disk-only hits must admit immediately when native SSD prefetch is inactive."""
        key = "model_p0_tp0_cp0_pp0_k"
        transfers = [
            PoolTransfer(name=PoolName.KV, keys=["p0"]),
            PoolTransfer(name=PoolName.SWA, keys=["p0"]),
        ]

        # Case 1: _prefetch_exist_options disabled by MooncakeStore.__init__ (enable_ssd_prefetch=False).
        linker, calls = self._make_linker_with_storage(
            {key: [_FakeReplicaDesc(memory=False, status=self.COMPLETE)]}
        )
        self.assertEqual(linker.lookup("disk", transfers, prefetch=True), [1])
        self.assertEqual(linker.prefetch_status("disk"), PrefetchStatus.READY)
        self.assertEqual(linker.pending_prefetches, {})
        self.assertEqual(calls["exist"][0][1], ())
        self.assertEqual(calls["replicas"], [])

        # Case 2: runtime TypeError fallback when 1-arg batch_is_exist rejects ExistOptions.
        linker_fb, calls_fb = self._make_linker_with_storage(
            {key: [_FakeReplicaDesc(memory=False, status=self.COMPLETE)]},
            exist_options_cls=SimpleNamespace,
        )
        orig_exist = linker_fb.storage.store.batch_is_exist

        def one_arg_only(keys):
            return orig_exist(keys)

        linker_fb.storage.store.batch_is_exist = one_arg_only
        self.assertEqual(linker_fb.lookup("disk-fb", transfers, prefetch=True), [1])
        self.assertIsNone(linker_fb.storage._prefetch_exist_options)
        self.assertEqual(linker_fb.prefetch_status("disk-fb"), PrefetchStatus.READY)
        self.assertEqual(linker_fb.pending_prefetches, {})
        self.assertEqual(calls_fb["replicas"], [])

    def test_evicted_or_failed_replicas_do_not_block_and_lifecycle_cleans_up(self):
        """Evicted or terminal-failed keys must report READY instead of stalling admission."""
        k0 = "model_p0_tp0_cp0_pp0_k"
        k1 = "model_p1_tp0_cp0_pp0_k"
        replicas = {
            k0: [],
            k1: [_FakeReplicaDesc(memory=False, status=self.FAILED)],
        }
        linker, _ = self._make_linker_with_storage(
            replicas, exist_options_cls=SimpleNamespace
        )
        linker.storage.batch_exists_v2 = (
            lambda keys, expanded, prefetch_to_memory=False: PoolTransferResult(
                2, {PoolName.KV: 2}, [1, 2]
            )
        )
        transfers = [
            PoolTransfer(name=PoolName.KV, keys=["p0", "p1"]),
            PoolTransfer(
                name=PoolName.SWA, keys=["p1"], hit_policy=PoolHitPolicy.TRAILING_PAGES
            ),
        ]
        linker.lookup("missing", transfers, prefetch=True)
        self.assertEqual(linker.prefetch_status("missing"), PrefetchStatus.READY)
        self.assertEqual(linker.pending_prefetches, {})

        # Native SSD prefetch cannot promote a DFS-only hit.
        replicas[k0] = [_FakeReplicaDesc(memory=False, dfs=True)]
        linker.lookup("dfs", transfers, prefetch=True)
        self.assertEqual(linker.prefetch_status("dfs"), PrefetchStatus.READY)
        self.assertEqual(linker.pending_prefetches, {})

        # Active pending key is cleared by load(), cancel_prefetch(), and reset().
        replicas[k0] = [_FakeReplicaDesc(memory=False, status=self.COMPLETE)]
        linker.lookup("load-rid", transfers, prefetch=True)
        self.assertEqual(linker.prefetch_status("load-rid"), PrefetchStatus.PENDING)
        self.assertTrue(
            linker.load(
                "load-rid",
                [PoolTransfer(name=PoolName.KV, keys=["p0"], device_indices=None)],
            )
        )
        self.assertNotIn("load-rid", linker.pending_prefetches)

        linker.lookup("cancel-rid", transfers, prefetch=True)
        linker.cancel_prefetch("cancel-rid")
        self.assertEqual(linker.prefetch_status("cancel-rid"), PrefetchStatus.READY)

        linker.lookup("reprobe", transfers, prefetch=True)
        self.assertEqual(linker.lookup("reprobe", [], prefetch=True), [])
        self.assertEqual(linker.prefetch_status("reprobe"), PrefetchStatus.READY)

        linker.lookup("reset-rid", transfers, prefetch=True)
        linker.lookup_queue, linker.load_queue = Queue(), Queue()
        linker.offload_queue, linker.offload_results = Queue(), Queue()
        linker.layer_done_counter = LayerWiseLoadCounter(1)
        linker.reset()
        self.assertEqual(linker.prefetch_status("reset-rid"), PrefetchStatus.READY)


if __name__ == "__main__":
    unittest.main()
