"""Unit tests for the Mooncake direct linker's grouped, concurrent layer loads."""

import threading
import time
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError, wait
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolGroup
from sglang.srt.mem_cache.storage.mooncake_store.lease_refresh import LeaseRefresher
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
    _layer_groups,
    _parse_layer_group,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    TransferReady,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")

SLICE = 10


class FakePool:
    packed = True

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
        self.call_widths = []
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
            if sizes:
                self.call_widths.append(len(sizes[0]))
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


class TestLeaseRefresh(CustomTestCase):
    def test_shared_prefix_expiry_and_reset(self):
        renewed = []
        worker = LeaseRefresher(120, renewed.append)
        self.addCleanup(worker.close)
        with patch("time.monotonic", side_effect=[10, 11, 130, 131]):
            worker.submit(["a", "b"])
            worker.submit(["a", "c"])
            worker.submit(["a", "c"])
            worker._queue.join()
            worker.reset()
            worker.submit(["c"])
            worker._queue.join()
        self.assertEqual(renewed, [["a", "b"], ["c"], ["a"], ["c"]])

    def test_reset_discards_backlog_and_waits_for_active_renewal(self):
        started, release, joining = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        renewed = []

        def renew(pages):
            if pages == ["active"]:
                started.set()
                release.wait(10)
            renewed.append(pages)

        worker = LeaseRefresher(120, renew)
        self.addCleanup(worker.close)
        self.addCleanup(release.set)
        worker.submit(["active"])
        self.assertTrue(started.wait(3))
        worker.submit(["pending"])
        join = worker._queue.join

        def wait_for_active():
            joining.set()
            join()

        with ThreadPoolExecutor(max_workers=1) as pool:
            with patch.object(worker._queue, "join", wait_for_active):
                reset = pool.submit(worker.reset)
                try:
                    self.assertTrue(joining.wait(3))
                    self.assertTrue(worker._queue.empty())
                    self.assertFalse(reset.done())
                finally:
                    release.set()
                reset.result(timeout=3)

        self.assertEqual(renewed, [["active"]])
        self.assertEqual(worker.dropped_pages, 1)
        worker.submit(["active", "pending"])
        worker._queue.join()
        self.assertEqual(renewed, [["active"], ["active", "pending"]])

    def test_full_queue_drops_work_without_starting_its_cooldown(self):
        blocked, release = threading.Event(), threading.Event()
        result = []

        def renew(pages):
            if pages == ["first"]:
                blocked.set()
                release.wait(10)
            result.extend(pages)

        worker = LeaseRefresher(120, renew)
        self.addCleanup(worker.close)
        self.addCleanup(release.set)
        worker.submit(["first"])
        self.assertTrue(blocked.wait(3))
        for i in range(worker._queue.maxsize):
            worker.submit([str(i)])
        worker.submit(["dropped", "first"])
        self.assertEqual(worker.dropped_pages, 1)
        release.set()
        worker._queue.join()
        self.assertNotIn("dropped", result)
        worker.submit(["dropped"])
        worker._queue.join()
        self.assertEqual(result[-1], "dropped")

    def test_store_error_does_not_stop_renewal(self):
        result = []

        def renew(pages):
            if pages == ["lost"]:
                raise OSError("unavailable")
            result.extend(pages)

        worker = LeaseRefresher(120, renew)
        self.addCleanup(worker.close)
        with self.assertLogs(level="WARNING"):
            worker.submit(["lost"])
            worker.submit(["alive"])
            worker._queue.join()
        self.assertEqual(result, ["alive"])

    def test_hybrid_components_renew_full_and_trailing_tagged_keys(self):
        linker = make_linker(
            FakeStore(), num_layers=1, layer_group=1, threads=1, pools={}
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        sources = {
            PoolName.KV: PoolName.KV,
            PoolName.SWA: PoolName.SWA,
            PoolName.DEEPSEEK_V4_C4_STATE: PoolName.SWA,
            PoolName.MAMBA: PoolName.MAMBA,
        }
        linker.offload_pools = {
            PoolName.KV,
            PoolName.SWA,
            PoolName.DEEPSEEK_V4_C4_STATE,
        }

        linker.pool_group = DevicePoolGroup(
            [
                SimpleNamespace(name=name, indices_from_pool=source, placement=None)
                for name, source in sources.items()
            ],
            num_layers=1,
            page_size=2,
        )
        batches = []
        linker.stats = defaultdict(int)

        def check_keys(keys):
            batches.append(list(keys))
            return [1] * len(keys) if len(batches) == 1 else [0, -1]

        linker.storage = SimpleNamespace(
            _get_hybrid_page_component_keys=lambda hashes, child: (
                [f"{child.name}:{h}" for h in hashes],
                1,
            ),
            _tag_keys=lambda keys: ["ns/" + k for k in keys],
            _batch_exist=check_keys,
        )
        linker._leases = LeaseRefresher(120, linker._renew_pages)
        self.addCleanup(linker._leases.close)

        with patch("time.monotonic", side_effect=[10, 11]):
            linker.refresh_leases(
                [
                    PoolTransfer(name=PoolName.KV, keys=["a", "b", "c"]),
                    PoolTransfer(
                        name=PoolName.SWA,
                        keys=["b", "c"],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    ),
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        keys=["c"],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    ),
                ]
            )
            linker._leases._queue.join()
            # Shorter prefix hit: KV a/b and SWA b are on cooldown, but SWA a
            # was not in the first prefix's trailing window and must renew.
            linker.refresh_leases(
                [
                    PoolTransfer(name=PoolName.KV, keys=["a", "b"]),
                    PoolTransfer(
                        name=PoolName.SWA,
                        keys=["a", "b"],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    ),
                ]
            )
            linker._leases._queue.join()

        self.assertEqual(linker.stats["lease_calls"], 2)
        self.assertEqual(linker.stats["renewed_keys"], 7)
        self.assertEqual(linker.stats["missing_keys"], 1)
        self.assertEqual(linker.stats["failed_keys"], 1)
        with patch.object(linker.storage, "_batch_exist", side_effect=OSError):
            with self.assertRaises(OSError):
                linker._renew_pages([(PoolName.KV, "d")])
        self.assertEqual(linker.stats["lease_calls"], 3)
        self.assertEqual(linker.stats["failed_keys"], 2)
        self.assertEqual(
            batches,
            [
                [
                    "ns/kv:a",
                    "ns/kv:b",
                    "ns/kv:c",
                    "ns/swa:b",
                    "ns/swa:c",
                    f"ns/{PoolName.DEEPSEEK_V4_C4_STATE.value}:b",
                    f"ns/{PoolName.DEEPSEEK_V4_C4_STATE.value}:c",
                ],
                [
                    "ns/swa:a",
                    f"ns/{PoolName.DEEPSEEK_V4_C4_STATE.value}:a",
                ],
            ],
        )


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

    def test_staged_groups_repeat_and_publish_in_order(self):
        store = FakeStore()
        linker = make_linker(
            store,
            num_layers=11,
            layer_group=_parse_layer_group([2, 4]),
            threads=1,
            pools={PoolName.KV: FakePool()},
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        keys = ["k0", "k1", "k2"]
        index = load(linker, [[transfer(PoolName.KV, keys)]])
        self.assertTrue(linker.layer_done_counter.finish(index))
        self.assertEqual(store.call_widths, [2, 4, 4, 1])
        self.assertEqual(linker.layer_done_counter.order, list(range(11)))
        expected = [
            (key, (row, layer), layer * SLICE)
            for row, key in enumerate(keys)
            for layer in range(11)
        ]
        self.assertCountEqual(store.ranges, expected)

    def test_layer_group_config(self):
        self.assertEqual(_parse_layer_group("8"), 8)
        self.assertEqual(_parse_layer_group(0), 1)
        self.assertEqual(
            [
                len(g)
                for g in _layer_groups(
                    num_layers=10,
                    layer_group=_parse_layer_group([1, 4]),
                )
            ],
            [1, 4, 4, 1],
        )
        for widths in ([], [0], [1, -1], [1.5], [True], ["8"]):
            with self.subTest(widths=widths):
                with self.assertRaisesRegex(ValueError, "linker_load_layer_group"):
                    _parse_layer_group(widths)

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


if __name__ == "__main__":
    unittest.main()
