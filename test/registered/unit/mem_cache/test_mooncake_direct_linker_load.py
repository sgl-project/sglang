"""Unit tests for the Mooncake direct linker's grouped, concurrent layer loads."""

import threading
import time
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError, wait
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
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


OBJECT_NOT_FOUND = -704


class FakeStore:
    def __init__(self, delay=None, fail_key=None, missing_key=None):
        self.delay = delay or (lambda keys: 0)
        self.fail_key = fail_key
        self.missing_key = missing_key
        self.lock = threading.Lock()
        self.ranges = []
        self.calls = []
        self.call_widths = []
        self.events = []
        self.sessions = set()

    def batch_get_session_start(self, keys):
        with self.lock:
            codes = []
            for key in keys:
                if key == self.missing_key:
                    codes.append(OBJECT_NOT_FOUND)
                else:
                    self.sessions.add(key)
                    codes.append(0)
            return codes

    def batch_get_session_end(self, keys):
        with self.lock:
            self.sessions.difference_update(keys)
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
        return [
            0 if key == self.fail_key else sum(item) for key, item in zip(keys, sizes)
        ]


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


def make_linker(
    store, *, num_layers, layer_group, threads, pools, fast_first: bool = False
):
    linker = object.__new__(MooncakeDirectLinker)
    linker.num_layers = num_layers
    linker.load_layer_group = layer_group
    linker.fast_first_layer = fast_first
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
        self.assertEqual(
            [
                len(g)
                for g in _layer_groups(
                    num_layers=10,
                    layer_group=4,
                    fast_first=True,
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

        def submit_or_fail(fn, name, keys, *args, **kwargs):
            if failure == "submit" and keys == ["bad"]:
                fail()
            return submit(fn, name, keys, *args, **kwargs)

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

    def test_fast_first_layer_publishes_layer_zero_ahead_of_bulk_groups(self):
        """With fast_first enabled, layer 0 is read in its own group before steady-state widths."""
        store = FakeStore()
        linker = make_linker(
            store,
            num_layers=6,
            layer_group=3,
            threads=1,
            pools={PoolName.KV: FakePool()},
            fast_first=True,
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        index = load(linker, [[transfer(PoolName.KV, ["k0", "k1"])]])
        self.assertTrue(linker.layer_done_counter.finish(index))
        self.assertEqual(store.call_widths, [1, 3, 2])
        self.assertEqual(linker.layer_done_counter.order, [0, 1, 2, 3, 4, 5])

    def test_per_request_failures_isolate_missing_and_short_keys(self):
        """A missing session key or short read fails only its owner while peers complete."""
        for mode in ("session_start", "short_read"):
            with self.subTest(mode=mode):
                store = FakeStore(
                    missing_key="k2" if mode == "session_start" else None,
                    fail_key="k2" if mode == "short_read" else None,
                )
                linker = make_linker(
                    store,
                    num_layers=3,
                    layer_group=2,
                    threads=2,
                    pools={PoolName.KV: FakePool()},
                    fast_first=True,
                )
                self.addCleanup(linker.load_io_executor.shutdown)
                requests = {
                    "req_ok": [transfer(PoolName.KV, ["k0", "k1"])],
                    "req_bad": [transfer(PoolName.KV, ["k2"])],
                }
                counter = linker.layer_done_counter
                index = counter.update_producer()
                with self.assertLogs(
                    "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker",
                    level="ERROR",
                ) as logs:
                    linker.load_layer_wise(
                        index, list(requests.values()), rids=list(requests)
                    )
                self.assertTrue(counter.finish(index))
                self.assertEqual(linker.take_failed_load_rids(index), {"req_bad"})
                self.assertEqual(counter.order, [0, 1, 2])
                self.assertEqual(store.sessions, set())
                self.assertTrue(any("req_bad" in msg for msg in logs.output))
                if mode == "session_start":
                    # Dropped before range gets so healthy requests never retry -600.
                    self.assertFalse(any("k2" in call for call in store.calls))

    def test_renewed_lease_succeeds_alongside_unrenewable_missing_key(self):
        """An unrenewable key in a lapsed batch keeps its error while peers renew and land."""

        class MixedLeaseStore:
            def __init__(self):
                self.get_calls = []
                self.renew_calls = []

            def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
                self.get_calls.append(list(keys))
                if len(self.get_calls) == 1:
                    return [-707, -707, OBJECT_NOT_FOUND, 4]
                return [4] * len(keys)

            def batch_get_session_start(self, keys):
                self.renew_calls.append(list(keys))
                return [OBJECT_NOT_FOUND if key == "gone" else 0 for key in keys]

        store = MixedLeaseStore()
        linker = make_linker(
            store,
            num_layers=1,
            layer_group=1,
            threads=1,
            pools={PoolName.KV: FakePool()},
        )
        self.addCleanup(linker.load_io_executor.shutdown)
        result = linker._get_layer_ranges(
            ["gone", "lapsed", "missing", "fresh"],
            [[0]] * 4,
            [[4]] * 4,
            [[0]] * 4,
        )
        self.assertEqual(result, [OBJECT_NOT_FOUND, 4, OBJECT_NOT_FOUND, 4])
        self.assertEqual(store.renew_calls, [["gone", "lapsed"]])
        self.assertEqual(store.get_calls[1], ["lapsed"])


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
