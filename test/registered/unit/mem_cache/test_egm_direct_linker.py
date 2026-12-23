"""EGM store LRU order and the linker's write-store plan, on fake stores (no GPU)."""

import hashlib
import json
import threading
import time
import unittest
from collections import Counter, OrderedDict
from concurrent.futures import Future
from queue import Queue
from types import SimpleNamespace
from unittest import mock
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.storage.egm_store import linker as egm_linker
from sglang.srt.mem_cache.storage.egm_store.linker import (
    EGMDirectLinker,
    _CachedLease,
    _UncertainCopy,
)
from sglang.srt.mem_cache.storage.egm_store.service import (
    MAX_TTL_MS,
    _default_device_for_numa,
)
from sglang.srt.mem_cache.storage.supernode.kv_peer_read import (
    PeerRegionDescriptor,
    ReadState,
)
from sglang.srt.mem_cache.storage.supernode.linker import SupernodeLinker
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UncertainCopyError,
    UnifiedCacheLinkerWrapper,
    _ExternalCachePrefetch,
    _PendingEvictionOffload,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeClient:
    def __init__(self, store_id, fail=False, epoch="e0"):
        self.store_id, self.fail = store_id, fail
        self.epoch = epoch
        self.evicting = False
        self.acquired = []
        self.released = []

    def acquire(self, keys, ttl_ms=None):
        self.acquired.append(list(keys))
        return (
            None
            if self.fail
            else (f"token-{self.store_id}-{len(self.acquired)}", [0] * len(keys), 1e9)
        )

    def release(self, token):
        self.released.append(token)


class _FakeStores:
    def __init__(self, clients):
        self.clients = {c.store_id: c for c in clients}

    def ids(self):
        return list(self.clients)

    def get(self, store_id):
        return self.clients[store_id]

    def hold(self, store_id):
        return self.clients.get(store_id)

    def unhold(self, client):
        pass

    def close_all(self):
        pass


def _real_mha_pool(
    *,
    total_kv_heads=4,
    head_num=1,
    page_size=1,
    kv_cache_layout="nhd",
    layer_num=1,
    head_dim=64,
):
    return MHATokenToKVPool(
        size=16,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=head_num,
        head_dim=head_dim,
        layer_num=layer_num,
        device="cpu",
        enable_memory_saver=False,
        kv_cache_layout=kv_cache_layout,
        enable_alt_stream=False,
        total_num_kv_heads=total_kv_heads,
    )


def _construct_linker(
    write_ids,
    total_kv_heads=None,
    rank_replicated=False,
    offload_rank=0,
    load_mode=None,
    kvcache=None,
    extra_overrides=None,
):
    buf = SimpleNamespace(
        nbytes=256,
        dtype=torch.uint8,
        shape=(2, 128),
        device=SimpleNamespace(index=0),
    )
    if kvcache is None:
        if total_kv_heads is not None:
            kvcache = _real_mha_pool(total_kv_heads=total_kv_heads)
        else:
            kvcache = SimpleNamespace(total_num_kv_heads=None)
    entry = SimpleNamespace(
        name=PoolName.KV,
        indices_from_pool=PoolName.KV,
        device_pool=kvcache,
        placement=None,
        packed=True,
        components=[0],
        buffer_meta=[[(0, 128, 128)]],
        kv_buffer=[buf],
        layer_mapping={0: 0},
    )
    pool_group = SimpleNamespace(
        entry_map={PoolName.KV: entry},
        entries=[entry],
        num_layers=1,
        rank_replicated=rank_replicated,
    )
    params = SimpleNamespace(
        page_size=1,
        pp_size=1,
        attn_cp_size=1,
        attn_tp_cache_group=None,
        tp_cache_group=None,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: kvcache),
    )
    extra_config = {
        "stores": list(write_ids),
        "write_stores": list(range(len(write_ids))),
        "namespace": "test-ns",
        "offload_rank": offload_rank,
    }
    if extra_overrides:
        extra_config.update(extra_overrides)

    def noop_thread(*args, **kwargs):
        return SimpleNamespace(
            start=lambda: None,
            join=lambda timeout=None: None,
            is_alive=lambda: False,
        )

    def noop_pool(*args, **kwargs):
        return SimpleNamespace(
            map=lambda fn, *iters: list(map(fn, *iters)),
            submit=lambda fn, *a, **kw: SimpleNamespace(
                result=lambda timeout=None: None
            ),
            shutdown=lambda wait=True, cancel_futures=False: None,
        )

    with (
        patch.object(
            egm_linker, "resolve_hybrid_device_pool_group", return_value=pool_group
        ),
        patch.object(
            egm_linker,
            "KvPeerReader",
            return_value=SimpleNamespace(close=lambda: None),
        ),
        patch.object(
            EGMDirectLinker,
            "_connect",
            side_effect=lambda addr: SimpleNamespace(
                store_id=addr,
                epoch="e0",
                evicting=False,
                host="localhost",
                numa=0,
                region=None,
                close=lambda: None,
            ),
        ),
        patch.object(EGMDirectLinker, "_init_prefetch_fanout", return_value=None),
        patch.object(egm_linker.threading, "Thread", side_effect=noop_thread),
        patch.object(egm_linker, "ThreadPoolExecutor", side_effect=noop_pool),
    ):
        return EGMDirectLinker(
            SimpleNamespace(),
            params,
            components=set(),
            extra_config=extra_config,
            load_mode=load_mode,
        )


def _linker(write_ids, clients=(), master=None):
    linker = _construct_linker(write_ids)
    linker.device = -1
    linker.master = master
    linker.no_spill = False
    linker._evict_turn = 0
    linker.lease_ttl_ms = None
    linker.stores = _FakeStores(clients)
    linker._offload_io_lock = threading.Lock()
    linker.audits = []
    linker._audit = lambda op, **fields: linker.audits.append((op, fields))
    return linker


class TestWritePlan(CustomTestCase):
    def test_one_write_store_keeps_the_single_store_plan(self):
        self.assertEqual(_linker(["a"])._write_plan(), [("a", True)])
        with_master = _linker(["a"], master=object())
        self.assertEqual(
            with_master._write_plan(), [("a", False), (None, False), ("a", True)]
        )

    def test_write_stores_fill_first_then_take_turns_evicting(self):
        linker = _linker(["a", "b"], master=object())
        fill = [("a", False), ("b", False), (None, False)]
        self.assertEqual(linker._write_plan(), fill + [("a", True), ("b", True)])
        self.assertEqual(linker._write_plan(), fill + [("b", True), ("a", True)])

    def test_a_page_held_by_a_write_store_is_only_written_there(self):
        linker = _linker(["a", "b"], master=object())
        written = []

        def write_step(store_id, keys, rows, pending, evict):
            idx = np.flatnonzero(pending)
            written.append((store_id, evict, [keys[i] for i in idx]))
            # Every store takes all it is offered.
            left = np.zeros_like(pending)
            return left, dict(store=store_id, evict=evict, new=0, dedup=0, full=0)

        linker._keys = lambda keys: list(keys)
        linker._entry_rows = lambda by_name: np.zeros((1, 4), dtype=np.uint64)
        linker._holders = lambda keys: [None, "b", "remote", None]
        linker._place = lambda pages: None
        linker._write_step = write_step
        by_name = {"kv": SimpleNamespace(keys=["p0", "p1", "p2", "p3"])}
        ready = SimpleNamespace(synchronize=lambda: None)
        self.assertTrue(linker._offload_one(by_name, ready, 0.0))
        # p1 stays on b (its holder), p2 is held elsewhere and skipped.
        self.assertEqual(written, [("a", False, ["p0", "p3"]), ("b", False, ["p1"])])


class TestLookupLease(CustomTestCase):
    def test_a_failed_store_lease_ends_the_hit_at_its_first_page(self):
        a, b = _FakeClient("a"), _FakeClient("b", fail=True)
        linker = _linker(["a"], clients=[a, b])
        keys = ["p0", "p1", "p2", "p3"]
        holders = ["a", "a", "b", "a"]
        self.assertEqual(linker._lease_prefix("r", keys, holders), ["a", "a"])
        self.assertEqual(a.acquired, [["p0", "p1", "p3"]])
        self.assertEqual(b.acquired, [["p2"]])


class _Ready:
    def __init__(self, calls):
        self.calls = calls

    def synchronize_indices(self):
        self.calls.append("indices")

    def synchronize(self):
        self.calls.append("forward")


class _RenewClient:
    store_id = "a"
    epoch = "e0"
    evicting = False

    def __init__(self, calls, lapsed=False, clock=None):
        self.calls, self.lapsed, self._clock = calls, lapsed, clock

    def renew(self, token, ttl_ms=None):
        self.calls.append("renew")
        now = self._clock[0] if self._clock is not None else time.monotonic()
        return None if self.lapsed else now + 10.0


def _load_linker(
    calls, *, overlap, num_layers=2, lease_s=10.0, layer_s=0.0, client=None, clock=None
):
    linker = _linker(["a"])
    linker.overlap_load_prep = overlap
    linker.lease_renewals = 4
    linker.lease_ttl_ms = None
    linker.num_layers = num_layers
    linker._routes = {}
    linker._keys = lambda keys: list(keys)
    linker._entry_rows = lambda t: np.zeros((1, len(t[PoolName.KV].keys)), np.uint64)
    linker._take_fault = lambda name: None
    linker.layout = SimpleNamespace(local_pages=lambda rows: rows)
    client = client or _RenewClient(calls, clock=clock)

    def acquire_all(keys):
        calls.append("pin")
        now = clock[0] if clock is not None else time.monotonic()
        return [
            (
                client,
                np.arange(len(keys)),
                "t",
                [0] * len(keys),
                now + lease_s,
            )
        ]

    def read_plan(groups, local):
        calls.append("plan")
        return ["g"], list(range(num_layers))

    def wait_group(batch, index):
        if clock is not None:
            clock[0] += layer_s
        elif layer_s:
            time.sleep(layer_s)
        return SimpleNamespace(groups_done=index + 1, state=None, error=None)

    linker._acquire_all = acquire_all
    linker._read_plan = read_plan
    linker.reader = SimpleNamespace(
        read=lambda groups: calls.append("copy") or "batch", wait_group=wait_group
    )
    linker.layer_done_counter = SimpleNamespace(
        complete=lambda index, layer: None, uncertain_error=None
    )
    linker._finish_batch = lambda batch: None
    linker._release_quietly = lambda client, token: calls.append("release")
    linker.stores = SimpleNamespace(unhold=lambda client: None)
    pending = {"r": {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}}
    return linker, pending


class TestLoadBatch(CustomTestCase):
    def test_overlap_builds_the_load_before_waiting_for_the_forward(self):
        for overlap, order in (
            (True, ["indices", "pin", "plan", "forward", "copy", "release"]),
            (False, ["forward", "pin", "plan", "copy", "release"]),
        ):
            calls = []
            linker, pending = _load_linker(calls, overlap=overlap)
            linker._load_batch(0, pending, _Ready(calls), time.perf_counter())
            self.assertEqual(calls, order, overlap)
            load = next(f for op, f in linker.audits if op == "load")
            self.assertEqual(load["renewals"], 0)

    def test_a_long_load_renews_its_pins_between_layers(self):
        calls = []
        clock = [100.0]
        linker, pending = _load_linker(
            calls, overlap=True, num_layers=3, lease_s=0.4, layer_s=0.12, clock=clock
        )
        with patch.object(egm_linker.time, "monotonic", side_effect=lambda: clock[0]):
            linker._load_batch(0, pending, _Ready(calls), time.perf_counter())
        self.assertIn("renew", calls)
        load = next(f for op, f in linker.audits if op == "load")
        self.assertGreaterEqual(load["renewals"], 1)

    def test_a_lapsed_renewal_fails_the_load_and_still_releases(self):
        calls = []
        clock = [100.0]
        client = _RenewClient(calls, lapsed=True, clock=clock)
        linker, pending = _load_linker(
            calls,
            overlap=True,
            num_layers=3,
            lease_s=0.4,
            layer_s=0.12,
            client=client,
            clock=clock,
        )
        with patch.object(egm_linker.time, "monotonic", side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(RuntimeError, "lapsed before it was renewed"):
                linker._load_batch(0, pending, _Ready(calls), time.perf_counter())
        self.assertEqual(calls[-1], "release")


class TestFreezeGc(CustomTestCase):
    def test_freezes_once_and_only_when_enabled(self):
        frozen = []
        original = egm_linker.freeze_gc
        egm_linker.freeze_gc = frozen.append
        try:
            for enabled, expected in ((True, 1), (False, 0)):
                frozen.clear()
                linker = _linker(["a"])
                linker.freeze_gc, linker.gc_frozen = enabled, False
                linker.freeze_gc_once()
                linker.freeze_gc_once()
                self.assertEqual(len(frozen), expected, enabled)
        finally:
            egm_linker.freeze_gc = original


class _TouchClient:
    def __init__(self, store_id, epoch="e0"):
        self.store_id, self.touched = store_id, []
        self.epoch = epoch
        self.evicting = False

    def touch(self, keys):
        self.touched.append(list(keys))
        return len(keys)


class TestPrefixTouch(CustomTestCase):
    def test_a_touch_runs_after_the_queued_offload_and_reports_no_result(self):
        # The cache matches offload results to its pending offloads one by one, so a
        # touch on the same queue must not add a result; it must land after the commit.
        calls = []
        linker = _linker(["a"])
        linker.prefix = "ns:"
        linker.stats = Counter()
        linker.offload_queue, linker.offload_results = Queue(), Queue()
        linker._offload_one = lambda *task: calls.append("offload") or True
        linker._touch_stored = lambda keys: calls.append(("touch", keys))
        linker.offload_queue.put(("by_name", "ready", 0.0))
        linker.touch_prefix(["h0", "h1"])
        linker.offload_queue.put(None)
        linker._offload_loop()
        self.assertEqual(calls, ["offload", ("touch", ["ns:h0", "ns:h1"])])
        self.assertEqual(linker.offload_results.qsize(), 1)

    def test_one_touch_per_store_keeps_the_prefix_head_first(self):
        a, b = _TouchClient("a"), _TouchClient("b")
        linker = _linker(["a"], clients=[a, b])
        linker.stats = Counter()
        linker.touch_gate = "always"
        linker._routes = OrderedDict(k1="b")
        linker._offloaded = OrderedDict(k0="a", k2="a")
        linker._touch_stored(["k0", "k1", "k2", "unknown"])
        self.assertEqual(a.touched, [["k0", "k2"]])
        self.assertEqual(b.touched, [["k1"]])

    def test_touch_gate_evict_skips_non_evicting_stores_and_parallelizes(self):
        from concurrent.futures import ThreadPoolExecutor

        a, b, c = _TouchClient("a"), _TouchClient("b"), _TouchClient("c")
        a.evicting = False
        b.evicting = True
        c.evicting = False
        linker = _linker(["a"], clients=[a, b, c])
        linker.stats = Counter()
        linker.touch_gate = "evict"
        linker.parallel_touch = True
        linker._fanout_pool = ThreadPoolExecutor(max_workers=4)
        linker._store_evicting = {"c": True}
        linker._store_usage = {}
        linker._routes = OrderedDict(k1="b", k2="c")
        linker._offloaded = OrderedDict(k0="a")
        try:
            linker._touch_stored(["k0", "k1", "k2"])
        finally:
            linker._fanout_pool.shutdown(wait=True)
        self.assertEqual(a.touched, [])
        self.assertEqual(b.touched, [["k1"]])
        self.assertEqual(c.touched, [["k2"]])
        audit = next(f for op, f in linker.audits if op == "touch")
        self.assertEqual(audit["stores"], 2)
        self.assertEqual(audit["skipped_stores"], 1)

    def test_touch_gate_usage_threshold(self):
        a, b = _TouchClient("a"), _TouchClient("b")
        linker = _linker(["a"], clients=[a, b])
        linker.stats = Counter()
        linker.touch_gate = 0.85
        linker._store_evicting = {}
        linker._store_usage = {"a": 0.50, "b": 0.90}
        linker._routes = OrderedDict(k1="b")
        linker._offloaded = OrderedDict(k0="a")
        linker._touch_stored(["k0", "k1"])
        self.assertEqual(a.touched, [])
        self.assertEqual(b.touched, [["k1"]])


class _TrackingClient:
    def __init__(self, store_id, fail=False, delay_s=0.0, offset_base=100, epoch="e0"):
        self.store_id, self.fail, self.delay_s = store_id, fail, delay_s
        self.epoch = epoch
        self.evicting = False
        self.offset_base = offset_base
        self.acquired = []
        self.released = []
        self._seq = 0

    def acquire(self, keys, ttl_ms=None):
        if self.delay_s:
            time.sleep(self.delay_s)
        self.acquired.append(list(keys))
        if self.fail:
            return None
        self._seq += 1
        token = f"{self.store_id}-{self._seq}"
        offsets = [self.offset_base + i * 64 for i in range(len(keys))]
        ttl = 10.0 if ttl_ms is None else ttl_ms / 1e3
        return token, offsets, time.monotonic() + ttl

    def release(self, token):
        self.released.append(token)


class TestParallelAcquireAndLeaseReuse(CustomTestCase):
    def test_parallel_acquire_all_releases_siblings_on_failure(self):
        from concurrent.futures import ThreadPoolExecutor

        a = _TrackingClient("a")
        b = _TrackingClient("b", fail=True)
        c = _TrackingClient("c")
        linker = _linker(["a"], clients=[a, b, c])
        linker.parallel_acquire = True
        linker._fanout_pool = ThreadPoolExecutor(max_workers=4)
        linker._routes = {"k0": "a", "k1": "b", "k2": "c"}
        try:
            with self.assertRaisesRegex(RuntimeError, "evicted before load"):
                linker._acquire_all(["k0", "k1", "k2"])
        finally:
            linker._fanout_pool.shutdown(wait=True)
        self.assertEqual(a.released, ["a-1"])
        self.assertEqual(c.released, ["c-1"])

    def test_reuse_lookup_lease_skips_second_acquire_and_releases_after_load(self):
        import threading

        a = _TrackingClient("a", offset_base=1024)
        b = _TrackingClient("b", offset_base=2048)
        calls = []
        linker, _ = _load_linker(calls, overlap=False)
        linker.stores = _FakeStores([a, b])
        linker.reuse_lookup_lease = True
        linker._lookup_leases_lock = threading.Lock()
        linker._lookup_leases = {}
        linker._release_quietly = lambda client, token: (
            client.release(token)
            if isinstance(client, _TrackingClient)
            else calls.append("release")
        )
        linker._routes = {"p0": "a", "p1": "b"}

        got = linker._lease_prefix("r1", ["p0", "p1"], ["a", "b"])
        self.assertEqual(got, ["a", "b"])
        self.assertEqual(len(a.acquired), 1)
        self.assertEqual(len(b.acquired), 1)

        pending = {"r1": {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}}
        linker._load_batch(0, pending, _Ready(calls), time.perf_counter())
        # _acquire_all ("pin") was skipped, and both lookup leases were released on finish.
        self.assertNotIn("pin", calls)
        self.assertEqual(a.released, ["a-1"])
        self.assertEqual(b.released, ["b-1"])
        load = next(f for op, f in linker.audits if op == "load")
        self.assertTrue(load["reused_lease"])

    def test_reuse_lookup_lease_falls_back_when_expired_and_cancel_releases(self):
        import threading

        a = _TrackingClient("a")
        calls = []
        linker, _ = _load_linker(calls, overlap=False)
        linker.stores = _FakeStores([a])
        linker.reuse_lookup_lease = True
        linker.lease_ttl_ms = 500  # < 1.0s safety margin -> forces fallback
        linker._lookup_leases_lock = threading.Lock()
        linker._lookup_leases = {}
        linker._release_quietly = lambda client, token: (
            client.release(token)
            if isinstance(client, _TrackingClient)
            else calls.append("release")
        )
        linker.pending_loads = {"r2": "dummy"}

        linker._lease_prefix("r1", ["p0"], ["a"])
        pending = {"r1": {PoolName.KV: SimpleNamespace(keys=["p0"])}}
        linker._load_batch(0, pending, _Ready(calls), time.perf_counter())
        self.assertIn("pin", calls)
        self.assertEqual(a.released, ["a-1"])
        load = next(f for op, f in linker.audits if op == "load")
        self.assertFalse(load["reused_lease"])

        linker.lease_ttl_ms = 10000
        linker._lease_prefix("r2", ["p0"], ["a"])
        self.assertTrue(linker.cancel_queued_load("r2"))
        self.assertEqual(a.released, ["a-1", "a-2"])


def _coverage_linker(clients=(), master=None, write_ids=("a",)):
    linker = _linker(list(write_ids), clients=clients, master=master)
    linker.stats = Counter()
    linker.prefix = ""
    linker.host = "h0"
    linker.numa = 0
    linker.pin_on_lookup_coverage = False
    linker._routes = OrderedDict()
    linker._offloaded = OrderedDict()
    linker._fanout_pool = SimpleNamespace(
        map=lambda fn, items: [fn(item) for item in items]
    )
    return linker


def _kv_transfer(keys):
    return [SimpleNamespace(name=PoolName.KV, keys=list(keys))]


class TestLookupCoverage(CustomTestCase):
    def test_non_contiguous_hits_have_no_lease_side_effects(self):
        a = _TrackingClient("a")
        b = _TrackingClient("b")

        class _Master:
            def rpc(self, op, **kw):
                assert op == "lookup"
                assert kw["prefix"] is False
                # Page 1 missing; pages 0, 2, 3 spread over both stores.
                return {"stores": ["a", "b"], "pages": [0, -1, 1, 0]}

        linker = _coverage_linker(clients=[a, b], master=_Master())
        got = linker.lookup_coverage(
            _kv_transfer(["p0", "p1", "p2", "p3"]), ["p0", "p1", "p2", "p3"], rid="r"
        )
        self.assertEqual(got.available_pages, [1, 3, 4])
        self.assertEqual(got.valid_end_pages, [1, 3, 4])
        # Strictly no acquire/lease side effects, and lookup leases untouched.
        self.assertEqual(a.acquired, [])
        self.assertEqual(b.acquired, [])
        self.assertEqual(linker._lookup_leases, {})
        # Hits are remembered as routes for the later load-time acquire.
        self.assertEqual(linker._route_for("p0"), "a")
        self.assertEqual(linker._route_for("p2"), "b")
        self.assertIsNone(linker._route_for("p1"))
        audit = next(f for op, f in linker.audits if op == "lookup_coverage")
        self.assertEqual(audit["hits"], 3)

    def test_master_unknown_store_ids_are_filtered_out(self):
        class _Master:
            def rpc(self, op, **kw):
                # Store "ghost" is in the master's directory but not connected.
                return {"stores": ["a", "ghost"], "pages": [0, 1, 1, 0]}

        linker = _coverage_linker(clients=[_TrackingClient("a")], master=_Master())
        got = linker.lookup_coverage(
            _kv_transfer(["p0", "p1", "p2", "p3"]), ["p0", "p1", "p2", "p3"]
        )
        self.assertEqual(got.available_pages, [1, 4])

    def test_master_failure_falls_back_to_fanout(self):
        class _Broken:
            def rpc(self, op, **kw):
                raise ConnectionError("master down")

        a, b = _TrackingClient("a"), _TrackingClient("b")
        a.exists_many = lambda keys: [True, False, False, True]
        b.exists_many = lambda keys: [False, False, True, False]
        linker = _coverage_linker(
            clients=[a, b], master=_Broken(), write_ids=("a", "b")
        )
        got = linker.lookup_coverage(
            _kv_transfer(["p0", "p1", "p2", "p3"]), ["p0", "p1", "p2", "p3"]
        )
        self.assertEqual(got.available_pages, [1, 3, 4])
        self.assertEqual(linker._route_for("p2"), "b")
        self.assertTrue(any(op == "master_failed" for op, _ in linker.audits))
        self.assertEqual(a.acquired, [])

    def test_empty_and_non_kv_transfers_cover_nothing(self):
        linker = _coverage_linker()
        self.assertEqual(linker.lookup_coverage([], ["p0"]).available_pages, [])
        self.assertEqual(
            linker.lookup_coverage(_kv_transfer([]), []).available_pages, []
        )


def _prefetch_linker(
    calls, *, lease_s=10.0, num_layers=2, read_state=ReadState.SUCCESS
):
    linker = _linker(["a"])
    linker.prefix = ""
    linker.stats = Counter()
    linker.num_layers = num_layers
    linker.load_mode = "prefetch"
    linker.fanout_timeout_s = 0.2
    linker.load_thread = SimpleNamespace(is_alive=lambda: True)
    linker.load_queue = Queue()
    linker._routes = OrderedDict()
    linker._keys = lambda keys: list(keys)
    linker._entry_rows = lambda by_name: np.zeros(
        (1, len(by_name[PoolName.KV].keys)), np.uint64
    )
    linker.layout = SimpleNamespace(
        local_pages=lambda rows: rows,
        slot_bytes=64,
        object_bytes=64,
        spaces=lambda local: [(0,)],
        items=[(0, 0, 64, 1, 0)],
        layer_items=[[0] for _ in range(num_layers)],
    )
    linker._one_chunk = [tuple(range(num_layers))]
    linker._layer_chunks = [tuple(range(num_layers))]
    linker._auto_groups = False
    linker._single_group_bytes = 1 << 30
    linker._buffers = {}
    linker._buffers_lock = __import__("threading").Lock()
    linker.freeze_gc = False
    linker.gc_frozen = False
    linker.pools = {PoolName.KV: SimpleNamespace()}
    linker.pool_group = SimpleNamespace(
        resolve_transfers=lambda transfers, **kw: list(transfers)
    )
    linker.record_transfer_ready = lambda: SimpleNamespace(synchronize=lambda: None)
    client = _TrackingClient("a")

    def acquire_all(keys):
        calls.append("acquire")
        if client.fail:
            raise RuntimeError("EGM objects evicted before load")
        return [
            (
                client,
                np.arange(len(keys)),
                "t",
                [0] * len(keys),
                time.monotonic() + lease_s,
            )
        ]

    linker._acquire_all = acquire_all
    plans = []

    def read_plan(groups, local, chunks=None):
        plans.append(chunks)
        calls.append("plan")
        return ["group"], [0] * num_layers

    linker._read_plan = read_plan
    statuses = []

    def finish_batch(batch):
        calls.append("drain")
        status = SimpleNamespace(state=read_state, error=None)
        statuses.append(status)
        return status

    linker.reader = SimpleNamespace(read=lambda groups: calls.append("read") or "batch")
    linker._finish_batch = finish_batch
    linker._release_quietly = lambda client_, token: calls.append("release")
    linker.stores = _FakeStores([client])
    linker._prefetch_client = client
    linker._prefetch_plans = plans
    linker._stopping = threading.Event()
    linker._prefetch_pool = None
    linker._fanout = None
    linker._fanout_seq = 0
    linker._fanout_seq_lock = threading.Lock()
    return linker


class TestPrefetch(CustomTestCase):
    def test_success_reads_one_chunk_and_releases_before_resolving(self):
        calls = []
        linker = _prefetch_linker(calls)
        transfers = [SimpleNamespace(name=PoolName.KV, keys=["p0", "p1"])]
        future = linker.prefetch(transfers)
        self.assertIsNotNone(future)
        op, fut, by_name, ready, queued, seq = linker.load_queue.get_nowait()
        self.assertEqual(op, "prefetch")
        linker._prefetch_one(fut, by_name, ready, queued)
        self.assertTrue(future.result(timeout=1))
        # Acquire happens at load time, all layers in one chunk, leases released first.
        self.assertEqual(calls, ["acquire", "plan", "read", "drain", "release"])
        self.assertEqual(linker._prefetch_plans, [linker._one_chunk])
        audit = next(f for op_, f in linker.audits if op_ == "prefetch")
        self.assertTrue(audit["ok"])

    def test_wrong_mode_or_dead_thread_returns_none(self):
        linker = _prefetch_linker([])
        linker.load_mode = "layer_wise"
        transfers = [SimpleNamespace(name=PoolName.KV, keys=["p0"])]
        self.assertIsNone(linker.prefetch(transfers))
        linker.load_mode = "prefetch"
        linker.load_thread = SimpleNamespace(is_alive=lambda: False)
        self.assertIsNone(linker.prefetch(transfers))

    def test_acquire_failure_resolves_false_without_leaking(self):
        calls = []
        linker = _prefetch_linker(calls)
        linker._prefetch_client.fail = True
        transfers = [SimpleNamespace(name=PoolName.KV, keys=["p0", "p1"])]
        future = linker.prefetch(transfers)
        _, fut, by_name, ready, queued, _seq = linker.load_queue.get_nowait()
        linker._prefetch_one(fut, by_name, ready, queued)
        self.assertFalse(future.result(timeout=1))
        self.assertNotIn("read", calls)
        audit = next(f for op, f in linker.audits if op == "prefetch")
        for field in ("acquire_ms", "ready_ms", "copy_ms", "queue_ms", "total_ms"):
            self.assertIn(field, audit)

    def test_failed_drained_read_resolves_false_and_releases(self):
        calls = []
        linker = _prefetch_linker(calls, read_state=ReadState.FAILED_DRAINED)
        transfers = [SimpleNamespace(name=PoolName.KV, keys=["p0"])]
        future = linker.prefetch(transfers)
        _, fut, by_name, ready, queued, _seq = linker.load_queue.get_nowait()
        linker._prefetch_one(fut, by_name, ready, queued)
        self.assertFalse(future.result(timeout=1))
        self.assertIn("release", calls)

    def test_expired_lease_resolves_false_and_releases(self):
        calls = []
        linker = _prefetch_linker(calls, lease_s=-1.0)
        transfers = [SimpleNamespace(name=PoolName.KV, keys=["p0"])]
        future = linker.prefetch(transfers)
        _, fut, by_name, ready, queued, _seq = linker.load_queue.get_nowait()
        linker._prefetch_one(fut, by_name, ready, queued)
        self.assertFalse(future.result(timeout=1))
        self.assertIn("release", calls)


class TestPrefetchConcurrencyAndFanout(CustomTestCase):
    def test_multi_worker_slow_prefetch_does_not_block_fast_prefetch(self):
        from concurrent.futures import ThreadPoolExecutor

        linker = _prefetch_linker([])
        linker._prefetch_pool = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="test-egm-prefetch"
        )
        release_slow = threading.Event()
        started = threading.Event()

        def run_task(future, by_name, ready, queued, seq=None):
            slow = by_name[PoolName.KV].keys == ["slow"]
            if slow:
                started.set()
                self.assertTrue(release_slow.wait(2))
            future.set_result(not slow or release_slow.is_set())

        linker._run_prefetch_task = run_task
        try:
            slow = linker.prefetch([SimpleNamespace(name=PoolName.KV, keys=["slow"])])
            self.assertTrue(started.wait(1))
            fast = linker.prefetch([SimpleNamespace(name=PoolName.KV, keys=["fast"])])
            self.assertTrue(fast.result(timeout=1))
            self.assertFalse(slow.done())
        finally:
            release_slow.set()
            linker._prefetch_pool.shutdown(wait=True)
        self.assertTrue(slow.result(timeout=1))
        self.assertEqual(linker.stats["load"], 2)

    def test_prefetch_direct_bypasses_fanout_sequence(self):
        linker = _prefetch_linker([])
        linker._fanout = object()
        transfer = [SimpleNamespace(name=PoolName.KV, keys=["p0"])]
        direct = linker.prefetch_direct(transfer)
        self.assertIsNotNone(direct)
        self.assertEqual(linker._fanout_seq, 0)
        self.assertIsNone(linker.load_queue.get_nowait()[-1])
        fanned = linker.prefetch(transfer)
        self.assertIsNotNone(fanned)
        self.assertEqual(linker._fanout_seq, 1)
        self.assertEqual(linker.load_queue.get_nowait()[-1], 0)

    def test_prefetch_audit_has_granular_timings(self):
        linker = _prefetch_linker([])
        transfer = [SimpleNamespace(name=PoolName.KV, keys=["p0"])]
        future = linker.prefetch(transfer)
        _, fut, by_name, ready, queued, _ = linker.load_queue.get_nowait()
        linker._prefetch_one(fut, by_name, ready, queued)
        self.assertTrue(future.result(timeout=1))
        audit = next(f for op, f in linker.audits if op == "prefetch")
        for field in ("acquire_ms", "ready_ms", "copy_ms", "queue_ms", "total_ms"):
            self.assertIn(field, audit)
            self.assertGreaterEqual(audit[field], 0)

    def _prepare_peer_init(self, events, workers=0, prewarm_error=None):
        linker = _prefetch_linker([])
        linker.device = -1
        linker.prefetch_fanout = True
        linker.rank_replicated = True
        linker.tp_size = 2
        linker.tp_rank = 1
        linker.replica_group_size = 2
        linker.replica_group_id = 0
        linker.replica_owner_rank = 0
        linker.tp_group = object()
        linker.entries = [object()]
        linker.prefetch_workers = workers
        region = SimpleNamespace(
            region_id="imported", size=64, address=0, writable=False
        )

        class _Reader:
            def import_region(self, descriptor, writable=False):
                events.append(("import", descriptor.region_id, writable))
                return region

            def prewarm_read_buffers(self, buffers):
                events.append(("prewarm", len(buffers)))
                if prewarm_error is not None:
                    raise prewarm_error

            def unmap(self, mapped):
                events.append(("unmap", mapped.region_id))

        linker.reader = _Reader()
        if workers > 1:
            linker._prefetch_pool = linker._create_prefetch_pool()
        return linker

    def _run_peer_init(self, linker, path, events):
        descriptor = PeerRegionDescriptor(
            version=1,
            owner_id="owner",
            region_id="region",
            lease_id="lease",
            size=64,
            fabric_handle=bytes(64),
        )

        def all_gather(gathered, local_entry, group):
            events.append("all_gather")
            gathered[0] = (
                0,
                {
                    "ok": True,
                    "path": path,
                    "descriptors": [descriptor.to_bytes()],
                    "items": [(0, 0)],
                },
            )
            gathered[1] = local_entry

        def reduce_min(vote, op, group):
            fanout = linker._fanout
            socket_count = (
                len(fanout._sockets)
                if isinstance(fanout, egm_linker._FanoutClient)
                else -1
            )
            events.append(("vote", int(vote.item()), socket_count))

        distributed = egm_linker.torch.distributed
        with (
            patch.object(distributed, "is_initialized", return_value=True),
            patch.object(distributed, "get_global_rank", return_value=0, create=True),
            patch.object(distributed, "all_gather_object", side_effect=all_gather),
            patch.object(distributed, "all_reduce", side_effect=reduce_min),
        ):
            linker._init_prefetch_fanout()

    def test_prefetch_pool_prewarms_and_connects_every_worker(self):
        coordinator = egm_linker._FanoutCoordinator()
        client = egm_linker._FanoutClient(coordinator.path)
        linker = _prefetch_linker([])
        linker.device = -1
        linker.prefetch_workers = 3
        linker.fanout_timeout_s = 5.0
        linker._fanout = client
        bind_threads = []
        bind_lock = threading.Lock()

        def bind():
            with bind_lock:
                bind_threads.append(threading.get_ident())

        linker._bind_cuda_device = bind
        pool = None
        try:
            pool = linker._create_prefetch_pool()
            self.assertIsNotNone(pool)
            self.assertEqual(len(set(bind_threads)), 3)
            self.assertEqual(len(client._sockets), 3)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
            client.close()
            coordinator.close()

    def test_peer_startup_preinit_finishes_before_consensus_vote(self):
        coordinator = egm_linker._FanoutCoordinator()
        events = []
        linker = self._prepare_peer_init(events, workers=2)
        original_ping = egm_linker._FanoutClient.ping
        ping_threads = []
        ping_lock = threading.Lock()

        def traced_ping(client, timeout=5.0):
            with ping_lock:
                ping_threads.append(threading.get_ident())
            return original_ping(client, timeout)

        egm_linker._FanoutClient.ping = traced_ping
        try:
            self._run_peer_init(linker, coordinator.path, events)
            self.assertEqual(linker._fanout_mode, "peer")
            self.assertEqual(events.count("all_gather"), 1)
            self.assertEqual(
                [
                    event
                    for event in events
                    if isinstance(event, tuple) and event[0] == "prewarm"
                ],
                [("prewarm", linker.num_layers)],
            )
            vote = next(
                event
                for event in events
                if isinstance(event, tuple) and event[0] == "vote"
            )
            self.assertEqual(vote, ("vote", 1, 3))
            self.assertEqual(len(set(ping_threads)), 3)
            self.assertEqual(len(linker._fanout._sockets), 3)
            self.assertLess(
                events.index("all_gather"), events.index(("prewarm", linker.num_layers))
            )
            self.assertLess(
                events.index(("prewarm", linker.num_layers)), events.index(vote)
            )
        finally:
            egm_linker._FanoutClient.ping = original_ping
            if linker._prefetch_pool is not None:
                linker._prefetch_pool.shutdown(wait=True)
            if linker._fanout is not None:
                linker._fanout.close()
            coordinator.close()

    def test_peer_startup_preinit_failure_fails_consensus_and_teardown(self):
        coordinator = egm_linker._FanoutCoordinator()
        original_close = egm_linker._FanoutClient.close
        closes = []

        def traced_close(client):
            closes.append(client)
            return original_close(client)

        egm_linker._FanoutClient.close = traced_close
        try:
            for kind in ("prewarm", "ping"):
                with self.subTest(kind=kind):
                    events = []
                    error = (
                        RuntimeError("prewarm failed") if kind == "prewarm" else None
                    )
                    linker = self._prepare_peer_init(events, prewarm_error=error)
                    path = (
                        coordinator.path
                        if kind == "prewarm"
                        else coordinator.path + ".missing"
                    )
                    before = len(closes)
                    self._run_peer_init(linker, path, events)
                    self.assertIsNone(linker._fanout)
                    self.assertIsNone(linker._fanout_mode)
                    self.assertEqual(linker._fanout_regions, [])
                    self.assertEqual(linker._fanout_items, [])
                    self.assertIn(("unmap", "imported"), events)
                    self.assertTrue(
                        any(
                            isinstance(event, tuple)
                            and event[0] == "vote"
                            and event[1] == 0
                            for event in events
                        )
                    )
                    self.assertEqual(len(closes), before + 1)
                    self.assertEqual(closes[-1]._sockets, set())
        finally:
            egm_linker._FanoutClient.close = original_close
            coordinator.close()

    def test_close_with_dead_coordinator_drains_pool_without_reconnecting(self):
        coordinator = egm_linker._FanoutCoordinator()
        client = egm_linker._FanoutClient(coordinator.path)
        coordinator.close()
        pings = []
        original_ping = client.ping

        def counted_ping(timeout=5.0):
            pings.append(timeout)
            return original_ping(timeout)

        client.ping = counted_ping
        linker = _prefetch_linker([])
        linker.prefetch_workers = 2
        linker.pending_loads = {}
        linker.broadcast_loads = {}
        linker.offload_queue = Queue()
        linker.offload_results = Queue()
        linker.load_thread = SimpleNamespace(join=lambda: None, is_alive=lambda: True)
        linker.offload_thread = SimpleNamespace(
            join=lambda: None, is_alive=lambda: True
        )
        linker.membership_thread = None
        linker.broadcaster = None
        linker._audit_stream = None
        events = []
        linker._fanout_pool = SimpleNamespace(
            shutdown=lambda wait=True: events.append(("fanout_pool_shutdown", wait))
        )
        linker.master = SimpleNamespace(close=lambda: events.append("master_close"))
        linker.layer_done_counter = SimpleNamespace(
            reset=lambda: events.append("counter_reset")
        )
        linker.stores = SimpleNamespace(close_all=lambda: events.append("stores_close"))
        region = SimpleNamespace(region_id="imported")

        class _Reader:
            def unmap(self, mapped):
                events.append(("unmap", mapped.region_id))

            def close(self):
                events.append("reader_close")

        linker.reader = _Reader()
        linker._fanout = client
        linker._fanout_mode = "peer"
        linker._fanout_regions = [region]
        linker._fanout_items = [(0, 0)]

        pool = egm_linker.ThreadPoolExecutor(max_workers=2)
        linker._prefetch_pool = pool
        started = threading.Event()
        release_worker = threading.Event()
        finished = []
        shutdown_started = threading.Event()
        shutdown_waits = []
        original_shutdown = pool.shutdown

        def work():
            started.set()
            release_worker.wait(2)
            finished.append(True)

        def shutdown(wait=True):
            shutdown_waits.append(wait)
            shutdown_started.set()
            return original_shutdown(wait=wait)

        pool.shutdown = shutdown
        future = pool.submit(work)
        self.assertTrue(started.wait(1))
        errors = []

        def close_linker():
            try:
                linker.close()
            except BaseException as error:
                errors.append(error)

        close_thread = threading.Thread(target=close_linker)
        close_thread.start()
        self.assertTrue(shutdown_started.wait(1))
        self.assertFalse(future.done())
        release_worker.set()
        close_thread.join(2)
        self.assertFalse(close_thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(shutdown_waits, [True])
        self.assertTrue(future.done())
        self.assertEqual(finished, [True])
        self.assertEqual(pings, [])
        self.assertIsNone(linker._prefetch_pool)
        self.assertIsNone(linker._fanout)
        self.assertIsNone(linker._fanout_mode)
        self.assertEqual(linker._fanout_regions, [])
        self.assertEqual(linker._fanout_items, [])
        self.assertIn(("unmap", "imported"), events)
        self.assertIn(("fanout_pool_shutdown", True), events)
        self.assertIn("master_close", events)
        self.assertIn("stores_close", events)
        self.assertIn("reader_close", events)

    def test_load_and_offload_loops_bind_cuda_device_on_startup(self):
        linker = _prefetch_linker([])
        binds = []
        linker._bind_cuda_device = lambda: binds.append(threading.current_thread().name)
        linker.load_queue.put(None)
        linker._load_loop()
        linker.offload_queue = Queue()
        linker.offload_queue.put(None)
        linker._offload_loop()
        self.assertEqual(len(binds), 2)

    def test_fanout_peer_exception_audit_never_reports_negative_copy_ms(self):
        linker = _prefetch_linker([])
        linker.tp_rank = 1
        acks = []
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0"])}
        digest = EGMDirectLinker._fanout_plan_digest(by_name)

        class _Client:
            def fetch(self, seq, timeout):
                return {"ok": True, "src_pages": [[0]], "digest": digest}

            def ack(self, seq, peer_rank=None):
                acks.append((seq, peer_rank))
                return True

        class _NotReady:
            def synchronize(self):
                raise RuntimeError("forward stream sync failed")

        linker._fanout = _Client()
        future = Future()
        linker._prefetch_fanout_peer(
            future,
            by_name,
            _NotReady(),
            time.perf_counter(),
            12,
        )
        self.assertFalse(future.result(timeout=1))
        self.assertEqual(acks, [(12, 1)])
        audit = next(f for op, f in linker.audits if op == "prefetch")
        self.assertGreaterEqual(audit["copy_ms"], 0)
        self.assertGreaterEqual(audit["ready_ms"], 0)
        self.assertEqual(audit["error"], "forward stream sync failed")

    def test_fanout_src_reads_egm_once_releases_then_waits_for_acks(self):
        events = []
        linker = _prefetch_linker(events)
        linker.tp_size = 3
        linker.replica_group_size = 3
        linker.fanout_timeout_s = 0.2
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}
        expected_digest = EGMDirectLinker._fanout_plan_digest(by_name)

        class _Coordinator:
            def publish(self, seq, ok, src_pages, digest=b""):
                events.append(("publish", seq, ok, src_pages, digest))

            def wait_acks(self, seq, expected, timeout):
                events.append(("wait", seq, expected))
                return True

        linker._fanout = _Coordinator()
        future = Future()
        linker._prefetch_fanout_src(
            future,
            by_name,
            SimpleNamespace(synchronize=lambda: None),
            time.perf_counter(),
            7,
        )
        self.assertTrue(future.result(timeout=1))
        self.assertEqual(events.count("read"), 1)
        pub_ev = ("publish", 7, True, [[0, 0]], expected_digest)
        wait_ev = ("wait", 7, 2)
        self.assertIn(pub_ev, events)
        self.assertIn(wait_ev, events)
        self.assertLess(events.index("release"), events.index(pub_ev))
        self.assertLess(events.index(pub_ev), events.index(wait_ev))
        audit = next(f for op, f in linker.audits if op == "prefetch")
        self.assertEqual(audit["fanout"], "src")
        self.assertIn("fanout_wait_ms", audit)

    def test_fanout_src_partial_gqa_waits_for_subgroup_peers_only(self):
        linker = _prefetch_linker([])
        linker.tp_size = 4
        linker.replica_group_size = 2
        waits = []
        linker._fanout = SimpleNamespace(
            publish=lambda seq, ok, pages, digest=b"": None,
            wait_acks=lambda seq, expected, timeout: waits.append(expected) or True,
        )
        future = Future()
        linker._prefetch_fanout_src(
            future,
            {PoolName.KV: SimpleNamespace(keys=["p0"])},
            SimpleNamespace(synchronize=lambda: None),
            time.perf_counter(),
            11,
        )
        self.assertTrue(future.result(timeout=1))
        self.assertEqual(waits, [1])

    def test_fanout_src_failure_publishes_false_without_waiting(self):
        linker = _prefetch_linker([], read_state=ReadState.FAILED_DRAINED)
        linker.tp_size = 2
        linker.fanout_timeout_s = 0.05
        events = []

        class _Coordinator:
            def publish(self, seq, ok, src_pages, digest=b""):
                events.append(("publish", ok, src_pages))

            def wait_acks(self, seq, expected, timeout):
                if expected:
                    events.append(("wait", seq))
                return False

        linker._fanout = _Coordinator()
        future = Future()
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0"])}
        linker._prefetch_fanout_src(
            future,
            by_name,
            SimpleNamespace(synchronize=lambda: None),
            time.perf_counter(),
            3,
        )
        self.assertFalse(future.result(timeout=1))
        self.assertEqual(events, [("publish", False, None)])

    def test_fanout_peer_copies_from_source_region_and_always_acks(self):
        linker = _prefetch_linker([])
        linker.tp_rank = 2
        linker.fanout_timeout_s = 0.2
        linker._fanout_items = [(0, 128)]
        linker._fanout_regions = [SimpleNamespace(region_id="src-region")]
        acks = []
        seen_groups = []
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}
        digest = EGMDirectLinker._fanout_plan_digest(by_name)

        class _Client:
            def fetch(self, seq, timeout):
                return {"ok": True, "src_pages": [[0, 0]], "digest": digest}

            def ack(self, seq, peer_rank=None):
                acks.append((seq, peer_rank))
                return True

        linker._fanout = _Client()
        linker.reader = SimpleNamespace(
            read=lambda groups: seen_groups.append(groups) or "batch"
        )
        future = Future()
        linker._prefetch_fanout_peer(
            future,
            by_name,
            SimpleNamespace(synchronize=lambda: None),
            time.perf_counter(),
            9,
        )
        self.assertTrue(future.result(timeout=1))
        self.assertEqual(acks, [(9, 2)])
        self.assertEqual(len(seen_groups), 1)
        self.assertEqual(len(seen_groups[0][0].buffers), linker.num_layers)
        buffer = seen_groups[0][0].buffers[0]
        self.assertEqual(buffer.src_region.region_id, "src-region")
        self.assertEqual(buffer.src_offset, 128)
        self.assertEqual(buffer.src_stride, 64)
        audit = next(f for op, f in linker.audits if op == "prefetch")
        self.assertEqual(audit["fanout"], "peer")

    def test_fanout_peer_source_failure_returns_false_without_ack(self):
        linker = _prefetch_linker([])
        acks = []

        class _Client:
            def fetch(self, seq, timeout):
                return {"ok": False, "src_pages": None, "digest": b""}

            def ack(self, seq, peer_rank=None):
                acks.append((seq, peer_rank))
                return True

        linker._fanout = _Client()
        future = Future()
        linker._prefetch_fanout_peer(
            future,
            {PoolName.KV: SimpleNamespace(keys=["p0"])},
            SimpleNamespace(synchronize=lambda: None),
            time.perf_counter(),
            4,
        )
        self.assertFalse(future.result(timeout=1))
        self.assertEqual(acks, [])

    def test_fanout_coordinator_client_roundtrip(self):
        coordinator = egm_linker._FanoutCoordinator()
        client = egm_linker._FanoutClient(coordinator.path)
        try:
            self.assertTrue(client.ping(timeout=1.0))
            coordinator.publish(11, True, [[1, 2]], digest=b"plan-11")
            self.assertEqual(
                client.fetch(11, timeout=1.0),
                {"ok": True, "src_pages": [[1, 2]], "digest": b"plan-11"},
            )
            # Duplicate ACK from the same peer rank is deduplicated.
            self.assertTrue(client.ack(11, peer_rank=1))
            self.assertTrue(client.ack(11, peer_rank=1))
            self.assertFalse(coordinator.wait_acks(11, 2, timeout=0.05))
            # Re-publish seq 13 and verify 2 distinct peer ranks satisfy wait_acks.
            coordinator.publish(13, True, [[3, 4]], digest=b"plan-13")
            self.assertTrue(client.ack(13, peer_rank=1))
            self.assertTrue(client.ack(13, peer_rank=2))
            self.assertTrue(coordinator.wait_acks(13, 2, timeout=1.0))
            self.assertIsNone(client.fetch(12, timeout=0.01))
        finally:
            client.close()
            coordinator.close()
        self.assertFalse(egm_linker._FanoutClient(coordinator.path).ping(timeout=0.01))


class TestOffloadSyncAndNuma(CustomTestCase):
    def test_offload_sync_owner_writes_inline_and_non_owner_is_noop(self):
        linker = _linker(["a"])
        linker.read_only = False
        linker.offload_owner = False
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers, **kw: self.fail("non-owner resolved")
        )
        self.assertTrue(linker.offload_sync([object()]))

        linker.offload_owner = True
        linker.stats = Counter()
        linker.freeze_gc = False
        linker.gc_frozen = False
        linker.pools = {PoolName.KV: SimpleNamespace()}
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers, **kw: list(transfers)
        )
        calls = []

        def offload_one(by_name, ready, queued, sync=False, evict=False):
            calls.append((by_name, ready, sync))
            return True

        ready_marker = object()
        ready_calls = []

        def record_ready():
            ready_calls.append(True)
            return ready_marker

        linker.record_transfer_ready = record_ready
        linker._offload_one = offload_one
        transfer = SimpleNamespace(
            name=PoolName.KV, keys=["p0"], host_indices=None, device_indices=None
        )
        self.assertTrue(linker.offload_sync([transfer]))
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][1], ready_marker)
        self.assertTrue(calls[0][2])
        self.assertEqual(len(ready_calls), 1)

        self.assertTrue(linker.offload_sync([transfer], wait_ready=False))
        self.assertEqual(len(calls), 2)
        self.assertIsNone(calls[1][1])
        self.assertEqual(len(ready_calls), 1)

    def test_default_device_for_numa_matches_first_gpu_and_falls_back(self):
        import sys
        from types import ModuleType

        class _Result:
            CUDA_SUCCESS = 0

        class _Attribute:
            CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID = 1

        driver = ModuleType("cuda.bindings.driver")
        driver.CUresult = _Result
        driver.CUdevice_attribute = _Attribute
        driver.cuInit = lambda flags: 0
        driver.cuDeviceGetCount = lambda: (0, 4)
        driver.cuDeviceGet = lambda device: (0, device)
        driver.cuDeviceGetAttribute = lambda attr, device: (0, device % 2)
        cuda = ModuleType("cuda")
        bindings = ModuleType("cuda.bindings")
        bindings.driver = driver
        cuda.bindings = bindings
        saved = {
            name: sys.modules.get(name)
            for name in ("cuda", "cuda.bindings", "cuda.bindings.driver")
        }
        sys.modules["cuda"] = cuda
        sys.modules["cuda.bindings"] = bindings
        sys.modules["cuda.bindings.driver"] = driver
        try:
            self.assertEqual(_default_device_for_numa(1), 1)
            self.assertEqual(_default_device_for_numa(3), 6)
            driver.cuInit = lambda flags: 1
            self.assertEqual(_default_device_for_numa(0), 0)
        finally:
            for name, value in saved.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value


class TestPrefetchOneAcquireOrder(CustomTestCase):
    """Leases are acquired before the stream wait, shrinking the eviction window."""

    def _prefetch_linker(self, calls):
        linker = _linker(["a"])
        linker.num_layers = 2
        linker._keys = lambda keys: list(keys)
        linker._entry_rows = lambda t: np.zeros(
            (1, len(t[PoolName.KV].keys)), np.uint64
        )
        linker.layout = SimpleNamespace(local_pages=lambda rows: rows)
        linker._one_chunk = ((0, 1, 2),)
        client = SimpleNamespace(store_id="a")

        def acquire_all(keys):
            calls.append("pin")
            return [
                (
                    client,
                    np.arange(len(keys)),
                    "t",
                    [0] * len(keys),
                    time.monotonic() + 10.0,
                )
            ]

        linker._acquire_all = acquire_all
        linker._read_plan = lambda groups, local, chunks: (
            calls.append("plan") or (["g"], [0])
        )
        linker.reader = SimpleNamespace(
            read=lambda groups: calls.append("copy") or "batch"
        )
        linker._finish_batch = lambda batch: SimpleNamespace(
            state=ReadState.SUCCESS, error=None
        )
        linker._release_quietly = lambda client, token: calls.append("release")
        linker.stores = SimpleNamespace(unhold=lambda client: None)
        return linker

    def test_acquire_runs_before_stream_synchronize(self):
        calls = []

        class _Sync:
            def synchronize(self):
                calls.append("sync")

        linker = self._prefetch_linker(calls)
        future = Future()
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}
        linker._prefetch_one(future, by_name, _Sync(), time.perf_counter())
        self.assertTrue(future.result(timeout=1))
        self.assertEqual(calls, ["pin", "sync", "plan", "copy", "release"])

    def test_synchronize_failure_still_releases_leases(self):
        calls = []

        class _Boom:
            def synchronize(self):
                calls.append("sync")
                raise RuntimeError("stream died")

        linker = self._prefetch_linker(calls)
        future = Future()
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}
        linker._prefetch_one(future, by_name, _Boom(), time.perf_counter())
        self.assertFalse(future.result(timeout=1))
        # The lease was acquired, the sync raised, and the finally still ran.
        self.assertEqual(calls, ["pin", "sync", "release"])


class TestLookupCoverageLeasePinning(CustomTestCase):
    @staticmethod
    def _lease_enabled(linker):
        linker.pin_on_lookup_coverage = True
        linker.reuse_lookup_lease = True
        linker._lookup_leases_lock = threading.Lock()
        linker._lookup_leases = {}
        linker._fanout = None
        linker.tp_rank = 0
        linker.parallel_acquire = True
        return linker

    def test_non_contiguous_hits_are_leased_and_failed_stores_are_filtered(self):
        a = _TrackingClient("a")
        b = _TrackingClient("b", fail=True)

        class _Master:
            def rpc(self, op, **kw):
                return {"stores": ["a", "b"], "pages": [0, -1, 1, 0]}

        linker = self._lease_enabled(_coverage_linker(clients=[a, b], master=_Master()))
        got = linker.lookup_coverage(
            _kv_transfer(["p0", "p1", "p2", "p3"]), ["p0", "p1", "p2", "p3"], rid="r"
        )

        self.assertEqual(got.available_pages, [1, 4])
        self.assertEqual(a.acquired, [["p0", "p3"]])
        self.assertEqual(b.acquired, [["p2"]])
        self.assertEqual(linker._route_for("p0"), "a")
        self.assertIsNone(linker._route_for("p2"))
        cached = linker._lookup_leases["r"]
        self.assertEqual([entry.store_id for entry in cached], ["a"])
        self.assertTrue(any(op == "lookup_lease_failed" for op, _ in linker.audits))

    def test_fanout_peer_rank_does_not_acquire_egm_leases(self):
        a = _TrackingClient("a")

        class _Master:
            def rpc(self, op, **kw):
                return {"stores": ["a"], "pages": [0, 0]}

        linker = self._lease_enabled(_coverage_linker(clients=[a], master=_Master()))
        linker._fanout = object()
        linker.tp_rank = 1
        got = linker.lookup_coverage(_kv_transfer(["p0", "p1"]), ["p0", "p1"], rid="r")

        self.assertEqual(got.available_pages, [1, 2])
        self.assertEqual(a.acquired, [])
        self.assertEqual(linker._lookup_leases, {})


class TestPrefetchLeaseReuse(CustomTestCase):
    def test_prefetch_one_reuses_coverage_lease_and_releases_unused_store_lease(self):
        calls = []
        linker = _prefetch_linker(calls)
        a = linker._prefetch_client
        b = _TrackingClient("b")
        linker.stores = _FakeStores([a, b])
        linker.reuse_lookup_lease = True
        linker._lookup_leases_lock = threading.Lock()
        deadline = time.monotonic() + 10.0
        linker._lookup_leases = {
            "coverage": [
                _CachedLease("a", "e0", ["p0", "p1"], "lease-a", [64, 128], deadline),
                _CachedLease("b", "e0", ["unused"], "lease-b", [256], deadline),
            ]
        }
        linker._release_quietly = lambda client_, token: client_.release(token)
        future = Future()
        future.set_running_or_notify_cancel()
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}
        ready = SimpleNamespace(synchronize=lambda: None)

        linker._prefetch_one(future, by_name, ready, time.perf_counter())

        self.assertTrue(future.result(timeout=1))
        self.assertNotIn("acquire", calls)
        self.assertEqual(a.released, ["lease-a"])
        self.assertEqual(b.released, ["lease-b"])
        self.assertEqual(linker._lookup_leases, {})

    def test_prefetch_fanout_src_reuses_coverage_lease_without_reacquire(self):
        calls = []
        linker = _prefetch_linker(calls)
        a = linker._prefetch_client
        linker.reuse_lookup_lease = True
        linker._lookup_leases_lock = threading.Lock()
        linker._lookup_leases = {
            "coverage": [
                _CachedLease(
                    "a",
                    "e0",
                    ["p0", "p1"],
                    "lease-a",
                    [64, 128],
                    time.monotonic() + 10.0,
                )
            ]
        }
        linker._release_quietly = lambda client_, token: client_.release(token)
        linker.tp_size = 4
        linker.replica_group_size = 4
        published = []
        linker._fanout = SimpleNamespace(
            publish=lambda seq, ok, pages, digest=b"": published.append(
                (seq, ok, pages, digest)
            ),
            wait_acks=lambda seq, count, timeout: True,
        )
        future = Future()
        future.set_running_or_notify_cancel()
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}
        ready = SimpleNamespace(synchronize=lambda: None)

        linker._prefetch_fanout_src(future, by_name, ready, time.perf_counter(), 9)

        self.assertTrue(future.result(timeout=1))
        self.assertNotIn("acquire", calls)
        self.assertEqual(a.released, ["lease-a"])
        self.assertEqual(len(published), 1)
        self.assertTrue(published[0][1])
        audit = next(f for op, f in linker.audits if op == "prefetch")
        self.assertEqual(audit["fanout"], "src")
        self.assertTrue(audit["acked"])


class TestEvictionAsyncOffload(CustomTestCase):
    @staticmethod
    def _linker_for_async(write_ids=("a",)):
        clients = [_TrackingClient(store_id) for store_id in write_ids]
        linker = _linker(list(write_ids), clients=clients)
        linker.read_only = False
        linker.offload_owner = True
        linker._stopping = threading.Event()
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers, allow_partial=True: list(transfers)
        )
        linker._by_entry = lambda expanded: {PoolName.KV: expanded[0]}
        linker.freeze_gc_once = lambda: None
        linker.record_transfer_ready = lambda: SimpleNamespace(synchronize=lambda: None)
        linker.offload_queue = Queue()
        linker.offload_results = Queue()
        linker.stats = Counter()
        linker._bind_cuda_device = lambda: None
        return linker

    def test_non_owner_fast_path_resolves_true_without_queueing(self):
        linker = self._linker_for_async()
        linker.offload_owner = False
        future = linker.offload_async_evict(
            [SimpleNamespace(name=PoolName.KV, keys=["p0"])]
        )
        self.assertTrue(future.result(timeout=1))
        self.assertTrue(linker.offload_queue.empty())

    def test_evict_offload_runs_on_offload_loop_and_resolves_only_its_future(self):
        linker = self._linker_for_async()
        calls = []

        def offload_one(by_name, ready, queued, sync=False, evict=False):
            calls.append((list(by_name[PoolName.KV].keys), sync, evict))
            return True

        linker._offload_one = offload_one
        worker = threading.Thread(target=linker._offload_loop, daemon=True)
        linker.offload_thread = worker
        worker.start()
        try:
            future = linker.offload_async_evict(
                [
                    SimpleNamespace(
                        name=PoolName.KV, keys=["p0", "p1"], host_indices=None
                    )
                ]
            )
            self.assertTrue(future.result(timeout=2))
        finally:
            linker.offload_queue.put(None)
            worker.join(timeout=2)
        self.assertEqual(calls, [(["p0", "p1"], False, True)])
        self.assertEqual(linker.stats["offload"], 1)
        self.assertTrue(linker.offload_results.empty())

    def test_evict_and_sync_flags_are_recorded_in_the_offload_audit(self):
        linker = _linker(["a"], clients=[_TrackingClient("a")])
        linker.wants_prefix_touch = False
        linker._keys = lambda keys: list(keys)
        linker._entry_rows = lambda by_name: np.zeros((1, 2), dtype=np.uint64)
        linker._holders = lambda keys: [None, None]
        linker._write_plan = lambda: [("a", True)]

        def write_step(store_id, keys, rows, pending, evict):
            return np.zeros_like(pending), dict(
                store=store_id, evict=evict, new=2, dedup=0, full=0
            )

        linker._write_step = write_step
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0", "p1"])}
        self.assertTrue(linker._offload_one(by_name, None, 0.0, sync=False, evict=True))
        audit = next(f for op, f in linker.audits if op == "offload")
        self.assertFalse(audit["sync"])
        self.assertTrue(audit["evict"])

        linker.audits.clear()
        self.assertTrue(linker._offload_one(by_name, None, 0.0, sync=True, evict=True))
        audit = next(f for op, f in linker.audits if op == "offload")
        self.assertTrue(audit["sync"])
        self.assertTrue(audit["evict"])

    def test_async_evict_audit_survives_a_non_evict_fill_step(self):
        linker = self._linker_for_async(("a", "b"))
        linker.wants_prefix_touch = False
        linker._keys = lambda keys: list(keys)
        linker._entry_rows = lambda by_name: np.zeros((1, 2), dtype=np.uint64)
        linker._holders = lambda keys: [None, None]
        linker._write_plan = lambda: [("a", False), ("b", False), ("a", True)]

        def write_step(store_id, keys, rows, pending, evict):
            return np.zeros_like(pending), dict(
                store=store_id, evict=evict, new=2, dedup=0, full=0
            )

        linker._write_step = write_step
        worker = threading.Thread(target=linker._offload_loop, daemon=True)
        linker.offload_thread = worker
        worker.start()
        try:
            future = linker.offload_async_evict(
                [
                    SimpleNamespace(
                        name=PoolName.KV, keys=["p0", "p1"], host_indices=None
                    )
                ]
            )
            self.assertTrue(future.result(timeout=2))
        finally:
            linker.offload_queue.put(None)
            worker.join(timeout=2)

        audit = next(f for op, f in linker.audits if op == "offload")
        self.assertEqual(len(audit["steps"]), 1)
        self.assertFalse(audit["steps"][0]["evict"])
        self.assertFalse(audit["sync"])
        self.assertTrue(audit["evict"])

    def test_offload_async_evict_records_ready_for_cuda_indices_even_when_wait_ready_false(
        self,
    ):
        for is_cuda, expect_ready in ((True, True), (False, False)):
            with self.subTest(is_cuda=is_cuda):
                linker = self._linker_for_async()
                linker.offload_thread = SimpleNamespace(is_alive=lambda: True)
                ready = SimpleNamespace(synchronize=lambda: None)
                record_calls = []

                def record_ready():
                    record_calls.append(True)
                    return ready

                linker.record_transfer_ready = record_ready
                transfer = SimpleNamespace(
                    name=PoolName.KV,
                    keys=["p0"],
                    host_indices=SimpleNamespace(is_cuda=is_cuda),
                    device_indices=None,
                )
                future = linker.offload_async_evict([transfer], wait_ready=False)

                self.assertIsNotNone(future)
                task = linker.offload_queue.get_nowait()
                self.assertEqual(len(record_calls), int(expect_ready))
                self.assertIs(task.ready, ready if expect_ready else None)

    def test_dead_worker_eviction_queue_entries_resolve_false(self):
        linker = self._linker_for_async()
        linker.offload_thread = SimpleNamespace(is_alive=lambda: False)
        future = Future()
        future.set_running_or_notify_cancel()
        linker.offload_queue.put(
            egm_linker._EvictOffload(
                {PoolName.KV: SimpleNamespace(keys=["p0"])},
                None,
                time.perf_counter(),
                future,
            )
        )
        linker._fail_pending_offload_tasks()
        self.assertFalse(future.result(timeout=1))
        self.assertTrue(linker.offload_queue.empty())


def _topology_linker(
    rank, total_kv_heads, world=4, rank_replicated=False, offload_rank=0
):
    with (
        patch.object(torch.distributed, "is_initialized", return_value=True),
        patch.object(torch.distributed, "get_rank", return_value=rank),
        patch.object(torch.distributed, "get_world_size", return_value=world),
    ):
        return _construct_linker(
            ["a"],
            total_kv_heads=total_kv_heads,
            rank_replicated=rank_replicated,
            offload_rank=offload_rank,
        )


def _prefix_for(linker):
    linker.page_size = 1
    linker.entries = [
        SimpleNamespace(
            name=PoolName.KV,
            layer_mapping={0: 0},
            kv_buffer=[torch.zeros((2, 2))],
        )
    ]
    return linker._key_prefix("test-ns")


def _expected_prefix(tag=None):
    schema = [
        "test-ns",
        1,
        [
            [
                str(PoolName.KV),
                [(0, 0)],
                [(str(torch.get_default_dtype()), [2])],
            ]
        ],
    ]
    if tag is not None:
        schema.append(tag)
    return hashlib.sha256(json.dumps(schema).encode()).hexdigest()[:32] + ":"


class TestGqaReplicaTopology(CustomTestCase):
    def test_partial_gqa_uses_one_owner_and_one_key_schema_per_subgroup(self):
        linkers = [_topology_linker(rank, total_kv_heads=2) for rank in range(4)]
        self.assertEqual(
            [linker.replica_group_size for linker in linkers], [2, 2, 2, 2]
        )
        self.assertEqual([linker.replica_group_id for linker in linkers], [0, 0, 1, 1])
        self.assertEqual(
            [linker.replica_owner_rank for linker in linkers], [0, 0, 2, 2]
        )
        self.assertEqual(
            [linker.offload_owner for linker in linkers],
            [True, False, True, False],
        )
        prefixes = [_prefix_for(linker) for linker in linkers]
        self.assertEqual(prefixes[0], prefixes[1])
        self.assertEqual(prefixes[2], prefixes[3])
        self.assertNotEqual(prefixes[0], prefixes[2])
        self.assertEqual(prefixes[0], _expected_prefix("tp_group0/2"))
        self.assertEqual(prefixes[2], _expected_prefix("tp_group1/2"))

    def test_standard_gqa_keeps_independent_rank_owners_and_prefixes(self):
        linkers = [_topology_linker(rank, total_kv_heads=4) for rank in range(4)]
        self.assertEqual(
            [linker.replica_group_size for linker in linkers], [1, 1, 1, 1]
        )
        self.assertEqual(
            [linker.replica_owner_rank for linker in linkers], [0, 1, 2, 3]
        )
        self.assertEqual([linker.offload_owner for linker in linkers], [True] * 4)
        prefixes = [_prefix_for(linker) for linker in linkers]
        self.assertEqual(len(set(prefixes)), 4)
        self.assertEqual(
            prefixes,
            [_expected_prefix(f"tp{rank}/4") for rank in range(4)],
        )

    def test_replicated_mla_keeps_one_global_replica_group_and_untagged_prefix(self):
        linkers = [
            _topology_linker(rank, total_kv_heads=None, rank_replicated=True)
            for rank in range(4)
        ]
        self.assertEqual(
            [linker.replica_group_size for linker in linkers], [4, 4, 4, 4]
        )
        self.assertEqual([linker.replica_group_id for linker in linkers], [0, 0, 0, 0])
        self.assertEqual(
            [linker.replica_owner_rank for linker in linkers], [0, 0, 0, 0]
        )
        self.assertEqual(
            [linker.offload_owner for linker in linkers],
            [True, False, False, False],
        )
        prefixes = [_prefix_for(linker) for linker in linkers]
        self.assertEqual(len(set(prefixes)), 1)
        self.assertEqual(prefixes[0], _expected_prefix())


class TestFanoutLookupLease(CustomTestCase):
    def _lookup_linker(self, rank, owner):
        linker = _linker(["a"])
        linker.load_mode = "prefetch"
        linker.tp_rank = rank
        linker.replica_owner_rank = owner
        linker._fanout = object()
        linker.pin_on_lookup = True
        linker._keys = lambda keys: list(keys)
        linker._locate = lambda rid, keys: (["s0"] * len(keys), "test")
        linker._lease_prefix = Mock(
            side_effect=lambda rid, keys, holders: list(holders)
        )
        linker._remember = lambda key, holder: None
        linker.stats = Counter()
        linker._audit = lambda op, **fields: None
        return linker

    def test_prefetch_fanout_peer_lookup_does_not_acquire_a_lease(self):
        linker = self._lookup_linker(rank=1, owner=0)
        transfers = [PoolTransfer(name=PoolName.KV, keys=["p0", "p1"])]
        self.assertEqual(linker.lookup("r0", transfers), [1, 2])
        linker._lease_prefix.assert_not_called()

    def test_prefetch_fanout_owner_lookup_still_acquires_a_lease(self):
        linker = self._lookup_linker(rank=0, owner=0)
        transfers = [PoolTransfer(name=PoolName.KV, keys=["p0", "p1"])]
        self.assertEqual(linker.lookup("r0", transfers), [1, 2])
        linker._lease_prefix.assert_called_once()


class TestEgmMasterTimeout(CustomTestCase):
    """Verify rpc_timeout_s reaches the MasterClient constructor and rolls back on failure."""

    def test_rpc_timeout_passthrough(self):
        entry = SimpleNamespace(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            placement=None,
            layer_mapping={0: 0},
            kv_buffer=[torch.zeros(1)],
        )
        pool_group = SimpleNamespace(
            entry_map={PoolName.KV: entry},
            entries=[entry],
            num_layers=1,
            rank_replicated=True,
        )
        params = SimpleNamespace(
            page_size=1,
            pp_size=1,
            attn_cp_size=1,
            attn_tp_cache_group=None,
            tp_cache_group=None,
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: None),
        )
        with (
            mock.patch(
                "sglang.srt.mem_cache.storage.egm_store.master.MasterClient"
            ) as master_cls,
            mock.patch(
                "sglang.srt.mem_cache.storage.egm_store.linker.resolve_hybrid_device_pool_group",
                return_value=pool_group,
            ),
            mock.patch("sglang.srt.mem_cache.storage.egm_store.linker._Layout"),
        ):
            import traceback

            from sglang.srt.mem_cache.storage.egm_store.linker import EGMDirectLinker

            error = None
            try:
                EGMDirectLinker(
                    SimpleNamespace(),
                    params,
                    components=(),
                    extra_config={
                        "stores": ["127.0.0.1:2"],
                        "namespace": "test",
                        "master": "127.0.0.1:1",
                        "rpc_timeout_s": 7.5,
                    },
                    forward_stream=None,
                )
            except Exception:
                # Construction past the master client is irrelevant here.
                error = traceback.format_exc()
            self.assertTrue(
                master_cls.called,
                f"MasterClient never constructed; constructor died with:\n{error}",
            )
            self.assertEqual(master_cls.call_args.kwargs.get("timeout"), 7.5)
            master_cls.return_value.close.assert_called_once()


class TestPr6HardeningRegressions(CustomTestCase):
    def test_cached_lease_epoch_mismatch_rejects_reuse_for_lookup_and_prefetch(self):
        # Store restarts with a new slab epoch under the same store_id and offsets.
        old_client = _TrackingClient("a", epoch="epoch-1", offset_base=1024)
        new_client = _TrackingClient("a", epoch="epoch-2", offset_base=1024)
        calls = []
        linker, _ = _load_linker(calls, overlap=False)
        linker.stores = _FakeStores([old_client])
        linker.reuse_lookup_lease = True
        linker._routes = {"p0": "a"}
        linker._release_quietly = lambda client, token: client.release(token)

        self.assertEqual(linker._lease_prefix("r1", ["p0"], ["a"]), ["a"])
        # Store restarts before _load_batch consumes the cached lookup lease.
        linker.stores = _FakeStores([new_client])
        pending = {"r1": {PoolName.KV: SimpleNamespace(keys=["p0"])}}
        self.assertIsNone(linker._try_reuse_lookup_leases(pending))
        # Must NOT send the old token to the new epoch's client.
        self.assertEqual(new_client.released, [])

        # Same check for prefetch lease reuse.
        linker.stores = _FakeStores([old_client])
        self.assertEqual(linker._lease_prefix("cov1", ["p0"], ["a"]), ["a"])
        linker.stores = _FakeStores([new_client])
        self.assertIsNone(linker._try_reuse_prefetch_leases(["p0"]))
        self.assertEqual(new_client.released, [])

    def test_failed_uncertain_keeps_leases_pinned_blocks_future_and_fail_stops(self):
        # 1) _prefetch_one on FAILED_UNCERTAIN: no release, Future fails with UncertainCopyError, fail_stopped set.
        calls = []
        linker = _prefetch_linker(calls, read_state=ReadState.FAILED_UNCERTAIN)
        fut = Future()
        fut.set_running_or_notify_cancel()
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0"])}
        linker._run_prefetch_task(
            fut, by_name, SimpleNamespace(synchronize=lambda: None), time.perf_counter()
        )
        self.assertNotIn("release", calls)
        self.assertTrue(fut.done())
        self.assertIsInstance(fut.exception(), UncertainCopyError)
        self.assertTrue(linker._fail_stopped.is_set())
        self.assertTrue(linker.fail_stopped)
        with self.assertRaises(UncertainCopyError):
            linker.prefetch([SimpleNamespace(name=PoolName.KV, keys=["p0"])])
        with self.assertRaises(UncertainCopyError):
            linker.load("r1", [SimpleNamespace(name=PoolName.KV, keys=["p0"])])
        with self.assertRaises(UncertainCopyError):
            linker.offload([SimpleNamespace(name=PoolName.KV, keys=["p0"])])
        with self.assertRaises(UncertainCopyError):
            linker.offload_sync([SimpleNamespace(name=PoolName.KV, keys=["p0"])])
        with self.assertRaises(UncertainCopyError):
            linker.offload_async_evict([SimpleNamespace(name=PoolName.KV, keys=["p0"])])
        with self.assertRaises(UncertainCopyError):
            linker.start_layer_wise_loading()

        # 2) _prefetch_fanout_peer on FAILED_UNCERTAIN: does NOT ACK and resolves Future with UncertainCopyError.
        peer = _prefetch_linker([], read_state=ReadState.FAILED_UNCERTAIN)
        peer.tp_rank = 1
        peer._fanout_items = [(0, 128)]
        peer._fanout_regions = [SimpleNamespace(region_id="src-region")]
        acks = []
        digest = EGMDirectLinker._fanout_plan_digest(by_name)
        peer._fanout = SimpleNamespace(
            fetch=lambda seq, timeout: {
                "ok": True,
                "src_pages": [[0]],
                "digest": digest,
            },
            ack=lambda seq, peer_rank=None: acks.append((seq, peer_rank)) or True,
        )
        peer_fut = Future()
        peer_fut.set_running_or_notify_cancel()
        peer._run_prefetch_task(
            peer_fut,
            by_name,
            SimpleNamespace(synchronize=lambda: None),
            time.perf_counter(),
            seq=5,
        )
        self.assertEqual(acks, [])
        self.assertTrue(peer_fut.done())
        self.assertIsInstance(peer_fut.exception(), UncertainCopyError)
        self.assertTrue(peer._fail_stopped.is_set())

        # 3) _load_batch on FAILED_UNCERTAIN: keeps leases pinned and raises _UncertainCopy.
        lw_calls = []
        lw, pending = _load_linker(lw_calls, overlap=False)
        lw.layer_done_counter = egm_linker._TimedCounter(lw.num_layers)
        lw.reader = SimpleNamespace(
            read=lambda groups: lw_calls.append("copy") or "batch",
            wait_group=lambda batch, idx: SimpleNamespace(
                groups_done=0,
                state=ReadState.FAILED_UNCERTAIN,
                error="stream hung",
            ),
        )
        lw._finish_batch = lambda batch: SimpleNamespace(
            state=ReadState.FAILED_UNCERTAIN, error="stream hung"
        )
        with self.assertRaises(_UncertainCopy):
            lw._load_batch(0, pending, _Ready(lw_calls), time.perf_counter())
        self.assertNotIn("release", lw_calls)
        self.assertTrue(lw._fail_stopped.is_set())
        self.assertIsNotNone(lw.layer_done_counter.uncertain_error)

    def test_write_enqueue_undrained_error_quarantines_reservation(self):
        linker = _linker(["a"])
        linker._write_groups = lambda region, rows, offsets: ["wg"]

        aborts = []

        class _WriteClient:
            store_id = "a"
            epoch = "e0"
            region = SimpleNamespace(region_id="r0")

            def alloc(self, keys, size, evict=False):
                return ("tok-1", [0] * len(keys), time.monotonic() + 100.0)

            def abort(self, token, quarantine=False):
                aborts.append((token, quarantine))

            def commit(self, token):
                raise AssertionError("must not commit on write failure")

        client = _WriteClient()
        linker.stores = _FakeStores([client])

        err = RuntimeError("cuda launch failed")
        err.add_note("reader stream did not drain after failure")
        linker.reader = SimpleNamespace(write=lambda groups: (_ for _ in ()).throw(err))

        with self.assertRaises(_UncertainCopy):
            linker._write_to(
                client,
                ["k0"],
                np.zeros((1, 1), dtype=np.uint64),
                np.array([True], dtype=bool),
                evict=False,
            )
        self.assertEqual(aborts, [("tok-1", True)])
        self.assertTrue(linker._fail_stopped.is_set())

        # _offload_loop resolves the eviction Future with UncertainCopyError so callers
        # neither free slots nor hang in drain_all_eviction_offloads.
        evict_linker = _linker(["a"])
        evict_linker._bind_cuda_device = lambda: None
        evict_linker._offload_one = lambda *a, **kw: (_ for _ in ()).throw(
            _UncertainCopy("undrained write")
        )
        fut = Future()
        fut.set_running_or_notify_cancel()
        evict_linker.offload_queue = Queue()
        evict_linker.offload_queue.put(
            egm_linker._EvictOffload(
                {PoolName.KV: SimpleNamespace(keys=["k0"])},
                None,
                time.perf_counter(),
                fut,
            )
        )
        evict_linker.offload_queue.put(None)
        evict_linker._offload_loop()
        self.assertTrue(fut.done())
        self.assertIsInstance(fut.exception(), UncertainCopyError)
        self.assertTrue(evict_linker.fail_stopped)

    def test_fanout_peer_rejects_mismatched_plan_digest_without_copy_or_ack(self):
        linker = _prefetch_linker([])
        linker.tp_rank = 1
        linker._fanout_items = [(0, 128)]
        linker._fanout_regions = [SimpleNamespace(region_id="src-region")]
        acks = []
        aborts = []
        reads = []
        owner_by_name = {PoolName.KV: SimpleNamespace(keys=["reqA-p0"])}
        peer_by_name = {PoolName.KV: SimpleNamespace(keys=["reqB-p0"])}
        linker._fanout = SimpleNamespace(
            fetch=lambda seq, timeout: {
                "ok": True,
                "src_pages": [[0]],
                "digest": EGMDirectLinker._fanout_plan_digest(owner_by_name),
            },
            ack=lambda seq, peer_rank=None: acks.append((seq, peer_rank)) or True,
            abort=lambda seq, peer_rank=None: aborts.append((seq, peer_rank)) or True,
        )
        linker.reader = SimpleNamespace(read=lambda groups: reads.append(groups))
        fut = Future()
        fut.set_running_or_notify_cancel()
        linker._prefetch_fanout_peer(
            fut,
            peer_by_name,
            SimpleNamespace(synchronize=lambda: None),
            time.perf_counter(),
            seq=2,
        )
        self.assertFalse(fut.result(timeout=1))
        self.assertEqual(reads, [])
        self.assertEqual(acks, [])
        self.assertEqual(aborts, [(2, 1)])

    def test_fanout_owner_aborts_seq_when_submit_fails_after_allocating_seq(self):
        linker = _prefetch_linker([])
        linker.tp_rank = 0
        linker.replica_owner_rank = 0
        published = []
        linker._fanout = SimpleNamespace(
            publish=lambda seq, ok, pages, digest=b"": published.append(
                (seq, ok, pages, digest)
            ),
            wait_acks=lambda seq, expected, timeout: False,
        )
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers, **kw: []
        )
        self.assertIsNone(
            linker.prefetch([SimpleNamespace(name=PoolName.KV, keys=["p0"])])
        )
        self.assertEqual(linker._fanout_seq, 1)
        self.assertEqual(published, [(0, False, None, b"")])

    def test_hnd_mha_pool_rejected_and_nhd_mha_pool_accepted(self):
        hnd_pool = _real_mha_pool(
            total_kv_heads=2, head_num=1, page_size=16, kv_cache_layout="hnd"
        )
        with self.assertRaisesRegex(ValueError, "requires NHD layout"):
            _construct_linker(["a"], kvcache=hnd_pool)

        nhd_pool = _real_mha_pool(
            total_kv_heads=2, head_num=1, page_size=16, kv_cache_layout="nhd"
        )
        linker = _construct_linker(["a"], kvcache=nhd_pool)
        self.assertEqual(linker.page_size, 1)

    def test_broadcast_passes_kv_sharded_and_only_runs_in_layer_wise_mode(self):
        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_rank", return_value=0),
            patch.object(torch.distributed, "get_world_size", return_value=2),
            patch.object(
                egm_linker.LinkerMLADedupBroadcaster,
                "build",
                autospec=True,
                return_value=SimpleNamespace(is_src=True, destroy=lambda: None),
            ) as build_mock,
        ):
            lw = _construct_linker(
                ["a"],
                rank_replicated=True,
                load_mode="layer_wise",
                extra_overrides={"broadcast": True},
            )
            self.assertIsNotNone(lw.broadcaster)
            build_mock.assert_called_once()
            self.assertIn("kv_sharded", build_mock.call_args.kwargs)
            self.assertFalse(build_mock.call_args.kwargs["kv_sharded"])

            build_mock.reset_mock()
            pf = _construct_linker(
                ["a"],
                rank_replicated=True,
                load_mode="prefetch",
                extra_overrides={"broadcast": True},
            )
            self.assertIsNone(pf.broadcaster)
            build_mock.assert_not_called()

    def test_prefetch_worker_resolves_future_even_if_audit_raises(self):
        from concurrent.futures import ThreadPoolExecutor

        linker = _prefetch_linker([])
        linker._prefetch_pool = ThreadPoolExecutor(max_workers=1)
        linker._audit = lambda op, **fields: (_ for _ in ()).throw(OSError("disk full"))
        try:
            fut = linker.prefetch([SimpleNamespace(name=PoolName.KV, keys=["p0"])])
            self.assertFalse(fut.result(timeout=2))
        finally:
            linker._prefetch_pool.shutdown(wait=True)

    def test_pin_on_lookup_with_reuse_false_tracks_and_releases_leases(self):
        a = _TrackingClient("a")
        b = _TrackingClient("b")
        c = _TrackingClient("c", fail=True)
        d = _TrackingClient("d")
        linker = _linker(["a"], clients=[a, b, c, d])
        linker.reuse_lookup_lease = False
        linker._release_quietly = lambda client, token: client.release(token)
        # Store d is past failing store c at pos 1 -> d's lease is released immediately.
        got = linker._lease_prefix("r1", ["p0", "p1", "p2"], ["a", "c", "d"])
        self.assertEqual(got, ["a"])
        self.assertEqual(d.released, ["d-1"])
        self.assertEqual(a.released, [])
        # Canceling r1 releases a's tracked lookup lease even when reuse_lookup_lease=False.
        linker.pending_loads["r1"] = "dummy"
        self.assertTrue(linker.cancel_queued_load("r1"))
        self.assertEqual(a.released, ["a-1"])

        # Fresh load-time acquire also releases the prior lookup lease after re-acquiring.
        calls = []
        lw, _ = _load_linker(calls, overlap=False)
        lw.stores = _FakeStores([b])
        lw.reuse_lookup_lease = False
        lw._release_quietly = lambda client, token: (
            client.release(token)
            if isinstance(client, _TrackingClient)
            else calls.append("release")
        )
        lw._lease_prefix("r2", ["p0"], ["b"])
        pending = {"r2": {PoolName.KV: SimpleNamespace(keys=["p0"])}}
        lw._load_batch(0, pending, _Ready(calls), time.perf_counter())
        self.assertIn("pin", calls)
        self.assertEqual(b.released, ["b-1"])

    def test_sync_members_retires_disappeared_dynamic_store_only(self):
        linker = _linker(["static-a"])
        static_client = SimpleNamespace(
            store_id="static-a", epoch="e0", region=None, close=Mock()
        )
        dyn_client = SimpleNamespace(
            store_id="dyn-b", epoch="e0", region=None, close=Mock()
        )
        linker.stores = egm_linker._Stores()
        linker.stores.install(static_client)
        linker.stores.install(dyn_client)
        linker._static_store_ids = frozenset({"static-a"})
        linker._member_retire_misses = 2
        linker.master = SimpleNamespace(rpc=lambda op: [])

        # Hold dynamic client across retirement to verify deferred close until unhold.
        held = linker.stores.hold("dyn-b")
        linker._sync_members()
        self.assertIsNotNone(linker.stores.get("dyn-b"))
        linker._sync_members()
        self.assertIsNone(linker.stores.get("dyn-b"))
        self.assertIsNotNone(linker.stores.get("static-a"))
        dyn_client.close.assert_not_called()
        linker.stores.unhold(held)
        dyn_client.close.assert_called_once()
        static_client.close.assert_not_called()

    def test_config_validation_rejects_invalid_types_and_bounds(self):
        bad_configs = [
            {"stores": "tcp://127.0.0.1:1", "namespace": "ns"},
            {"stores": ["a"], "namespace": "ns", "write_store": -1},
            {"stores": ["a"], "namespace": "ns", "write_store": 1},
            {"stores": ["a"], "namespace": "ns", "write_stores": [5]},
            {"stores": ["a"], "namespace": "ns", "layers_per_group": 0},
            {"stores": ["a"], "namespace": "ns", "layers_per_group": -2},
            {"stores": ["a"], "namespace": "ns", "touch_gate": "bogus"},
            {"stores": ["a"], "namespace": "ns", "touch_gate": 1.5},
            {"stores": ["a"], "namespace": "ns", "read_only": "false"},
            {"stores": ["a"], "namespace": "ns", "refresh_s": float("nan")},
            {"stores": ["a"], "namespace": "ns", "fanout_timeout_s": 0},
            {"stores": ["a"], "namespace": "ns", "master_protocol": "xml"},
        ]
        for cfg in bad_configs:
            with self.subTest(cfg=cfg):
                with self.assertRaises(ValueError):
                    egm_linker._parse_egm_config(cfg)

    def test_partial_init_failure_rolls_back_connected_stores_and_reader(self):
        first_store = SimpleNamespace(
            store_id="s0",
            epoch="e0",
            evicting=False,
            host="localhost",
            numa=0,
            region=None,
            close=Mock(),
        )
        reader_mock = SimpleNamespace(close=Mock())
        connect_calls = 0

        def connect_side_effect(addr):
            nonlocal connect_calls
            connect_calls += 1
            if connect_calls == 1:
                return first_store
            raise ConnectionError("store 1 unreachable")

        entry = SimpleNamespace(
            name=PoolName.KV,
            indices_from_pool=PoolName.KV,
            device_pool=None,
            placement=None,
            packed=True,
            components=[0],
            buffer_meta=[[(0, 128, 128)]],
            kv_buffer=[
                SimpleNamespace(
                    nbytes=256,
                    dtype=torch.uint8,
                    shape=(2, 128),
                    device=SimpleNamespace(index=0),
                )
            ],
            layer_mapping={0: 0},
        )
        pool_group = SimpleNamespace(
            entry_map={PoolName.KV: entry},
            entries=[entry],
            num_layers=1,
            rank_replicated=True,
        )
        params = SimpleNamespace(
            page_size=1,
            pp_size=1,
            attn_cp_size=1,
            attn_tp_cache_group=None,
            tp_cache_group=None,
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: None),
        )
        with (
            patch.object(
                egm_linker, "resolve_hybrid_device_pool_group", return_value=pool_group
            ),
            patch.object(egm_linker, "KvPeerReader", return_value=reader_mock),
            patch.object(EGMDirectLinker, "_connect", side_effect=connect_side_effect),
        ):
            with self.assertRaises(ConnectionError):
                EGMDirectLinker(
                    SimpleNamespace(),
                    params,
                    components=set(),
                    extra_config={"stores": ["s0", "s1"], "namespace": "test-ns"},
                )
        first_store.close.assert_called_once()
        reader_mock.close.assert_called_once()

    def test_read_enqueue_undrained_error_preserves_leases_and_skips_fanout_ack(self):
        err = RuntimeError("cuda launch failed after partial enqueue")
        err.add_note("reader stream did not drain after failure")
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0"])}

        # 1) _prefetch_one: keeps leases pinned and fails Future with UncertainCopyError.
        calls = []
        linker = _prefetch_linker(calls)
        linker.reader = SimpleNamespace(read=lambda groups: (_ for _ in ()).throw(err))
        fut = Future()
        fut.set_running_or_notify_cancel()
        linker._run_prefetch_task(
            fut, by_name, SimpleNamespace(synchronize=lambda: None), time.perf_counter()
        )
        self.assertNotIn("release", calls)
        self.assertTrue(fut.done())
        self.assertIsInstance(fut.exception(), UncertainCopyError)
        self.assertTrue(linker.fail_stopped)

        # 2) _prefetch_fanout_src: keeps leases pinned, publishes ok=False tombstone, fails Future.
        src_calls = []
        src = _prefetch_linker(src_calls)
        src.tp_rank = 0
        src.replica_owner_rank = 0
        src.replica_group_size = 2
        src.reader = SimpleNamespace(read=lambda groups: (_ for _ in ()).throw(err))
        published = []
        src._fanout = SimpleNamespace(
            publish=lambda seq, ok, pages, digest=b"": published.append((seq, ok)),
            wait_acks=lambda seq, expected, timeout: False,
        )
        src_fut = Future()
        src_fut.set_running_or_notify_cancel()
        src._run_prefetch_task(
            src_fut,
            by_name,
            SimpleNamespace(synchronize=lambda: None),
            time.perf_counter(),
            seq=3,
        )
        self.assertNotIn("release", src_calls)
        self.assertEqual(published, [(3, False)])
        self.assertIsInstance(src_fut.exception(), UncertainCopyError)
        self.assertTrue(src.fail_stopped)

        # 3) _prefetch_fanout_peer: does NOT ACK and fails Future with UncertainCopyError.
        peer = _prefetch_linker([])
        peer.tp_rank = 1
        peer._fanout_items = [(0, 128)]
        peer._fanout_regions = [SimpleNamespace(region_id="src-region")]
        peer.reader = SimpleNamespace(read=lambda groups: (_ for _ in ()).throw(err))
        acks = []
        peer._fanout = SimpleNamespace(
            fetch=lambda seq, timeout: {
                "ok": True,
                "src_pages": [[0]],
                "digest": EGMDirectLinker._fanout_plan_digest(by_name),
            },
            ack=lambda seq, peer_rank=None: acks.append((seq, peer_rank)) or True,
        )
        peer_fut = Future()
        peer_fut.set_running_or_notify_cancel()
        peer._run_prefetch_task(
            peer_fut,
            by_name,
            SimpleNamespace(synchronize=lambda: None),
            time.perf_counter(),
            seq=4,
        )
        self.assertEqual(acks, [])
        self.assertIsInstance(peer_fut.exception(), UncertainCopyError)
        self.assertTrue(peer.fail_stopped)

        # 4) _load_batch: keeps leases pinned and raises _UncertainCopy.
        lw_calls = []
        lw, pending = _load_linker(lw_calls, overlap=False)
        lw.layer_done_counter = egm_linker._TimedCounter(lw.num_layers)
        lw.reader = SimpleNamespace(read=lambda groups: (_ for _ in ()).throw(err))
        with self.assertRaises(_UncertainCopy):
            lw._load_batch(0, pending, _Ready(lw_calls), time.perf_counter())
        self.assertNotIn("release", lw_calls)
        self.assertTrue(lw.fail_stopped)

    def test_finish_batch_drain_or_release_error_marks_uncertain(self):
        calls = []
        linker = _prefetch_linker(calls)
        linker.reader = SimpleNamespace(
            read=lambda groups: "batch",
            wait=lambda batch: SimpleNamespace(state=ReadState.SUCCESS, error=None),
            release=lambda batch: (_ for _ in ()).throw(RuntimeError("release busy")),
        )
        linker._finish_batch = EGMDirectLinker._finish_batch.__get__(
            linker, EGMDirectLinker
        )
        fut = Future()
        fut.set_running_or_notify_cancel()
        by_name = {PoolName.KV: SimpleNamespace(keys=["p0"])}
        linker._run_prefetch_task(
            fut, by_name, SimpleNamespace(synchronize=lambda: None), time.perf_counter()
        )
        self.assertNotIn("release", calls)
        self.assertIsInstance(fut.exception(), UncertainCopyError)
        self.assertTrue(linker.fail_stopped)

    def test_write_abort_error_preserves_uncertain_and_normal_offload_propagates(self):
        linker = _linker(["a"])
        linker._write_groups = lambda region, rows, offsets: ["wg"]

        class _BrokenAbortClient:
            store_id = "a"
            epoch = "e0"
            region = SimpleNamespace(region_id="r0")

            def alloc(self, keys, size, evict=False):
                return ("tok-1", [0] * len(keys), time.monotonic() + 100.0)

            def abort(self, token, quarantine=False):
                raise ConnectionError("store disconnected during quarantine abort")

            def commit(self, token):
                raise AssertionError("must not commit on uncertain write")

        client = _BrokenAbortClient()
        linker.stores = _FakeStores([client])
        linker.reader = SimpleNamespace(
            write=lambda groups: (_ for _ in ()).throw(RuntimeError("stream hung"))
        )
        with self.assertRaises(_UncertainCopy):
            linker._write_to(
                client,
                ["k0"],
                np.zeros((1, 1), dtype=np.uint64),
                np.array([True], dtype=bool),
                evict=False,
            )
        self.assertTrue(linker.fail_stopped)

        # Normal write-through offload in _offload_loop must propagate UncertainCopyError via pop_completed_offload.
        wt = _linker(["a"])
        wt._bind_cuda_device = lambda: None
        wt._offload_one = lambda *a, **kw: (_ for _ in ()).throw(
            _UncertainCopy("undrained write-through copy")
        )
        wt.offload_queue = Queue()
        wt.offload_results = Queue()
        wt.offload_queue.put(
            ({PoolName.KV: SimpleNamespace(keys=["k0"])}, None, time.perf_counter())
        )
        wt.offload_queue.put(None)
        wt._offload_loop()
        self.assertTrue(wt.fail_stopped)
        with self.assertRaises(UncertainCopyError):
            wt.pop_completed_offload()

    def test_layer_wise_load_rejects_failed_drained_even_when_all_groups_done(self):
        lw_calls = []
        lw, pending = _load_linker(lw_calls, overlap=False)
        lw.layer_done_counter = egm_linker._TimedCounter(lw.num_layers)
        lw.reader = SimpleNamespace(
            read=lambda groups: lw_calls.append("copy") or "batch",
            wait_group=lambda batch, idx: SimpleNamespace(
                groups_done=idx + 1,
                state=ReadState.FAILED_DRAINED,
                error="late stream sync error",
            ),
        )
        lw._finish_batch = lambda batch: SimpleNamespace(
            state=ReadState.FAILED_DRAINED, error="late stream sync error"
        )
        with self.assertRaisesRegex(RuntimeError, "FAILED_DRAINED"):
            lw._load_batch(0, pending, _Ready(lw_calls), time.perf_counter())
        self.assertIn("release", lw_calls)
        self.assertFalse(lw.fail_stopped)

    def test_offload_sync_records_cuda_fence_when_wait_ready_false(self):
        linker = _linker(["a"])
        linker.read_only = False
        linker.offload_owner = True
        linker.freeze_gc_once = lambda: None
        fence_recorded = []
        linker.record_transfer_ready = lambda: fence_recorded.append("ready") or "event"
        seen_ready = []
        linker._offload_one = lambda by_name, ready, queued, sync=False, evict=False: (
            seen_ready.append(ready) or True
        )
        cuda_like = SimpleNamespace(is_cuda=True)
        transfer = SimpleNamespace(
            name=PoolName.KV,
            keys=["k0"],
            host_indices=cuda_like,
            device_indices=None,
        )
        linker.pool_group = SimpleNamespace(
            resolve_transfers=lambda transfers, **kw: [transfer]
        )
        linker.pools = {PoolName.KV: object()}
        self.assertTrue(linker.offload_sync([transfer], wait_ready=False))
        self.assertEqual(fence_recorded, ["ready"])
        self.assertEqual(seen_ready, ["event"])

    def test_fanout_tombstone_immediate_negative_fetch_and_peer_abort_wakes_wait_acks(
        self,
    ):
        from sglang.srt.mem_cache.storage.egm_store._fanout import (
            _FanoutClient,
            _FanoutCoordinator,
        )

        coordinator = _FanoutCoordinator(expected_peers=[1, 2])
        client = _FanoutClient(coordinator.path)
        try:
            # Unexpected peer rank is rejected.
            with self.assertRaises(ValueError):
                coordinator.ack(1, 3)

            # Owner publishes failure and drains wait_acks(0); late peer still gets immediate ok=False tombstone.
            coordinator.publish(10, False, None, digest=b"d10")
            self.assertTrue(coordinator.wait_acks(10, 0, timeout=0.0))
            t0 = time.monotonic()
            resp = client.fetch(10, timeout=5.0)
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertEqual(resp, {"ok": False, "src_pages": None, "digest": b"d10"})

            # Peer abort immediately wakes owner's wait_acks returning False without waiting full timeout.
            coordinator.publish(11, True, [[0]], digest=b"d11")
            wait_result = []

            def wait_owner():
                wait_result.append(coordinator.wait_acks(11, 2, timeout=5.0))

            t = threading.Thread(target=wait_owner)
            t.start()
            time.sleep(0.05)
            t0 = time.monotonic()
            self.assertTrue(client.abort(11, 1))
            t.join(timeout=2.0)
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertEqual(wait_result, [False])
        finally:
            client.close()
            coordinator.close()

    def test_config_validation_r4_hardening(self):
        base = {"stores": ["/tmp/s0.sock"], "namespace": "ns"}
        with self.assertRaises(ValueError):
            egm_linker._parse_egm_config({**base, "copy_mode": "pull"})
        with self.assertRaises(ValueError):
            egm_linker._parse_egm_config({**base, "store_path": "/tmp/s1.sock"})
        with self.assertRaises(ValueError):
            egm_linker._parse_egm_config(
                {"stores": ["/tmp/s0.sock", "/tmp/s0.sock"], "namespace": "ns"}
            )
        with self.assertRaises(ValueError):
            egm_linker._parse_egm_config(
                {
                    "stores": ["/tmp/s0.sock", "/tmp/s1.sock"],
                    "write_stores": [0, 0],
                    "namespace": "ns",
                }
            )
        with self.assertRaises(ValueError):
            egm_linker._parse_egm_config({**base, "lease_ttl_ms": 0.5})
        with self.assertRaises(ValueError):
            egm_linker._parse_egm_config({**base, "lease_ttl_ms": MAX_TTL_MS + 1})
        with self.assertRaises(ValueError):
            egm_linker._parse_egm_config({**base, "audit_path": 1})
        with self.assertRaises(ValueError):
            egm_linker._parse_egm_config({**base, "fault_dir": ""})
        with self.assertRaises(ValueError):
            egm_linker._parse_egm_config({**base, "secret_file": False})

    def test_wrapper_uncertain_future_supernode_forwarding_and_sync_leased_prefix(self):
        # 1) SupernodeLinker forwards release_lookup_lease and cancel_queued_load to fallbacks.
        released = []
        cancelled = []
        fallback = SimpleNamespace(
            release_lookup_lease=lambda rid: released.append(rid),
            cancel_queued_load=lambda rid: cancelled.append(rid) or True,
            fail_stopped=False,
        )
        sn = SupernodeLinker.__new__(SupernodeLinker)
        sn.fallback_linkers = [fallback]
        sn.release_lookup_lease("r1")
        self.assertTrue(sn.cancel_queued_load("r2"))
        self.assertEqual(released, ["r1", "r2"])
        self.assertEqual(cancelled, ["r2"])

        # 2) UnifiedCacheLinkerWrapper._sync_leased_prefix always enters all-reduce even if re-lookup raises.
        reduced = []
        wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
        wrapper.metrics = None
        wrapper.cache_linker = SimpleNamespace(
            release_lookup_lease=lambda rid: released.append(f"sync:{rid}"),
            wants_prefix_touch=False,
            fail_stopped=True,
            close=lambda: None,
        )
        wrapper.cache = SimpleNamespace(
            _all_reduce_attn_groups=lambda t, op: reduced.append(t.tolist()),
            _apply_eviction_result=Mock(),
            dec_lock_ref=Mock(),
            tree_core=SimpleNamespace(enable_external_cache_linker=True),
            prefetch_rejected_tokens_by_reqid={},
        )
        wrapper._lease_agreed_prefix = lambda **kw: (_ for _ in ()).throw(
            RuntimeError("re-lookup RPC error")
        )
        self.assertEqual(
            wrapper._sync_leased_prefix(
                rid="r3", hashes=["h0", "h1"], restorable=[2], pages=1
            ),
            0,
        )
        self.assertEqual(reduced, [0])
        self.assertIn("sync:r3", released)

        # 3) Uncertain prefetch Future: _load_progress encodes (1, -1) without
        #    raising before all-reduce; check_prefetch_events reduces first and
        #    then raises UncertainCopyError without running ABORT on any rank.
        from collections import deque

        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle

        unc_fut: Future[bool] = Future()
        unc_fut.set_exception(UncertainCopyError("dma hung"))
        req = CacheRequestHandle(rid="r4", attempt_id=0)
        state = _ExternalCachePrefetch(
            req=req,
            key=list(range(16)),
            hashes=["h0"],
            device_hit_len=0,
            anchor_node_id=0,
            anchor_lock=None,
            lookup_future=None,
            load_future=unc_fut,
            component_transfers=[],
        )
        self.assertEqual(UnifiedCacheLinkerWrapper._load_progress(state), (1, -1))
        wrapper.prefetches = {req: state}
        wrapper.pending_publications = deque()
        wrapper.prefetch_async_lookup = False
        wrapper._update_load = Mock()
        reduced.clear()
        with self.assertRaises(UncertainCopyError):
            wrapper.check_prefetch_events()
        self.assertEqual(reduced, [[[1, -1]]])
        wrapper._update_load.assert_not_called()
        self.assertNotIn("sync:r4", released)
        self.assertNotIn(req, wrapper.prefetches)

        # Healthy peer rank observing MIN-reduced landed=-1 also skips ABORT and
        # raises UncertainCopyError in lockstep after the all-reduce.
        ok_fut: Future[bool] = Future()
        ok_fut.set_result(True)
        req_peer = CacheRequestHandle(rid="r4-peer", attempt_id=0)
        peer_state = _ExternalCachePrefetch(
            req=req_peer,
            key=list(range(16)),
            hashes=["h0"],
            device_hit_len=0,
            anchor_node_id=0,
            anchor_lock=None,
            lookup_future=None,
            load_future=ok_fut,
            component_transfers=[],
        )
        wrapper.prefetches = {req_peer: peer_state}

        def _min_with_peer_uncertain(t, op):
            reduced.append(t.tolist())
            t[..., 1] = -1

        wrapper.cache._all_reduce_attn_groups = _min_with_peer_uncertain
        with self.assertRaises(UncertainCopyError):
            wrapper.check_prefetch_events()
        wrapper._update_load.assert_not_called()
        self.assertNotIn(req_peer, wrapper.prefetches)
        wrapper.cache._all_reduce_attn_groups = lambda t, op: reduced.append(t.tolist())

        # 4) Uncertain eviction Future: drain_all raises without applying eviction results;
        #    reset() and close() drain with allow_uncertain=True without hanging or freeing slots.
        evict_fut: Future[bool] = Future()
        evict_fut.set_exception(UncertainCopyError("write hung"))
        entry = _PendingEvictionOffload(
            seq=1,
            futures=[evict_fut],
            evicted_keys=["k0"],
            results=["evict_res"],
            touch_keys=[],
            tokens=16,
            queued_at=time.perf_counter(),
            evict_gen=1,
        )

        wrapper.pending_eviction_offloads = deque([entry])
        wrapper._local_finalized_evict_seq = 0
        wrapper._write_back_inflight_ready = {}
        wrapper._write_back_skip_keys = set()
        wrapper._next_evict_offload_seq = 1
        wrapper._committed_evict_offload_seq = 0
        wrapper.hit_markers = {}
        wrapper.inflight_load_rids = []
        wrapper.rejected_pp_loads = set()
        wrapper.private_load_indices = {}
        wrapper.inflight_load_index = -1
        wrapper.pp_offload_store = None
        wrapper.acked_offloads = []
        wrapper.pending_publications = deque()
        wrapper.pending_offloads = deque()
        wrapper.saved_write_through_threshold = 0
        wrapper.cache_linker.reset = Mock()
        with self.assertRaises(UncertainCopyError):
            wrapper.drain_all_eviction_offloads()
        wrapper.cache._apply_eviction_result.assert_not_called()

        # Re-queue and verify reset() and close() both drain with allow_uncertain=True
        # and keep slots pinned, and release_request skips release_lookup_lease while fail_stopped.
        wrapper.pending_eviction_offloads = deque([entry])
        wrapper.reset()
        wrapper.cache._apply_eviction_result.assert_not_called()
        wrapper.cache_linker.reset.assert_called_once()

        wrapper.pending_eviction_offloads = deque([entry])
        wrapper.close()
        wrapper.cache._apply_eviction_result.assert_not_called()

        released.clear()
        wrapper.release_request(CacheRequestHandle(rid="r5", attempt_id=0))
        self.assertEqual(released, [])

    def test_finish_loads_and_eviction_step_fold_uncertain_into_all_reduce(self):
        # 1) finish_loads folds UncertainCopyError from finish_layer_wise_loading
        #    into the MIN all-reduce instead of raising before collective.
        reduced = []
        wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
        wrapper.metrics = None
        wrapper.inflight_load_rids = ["r1"]
        wrapper.inflight_load_index = 7
        wrapper.rejected_pp_loads = set()
        wrapper.private_load_indices = {"r1": [1, 2, 3]}
        wrapper.cache_linker = SimpleNamespace(
            finish_layer_wise_loading=Mock(side_effect=UncertainCopyError("lw hung")),
            layer_done_counter=None,
            fail_stopped=True,
        )
        wrapper.cache = SimpleNamespace(
            _all_reduce_attn_groups=lambda t, op: reduced.append(t.tolist()),
        )
        with self.assertRaises(UncertainCopyError):
            wrapper.finish_loads()
        self.assertEqual(reduced, [[-1]])
        self.assertEqual(wrapper.private_load_indices, {})

        # Healthy peer rank also raises UncertainCopyError after MIN reduces to -1.
        reduced.clear()
        wrapper.inflight_load_rids = ["r1"]
        wrapper.inflight_load_index = 7
        wrapper.private_load_indices = {"r1": [1, 2, 3]}
        wrapper.cache_linker = SimpleNamespace(
            finish_layer_wise_loading=Mock(return_value=True),
            layer_done_counter=None,
            fail_stopped=False,
        )

        def _peer_min_neg(t, op):
            reduced.append(t.tolist())
            t.fill_(-1)

        wrapper.cache._all_reduce_attn_groups = _peer_min_neg
        with self.assertRaises(UncertainCopyError):
            wrapper.finish_loads()
        self.assertEqual(reduced, [[1]])
        self.assertEqual(wrapper.private_load_indices, {})

        # 2) _step_linker_write_back_evictions folds uncertain eviction offload
        #    into state_t[0]=-1 so all TP ranks exit before post_t all-reduce.
        from collections import deque

        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        evict_fut: Future[bool] = Future()
        evict_fut.set_exception(UncertainCopyError("evict hung"))
        entry = _PendingEvictionOffload(
            seq=2,
            futures=[evict_fut],
            evicted_keys=["k0"],
            results=["evict_res"],
            touch_keys=[],
            tokens=16,
            queued_at=time.perf_counter(),
            evict_gen=1,
        )
        evict_wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
        evict_wrapper.metrics = None
        evict_wrapper.cache_linker = SimpleNamespace(
            fail_stopped=True, wants_prefix_touch=False
        )
        evict_wrapper.pending_eviction_offloads = deque([entry])
        evict_wrapper._local_finalized_evict_seq = 0
        evict_wrapper._committed_evict_offload_seq = 0
        evict_wrapper.cache = SimpleNamespace(_apply_eviction_result=Mock())

        calls = []
        fake_cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        fake_cache.linker = evict_wrapper
        fake_cache._pool_available = lambda ct: 64
        fake_cache.full_evictable_size = lambda: 64
        fake_cache._all_reduce_attn_groups = lambda t, op: calls.append(t.tolist())
        with self.assertRaises(UncertainCopyError):
            fake_cache._step_linker_write_back_evictions()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], -1)
        evict_wrapper.cache._apply_eviction_result.assert_not_called()

        # 3) _start_prefetch fast-rejection path folds submit_fn UncertainCopyError
        #    into accepted[0]=-1 and raises after collective without ABORT.
        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle

        start_wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
        start_wrapper.metrics = None
        start_wrapper.cache_linker = SimpleNamespace(
            fail_stopped=False,
            release_lookup_lease=Mock(),
        )
        start_calls = []
        start_wrapper.cache = SimpleNamespace(
            page_size=16,
            _all_reduce_attn_groups=lambda t, op: start_calls.append(t.tolist()),
            prefetch_rejected_tokens_by_reqid={},
            dec_lock_ref=Mock(),
        )
        start_wrapper._components = []
        start_wrapper._prefetch_pre_evict_consensus = lambda can_load, pages: (
            True,
            True,
        )
        start_wrapper._update_load = Mock()
        req = CacheRequestHandle(rid="r-start", attempt_id=0)
        st = _ExternalCachePrefetch(
            req=req,
            key=list(range(16)),
            hashes=["h0"],
            device_hit_len=0,
            anchor_node_id=0,
            anchor_lock=None,
            lookup_future=None,
            load_future=None,
            component_transfers=[],
        )
        start_wrapper.prefetches = {req: st}
        unc_submit_fut: Future[bool] = Future()
        unc_submit_fut.set_exception(UncertainCopyError("immediate uncertain"))
        with self.assertRaises(UncertainCopyError):
            start_wrapper._start_prefetch_load(
                req, st, 1, [1], submit=lambda transfers: unc_submit_fut
            )
        self.assertEqual(start_calls[-1][0], -1)
        start_wrapper._update_load.assert_not_called()
        start_wrapper.cache_linker.release_lookup_lease.assert_not_called()

    def test_supernode_composite_futures_and_sync_eviction_propagate_uncertain(self):
        from sglang.srt.mem_cache.storage.supernode.linker import (
            _cascade_on_failure,
            _join_transfers,
        )
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        # 1) _cascade_on_failure propagates UncertainCopyError from backup.
        primary_fail: Future[bool] = Future()
        primary_fail.set_result(False)
        backup_unc: Future[bool] = Future()
        backup_unc.set_exception(UncertainCopyError("backup dma hung"))
        cascaded = _cascade_on_failure(primary_fail, lambda: backup_unc)
        with self.assertRaises(UncertainCopyError):
            cascaded.result(timeout=1.0)

        # 2) _cascade_on_failure propagates primary UncertainCopyError WITHOUT launching backup.
        primary_unc: Future[bool] = Future()
        primary_unc.set_exception(UncertainCopyError("primary dma hung"))
        backup_fn = Mock()
        cascaded2 = _cascade_on_failure(primary_unc, backup_fn)
        with self.assertRaises(UncertainCopyError):
            cascaded2.result(timeout=1.0)
        backup_fn.assert_not_called()

        # 3) _join_transfers waits for all children and propagates UncertainCopyError.
        child_ok: Future[bool] = Future()
        child_unc: Future[bool] = Future()
        joined = _join_transfers(child_ok, child_unc)
        child_unc.set_exception(UncertainCopyError("fallback dma hung"))
        self.assertFalse(joined.done())
        child_ok.set_result(True)
        with self.assertRaises(UncertainCopyError):
            joined.result(timeout=1.0)

        # 4) Sync eviction offload_sync_batch & _flush_linker_write_back_evictions
        #    re-raise UncertainCopyError without freeing evicted source slots.
        fake_cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        fake_cache._apply_eviction_result = Mock()
        unpub = Mock()
        fake_cache.linker = SimpleNamespace(
            offload_sync_batch=Mock(side_effect=UncertainCopyError("sync write hung")),
            unpublishing_evicted_keys=unpub,
        )
        pending = [("prepared_item", ["k0"], "evict_res")]
        with self.assertRaises(UncertainCopyError):
            fake_cache._flush_linker_write_back_evictions(pending)
        fake_cache._apply_eviction_result.assert_not_called()
        unpub.assert_not_called()

        # offload_sync_batch itself must not swallow UncertainCopyError.
        sync_wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
        sync_wrapper.metrics = None
        sync_wrapper._sync_write_back_ready = lambda keys: True
        sync_wrapper._merge_write_back_groups = lambda p: [t for t, _ in p]
        sync_wrapper._record_evict_offload_group = Mock()
        sync_wrapper.cache_linker = SimpleNamespace(
            offload_sync=Mock(side_effect=UncertainCopyError("sync dma hung")),
            wants_prefix_touch=False,
        )
        with self.assertRaises(UncertainCopyError):
            sync_wrapper.offload_sync_batch(
                [([SimpleNamespace(name=PoolName.KV, keys=["k0"])], [])]
            )

    def test_fanout_src_acquire_failure_publishes_negative_and_finish_batch_called_once(
        self,
    ):
        # 1) _prefetch_fanout_src with reuse_lookup_lease=True and _acquire_all raising
        #    must not TypeError on groups=None, must publish ok=False, and resolve False.
        linker = _linker(["a"])
        linker._keys = lambda keys: list(keys)
        linker.reuse_lookup_lease = True
        linker._try_reuse_prefetch_leases = lambda keys: None
        linker._acquire_all = Mock(side_effect=RuntimeError("store unreachable"))
        linker._fanout_plan_digest = lambda by_name: b"d1"
        published = []
        linker._fanout = SimpleNamespace(
            publish=lambda seq, ok, pages, digest=b"": published.append(
                (seq, ok, pages, digest)
            ),
            wait_acks=lambda seq, expected, timeout: False,
        )
        linker.replica_group_size = 2
        linker.fanout_timeout_s = 1.0
        fut: Future[bool] = Future()
        by_name = {
            PoolName.KV: SimpleNamespace(
                keys=["k0"], device_indices=torch.tensor([0, 1], dtype=torch.int64)
            )
        }
        ready = SimpleNamespace(synchronize=lambda: None)
        unc = linker._prefetch_fanout_src(fut, by_name, ready, time.perf_counter(), 9)
        self.assertFalse(unc)
        self.assertFalse(fut.result(timeout=1.0))
        self.assertEqual(published, [(9, False, None, b"d1")])

        # 2) _finish_batch raising _UncertainCopy is never invoked twice in finally.
        finish_calls = []

        def _failing_finish(b):
            finish_calls.append(b)
            raise _UncertainCopy("wait failed")

        linker2 = _linker(["a"])
        linker2._keys = lambda keys: list(keys)
        linker2._one_chunk = None
        linker2.reuse_lookup_lease = False
        fake_client = SimpleNamespace(store_id="s0")
        linker2._acquire_all = lambda keys: [
            (fake_client, [0], "tok", [0], time.monotonic() + 10.0)
        ]
        linker2._release_prefetch_lookup_leases = lambda keys: None
        linker2._entry_rows = lambda bn: np.zeros((1, 1), dtype=np.int64)
        linker2.layout = SimpleNamespace(local_pages=lambda rows: [np.array([0])])
        linker2._read_plan = lambda groups, lp, chunks=None: (["rg"], [0])
        linker2._submit_read = lambda rg: "batch-1"
        linker2._finish_batch = _failing_finish
        linker2._release_quietly = Mock()
        linker2.stores = SimpleNamespace(unhold=Mock())
        fut2: Future[bool] = Future()
        unc2 = linker2._prefetch_one(fut2, by_name, ready, time.perf_counter())
        self.assertTrue(unc2)
        self.assertEqual(finish_calls, ["batch-1"])
        with self.assertRaises(UncertainCopyError):
            fut2.result(timeout=1.0)
        linker2._release_quietly.assert_not_called()

    def test_fanout_coordinator_abort_bounded_and_pre_publish_abort_fails_fast(self):
        from sglang.srt.mem_cache.storage.egm_store._fanout import _FanoutCoordinator

        coord = _FanoutCoordinator(expected_peers=[1, 2])
        try:
            # 1) Late abort after owner timed out must NOT recreate _entries[seq].
            coord.publish(10, True, [[0]], digest=b"dg")
            self.assertFalse(coord.wait_acks(10, expected=2, timeout=0.01))
            self.assertNotIn(10, coord._entries)
            coord.abort(10, 1)
            self.assertEqual(len(coord._entries), 0)
            self.assertIn(10, coord._tombstones)

            # 2) Early abort before owner publish makes peer fetch fail fast and
            #    causes subsequent publish + wait_acks to fail fast.
            coord.abort(11, 1)
            self.assertEqual(len(coord._entries), 0)
            res = coord.fetch(11, timeout=0.5)
            self.assertIsNotNone(res)
            self.assertFalse(res["ok"])
            coord.publish(11, True, [[0]], digest=b"dg2")
            self.assertFalse(coord.wait_acks(11, expected=2, timeout=0.5))
            self.assertNotIn(11, coord._entries)
        finally:
            coord.close()

    def test_close_retains_pinned_reader_when_reader_close_raises(self):
        linker = _linker(["a"])
        pinned = SimpleNamespace(
            close=Mock(side_effect=RuntimeError("uncertain batch still pinned"))
        )
        linker.reader = pinned
        linker._pinned_reader = None
        linker._stopping = threading.Event()
        linker.pending_loads = {}
        linker.broadcast_loads = {}
        linker._lookup_leases_lock = threading.Lock()
        linker._lookup_leases = {}
        linker.load_thread = None
        linker.offload_thread = None
        linker.membership_thread = None
        linker._prefetch_pool = None
        linker._fanout = None
        linker._fanout_mode = None
        linker._fanout_regions = []
        linker._fanout_items = []
        linker._fanout_pool = None
        linker.broadcaster = None
        linker.master = None
        linker.layer_done_counter = None
        linker._audit_stream = None
        linker._audit_lock = threading.Lock()
        linker.offload_queue = Queue()
        linker.offload_results = Queue()
        linker.close()
        self.assertIsNone(linker.reader)
        self.assertIs(linker._pinned_reader, pinned)


if __name__ == "__main__":
    unittest.main()
