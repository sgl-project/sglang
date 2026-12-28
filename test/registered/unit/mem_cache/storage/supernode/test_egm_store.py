# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Unit tests for the standalone EGM master and host-memory store service."""

import json
import socket
import threading
import time
import unittest
from types import SimpleNamespace

from sglang.srt.mem_cache.storage.supernode.egm_store.master import (
    Directory,
    MasterClient,
    serve,
)
from sglang.srt.mem_cache.storage.supernode.egm_store.service import (
    ALIGN,
    EXISTS,
    FULL,
    MAX_TTL_MS,
    SlotStore,
    StoreClient,
    _Handler,
    _TcpServer,
)
from sglang.srt.utils import cuda_vmm_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _store(slots, lru_order="batch", clock=None):
    return SlotStore(
        region=None,
        capacity=slots * ALIGN,
        lru_order=lru_order,
        clock=clock or _Clock(),
    )


def _write(store, keys, evict=True):
    token, offsets, _ = store.alloc(keys, ALIGN, evict=evict)
    if any(o >= 0 for o in offsets):
        store.commit(token)
    return offsets


def _evicted_by_next_write(store, key="next"):
    before = set(store.objects)
    _write(store, [key])
    return before - set(store.objects)


class TestSlotStoreOrder(CustomTestCase):
    def test_batch_order_evicts_a_prefix_tail_first(self):
        for order, victim in (("batch", "k2"), ("prefix", "k0")):
            store = _store(3, order)
            _write(store, ["k0", "k1", "k2"])
            self.assertEqual(_evicted_by_next_write(store), {victim}, order)

    def test_commit_keeps_the_held_head_newer_than_the_new_tail(self):
        # The head is touched at alloc, the tail lands at commit; batch order must
        # still leave the head newest, prefix order keeps the tail newest.
        for order, victim in (("batch", "k3"), ("prefix", "k0")):
            store = _store(4, order)
            _write(store, ["k0", "k1"])
            offsets = _write(store, ["k0", "k1", "k2", "k3"])
            self.assertEqual(offsets[:2], [EXISTS, EXISTS])
            self.assertEqual(_evicted_by_next_write(store), {victim}, order)

    def test_acquire_touches_in_the_same_order(self):
        for order, victim in (("batch", "k2"), ("prefix", "k0")):
            store = _store(3, order)
            _write(store, ["k0", "k1", "k2"])
            token, _, _ = store.acquire(["k0", "k1", "k2"])
            store.release(token)
            self.assertEqual(_evicted_by_next_write(store), {victim}, order)

    def test_touch_moves_a_prefix_after_later_writes_and_leaves_it_evictable(self):
        # Untouched, the prefix's tail k2 is the oldest page. A touch must make the
        # later page x the oldest, keep the head newest, skip a key evicted since,
        # and pin nothing, so the tail is still the next victim after x.
        store = _store(4)
        _write(store, ["k0", "k1", "k2"])
        _write(store, ["x"])
        self.assertEqual(store.touch(["k0", "k1", "k2", "gone"]), 3)
        self.assertEqual(_evicted_by_next_write(store, "n0"), {"x"})
        self.assertEqual(_evicted_by_next_write(store, "n1"), {"k2"})

    def test_alloc_never_evicts_its_own_held_prefix(self):
        for order in ("batch", "prefix"):
            store = _store(2, order)
            _write(store, ["k0"])
            _write(store, ["other"])  # k0 is now the oldest
            offsets = _write(store, ["k0", "k1"])
            self.assertEqual(offsets[0], EXISTS, order)
            self.assertIn("k0", store.objects, order)
            self.assertNotIn("other", store.objects, order)

    def test_a_lease_blocks_eviction_until_it_lapses(self):
        clock = _Clock()
        store = _store(1, clock=clock)
        _write(store, ["k0"])
        store.acquire(["k0"], ttl_ms=1000)  # never released, like a lookup lease
        self.assertEqual(_write(store, ["k1"]), [FULL])
        clock.now = 2.0
        store.reap()
        self.assertEqual(_evicted_by_next_write(store, "k1"), {"k0"})

    def test_renew_keeps_a_lease_past_its_first_deadline(self):
        clock = _Clock()
        store = _store(1, clock=clock)
        _write(store, ["k0"])
        token, _, _ = store.acquire(["k0"], ttl_ms=1000)
        clock.now = 0.8
        self.assertEqual(store.renew(token, ttl_ms=1000), 1000)
        clock.now = 1.5  # past the first deadline, inside the renewed one
        store.reap()
        self.assertEqual(_write(store, ["k1"]), [FULL])
        store.release(token)
        self.assertIsNone(store.renew(token))

    def test_store_status_tracks_evicted_count(self):
        store = _store(1)
        _write(store, ["k0"])
        self.assertEqual(store.status()["evicted"], 0)
        _write(store, ["k1"])
        self.assertEqual(store.status()["evicted"], 1)

    def test_alloc_rejects_invalid_and_oversized_slot_sizes(self):
        store = _store(1)
        for bad_size in (0, -ALIGN, -1, True, False, 128.0, ALIGN * 2):
            with self.assertRaises(ValueError):
                store.alloc(["bad"], bad_size)
        self.assertEqual(store.cursor, 0)
        self.assertEqual(store.writes, {})
        self.assertEqual(store.reserved, set())

        # Valid allocation followed by rejected negative size must never rewind cursor.
        self.assertEqual(_write(store, ["a"]), [0])
        with self.assertRaises(ValueError):
            store.alloc(["bad"], -ALIGN)
        self.assertEqual(store.cursor, ALIGN)
        self.assertEqual(store.objects["a"][0], 0)

    def test_alloc_on_full_store_never_evicts_batch_exists_keys(self):
        store = _store(1)
        self.assertEqual(_write(store, ["a"]), [0])
        offsets = _write(store, ["a", "b"])
        self.assertEqual(offsets, [EXISTS, FULL])
        self.assertIn("a", store.objects)
        self.assertNotIn("b", store.objects)

    def test_expired_reservation_cannot_commit_and_expired_lease_cannot_renew(self):
        clock = _Clock()
        store = _store(2, clock=clock)
        token, offsets, _ = store.alloc(["k0"], ALIGN, ttl_ms=10)
        self.assertEqual(offsets, [0])
        # Exact deadline boundary (10 ms) must fail commit even before reap() runs.
        clock.now = 0.010
        with self.assertRaises(KeyError):
            store.commit(token)
        self.assertNotIn("k0", store.objects)
        self.assertEqual(len(store.quarantine), 1)

        # Acquire a lease on a fresh slot and advance past deadline before reap().
        self.assertEqual(_write(store, ["k1"]), [ALIGN])
        lease_token, _, _ = store.acquire(["k1"], ttl_ms=10)
        clock.now = 0.020
        self.assertIsNone(store.renew(lease_token, ttl_ms=10))
        self.assertEqual(store.pins["k1"], 0)

    def test_malformed_ttl_rejected_before_mutating_state(self):
        store = _store(2)
        _write(store, ["k0"])
        for bad_ttl in (0, -1, float("nan"), float("inf"), True, MAX_TTL_MS + 1):
            with self.assertRaises(ValueError):
                store.alloc(["k1"], ALIGN, ttl_ms=bad_ttl)
            with self.assertRaises(ValueError):
                store.acquire(["k0"], ttl_ms=bad_ttl)
        self.assertEqual(store.writes, {})
        self.assertEqual(store.reserved, set())
        self.assertEqual(store.leases, {})
        self.assertEqual(store.pins["k0"], 0)

    def test_quarantine_is_fail_closed_by_default_and_optional_timed_cooldown(self):
        clock = _Clock()
        store = _store(1, clock=clock)
        token, offsets, _ = store.alloc(["k0"], ALIGN)
        self.assertEqual(offsets, [0])
        store.abort(token, quarantine=True)
        clock.now = 1e9
        store.reap()
        self.assertEqual(len(store.quarantine), 1)
        self.assertEqual(_write(store, ["k1"]), [FULL])

        timed = SlotStore(region=None, capacity=ALIGN, quarantine_ms=500, clock=clock)
        token2, offsets2, _ = timed.alloc(["k0"], ALIGN)
        self.assertEqual(offsets2, [0])
        timed.abort(token2, quarantine=True)
        clock.now += 0.4
        timed.reap()
        self.assertEqual(len(timed.quarantine), 1)
        clock.now += 0.2
        timed.reap()
        self.assertEqual(len(timed.quarantine), 0)
        self.assertEqual(_write(timed, ["k1"]), [0])

    def test_change_tracking_stops_and_bounds_overflow(self):
        store = SlotStore(region=None, capacity=ALIGN, max_changes=2, clock=_Clock())
        store.track_changes()
        _write(store, ["a"])
        _write(store, ["b"])
        _write(store, ["c"])
        with self.assertRaises(RuntimeError):
            store.take_changes()
        store.stop_tracking_changes()
        _write(store, ["d"])
        self.assertEqual(store.take_changes(), ([], []))


class TestDirectoryAtomicityAndFraming(CustomTestCase):
    def test_directory_report_is_atomic_and_validates_inputs(self):
        d = Directory(compact_keys=True)
        d.register(
            "s0", "tcp://127.0.0.1:29600", "h0", 0, "dom0", epoch=1, capacity=1024
        )
        d.report("s0", epoch=1, snapshot=["k0"], status=dict(free=512, objects=1))

        # Non-str key or wrong-length bytes key must fail without purging existing snapshot.
        for bad_snapshot in ([123], [b"short"]):
            with self.assertRaises(ValueError):
                d.report("s0", epoch=1, snapshot=bad_snapshot)
        stores, pages = d.lookup(["k0"])
        self.assertEqual((stores, pages), (["s0"], [0]))

        # Malformed status must not apply snapshot before failing.
        with self.assertRaises(ValueError):
            d.report("s0", epoch=1, snapshot=["k1"], status=dict(objects=1))
        stores, pages = d.lookup(["k0"])
        self.assertEqual((stores, pages), (["s0"], [0]))
        self.assertEqual(d.lookup(["k1"]), ([], []))

        # Non-positive or bool placement size must be rejected and leave free bytes intact.
        for bad_nbytes in (0, -256, True):
            with self.assertRaises(ValueError):
                d.place(bad_nbytes)
        self.assertEqual(d.members["s0"].free, 512)

    def test_pre_auth_oversized_frame_and_nan_json_rejected(self):
        server, _ = serve(bind="127.0.0.1:0", secret="s3cr3t")
        port = server.server_address[1]
        try:
            # Oversized pre-auth msgpack frame rejected cleanly before reading payload.
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                sock.sendall(b"MSGP" + (10 * 1024 * 1024).to_bytes(4, "big"))
                hdr = sock.recv(4)
                self.assertEqual(len(hdr), 4)
                body = sock.recv(int.from_bytes(hdr, "big"))
                self.assertIn(b"exceeds", body)

            # Non-standard JSON NaN rejected cleanly.
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                sock.sendall(b'{"op":"hello","secret":"s3cr3t","x":NaN}\n')
                reply = json.loads(sock.recv(4096))
                self.assertFalse(reply["ok"])
                self.assertIn("non-standard JSON", reply["error"])
        finally:
            server.stop()

    def test_store_handler_dedup_does_not_count_as_orphan_writes(self):
        store = _store(2)
        _write(store, ["k0"])
        srv = _TcpServer(("127.0.0.1", 0), _Handler)
        srv.store = store
        srv.descriptor = dict(
            epoch="e1", logical_bytes=store.capacity, allocation_bytes=store.capacity
        )
        srv.numa = 0
        srv.exports = SimpleNamespace(outstanding=lambda: 0)
        srv.secret = "sec"
        srv.cluster_uuid = "dom"
        srv.store_id = "s0"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                f = sock.makefile("rwb")
                f.write(json.dumps(dict(op="hello", secret="sec")).encode() + b"\n")
                f.flush()
                self.assertTrue(json.loads(f.readline())["ok"])
                for _ in range(10):
                    f.write(
                        json.dumps(dict(op="alloc", keys=["k0"], size=ALIGN)).encode()
                        + b"\n"
                    )
                    f.flush()
                    resp = json.loads(f.readline())
                    self.assertTrue(resp["ok"])
                    self.assertEqual(resp["value"]["offsets"], [EXISTS])
            # Give handler thread a moment to run its finally block.
            time.sleep(0.05)
            self.assertEqual(store.stats["orphan_writes"], 0)
            self.assertEqual(store.stats["quarantined"], 0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_host_numa_rollback_and_release_handle_partial_failures(self):
        from unittest import mock

        class _FakeResult:
            CUDA_SUCCESS = 0
            CUDA_ERROR_UNKNOWN = 999

        class _FakeDrv:
            CUresult = _FakeResult
            CUmemAllocationType = SimpleNamespace(CU_MEM_ALLOCATION_TYPE_PINNED=1)
            CUmemLocationType = SimpleNamespace(CU_MEM_LOCATION_TYPE_HOST_NUMA=2)
            CUmemAllocationHandleType = SimpleNamespace(
                CU_MEM_HANDLE_TYPE_FABRIC=1, CU_MEM_HANDLE_TYPE_NONE=0
            )
            CUmemAllocationGranularity_flags = SimpleNamespace(
                CU_MEM_ALLOC_GRANULARITY_MINIMUM=0,
                CU_MEM_ALLOC_GRANULARITY_RECOMMENDED=1,
            )

            def __init__(self):
                self.calls = []
                self.fail_set_access = False
                self.fail_addr_free = False
                self.fail_release = False

            def CUmemAllocationProp(self):
                return SimpleNamespace(location=SimpleNamespace())

            def cuMemGetAllocationGranularity(self, prop, flag):
                return (_FakeResult.CUDA_SUCCESS, 4096)

            def cuMemCreate(self, size, prop, flags):
                self.calls.append("create")
                return (_FakeResult.CUDA_SUCCESS, 77)

            def cuMemAddressReserve(self, size, align, addr, flags):
                self.calls.append("reserve")
                return (_FakeResult.CUDA_SUCCESS, 0x10000)

            def cuMemMap(self, va, size, offset, handle, flags):
                self.calls.append("map")
                return (_FakeResult.CUDA_SUCCESS,)

            def cuMemSetAccess(self, va, size, access, count):
                self.calls.append("set_access")
                return (
                    _FakeResult.CUDA_ERROR_UNKNOWN
                    if self.fail_set_access
                    else _FakeResult.CUDA_SUCCESS,
                )

            def cuMemUnmap(self, va, size):
                self.calls.append("unmap")
                return (_FakeResult.CUDA_SUCCESS,)

            def cuMemAddressFree(self, va, size):
                self.calls.append("addr_free")
                return (
                    _FakeResult.CUDA_ERROR_UNKNOWN
                    if self.fail_addr_free
                    else _FakeResult.CUDA_SUCCESS,
                )

            def cuMemRelease(self, handle):
                self.calls.append("release")
                return (
                    _FakeResult.CUDA_ERROR_UNKNOWN
                    if self.fail_release
                    else _FakeResult.CUDA_SUCCESS,
                )

        fake_drv = _FakeDrv()
        fake_drv.fail_set_access = True
        fake_drv.fail_addr_free = True
        fake_drv.fail_release = True
        with (
            mock.patch.object(
                cuda_vmm_utils, "_get_cuda_driver", return_value=fake_drv
            ),
            mock.patch.object(
                cuda_vmm_utils, "make_rw_access_desc", return_value=object()
            ),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                cuda_vmm_utils.create_host_numa_allocation(
                    4096, numa_id=0, devices=(0,)
                )
            notes = "\n".join(ctx.exception.__notes__)
            self.assertIn("cuMemAddressFree", notes)
            self.assertIn("cuMemRelease", notes)

            # release_host_numa_allocation still attempts cuMemRelease when cuMemAddressFree fails.
            fake_drv.calls.clear()
            fake_drv.fail_release = False
            alloc = cuda_vmm_utils.HostNumaAllocation(
                handle=77,
                size=4096,
                numa_id=0,
                granularity=4096,
                address=0x10000,
                devices=(0,),
            )
            with self.assertRaises(RuntimeError):
                cuda_vmm_utils.release_host_numa_allocation(alloc)
            self.assertEqual(fake_drv.calls, ["unmap", "addr_free", "release"])


class TestMasterCompactProtocol(CustomTestCase):
    def test_defaults_enable_msgpack_and_compact_keys(self):
        server, directory = serve(bind="127.0.0.1:0", secret="s3cr3t")
        port = server.server_address[1]
        addr = f"tcp://127.0.0.1:{port}"
        c_default = MasterClient(addr, secret="s3cr3t")
        c_json = MasterClient(addr, secret="s3cr3t", protocol="json")
        try:
            self.assertTrue(directory.compact_keys)
            self.assertEqual(c_default.protocol, "msgpack")
            c_json.rpc(
                "register",
                store_id="s0",
                address="tcp://127.0.0.1:29600",
                host="h0",
                numa=0,
                cluster_uuid="dom0",
                epoch=1,
                capacity=1024,
            )
            c_default.rpc(
                "report",
                store_id="s0",
                epoch=1,
                add=["ns:k0", "ns:k1"],
                status=dict(free=512, objects=2, evicted=1),
            )
            # Both JSON and default msgpack clients resolve the exact same compact 16B keys
            for client in (c_json, c_default):
                got = client.rpc(
                    "lookup", keys=["ns:k0", "ns:k1", "ns:missing"], host="h0", numa=0
                )
                self.assertEqual(got["stores"], ["s0"])
                self.assertEqual(got["pages"], [0, 0])
            members = c_default.rpc("members")
            self.assertEqual(members[0]["evicted"], 1)
            self.assertTrue(
                all(isinstance(k, bytes) and len(k) == 16 for k in directory.holders)
            )
        finally:
            c_json.close()
            c_default.close()
            server.stop()


class TestStoreClientRpcTimeout(CustomTestCase):
    def test_a_hanging_store_raises_connection_error_at_the_timeout(self):
        import socket
        import threading

        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        accepted = []

        def serve_once():
            conn, _ = listener.accept()
            accepted.append(conn)
            try:
                conn.recv(4096)  # Read the hello, then never answer.
            except OSError:
                pass

        server = threading.Thread(target=serve_once, daemon=True)
        server.start()
        try:
            reader = SimpleNamespace()
            start = time.monotonic()
            with self.assertRaises(ConnectionError):
                StoreClient(
                    f"tcp://127.0.0.1:{port}",
                    device="cpu",
                    reader=reader,
                    rpc_timeout=0.2,
                )
            elapsed = time.monotonic() - start
            self.assertLess(elapsed, 1.0)
        finally:
            listener.close()
            for conn in accepted:
                conn.close()


class TestEgmStoreR4Hardening(CustomTestCase):
    def test_abort_expired_reservation_forces_quarantine(self):
        """abort(quarantine=False) on an expired write reservation must still quarantine."""
        clock = [100.0]
        store = SlotStore(
            region=None,
            capacity=16 * 1024,
            lease_ttl_ms=5000,
            write_ttl_ms=100,
            quarantine_ms=60_000,
            clock=lambda: clock[0],
        )
        token, offsets, _ = store.alloc(["k1"], 4096)
        self.assertEqual(offsets, [0])
        clock[0] += 0.2  # past write_ttl_ms before reaper runs
        self.assertTrue(store.abort(token, quarantine=False))
        self.assertEqual(store.free.get(4096, []), [])
        self.assertEqual(len(store.quarantine), 1)
        self.assertEqual(store.stats["quarantined"], 1)
        self.assertEqual(store.stats["aborted"], 0)
        self.assertEqual(store.stats["write_expired"], 1)

        # Same guarantee via abort_many(quarantine=False).
        token2, offsets2, _ = store.alloc(["k2"], 4096)
        self.assertEqual(offsets2, [4096])
        clock[0] += 0.2
        self.assertEqual(store.abort_many([token2], quarantine=False), 1)
        self.assertEqual(store.free.get(4096, []), [])
        self.assertEqual(len(store.quarantine), 2)
        self.assertEqual(store.stats["write_expired"], 2)

    def test_rejects_invalid_utf8_surrogate_keys(self):
        store = SlotStore(region=None, capacity=16 * 1024)
        bad = ["\ud800"]
        for fn in (
            lambda: store.alloc(bad, 4096),
            lambda: store.exists(bad),
            lambda: store.touch(bad),
            lambda: store.acquire(bad),
        ):
            with self.assertRaises(ValueError):
                fn()
        self.assertEqual(store.objects, {})
        self.assertEqual(store.reserved, set())

    def test_master_oversized_json_line_closes_connection(self):
        import socket

        server, _ = serve(bind="127.0.0.1:0", secret="s3cr3t")
        server.max_frame_bytes = 256
        port = server.server_address[1]
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
                f = sock.makefile("rwb")
                f.write(b'{"op":"hello","secret":"s3cr3t"}\n')
                f.flush()
                hello = json.loads(f.readline())
                self.assertTrue(hello["ok"])
                # Oversized line followed immediately by a valid second line:
                # server must return one error and close the connection.
                oversized = b'{"op":"stats","pad":"' + (b"x" * 300) + b'"}\n'
                f.write(oversized + b'{"op":"stats"}\n')
                f.flush()
                err = json.loads(f.readline())
                self.assertFalse(err["ok"])
                self.assertEqual(f.readline(), b"")
        finally:
            server.stop()

    def test_master_rejects_empty_secret(self):
        with self.assertRaises(ValueError):
            serve(bind="127.0.0.1:0", secret="")
        with self.assertRaises(ValueError):
            serve(bind="127.0.0.1:0", secret="   ")

    def test_store_client_close_closes_control_sockets(self):
        import base64

        from sglang.srt.mem_cache.storage.supernode.kv_peer_read import (
            PeerRegionDescriptor,
        )

        desc = PeerRegionDescriptor(
            version=1,
            size=4096,
            fabric_handle=b"\x00" * 64,
            owner_id="o0",
            region_id="r0",
            lease_id="l0",
            writable=True,
        )
        desc_b64 = base64.b64encode(desc.to_bytes()).decode("ascii")
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(2)
        port = listener.getsockname()[1]
        accepted = []
        eof_seen = threading.Event()

        def serve_rpc():
            conn, _ = listener.accept()
            accepted.append(conn)
            f = conn.makefile("rwb")
            try:
                while True:
                    line = f.readline()
                    if not line:
                        eof_seen.set()
                        return
                    op = json.loads(line)["op"]
                    if op == "hello":
                        value = dict(
                            store_id="s0",
                            descriptor=dict(
                                epoch="e0", logical_bytes=4096, allocation_bytes=4096
                            ),
                            capacity=4096,
                            numa=0,
                            pid=1,
                            host="h0",
                            cluster_uuid="dom0",
                            lease_ttl_ms=5000,
                        )
                    elif op == "lease":
                        value = dict(lease_id="l0", epoch="e0", descriptor=desc_b64)
                    else:
                        value = None
                    f.write(json.dumps(dict(ok=True, value=value)).encode() + b"\n")
                    f.flush()
            except OSError:
                eof_seen.set()

        t = threading.Thread(target=serve_rpc, daemon=True)
        t.start()
        reader = SimpleNamespace(
            import_region=lambda d, writable=False: SimpleNamespace(size=d.size),
            unmap=lambda region: None,
        )
        try:
            client = StoreClient(
                f"tcp://127.0.0.1:{port}",
                device=0,
                secret="sec",
                reader=reader,
                rpc_timeout=2.0,
            )
            client.close()
            self.assertTrue(eof_seen.wait(timeout=2.0))
            with self.assertRaises(ConnectionError):
                client.rpc("stats")
        finally:
            listener.close()
            for conn in accepted:
                conn.close()


if __name__ == "__main__":
    unittest.main()
