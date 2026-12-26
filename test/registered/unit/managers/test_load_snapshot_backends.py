"""Unit tests for LoadSnapshot SHM and ZMQ backends."""

import json
import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.managers.load_snapshot import (
    DisaggregationMetrics,
    DispatchLoadAck,
    LoadSnapshot,
    LoRAMetrics,
    MemoryMetrics,
    QueueMetrics,
    ShmLoadSnapshotReader,
    ShmLoadSnapshotWriter,
    SpeculativeMetrics,
    ZmqLoadSnapshotWriter,
    ZmqShmLoadSnapshotReader,
    snapshot_encoder,
    zmq_reader_owner,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()


register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _temp_path() -> str:
    fd, path = tempfile.mkstemp()
    os.close(fd)
    os.unlink(path)
    return path


def _ipc_addr() -> str:
    fd, path = tempfile.mkstemp(prefix="sglang_test_zmq_", suffix=".sock")
    os.close(fd)
    os.unlink(path)
    return f"ipc://{path}"


def _warmup_zmq(writers, reader, attempts=20, interval=0.05):
    """Send warmup messages until the reader receives from all writers."""
    expected = {w.dp_rank for w in writers}
    received = set()
    for _ in range(attempts):
        for w in writers:
            w.write(LoadSnapshot(dp_rank=w.dp_rank, timestamp=-1.0, num_running_reqs=0))
        time.sleep(interval)
        for rank in expected:
            load = reader.read(rank)
            if load is not None:
                received.add(rank)
        if received >= expected:
            return
    raise RuntimeError(f"warmup failed: expected {expected}, received {received}")


def _read_until(read_fn, predicate, attempts=100, interval=0.05):
    """Poll ``read_fn`` until ``predicate`` holds on its result, or give up.

    zmq delivery is asynchronous: once ``write()`` returns, the background IO
    thread may not have handed the message to the reader yet, so a fixed sleep
    races with delivery and flakes under load. Polling keeps the reads
    deterministic without weakening the assertions -- a backend that never
    surfaces the expected snapshot still fails, only after the full timeout.
    """
    result = read_fn()
    for _ in range(attempts):
        if predicate(result):
            return result
        time.sleep(interval)
        result = read_fn()
    raise AssertionError(f"predicate never held; last result: {result!r}")


class TestDispatchLoadAck(CustomTestCase):
    def test_scheduler_publishes_receipt_with_the_same_load_snapshot(self):
        from sglang.srt.managers.scheduler import Scheduler

        scheduler = SimpleNamespace(dispatch_load_ack=DispatchLoadAck())
        Scheduler.observe_dp_dispatch_accounted(
            scheduler, SimpleNamespace(dp_dispatch_seq=1, dp_dispatch_cum_tokens=56897)
        )
        written = []
        scheduler.load_snapshot_writer = SimpleNamespace(
            publish_counter=0, publish_interval=1, write=written.append
        )
        scheduler.load_inquirer = SimpleNamespace(
            get_loads=lambda: LoadSnapshot(dp_rank=0, num_total_tokens=57000)
        )
        snapshot = Scheduler.publish_load_snapshot(scheduler, force=True)
        self.assertIs(snapshot, written[0])
        self.assertEqual(snapshot.num_total_tokens, 57000)
        self.assertEqual(
            (snapshot.dp_dispatch_ack_seq, snapshot.dp_dispatch_ack_cum_tokens),
            (1, 56897),
        )
        self.assertNotIn("dp_dispatch_ack_seq", snapshot.to_dict())

    def test_out_of_order_receipts_do_not_ack_a_gap(self):
        ack = DispatchLoadAck()
        ack.observe(SimpleNamespace(dp_dispatch_seq=2, dp_dispatch_cum_tokens=65))
        self.assertEqual((ack.sequence, ack.cumulative_tokens), (0, 0))
        ack.observe(SimpleNamespace(dp_dispatch_seq=1, dp_dispatch_cum_tokens=40))
        self.assertEqual((ack.sequence, ack.cumulative_tokens), (2, 65))
        ack.observe(SimpleNamespace(dp_dispatch_seq=1, dp_dispatch_cum_tokens=40))
        ack.observe(SimpleNamespace())
        self.assertEqual((ack.sequence, ack.cumulative_tokens), (2, 65))
        self.assertFalse(ack.pending)


class TestShmRoundTrip(CustomTestCase):
    def test_single_rank_dispatch_receipt_round_trip(self):
        path = _temp_path()
        writer = ShmLoadSnapshotWriter(path, dp_size=1, dp_rank=0)
        reader = ShmLoadSnapshotReader(path, dp_size=1)
        try:
            writer.write(
                LoadSnapshot(
                    dp_rank=0,
                    num_running_reqs=5,
                    timestamp=1.0,
                    num_active_tokens=4096,
                    total_prefill_uncached_tokens=1000,
                    total_prefill_busy_us=250_000,
                    decode_moments=[2, 30, 3000, 500, 50_000, 60],
                    dp_dispatch_ack_seq=3,
                    dp_dispatch_ack_cum_tokens=56897,
                )
            )
            load = reader.read(0)
            self.assertIsNotNone(load)
            self.assertEqual(load.num_running_reqs, 5)
            self.assertEqual(
                (load.dp_dispatch_ack_seq, load.dp_dispatch_ack_cum_tokens), (3, 56897)
            )
            self.assertEqual(load.timestamp, 1.0)
            self.assertEqual(load.num_active_tokens, 4096)
            # The cumulative total_* counters round-trip like any other
            # core scalar.
            self.assertEqual(load.total_prefill_uncached_tokens, 1000)
            self.assertEqual(load.total_prefill_busy_us, 250_000)
            self.assertEqual(load.decode_moments[0], 2)
            self.assertEqual(load.decode_moments[5], 60)
        finally:
            reader.close()
            writer.close()
            if os.path.exists(path):
                os.unlink(path)

    def test_multi_rank_write_read_all(self):
        path = _temp_path()
        writers = []
        try:
            for rank in range(4):
                w = ShmLoadSnapshotWriter(path, dp_size=4, dp_rank=rank)
                w.write(
                    LoadSnapshot(
                        dp_rank=rank,
                        num_running_reqs=rank * 10,
                        timestamp=1.0,
                    )
                )
                writers.append(w)

            reader = ShmLoadSnapshotReader(path, dp_size=4)
            loads = reader.read_all()
            self.assertEqual(len(loads), 4)
            for i, load in enumerate(loads):
                self.assertEqual(load.dp_rank, i)
                self.assertEqual(load.num_running_reqs, i * 10)
            reader.close()
        finally:
            for w in writers:
                w.close()
            if os.path.exists(path):
                os.unlink(path)

    def test_reader_empty_before_writer(self):
        path = _temp_path()
        reader = ShmLoadSnapshotReader(path, dp_size=2)
        self.assertEqual(reader.read_all(), [])
        self.assertIsNone(reader.read(0))
        reader.close()


class TestZmqRoundTrip(CustomTestCase):
    def test_single_rank_zmq_to_shm(self):
        shm_path = _temp_path()
        addr = _ipc_addr()
        reader = ZmqShmLoadSnapshotReader(addr, shm_path, dp_size=2)
        writer = ZmqLoadSnapshotWriter(addr, dp_size=2, dp_rank=0)
        try:
            _warmup_zmq([writer], reader)

            writer.write(LoadSnapshot(dp_rank=0, num_running_reqs=7, timestamp=2.0))

            load = _read_until(
                lambda: reader.read(0),
                lambda snap: snap is not None and snap.timestamp == 2.0,
            )
            self.assertIsNotNone(load)
            self.assertEqual(load.num_running_reqs, 7)
            self.assertEqual(load.timestamp, 2.0)
        finally:
            writer.close()
            reader.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_multi_rank_zmq(self):
        shm_path = _temp_path()
        addr = _ipc_addr()
        dp_size = 4
        reader = ZmqShmLoadSnapshotReader(addr, shm_path, dp_size)
        writers = []
        try:
            for rank in range(dp_size):
                w = ZmqLoadSnapshotWriter(addr, dp_size, dp_rank=rank)
                writers.append(w)

            _warmup_zmq(writers, reader)

            for rank, w in enumerate(writers):
                w.write(
                    LoadSnapshot(dp_rank=rank, num_running_reqs=rank + 1, timestamp=3.0)
                )

            loads = _read_until(
                lambda: reader.read_all(),
                lambda snaps: (
                    len(snaps) == dp_size
                    and all(snap.timestamp == 3.0 for snap in snaps)
                ),
            )
            self.assertEqual(len(loads), dp_size)
            for load in loads:
                self.assertEqual(load.num_running_reqs, load.dp_rank + 1)
        finally:
            for w in writers:
                w.close()
            reader.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_read_returns_latest(self):
        shm_path = _temp_path()
        addr = _ipc_addr()
        reader = ZmqShmLoadSnapshotReader(addr, shm_path, dp_size=1)
        writer = ZmqLoadSnapshotWriter(addr, dp_size=1, dp_rank=0)
        try:
            _warmup_zmq([writer], reader)

            for i in range(10):
                writer.write(
                    LoadSnapshot(dp_rank=0, num_running_reqs=i, timestamp=float(i))
                )
            latest = LoadSnapshot(dp_rank=0, num_running_reqs=9, timestamp=9.0)

            def read_resending_latest():
                # A CONFLATE send can sit in libzmq's back buffer until the next
                # send (dbuffer_t::write publishes only when try_lock succeeds).
                writer.write(latest)
                return reader.read(0)

            load = _read_until(
                read_resending_latest,
                lambda snap: snap is not None and snap.num_running_reqs == 9,
            )
            self.assertIsNotNone(load)
            self.assertEqual(load.num_running_reqs, 9)
            self.assertEqual(load.timestamp, 9.0)
        finally:
            writer.close()
            reader.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_zmq_writer_noblock_without_reader(self):
        addr = _ipc_addr()
        writer = ZmqLoadSnapshotWriter(addr, dp_size=1, dp_rank=0)
        try:
            writer.write(LoadSnapshot(dp_rank=0, num_running_reqs=1, timestamp=1.0))
        finally:
            writer.close()
            ipc_path = addr[len("ipc://") :]
            if os.path.exists(ipc_path):
                os.unlink(ipc_path)

    def test_reader_ipc_cleanup(self):
        addr = _ipc_addr()
        shm_path = _temp_path()
        ipc_path = addr[len("ipc://") :]
        reader = ZmqShmLoadSnapshotReader(addr, shm_path, dp_size=1)
        self.assertTrue(os.path.exists(ipc_path))
        reader.close()
        self.assertFalse(os.path.exists(ipc_path))
        if os.path.exists(shm_path):
            os.unlink(shm_path)


class TestZmqReaderOwner(CustomTestCase):
    """At most one process binds the zmq PULL socket across all callers."""

    CALLERS = ("TokenizerManager", "MultiTokenizerRouter", "DataParallelController")

    def setUp(self):
        super().setUp()
        # These are the Python server's callers. The Rust server runs no zmq
        # collector (`test_should_use_zmq` covers it), so pin the mode against
        # an inherited SGLANG_RUST_SERVER=1.
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))

    def _owners(self, **overrides):
        """Publish a config and return the callers that claim the socket."""
        fields = dict(
            nnodes=2,
            node_rank=0,
            attn_dp_size=1,
            load_balance_method="round_robin",
            tokenizer_worker_num=1,
        )
        fields.update(overrides)
        override = get_context().override_server_args(**fields)
        override.install()
        try:
            return {c for c in self.CALLERS if zmq_reader_owner(c)}
        finally:
            override.restore()

    def test_tokenizer_manager_owns_when_dp1(self):
        # A single DP rank runs zmq mode only when it is forced.
        with envs.SGLANG_LOAD_SNAPSHOT_USE_ZMQ.override(True):
            self.assertEqual(self._owners(attn_dp_size=1), {"TokenizerManager"})

    def test_multi_tokenizer_router_owns_in_multi_tokenizer_dp1(self):
        with envs.SGLANG_LOAD_SNAPSHOT_USE_ZMQ.override(True):
            self.assertEqual(
                self._owners(attn_dp_size=1, tokenizer_worker_num=8),
                {"MultiTokenizerRouter"},
            )

    def test_multi_tokenizer_router_owns_in_multi_tokenizer_round_robin(self):
        self.assertEqual(
            self._owners(attn_dp_size=4, tokenizer_worker_num=8),
            {"MultiTokenizerRouter"},
        )

    def test_data_parallel_controller_owns_load_aware(self):
        for method in ("total_tokens", "total_requests", "decode_session_tokens"):
            self.assertEqual(
                self._owners(
                    attn_dp_size=4, tokenizer_worker_num=8, load_balance_method=method
                ),
                {"DataParallelController"},
            )

    def test_the_controller_answers_within_its_audited_namespaces(self):
        """The DP controller publishes with a narrowed namespace set.

        Under `SGLANG_ROLE_NAMESPACES=enforce` a read outside that set raises,
        and this decision runs during its startup -- so asking which tokenizer
        process owns the socket would abort the controller before it has a
        reader.
        """
        import sglang.srt.runtime_context as rc

        fields = dict(
            nnodes=2,
            node_rank=0,
            attn_dp_size=4,
            load_balance_method="total_tokens",
            tokenizer_worker_num=8,
        )
        override = get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)
        with (
            mock.patch.object(rc, "_ROLE_NS_MODE", "enforce"),
            mock.patch.object(rc._CONTEXT, "_publish_role", "dp_controller"),
        ):
            self.assertTrue(zmq_reader_owner("DataParallelController"))

    def test_at_most_one_owner_across_configs(self):
        # Forced zmq mode puts a single DP rank in the sweep too.
        with envs.SGLANG_LOAD_SNAPSHOT_USE_ZMQ.override(True):
            for attn_dp_size in (1, 4):
                for tw in (1, 8):
                    for method in (
                        "round_robin",
                        "total_tokens",
                        "total_requests",
                        "decode_session_tokens",
                    ):
                        for node_rank in (0, 1):
                            owners = self._owners(
                                attn_dp_size=attn_dp_size,
                                tokenizer_worker_num=tw,
                                load_balance_method=method,
                                node_rank=node_rank,
                            )
                            self.assertLessEqual(len(owners), 1, owners)


# The Rust frontend's `/v1/loads` (rust/sglang-server/src/api_server/http/loads.rs)
# renders these snapshots from the same SHM bytes; its fixture must match Python.
RUST_LOADS_FIXTURE = os.path.join(
    os.path.dirname(__file__),
    *[os.pardir] * 4,
    "rust/sglang-server/testdata/load_snapshot.json",
)


def build_rust_loads_fixture() -> dict:
    """Wire payloads for a full and a minimal rank, and what Python renders from
    them. The values are arbitrary and pairwise distinct, so a field rendered
    under the wrong name or in the wrong slot shows. Regenerate the fixture
    with ``json.dump(build_rust_loads_fixture(), f, indent=2)`` after a
    ``LoadSnapshot`` change, then update the Rust renderer."""
    from sglang.srt.entrypoints.v1_loads import _format_loads_prometheus

    full = LoadSnapshot(
        timestamp=1.25,
        dp_rank=0,
        num_running_reqs=7,
        num_waiting_reqs=3,
        num_waiting_uncached_tokens=4096,
        num_used_tokens=81920,
        num_total_tokens=90112,
        num_active_tokens=88000,
        num_prealloc_ready_tokens=512,
        max_total_num_tokens=1048576,
        max_running_requests=256,
        token_usage=0.078125,
        gen_throughput=1234.5,
        cache_hit_rate=0.625,
        recent_cache_hit_rate=0.875,
        utilization=0.5,
        total_prefill_uncached_tokens=987654321,
        total_prefill_busy_us=123456789,
        total_received_reqs=19,
        total_received_tokens=24576,
        total_storage_prefetch_hit_tokens=55555,
        total_storage_prefetch_unfulfilled_tokens={
            "storage_transfer": 333,
            "device_covered": 44,
        },
        total_backuped_tokens=77777,
        total_backup_dropped_tokens=6666,
        gpu_cache_eviction_age_s=42.5,
        decode_moments=[100.0, 2.5, 0.125],
        memory=MemoryMetrics(
            weight_gb=60.5, kv_cache_gb=120.25, graph_gb=2.0, token_capacity=1048576
        ),
        speculative=SpeculativeMetrics(accept_length=3.5, accept_rate=0.75),
        lora=LoRAMetrics(slots_used=1, slots_total=8, utilization=0.125),
        disaggregation=DisaggregationMetrics(
            mode="decode",
            decode_prealloc_queue_reqs=2,
            kv_transfer_speed_gb_s=12.5,
            decode_host_pool_blocked=1,
            decode_host_staged_landed_reqs=6,
            prefill_bootstrap_reserved_reqs=13,
        ),
        queues=QueueMetrics(
            waiting=3, grammar=1, paused=0, retracted=2, prealloc_ready=4
        ),
    )
    snapshots = [full, LoadSnapshot(dp_rank=1)]
    includes = {"all": None, "core": {"core"}, "core,queues": {"core", "queues"}}
    return {
        "payloads": [snapshot_encoder.encode(s).hex() for s in snapshots],
        "to_dict": {
            name: [s.to_dict(include) for s in snapshots]
            for name, include in includes.items()
        },
        "prometheus": {
            name: _format_loads_prometheus(snapshots, include).body.decode()
            for name, include in includes.items()
        },
    }


class TestRustLoadsFixture(CustomTestCase):
    def test_fixture_matches_python(self):
        with open(RUST_LOADS_FIXTURE) as f:
            fixture = json.load(f)
        self.assertEqual(fixture, build_rust_loads_fixture())


if __name__ == "__main__":
    unittest.main()
