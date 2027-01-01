"""Unit tests for /v1/loads load snapshot response behavior."""

import asyncio
import fcntl
import mmap
import multiprocessing
import os
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import fastapi
import msgspec.msgpack
import zmq
import zmq.asyncio

from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
from sglang.srt.managers.load_snapshot import (
    HEADER_STRUCT,
    MAGIC,
    SLOT_LEN_STRUCT,
    SLOT_SIZE,
    VERSION,
    DisaggregationMetrics,
    LoadSnapshot,
    PushedToRanks,
    QueueMetrics,
    ShmLoadSnapshotReader,
    ShmLoadSnapshotWriter,
    UnsentToRanks,
    pushed_counts_path,
    slot_offset,
    unsent_counts_path,
)
from sglang.srt.managers.pending_abort_table import PendingAbortTable
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()


register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _temp_path() -> str:
    fd, path = tempfile.mkstemp()
    os.close(fd)
    os.unlink(path)
    return path


class _FakeTokenizerManager(TokenizerControlMixin):
    def __init__(self, reader, dp_size: int):
        self.load_snapshot_reader = reader
        self.elastic_worker_count = dp_size
        self.pushed_to_ranks = None
        self.all_pushed_to_ranks = None
        self.unsent_to_ranks = None
        self.server_args = SimpleNamespace(
            dp_size=dp_size,
            nnodes=1,
        )

    def auto_create_handle_loop(self):
        pass

    def _counted_send(self, obj):
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        return TokenizerManager._counted_send(self, obj)

    async def async_dispatch(self, obj):
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        await TokenizerManager._async_dispatch_to_scheduler(self, obj)


class TestLoadsStorageCounters(CustomTestCase):
    def test_counters_survive_the_msgpack_slot(self):
        snapshot = LoadSnapshot(
            dp_rank=0,
            total_storage_prefetch_hit_tokens=7,
            total_storage_prefetch_unfulfilled_tokens={"storage_transfer": 1},
        )
        decoded = msgspec.msgpack.decode(
            msgspec.msgpack.encode(snapshot), type=LoadSnapshot
        )
        self.assertEqual(decoded, snapshot)
        self.assertEqual(
            msgspec.msgpack.decode(
                msgspec.msgpack.encode(LoadSnapshot()), type=LoadSnapshot
            ).total_storage_prefetch_unfulfilled_tokens,
            None,
        )


class TestGetLoads(CustomTestCase):
    def test_load_snapshot_wire_format_is_msgpack_slots(self):
        path = _temp_path()
        writer = ShmLoadSnapshotWriter(path, dp_size=2, dp_rank=1)
        try:
            writer.write(
                LoadSnapshot(
                    dp_rank=1,
                    num_running_reqs=3,
                    num_waiting_reqs=2,
                    token_usage=0.25,
                )
            )

            with open(path, "rb") as f:
                data = f.read()

            self.assertEqual(len(data), HEADER_STRUCT.size + 2 * SLOT_SIZE)
            magic, version, dp_size, slot_size = HEADER_STRUCT.unpack_from(data, 0)
            self.assertEqual(magic, MAGIC)
            self.assertEqual(version, VERSION)
            self.assertEqual(dp_size, 2)
            self.assertEqual(slot_size, SLOT_SIZE)

            offset = slot_offset(1, slot_size)
            (payload_len,) = SLOT_LEN_STRUCT.unpack_from(data, offset)
            payload_start = offset + SLOT_LEN_STRUCT.size
            payload = data[payload_start : payload_start + payload_len]
            decoded = msgspec.msgpack.decode(payload)

            self.assertEqual(decoded["dp_rank"], 1)
            self.assertEqual(decoded["num_running_reqs"], 3)
            self.assertEqual(decoded["num_waiting_reqs"], 2)
            self.assertEqual(decoded["token_usage"], 0.25)
        finally:
            writer.close()
            if os.path.exists(path):
                os.unlink(path)

    def test_reads_snapshot_and_filters_sections(self):
        path = _temp_path()
        writer = ShmLoadSnapshotWriter(path, dp_size=1, dp_rank=0)
        reader = ShmLoadSnapshotReader(path, dp_size=1)
        try:
            initial_load = reader.read(0)
            self.assertIsNotNone(initial_load)
            self.assertEqual(initial_load.num_total_tokens, 0)

            writer.write(
                LoadSnapshot(
                    dp_rank=0,
                    timestamp=1.25,
                    num_running_reqs=3,
                    num_waiting_reqs=2,
                    num_used_tokens=128,
                    num_total_tokens=256,
                    max_total_num_tokens=4096,
                    token_usage=0.125,
                    gen_throughput=99.5,
                    cache_hit_rate=0.75,
                    utilization=0.5,
                    max_running_requests=128,
                    disaggregation=DisaggregationMetrics(
                        mode="decode", decode_transfer_queue_reqs=4
                    ),
                    queues=QueueMetrics(
                        waiting=2, grammar=1, paused=0, retracted=3, prealloc_ready=1
                    ),
                )
            )

            manager = _FakeTokenizerManager(reader, dp_size=1)
            loads = asyncio.run(manager.get_loads(include=["core"], dp_rank=0))

            self.assertEqual(len(loads), 1)
            self.assertEqual(loads[0].num_total_tokens, 256)

            d = loads[0].to_dict({"core"})
            self.assertNotIn("disaggregation", d)
            self.assertNotIn("queues", d)

            loads_all = asyncio.run(manager.get_loads(include=["all"], dp_rank=0))
            d_all = loads_all[0].to_dict()
            self.assertIn("disaggregation", d_all)
            self.assertIn("queues", d_all)
        finally:
            reader.close()
            writer.close()
            if os.path.exists(path):
                os.unlink(path)

    def test_adds_requests_sent_since_the_snapshot(self):
        """Generations sent to a rank and not in its snapshot show on top, in
        requests and input tokens (or embedding rows) scaled by the snapshot's
        windowed miss rate, from the first read; a frozen scheduler keeps publishing
        the same snapshot. Ranks count apart, and a send that raises is not
        counted. A snapshot that received more than was sent reads 0, not a
        negative count. Requests accepted and not sent yet add with the input
        ids they were accepted with; once sent they count their final ids,
        expanded or truncated, so the totals match what the scheduler
        receives."""
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        path = _temp_path()
        writers = [ShmLoadSnapshotWriter(path, dp_size=2, dp_rank=r) for r in (0, 1)]
        reader = ShmLoadSnapshotReader(path, dp_size=2)
        try:
            manager = _FakeTokenizerManager(reader, dp_size=2)
            manager.tokenizer_ipc_name = None
            manager.send_to_scheduler = None
            manager.pushed_to_ranks = PushedToRanks(num_dp_ranks=2)
            manager.all_pushed_to_ranks = manager.pushed_to_ranks
            manager.unsent_to_ranks = UnsentToRanks(num_dp_ranks=2)

            def unreceived():
                loads = asyncio.run(manager.get_loads(include=["core"]))
                return [
                    (load.num_unreceived_reqs, load.num_unreceived_uncached_tokens)
                    for load in loads
                ]

            module = "sglang.srt.managers.tokenizer_manager"
            with mock.patch(f"{module}.sock_send") as sock_send:

                def send(obj):
                    TokenizerManager._dispatch_to_scheduler(manager, obj)

                # In flight at the first read, then received and published.
                send(_generation(100, 0))
                send(_generation(100, 0))
                writers[0].write(LoadSnapshot(dp_rank=0))
                writers[1].write(
                    LoadSnapshot(
                        dp_rank=1, cache_hit_rate=0.5, recent_cache_hit_rate=0.75
                    )
                )
                self.assertEqual(unreceived(), [(2, 200), (0, 0)])
                writers[0].write(
                    LoadSnapshot(
                        dp_rank=0, total_received_reqs=2, total_received_tokens=200
                    )
                )
                self.assertEqual(unreceived(), [(0, 0), (0, 0)])

                send(_generation(100, 0))
                send(_generation(50, 0))
                # The DP controller picks its rank: not counted for any.
                send(_generation(9, None))
                send(_generation(30, 1))
                send(_generation(4, 1, embeds=True))
                # Nor is anything but a generation, or a send that raises.
                send(SimpleNamespace(routed_dp_rank=0))
                sock_send.side_effect = OSError("send failed")
                with self.assertRaises(OSError):
                    send(_generation(1000, 1))
                sock_send.side_effect = None
                # Rank 1's 34 tokens at its 0.75 windowed hit rate, not the
                # per-report 0.5: int(8.5).
                self.assertEqual(unreceived(), [(2, 150), (2, 8)])
                # Two more accepted toward rank 1, their media still being
                # fetched: (34 + 40 + 20) tokens at 0.75, int(23.5).
                held = [
                    SimpleNamespace(
                        obj=SimpleNamespace(input_ids=[0] * n, routed_dp_rank=1),
                        unsent_dp_rank=None,
                        unsent_tokens=0,
                    )
                    for n in (40, 20)
                ]
                TokenizerManager._count_unsent(manager, held)
                self.assertEqual(unreceived(), [(2, 150), (4, 23)])
                # Sent expanded to 52 and truncated to 12: (34 + 64) at 0.75.
                for state, final in zip(held, (52, 12)):
                    send(_generation(final, 1))
                    TokenizerManager._release_unsent(manager, state)
                self.assertEqual(unreceived(), [(2, 150), (4, 24)])
                writers[1].write(
                    LoadSnapshot(
                        dp_rank=1, total_received_reqs=4, total_received_tokens=98
                    )
                )
                self.assertEqual(unreceived(), [(2, 150), (0, 0)])
                writers[1].write(
                    LoadSnapshot(
                        dp_rank=1, total_received_reqs=5, total_received_tokens=120
                    )
                )
                self.assertEqual(unreceived(), [(2, 150), (0, 0)])
        finally:
            reader.close()
            for writer in writers:
                writer.close()
            if os.path.exists(path):
                os.unlink(path)

    def test_tokenizer_workers_report_every_worker_s_requests(self):
        """With several tokenizer workers, the MultiTokenizerRouter counts the
        generations it relays for all of them, and each worker the ones it
        has not sent yet in a row of its own, so each worker's /v1/loads
        shows what any worker accepted that the scheduler has not taken in."""
        from sglang.srt.managers.multi_tokenizer_mixin import MultiTokenizerRouter

        path, counts_path, unsent_path = _temp_path(), _temp_path(), _temp_path()
        writers = [ShmLoadSnapshotWriter(path, dp_size=2, dp_rank=r) for r in (0, 1)]
        reader = ShmLoadSnapshotReader(path, dp_size=2)

        async def scenario():
            context = zmq.asyncio.Context()
            router = MultiTokenizerRouter.__new__(MultiTokenizerRouter)
            router.receive_from_worker = context.socket(zmq.PULL)
            router.receive_from_worker.bind("inproc://workers")
            router.send_to_scheduler = context.socket(zmq.PUSH)
            router.send_to_scheduler.bind("inproc://scheduler")
            router.pushed_to_ranks = PushedToRanks.shared(
                counts_path, num_dp_ranks=2, create=True
            )
            router.pending_aborts = PendingAbortTable()
            scheduler = context.socket(zmq.PULL)
            scheduler.connect("inproc://scheduler")
            relay = asyncio.create_task(router.router_worker_obj())
            UnsentToRanks.create_shared(unsent_path, num_dp_ranks=2, num_rows=2)
            workers = []
            for i in range(2):
                worker = _FakeTokenizerManager(reader, dp_size=2)
                worker.tokenizer_ipc_name = f"ipc://tokenizer-worker-{i}"
                worker.send_to_scheduler = context.socket(zmq.PUSH)
                worker.send_to_scheduler.connect("inproc://workers")
                worker.all_pushed_to_ranks = PushedToRanks.shared(
                    counts_path, num_dp_ranks=2, create=False
                )
                # One process here: give each worker its row, which separate
                # worker processes claim in ``UnsentToRanks.shared``.
                with open(unsent_path, "r+b") as f:
                    buffer = mmap.mmap(f.fileno(), 0)
                worker.unsent_to_ranks = UnsentToRanks(2, buffer, row=i)
                workers.append(worker)

            async def send(worker, count):
                for _ in range(count):
                    await worker.async_dispatch(_generation(10, 1))
                for _ in range(count):
                    await asyncio.wait_for(scheduler.recv(), 5)

            async def unreceived():
                return [
                    [
                        (load.num_unreceived_reqs, load.num_unreceived_uncached_tokens)
                        for load in await worker.get_loads(include=["core"])
                    ]
                    for worker in workers
                ]

            try:
                # Rank 1's scheduler is busy and publishes nothing while both
                # workers send.
                await send(workers[0], 1)
                await send(workers[1], 2)
                self.assertEqual(await unreceived(), [[(0, 0), (3, 30)]] * 2)
                # Each worker holds one more of 7 ids for rank 1, not sent yet.
                for worker in workers:
                    worker.unsent_to_ranks.add(1, 7)
                self.assertEqual(await unreceived(), [[(0, 0), (5, 44)]] * 2)
                for worker in workers:
                    worker.unsent_to_ranks.add(1, 7, -1)
                # Then it takes them in.
                writers[1].write(
                    LoadSnapshot(
                        dp_rank=1, total_received_reqs=3, total_received_tokens=30
                    )
                )
                self.assertEqual(await unreceived(), [[(0, 0), (0, 0)]] * 2)
            finally:
                relay.cancel()
                context.destroy(linger=0)

        try:
            asyncio.run(scenario())
        finally:
            reader.close()
            for writer in writers:
                writer.close()
            for p in (path, counts_path, unsent_path):
                if os.path.exists(p):
                    os.unlink(p)

    def test_counts_sends_only_without_elastic_ep(self):
        """The TokenizerManager counts its sends per rank and reads them for
        /v1/loads; a tokenizer worker reads the counts its
        MultiTokenizerRouter keeps for every worker. Each counts the requests
        it has not sent yet, a worker in a row it claims of the file every
        worker reads, zeroing what a dead worker left there; a dead worker's
        row nobody has claimed reads as nothing. Under elastic EP,
        where a rank's scheduler can rejoin and count from 0 again, none of
        them counts or reads, and it logs that /v1/loads reports nothing
        unreceived."""
        from sglang.srt.managers import tokenizer_manager

        module = tokenizer_manager.__name__
        port_args = SimpleNamespace(
            tokenizer_ipc_name="tok",
            scheduler_input_ipc_name="sched",
            tokenizer_worker_ipc_name="worker",
            instance_id=f"test-{os.getpid()}-{id(self)}",
        )
        counts_path = pushed_counts_path(port_args.instance_id)
        router_counts = PushedToRanks.shared(counts_path, num_dp_ranks=2, create=True)
        self.addCleanup(os.unlink, counts_path)
        router_counts.add([_generation(5, 1)])
        unsent_path = unsent_counts_path(port_args.instance_id)
        UnsentToRanks.create_shared(unsent_path, num_dp_ranks=2, num_rows=2)
        self.addCleanup(os.unlink, unsent_path)
        # Dead workers' requests left in rows 0 and 1.
        with open(unsent_path, "r+b") as f:
            buffer = mmap.mmap(f.fileno(), 0)
            for row in (0, 1):
                UnsentToRanks(2, buffer, row=row).add(1, 9)
        for workers, backend, counts in [
            (1, None, True),
            (1, "mooncake", False),
            (2, None, False),
            (2, "mooncake", False),
        ]:
            manager = SimpleNamespace(
                pushed_to_ranks=None, all_pushed_to_ranks=None, unsent_to_ranks=None
            )
            exec_args = SimpleNamespace(moe=SimpleNamespace(elastic_ep_backend=backend))
            with (
                mock.patch(f"{module}.zmq.asyncio.Context"),
                mock.patch(f"{module}.get_zmq_socket"),
                mock.patch(f"{module}.create_load_snapshot_reader"),
                mock.patch(
                    f"{module}.get_serving",
                    return_value=SimpleNamespace(tokenizer_worker_num=workers),
                ),
                mock.patch(
                    f"{module}.get_parallel",
                    return_value=SimpleNamespace(num_dp_ranks=2),
                ),
                mock.patch(f"{module}.get_exec", return_value=exec_args),
                self.assertLogs(module, "INFO") as logs,
            ):
                tokenizer_manager.logger.info("start")
                tokenizer_manager.TokenizerManager.init_ipc_channels(manager, port_args)
            self.assertEqual(manager.pushed_to_ranks is not None, counts)
            if backend is not None:
                self.assertIsNone(manager.all_pushed_to_ranks)
                self.assertIsNone(manager.unsent_to_ranks)
            elif workers == 1:
                self.assertIs(manager.all_pushed_to_ranks, manager.pushed_to_ranks)
                self.assertEqual(manager.unsent_to_ranks.num_rows, 1)
            else:
                self.assertEqual(manager.all_pushed_to_ranks.get(1), (1, 5))
                self.assertEqual(
                    (manager.unsent_to_ranks.row, manager.unsent_to_ranks.totals()[1]),
                    (0, (0, 0)),
                )
                # Another worker process takes the next row.
                with multiprocessing.get_context("fork").Pool(1) as pool:
                    self.assertEqual(pool.apply(_claim_unsent_row, (unsent_path,)), 1)
            elastic_logs = [line for line in logs.output if "Elastic EP" in line]
            self.assertEqual(len(elastic_logs), int(backend is not None))

    def test_a_worker_claims_a_row_once_a_reader_releases_it(self):
        """A worker that starts while a reader probes the only free row
        claims it as it counts its next request, so /v1/loads shows that
        request before it is sent."""
        path = _temp_path()
        self.addCleanup(os.unlink, path)
        UnsentToRanks.create_shared(path, num_dp_ranks=2, num_rows=1)
        probe = os.open(path, os.O_RDWR)
        # A reader's ``_is_live`` probe, held on the row as the worker starts.
        fcntl.lockf(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
        conn, worker_conn = multiprocessing.get_context("fork").Pipe()
        worker = multiprocessing.get_context("fork").Process(
            target=_count_once_a_row_is_free, args=(worker_conn, path)
        )
        worker.start()

        def recv():
            self.assertTrue(conn.poll(10), "the worker answers")
            return conn.recv()

        try:
            self.assertEqual(recv(), (None, None), "no row, nothing counted")
            fcntl.lockf(probe, fcntl.LOCK_UN)
            os.close(probe)
            conn.send(None)
            self.assertEqual(recv(), 1)
            with self.assertLogs("sglang.srt.managers.load_snapshot", "WARNING"):
                reader = UnsentToRanks.shared(path, num_dp_ranks=2)
            self.assertEqual(reader.totals(), [(0, 0), (1, 7)])
        finally:
            conn.send(None)
            worker.join(5)


def _count_once_a_row_is_free(conn, path):
    """A tokenizer worker in this process: counts a request of 7 ids for rank
    1 at start and again once told the row is free, reporting each time, then
    holds its row until told to exit."""
    counts = UnsentToRanks.shared(path, num_dp_ranks=2)
    conn.send((counts.row, counts.add(1, 7)))
    conn.recv()
    conn.send(counts.add(1, 7))
    conn.recv()


def _claim_unsent_row(path):
    """The row a tokenizer worker in this process claims in ``path``."""
    return UnsentToRanks.shared(path, num_dp_ranks=2).row


def _generation(num_tokens, routed_dp_rank, embeds=False):
    """A tokenized generation of ``num_tokens`` input ids (or embedding rows)
    naming ``routed_dp_rank``."""
    return TokenizedGenerateReqInput(
        rid=f"r{num_tokens}",
        input_text="",
        input_ids=None if embeds else array("q", range(num_tokens)),
        input_embeds=[[0.5]] * num_tokens if embeds else None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        routed_dp_rank=routed_dp_rank,
    )


class _FakeLoadsTokenizerManager:
    metrics_collector = None

    def __init__(self, loads):
        self.loads = loads

    async def get_loads(self, include=None, dp_rank=None):
        return [
            load for load in self.loads if dp_rank is None or load.dp_rank == dp_rank
        ]


class TestUnknownIncludeSection(CustomTestCase):
    """An unknown `include` section is a client error, not a server error.

    ``LoadSnapshot.to_dict`` was the only place that rejected a section name,
    and ``get_loads`` never reads ``include``, so the check ran after the route
    and the ``ValueError`` escaped as HTTP 500. It also could not fire at all
    when ``all`` was present or when no snapshot was read. The handler now
    validates the query itself, matching the Rust frontend of this endpoint.
    """

    def setUp(self):
        from sglang.srt.entrypoints.v1_loads import get_loads
        from sglang.srt.runtime_context import get_context

        self.get_loads = get_loads
        self.get_context = get_context

    def _run(self, manager, **kwargs):
        with self.get_context().override_server_args(
            tp_size=1, dp_size=1, pp_size=1, attn_dp_size=1
        ):
            return asyncio.run(self.get_loads(tokenizer_manager=manager, **kwargs))

    @staticmethod
    def _manager(loads=None):
        if loads is None:
            loads = [LoadSnapshot(dp_rank=0, num_running_reqs=1)]
        return _FakeLoadsTokenizerManager(loads)

    def test_json_format_rejects_an_unknown_section(self):
        manager = self._manager()

        with self.assertRaises(fastapi.HTTPException) as caught:
            self._run(manager, include="core,bogus")

        self.assertEqual(caught.exception.status_code, 400)
        self.assertIn("bogus", caught.exception.detail)

    def test_prometheus_format_rejects_an_unknown_section(self):
        manager = self._manager()

        with self.assertRaises(fastapi.HTTPException) as caught:
            self._run(manager, include="core,bogus", format="prometheus")

        self.assertEqual(caught.exception.status_code, 400)
        self.assertIn("bogus", caught.exception.detail)

    def test_all_still_means_every_section(self):
        # Parity with the Rust ``parse_include``: once ``all`` is present the
        # other names are not inspected, so this answers rather than 400.
        manager = self._manager()

        response = self._run(manager, include="all,bogus")

        self.assertEqual(len(response["loads"]), 1)

    def test_rejected_even_when_no_snapshot_is_read(self):
        # An empty snapshot set (out-of-range ``dp_rank``, or shared memory not
        # attached yet) never reached ``to_dict`` at all. The query is still
        # invalid, so it is still a 400.
        manager = self._manager([])

        with self.assertRaises(fastapi.HTTPException) as caught:
            self._run(manager, include="bogus")

        self.assertEqual(caught.exception.status_code, 400)
        self.assertIn("bogus", caught.exception.detail)

    def test_a_valid_section_still_answers(self):
        manager = self._manager()

        response = self._run(manager, include="core")

        self.assertEqual(len(response["loads"]), 1)


if __name__ == "__main__":
    unittest.main()
