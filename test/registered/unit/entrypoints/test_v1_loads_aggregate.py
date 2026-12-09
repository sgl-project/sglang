"""Unit tests for /v1/loads load snapshot response behavior."""

import asyncio
import os
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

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
    pushed_counts_path,
    slot_offset,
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
        negative count."""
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

                writers[1].write(
                    LoadSnapshot(
                        dp_rank=1, total_received_reqs=3, total_received_tokens=40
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
        generations it relays for all of them, so each worker's /v1/loads
        shows what any worker sent that the scheduler has not taken in."""
        from sglang.srt.managers.multi_tokenizer_mixin import MultiTokenizerRouter

        path, counts_path = _temp_path(), _temp_path()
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
            workers = []
            for i in range(2):
                worker = _FakeTokenizerManager(reader, dp_size=2)
                worker.tokenizer_ipc_name = f"ipc://tokenizer-worker-{i}"
                worker.send_to_scheduler = context.socket(zmq.PUSH)
                worker.send_to_scheduler.connect("inproc://workers")
                worker.all_pushed_to_ranks = PushedToRanks.shared(
                    counts_path, num_dp_ranks=2, create=False
                )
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
            for p in (path, counts_path):
                if os.path.exists(p):
                    os.unlink(p)

    def test_counts_sends_only_without_elastic_ep(self):
        """The TokenizerManager counts its sends per rank and reads them for
        /v1/loads; a tokenizer worker reads the counts its
        MultiTokenizerRouter keeps for every worker. Under elastic EP, where a
        rank's scheduler can rejoin and count from 0 again, neither counts
        nor reads, and it logs that /v1/loads reports nothing unreceived."""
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
        for workers, backend, counts in [
            (1, None, True),
            (1, "mooncake", False),
            (2, None, False),
            (2, "mooncake", False),
        ]:
            manager = SimpleNamespace(pushed_to_ranks=None, all_pushed_to_ranks=None)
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
            elif workers == 1:
                self.assertIs(manager.all_pushed_to_ranks, manager.pushed_to_ranks)
            else:
                self.assertEqual(manager.all_pushed_to_ranks.get(1), (1, 5))
            elastic_logs = [line for line in logs.output if "Elastic EP" in line]
            self.assertEqual(len(elastic_logs), int(backend is not None))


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


if __name__ == "__main__":
    unittest.main()
