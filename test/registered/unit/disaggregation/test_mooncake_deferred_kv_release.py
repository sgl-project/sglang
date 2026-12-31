"""Deferred decode-side KV release on the Mooncake backend.

The bootstrap thread records the ACK target while a transfer is outstanding.
Only the transfer worker can send that ACK after its write has drained.
"""

import threading
import time
import unittest
from collections import defaultdict
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from test_deferred_decode_kv_release import (
    ABORT_GENERATION,
    DeferredAbortNotificationScenarios,
    TaggedAbortNotificationScenarios,
    WorkerFailureAbortScenarios,
)

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.srt.disaggregation.common.messages import AckTarget
from sglang.srt.disaggregation.common.utils import FastQueue, TransferKVChunk
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVSender
from sglang.srt.disaggregation.mooncake.peer_info import TransferInfo
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import is_abort_failure_reason
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROOM = 106
DECODE_IP = "10.0.0.2"
DECODE_PORT = 6000


def _manager(
    *, enabled: bool = True, status: KVPoll | None = KVPoll.WaitingForInput
) -> MooncakeKVManager:
    manager = MooncakeKVManager.__new__(MooncakeKVManager)
    manager.customized_info_enabled = False
    manager.exchange_aux_item_lens = False
    manager.enable_deferred_decode_kv_release = enabled
    manager.enable_room_queue_sharding = False
    manager.request_status = {} if status is None else {ROOM: status}
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._staging_outstanding = {}
    manager.failure_records = {}
    manager.failure_lock = threading.Lock()
    manager.check_status = lambda room: manager.request_status[room]
    manager.update_status = lambda room, value: manager.request_status.__setitem__(
        room, value
    )
    manager._sent = []
    manager._send_abort_ack = lambda *args: manager._sent.append(args)
    manager._send_multipart_locked = MagicMock()
    return manager


def _chunk() -> TransferKVChunk:
    return TransferKVChunk(
        room=ROOM,
        prefill_kv_indices=np.array([1], dtype=np.int32),
        index_slice=slice(0, 1),
        is_last_chunk=False,
        prefill_aux_index=None,
        state_indices=None,
    )


def _last_chunk() -> TransferKVChunk:
    return TransferKVChunk(
        room=ROOM,
        prefill_kv_indices=np.array([1], dtype=np.int32),
        index_slice=slice(0, 1),
        is_last_chunk=True,
        prefill_aux_index=0,
        state_indices=[[1]],
    )


def _mock_transfer_parallel(testcase) -> None:
    """transfer_worker reads get_parallel() on the last chunk, but these tests
    build managers with __new__ and never publish the parallel namespace."""
    patcher = patch(
        "sglang.srt.disaggregation.mooncake.conn.get_parallel",
        return_value=SimpleNamespace(
            enable_dsa_cache_layer_split=False,
            enable_cp_tp_group_sharing=False,
        ),
    )
    patcher.start()
    testcase.addCleanup(patcher.stop)


class TestMooncakeAbortNotification(
    DeferredAbortNotificationScenarios,
    TaggedAbortNotificationScenarios,
    WorkerFailureAbortScenarios,
    CustomTestCase,
):
    room = ROOM
    decode_ip = DECODE_IP
    decode_port = DECODE_PORT

    def setUp(self):
        _mock_transfer_parallel(self)

    def _make_abort_manager(self, status: KVPoll | None):
        return _manager(status=status)

    def test_decode_abort_records_requested_abort_reason(self):
        """A decode-side abort must conclude on prefill as an abort, not a 500."""
        for enabled in (True, False):
            with self.subTest(deferred_release=enabled):
                manager = _manager(enabled=enabled, status=KVPoll.Transferring)

                self.assertTrue(
                    manager._handle_abort_notification(self._abort_message())
                )

                self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
                # Prefill must conclude the request as an abort, not a 500.
                self.assertTrue(is_abort_failure_reason(manager.failure_records[ROOM]))

    def test_decode_abort_keeps_an_earlier_transfer_error(self):
        """Decode also sends an ABORT in reaction to a failure it did not
        initiate; that must not hide the root cause prefill already recorded."""
        for enabled in (True, False):
            with self.subTest(deferred_release=enabled):
                manager = _manager(enabled=enabled, status=KVPoll.Transferring)
                manager.record_failure(ROOM, "Failed to send kv chunk")
                manager.update_status(ROOM, KVPoll.Failed)

                self.assertTrue(
                    manager._handle_abort_notification(self._abort_message())
                )

                self.assertEqual(
                    manager.failure_records[ROOM], "Failed to send kv chunk"
                )

    def _provoke_worker_failure(self, manager) -> None:
        manager.enable_trace = False
        manager.bootstrap_port = 8998
        manager._staging_outstanding = defaultdict(int)
        manager.check_status = MagicMock(side_effect=RuntimeError("worker error"))
        queue = MagicMock()
        queue.get.return_value = _chunk()

        with self.assertRaisesRegex(RuntimeError, "Transfer thread failed"):
            manager.transfer_worker(queue, MagicMock())
        # The failed worker marks its room failed, so no wait on it hangs.
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertIn("Transfer worker failed", manager.failure_records[ROOM])
        manager.check_status = lambda room: manager.request_status[room]

    def _prepare_worker(self, manager, num_dsts: int = 1) -> None:
        """Wire transfer_worker to num_dsts decode ranks that all need the room."""
        manager.enable_trace = False
        manager.enable_staging = False
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.bootstrap_port = 8998
        manager.attn_tp_rank = manager.pp_rank = manager.attn_cp_rank = 0
        manager.pp_size = manager.attn_cp_size = 1
        manager._staging_outstanding = defaultdict(int)
        manager.session_lock = threading.Lock()
        manager.peer_failures = defaultdict(int)
        manager.failed_peer_probes = {}
        manager.failed_peers = set()
        manager.fan_in_rejections = {}
        manager.req_to_decode_prefix_len = {}
        manager.kv_args = MagicMock(
            kv_data_ptrs=[0x1000], aux_data_ptrs=[0] * 8, aux_item_lens=[64] * 8
        )
        manager._get_dsa_cache_transfer_skip_flags = lambda info: (False, False)
        peers = attach_mooncake_transport(
            manager,
            MagicMock(),
            peer_aux=[0] * 8,
            sessions=tuple(f"{DECODE_IP}:{DECODE_PORT + i}" for i in range(num_dsts)),
        )
        manager.transfer_infos = {ROOM: {}}
        for i in range(num_dsts):
            session = f"{DECODE_IP}:{DECODE_PORT + i}"
            manager.transfer_infos[ROOM][peers[session]] = TransferInfo(
                room=ROOM,
                endpoint=DECODE_IP,
                dst_port=DECODE_PORT + i,
                mooncake_session_id=session,
                dst_kv_indices=np.array([1], dtype=np.int32),
                dst_aux_index=0,
                dst_state_indices=[[1]],
                required_dst_info_num=num_dsts,
                is_dummy=False,
            )
        manager.send_kvcache = MagicMock(return_value=0)
        manager.maybe_send_extra = MagicMock(return_value=0)
        manager.send_aux = MagicMock(return_value=0)
        manager.conclude_failure = MagicMock(
            side_effect=lambda **kw: manager.update_status(
                kw["bootstrap_room"], KVPoll.Failed
            )
        )
        manager.conclude_transfer = MagicMock(
            side_effect=lambda **kw: manager.update_status(
                kw["bootstrap_room"], kw["status"]
            )
        )

    def _run_worker(self, manager, chunk: TransferKVChunk) -> None:
        queue = MagicMock()
        queue.get.side_effect = [chunk, None]
        manager.transfer_worker(queue, MagicMock())
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertEqual(manager._staging_outstanding.get(ROOM, 0), 0)

    def test_transfer_metric_spans_all_chunks_without_poll_delay(self):
        """The byte count covers both sends even when Success is polled late."""
        manager = _manager()
        self._prepare_worker(manager)
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.reports_transfer_latency = True
        manager._success_times = {}
        manager.sender_trace_module = None
        manager.deferred_bootstrap = None
        manager.enable_all_cp_ranks_for_transfer = False
        manager.is_dummy_cp_rank = False
        manager.kv_item_lens_sum = 128 * 1024**2
        manager.state_item_lens_sum = 0
        manager._kv_replica_factor = 1
        target = next(iter(manager.transfer_infos[ROOM].values()))
        target.dst_kv_indices = np.array([1, 2], dtype=np.int32)
        queue = SimpleQueue()
        manager._queue_transfer_chunk = queue.put

        with patch("sglang.srt.disaggregation.common.conn.get_parallel") as parallel:
            parallel.return_value.num_dp_ranks = 1
            sender = MooncakeKVSender(manager, "unused", ROOM)
        sender.init(2, aux_index=0)
        manager.update_status(ROOM, KVPoll.WaitingForInput)
        with patch("sglang.srt.disaggregation.common.conn.time.perf_counter") as clock:
            clock.return_value = 1.0
            sender.send(np.array([1], dtype=np.int32))
            clock.return_value = 1.2
            sender.send(np.array([2], dtype=np.int32))
            queue.put(None)
            clock.return_value = 1.3
            manager.transfer_worker(queue, MagicMock())
            clock.return_value = 2.0
            self.assertEqual(sender.poll(), KVPoll.Success)

        sender.clear()
        stats = SchedulerReqTimeStats(enable_metrics=False)
        stats.set_prefill_transfer_queue_entry_time(1.2)
        stats.set_completion_time(2.0)
        result = stats.compute_and_observe_kv_transfer_metrics(
            sender.get_transfer_metric()
        )
        self.assertAlmostEqual(result["total_mb"], 256.0)
        self.assertAlmostEqual(result["latency_ms"], 300.0)
        self.assertAlmostEqual(result["speed_gb_s"], 0.25 / 0.3)

    def _abort_on_call(self, manager):
        """A failed send whose ABORT lands while its writes may be in flight."""

        def send(*args, **kwargs):
            self._dispatch_abort(manager)
            return -1

        return send

    def _run_worker_with_failed_send(self, manager) -> None:
        """Run one chunk through transfer_worker with send_kvcache returning -1."""
        self._prepare_worker(manager)
        manager.send_kvcache.return_value = -1
        self._run_worker(manager, _chunk())
        manager.send_kvcache.assert_called_once()
        manager.conclude_failure.assert_called_once()

    def test_failed_send_never_acks_drained(self):
        # batch_transfer_sync can return -1 with the batch still writing, so a
        # failed send must leave decode to its release timeout, whether the
        # ABORT arrived mid-send or only after the Failed status.
        target = AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION)
        for name, abort_before_send in (("mid-send", True), ("after", False)):
            with self.subTest(name=name):
                manager = _manager()
                if abort_before_send:
                    manager._deferred_ack_targets[ROOM] = {
                        (target.ip, target.port): target
                    }

                self._run_worker_with_failed_send(manager)
                self.assertEqual(manager._sent, [])
                self.assertNotIn(ROOM, manager._deferred_ack_targets)

                self._dispatch_abort(manager)
                self.assertEqual(manager._sent, [])
                self.assertNotIn(ROOM, manager._deferred_ack_targets)

                # A new lifecycle of the same bootstrap_room acks again.
                manager.request_status.pop(ROOM, None)
                CommonKVManager.update_status(manager, ROOM, KVPoll.Bootstrapping)
                self._dispatch_abort(manager)
                self.assertEqual(manager._sent, [(ROOM, target)])

    def test_abort_during_failed_state_send_never_acks(self):
        """A state send that fails after an ABORT marked the room Failed must
        still withhold the drained ACK."""
        manager = _manager()
        self._prepare_worker(manager)
        manager.maybe_send_extra.side_effect = self._abort_on_call(manager)

        self._run_worker(manager, _last_chunk())

        self.assertEqual(manager._sent, [])
        self.assertIn(ROOM, manager._deferred_ack_poisoned_rooms)

    def test_failed_aux_to_one_decode_rank_never_acks(self):
        """An aux send that fails for the first decode rank must withhold the
        ACK even when the second rank stops the room before its own aux send."""
        for name, abort_during_aux in (("mid-send", True), ("dead-session", False)):
            with self.subTest(name=name):
                manager = _manager()
                self._prepare_worker(manager, num_dsts=2)
                if abort_during_aux:
                    manager.send_aux.side_effect = self._abort_on_call(manager)
                else:
                    manager.send_aux.return_value = -1
                    manager.failed_peers.add(
                        manager._peers[f"{DECODE_IP}:{DECODE_PORT + 1}"]
                    )

                self._run_worker(manager, _last_chunk())
                self._dispatch_abort(manager)

                manager.send_aux.assert_called_once()
                self.assertEqual(manager._sent, [])


class TestMooncakeLastChunkWithoutAux(CustomTestCase):
    """A PP prefill stage that sends its last chunk before its first token
    (SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND) leaves the aux write to the last stage."""

    def setUp(self):
        _mock_transfer_parallel(self)

    def test_last_chunk_without_aux_sends_state_and_concludes(self):
        manager = _manager()
        TestMooncakeAbortNotification._prepare_worker(self, manager)
        manager.pp_size = 2
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.transfer_queues = [MagicMock()]
        manager.send_record = MagicMock()
        manager.note_send_enqueued = MagicMock()
        manager.add_transfer_request(
            ROOM,
            np.array([1], dtype=np.int32),
            slice(0, 1),
            True,
            aux_index=None,
            state_indices=[[1]],
        )
        chunk = manager.transfer_queues[0].put.call_args.args[0]
        self.assertIsNone(chunk.prefill_aux_index)

        queue = MagicMock()
        queue.get.side_effect = [chunk, None]
        manager.transfer_worker(queue, MagicMock())
        manager.maybe_send_extra.assert_called_once()
        manager.send_aux.assert_not_called()
        self.assertEqual(manager.request_status[ROOM], KVPoll.Success)

    def test_only_non_last_pp_stages_can_omit_last_chunk_aux(self):
        for flag in (False, True):
            for pp_size, pp_rank in ((1, 0), (2, 0), (2, 1), (4, 2), (4, 3)):
                for is_last_chunk, aux_index in (
                    (False, None),
                    (True, None),
                    (True, 0),
                ):
                    with (
                        self.subTest(
                            flag=flag,
                            pp_size=pp_size,
                            pp_rank=pp_rank,
                            is_last_chunk=is_last_chunk,
                            aux_index=aux_index,
                        ),
                        envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.override(flag),
                    ):
                        manager = _manager(status=KVPoll.Failed)
                        manager.disaggregation_mode = DisaggregationMode.PREFILL
                        manager.pp_size = pp_size
                        manager.pp_rank = pp_rank

                        def add_chunk():
                            manager.add_transfer_request(
                                ROOM,
                                np.array([1], dtype=np.int32),
                                slice(0, 1),
                                is_last_chunk,
                                aux_index=aux_index,
                            )

                        if (
                            is_last_chunk
                            and aux_index is None
                            and pp_rank == pp_size - 1
                        ):
                            with self.assertRaises(AssertionError):
                                add_chunk()
                        else:
                            add_chunk()

    def test_only_the_request_peer_writes_the_aux(self):
        # Under KV sharding a non-peer rank sends KV pages only, even when its last
        # chunk carries an aux index; the peer writes it.
        for is_peer in (True, False):
            with self.subTest(is_peer=is_peer):
                manager = _manager()
                TestMooncakeAbortNotification._prepare_worker(self, manager)
                manager.disaggregation_mode = DisaggregationMode.PREFILL
                manager.transfer_queues = [MagicMock()]
                manager.send_record = MagicMock()
                manager.note_send_enqueued = MagicMock()
                manager.add_transfer_request(
                    ROOM,
                    np.array([1], dtype=np.int32),
                    slice(0, 1),
                    True,
                    aux_index=3,
                    state_indices=[[1]],
                )
                chunk = manager.transfer_queues[0].put.call_args.args[0]
                self.assertEqual(chunk.prefill_aux_index, 3)

                manager.kv_shard_state_peer_only = True
                manager._is_request_peer = MagicMock(return_value=is_peer)
                queue = MagicMock()
                queue.get.side_effect = [chunk, None]
                manager.transfer_worker(queue, MagicMock())
                self.assertEqual(manager.send_aux.called, is_peer)
                self.assertEqual(manager.request_status[ROOM], KVPoll.Success)


class TestPrefillReleaseAfterDrain(CustomTestCase):
    """Prefill release always waits on the count the drained ACK relies on."""

    def setUp(self):
        _mock_transfer_parallel(self)

    def test_release_covers_the_chunk_in_flight_and_queued_chunks_are_dropped(self):
        """Another rank failed the room while this rank's worker reads one chunk
        of it and has one more queued."""
        with (
            # Only the worker dropping its count may end the wait.
            envs.SGLANG_DISAGGREGATION_PREFILL_RELEASE_DRAIN_TIMEOUT.override(600),
        ):
            manager = _manager()
            TestMooncakeAbortNotification._prepare_worker(self, manager)
            # The manager's own status handling: a cleared room stays cleared.
            del manager.check_status, manager.update_status
            manager._status_lock = threading.RLock()
            manager.deferred_bootstrap = manager._staging_ctx = None
            manager._send_records = None
            reading, read_done = threading.Event(), threading.Event()
            # A failed assertion must not leave the worker blocked in the read.
            self.addCleanup(read_done.set)

            def send(*args, **kwargs):
                reading.set()
                read_done.wait()
                return 0

            manager.send_kvcache.side_effect = send
            queue = FastQueue()
            for item in (_chunk(), _chunk(), None):
                queue.put(item)
            worker = threading.Thread(
                target=manager.transfer_worker, args=(queue, MagicMock())
            )
            worker.start()
            self.assertTrue(reading.wait(timeout=10))

            sender = CommonKVSender.__new__(CommonKVSender)
            sender.kv_mgr, sender.bootstrap_room = manager, ROOM
            sender.conclude_state, sender.trace_ctx = None, MagicMock()
            req = MagicMock(disagg_kv_sender=sender, finished_reason=FINISH_ABORT())
            scheduler = SchedulerDisaggregationPrefillMixin()
            scheduler.feed_watchdog = MagicMock()
            scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
            scheduler.request_retirer = MagicMock()
            counted_at_release = []
            scheduler.request_retirer.release.side_effect = lambda *args, **kwargs: (
                counted_at_release.append(manager.awaits_dequeued_chunk(ROOM))
            )
            sleep, sleeps = time.sleep, []

            # The read ends at the wait's second sleep: a wait that gives up
            # after one releases under it.
            def chunk_ends(interval):
                sleeps.append(interval)
                self.assertLess(len(sleeps), 100000, "the count never fell")
                if len(sleeps) == 2:
                    read_done.set()
                sleep(interval)

            with (
                patch(
                    "sglang.srt.disaggregation.prefill.get_parallel",
                    return_value=SimpleNamespace(tp_rank=0),
                ),
                patch(
                    "sglang.srt.disaggregation.prefill.time.sleep",
                    side_effect=chunk_ends,
                ),
            ):
                # The room is live on this rank until the handler clears it.
                scheduler.handle_inflight_transfer_failure(req, requested_abort=True)
                self.assertNotIn(ROOM, manager.request_status)
                scheduler._release_failed_transfer_req(req)
            # The worker's count is always zero before rows are released.
            self.assertEqual(counted_at_release, [False])

            read_done.set()
            worker.join(timeout=10)
            self.assertFalse(worker.is_alive())
            # The chunk queued behind it found the room cleared: never read.
            manager.send_kvcache.assert_called_once()
            self.assertFalse(manager.awaits_dequeued_chunk(ROOM))


if __name__ == "__main__":
    unittest.main()
