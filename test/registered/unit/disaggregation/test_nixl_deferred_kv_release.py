"""Deferred decode-side KV release on the NIXL backend.

NIXL posts transfers asynchronously and the worker polls their handles. The
bootstrap thread records the ACK target while a transfer is outstanding; only
the worker can send that ACK after every handle reaches DONE.
"""

import threading
import unittest
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import zmq
from test_deferred_decode_kv_release import (
    ABORT_GENERATION,
    DeferredAbortNotificationScenarios,
    TaggedAbortNotificationScenarios,
    WorkerFailureAbortScenarios,
)

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common.messages import AckTarget
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.nixl import conn as nixl_conn
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.nixl.intra_node_shm import ShmTransfer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.nixl_utils import attach_nixl_transport
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROOM = 11
DECODE_IP = "10.0.0.3"
DECODE_PORT = 6000


def _manager(
    *, enabled: bool = True, status: KVPoll | None = KVPoll.WaitingForInput
) -> NixlKVManager:
    manager = NixlKVManager.__new__(NixlKVManager)
    manager.shm_enabled = False
    manager.customized_info_enabled = False
    manager.exchange_aux_item_lens = False
    manager.enable_kv_packing = False
    manager.enable_deferred_decode_kv_release = enabled
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._staging_outstanding = {}
    manager._status_lock = threading.Lock()
    manager.request_status = {} if status is None else {ROOM: status}
    manager._sent = []

    def send_abort_ack(*args):
        manager._sent.append(args)
        return True

    manager._send_abort_ack = send_abort_ack
    manager.record_failure = MagicMock()
    manager.update_status = MagicMock(
        side_effect=lambda room, value: manager.request_status.__setitem__(room, value)
    )
    manager.check_status = lambda room: manager.request_status[room]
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


class TestNixlAbortNotification(
    DeferredAbortNotificationScenarios,
    TaggedAbortNotificationScenarios,
    WorkerFailureAbortScenarios,
    CustomTestCase,
):
    room = ROOM
    decode_ip = DECODE_IP
    decode_port = DECODE_PORT

    def _make_abort_manager(self, status: KVPoll | None):
        return _manager(status=status)

    def _provoke_worker_failure(self, manager) -> None:
        manager.enable_staging = False
        manager._staging_ctx = None
        manager._staging_outstanding = defaultdict(int)
        manager.transfer_infos = {ROOM: {}}
        manager.exceptions = {}
        # A handle that never settles may still be writing, so the chunk stays
        # counted and the room is poisoned instead of notified.
        manager.conclude_failure = MagicMock()
        manager._await_handles = MagicMock(return_value=(False, True))
        manager.check_status = MagicMock(side_effect=RuntimeError("worker error"))
        queue = SimpleNamespace(
            get=MagicMock(side_effect=(_chunk(), KeyboardInterrupt()))
        )

        with patch("sglang.srt.disaggregation.nixl.conn.logger.exception"):
            with self.assertRaises(KeyboardInterrupt):
                manager.transfer_worker(queue)
        manager.check_status = lambda room: manager.request_status[room]

    def test_worker_skip_between_failure_and_target_registration_still_acks(self):
        manager = _manager()
        manager._staging_outstanding[ROOM] = 1
        update_status = manager.update_status.side_effect

        def fail_then_skip(room, status):
            update_status(room, status)
            # Window 1: the worker skips after Failed but before target
            # registration, so the bootstrap thread must observe zero and ACK.
            manager._staging_outstanding.pop(room, None)
            manager._maybe_ack_drained_abort(room)

        manager.update_status = MagicMock(side_effect=fail_then_skip)

        claimed = manager._handle_abort_notification(self._abort_message())

        self.assertTrue(claimed)
        self.assertEqual(
            manager._sent,
            [(ROOM, AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION))],
        )
        self.assertEqual(manager._deferred_ack_targets, {})

    def test_settled_worker_failure_uncounts_chunk_and_acks(self):
        """Failed requests may release destinations once all writes have drained."""
        for failure in ("worker_error", "shm_copy_error"):
            with self.subTest(failure=failure):
                manager = _manager(status=KVPoll.Transferring)
                if failure == "shm_copy_error":
                    self._prepare_worker(manager, num_peers=1)
                    manager.shm_enabled = True
                    manager._shm_lock = threading.Lock()
                    manager._staging_lock = threading.Lock()
                    owner = SimpleNamespace(_lock=threading.RLock(), pending=set())
                    event = MagicMock()
                    event.query.return_value = True
                    notify = MagicMock()
                    handle = ShmTransfer(
                        owner,
                        event,
                        object(),
                        notify,
                        RuntimeError("partial copy failed"),
                    )
                    owner.pending.add(handle)
                    # Replace only the GPU submission boundary, not the barrier
                    # or worker logic which must reject success and allow drain.
                    manager.send_kvcache = MagicMock(return_value=[handle])
                else:
                    manager.enable_staging = False
                    manager._staging_ctx = None
                    manager._staging_outstanding = defaultdict(int)
                    manager.transfer_infos = {ROOM: {}}
                    manager.exceptions = {}
                    manager.check_status = MagicMock(
                        side_effect=RuntimeError("worker error")
                    )
                manager.conclude_transfer = MagicMock()

                def notify_decode(**kwargs):
                    manager.check_status = lambda room: manager.request_status[room]
                    self._dispatch_abort(manager)

                manager.conclude_failure = MagicMock(side_effect=notify_decode)
                queue = SimpleNamespace(
                    get=MagicMock(side_effect=(_chunk(), KeyboardInterrupt()))
                )
                with patch("sglang.srt.disaggregation.nixl.conn.logger.exception"):
                    with self.assertRaises(KeyboardInterrupt):
                        manager.transfer_worker(queue)

                manager.conclude_failure.assert_called_once()
                manager.conclude_transfer.assert_not_called()
                self.assertEqual(manager._staging_outstanding[ROOM], 0)
                self.assertNotIn(ROOM, manager._deferred_ack_poisoned_rooms)
                self.assertEqual(
                    manager._sent,
                    [(ROOM, AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION))],
                )
                if failure == "shm_copy_error":
                    self.assertFalse(owner.pending)
                    notify.assert_not_called()

    def _prepare_worker(self, manager, num_peers: int) -> None:
        """Wire transfer_worker to MLA decode peers over the prepped path."""
        manager.enable_staging = False
        manager._staging_ctx = None
        manager._staging_outstanding = defaultdict(int)
        manager.exceptions = {}
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.attn_tp_size = 1
        manager.transfer_source_rank = 0
        manager.src_mem_kind = "VRAM"
        manager._num_slots_src = 4
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[0x1000],
            kv_data_lens=[64],
            kv_item_lens=[16],
            aux_data_ptrs=[0x3000],
            aux_item_lens=[64],
        )
        agent_names = [f"decode-{i}" for i in range(num_peers)]
        self.agent = MagicMock()
        self.agent.make_prepped_xfer.side_effect = lambda *args: object()
        attach_nixl_transport(
            manager,
            self.agent,
            kv=[0x1000],
            aux=[0x3000],
            peers=agent_names,
            peer_kv=[0x2000],
            peer_aux=[0x4000],
        )
        manager._init_equal_tp_prep_handle("", manager._local_keys.kv, num_slots=4)
        manager.decode_kv_args_table = {}
        manager.transfer_infos = {ROOM: {}}
        for agent_name in agent_names:
            manager._init_equal_tp_prep_handle(
                agent_name, manager._peers[agent_name].keys.kv, num_slots=4
            )
            manager.decode_kv_args_table[agent_name] = SimpleNamespace(
                layout_error=None,
                shm_descriptor=None,
                decode_tp_size=1,
                requires_dcp_relayout=False,
                kv_xfer_segments=None,
                dst_homogeneous_mem_kind="VRAM",
                dst_kv_ptrs=[0x2000],
                dst_aux_ptrs=[0x4000],
                dst_aux_item_lens=None,
                dst_num_slots=None,
                gpu_id=0,
            )
            manager.transfer_infos[ROOM][agent_name] = SimpleNamespace(
                room=ROOM,
                is_dummy=False,
                agent_name=agent_name,
                dst_kv_indices=np.array([1], dtype=np.int32),
            )
        manager.conclude_failure = MagicMock(
            side_effect=lambda **kw: manager.update_status(
                kw["bootstrap_room"], KVPoll.Failed
            )
        )
        manager._reload_invalidated_peers = MagicMock()

    def test_unfinished_shm_copy_acks_only_after_reaper_drains(self):
        """A failed room must ACK late DMA completion, never unknown native writes."""
        for initial, final, reused, aux_created in (
            ("DONE", "DONE", False, False),
            ("DONE", "DONE", True, False),
            ("ERR", "ERR", False, False),
            ("PROC", "DONE", False, False),
            ("PROC", "ERR", False, False),
            ("PROC", RuntimeError("state unreadable"), False, False),
            ("PROC", "DONE", False, True),
        ):
            with self.subTest(
                initial=initial, final=final, reused=reused, aux_created=aux_created
            ):
                manager = _manager(status=KVPoll.Transferring)
                self._prepare_worker(manager, num_peers=1)
                manager.shm_enabled = True
                manager._shm_lock = threading.Lock()
                manager._staging_lock = threading.Lock()
                manager._shm_shutdown = threading.Event()
                manager._shm_pending_drains = []
                manager._shm_peers = {}
                manager.kv_args.gpu_id = 0
                owner = SimpleNamespace(_lock=threading.RLock(), pending=set())
                event = MagicMock()
                event.query.return_value = aux_created
                notify = MagicMock()
                handle = ShmTransfer(owner, event, object(), notify)
                if aux_created:
                    # Reach the final barrier with a settled SHM error and
                    # a posted native write that will complete after timeout.
                    handle.error = RuntimeError("partial copy failed")
                owner.pending.add(handle)
                manager.send_kvcache = MagicMock(return_value=[handle])
                state = nixl_conn.NixlHandle(xfer=object())
                manager.maybe_send_extra = MagicMock(return_value=[state])
                manager.aux_writer_tp = (1, 0)
                dst = manager.decode_kv_args_table["decode-0"]
                dst.decode_tp_rank = 0
                dst.dst_state_data_ptrs = [[0x5000]]
                dst.dst_state_item_lens = [[16]]
                dst.dst_state_dim_per_tensor = dst.dst_state_layer_ids = None
                req = manager.transfer_infos[ROOM]["decode-0"]
                req.dst_state_indices = [[0]]
                req.dst_aux_index = 0
                self.agent.initialize_xfer.return_value = (
                    object() if aux_created else None
                )
                self.agent.check_xfer_state.return_value = initial
                chunk = _chunk()
                chunk.is_last_chunk = True
                chunk.prefill_aux_index = 0
                chunk.state_indices = [[0]]
                chunk.send_record = manager.send_record(ROOM)
                manager.note_send_enqueued(ROOM)
                queue = SimpleNamespace(
                    get=MagicMock(side_effect=(chunk, KeyboardInterrupt()))
                )
                with patch.object(nixl_conn, "NIXL_ERR_SETTLE_TIMEOUT_S", 0):
                    with self.assertRaises(KeyboardInterrupt):
                        manager.transfer_worker(queue)
                self.agent.initialize_xfer.assert_called_once()
                if reused:
                    manager._forget_sends(ROOM)
                    manager.note_send_enqueued(ROOM)
                    manager._staging_outstanding[ROOM] = 1
                    # A new generation can drain before the old copy. More than
                    # one index also catches accidental dataclass value equality.
                    chunk.prefill_kv_indices = np.array([1, 2], dtype=np.int32)
                    newer = _chunk()
                    newer.prefill_kv_indices = np.array([3, 4], dtype=np.int32)
                    newer.send_record = manager.send_record(ROOM)
                    newer.staging_counted = True
                    new_owner = SimpleNamespace(_lock=threading.RLock(), pending=set())
                    new_event = MagicMock()
                    new_event.query.return_value = True
                    new_handle = ShmTransfer(new_owner, new_event, object(), notify)
                    new_owner.pending.add(new_handle)
                    self.assertTrue(manager._defer_shm_drain(newer, [new_handle]))
                self._dispatch_abort(manager)
                self.assertEqual(manager._sent, [])
                with patch("torch.cuda.device", side_effect=lambda _: nullcontext()):
                    manager._reap_shm_mappings()
                    self.assertEqual(manager._sent, [])
                    if reused:
                        self.assertEqual(len(manager._shm_pending_drains), 1)
                        self.assertIs(manager._shm_pending_drains[0][0], chunk)
                        self.assertEqual(manager.send_counts(ROOM), (1, 1))
                    event.query.return_value = True
                    manager._reap_shm_mappings()
                    if initial == "PROC":
                        self.assertEqual(manager._sent, [])
                        self.assertEqual(manager._staging_outstanding[ROOM], 1)
                        self.assertNotIn(ROOM, manager._deferred_ack_poisoned_rooms)
                        self.assertTrue(manager._shm_pending_drains)
                        if isinstance(final, Exception):
                            self.agent.check_xfer_state.side_effect = final
                        else:
                            self.agent.check_xfer_state.return_value = final
                        manager._reap_shm_mappings()
                    manager._reap_shm_mappings()
                if final == "DONE":
                    self.assertEqual(
                        manager._sent,
                        [(ROOM, AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION))],
                    )
                    self.assertEqual(manager._staging_outstanding[ROOM], 0)
                    self.assertFalse(owner.pending)
                else:
                    self.assertEqual(manager._sent, [])
                    self.assertEqual(manager._staging_outstanding[ROOM], 1)
                    if initial == "ERR":
                        self.assertIn(ROOM, manager._deferred_ack_poisoned_rooms)
                notify.assert_not_called()
                self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)

    def test_shm_ack_backpressure_does_not_block_other_rooms(self):
        """Retry a backpressured ACK without stalling DMA or sending it twice."""
        manager = _manager(status=KVPoll.Failed)
        manager.shm_enabled = True
        manager._shm_lock = threading.Lock()
        manager._staging_lock = threading.Lock()
        manager._shm_peers = {}
        manager.kv_args = SimpleNamespace(gpu_id=0)
        manager._staging_outstanding = {ROOM: 1, ROOM + 1: 1}
        manager.attn_tp_rank = manager.pp_rank = manager.attn_cp_rank = 0
        manager.pp_size = manager.attn_cp_size = 1
        del manager._send_abort_ack
        manager._socket_lock = threading.Lock()
        manager._monitor_cache = {}
        manager._socket_send_locks = {}
        entered, release = threading.Event(), threading.Event()
        received, errors = [], []
        accepting = False

        def blocked_send(parts, flags=0):
            entered.set()
            if not flags & zmq.DONTWAIT:
                release.wait(5)
            elif not accepting:
                raise zmq.Again()
            received.append(legacy.parse_abort_ack(parts))

        manager._socket_cache = {}
        for room, port in ((ROOM, DECODE_PORT), (ROOM + 1, DECODE_PORT + 1)):
            endpoint = f"tcp://{DECODE_IP}:{port}"
            manager._socket_send_locks[endpoint] = threading.Lock()
            manager._socket_cache[endpoint] = MagicMock(
                send_multipart=blocked_send
                if room == ROOM
                else lambda parts, flags=0: received.append(
                    legacy.parse_abort_ack(parts)
                )
            )
            manager.register_deferred_ack_target(
                room, AckTarget(DECODE_IP, port, ABORT_GENERATION)
            )

        def completed_chunk(room):
            owner = SimpleNamespace(_lock=threading.RLock(), pending=set())
            event = MagicMock()
            event.query.return_value = True
            handle = ShmTransfer(owner, event, object(), lambda: None)
            owner.pending.add(handle)
            handle.abandon()
            chunk = _chunk()
            chunk.room = room
            chunk.staging_counted = True
            return chunk, [handle], []

        manager._shm_pending_drains = [
            completed_chunk(ROOM),
            completed_chunk(ROOM + 1),
        ]

        def reap():
            try:
                manager._reap_shm_mappings()
            except Exception as exc:
                errors.append(exc)

        with patch("torch.cuda.device", side_effect=lambda _: nullcontext()):
            thread = threading.Thread(target=reap)
            thread.start()
            try:
                self.assertTrue(entered.wait(5))
                thread.join(1)
                self.assertFalse(thread.is_alive(), "ACK send stalled the reaper")
            finally:
                release.set()
                thread.join(5)
            self.assertEqual(errors, [])
            self.assertEqual([ack.room for ack in received], [ROOM + 1])
            self.assertIn(ROOM, manager._deferred_ack_targets)
            self.assertNotIn(ROOM + 1, manager._deferred_ack_targets)
            self.assertEqual(manager._staging_outstanding, {ROOM: 0, ROOM + 1: 0})
            self.assertFalse(manager._shm_pending_drains)

            endpoint = f"tcp://{DECODE_IP}:{DECODE_PORT}"
            # Queue a disconnect while the worker owns the endpoint. A retry
            # must leave the event and old socket alone until the lock is free.
            old_socket = manager._socket_cache[endpoint]
            monitor = manager._monitor_cache[endpoint] = MagicMock()
            monitor.recv_multipart.return_value = [b"disconnected"]
            manager._zmq_ctx = MagicMock()
            replacement = manager._zmq_ctx.socket.return_value
            replacement.send_multipart.side_effect = blocked_send
            for lock in (manager._socket_lock, manager._socket_send_locks[endpoint]):
                with lock:
                    thread = threading.Thread(target=reap)
                    thread.start()
                    thread.join(1)
                    waiting = thread.is_alive()
                thread.join(5)
                self.assertFalse(waiting, "ACK waited for a busy socket lock")
                monitor.recv_multipart.assert_not_called()
                old_socket.close.assert_not_called()
                self.assertIn(ROOM, manager._deferred_ack_targets)
            accepting = True
            reap()
            reap()
            old_socket.close.assert_called_once_with(linger=0)
            replacement.send_multipart.assert_called_once()
        self.assertEqual(errors, [])
        self.assertEqual([ack.room for ack in received], [ROOM + 1, ROOM])
        self.assertEqual(manager._deferred_ack_targets, {})
        self.assertEqual(manager._staging_outstanding, {ROOM: 0, ROOM + 1: 0})

    def test_rejected_post_never_acks(self):
        """NIXL raises when it rejects a post and does not wait for writes it
        already put on the wire, so after the first decode peer's write is DONE
        and the second peer's post raises, neither an ABORT that arrived
        mid-transfer nor a later one may be ACKed."""
        manager = _manager(status=KVPoll.Transferring)
        self._prepare_worker(manager, num_peers=2)
        posts = iter(("PROC", nixl_conn._NIXL_TRANSPORT_ERRORS[0]("NIXL_ERR_BACKEND")))

        def post(handle):
            result = next(posts)
            if isinstance(result, Exception):
                self._dispatch_abort(manager)
                raise result
            return result

        self.agent.transfer.side_effect = post
        self.agent.check_xfer_state.return_value = "DONE"
        queue = SimpleNamespace(
            get=MagicMock(side_effect=(_chunk(), KeyboardInterrupt()))
        )

        with self.assertRaises(KeyboardInterrupt):
            manager.transfer_worker(queue)
        self._dispatch_abort(manager)

        self.assertEqual(self.agent.transfer.call_count, 2)
        manager.conclude_failure.assert_called_once()
        self.assertEqual(manager._staging_outstanding[ROOM], 0)
        self.assertEqual(manager._sent, [])


if __name__ == "__main__":
    unittest.main()
