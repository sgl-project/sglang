"""Deferred decode-side KV release on the NIXL backend.

NIXL posts transfers asynchronously and the worker polls their handles. The
bootstrap thread records the ACK target while a transfer is outstanding; the worker or
SHM reaper can acknowledge it only after outstanding writes have drained.
"""

import threading
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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


def _shm_transfer(*, done=False, error=None):
    owner = SimpleNamespace(_lock=threading.RLock(), pending=set())
    event = MagicMock()
    event.query.return_value = done
    handle = ShmTransfer(owner, event, object(), error)
    owner.pending.add(handle)
    return handle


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
        # Every handle settled, so the writes are over: decode is told via
        # conclude_failure, and its ABORT, which lands while the chunk is
        # still counted, must be ACKed once the worker uncounts the chunk.
        manager = _manager()
        manager.enable_staging = False
        manager._staging_ctx = None
        manager._staging_outstanding = defaultdict(int)
        manager.transfer_infos = {ROOM: {}}
        manager.exceptions = {}
        manager.check_status = MagicMock(side_effect=RuntimeError("worker error"))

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
        self.assertEqual(manager._staging_outstanding[ROOM], 0)
        self.assertNotIn(ROOM, manager._deferred_ack_poisoned_rooms)
        self.assertEqual(
            manager._sent,
            [(ROOM, AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION))],
        )
        self.assertEqual(manager._deferred_ack_targets, {})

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

    def _shm_worker(self):
        manager = _manager(status=KVPoll.Transferring)
        self._prepare_worker(manager, num_peers=1)
        manager.shm_enabled = True
        manager._shm_lock = threading.Lock()
        manager._staging_lock = threading.Lock()
        manager._shm_shutdown = threading.Event()
        manager._shm_pending_drains = []
        manager._shm_failed_native_handles = []
        manager._shm_peers = {}
        manager.kv_args.gpu_id = 0
        manager.aux_writer_tp = (1, 0)
        manager.decode_kv_args_table["decode-0"].decode_tp_rank = 0
        manager.transfer_infos[ROOM]["decode-0"].dst_aux_index = 0
        return manager

    def test_last_chunk_sends_aux_without_mapping_empty_kv(self):
        manager = self._shm_worker()
        # A failed SHM import must not block an aux-only notification.
        manager.decode_kv_args_table["decode-0"].shm_descriptor = {"items": [16]}
        manager._get_shm_peer("decode-0").error = RuntimeError("FD import failed")
        manager.failure_lock = threading.Lock()
        manager.failure_records = {}
        manager.req_to_decode_prefix_len = {}
        req = manager.transfer_infos[ROOM]["decode-0"]
        req.endpoint, req.dst_port = DECODE_IP, DECODE_PORT
        manager.send_kv_status_message = MagicMock()
        self.agent.check_xfer_state.return_value = "DONE"
        chunk = _chunk()
        chunk.prefill_kv_indices = np.array([], dtype=np.int32)
        chunk.is_last_chunk = True
        chunk.prefill_aux_index = 0
        queue = SimpleNamespace(get=MagicMock(side_effect=(chunk, KeyboardInterrupt())))
        with self.assertRaises(KeyboardInterrupt):
            manager.transfer_worker(queue)
        self.agent.initialize_xfer.assert_called_once()
        self.assertEqual(manager.request_status[ROOM], KVPoll.Success)

    def test_failed_shm_copy_drains_without_reporting_success(self):
        manager = self._shm_worker()
        handle = _shm_transfer(done=True, error=RuntimeError("partial copy"))
        manager.send_kvcache = MagicMock(return_value=[handle])
        manager.conclude_transfer = MagicMock()
        self.agent.check_xfer_state.return_value = "DONE"
        chunk = _chunk()
        chunk.is_last_chunk = True
        chunk.prefill_aux_index = 0
        queue = SimpleNamespace(get=MagicMock(side_effect=(chunk, KeyboardInterrupt())))
        with self.assertRaises(KeyboardInterrupt):
            manager.transfer_worker(queue)
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertIn(
            "SHM transfer", manager.conclude_failure.call_args.kwargs["failure_reason"]
        )
        manager.conclude_transfer.assert_not_called()
        self.assertFalse(handle.owner.pending)
        self._dispatch_abort(manager)
        self.assertEqual(
            manager._sent, [(ROOM, AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION))]
        )

    def test_unfinished_shm_copy_acks_only_after_reaper_drains(self):
        """Neither a late SHM copy nor an outstanding native state write may be acknowledged early."""
        for initial, final, reused, aux_created in (
            ("DONE", "DONE", False, False),
            ("DONE", "DONE", True, False),
            ("ERR", "ERR", False, False),
            ("PROC", "DONE", False, False),
            ("PROC", "ERR", False, False),
            ("PROC", "ERR", True, False),
            ("PROC", RuntimeError("state unreadable"), False, False),
            ("PROC", "DONE", False, True),
        ):
            with self.subTest(
                initial=initial, final=final, reused=reused, aux_created=aux_created
            ):
                manager = self._shm_worker()
                # Fail at either aux creation or the final barrier with pending state.
                handle = _shm_transfer(
                    done=aux_created,
                    error=RuntimeError("partial copy") if aux_created else None,
                )
                manager.send_kvcache = MagicMock(return_value=[handle])
                state = nixl_conn.NixlHandle(xfer=object())
                manager.maybe_send_extra = MagicMock(return_value=[state])
                dst = manager.decode_kv_args_table["decode-0"]
                dst.dst_state_data_ptrs = [[0x5000]]
                dst.dst_state_item_lens = [[16]]
                dst.dst_state_dim_per_tensor = dst.dst_state_layer_ids = None
                req = manager.transfer_infos[ROOM]["decode-0"]
                req.dst_state_indices = [[0]]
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
                    self.assertTrue(
                        manager._defer_shm_drain(newer, [_shm_transfer(done=True)])
                    )
                self._dispatch_abort(manager)
                self.assertEqual(manager._sent, [])
                with patch("torch.cuda.device"):
                    manager._reap_shm_mappings()
                    self.assertEqual(manager._sent, [])
                    if reused:
                        self.assertEqual(len(manager._shm_pending_drains), 1)
                        self.assertIs(manager._shm_pending_drains[0][0], chunk)
                        self.assertEqual(manager.send_counts(ROOM), (1, 1))
                    handle.event.query.return_value = True
                    manager._reap_shm_mappings()
                    if initial == "PROC":
                        self.assertEqual(manager._sent, [])
                        self.assertEqual(
                            manager._staging_outstanding[ROOM], 0 if reused else 1
                        )
                        self.assertNotIn(ROOM, manager._deferred_ack_poisoned_rooms)
                        self.assertTrue(manager._shm_pending_drains)
                        if isinstance(final, Exception):
                            self.agent.check_xfer_state.side_effect = final
                        else:
                            self.agent.check_xfer_state.return_value = final
                        manager._reap_shm_mappings()
                    manager._reap_shm_mappings()
                self.assertFalse(manager._shm_pending_drains)
                self.assertNotIn(ROOM, manager._deferred_ack_targets)
                if final == "DONE" or reused:
                    self.assertNotIn(ROOM, manager._deferred_ack_poisoned_rooms)
                    self.assertEqual(
                        manager._sent,
                        [(ROOM, AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION))],
                    )
                    self.assertEqual(manager._staging_outstanding[ROOM], 0)
                    self.assertFalse(handle.owner.pending)
                else:
                    self.assertEqual(manager._sent, [])
                    self.assertEqual(manager._staging_outstanding[ROOM], 1)
                    self.assertIn(ROOM, manager._deferred_ack_poisoned_rooms)
                    self.assertEqual(manager.send_counts(ROOM), (1, 0))
                if initial == "PROC" and final != "DONE":
                    self.assertEqual(manager._shm_failed_native_handles, [state])
                self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)

    def test_shm_ack_backpressure_does_not_block_other_rooms(self):
        """Retry a backpressured ACK without stalling DMA or sending it twice."""
        manager = self._shm_worker()
        manager.request_status[ROOM] = KVPoll.Failed
        manager._staging_outstanding = {ROOM: 1, ROOM + 1: 1}
        manager.attn_tp_rank = manager.pp_rank = manager.attn_cp_rank = 0
        manager.pp_size = manager.attn_cp_size = 1
        del manager._send_abort_ack
        manager._socket_lock = threading.Lock()
        manager._monitor_cache = {}
        manager._socket_send_locks = {}
        received = []
        accepting = False

        def blocked_send(parts, flags=0):
            self.assertTrue(flags & zmq.DONTWAIT)
            if not accepting:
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

            chunk = _chunk()
            chunk.room = room
            chunk.staging_counted = True
            self.assertTrue(manager._defer_shm_drain(chunk, [_shm_transfer(done=True)]))

        reap = manager._reap_shm_mappings
        with patch("torch.cuda.device"), ThreadPoolExecutor(max_workers=1) as workers:
            workers.submit(reap).result(timeout=2)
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
                    workers.submit(reap).result(timeout=2)
                monitor.recv_multipart.assert_not_called()
                old_socket.close.assert_not_called()
                self.assertIn(ROOM, manager._deferred_ack_targets)
            accepting = True
            reap()
            reap()
            old_socket.close.assert_called_once_with(linger=0)
            replacement.send_multipart.assert_called_once()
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
