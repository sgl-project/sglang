"""NIXL abort ACKs must wait for synchronous writes to finish safely."""

import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import numpy as np
from test_deferred_decode_kv_release import (
    ABORT_GENERATION,
    DeferredAbortNotificationScenarios,
    TaggedAbortNotificationScenarios,
    WorkerFailureAbortScenarios,
)

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.messages import AckTarget
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.nixl import conn as nixl_conn
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.nixl_utils import attach_nixl_transport, nixl_peer_layout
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
    manager.request_status = {} if status is None else {ROOM: status}
    manager._sent = []
    manager._send_abort_ack = lambda *args: manager._sent.append(args)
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

    def _run_chunk(self, manager, chunk):
        queue = SimpleNamespace(get=MagicMock(side_effect=[chunk, KeyboardInterrupt()]))
        with self.assertRaises(KeyboardInterrupt):
            manager.transfer_worker(queue)

    def _provoke_worker_failure(self, manager) -> None:
        self._prepare_worker(manager)
        self.agent.check_xfer_state.return_value = "ERR"
        with patch("sglang.srt.disaggregation.nixl.conn.logger.exception"):
            self._run_chunk(manager, _chunk())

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
        with patch("sglang.srt.disaggregation.nixl.conn.logger.exception"):
            self._run_chunk(manager, _chunk())

        manager.conclude_failure.assert_called_once()
        self.assertEqual(manager._staging_outstanding[ROOM], 0)
        self.assertNotIn(ROOM, manager._deferred_ack_poisoned_rooms)
        self.assertEqual(
            manager._sent,
            [(ROOM, AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION))],
        )
        self.assertEqual(manager._deferred_ack_targets, {})

    def _prepare_worker(self, manager, num_peers=1, *, dcp=False) -> None:
        """Use real NIXL submissions with a fake agent for equal-TP or DCP peers."""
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
        manager._dcp_pack_buffers = []
        manager._dcp_pack_max_tokens = 4
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[0x1000, 0x1100] if dcp else [0x1000],
            num_draft_entries=int(dcp),
            page_size=4,
            kv_data_lens=[64, 64] if dcp else [64],
            kv_item_lens=[16, 16] if dcp else [16],
            aux_data_ptrs=[0x3000],
            aux_item_lens=[64],
        )
        agent_names = [f"decode-{i}" for i in range(num_peers)]
        self.agent = MagicMock()
        self.agent.transfer.return_value = "PROC"
        self.agent.make_prepped_xfer.side_effect = lambda *args: object()
        attach_nixl_transport(
            manager,
            self.agent,
            kv=manager.kv_args.kv_data_ptrs,
            aux=manager.kv_args.aux_data_ptrs,
            peers=agent_names,
            peer_kv=[0x2000, 0x2100] if dcp else [0x2000],
            peer_layout=nixl_peer_layout(dcp_size=2, dcp_rank=0) if dcp else None,
            peer_aux=[0x4000],
            peer_dst_homogeneous_mem_kind="VRAM",
        )
        if dcp:
            for name, peer in manager._peers.items():
                manager._peers[name] = msgspec.structs.replace(
                    peer, dcp_token_item_lens=[4, 4], dcp_dst_region_indices=[0, 1]
                )
        else:
            manager._init_equal_tp_prep_handle(
                None, manager._local_keys.kv, num_slots=4
            )
            for peer in manager._peers.values():
                manager._init_equal_tp_prep_handle(
                    peer.remote, peer.keys.kv, num_slots=4
                )
        manager.transfer_infos = {
            ROOM: {
                peer: SimpleNamespace(
                    room=ROOM,
                    is_dummy=False,
                    agent_name=peer.agent_name,
                    decode_prefix_len=0,
                    dst_kv_indices=np.array([1], dtype=np.int32),
                    dst_aux_index=0,
                )
                for peer in manager._peers.values()
            }
        }
        manager.conclude_failure = MagicMock(
            side_effect=lambda **kw: manager.update_status(
                kw["bootstrap_room"], KVPoll.Failed
            )
        )
        manager._reload_invalidated_peers = MagicMock()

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
        self._run_chunk(manager, _chunk())
        self._dispatch_abort(manager)

        self.assertEqual(self.agent.transfer.call_count, 2)
        manager.conclude_failure.assert_called_once()
        self.assertEqual(manager._staging_outstanding[ROOM], 0)
        self.assertEqual(manager._sent, [])

    def test_kv_completes_before_aux_and_aux_before_success(self):
        manager = _manager()
        self._prepare_worker(manager)
        manager.req_to_decode_prefix_len = {}
        events = []
        self.agent.make_prepped_xfer.side_effect = lambda *a: "kv"
        self.agent.initialize_xfer.return_value = "aux"
        self.agent.transfer.side_effect = lambda h: events.append(("post", h)) or "PROC"
        states = iter(["PROC", "DONE", "DONE"])

        def poll(h):
            state = next(states)
            events.append((state, h))
            return state

        self.agent.check_xfer_state.side_effect = poll
        manager.conclude_transfer = lambda **kw: events.append(("status", kw["status"]))
        chunk = _chunk()
        chunk.is_last_chunk = True
        chunk.prefill_aux_index = 0
        self._run_chunk(manager, chunk)
        self.assertEqual(
            events,
            [
                ("post", "kv"),
                ("PROC", "kv"),
                ("DONE", "kv"),
                ("post", "aux"),
                ("DONE", "aux"),
                ("status", KVPoll.Success),
            ],
        )

    def test_dcp_draft_creation_failure_after_target_completes(self):
        """A draft creation error may release KV only after the target is done."""
        manager = _manager(status=KVPoll.Transferring)
        self._prepare_worker(manager, dcp=True)
        events = []

        def create(*args):
            if events:
                events.append("draft")
                self._dispatch_abort(manager)
                raise RuntimeError("draft create failed")
            events.append("target")
            return "target"

        self.agent.initialize_xfer.side_effect = create
        self.agent.check_xfer_state.side_effect = lambda h: (
            events.append("done") or "DONE"
        )
        chunk = _chunk()
        chunk.num_kv_tokens = 4
        self._run_chunk(manager, chunk)
        self.assertEqual(events, ["target", "done", "draft"])
        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertEqual(
            manager._sent, [(ROOM, AckTarget(DECODE_IP, DECODE_PORT, ABORT_GENERATION))]
        )

    def test_unconfirmed_write_stops_before_aux_and_blocks_ack(self):
        for outcome in ("ERR", RuntimeError("disconnect")):
            with self.subTest(outcome=outcome):
                manager = _manager()
                self._prepare_worker(manager)
                self.agent.check_xfer_state.side_effect = [outcome]
                chunk = _chunk()
                chunk.is_last_chunk = True
                chunk.prefill_aux_index = 0
                self._run_chunk(manager, chunk)
                self._dispatch_abort(manager)
                self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
                self.assertIn(ROOM, manager._deferred_ack_poisoned_rooms)
                self.assertEqual(manager._sent, [])
                self.agent.initialize_xfer.assert_not_called()
                manager.conclude_failure.assert_not_called()

    def test_settled_last_chunk_failure_cleans_up_room_and_releases_hold(self):
        """A settled failure on the last chunk drops per-room bookkeeping and
        unblocks deferred-allocation room reuse."""
        manager = _manager()
        self._prepare_worker(manager)
        manager._staging_outstanding = {}
        manager.defer_decode_allocation = True
        manager.req_to_decode_prefix_len = {ROOM: 4}
        manager.enable_staging = True
        manager._staging_ctx = SimpleNamespace(
            prefetched_rooms={ROOM},
            prefetch_requested={(ROOM, 0)},
        )
        self.agent.check_xfer_state.return_value = "DONE"
        chunk = _chunk()
        chunk.is_last_chunk = True
        chunk.prefill_aux_index = None
        chunk.send_record = manager.send_record(ROOM)
        manager.note_send_enqueued(ROOM)

        with patch("sglang.srt.disaggregation.nixl.conn.logger.exception"):
            self._run_chunk(manager, chunk)

        self.assertEqual(manager.request_status[ROOM], KVPoll.Failed)
        self.assertEqual(manager.send_counts(ROOM), (1, 1))
        self.assertNotIn(ROOM, manager._staging_outstanding)
        self.assertFalse(manager.staging_holds_success(ROOM))
        self.assertNotIn(ROOM, manager.transfer_infos)
        self.assertNotIn(ROOM, manager.req_to_decode_prefix_len)
        self.assertEqual(manager._staging_ctx.prefetched_rooms, set())
        self.assertEqual(manager._staging_ctx.prefetch_requested, set())

    def test_concurrent_clear_mid_transfer_cleans_up_room_bookkeeping(self):
        """Clearing a room mid-transfer must still tear down worker bookkeeping
        and drop the staging entry once the in-flight chunk finishes."""
        manager = _manager()
        self._prepare_worker(manager)
        del manager.check_status
        manager._staging_outstanding = {}
        manager.defer_decode_allocation = True
        manager.req_to_decode_prefix_len = {ROOM: 4}
        manager.enable_staging = True
        manager._staging_ctx = SimpleNamespace(
            prefetched_rooms={ROOM},
            prefetch_requested={(ROOM, 0)},
        )

        def clear_during_poll(_handle):
            manager.request_status.pop(ROOM, None)
            return "DONE"

        self.agent.check_xfer_state.side_effect = clear_during_poll
        self._run_chunk(manager, _chunk())

        self.assertNotIn(ROOM, manager._staging_outstanding)
        self.assertFalse(manager.staging_holds_success(ROOM))
        self.assertNotIn(ROOM, manager.transfer_infos)
        self.assertNotIn(ROOM, manager.req_to_decode_prefix_len)
        self.assertEqual(manager._staging_ctx.prefetched_rooms, set())
        self.assertEqual(manager._staging_ctx.prefetch_requested, set())

    def test_skipped_chunk_after_unconfirmed_write_preserves_outstanding_count(self):
        """Skipping a follow-up chunk after an unconfirmed write must not wipe
        the earlier chunk's outstanding count."""
        for cleared in (False, True):
            with self.subTest(cleared=cleared):
                manager = _manager()
                self._prepare_worker(manager)
                manager._staging_outstanding = {}
                manager.req_to_decode_prefix_len = {ROOM: 4}
                self.agent.check_xfer_state.return_value = "ERR"

                self._run_chunk(manager, _chunk())
                self.assertEqual(manager._staging_outstanding[ROOM], 1)

                if cleared:
                    manager.request_status.pop(ROOM, None)
                follow_up = _chunk()
                follow_up.is_last_chunk = True
                follow_up.send_record = manager.send_record(ROOM)
                manager.note_send_enqueued(ROOM)
                self._run_chunk(manager, follow_up)
                self._dispatch_abort(manager)

                self.assertEqual(manager._staging_outstanding.get(ROOM, 0), 1)
                self.assertEqual(manager.send_counts(ROOM), (1, 1))
                self.assertEqual(manager._sent, [])


if __name__ == "__main__":
    unittest.main()
