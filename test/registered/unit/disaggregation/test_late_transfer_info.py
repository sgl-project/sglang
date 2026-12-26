"""Room lifecycle tests for late disaggregation TransferInfo messages."""

import threading
import time
import unittest
from collections import OrderedDict
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVSender
from sglang.srt.disaggregation.common.messages import AbortNotification, AckTarget
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.peer_info import (
    TransferInfo as MooncakeTransferInfo,
)
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.nixl.peer_info import TransferInfo as NixlTransferInfo
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.utils import pp_local_result_key
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, peer_layout
from sglang.test.mori_stub import mori_stub
from sglang.test.nixl_utils import attach_nixl_transport
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _MockPPGroup:
    def __init__(self):
        self._obj = None

    def broadcast_object(self, obj, src=0):
        if obj is not None:
            self._obj = obj
        return self._obj


class TestLateTransferInfo(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        stub = mori_stub()
        if stub is not None:
            stub.start()
            cls.addClassCleanup(stub.stop)
        from sglang.srt.disaggregation.mori.conn import MoriKVManager
        from sglang.srt.disaggregation.mori.peer_info import (
            TransferInfo as MoriTransferInfo,
        )

        cls.mori_manager_class = MoriKVManager
        cls.mori_info_class = MoriTransferInfo

    def _backend_specs(self):
        return (
            SimpleNamespace(
                name="mooncake",
                manager_class=MooncakeKVManager,
                info_class=MooncakeTransferInfo,
                peer_field="mooncake_session_id",
            ),
            SimpleNamespace(
                name="nixl",
                manager_class=NixlKVManager,
                info_class=NixlTransferInfo,
                peer_field="agent_name",
            ),
            SimpleNamespace(
                name="mori",
                manager_class=self.mori_manager_class,
                info_class=self.mori_info_class,
                peer_field="engine_key",
            ),
        )

    def _make_manager(self, manager_class):
        mgr = object.__new__(manager_class)
        mgr.request_status = {}
        mgr.transfer_infos = {}
        mgr.req_to_decode_prefix_len = {}
        mgr._status_lock = threading.Lock()
        mgr._closed_rooms = OrderedDict()
        mgr._staging_lock = threading.Lock()
        mgr._staging_outstanding = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._send_records = None
        mgr._staging_ctx = None
        mgr.deferred_bootstrap = None
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.is_mla_backend = False
        mgr.is_dummy_cp_rank = False
        mgr.sender_trace_module = None
        if manager_class is MooncakeKVManager:
            mgr.kv_shard_state_peer_only = False
            attach_mooncake_transport(
                mgr,
                None,
                sessions=("peer-0", "old-peer"),
                layout=peer_layout(kv_layer_ids=list(range(8))),
            )
        if manager_class is NixlKVManager:
            attach_nixl_transport(
                mgr,
                SimpleNamespace(
                    add_remote_agent=lambda metadata: metadata.decode("ascii")
                ),
                peers=("peer-0", "old-peer"),
            )
        if manager_class is self.mori_manager_class:
            mgr.transfer_lock = threading.Lock()
            mgr._abort_ack_lock = threading.Lock()
        mgr.enable_deferred_decode_kv_release = False
        return mgr

    @staticmethod
    def _peer_key(mgr, name):
        return (
            mgr._peers[name]
            if isinstance(mgr, (MooncakeKVManager, NixlKVManager))
            else name
        )

    @staticmethod
    def _make_info(spec, room, peer="peer-0", required_dst_info_num=1):
        return spec.info_class(
            room=room,
            endpoint="127.0.0.1",
            dst_port=9000,
            dst_kv_indices=np.array([room], dtype=np.int32),
            dst_aux_index=0,
            dst_state_indices=[],
            required_dst_info_num=required_dst_info_num,
            is_dummy=False,
            decode_prefix_len=8,
            **{spec.peer_field: peer},
        )

    @staticmethod
    def _bare_sender(mgr, room):
        sender = object.__new__(CommonKVSender)
        sender.kv_mgr = mgr
        sender.bootstrap_room = room
        sender.conclude_state = KVPoll.Success
        sender._owns_bootstrap_room = True
        return sender

    def _close_room(self, mgr, room):
        mgr.request_status[room] = KVPoll.Success
        mgr.req_to_decode_prefix_len[room] = 8
        mgr.transfer_infos[room] = {self._peer_key(mgr, "old-peer"): object()}
        self._bare_sender(mgr, room).clear()

    def _assert_room_absent(self, mgr, room):
        self.assertNotIn(room, mgr.request_status)
        self.assertNotIn(room, mgr.transfer_infos)
        self.assertNotIn(room, mgr.req_to_decode_prefix_len)

    def _wait_until(self, condition):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not condition():
            time.sleep(0.01)
        self.assertTrue(condition())

    def test_transfer_info_room_lifecycle(self):
        with self.subTest(scenario="late single peer is dropped by every backend"):
            for spec in self._backend_specs():
                with self.subTest(backend=spec.name):
                    mgr = self._make_manager(spec.manager_class)
                    self._close_room(mgr, 101)

                    mgr._on_transfer(self._make_info(spec, 101))

                    self._assert_room_absent(mgr, 101)
                    self.assertIn(101, mgr._closed_rooms)

        with self.subTest(scenario="late multi-peer fan-in leaves no partial info"):
            for spec in self._backend_specs():
                with self.subTest(backend=spec.name):
                    mgr = self._make_manager(spec.manager_class)
                    self._close_room(mgr, 102)

                    mgr._on_transfer(
                        self._make_info(spec, 102, required_dst_info_num=2)
                    )

                    self._assert_room_absent(mgr, 102)
                    self.assertEqual(mgr.transfer_infos, {})

        with self.subTest(scenario="late info does not resurrect PP consensus state"):
            group = _MockPPGroup()
            store0 = PPConsensusStore(2, 0, group)
            store1 = PPConsensusStore(2, 1, group)
            try:
                room = 103
                store0[room] = KVPoll.Success
                store1[room] = KVPoll.Success
                self._wait_until(
                    lambda: store0.collect(room) == [KVPoll.Success, KVPoll.Success]
                )
                spec = self._backend_specs()[0]
                mgr = self._make_manager(spec.manager_class)
                mgr.request_status = store1
                mgr.req_to_decode_prefix_len[room] = 8
                mgr.transfer_infos[room] = {self._peer_key(mgr, "old-peer"): object()}

                self._bare_sender(mgr, room).clear()
                self._wait_until(lambda: store0.collect(room) == [KVPoll.Success, None])
                mgr._on_transfer(self._make_info(spec, room))

                self.assertEqual(store0.collect(room), [KVPoll.Success, None])
                self.assertNotIn(room, mgr.transfer_infos)
                self.assertNotIn(room, mgr.req_to_decode_prefix_len)
            finally:
                store1.close()
                store0.close()

        with self.subTest(scenario="new room accepts info before sender init"):
            for spec in self._backend_specs():
                with self.subTest(backend=spec.name):
                    mgr = self._make_manager(spec.manager_class)
                    info = self._make_info(spec, 104)

                    mgr._on_transfer(info)
                    self.assertEqual(mgr.request_status[104], KVPoll.WaitingForInput)
                    with patch(
                        "sglang.srt.disaggregation.common.conn.get_parallel",
                        return_value=SimpleNamespace(num_dp_ranks=1),
                    ):
                        CommonKVSender(mgr, "127.0.0.1:9000", 104)

                    self.assertEqual(mgr.request_status[104], KVPoll.WaitingForInput)
                    self.assertEqual(mgr.req_to_decode_prefix_len[104], 8)
                    key = self._peer_key(mgr, "peer-0")
                    self.assertEqual(mgr.transfer_infos[104][key], info)

        with self.subTest(scenario="explicit bootstrapping reopens a cleared room"):
            for spec in self._backend_specs():
                with self.subTest(backend=spec.name):
                    mgr = self._make_manager(spec.manager_class)
                    self._close_room(mgr, 105)

                    mgr.update_status(105, KVPoll.Bootstrapping)
                    self.assertNotIn(105, mgr._closed_rooms)
                    info = self._make_info(spec, 105)
                    mgr._on_transfer(info)

                    self.assertEqual(mgr.request_status[105], KVPoll.WaitingForInput)
                    key = self._peer_key(mgr, "peer-0")
                    self.assertEqual(mgr.transfer_infos[105][key], info)
                    self.assertEqual(mgr.req_to_decode_prefix_len[105], 8)

        with self.subTest(
            scenario="mooncake _on_transfer populates pp_local_result_key before WaitingForInput"
        ):
            spec = self._backend_specs()[0]
            mgr = self._make_manager(spec.manager_class)
            mgr.pp_rank = 0
            mgr.pp_size = 2
            mgr.pp_local_result_last_stage_layers = range(4, 8)
            order = []

            class _RecordingStatus(dict):
                def __setitem__(self, key, value):
                    order.append((key, value))
                    super().__setitem__(key, value)

            mgr.request_status = _RecordingStatus()
            mgr._on_transfer(self._make_info(spec, 106))

            self.assertEqual(
                order,
                [
                    (pp_local_result_key(106), 1),
                    (106, KVPoll.WaitingForInput),
                ],
            )

        with self.subTest(scenario="closed room tombstones are bounded LRU"):
            mgr = self._make_manager(CommonKVManager)
            limit = CommonKVManager.MAX_CLOSED_ROOMS
            for room in range(limit):
                self._close_room(mgr, room)

            self.assertEqual(len(mgr._closed_rooms), limit)
            self._close_room(mgr, 0)
            self._close_room(mgr, limit)

            self.assertEqual(len(mgr._closed_rooms), limit)
            self.assertIn(0, mgr._closed_rooms)
            self.assertNotIn(1, mgr._closed_rooms)
            self.assertIn(limit, mgr._closed_rooms)

        with self.subTest(scenario="clear and on_transfer race without orphans"):
            for spec in self._backend_specs():
                with self.subTest(backend=spec.name):
                    mgr = self._make_manager(spec.manager_class)
                    start = threading.Event()
                    threads = []
                    errors = []

                    def run(action):
                        start.wait()
                        try:
                            action()
                        except BaseException as exc:
                            errors.append(exc)

                    for room in range(1000, 1032):
                        mgr.request_status[room] = KVPoll.Success
                        mgr.req_to_decode_prefix_len[room] = 8
                        mgr.transfer_infos[room] = {
                            self._peer_key(mgr, "old-peer"): object()
                        }
                        actions = (
                            self._bare_sender(mgr, room).clear,
                            partial(mgr._on_transfer, self._make_info(spec, room)),
                        )
                        for action in actions:
                            thread = threading.Thread(
                                target=run, args=(action,), daemon=True
                            )
                            thread.start()
                            threads.append(thread)

                    start.set()
                    deadline = time.monotonic() + 10
                    for thread in threads:
                        thread.join(max(0, deadline - time.monotonic()))

                    self.assertFalse(any(thread.is_alive() for thread in threads))
                    self.assertEqual(errors, [])
                    self.assertEqual(mgr.request_status, {})
                    self.assertEqual(mgr.transfer_infos, {})
                    self.assertEqual(mgr.req_to_decode_prefix_len, {})

    def test_abort_without_sender_room_lifecycle(self):
        with self.subTest(
            scenario="abort purges partial and ready room info without sender.clear()"
        ):
            for spec in self._backend_specs():
                for deferred in (False, True):
                    with self.subTest(backend=spec.name, deferred=deferred):
                        mgr = self._make_manager(spec.manager_class)
                        mgr.enable_deferred_decode_kv_release = deferred
                        mgr._send_abort_ack = lambda *args, **kwargs: None

                        # Partial multi-peer TransferInfo (status still None) + abort.
                        mgr._on_transfer(
                            self._make_info(
                                spec, 201, peer="peer-0", required_dst_info_num=2
                            )
                        )
                        self.assertIn(201, mgr.transfer_infos)
                        mgr._on_abort_notification(AbortNotification(room=201))
                        self.assertNotIn(201, mgr.transfer_infos)
                        self.assertNotIn(201, mgr.req_to_decode_prefix_len)
                        self.assertIn(201, mgr._closed_rooms)

                        # Late second peer for aborted room must be dropped.
                        mgr._on_transfer(
                            self._make_info(
                                spec, 201, peer="peer-1", required_dst_info_num=2
                            )
                        )
                        self.assertNotIn(201, mgr.transfer_infos)

                        # Single-peer WaitingForInput without KVSender + abort.
                        mgr._on_transfer(self._make_info(spec, 202))
                        self.assertIn(202, mgr.transfer_infos)
                        mgr._on_abort_notification(
                            AbortNotification(
                                room=202,
                                decode_ip="127.0.0.1",
                                decode_port=9001,
                                generation=1,
                            )
                        )
                        self.assertNotIn(202, mgr.transfer_infos)
                        self.assertNotIn(202, mgr.req_to_decode_prefix_len)
                        self.assertIn(202, mgr._closed_rooms)

                        # Late metadata arriving after abort must stay dropped until cleared.
                        mgr._on_transfer(self._make_info(spec, 202))
                        self.assertNotIn(202, mgr.transfer_infos)

                        # Clearing and starting a fresh Bootstrapping lifecycle reopens it.
                        self._bare_sender(mgr, 202).clear()
                        mgr.update_status(202, KVPoll.Bootstrapping)
                        self.assertNotIn(202, mgr._closed_rooms)
                        mgr._on_transfer(self._make_info(spec, 202))
                        self.assertIn(202, mgr.transfer_infos)

        with self.subTest(
            scenario="in-flight abort preserves info until drain; non-abort drain keeps info"
        ):
            for spec in self._backend_specs():
                with self.subTest(backend=spec.name):
                    mgr = self._make_manager(spec.manager_class)
                    mgr.enable_deferred_decode_kv_release = True
                    sent_acks = []
                    mgr._send_abort_ack = lambda room, target: sent_acks.append(
                        (room, target)
                    )

                    # Healthy chunk drain (no abort target) must keep transfer_infos.
                    mgr._on_transfer(self._make_info(spec, 203))
                    mgr._staging_outstanding[203] = 1
                    if spec.manager_class is self.mori_manager_class:
                        mgr._mark_transfer_quiescent(SimpleNamespace(room=203))
                    else:
                        mgr._staging_outstanding[203] = 0
                        mgr._maybe_ack_drained_abort(203)
                    self.assertIn(203, mgr.transfer_infos)
                    self.assertNotIn(203, mgr._closed_rooms)
                    self.assertEqual(sent_acks, [])

                    # Aborted room with active write keeps info until drain completes.
                    mgr._on_transfer(self._make_info(spec, 204))
                    mgr._staging_outstanding[204] = 1
                    mgr._on_abort_notification(
                        AbortNotification(
                            room=204,
                            decode_ip="127.0.0.1",
                            decode_port=9002,
                            generation=1,
                        )
                    )
                    self.assertIn(204, mgr.transfer_infos)
                    self.assertNotIn(204, mgr._closed_rooms)
                    self.assertEqual(sent_acks, [])

                    if spec.manager_class is self.mori_manager_class:
                        mgr._mark_transfer_quiescent(SimpleNamespace(room=204))
                    else:
                        mgr._staging_outstanding[204] = 0
                        mgr._maybe_ack_drained_abort(204)

                    self.assertEqual(
                        sent_acks, [(204, AckTarget("127.0.0.1", 9002, 1))]
                    )
                    self.assertNotIn(204, mgr.transfer_infos)
                    self.assertNotIn(204, mgr.req_to_decode_prefix_len)
                    self.assertIn(204, mgr._closed_rooms)


if __name__ == "__main__":
    unittest.main()
