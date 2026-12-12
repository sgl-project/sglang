"""Exercise NIXL's control path without registering any GPU buffers."""

import threading
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common import conn as common_conn
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.nixl import conn as nixl_conn
from sglang.srt.disaggregation.nixl.conn import (
    NixlKVManager,
    NixlKVReceiver,
    NixlKVSender,
    TransferInfo,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestNixlHandoffDeadline(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.enterContext(patch.object(nixl_conn.time, "monotonic", lambda: self.now))
        self.enterContext(patch.object(common_conn.time, "time", lambda: self.now))
        self.enterContext(
            patch.object(
                common_conn,
                "get_parallel",
                return_value=SimpleNamespace(num_dp_ranks=1),
            )
        )
        self.enterContext(
            patch.object(
                common_conn,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            )
        )
        self.enterContext(envs.SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT.override(6))
        self.prefill = self.manager()
        self.prefill.bootstrap_timeout = 3
        self.prefill.deferred_bootstrap = DeferredBootstrap(20)
        self.decode = self.manager()
        self.decode.local_ip, self.decode.rank_port = "127.0.0.1", 6000
        self.decode.waiting_timeout = 10
        self.decode_wire = []
        self.prefill._send_multipart_locked = lambda endpoint, message, **kw: (
            self.decode_wire.append(message)
        )

    @staticmethod
    def manager():
        mgr = NixlKVManager.__new__(NixlKVManager)
        mgr._status_lock = threading.RLock()
        mgr.request_status = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.connection_lock = threading.Lock()
        mgr.connection_pool = {}
        mgr.transfer_infos = {}
        mgr.req_to_decode_prefix_len = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._staging_outstanding = {}
        mgr.enable_staging = False
        mgr.enable_deferred_decode_kv_release = True
        mgr.is_dummy_cp_rank = False
        mgr.is_mla_backend = False
        mgr._prefill_unique_rank = lambda: 0
        mgr.addr_to_rooms_tracker = defaultdict(set)
        mgr.prefill_response_tracker = defaultdict(set)
        mgr.required_prefill_response_num_table = {}
        mgr._deferred_abort_generation = 0
        mgr._deferred_abort_ack_tracker = {}
        mgr.transport = SimpleNamespace(agent_name="decode-agent")
        return mgr

    def receiver(self, room=1, supports_registration=True):
        receiver = NixlKVReceiver(self.decode, "prefill:8998", room)
        self.decode.prefill_info_table = {
            receiver.bootstrap_addr: common_conn.PrefillServerInfo(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=1,
                kv_cache_dtype=None,
                follow_bootstrap_room=True,
                required_dst_info_num=1,
                required_prefill_response_num=1,
            )
        }
        receiver.bootstrap_infos = [
            {
                "rank_ip": "127.0.0.1",
                "rank_port": 6001,
                "is_dummy": False,
                "early_bootstrap_registration": supports_registration,
            }
        ]

        def send(message):
            if self.prefill._handle_abort_notification(message):
                return
            if not self.prefill._handle_bootstrap_message(message):
                self.prefill._handle_transfer_metadata(
                    TransferInfo.from_zmq(message[1:])
                )

        receiver._connect_to_bootstrap_server = Mock(
            return_value=(SimpleNamespace(send_multipart=send), threading.Lock())
        )
        with patch.object(receiver, "_setup_bootstrap_infos"):
            receiver.init(0)
        return receiver

    def deliver_to_decode(self):
        for message in self.decode_wire:
            if self.decode.handle_abort_ack_message(message):
                continue
            room, status, rank, reason = self.decode.parse_kv_status_message(message)
            self.decode.apply_prefill_status(
                bootstrap_room=room,
                status=status,
                prefill_rank=rank,
                failure_reason=reason,
            )
        self.decode_wire.clear()

    def test_prefill_timeout_reaches_decode_before_slot_allocation(self):
        receiver = self.receiver()
        sender = NixlKVSender(self.prefill, "prefill:8998", 1)
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        self.assertEqual(self.prefill.transfer_infos, {})
        self.now += 3
        self.assertEqual(sender.poll(), KVPoll.Failed)
        sender.clear()
        self.deliver_to_decode()
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        self.assertIsNone(receiver.init_time)
        self.assertIn("KVPoll.Bootstrapping", self.decode.failure_records[1])

    def test_late_metadata_cannot_reopen_retired_sender(self):
        sender = NixlKVSender(self.prefill, "prefill:8998", 1)
        receiver = self.receiver(supports_registration=False)
        receiver._connect_to_bootstrap_server.assert_not_called()
        self.now += 3
        self.assertEqual(sender.poll(), KVPoll.Failed)
        sender.clear()
        receiver.send_metadata(np.array([7], dtype=np.int32), aux_index=0)
        self.assertNotIn(1, self.prefill.transfer_infos)
        self.assertNotIn(1, self.prefill.request_status)
        self.deliver_to_decode()
        self.assertEqual(receiver.poll(), KVPoll.Failed)

        # Rejecting an old arrival must not block a normal handoff afterwards.
        next_receiver = self.receiver(room=2)
        next_sender = NixlKVSender(self.prefill, "prefill:8998", 2)
        next_receiver.send_metadata(np.array([7], dtype=np.int32), aux_index=0)
        self.assertEqual(next_sender.poll(), KVPoll.WaitingForInput)
        self.prefill.conclude_transfer(bootstrap_room=2, status=KVPoll.Success)
        # A duplicate destination for the already completed room is harmless.
        next_receiver.send_metadata(np.array([7], dtype=np.int32), aux_index=0)
        self.deliver_to_decode()
        self.assertEqual(next_receiver.poll(), KVPoll.Success)
        next_sender.clear()
        self.assertNotIn(2, self.prefill.deferred_bootstrap.rooms)

    def test_concluded_failure_notifies_each_decode_endpoint_once(self):
        sender = NixlKVSender(self.prefill, "prefill:8998", 1)
        self.prefill.deferred_bootstrap.register(1, ("127.0.0.1", 6000), fan_in=3)
        self.prefill.deferred_bootstrap.register(1, ("127.0.0.1", 6001), fan_in=3)
        # 6000 registered but has no slot, 6001 registered and sent metadata,
        # and 6002 sent metadata without registering (older decode).
        self.prefill.transfer_infos[1] = {
            str(port): SimpleNamespace(
                endpoint="127.0.0.1", dst_port=port, is_dummy=False
            )
            for port in (6001, 6002)
        }
        send = self.prefill._send_multipart_locked = Mock()
        self.prefill.conclude_failure(bootstrap_room=1, failure_reason="RDMA failed")
        self.prefill.conclude_failure(bootstrap_room=1, failure_reason="Later symptom")
        sender.clear()
        self.assertCountEqual(
            [call.args[0] for call in send.call_args_list],
            [f"tcp://127.0.0.1:{port}" for port in (6000, 6001, 6002)],
        )
        for call in send.call_args_list:
            self.assertEqual(
                self.prefill.parse_kv_status_message(call.args[1]),
                (1, KVPoll.Failed, 0, "RDMA failed"),
            )

    def test_queue_expiry_cancels_sender_that_has_not_arrived(self):
        receiver = self.receiver()
        key = "prefill:8998_0_0_0"
        self.decode.connection_pool[key] = receiver.bootstrap_infos
        receiver._connection_pool_entries[key] = receiver.bootstrap_infos
        self.now += 6
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        self.assertIn("preallocation", self.decode.failure_records[1])
        self.assertNotIn(key, self.decode.connection_pool)
        self.assertNotIn(1, self.decode._deferred_abort_ack_tracker)
        sender = NixlKVSender(self.prefill, "prefill:8998", 1)
        self.assertEqual(sender.poll(), KVPoll.Failed)

    def test_queue_expiry_before_prefill_topology_is_known(self):
        receiver = NixlKVReceiver(self.decode, "prefill:8998", 1)
        self.assertEqual(receiver.poll(), KVPoll.Bootstrapping)
        self.now += 6
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        self.assertIn("preallocation", self.decode.failure_records[1])
        self.assertNotIn(1, self.decode._deferred_abort_ack_tracker)

    def test_post_allocation_time_is_remaining_budget_and_waits_for_ack(self):
        receiver = self.receiver()
        self.now += 5
        # Metadata arriving before the prefill request is a valid ordering.
        receiver.send_metadata(np.array([7], dtype=np.int32), aux_index=0)
        sender = NixlKVSender(self.prefill, "prefill:8998", 1)
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
        self.prefill._staging_outstanding[1] = 1
        self.now += 4
        self.assertEqual(receiver.poll(), KVPoll.WaitingForInput)
        self.now += 1
        self.assertEqual(receiver.poll(), KVPoll.Failed)
        self.assertIn("KV handoff", self.decode.failure_records[1])
        self.deliver_to_decode()
        self.assertFalse(self.decode.is_abort_release_safe(1, 1))
        del self.prefill._staging_outstanding[1]
        self.prefill._maybe_ack_drained_abort(1)
        self.deliver_to_decode()
        self.assertTrue(self.decode.is_abort_release_safe(1, 1))


if __name__ == "__main__":
    unittest.main()
