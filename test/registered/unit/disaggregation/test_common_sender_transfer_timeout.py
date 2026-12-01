import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def make_sender(manager_type, room=42, *, sender_type=CommonKVSender):
    manager = object.__new__(manager_type)
    manager.disaggregation_mode = DisaggregationMode.PREFILL
    manager.request_status = {}
    manager.transfer_infos = {room: {"127.0.0.1:1234": SimpleNamespace(dst_port=1234)}}
    manager.is_dummy_cp_rank = False
    manager.enable_all_cp_ranks_for_transfer = False
    manager.attn_cp_size = 1
    manager.attn_cp_rank = 0
    manager.enable_staging = False
    manager._staging_outstanding = {}
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._num_shards = 1
    manager.transfer_queues = [queue.Queue()]
    manager._transfer_queues = manager.transfer_queues
    with get_context().override_server_args(dp_size=1, enable_trace=False):
        sender = sender_type(manager, "unused", room)
    return sender, manager, manager.transfer_queues[0]

class FakePPStatus(dict):
    """PP rank 0's request_status: local statuses plus one peer stage."""

    def __init__(self, local, peer):
        super().__init__(local)
        self.peer = peer

    def collect(self, room):
        return [self.get(room), self.peer.get(room)]


class TestCommonSenderTransferTimeout(unittest.TestCase):
    def _stuck_sender(self, status, timeout=60.0):
            """A room whose last chunk is queued but whose transfer never finishes."""
            sender, manager, _ = make_sender(MooncakeKVManager)
            manager.transfer_timeout = timeout
            manager.pp_rank = 0
            manager.deferred_bootstrap = None
            manager.failure_records = {}
            manager.failure_lock = threading.Lock()
            manager.transfer_infos[42] = {
                "10.0.0.2:7": SimpleNamespace(
                    is_dummy=False, endpoint="10.0.0.2", dst_port=7
                )
            }
            manager.send_kv_status_message = Mock()
            manager.request_status[42] = status
            sender.init(1, aux_index=9)
            sender.send(np.array([10], dtype=np.int32))
            return sender, manager

    def test_transfer_timeout_fails_a_room_that_never_finishes(self):
            for status in (KVPoll.WaitingForInput, KVPoll.Transferring):
                with self.subTest(status=status):
                    sender, manager = self._stuck_sender(status)
                    self.assertEqual(sender.poll(), status)
                    sender._last_chunk_time -= 61
                    self.assertEqual(sender.poll(), KVPoll.Failed)
                    self.assertEqual(sender.conclude_state, KVPoll.Failed)
                    self.assertEqual(manager.request_status[42], KVPoll.Failed)
                    self.assertIn("timed out after 61", manager.failure_records[42])
                    # Decode is told once, so it frees its side without waiting.
                    manager.send_kv_status_message.assert_called_once_with(
                        targets=[("10.0.0.2", 7)],
                        bootstrap_room=42,
                        status=KVPoll.Failed,
                        failure_reason=manager.failure_records[42],
                    )
                    self.assertEqual(sender.poll(), KVPoll.Failed)
                    manager.send_kv_status_message.assert_called_once()

    def test_transfer_timeout_covers_success_held_by_a_staging_chunk(self):
            sender, manager = self._stuck_sender(KVPoll.Success)
            manager._staging_outstanding[42] = 1
            self.assertEqual(sender.poll(), KVPoll.Transferring)
            sender._last_chunk_time -= 61
            self.assertEqual(sender.poll(), KVPoll.Failed)

    def test_transfer_timeout_off_or_before_the_last_chunk_never_fires(self):
            sender, manager = self._stuck_sender(KVPoll.Transferring, timeout=0)
            sender._last_chunk_time -= 10**6
            self.assertEqual(sender.poll(), KVPoll.Transferring)
            # Before its last chunk the room is still being prefilled, not transferred.
            sender, manager = self._stuck_sender(KVPoll.WaitingForInput)
            sender._last_chunk_time = None
            self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
            manager.send_kv_status_message.assert_not_called()

    def test_stage_deadline_fails_the_room_without_concluding_the_sender(self):
            # Every stage runs it before PP0 decides; only the decision concludes.
            sender, manager = self._stuck_sender(KVPoll.Transferring)
            sender.check_transfer_timeout()
            self.assertEqual(manager.request_status[42], KVPoll.Transferring)
            sender._last_chunk_time -= 61
            sender.check_transfer_timeout()
            sender.check_transfer_timeout()
            self.assertEqual(manager.request_status[42], KVPoll.Failed)
            self.assertIsNone(sender.conclude_state)
            manager.send_kv_status_message.assert_called_once()
            self.assertEqual(sender.poll(), KVPoll.Failed)

    def test_pp_release_poll_does_not_time_out_a_later_stage(self):
            # PP0's last chunk is long queued, but stage 1 has not finished its
            # forward: PP0's release poll must not count that against the timeout.
            sender, manager = self._stuck_sender(KVPoll.Success)
            manager.request_status = FakePPStatus(
                manager.request_status, {42: KVPoll.WaitingForInput}
            )
            sender._last_chunk_time -= 61
            sender.check_transfer_timeout()
            self.assertEqual(sender.poll_pp_release(), KVPoll.WaitingForInput)
            self.assertEqual(sender.poll(), KVPoll.Success)
            manager.send_kv_status_message.assert_not_called()


if __name__ == "__main__":
    unittest.main()
