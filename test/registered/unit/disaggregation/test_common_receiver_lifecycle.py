import threading
import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.conn import KVTransferError
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    MooncakeKVReceiver,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestReceiverFailureLifecycle(unittest.TestCase):
    def setUp(self):
        self.decode = MooncakeKVManager.__new__(MooncakeKVManager)
        self.decode.request_status = {}
        self.decode._status_lock = threading.Lock()
        self.decode.failure_records = {}
        self.decode.failure_lock = threading.Lock()
        self.decode.prefill_response_tracker = {}
        self.decode.required_prefill_response_num_table = {}
        self.decode.addr_to_rooms_tracker = defaultdict(set)
        self.decode._deferred_ack_targets = {}
        self.decode._deferred_ack_poisoned_rooms = set()
        self.decode._staging_outstanding = {}

    def test_duplicate_receiver_does_not_consume_owners_reason(self):
        self.decode.defer_decode_allocation = True
        owner = MooncakeKVReceiver(self.decode, "prefill:8998", 42)
        duplicate = MooncakeKVReceiver(self.decode, "prefill:8998", 42)
        with self.assertRaisesRegex(KVTransferError, "Duplicate decode bootstrap room"):
            duplicate.failure_exception()
        self.assertIn(42, self.decode.request_status)
        with self.assertRaisesRegex(KVTransferError, "Duplicate decode bootstrap room"):
            owner.failure_exception()
        self.assertEqual(self.decode.failure_records, {})

    def test_retired_receiver_keeps_its_error_across_room_reuse(self):
        for deferred in (False, True):
            with self.subTest(deferred=deferred):
                self.decode.defer_decode_allocation = deferred
                receiver = MooncakeKVReceiver(self.decode, "prefill:8998", 42)
                receiver.abort()
                self.decode.apply_prefill_status(
                    bootstrap_room=42, status=KVPoll.Failed, prefill_rank=0
                )
                receiver.clear()
                self.assertNotIn(42, self.decode.request_status)
                self.assertNotIn(42, self.decode.failure_records)

                replacement = MooncakeKVReceiver(self.decode, "prefill:8998", 42)
                self.decode.apply_prefill_status(
                    bootstrap_room=42,
                    status=KVPoll.Failed,
                    prefill_rank=0,
                    failure_reason="second transfer failed",
                )
                with self.assertRaisesRegex(KVTransferError, "Aborted by AbortReq"):
                    receiver.failure_exception()
                with self.assertRaisesRegex(KVTransferError, "second transfer failed"):
                    replacement.failure_exception()

    def test_failure_reply_racing_receiver_retirement_leaves_no_record(self):
        receiver = MooncakeKVReceiver(self.decode, "prefill:8998", 42)
        checked = threading.Event()
        resume = threading.Event()

        class Statuses(dict):
            def __contains__(self, key):
                present = super().__contains__(key)
                checked.set()
                if not resume.wait(timeout=5):
                    raise TimeoutError("failure reply did not resume")
                return present

        self.decode.request_status = Statuses(self.decode.request_status)
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(
                self.decode.apply_prefill_status,
                bootstrap_room=42,
                status=KVPoll.Failed,
                prefill_rank=0,
            )
            try:
                self.assertTrue(checked.wait(timeout=5))
                receiver.clear()
            finally:
                resume.set()
            pending.result(timeout=5)
        self.assertEqual(self.decode.request_status, {})
        self.assertEqual(self.decode.failure_records, {})


if __name__ == "__main__":
    unittest.main()
