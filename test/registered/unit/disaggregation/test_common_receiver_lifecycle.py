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

    def test_early_failure_observed_before_retirement_cannot_fail_replacement(self):
        self._check_failure_racing_replacement(deferred=False)

    def test_deferred_failure_observed_before_retirement_cannot_fail_replacement(self):
        self._check_failure_racing_replacement(deferred=True)

    def _check_failure_racing_replacement(self, *, deferred):
        self.decode.defer_decode_allocation = deferred
        receiver = MooncakeKVReceiver(self.decode, "prefill:8998", 42)
        observed, replaced = threading.Event(), threading.Event()

        def after_lookup():
            if observed.is_set():
                return
            locked = self.decode._status_lock.locked()
            observed.set()
            # Only an unlocked observation allows retirement before
            # the reply commits. Force that interleaving if it exists.
            if not locked and not replaced.wait(timeout=5):
                raise TimeoutError("receiver was not replaced")

        class Statuses(dict):
            def __contains__(self, key):
                present = super().__contains__(key)
                after_lookup()
                return present

            def get(self, key, default=None):
                status = super().get(key, default)
                after_lookup()
                return status

        self.decode.request_status = Statuses(self.decode.request_status)
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(
                self.decode.apply_prefill_status,
                bootstrap_room=42,
                status=KVPoll.Failed,
                prefill_rank=0,
                failure_reason="old prefill failure",
            )
            try:
                self.assertTrue(observed.wait(timeout=5))
                receiver.clear()
                self.assertNotIn(42, self.decode.failure_records)
                replacement = MooncakeKVReceiver(self.decode, "prefill:8998", 42)
            finally:
                replaced.set()
            pending.result(timeout=5)
        self.assertEqual(replacement.poll(), KVPoll.Bootstrapping)
        self.assertNotIn(42, self.decode.failure_records)
        replacement.clear()

    def test_early_recompute_error_after_retirement_leaves_new_receiver_alone(self):
        self.decode.defer_decode_allocation = False
        old = MooncakeKVReceiver(self.decode, "prefill:8998", 42)
        old.clear()
        self.decode._fail_prefill_recompute(old, "old HTTP error")
        self.assertNotIn(42, self.decode.failure_records)

        replacement = MooncakeKVReceiver(self.decode, "prefill:8998", 42)
        self.decode.apply_prefill_status(
            bootstrap_room=42,
            status=KVPoll.Failed,
            prefill_rank=0,
            failure_reason="new prefill failure",
        )
        self.decode._fail_prefill_recompute(old, "old HTTP error")
        with self.assertRaisesRegex(KVTransferError, "new prefill failure"):
            replacement.failure_exception()

    def test_specific_peer_error_supersedes_legacy_bootstrap_fallback(self):
        receiver = MooncakeKVReceiver(self.decode, "prefill:8998", 42)
        for reason in ("Prefill bootstrap failed", "state transfer failed", None):
            self.decode.apply_prefill_status(
                bootstrap_room=42,
                status=KVPoll.Failed,
                prefill_rank=0,
                failure_reason=reason,
            )
        with self.assertRaisesRegex(KVTransferError, "state transfer failed"):
            receiver.failure_exception()


if __name__ == "__main__":
    unittest.main()
