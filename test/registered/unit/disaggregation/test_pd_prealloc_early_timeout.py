import threading
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVReceiver,
    KVTransferError,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeMonotonicClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _StubKVManager(CommonKVManager):
    def __init__(self, policy="early", timeout=5.0):
        self.defer_decode_allocation = False
        self.exchange_aux_item_lens = False
        self.enable_deferred_decode_kv_release = True
        self.enable_staging = False
        self.attn_tp_size = 1
        self.local_ip = "127.0.0.1"
        self.rank_port = 15000
        self.waiting_timeout = timeout
        self._status_lock = threading.Lock()
        self.failure_lock = threading.Lock()
        self.request_status = {}
        self.failure_records = {}
        self.addr_to_rooms_tracker = defaultdict(set)
        self.prefill_response_tracker = {}
        self.required_prefill_response_num_table = {}
        self._deferred_abort_ack_tracker = {}
        self._deferred_abort_generation = 0
        self._deferred_abort_lock = threading.Lock()
        self._deferred_ack_targets = {}
        self._deferred_ack_poisoned_rooms = set()
        self._staging_outstanding = {}
        self._send_records = None
        self.deferred_bootstrap = None
        self.prefill_info_table = {
            "127.0.0.1:16000": SimpleNamespace(
                decode_allocation_policy=policy,
                attn_tp_size=1,
                attn_cp_size=1,
                pp_size=1,
                target_tp_rank=0,
                target_tp_ranks=[0],
                target_cp_ranks=[0],
                target_pp_ranks=[0],
                required_dst_info_num=1,
                required_prefill_response_num=1,
                aux_item_lens=None,
                header_ver=None,
            )
        }


def _make_receiver(
    mgr: _StubKVManager, room: int, *, num_ranks: int = 1
) -> CommonKVReceiver:
    r = CommonKVReceiver(mgr, "127.0.0.1:16000", bootstrap_room=room)
    infos = [
        {"rank_ip": "127.0.0.1", "rank_port": 16001 + i, "is_dummy": False}
        for i in range(num_ranks)
    ]
    r._setup_bootstrap_infos = lambda: setattr(r, "bootstrap_infos", infos)
    r.invalidate_cached_bootstrap_infos = lambda: None
    r._connect_to_bootstrap_server = lambda info: (
        SimpleNamespace(send_multipart=lambda *_: None),
        threading.Lock(),
    )
    mgr.build_transfer_frames = lambda **kw: [b"META"]
    return r


class TestPDPreallocEarlyTimeout(unittest.TestCase):
    def test_early_timeout_before_publication_avoids_ack_registration(self):
        clock = _FakeMonotonicClock(1000.0)
        mgr = _StubKVManager("early", timeout=5.0)
        with (
            patch("sglang.srt.disaggregation.common.conn.time.time", side_effect=clock),
            patch(
                "sglang.srt.disaggregation.common.conn.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            ),
        ):
            r = _make_receiver(mgr, room=801)
            r.init(0)
            self.assertEqual(r._wait_start_time, 1000.0)
            self.assertIsNone(r.init_time)
            self.assertFalse(r._metadata_published)

            clock.advance(4.9)
            self.assertEqual(r.poll(), KVPoll.WaitingForInput)

            clock.advance(0.1)
            self.assertEqual(r.poll(), KVPoll.Failed)
            self.assertEqual(mgr.request_status[801], KVPoll.Failed)
            self.assertNotIn(801, mgr._deferred_abort_ack_tracker)
            with self.assertRaisesRegex(KVTransferError, "timed out"):
                r.failure_exception()
            self.assertNotIn(801, mgr.request_status)
            self.assertNotIn(801, mgr._deferred_abort_ack_tracker)

    def test_prefill_complete_waiting_timeout_before_publication(self):
        clock = _FakeMonotonicClock(2000.0)
        mgr = _StubKVManager("prefill_complete", timeout=5.0)
        mgr.defer_decode_allocation = True
        with (
            patch("sglang.srt.disaggregation.common.conn.time.time", side_effect=clock),
            patch(
                "sglang.srt.disaggregation.common.conn.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="prefill_complete"
                ),
            ),
        ):
            r = _make_receiver(mgr, room=803)
            r.init(0)
            mgr.update_status(803, KVPoll.WaitingForInput)

            clock.advance(2.0)
            self.assertEqual(r.poll(), KVPoll.WaitingForInput)
            self.assertIsNone(r.init_time)
            self.assertEqual(r._wait_start_time, 2002.0)

            clock.advance(4.9)
            self.assertEqual(r.poll(), KVPoll.WaitingForInput)

            clock.advance(0.1)
            self.assertEqual(r.poll(), KVPoll.Failed)
            self.assertNotIn(803, mgr._deferred_abort_ack_tracker)

    def test_send_metadata_resets_deadline_after_full_send(self):
        clock = _FakeMonotonicClock(3000.0)
        mgr = _StubKVManager("early", timeout=5.0)
        with (
            patch("sglang.srt.disaggregation.common.conn.time.time", side_effect=clock),
            patch(
                "sglang.srt.disaggregation.common.conn.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            ),
        ):
            r = _make_receiver(mgr, room=804, num_ranks=2)
            r.init(0)
            r.required_dst_info_num = 2
            r._send_bootstrap_message = lambda **kw: True

            clock.advance(4.0)
            self.assertEqual(r.poll(), KVPoll.WaitingForInput)

            r.send_metadata(kv_indices=[1, 2], aux_index=0)
            self.assertTrue(r._metadata_published)
            self.assertEqual(r.init_time, 3004.0)
            self.assertEqual(r._wait_start_time, 3004.0)

            # Past the initial pre-publication deadline (3000 + 5), but within
            # the reset post-publication transfer deadline (3004 + 5).
            clock.advance(3.0)
            self.assertEqual(r.poll(), KVPoll.WaitingForInput)

            clock.advance(2.0)
            self.assertEqual(r.poll(), KVPoll.Failed)
            self.assertIn(804, mgr._deferred_abort_ack_tracker)

    def test_partial_send_metadata_preserves_deferred_ack_registration(self):
        clock = _FakeMonotonicClock(4000.0)
        mgr = _StubKVManager("early", timeout=10.0)
        with (
            patch("sglang.srt.disaggregation.common.conn.time.time", side_effect=clock),
            patch(
                "sglang.srt.disaggregation.common.conn.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            ),
        ):
            r = _make_receiver(mgr, room=802, num_ranks=2)
            r.init(0)
            r.required_dst_info_num = 2
            calls = [True, False]
            r._send_bootstrap_message = lambda **kw: calls.pop(0)
            r.send_metadata(kv_indices=[1, 2], aux_index=0)
            self.assertIsNone(r.init_time)
            self.assertTrue(r._metadata_published)
            r.abort()
            self.assertIn(802, mgr._deferred_abort_ack_tracker)

            # A partial send followed by waiting timeout also preserves ACK registration.
            r_timeout = _make_receiver(mgr, room=805, num_ranks=2)
            r_timeout.init(0)
            r_timeout.required_dst_info_num = 2
            timeout_calls = [True, False]
            r_timeout._send_bootstrap_message = lambda **kw: timeout_calls.pop(0)
            clock.advance(2.0)
            r_timeout.send_metadata(kv_indices=[3, 4], aux_index=0)
            self.assertIsNone(r_timeout.init_time)
            self.assertTrue(r_timeout._metadata_published)

            clock.advance(8.0)
            self.assertEqual(r_timeout.poll(), KVPoll.Failed)
            self.assertIn(805, mgr._deferred_abort_ack_tracker)
