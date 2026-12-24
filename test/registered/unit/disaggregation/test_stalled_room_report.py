"""A PD request stuck between prefill and decode names the missing message.

Decode's destinations reach every prefill stage from every decode rank, and one
lost message parks the request until the waiting timeout. Both roles report the
room once, long before that, with what each of them has seen.
"""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.base import KVPoll  # noqa: E402
from sglang.srt.disaggregation.common import conn  # noqa: E402
from sglang.srt.disaggregation.fake.conn import FakeKVSender  # noqa: E402
from sglang.srt.disaggregation.pp_consensus_store import (  # noqa: E402
    PPConsensusStore,
)
from sglang.srt.disaggregation.prefill import (  # noqa: E402
    SchedulerDisaggregationPrefillMixin,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROOM = 7
LATE = conn.STALLED_ROOM_REPORT_S + 1


def _prefill_manager(*, pp_rank, status, ranks, stages=()):
    store = Mock(spec=PPConsensusStore)
    store.get.return_value = status
    store.collect.return_value = list(stages)
    manager = SimpleNamespace(
        pp_rank=pp_rank,
        request_status=store,
        transfer_infos={
            ROOM: {
                f"s{rank}": SimpleNamespace(required_dst_info_num=4) for rank in ranks
            }
        },
        decode_kv_args_table={
            f"s{rank}": SimpleNamespace(dst_tp_rank=rank) for rank in range(4)
        },
    )
    manager.describe_bootstrap = MethodType(
        conn.CommonKVManager.describe_bootstrap, manager
    )
    return manager


def _sender(manager, readiness_time):
    sender = SimpleNamespace(
        kv_mgr=manager,
        bootstrap_room=ROOM,
        _readiness_time=readiness_time,
        _stall_reported=False,
    )
    sender.report_stalled_bootstrap = MethodType(
        conn.CommonKVSender.report_stalled_bootstrap, sender
    )
    return sender


class TestStalledRoomReport(CustomTestCase):
    def _poll(self, sender, now):
        """One scheduler poll of a parked request that is still bootstrapping."""
        scheduler = SimpleNamespace()
        req = SimpleNamespace(disagg_kv_sender=sender)
        with (
            patch.object(conn.time, "time", return_value=now),
            patch.object(conn.logger, "warning") as warning,
        ):
            finalized = SchedulerDisaggregationPrefillMixin.handle_pending_bootstrap(
                scheduler, req, KVPoll.Bootstrapping
            )
        self.assertFalse(finalized)
        return [call.args[0] % call.args[1:] for call in warning.call_args_list]

    def test_stage_names_the_decode_ranks_it_heard_from(self):
        manager = _prefill_manager(
            pp_rank=2, status=KVPoll.Bootstrapping, ranks=[0, 1, 3]
        )
        sender = _sender(manager, readiness_time=100.0)
        self.assertEqual(self._poll(sender, 100.0 + LATE - 2), [])
        (text,) = self._poll(sender, 100.0 + LATE)
        self.assertIn("destinations=3/4 from decode ranks [0, 1, 3]", text)
        self.assertNotIn("stage statuses", text)
        self.assertEqual(self._poll(sender, 100.0 + 2 * LATE), [])

    def test_stage_zero_adds_every_stage_status(self):
        stages = [KVPoll.WaitingForInput, None, KVPoll.Bootstrapping]
        manager = _prefill_manager(
            pp_rank=0, status=KVPoll.WaitingForInput, ranks=[0], stages=stages
        )
        (text,) = self._poll(_sender(manager, 100.0), 100.0 + LATE)
        self.assertIn(f"stage statuses {stages}", text)

    def test_room_without_any_destination_is_described(self):
        manager = _prefill_manager(pp_rank=1, status=KVPoll.Bootstrapping, ranks=[])
        (text,) = self._poll(_sender(manager, 100.0), 100.0 + LATE)
        self.assertIn("destinations=0/unknown from decode ranks []", text)

    def test_queued_and_fake_requests_stay_silent(self):
        manager = _prefill_manager(pp_rank=1, status=KVPoll.Bootstrapping, ranks=[])
        self.assertEqual(self._poll(_sender(manager, None), 100.0 + LATE), [])
        fake = FakeKVSender(manager, "", ROOM)
        self.assertEqual(self._poll(fake, 100.0 + LATE), [])

    def test_decode_names_the_prefill_ranks_that_finished(self):
        receiver = SimpleNamespace(
            bootstrap_room=ROOM,
            init_time=100.0,
            _stall_reported=False,
            kv_mgr=SimpleNamespace(
                waiting_timeout=1800.0,
                prefill_response_tracker={ROOM: {2, 0}},
                required_prefill_response_num_table={ROOM: 4},
            ),
        )
        check = conn.CommonKVReceiver._check_waiting_timeout
        with patch.object(conn.logger, "warning") as warning:
            for now in (100.0 + LATE - 2, 100.0 + LATE, 100.0 + 2 * LATE):
                with patch.object(conn.time, "time", return_value=now):
                    self.assertIsNone(check(receiver))
        (call,) = warning.call_args_list
        self.assertIn(
            "2 of 4 prefill ranks finished: [0, 2]", call.args[0] % call.args[1:]
        )


if __name__ == "__main__":
    unittest.main()
