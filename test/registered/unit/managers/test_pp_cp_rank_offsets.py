import unittest
from collections import defaultdict, deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow  # noqa: E402
from sglang.srt.managers import scheduler_pp_mixin as pp_mixin  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
)
from sglang.srt.managers.scheduler_components import (  # noqa: E402
    request_receiver as receiver_mod,
)
from sglang.srt.managers.scheduler_pp_mixin import (  # noqa: E402
    SchedulerPPMixin,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestReleaseVerdictRing(CustomTestCase):
    REQUEST = ReleaseMemoryOccupationReqInput()
    RELEASED = ReleaseMemoryOccupationReqOutput(success=True, message="Success")
    REFUSED = ReleaseMemoryOccupationReqOutput(success=False, message="busy")

    def _stage(self, *, is_first_rank, is_last_rank=False, from_prev_stage=None):
        return SimpleNamespace(
            pp_group=SimpleNamespace(
                is_first_rank=is_first_rank, is_last_rank=is_last_rank
            ),
            _pp_reqs_awaiting_verdict=(),
            _pp_verdict_send_work=[],
            _pp_commit_comm_work=Mock(),
            _pp_send_pyobj_to_next_stage=Mock(return_value=["send"]),
            _pp_recv_pyobj_from_prev_stage=Mock(return_value=from_prev_stage),
            send_control_output=Mock(),
        )

    def test_a_busy_first_stage_answers_without_waiting_for_later_stages(self):
        """Later stages need the first stage's next iterations to reach the request."""
        stage = self._stage(is_first_rank=True)

        SchedulerPPMixin._pp_pass_verdict(stage, self.REFUSED, self.REQUEST)

        stage.send_control_output.assert_called_once_with(self.REFUSED, self.REQUEST)
        self.assertEqual(stage._pp_reqs_awaiting_verdict, ())

    def test_a_later_stage_passes_on_an_earlier_refusal(self):
        stage = self._stage(is_first_rank=False, from_prev_stage=[True, self.REFUSED])

        SchedulerPPMixin._pp_pass_verdict(stage, self.RELEASED, self.REQUEST)

        (sent,), _ = stage._pp_send_pyobj_to_next_stage.call_args
        self.assertEqual(sent, [True, self.REFUSED])


class _Send:
    def __init__(self):
        self.waits = 0

    def wait(self):
        self.waits += 1


class TestDecoupledHostLoopPaths(CustomTestCase):
    """Without SGLANG_ENABLE_PP_DECOUPLE_HOST a stage has no send window and no
    receive thread, and each host path makes the call it made before; with them,
    the window takes the request relay and the threads hand over what they took."""

    def setUp(self):
        # The second of two stages, one rank each.
        enter_scope(self, published_topology(pp_size=2, ranks={"world_rank": 1}))

    def test_host_sends_are_waited_at_once_without_the_window(self):
        stage = SimpleNamespace(_pp_host_send_window=None, _pp_commit_comm_work=Mock())
        work = [_Send()]

        SchedulerPPMixin._pp_commit_host_sends(stage, work)

        stage._pp_commit_comm_work.assert_called_once_with(work)

    def test_the_window_waits_a_host_send_once_it_is_its_rounds_behind(self):
        window = PPSyncSendWindow(2)
        stage = SimpleNamespace(
            _pp_host_send_window=window, _pp_commit_comm_work=Mock()
        )
        sends = []
        for _ in range(4):
            # A loop iteration: open the round, hand over the last one's sends.
            window.begin_round()
            work = [_Send()]
            sends += work
            SchedulerPPMixin._pp_commit_host_sends(stage, work)
            self.assertEqual(work, [])

        self.assertEqual([send.waits for send in sends], [1, 1, 0, 0])
        stage._pp_commit_comm_work.assert_not_called()

    def test_only_tag_zero_messages_come_from_the_relay_thread(self):
        relay = Mock(pop=Mock(return_value=["requests"]))
        stage = SimpleNamespace(
            _pp_relay_receiver=relay,
            _pp_recv_pyobj_from_prev_leader=Mock(return_value=["direct"]),
        )
        recv = SchedulerPPMixin._pp_recv_pyobj_from_prev_stage
        with patch.object(pp_mixin, "attn_cp_tp_broadcast_pyobj", lambda data: data):
            self.assertEqual(recv(stage), ["requests"])
            stage._pp_recv_pyobj_from_prev_leader.assert_not_called()
            # A verdict (tag 1) stays the loop's own blocking receive.
            self.assertEqual(recv(stage, tag=1), ["direct"])
            stage._pp_recv_pyobj_from_prev_leader.assert_called_once_with(1)
            # So does tag 0 without the thread.
            stage._pp_relay_receiver = None
            self.assertEqual(recv(stage), ["direct"])
            stage._pp_recv_pyobj_from_prev_leader.assert_called_with(0)
        relay.pop.assert_called_once_with()

    def test_a_later_stage_pulls_its_requests_from_the_relay_thread(self):
        relay = Mock(pop=Mock(return_value=["relayed"]))
        fields = dict(
            recv_from_tokenizer=None,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=None,
            model_config=None,
            max_recv_per_poll=-1,
            request_retirer=None,
            get_last_batch=lambda: None,
            rust_server_mode=False,
        )
        with (
            get_parallel().override(world_group=SimpleNamespace(cpu_group="world")),
            patch.object(
                receiver_mod, "point_to_point_pyobj", return_value=["direct"]
            ) as direct,
        ):
            receiver = receiver_mod.SchedulerRequestReceiver(
                **fields, get_pp_relay_receiver=lambda: relay
            )
            self.assertEqual(receiver._pull_raw_reqs(), ["relayed"])
            direct.assert_not_called()
            # Without the thread: the blocking receive from the first stage's leader.
            receiver = receiver_mod.SchedulerRequestReceiver(**fields)
            self.assertEqual(receiver._pull_raw_reqs(), ["direct"])
            direct.assert_called_once_with([], 1, "world", 0, 1)

    def test_a_tensor_dict_takes_its_host_half_from_the_thread(self):
        for receiver, host_part in (
            (None, None),
            (Mock(pop=Mock(return_value="host half")), "host half"),
        ):
            with self.subTest(thread=receiver is not None):
                pp_group = Mock()
                pp_group.recv_tensor_dict.return_value = {"__msg_type__": "proxy"}
                stage = SimpleNamespace(
                    _pp_tensor_dict_inbox=defaultdict(deque),
                    _pp_dict_receiver=receiver,
                    pp_group=pp_group,
                    pp_comm_stream_ctx=nullcontext(),
                    _pp_record_comm_event=Mock(return_value=None),
                )

                SchedulerPPMixin._pp_recv_typed_dict(stage, "proxy", "tp group")

                # No host half means the whole receive, as before.
                pp_group.recv_tensor_dict.assert_called_once_with(
                    all_gather_group="tp group", host_part=host_part
                )

    def test_batch_layouts_are_compared_only_with_the_window_or_the_linker(self):
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        stage = SimpleNamespace(
            enable_unified_cache_external_linker=False,
            _pp_host_send_window=None,
            _pp_layout_launch_seq=0,
            pp_group=SimpleNamespace(is_first_rank=True),
        )
        check = SchedulerPPMixin._pp_check_batch_layout
        with patch.object(pp_mixin, "_pp_batch_layout", return_value=("layout",)):
            # Nothing is attached to the proxy, as before.
            self.assertIsNone(check(stage, batch, None))
            self.assertEqual(stage._pp_layout_launch_seq, 0)

            stage._pp_host_send_window = PPSyncSendWindow(2)
            self.assertEqual(check(stage, batch, None), ("layout",))
            self.assertEqual(stage._pp_layout_launch_seq, 1)


if __name__ == "__main__":
    unittest.main()
