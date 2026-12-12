import unittest
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import (  # noqa: E402
    EndWeightUpdateReqInput,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromDiskReqOutput,
    UpdateWeightsFromTensorReqInput,
    UpdateWeightsFromTensorReqOutput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_pp_mixin import (  # noqa: E402
    SchedulerPPMixin,
)
from sglang.srt.runtime_context import get_context, get_parallel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestReleaseVerdictRing(CustomTestCase):
    def test_a_previously_relayed_update_waits_for_its_predecessor_before_loading(self):
        """A request copied while a retract pause held dispatch has no later
        mutation of stage zero's request. Its verdict must gate local mutation."""
        routes = (
            (
                UpdateWeightFromDiskReqInput(model_path="checkpoint"),
                UpdateWeightFromDiskReqOutput,
            ),
            (
                UpdateWeightsFromTensorReqInput(serialized_named_tensors=[b"", b""]),
                UpdateWeightsFromTensorReqOutput,
            ),
        )
        for request, reply_type in routes:
            for earlier_loaded in (False, True):
                with self.subTest(
                    route=type(request).__name__, earlier_loaded=earlier_loaded
                ):
                    events = []
                    is_load = hasattr(reply_type, "weights_loaded")
                    earlier = reply_type(
                        success=False,
                        message="earlier refusal",
                        **({"weights_loaded": earlier_loaded} if is_load else {}),
                    )
                    local = reply_type(
                        success=True,
                        message="ok",
                        **({"weights_loaded": True} if is_load else {}),
                    )
                    scheduler = Scheduler.__new__(Scheduler)
                    scheduler.kv_release_gate = None
                    scheduler.scheduler_stage_metrics = None
                    scheduler.session_controller = SimpleNamespace(
                        maybe_reap=lambda now: None
                    )
                    scheduler.flush_wrapper = SimpleNamespace(
                        check_pending=lambda: None
                    )
                    scheduler.checkpoint_manager = SimpleNamespace(
                        check_pending=lambda: None
                    )
                    scheduler.external_corpus_manager = None
                    scheduler.enable_unified_cache_external_linker = False
                    scheduler.rust_server = None
                    scheduler.send_control_output = Mock()
                    scheduler.pp_group = SimpleNamespace(
                        is_first_rank=False, is_last_rank=False
                    )
                    scheduler.weight_updater = SimpleNamespace(
                        defer_control_request=lambda req: False,
                        discard_tensor_payload=Mock(),
                    )
                    scheduler._pp_verdict_send_work = []
                    scheduler._pp_send_pyobj_to_next_stage = Mock(return_value=[])
                    scheduler._pp_recv_pyobj_from_prev_stage = lambda **kwargs: (
                        events.append("verdict") or (True, earlier)
                    )
                    scheduler._request_dispatcher = lambda req: (
                        events.append("mutate") or local
                    )
                    with (
                        get_context().override_server_args(),
                        get_parallel().override(pp_size=2, pp_rank=1),
                    ):
                        scheduler.process_input_requests([request])
                    should_mutate = isinstance(request, EndWeightUpdateReqInput) or (
                        is_load and earlier_loaded
                    )
                    self.assertEqual(
                        events, ["verdict", "mutate"] if should_mutate else ["verdict"]
                    )
                    if (
                        isinstance(request, UpdateWeightsFromTensorReqInput)
                        and not earlier_loaded
                    ):
                        scheduler.weight_updater.discard_tensor_payload.assert_called_once_with(
                            request
                        )
                    else:
                        scheduler.weight_updater.discard_tensor_payload.assert_not_called()
                    (sent,), _ = scheduler._pp_send_pyobj_to_next_stage.call_args
                    self.assertFalse(sent[1].success)
                    self.assertIn("earlier refusal", sent[1].message)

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
            _pp_finish_weight_session=Mock(),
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

    def test_disk_reload_folds_later_loads_even_when_the_first_flush_failed(self):
        """A stage-zero flush refusal cannot publish a checkpoint a later
        stage failed to load; all successful loads must still publish that path."""
        request = UpdateWeightFromDiskReqInput(model_path="checkpoint")
        for first_flushed, later_loaded, later_flushed in (
            (True, True, True),
            (False, True, True),
            (False, False, True),
            (True, True, False),
        ):
            with self.subTest(
                first_flushed=first_flushed,
                later_loaded=later_loaded,
                later_flushed=later_flushed,
            ):
                first = self._stage(is_first_rank=True)
                local = UpdateWeightFromDiskReqOutput(
                    success=first_flushed,
                    weights_loaded=True,
                    message="ok" if first_flushed else "flush refused",
                )
                with get_parallel().override(pp_rank=0):
                    SchedulerPPMixin._pp_pass_verdict(first, local, request)
                first.send_control_output.assert_not_called()
                (sent,), _ = first._pp_send_pyobj_to_next_stage.call_args
                last = self._stage(
                    is_first_rank=False, is_last_rank=True, from_prev_stage=sent
                )
                with get_parallel().override(pp_rank=1):
                    SchedulerPPMixin._pp_pass_verdict(
                        last,
                        UpdateWeightFromDiskReqOutput(
                            success=later_loaded and later_flushed,
                            weights_loaded=later_loaded,
                            message="checkpoint missing"
                            if not later_loaded
                            else "ok"
                            if later_flushed
                            else "flush refused",
                        ),
                        request,
                    )
                (returned,), _ = last._pp_send_pyobj_to_next_stage.call_args
                first._pp_recv_pyobj_from_prev_stage.return_value = returned
                SchedulerPPMixin._pp_answer_verdict_requests(first)
                verdict = first.send_control_output.call_args.args[0]
                self.assertEqual(
                    verdict.success, first_flushed and later_loaded and later_flushed
                )
                self.assertEqual(verdict.weights_loaded, later_loaded)
                if not later_loaded:
                    self.assertIn("checkpoint missing", verdict.message)
                if not first_flushed:
                    self.assertIn("flush refused", verdict.message)


class TestPipelineSessionExchange(CustomTestCase):
    def test_session_progress_does_not_block_empty_consensus(self):
        """The final stage must finish its older empty consensus send before
        joining the session exchange; PP0 must stay free to receive it."""
        from sglang.srt.managers.scheduler_components.weight_updater import (
            exchange_pipeline_session,
        )

        channels = {
            (source, target, tag): Queue()
            for source in (2, 10, 18)
            for target in (2, 10, 18)
            for tag in (0, 2)
        }

        def rendezvous(data, rank, group=None, *, src, dst, tag=0):
            channel = channels[src, dst, tag]
            if rank == src:
                consumed = Event()
                channel.put((data, consumed))
                if not consumed.wait(timeout=3):
                    raise TimeoutError("receiver needs its next scheduler turn")
                return []
            value, consumed = channel.get(timeout=3)
            consumed.set()
            return value

        futures = []

        def start(stage):
            return exchange_pipeline_session(
                "busy" if stage == 1 else None,
                pp_rank=stage,
                pp_size=3,
                tp_size=8,
                dp_offset=2,
                group=None,
            )

        def last_stage():
            rendezvous([], 18, src=18, dst=2, tag=0)
            futures.append(start(2))

        with patch(
            "sglang.srt.utils.process_group.point_to_point_pyobj",
            side_effect=rendezvous,
        ):
            first = start(0)
            middle = start(1)
            last = Thread(target=last_stage, daemon=True)
            last.start()
            self.assertFalse(first.done())
            self.assertEqual(rendezvous([], 2, src=18, dst=2, tag=0), [])
            last.join(timeout=3)
            self.assertFalse(last.is_alive())
            for future in (first, middle, *futures):
                self.assertEqual(future.result(timeout=3), [None, "busy", None])


if __name__ == "__main__":
    unittest.main()
