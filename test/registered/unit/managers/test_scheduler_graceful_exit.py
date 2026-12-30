"""Scheduler graceful exit: graph teardown ordering and PP shutdown-vote propagation while paused."""

import unittest
from collections import deque
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.io_struct import PauseGenerationReqInput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSchedulerGracefulExit(CustomTestCase):
    def _run_scheduler_process(self, events, *, loop_error=None, release_error=None):
        def release_graphs():
            if release_error is not None:
                raise release_error
            events.append("release graphs")

        scheduler = MagicMock()
        scheduler.gracefully_exit = True
        scheduler.async_d2h_worker = None
        scheduler.run_event_loop.side_effect = loop_error
        scheduler.release_all_cuda_graphs.side_effect = release_graphs
        scheduler.release_host_resources.side_effect = lambda: events.append(
            "release host resources"
        )
        with (
            patch.multiple(
                scheduler_module,
                load_plugins=MagicMock(),
                publish=MagicMock(),
                spawn_world_rank=MagicMock(),
                configure_scheduler_process=MagicMock(),
                get_observability=MagicMock(
                    return_value=SimpleNamespace(enable_trace=False)
                ),
                Scheduler=MagicMock(return_value=scheduler),
                close_custom_all_reduce=lambda: events.append(
                    "close custom all-reduce"
                ),
                abort_distributed_environment=lambda: events.append(
                    "abort distributed"
                ),
            ),
            patch.object(scheduler_module.psutil, "Process"),
            patch.object(scheduler_module.os, "killpg"),
        ):
            scheduler_module.run_scheduler_process(
                server_args=MagicMock(),
                port_args=MagicMock(),
                gpu_id=0,
                tp_rank=0,
                pp_rank=0,
                dp_rank=None,
                pipe_writer=MagicMock(),
            )

    def test_graphs_are_released_before_the_communicators(self):
        """Captured graphs outlived close_custom_all_reduce() and
        abort_distributed_environment(); a graph backend whose captured
        collectives keep communicator state could then only be torn down after
        its communicator was gone. They go first: a platform may tear
        distributed state down in release_host_resources()."""
        events = []
        self._run_scheduler_process(events)

        self.assertEqual(
            events,
            [
                "release graphs",
                "release host resources",
                "close custom all-reduce",
                "abort distributed",
            ],
        )

    def test_crash_after_a_shutdown_request_skips_only_the_release(self):
        """A shutdown request can arrive and the same iteration then hit a device
        error. Releasing synchronizes the device, which may be wedged; the rest
        of the teardown runs as before."""
        events = []
        with self.assertRaises(SystemExit):
            self._run_scheduler_process(events, loop_error=RuntimeError("device"))

        self.assertEqual(
            events,
            [
                "release host resources",
                "close custom all-reduce",
                "abort distributed",
            ],
        )

    def test_a_failed_release_does_not_skip_the_teardown(self):
        events = []
        with self.assertLogs(scheduler_module.logger, "ERROR") as logs:
            self._run_scheduler_process(
                events, release_error=RuntimeError("backend cleanup")
            )

        self.assertEqual(
            events,
            [
                "release host resources",
                "close custom all-reduce",
                "abort distributed",
            ],
        )
        self.assertIn("Failed to release captured graphs", logs.output[0])


class TestReleaseAllCudaGraphs(CustomTestCase):
    def test_model_runner_graph_fields_default_to_none(self):
        """The base ModelRunner creates its graph runners only in
        init_cuda_graphs(), which an out-of-tree platform may override; shutdown
        still reads both fields."""
        self.assertIsNone(ModelRunner.prefill_cuda_graph_runner)
        self.assertIsNone(ModelRunner.decode_cuda_graph_runner)

    def test_target_and_spec_graphs_are_released_in_one_pass(self):
        """The target's runners and the spec worker's go through one release, so
        a runner both hold (an adaptive state's active verify graph) is freed
        once, and None entries are passed through unchanged."""
        tp_worker = MagicMock(
            spec=TpModelWorker,
            model_runner=SimpleNamespace(
                prefill_cuda_graph_runner="target prefill",
                decode_cuda_graph_runner="target decode",
            ),
        )
        tp_worker.cuda_graph_runners = MethodType(
            TpModelWorker.cuda_graph_runners, tp_worker
        )
        # The state release_all_cuda_graphs reads.
        scheduler = SimpleNamespace(
            tp_worker=tp_worker,
            spec_worker=SimpleNamespace(
                cuda_graph_runners=lambda: ["target decode", None, "draft decode"]
            ),
        )
        released = []

        with patch.object(
            cuda_graph_setup,
            "release_graph_runners",
            lambda runners: released.append(list(runners)) or 0,
        ):
            Scheduler.release_all_cuda_graphs(scheduler)

        self.assertEqual(
            released,
            [
                [
                    "target prefill",
                    "target decode",
                    "target decode",
                    None,
                    "draft decode",
                ]
            ],
        )


class TestPPPausedShutdownVote(CustomTestCase):
    """A paused PP + attention-DP rank that honors ShutdownReq must still launch
    one batch selection to propagate its shutdown vote before exiting to the
    world barrier."""

    def _make_pp_scheduler(
        self,
        *,
        paused: bool,
        gracefully_exit: bool,
        vote_pending: bool,
        held_pause: bool = False,
    ) -> SchedulerPPMixin:
        scheduler = SchedulerPPMixin()
        scheduler.pause_state = PauseState()
        if paused:
            scheduler.pause_state.pause()
        if held_pause:
            scheduler.pause_state.take_inputs(
                [PauseGenerationReqInput()], stop_at_pause=True
            )
        scheduler.gracefully_exit = gracefully_exit
        scheduler.dp_attn_adapter = SimpleNamespace(
            shutdown_vote_pending=lambda: vote_pending
        )
        scheduler.mbs = [None, None]
        scheduler.pp_outputs = None
        scheduler.last_rank_comm_queue = deque()
        scheduler._pp_local_outputs = {}
        return scheduler

    def test_paused_shutdown_with_pending_vote_launches_and_defers_exit(self):
        for paused, held_pause in ((True, False), (False, True)):
            with self.subTest(paused=paused, held_pause=held_pause):
                scheduler = self._make_pp_scheduler(
                    paused=paused,
                    held_pause=held_pause,
                    gracefully_exit=True,
                    vote_pending=True,
                )
                self.assertFalse(scheduler.pause_state.may_launch())
                self.assertTrue(scheduler._pp_may_launch())
                self.assertFalse(scheduler._pp_should_exit())

    def test_paused_shutdown_exits_once_vote_is_propagated(self):
        scheduler = self._make_pp_scheduler(
            paused=True,
            gracefully_exit=True,
            vote_pending=False,
        )
        self.assertFalse(scheduler._pp_may_launch())
        self.assertTrue(scheduler._pp_should_exit())

    def test_paused_without_shutdown_never_launches(self):
        scheduler = self._make_pp_scheduler(
            paused=True,
            gracefully_exit=False,
            vote_pending=True,
        )
        self.assertFalse(scheduler._pp_may_launch())
        self.assertFalse(scheduler._pp_should_exit())


if __name__ == "__main__":
    unittest.main()
