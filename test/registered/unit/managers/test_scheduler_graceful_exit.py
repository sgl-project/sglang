"""run_scheduler_process's graceful exit frees captured graphs before the communicators."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSchedulerGracefulExit(CustomTestCase):
    def _run_scheduler_process(
        self, events, *, loop_error=None, release_error=None, async_eplb=False
    ):
        def release_graphs():
            if release_error is not None:
                raise release_error
            events.append("release graphs")

        scheduler = MagicMock()
        scheduler.gracefully_exit = True
        scheduler.async_d2h_worker = None
        scheduler.run_event_loop.side_effect = loop_error
        scheduler.tp_worker.model_runner.eplb_manager.close.side_effect = lambda: (
            events.append("drain EPLB")
        )
        scheduler.release_all_cuda_graphs.side_effect = release_graphs
        scheduler.release_host_resources.side_effect = lambda: events.append(
            "release host resources"
        )
        with (
            patch.multiple(
                scheduler_module,
                _is_npu=async_eplb,
                get_exec=lambda: SimpleNamespace(
                    moe=SimpleNamespace(eplb_async_rebalance=async_eplb)
                ),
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

    def test_async_eplb_drains_before_graph_and_communicator_teardown(self):
        events = []
        self._run_scheduler_process(events, async_eplb=True)
        self.assertEqual(events[:2], ["drain EPLB", "release graphs"])

    def test_crash_after_a_shutdown_request_skips_only_the_release(self):
        """A shutdown request can arrive and the same iteration then hit a device
        error. Releasing synchronizes the device, which may be wedged; the rest
        of the teardown runs as before."""
        events = []
        with self.assertRaises(SystemExit):
            self._run_scheduler_process(
                events, loop_error=RuntimeError("device"), async_eplb=True
            )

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
        once. A model runner that never captured lists None for both."""
        tp_worker = MagicMock(
            spec=TpModelWorker,
            model_runner_list=[
                SimpleNamespace(
                    prefill_cuda_graph_runner="target prefill",
                    decode_cuda_graph_runner="target decode",
                ),
                SimpleNamespace(
                    prefill_cuda_graph_runner=None, decode_cuda_graph_runner=None
                ),
            ],
        )
        tp_worker.cuda_graph_runners = MethodType(
            TpModelWorker.cuda_graph_runners, tp_worker
        )
        # The state release_all_cuda_graphs reads.
        scheduler = SimpleNamespace(
            tp_worker=tp_worker,
            draft_worker=SimpleNamespace(
                cuda_graph_runners=lambda: ["target decode", "draft decode"]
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
                    None,
                    None,
                    "target decode",
                    "draft decode",
                ]
            ],
        )


if __name__ == "__main__":
    unittest.main()
