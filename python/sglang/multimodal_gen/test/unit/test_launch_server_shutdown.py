import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import unittest
import warnings
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.multimodal_gen import registry
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.entrypoints import launch_server as ls
from sglang.multimodal_gen.runtime.entrypoints.control_requests import ShutdownReq


def _startup_worker(spec):
    from sglang.multimodal_gen.runtime.managers.config_wire import ConfigDecoder

    config = spec.server_args
    outcome = ConfigDecoder(config.bindings).decode(config.data).outcome
    if spec.rank == 11:
        if outcome == "exit":
            os._exit(23)
        if outcome == "pipeline_import":
            # spawn closes the pipe first when the worker exits
            spec.pipe_writer.close()
            time.sleep(0.1)
            os._exit(ls.PIPELINE_IMPORT_FAILED_EXIT_CODE)
        if outcome == "error":
            spec.pipe_writer.send({"status": "error", "error": "bad checkpoint"})
        elif outcome == "ready_exit":
            spec.pipe_writer.send({"status": "ready"})
            os._exit(23)
        elif outcome != "eof":
            spec.pipe_writer.send({"status": "ready"})
    elif outcome == "ready":
        time.sleep(0.05)
        spec.pipe_writer.send({"status": "ready"})
    else:
        time.sleep(60)
    spec.pipe_writer.close()
    time.sleep(60)


class _FakeProcess:
    name = "fake-worker"

    def __init__(self, *, exit_on_join: bool = False):
        self.alive = True
        self.exit_on_join = exit_on_join
        self.join_timeouts = []
        self.terminated = False
        self.killed = False

    def join(self, timeout=None):
        self.join_timeouts.append(timeout)
        if self.exit_on_join:
            self.alive = False

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True
        self.alive = False


class TestLaunchServerShutdown(unittest.TestCase):
    def test_pool_failure_releases_previously_started_roles(self):
        args = SimpleNamespace(
            host="0.0.0.0",
            enable_metrics=False,
            scheduler_port=15000,
            scheduler_endpoint="tcp://127.0.0.1:15000",
            disagg_dispatch_policy="round_robin",
            disagg_timeout=30,
            for_disagg_role=lambda role, **overrides: SimpleNamespace(
                numa_node=None, **overrides
            ),
        )
        for failure in ("later_role", "router"):
            workers = [_FakeProcess() for _ in range(3)]
            router = Mock()
            router.wait_ready.side_effect = RuntimeError("bind failed")
            starts = [[p] for p in workers]
            if failure == "later_role":
                starts[1] = RuntimeError("worker failed")
            with (
                self.subTest(failure=failure),
                patch.object(ls, "configure_logger"),
                patch.object(ls, "_find_available_port", side_effect=lambda port: port),
                patch.object(ls, "_start_scheduler_processes", side_effect=starts),
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.openai.utils.resolve_sampling_params_cls"
                ),
                patch(
                    "sglang.multimodal_gen.runtime.disaggregation.orchestrator.DiffusionServer",
                    return_value=router,
                ) as server,
            ):
                with self.assertRaises(RuntimeError):
                    ls.launch_pool_disagg_server(args, [[0]], [[1]], [[0]])
                for worker in workers[:1] if failure == "later_role" else workers:
                    self.assertTrue(worker.terminated and worker.killed)
                if failure == "router":
                    router.stop.assert_called_once()
                    for role in ("encoder", "denoiser", "decoder"):
                        endpoints = server.call_args.kwargs[f"{role}_work_endpoints"]
                        self.assertTrue(endpoints[0].startswith("tcp://127.0.0.1:"))
                        result = server.call_args.kwargs[f"{role}_result_endpoint"]
                        self.assertTrue(result.startswith("tcp://127.0.0.1:"))

    @unittest.skipUnless(sys.platform == "linux", "uses CPU-only fork and SIGALRM")
    def test_startup_waits_for_all_ranks_and_cleans_up_failures(self):
        context = mp.get_context("fork")

        def timed_out(*_):
            raise TimeoutError("startup did not notice a failed peer")

        numa_spawns = []

        @contextmanager
        def record_numa_spawn(numa_node, gpu_id):
            numa_spawns.append((numa_node, gpu_id))
            yield

        for outcome in (
            "ready",
            "exit",
            "pipeline_import",
            "error",
            "eof",
            "ready_exit",
            "preload_error",
            "spawn_error",
            "interrupt",
        ):
            processes, pipes = [], []

            def make_pipe(**kwargs):
                pair = context.Pipe(**kwargs)
                pipes.extend(pair)
                return pair

            def make_process(**kwargs):
                if len(processes) == 1 and outcome == "interrupt":
                    raise KeyboardInterrupt
                process = context.Process(**kwargs)
                if len(processes) == 1 and outcome == "spawn_error":
                    process.start = Mock(side_effect=OSError("cannot spawn"))
                processes.append(process)
                return process

            preloaded, importers = [], []

            def preload():
                importers.append(threading.current_thread())
                time.sleep(0.2)
                if outcome == "preload_error":
                    raise ImportError("no HTTP stack")
                preloaded.append(outcome)

            previous = signal.signal(signal.SIGALRM, timed_out)
            try:
                with (
                    self.subTest(outcome=outcome),
                    patch.object(ls, "bootstrap_scheduler_process", _startup_worker),
                    patch.object(ls, "spawn_on_gpu_numa_node", record_numa_spawn),
                    patch.object(
                        ls.mp,
                        "get_context",
                        return_value=SimpleNamespace(
                            Pipe=make_pipe, Process=make_process
                        ),
                    ),
                ):
                    signal.alarm(5)
                    payload = ls.ServerArgsPayload.capture(
                        SimpleNamespace(outcome=outcome)
                    )
                    if outcome == "ready":
                        numa_spawns.clear()
                        self.assertEqual(
                            ls._start_scheduler_processes(
                                payload,
                                [(3, 10), (4, 11)],
                                "test-r",
                                numa_node=[0, 1],
                                preload=preload,
                            ),
                            processes,
                        )
                        # No request may be served before the import has ended.
                        self.assertEqual(preloaded, ["ready"])
                        self.assertTrue(all(p.is_alive() for p in processes))
                        # Each rank starts on its own GPU's NUMA node.
                        self.assertEqual(numa_spawns, [([0, 1], 3), ([0, 1], 4)])
                    else:
                        error = {
                            "spawn_error": OSError,
                            "interrupt": KeyboardInterrupt,
                            # the launcher resolves the model again on this one
                            "pipeline_import": ls.WorkerPipelineImportError,
                        }.get(outcome, RuntimeError)
                        with ExitStack() as stack:
                            if outcome == "pipeline_import":
                                # the status is only read this way by a launcher
                                # that left the import to its workers
                                stack.enter_context(registry.defer_pipeline_import())
                            with self.assertRaises(error) as raised:
                                ls._start_scheduler_processes(
                                    payload,
                                    [(3, 10), (4, 11)],
                                    "test-r",
                                    preload=(
                                        preload if outcome == "preload_error" else None
                                    ),
                                )
                        self.assertIs(type(raised.exception), error)
                        self.assertFalse(any(p.is_alive() for p in processes))
                    # The import closes its pipe after its last message.
                    for importer in importers:
                        importer.join(5)
                    self.assertTrue(all(pipe.closed for pipe in pipes))
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous)
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                    if process.pid is not None:
                        process.join(5)
                    process.close()

    def test_http_graceful_shutdown_timeout_is_forwarded(self):
        for timeout in (None, 0, 30):
            with self.subTest(timeout=timeout):
                server_args = SimpleNamespace(
                    log_level="info",
                    host="127.0.0.1",
                    port=30000,
                    http_graceful_shutdown_timeout=timeout,
                )
                with (
                    patch.object(ls, "init_diffusion_tracing"),
                    patch.object(ls, "set_global_server_args"),
                    patch.object(ls, "configure_media_url_policy"),
                    patch(
                        "sglang.multimodal_gen.runtime.entrypoints.http_server.create_app"
                    ),
                    patch.object(ls.uvicorn, "run") as run,
                ):
                    ls.launch_http_server_only(server_args)

                self.assertEqual(
                    run.call_args.kwargs["timeout_graceful_shutdown"], timeout
                )

    def test_monolithic_shutdown_requests_scheduler_then_forces_worker(self):
        process = _FakeProcess()
        server_args = SimpleNamespace(disagg_role=RoleType.MONOLITHIC)
        client = Mock()

        with patch.object(ls, "SchedulerClient", return_value=client):
            ls.shutdown_scheduler_processes(server_args, [process])

        client.initialize.assert_called_once_with(server_args)
        request = client.forward.call_args.args[0]
        self.assertIsInstance(request, ShutdownReq)
        self.assertEqual(client.forward.call_args.kwargs, {"timeout_ms": 5000})
        client.close.assert_called_once_with()

        self.assertTrue(process.terminated)
        self.assertTrue(process.killed)
        self.assertAlmostEqual(process.join_timeouts[0], 10, delta=0.1)
        self.assertAlmostEqual(process.join_timeouts[1], 1, delta=0.1)
        self.assertAlmostEqual(process.join_timeouts[2], 1, delta=0.1)

    def test_scheduler_shutdown_error_still_forces_worker(self):
        process = _FakeProcess()
        server_args = SimpleNamespace(disagg_role=RoleType.MONOLITHIC)
        client = Mock()
        client.forward.side_effect = TimeoutError("blocked")

        with patch.object(ls, "SchedulerClient", return_value=client):
            ls.shutdown_scheduler_processes(server_args, [process])

        client.close.assert_called_once_with()
        self.assertTrue(process.terminated)
        self.assertTrue(process.killed)

    def test_disagg_role_does_not_send_monolithic_shutdown_request(self):
        process = _FakeProcess(exit_on_join=True)
        server_args = SimpleNamespace(disagg_role=RoleType.ENCODER)

        with patch.object(ls, "SchedulerClient") as scheduler_client:
            ls.shutdown_scheduler_processes(server_args, [process])

        scheduler_client.assert_not_called()
        self.assertFalse(process.terminated)
        self.assertFalse(process.killed)

    def test_legacy_launch_pool_disagg_server_import_is_deprecated_shim(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            from sglang.multimodal_gen.runtime.launch_server import (
                launch_pool_disagg_server,
            )

        self.assertIs(launch_pool_disagg_server, ls.launch_pool_disagg_server)
        self.assertTrue(
            any(
                issubclass(w.category, DeprecationWarning)
                and "sglang.multimodal_gen.runtime.entrypoints.launch_server"
                in str(w.message)
                for w in caught
            ),
            f"Expected DeprecationWarning pointing to entrypoints.launch_server, got: {caught}",
        )
        with self.assertRaises(ImportError):
            from sglang.multimodal_gen.runtime.launch_server import (  # noqa: F401
                _nonexistent_symbol,
            )


if __name__ == "__main__":
    unittest.main()
