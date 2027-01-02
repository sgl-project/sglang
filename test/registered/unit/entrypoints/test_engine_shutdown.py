"""Engine.shutdown lets the schedulers release in userspace before reaping them."""

import asyncio
import tempfile
import time
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

import zmq
import zmq.asyncio

from sglang.srt.entrypoints import engine as engine_module
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers import tokenizer_manager as tokenizer_manager_module
from sglang.srt.managers.io_struct import sock_recv
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Recorder:
    def __init__(self, events: list, name: str):
        self.events = events
        self.name = name

    def stop(self):
        self.events.append(f"stop {self.name}")

    def shutdown(self):
        self.events.append(f"shutdown {self.name}")


class TestEngineShutdown(CustomTestCase):
    """Engine.shutdown's order, with the tokenizer manager as a collaborator."""

    def setUp(self):
        self.events = []
        self.pp_size = 1

        self.manager = MagicMock(spec=TokenizerManager)
        self.manager._subprocess_watchdog = _Recorder(self.events, "watchdog")
        self.manager.mm_processor = None
        self.manager.cuda_vmm_feature_transport = _Recorder(self.events, "transport")
        self.manager.shutdown_schedulers.side_effect = lambda: self.events.append(
            "shutdown schedulers"
        )

        for target, name, fake in (
            (
                engine_module,
                "kill_process_tree",
                lambda *args, **kwargs: self.events.append("kill"),
            ),
            (
                engine_module,
                "get_parallel",
                lambda: SimpleNamespace(pp_size=self.pp_size),
            ),
            (
                engine_module,
                "get_spec",
                lambda: SimpleNamespace(speculative_token_map_record=False),
            ),
        ):
            patcher = patch.object(target, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _shutdown(self, tokenizer_manager=None):
        """Run Engine.shutdown on the state it reads, with Engine's own reaping."""
        engine = SimpleNamespace(
            _attached=False,
            tokenizer_manager=tokenizer_manager or self.manager,
            _weight_cache_daemon_procs=["daemon"],
            _terminate_weight_cache_daemons=lambda procs: self.events.append(
                "terminate daemons"
            ),
        )
        engine._reap_subprocesses = MethodType(Engine._reap_subprocesses, engine)
        Engine.shutdown(engine)

    def test_schedulers_shut_down_before_the_kill(self):
        """Engine.shutdown used to SIGKILL the schedulers without a ShutdownReq,
        so they never released GPU and pinned host memory in userspace."""
        self._shutdown()

        self.assertEqual(
            self.events,
            [
                "stop watchdog",
                "shutdown schedulers",
                "terminate daemons",
                "kill",
                "shutdown transport",
            ],
        )

    def test_pipeline_parallel_skips_the_request(self):
        """The pipeline-parallel event loops do not honor ShutdownReq yet, so
        sending one would only delay the kill by the grace period."""
        self.pp_size = 2

        self._shutdown()

        self.assertEqual(
            self.events,
            ["stop watchdog", "terminate daemons", "kill", "shutdown transport"],
        )

    def test_failed_scheduler_shutdown_still_reaps_everything(self):
        def fail():
            self.events.append("shutdown schedulers")
            raise RuntimeError("wait failed")

        self.manager.shutdown_schedulers.side_effect = fail

        with self.assertRaisesRegex(RuntimeError, "wait failed"):
            self._shutdown()

        self.assertEqual(
            self.events,
            [
                "stop watchdog",
                "shutdown schedulers",
                "terminate daemons",
                "kill",
                "shutdown transport",
            ],
        )

    def test_partial_startup_stops_the_router_watchdog(self):
        """With several tokenizer workers, a startup that fails after the router
        is up leaves Engine.tokenizer_manager pointing at the router; its
        watchdog must stop before the kill, or it reports the killed children."""
        self._shutdown(
            SimpleNamespace(
                _subprocess_watchdog=_Recorder(self.events, "router watchdog")
            )
        )

        self.assertEqual(
            self.events, ["stop router watchdog", "terminate daemons", "kill"]
        )


class TestShutdownSchedulers(CustomTestCase):
    """TokenizerManager.shutdown_schedulers on the tokenizer's real zmq.asyncio
    PUSH socket and the scheduler's PULL end."""

    def setUp(self):
        self.events = []

        address = f"ipc://{tempfile.mkdtemp()}/scheduler_input"
        async_context = zmq.asyncio.Context()
        sync_context = zmq.Context()
        self.to_scheduler = async_context.socket(zmq.PUSH)
        self.to_scheduler.bind(address)
        self.scheduler = sync_context.socket(zmq.PULL)
        self.scheduler.connect(address)
        # A blocking send returns once the scheduler's end is connected.
        zmq.Socket.shadow(self.to_scheduler.underlying).send(b"connected")
        self.assertEqual(self.scheduler.recv(), b"connected")
        self.addCleanup(async_context.destroy, linger=0)
        self.addCleanup(sync_context.destroy, linger=0)

        # The state shutdown_schedulers reads.
        self.manager = SimpleNamespace(
            _shutdown_req_sent=False,
            tokenizer_ipc_name=None,
            send_to_scheduler=self.to_scheduler,
        )

        patcher = patch.object(
            tokenizer_manager_module,
            "wait_for_schedulers_to_exit",
            self._wait_for_schedulers_to_exit,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _wait_for_schedulers_to_exit(self):
        # The schedulers exit on the request they read.
        self.assertTrue(self.scheduler.poll(5000))
        self.events.append(type(sock_recv(self.scheduler)).__name__)

    def _shutdown_schedulers(self):
        TokenizerManager.shutdown_schedulers(self.manager)

    def test_request_does_not_depend_on_local_scheduler_processes(self):
        """Ray scheduler actors are not children of this process."""
        with patch.object(
            tokenizer_manager_module, "collect_scheduler_processes", lambda: []
        ):
            self._shutdown_schedulers()

        self.assertEqual(self.events, ["ShutdownReq"])

    def test_shutdown_after_asyncio_run_still_sends_the_request(self):
        """asyncio.run() leaves the thread without a current event loop, which
        a send on the zmq.asyncio socket needs."""
        asyncio.run(asyncio.sleep(0))

        self._shutdown_schedulers()

        self.assertEqual(self.events, ["ShutdownReq"])

    def test_repeated_shutdown_sends_nothing(self):
        """atexit calls Engine.shutdown() again after an explicit one."""
        self._shutdown_schedulers()
        self.events.clear()

        self._shutdown_schedulers()

        self.assertEqual(self.events, [])
        self.assertEqual(self.scheduler.poll(100), 0)

    def test_startup_waits_for_a_scheduler_still_connecting(self):
        """The schedulers connect before the tokenizer binds its socket, and ZMQ
        retries a connect every 100 ms, so startup could report ready before a
        scheduler had connected. A shutdown right then could not send its
        request, and the schedulers were killed without releasing."""
        address = f"ipc://{tempfile.mkdtemp()}/bound_late"
        self.scheduler = self.scheduler.context.socket(zmq.PULL)
        self.scheduler.connect(address)
        # The first connect attempt fails: nothing is bound yet.
        time.sleep(0.05)
        self.manager.send_to_scheduler = self.to_scheduler.context.socket(zmq.PUSH)
        self.manager.send_to_scheduler.bind(address)

        tokenizer_manager_module.wait_for_scheduler_connection(
            self.manager.send_to_scheduler
        )
        self._shutdown_schedulers()

        self.assertEqual(self.events, ["ShutdownReq"])

    def test_startup_warns_when_no_scheduler_connects(self):
        no_peer = self.to_scheduler.context.socket(zmq.PUSH)
        no_peer.bind(f"ipc://{tempfile.mkdtemp()}/no_scheduler")

        with (
            patch.object(
                tokenizer_manager_module, "_SCHEDULER_CONNECT_TIMEOUT_SECS", 0.1
            ),
            self.assertLogs(tokenizer_manager_module.logger, "WARNING") as logs,
        ):
            tokenizer_manager_module.wait_for_scheduler_connection(no_peer)

        self.assertIn("No scheduler connected", logs.output[0])

    def test_shutdown_does_not_wait_for_a_scheduler_that_went_away(self):
        """RayEngine kills its scheduler actors before Engine.shutdown(), so its
        scheduler is gone by the time the request would be sent."""
        self.scheduler.close(linger=0)
        to_scheduler = zmq.Socket.shadow(self.to_scheduler.underlying)
        deadline = time.monotonic() + 5
        while to_scheduler.poll(0, zmq.POLLOUT) and time.monotonic() < deadline:
            time.sleep(0.01)

        start = time.monotonic()
        with self.assertLogs(tokenizer_manager_module.logger, "WARNING"):
            self._shutdown_schedulers()

        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(self.events, [])

    def test_unsendable_request_returns_without_waiting(self):
        """A PUSH socket with no peer cannot take the request without blocking;
        the caller then kills the schedulers."""
        no_peer = self.to_scheduler.context.socket(zmq.PUSH)
        no_peer.bind(f"ipc://{tempfile.mkdtemp()}/no_scheduler")
        self.manager.send_to_scheduler = no_peer

        with self.assertLogs(tokenizer_manager_module.logger, "WARNING") as logs:
            self._shutdown_schedulers()

        self.assertIn("Could not send ShutdownReq", logs.output[0])
        self.assertEqual(self.events, [])


if __name__ == "__main__":
    unittest.main()
