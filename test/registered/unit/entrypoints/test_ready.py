import asyncio
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.entrypoints import http_server
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.pending_abort_table import PendingAbortTable
from sglang.srt.managers.tokenizer_manager import (
    HealthCheckRids,
    ReqState,
    ServerStatus,
    TokenizerManager,
)
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _new_tokenizer_manager(
    *,
    is_pause: bool = False,
    gracefully_exit: bool = False,
    server_status: ServerStatus = ServerStatus.Up,
) -> TokenizerManager:
    tokenizer_manager = TokenizerManager.__new__(TokenizerManager)
    tokenizer_manager.is_pause = is_pause
    tokenizer_manager.gracefully_exit = gracefully_exit
    tokenizer_manager.server_status = server_status
    return tokenizer_manager


def _call_endpoint(
    handler,
    *,
    is_pause: bool = False,
    gracefully_exit: bool = False,
    server_status: ServerStatus = ServerStatus.Up,
):
    tokenizer_manager = _new_tokenizer_manager(
        is_pause=is_pause,
        gracefully_exit=gracefully_exit,
        server_status=server_status,
    )

    prior_state = http_server.get_global_state()
    http_server.set_global_state(SimpleNamespace(tokenizer_manager=tokenizer_manager))
    try:
        return asyncio.run(handler())
    finally:
        http_server._global_state = prior_state


class TestReadyEndpoint(CustomTestCase):
    def call_ready(self, **state):
        return _call_endpoint(http_server.ready, **state)

    def test_ready_while_accepting_requests(self):
        self.assertEqual(self.call_ready().status_code, 200)

    def test_not_ready_while_paused(self):
        self.assertEqual(self.call_ready(is_pause=True).status_code, 503)

    def test_not_ready_while_starting(self):
        self.assertEqual(
            self.call_ready(server_status=ServerStatus.Starting).status_code, 503
        )

    def test_not_ready_while_gracefully_exiting(self):
        self.assertEqual(self.call_ready(gracefully_exit=True).status_code, 503)


class TestSageMakerPingEndpoint(CustomTestCase):
    def call_ping(self, **state):
        return _call_endpoint(http_server.sagemaker_health, **state)

    def test_ping_unavailable_while_starting(self):
        """/ping must not report healthy before warmup finishes."""
        self.assertEqual(
            self.call_ping(server_status=ServerStatus.Starting).status_code, 503
        )


class TestHealthGenerateEndpoint(CustomTestCase):
    """/health and /health_generate must retract scheduler-side probes on timeout or cancellation."""

    def _make_manager(self, *, responsive: bool):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

        tm = _new_tokenizer_manager()
        tm.is_generation = True
        tm.enable_metrics = False
        tm.rid_to_state = {}
        tm._health_check_rids = HealthCheckRids()
        tm.pending_aborts = PendingAbortTable()
        tm.last_receive_tstamp = 0.0
        dispatched = []
        probe_registered = asyncio.Event()

        def dispatch_to_scheduler(req):
            dispatched.append(req)

        async def generate_request(obj, request):
            tm._health_check_rids.admit(obj.rid)
            state = ReqState(
                [],
                False,
                asyncio.Event(),
                obj,
                APIServerReqTimeStats(),
            )
            state.dispatched = True
            tm.rid_to_state[obj.rid] = state
            probe_registered.set()
            if responsive:
                tm.last_receive_tstamp = time.time() + 10.0
            await asyncio.Event().wait()
            yield {}

        tm._dispatch_to_scheduler = dispatch_to_scheduler
        tm.generate_request = generate_request
        return tm, dispatched, probe_registered

    def test_timeout_aborts_probe_before_dropping_local_state(self):
        """A timed-out health probe must dispatch an AbortReq to the scheduler.

        Regression for #35884: popping rid_to_state before aborting left the
        probe alive in the scheduler (TokenizerManager.abort_request skips
        untracked rids when tokenizer_worker_num == 1), causing repeated 503
        polls to pile up orphaned probes.
        """
        tm, dispatched, _ = self._make_manager(responsive=False)
        request = SimpleNamespace(url=SimpleNamespace(path="/health_generate"))
        prior_state = http_server.get_global_state()
        http_server.set_global_state(SimpleNamespace(tokenizer_manager=tm))
        real_sleep = asyncio.sleep

        async def fast_sleep(_):
            await real_sleep(0.01)

        async def run():
            with (
                patch.object(http_server, "HEALTH_CHECK_TIMEOUT", 0.02),
                patch.object(http_server.asyncio, "sleep", new=fast_sleep),
            ):
                response = await http_server.health_generate(request)
                # Let the cancelled background probe task finish unwinding.
                await real_sleep(0)
                return response

        try:
            response = asyncio.run(run())
        finally:
            http_server._global_state = prior_state

        self.assertEqual(response.status_code, 503)
        self.assertEqual(tm.server_status, ServerStatus.UnHealthy)
        self.assertEqual(tm.rid_to_state, {})
        self.assertEqual(len(tm._health_check_rids), 0)
        aborts = [req for req in dispatched if isinstance(req, AbortReq)]
        self.assertEqual(len(aborts), 1)
        self.assertTrue(aborts[0].rid.startswith(HEALTH_CHECK_RID_PREFIX))

    def test_handler_cancellation_aborts_in_flight_probe(self):
        """Cancelling /health mid-wait (e.g. shorter client timeout) must abort the probe."""
        tm, dispatched, probe_registered = self._make_manager(responsive=False)
        request = SimpleNamespace(url=SimpleNamespace(path="/health_generate"))
        prior_state = http_server.get_global_state()
        http_server.set_global_state(SimpleNamespace(tokenizer_manager=tm))

        async def run():
            with patch.object(http_server, "HEALTH_CHECK_TIMEOUT", 60):
                handler_task = asyncio.create_task(http_server.health_generate(request))
                await asyncio.wait_for(probe_registered.wait(), timeout=2.0)
                handler_task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await handler_task
                await asyncio.sleep(0)

        try:
            asyncio.run(run())
        finally:
            http_server._global_state = prior_state

        self.assertEqual(tm.rid_to_state, {})
        self.assertEqual(len(tm._health_check_rids), 0)
        aborts = [req for req in dispatched if isinstance(req, AbortReq)]
        self.assertEqual(len(aborts), 1)
        self.assertTrue(aborts[0].rid.startswith(HEALTH_CHECK_RID_PREFIX))

    def test_success_does_not_abort_probe(self):
        """A healthy /health_generate response must not emit a spurious AbortReq."""
        tm, dispatched, _ = self._make_manager(responsive=True)
        request = SimpleNamespace(url=SimpleNamespace(path="/health_generate"))
        prior_state = http_server.get_global_state()
        http_server.set_global_state(SimpleNamespace(tokenizer_manager=tm))
        real_sleep = asyncio.sleep

        async def fast_sleep(_):
            await real_sleep(0.01)

        async def run():
            with (
                patch.object(http_server, "HEALTH_CHECK_TIMEOUT", 1.0),
                patch.object(http_server.asyncio, "sleep", new=fast_sleep),
            ):
                response = await http_server.health_generate(request)
                await real_sleep(0)
                return response

        try:
            response = asyncio.run(run())
        finally:
            http_server._global_state = prior_state

        self.assertEqual(response.status_code, 200)
        self.assertEqual(tm.server_status, ServerStatus.Up)
        self.assertEqual(tm.rid_to_state, {})
        self.assertEqual(len(tm._health_check_rids), 0)
        self.assertEqual(dispatched, [])

    def test_timeout_still_returns_503_when_abort_dispatch_raises(self):
        """An IPC error while aborting a timed-out probe must not break the 503 response."""
        tm, _, _ = self._make_manager(responsive=False)

        def failing_dispatch(req):
            raise RuntimeError("scheduler ipc closed")

        tm._dispatch_to_scheduler = failing_dispatch
        request = SimpleNamespace(url=SimpleNamespace(path="/health_generate"))
        prior_state = http_server.get_global_state()
        http_server.set_global_state(SimpleNamespace(tokenizer_manager=tm))
        real_sleep = asyncio.sleep

        async def fast_sleep(_):
            await real_sleep(0.01)

        async def run():
            with (
                patch.object(http_server, "HEALTH_CHECK_TIMEOUT", 0.02),
                patch.object(http_server.asyncio, "sleep", new=fast_sleep),
            ):
                response = await http_server.health_generate(request)
                await real_sleep(0)
                return response

        try:
            response = asyncio.run(run())
        finally:
            http_server._global_state = prior_state

        self.assertEqual(response.status_code, 503)
        self.assertEqual(tm.server_status, ServerStatus.UnHealthy)
        self.assertEqual(tm.rid_to_state, {})
        self.assertEqual(len(tm._health_check_rids), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
