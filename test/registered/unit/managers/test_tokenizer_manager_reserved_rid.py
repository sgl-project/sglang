"""A client rid with the health-check prefix is refused; only a rid the
manager minted for /health_generate is admitted, once."""

import asyncio
import time
import unittest
from types import SimpleNamespace

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.entrypoints import http_server
from sglang.srt.managers.tokenizer_manager import HealthCheckRids, ServerStatus
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestReservedRidAdmission(CustomTestCase):
    def test_client_rid_with_reserved_prefix_is_refused(self):
        rids = HealthCheckRids()
        client_rid = f"{HEALTH_CHECK_RID_PREFIX}_{'0' * 32}"
        for rid in (
            client_rid,
            HEALTH_CHECK_RID_PREFIX,
            ["plain", client_rid],
        ):
            with self.assertRaisesRegex(ValueError, "reserved prefix"):
                rids.admit(rid)
            self.assertEqual(len(rids), 0)

    def test_other_rids_are_admitted(self):
        rids = HealthCheckRids()
        for rid in (None, "plain", ["a", "b"], f"x{HEALTH_CHECK_RID_PREFIX}"):
            rids.admit(rid)

    def test_minted_probe_rid_is_admitted_exactly_once(self):
        rids = HealthCheckRids()
        rid = rids.mint()
        self.assertTrue(rid.startswith(HEALTH_CHECK_RID_PREFIX))

        rids.admit(rid)
        self.assertEqual(len(rids), 0)
        with self.assertRaisesRegex(ValueError, "reserved prefix"):
            rids.admit(rid)

    def test_finish_releases_an_admitted_or_unadmitted_probe(self):
        rids = HealthCheckRids()
        unadmitted = rids.mint()
        admitted = rids.mint()
        rids.admit(admitted)

        rids.finish(unadmitted)
        rids.finish(admitted)
        rids.finish(admitted)

        self.assertEqual(len(rids), 0)
        with self.assertRaisesRegex(ValueError, "reserved prefix"):
            rids.admit(unadmitted)


class _ProbeManager:
    def __init__(self):
        self.gracefully_exit = False
        self.server_status = ServerStatus.Up
        self.is_generation = True
        self.last_receive_tstamp = 0.0
        self.minted = []
        self.admitted = []
        self.finished = []

    def create_health_check_rid(self):
        rid = f"{HEALTH_CHECK_RID_PREFIX}_{len(self.minted)}"
        self.minted.append(rid)
        return rid

    async def generate_request(self, obj, request):
        self.admitted.append(obj.rid)
        self.last_receive_tstamp = time.time() + 1
        yield {}

    def finish_health_check(self, rid):
        self.finished.append(rid)


class TestHealthGenerateProbe(CustomTestCase):
    def test_probe_rid_is_minted_by_the_manager_and_released(self):
        manager = _ProbeManager()
        enter_scope(
            self,
            get_context().override_server_args(
                disaggregation_mode=DisaggregationMode.NULL.value
            ),
        )
        prior = http_server.get_global_state()
        http_server.set_global_state(SimpleNamespace(tokenizer_manager=manager))
        try:
            request = SimpleNamespace(url=SimpleNamespace(path="/health_generate"))
            response = asyncio.run(http_server.health_generate(request))
        finally:
            http_server._global_state = prior

        self.assertEqual(response.status_code, 200)
        self.assertEqual(manager.admitted, manager.minted)
        self.assertEqual(manager.finished, manager.minted)
        self.assertEqual(manager.server_status, ServerStatus.Up)

    def test_probe_exception_is_logged_and_returns_503_immediately(self):
        class _FailingProbeManager(_ProbeManager):
            async def generate_request(self, obj, request):
                self.admitted.append(obj.rid)
                raise TypeError("Unexpected keyword argument 'max_tokens'")
                yield {}  # pragma: no cover

        manager = _FailingProbeManager()
        enter_scope(
            self,
            get_context().override_server_args(
                disaggregation_mode=DisaggregationMode.NULL.value
            ),
        )
        prior = http_server.get_global_state()
        http_server.set_global_state(SimpleNamespace(tokenizer_manager=manager))
        try:
            request = SimpleNamespace(url=SimpleNamespace(path="/health_generate"))
            tic = time.monotonic()
            with self.assertLogs(http_server.logger, level="ERROR") as logs:
                response = asyncio.run(http_server.health_generate(request))
            elapsed = time.monotonic() - tic
        finally:
            http_server._global_state = prior

        self.assertEqual(response.status_code, 503)
        self.assertLess(elapsed, 2.0)
        self.assertEqual(manager.admitted, manager.minted)
        self.assertEqual(manager.finished, manager.minted)
        self.assertEqual(manager.server_status, ServerStatus.UnHealthy)
        self.assertTrue(
            any("Unexpected keyword argument 'max_tokens'" in msg for msg in logs.output)
        )


if __name__ == "__main__":
    unittest.main()
