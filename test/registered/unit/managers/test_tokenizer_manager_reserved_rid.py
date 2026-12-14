"""A client rid with the health-check prefix is refused and leaves no state;
only a rid the manager minted for /health_generate is admitted, once."""

import asyncio
import time
import unittest
from types import SimpleNamespace

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.entrypoints import http_server
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.managers.tokenizer_manager import ServerStatus, TokenizerManager
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _manager() -> TokenizerManager:
    manager = TokenizerManager.__new__(TokenizerManager)
    manager.rid_to_state = {}
    manager._health_check_rids = set()
    manager.auto_create_handle_loop = lambda: None
    return manager


class TestReservedRidAdmission(CustomTestCase):
    def test_client_rid_with_reserved_prefix_is_refused_before_any_state(self):
        manager = _manager()
        client_rid = f"{HEALTH_CHECK_RID_PREFIX}_{'0' * 32}"
        for obj in (
            GenerateReqInput(text="x", rid=client_rid),
            GenerateReqInput(text="x", rid=HEALTH_CHECK_RID_PREFIX),
            EmbeddingReqInput(text="x", rid=client_rid),
            GenerateReqInput(text=["x", "y"], rid=["plain", client_rid]),
        ):
            with self.assertRaisesRegex(ValueError, "reserved prefix"):
                asyncio.run(manager.generate_request(obj).__anext__())
            self.assertEqual(manager.rid_to_state, {})

    def test_other_rids_are_admitted(self):
        manager = _manager()
        for rid in (None, "plain", ["a", "b"], f"x{HEALTH_CHECK_RID_PREFIX}"):
            manager._admit_rids(GenerateReqInput(text="x", rid=rid))
        manager._admit_rids(EmbeddingReqInput(text="x", rid="plain"))

    def test_minted_probe_rid_is_admitted_exactly_once(self):
        manager = _manager()
        rid = manager.create_health_check_rid()
        self.assertTrue(rid.startswith(HEALTH_CHECK_RID_PREFIX))

        manager._admit_rids(GenerateReqInput(input_ids=[0], rid=rid))
        self.assertEqual(manager._health_check_rids, set())
        with self.assertRaisesRegex(ValueError, "reserved prefix"):
            manager._admit_rids(GenerateReqInput(input_ids=[0], rid=rid))

    def test_finish_health_check_releases_an_admitted_or_unadmitted_probe(self):
        manager = _manager()
        unadmitted = manager.create_health_check_rid()
        admitted = manager.create_health_check_rid()
        manager._admit_rids(EmbeddingReqInput(input_ids=[0], rid=admitted))
        manager.rid_to_state[admitted] = object()

        manager.finish_health_check(unadmitted)
        manager.finish_health_check(admitted)
        manager.finish_health_check(admitted)

        self.assertEqual(manager._health_check_rids, set())
        self.assertEqual(manager.rid_to_state, {})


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


if __name__ == "__main__":
    unittest.main()
