import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.entrypoints.http_server import (
    _is_vlm_warmup_model,
    _send_disaggregation_warmup_requests,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import _REGISTRY, CustomSpecAlgo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


class TestDisaggregationServerWarmup(unittest.IsolatedAsyncioTestCase):
    async def test_sends_concurrent_scalar_request_to_each_dp_rank(self):
        from sglang.srt.runtime_context import get_context

        # The warmup fan-out width comes from the published topology.
        override = get_context().override_server_args(dp_size=4)
        override.install()
        self.addCleanup(override.restore)
        server_args = SimpleNamespace(dp_size=4)
        all_started = asyncio.Event()
        calls = []
        sessions = []

        class Response:
            status = 200

            async def __aenter__(self):
                if len(calls) == server_args.dp_size:
                    all_started.set()
                await asyncio.wait_for(all_started.wait(), timeout=5)
                return self

            async def __aexit__(self, *args):
                pass

            async def read(self):
                return b""

        class Session:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                sessions.append(self)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            def post(self, *args, **kwargs):
                calls.append((args, kwargs))
                return Response()

        with patch("sglang.srt.entrypoints.http_server.aiohttp.ClientSession", Session):
            status_codes = await _send_disaggregation_warmup_requests(
                url="http://localhost:30000",
                headers={"Authorization": "Bearer token"},
                ssl_verify=False,
                timeout=123,
            )

        self.assertEqual(status_codes, [200] * server_args.dp_size)
        self.assertEqual(len(calls), server_args.dp_size)
        self.assertEqual(len(sessions), 1)
        self.assertEqual(
            sessions[0].kwargs["headers"], {"Authorization": "Bearer token"}
        )
        self.assertEqual(sessions[0].kwargs["timeout"].total, 123)

        calls_by_rank = {
            kwargs["json"]["routed_dp_rank"]: (args, kwargs) for args, kwargs in calls
        }
        self.assertEqual(set(calls_by_rank), set(range(server_args.dp_size)))

        for dp_rank, (args, kwargs) in calls_by_rank.items():
            self.assertEqual(args, ("http://localhost:30000/generate",))
            self.assertEqual(kwargs["json"]["input_ids"], [10, 11, 12, 13])
            self.assertEqual(kwargs["json"]["bootstrap_host"], FAKE_BOOTSTRAP_HOST)
            self.assertEqual(kwargs["json"]["bootstrap_room"], dp_rank)
            self.assertFalse(kwargs["ssl"])


class TestVlmWarmupFollowsTheSpeculativeAlgorithm(CustomTestCase):
    """A speculative algorithm that refuses multimodal requests would abort
    the image warmup of a vision model: that server warms up on text."""

    def setUp(self):
        super().setUp()
        saved = dict(_REGISTRY)
        self.addCleanup(lambda: (_REGISTRY.clear(), _REGISTRY.update(saved)))

        class _TextOnly(CustomSpecAlgo):
            def supports_mm_inputs(self) -> bool:
                return False

        @SpeculativeAlgorithm.register("MY_TEXT_ONLY", spec_class=_TextOnly)
        def _factory(server_args):
            return None

    def _is_vlm(self, speculative_algorithm):
        from sglang.srt.entrypoints import http_server
        from sglang.srt.runtime_context import get_context

        with (
            get_context().override_server_args(
                speculative_algorithm=speculative_algorithm,
                language_only=False,
                language_model_only=False,
            ),
            patch.object(http_server, "is_mps", return_value=False),
        ):
            return _is_vlm_warmup_model({"has_image_understanding": True})

    def test_text_only_algorithm_warms_up_on_text(self):
        self.assertTrue(self._is_vlm(None))
        self.assertTrue(self._is_vlm("EAGLE3"))
        self.assertFalse(self._is_vlm("MY_TEXT_ONLY"))


if __name__ == "__main__":
    unittest.main()
