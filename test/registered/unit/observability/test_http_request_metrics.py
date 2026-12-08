from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from starlette.routing import Match

import sglang.srt.entrypoints.http_server as http_server
from sglang.srt.observability import http_request_metrics
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase

UNKNOWN_PATH = "/__no_such_route__"


class TestHttpRequestMetrics(CustomTestCase):
    def test_route_path_format_fallback(self):
        class Route:
            path = None
            path_format = "/items/{item_id}"

            def matches(self, scope):
                return Match.FULL, {}

        request = SimpleNamespace(
            app=SimpleNamespace(routes=[Route()]),
            scope={},
            url=SimpleNamespace(path="/items/1"),
        )

        path, handled = http_request_metrics._get_fastapi_request_path(request)

        self.assertTrue(handled)
        self.assertEqual(path, "/items/{item_id}")

    def test_module_level_app_records_requests(self):
        # Tokenizer workers re-import http_server and serve its module-level app,
        # so the middleware must be on it, while the metrics must wait for
        # init_http_request_metrics().
        self.assertIsNone(http_request_metrics._http_request_metrics)

        http_request_metrics.init_http_request_metrics()
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.addCleanup(reset_context)
        TestClient(http_server.app).get(UNKNOWN_PATH)

        self.assertEqual(
            1.0,
            REGISTRY.get_sample_value(
                "sglang:http_requests_total",
                {"endpoint": UNKNOWN_PATH, "method": "GET"},
            ),
        )


if __name__ == "__main__":
    unittest.main()
