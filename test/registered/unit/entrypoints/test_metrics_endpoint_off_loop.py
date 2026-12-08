"""The /metrics ASGI app must build the Prometheus exposition in a worker thread,
not on the event loop that streams generation responses, and still serve the
same body, content type and gzip encoding as prometheus_client's own app.
"""

import asyncio
import gzip
import threading
import unittest
from unittest.mock import patch

from prometheus_client import CollectorRegistry, Counter, exposition

from sglang.srt.entrypoints.server_utils import _make_threaded_metrics_app
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _registry():
    registry = CollectorRegistry()
    Counter("unit_test_requests", "Requests.", registry=registry).inc(3)
    return registry


def _get(app, headers=()):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "query_string": b"", "headers": list(headers)}
    asyncio.run(app(scope, receive, send))
    start, body = sent
    return start["status"], dict(start["headers"]), body["body"]


class TestMetricsEndpointOffLoop(CustomTestCase):
    def test_bakes_off_the_event_loop_thread(self):
        baked_on = []
        real = exposition._bake_output

        def spy(*args):
            baked_on.append(threading.current_thread())
            return real(*args)

        with patch.object(exposition, "_bake_output", spy):
            status, _, body = _get(_make_threaded_metrics_app(_registry()))

        self.assertEqual(status, 200)
        self.assertIn(b"unit_test_requests_total 3.0", body)
        self.assertTrue(baked_on)
        self.assertIsNot(baked_on[0], threading.main_thread())

    def test_honors_gzip_and_content_type(self):
        status, headers, body = _get(
            _make_threaded_metrics_app(_registry()),
            headers=[(b"accept-encoding", b"gzip")],
        )

        self.assertEqual(status, 200)
        self.assertEqual(headers[b"Content-Encoding"], b"gzip")
        self.assertTrue(headers[b"Content-Type"].startswith(b"text/plain"))
        self.assertIn(b"unit_test_requests_total 3.0", gzip.decompress(body))


if __name__ == "__main__":
    unittest.main()
