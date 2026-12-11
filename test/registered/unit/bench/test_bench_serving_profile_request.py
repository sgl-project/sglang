"""Request bodies bench_serving sends to /start_profile and /stop_profile, against a stub server."""

import asyncio
import json
import tempfile
import threading
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sglang.benchmark.serving import async_request_profile, set_global_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ProfileHandler(BaseHTTPRequestHandler):
    """Records the path and JSON body of every request."""

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.requests.append((self.path, body))
        self.send_response(200)
        self.end_headers()

    def log_message(self, fmt, *args):
        pass


class TestBenchServingProfileRequest(CustomTestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _ProfileHandler)
        self.server.requests = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.output_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.output_dir.cleanup)

    def _send(self, endpoint, **flags):
        set_global_args(Namespace(profile_output_dir=self.output_dir.name, **flags))
        url = f"http://127.0.0.1:{self.server.server_port}{endpoint}"
        output = asyncio.run(async_request_profile(api_url=url))
        self.assertTrue(output.success, output.error)
        (path, body) = self.server.requests.pop()
        self.assertEqual(path, endpoint)
        return body

    def test_detailed_annotations_are_sent_only_when_requested(self):
        """Without the flag the request body is the same as before the flag existed."""
        self.assertNotIn("detailed_annotations", self._send("/start_profile"))
        body = self._send("/start_profile", profile_detailed_annotations=True)
        self.assertIs(body["detailed_annotations"], True)

    def test_stop_profile_does_not_carry_detailed_annotations(self):
        body = self._send("/stop_profile", profile_detailed_annotations=True)
        self.assertNotIn("detailed_annotations", body)


if __name__ == "__main__":
    unittest.main()
