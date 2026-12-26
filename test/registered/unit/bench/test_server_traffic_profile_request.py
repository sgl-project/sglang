"""Unit tests for the /start_profile and /stop_profile bodies server_traffic sends."""

import argparse
import asyncio
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from sglang.benchmark import traffic_requests
from sglang.benchmark.rust_client import UnsupportedByRustClient, check_supported
from sglang.benchmark.traffic_args import TrafficArgs
from sglang.benchmark.traffic_requests import (
    async_request_profile,
    call_profile_pd,
    set_global_args,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ProfileHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()


class TestProfileRequestBody(CustomTestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _ProfileHandler)
        self.server.requests = []
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.output_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.output_dir.cleanup()

    def _args(self, **flags):
        return TrafficArgs(profile_output_dir=self.output_dir.name, **flags)

    def _send(self, endpoint, args):
        output = asyncio.run(async_request_profile(self.url + endpoint, args=args))
        self.assertTrue(output.success, output.error)
        return self.server.requests[-1][1]

    def test_detailed_annotations_are_sent_only_when_requested(self):
        body = self._send("/start_profile", self._args())
        self.assertNotIn("detailed_annotations", body)

        body = self._send(
            "/start_profile", self._args(profile_detailed_annotations=True)
        )
        self.assertIs(body["detailed_annotations"], True)

    def test_stop_profile_does_not_carry_detailed_annotations(self):
        body = self._send(
            "/stop_profile", self._args(profile_detailed_annotations=True)
        )
        self.assertNotIn("detailed_annotations", body)

    def test_every_pd_worker_gets_detailed_annotations(self):
        urls = [("prefill", self.url), ("decode", self.url)]
        asyncio.run(
            call_profile_pd(
                urls, "start", self._args(profile_detailed_annotations=True)
            )
        )
        self.assertEqual(
            [
                (path, body["detailed_annotations"])
                for path, body in self.server.requests
            ],
            [("/start_profile", True), ("/start_profile", True)],
        )

    def test_legacy_global_args_without_the_option_send_no_annotations(self):
        legacy = argparse.Namespace(profile_output_dir=self.output_dir.name)
        with (
            patch.object(traffic_requests, "_global_args", None),
            self.assertWarns(FutureWarning),
        ):
            set_global_args(legacy)
            body = self._send("/start_profile", None)
        self.assertNotIn("detailed_annotations", body)

    def test_flag_parses_into_the_option(self):
        parser = argparse.ArgumentParser()
        TrafficArgs.add_cli_args(parser)
        parsed = TrafficArgs.from_cli_args(
            parser.parse_args(["--profile-detailed-annotations"])
        )
        self.assertTrue(parsed.profile_detailed_annotations)


class TestRustClientRejectsDetailedAnnotations(CustomTestCase):
    def test_rust_client_turns_away_detailed_annotations(self):
        check_supported(TrafficArgs())
        with self.assertRaisesRegex(
            UnsupportedByRustClient, "profile_detailed_annotations"
        ):
            check_supported(TrafficArgs(profile_detailed_annotations=True))


if __name__ == "__main__":
    unittest.main()
