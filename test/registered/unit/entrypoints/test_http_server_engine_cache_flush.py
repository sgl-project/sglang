import unittest
from unittest.mock import patch

import requests

from sglang.srt.entrypoints.http_server_engine import HttpServerEngineAdapter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestHttpServerEngineAdapter(CustomTestCase):
    def setUp(self):
        super().setUp()
        with patch("sglang.srt.entrypoints.http_server_engine.launch_server_process"):
            self.adapter = HttpServerEngineAdapter(
                model_path="dummy", host="127.0.0.1", port=30000
            )

    def _respond(self, status, body):
        response = requests.Response()
        response.status_code = status
        response._content = body
        post = patch.object(requests, "post", return_value=response)
        self.addCleanup(post.stop)
        return post.start()

    def test_flush_cache_returns_plain_text(self):
        post = self._respond(200, b"Cache flushed.\n")
        self.assertEqual(self.adapter.flush_cache(), "Cache flushed.\n")
        post.assert_called_once()
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:30000/flush_cache")

    def test_flush_cache_failure_raises(self):
        self._respond(400, b"Flush cache failed.\n")
        with self.assertRaises(requests.HTTPError):
            self.adapter.flush_cache()

    def test_json_endpoint_returns_decoded_result(self):
        self._respond(200, b'{"success": true}')
        self.assertEqual(self.adapter.end_weight_update(), {"success": True})


if __name__ == "__main__":
    unittest.main()
