"""Unit tests for the client session that server_traffic requests share."""

import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sglang.benchmark.datasets.common import DatasetRow
from sglang.benchmark.server_traffic import benchmark
from sglang.benchmark.traffic_args import TrafficArgs
from sglang.benchmark.traffic_requests import (
    RequestFuncInput,
    async_request_openai_completions,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _CompletionsHandler(BaseHTTPRequestHandler):
    """Records the client port and the Cookie header of every request."""

    protocol_version = "HTTP/1.1"

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.seen.append((self.client_address[1], self.headers.get("Cookie")))
        if self.server.barrier is not None:
            self.server.barrier.wait()  # all requests must be open at once
        chunk = {"choices": [{"index": 0, "text": "hi"}]}
        payload = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Set-Cookie", "route=a")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802
        self.send_error(404)

    def log_message(self, fmt, *args):
        pass


class _Server(ThreadingHTTPServer):
    request_queue_size = 128  # room for every connection of the concurrency test


class _Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class TestServerTrafficClientSession(CustomTestCase):
    def setUp(self):
        self.server = _Server(("127.0.0.1", 0), _CompletionsHandler)
        self.server.seen = []
        self.server.barrier = None
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        # Not 127.0.0.1: aiohttp's cookie jar ignores the cookies of IP addresses.
        self.base_url = f"http://localhost:{self.server.server_port}"

    def _benchmark(self, num_prompts, max_concurrency=None):
        """Run benchmark() and return the (port, cookie) pairs the server saw."""
        row = DatasetRow(prompt="hello", prompt_len=1, output_len=1)
        result = asyncio.run(
            benchmark(
                api_url=self.base_url + "/v1/completions",
                base_url=self.base_url,
                model_id="dummy-model",
                tokenizer=_Tokenizer(),
                input_requests=[row] * num_prompts,
                extra_request_body={},
                args=TrafficArgs(
                    backend="vllm",
                    dataset_name="custom",
                    num_prompts=num_prompts,
                    max_concurrency=max_concurrency,
                    warmup_requests=0,
                    disable_tqdm=True,
                    output_file="/dev/null",
                ),
            )
        )
        self.assertEqual(result["completed"], num_prompts)
        return self.server.seen

    def test_benchmark_requests_reuse_one_connection(self):
        seen = self._benchmark(num_prompts=3, max_concurrency=1)
        self.assertEqual(len({port for port, _ in seen}), 1)

    def test_benchmark_requests_send_no_cookies(self):
        seen = self._benchmark(num_prompts=3, max_concurrency=1)
        self.assertEqual([cookie for _, cookie in seen], [None, None, None])

    def test_benchmark_has_no_connection_limit(self):
        # aiohttp's default connector holds at most 100 connections.
        n = 101
        self.server.barrier = threading.Barrier(n, timeout=10)
        self.assertEqual(len({port for port, _ in self._benchmark(n)}), n)

    def test_requests_outside_benchmark_open_their_own_connection(self):
        async def main():
            for _ in range(3):
                request = RequestFuncInput(
                    prompt="hello",
                    api_url=self.base_url + "/v1/completions",
                    prompt_len=1,
                    output_len=1,
                    model="dummy-model",
                    lora_name="",
                    image_data=None,
                    extra_request_body={},
                )
                output = await async_request_openai_completions(request)
                self.assertTrue(output.success, output.error)

        asyncio.run(main())
        self.assertEqual(len({port for port, _ in self.server.seen}), 3)


if __name__ == "__main__":
    unittest.main()
