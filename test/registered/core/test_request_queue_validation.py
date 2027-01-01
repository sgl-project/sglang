import asyncio
import os
import re
import unittest

import aiohttp

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    STDERR_FILENAME,
    STDOUT_FILENAME,
    CustomTestCase,
    popen_launch_server,
    send_concurrent_generate_requests,
    send_generate_requests,
)

register_cuda_ci(est_time=70, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=65, stage="base-b", runner_config="1-gpu-small-amd")


class TestMaxQueuedRequests(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST

        cls.stdout = open(STDOUT_FILENAME, "w")
        cls.stderr = open(STDERR_FILENAME, "w")

        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=(
                "--max-running-requests",  # Enforce max request concurrency is 1
                "1",
                "--max-queued-requests",  # Enforce max queued request number is 1
                "1",
                "--attention-backend",
                "triton",
            ),
            return_stdout_stderr=(cls.stdout, cls.stderr),
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)
        cls.stdout.close()
        cls.stderr.close()
        os.remove(STDOUT_FILENAME)
        os.remove(STDERR_FILENAME)

    def test_max_queued_requests_validation_with_serial_requests(self):
        """Verify request is not throttled when the max concurrency is 1."""
        status_codes = send_generate_requests(
            self.base_url,
            num_requests=10,
        )

        for status_code in status_codes:
            assert status_code == 200  # request shouldn't be throttled

    def test_max_queued_requests_validation_with_concurrent_requests(self):
        """Verify request throttling with concurrent requests."""
        status_codes = asyncio.run(
            send_concurrent_generate_requests(self.base_url, num_requests=10)
        )
        self.assertLessEqual(status_codes.count(200), 2)

        # expected_status_codes = [200, 200, 503, 503, 503, 503, 503, 503, 503, 503]
        # self.assertEqual(status_codes, expected_status_codes)

    def test_max_queued_requests_streaming_returns_http_status(self):
        """A streaming request rejected by the queue limit gets HTTP 503,
        not HTTP 200 with an SSE error event."""

        async def send_one(session, path, payload):
            async with session.post(f"{self.base_url}{path}", json=payload) as resp:
                return resp.status, await resp.text()

        async def send_all():
            chat = {
                "model": self.model,
                "messages": [{"role": "user", "content": "Write a long story."}],
                "max_tokens": 128,
                "stream": True,
            }
            completion = {
                "model": self.model,
                "prompt": "Write a long story.",
                "max_tokens": 128,
                "stream": True,
            }
            async with aiohttp.ClientSession() as session:
                # One request per endpoint with no other load: must be admitted.
                admitted = [
                    await send_one(session, "/v1/chat/completions", chat),
                    await send_one(session, "/v1/completions", completion),
                ]
                burst = await asyncio.gather(
                    *[
                        send_one(session, "/v1/chat/completions", chat)
                        for _ in range(5)
                    ],
                    *[
                        send_one(session, "/v1/completions", completion)
                        for _ in range(5)
                    ],
                )
                return admitted, burst

        admitted, results = asyncio.run(send_all())
        for status, body in admitted:
            self.assertEqual(status, 200)
            self.assertIn('"choices"', body)
            self.assertNotIn('data: {"error"', body)
            self.assertTrue(body.rstrip().endswith("data: [DONE]"))

        status_codes = [status for status, _ in results]
        self.assertLessEqual(status_codes.count(200), 2)
        for status, body in results:
            self.assertIn(status, (200, 503))
            if status == 200:
                self.assertNotIn('data: {"error"', body)

    def test_max_running_requests_and_max_queued_request_validation(self):
        """Verify running request and queued request numbers based on server logs."""
        rr_pattern = re.compile(r"#running-req:\s*(\d+)")
        qr_pattern = re.compile(r"#queue-req:\s*(\d+)")

        with open(STDERR_FILENAME) as lines:
            for line in lines:
                rr_match, qr_match = rr_pattern.search(line), qr_pattern.search(line)
                if rr_match:
                    assert int(rr_match.group(1)) <= 1
                if qr_match:
                    assert int(qr_match.group(1)) <= 1


if __name__ == "__main__":
    unittest.main()
