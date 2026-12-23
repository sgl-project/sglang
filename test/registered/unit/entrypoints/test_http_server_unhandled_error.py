import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.srt.entrypoints.http_server import app
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestUnhandledError(CustomTestCase):
    def test_unhandled_error_announces_the_close(self):
        """uvicorn closes the socket after an unhandled exception. When the 500 did
        not say so, a pooling proxy reused the socket and another client's request
        failed."""
        served = FastAPI(exception_handlers=app.exception_handlers)

        @served.get("/unhandled")
        async def unhandled():
            raise AttributeError("unhandled")

        client = TestClient(served, raise_server_exceptions=False)
        response = client.get("/unhandled")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.headers.get("connection"), "close")


if __name__ == "__main__":
    unittest.main()
