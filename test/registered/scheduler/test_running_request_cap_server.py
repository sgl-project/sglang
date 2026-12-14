"""Lower and lift the running-request cap of a live server through
/set_internal_state, and check that admission follows it."""

import threading
import time
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

_ADMIN_API_KEY = "test-admin-key"
_MAX_RUNNING_REQUESTS = 16
_LOWERED_CAP = 4
# The first batch decodes briefly so the lowered cap takes effect within
# seconds; the queued requests decode long enough to outlast the test.
_SHORT_NEW_TOKENS = 256
_LONG_NEW_TOKENS = 8192


class TestRunningRequestCapServer(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--max-running-requests",
                str(_MAX_RUNNING_REQUESTS),
                "--admin-api-key",
                _ADMIN_API_KEY,
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def _admin_post(self, path: str, payload: dict) -> requests.Response:
        response = requests.post(
            f"{self.base_url}{path}",
            json=payload,
            headers={"Authorization": f"Bearer {_ADMIN_API_KEY}"},
        )
        response.raise_for_status()
        return response

    def _set_cap(self, value) -> bool:
        response = self._admin_post(
            "/set_internal_state",
            {"server_args": {"max_running_requests_cap": value}},
        )
        return all(response.json())

    def _load(self) -> dict:
        loads = requests.get(f"{self.base_url}/v1/loads").json()["loads"]
        self.assertEqual(len(loads), 1)
        return loads[0]

    def _wait_for(self, predicate, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            load = self._load()
            if predicate(load):
                return load
            if time.monotonic() > deadline:
                self.fail(f"Load never satisfied the condition; last: {load}")
            time.sleep(0.2)

    def _generate(self, max_new_tokens: int):
        requests.post(
            f"{self.base_url}/generate",
            json={
                "text": "Tell me a long story.",
                "sampling_params": {
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                    "temperature": 0,
                },
            },
        )

    def _start(self, max_new_tokens: int, count: int) -> list:
        threads = [
            threading.Thread(target=self._generate, args=(max_new_tokens,), daemon=True)
            for _ in range(count)
        ]
        for thread in threads:
            thread.start()
        return threads

    def test_cap_drains_and_lifts_running_requests(self):
        self.assertFalse(self._set_cap(_MAX_RUNNING_REQUESTS + 1))

        threads = self._start(_SHORT_NEW_TOKENS, _MAX_RUNNING_REQUESTS)
        try:
            self._wait_for(
                lambda load: load["num_running_reqs"] == _MAX_RUNNING_REQUESTS,
                timeout=60,
            )
            # Lowered before the long requests arrive, so none of them is
            # admitted under the old cap.
            self.assertTrue(self._set_cap(_LOWERED_CAP))
            threads += self._start(_LONG_NEW_TOKENS, _MAX_RUNNING_REQUESTS)

            # The running short requests finish on their own; then only the
            # cap's worth of long ones is admitted.
            load = self._wait_for(
                lambda load: (
                    load["num_running_reqs"] == _LOWERED_CAP
                    and load["max_running_requests"] == _LOWERED_CAP
                    and load["num_waiting_reqs"] > 0
                ),
                timeout=60,
            )

            # Lifting the cap admits the queued requests right away, without
            # waiting for a running long request to finish.
            self.assertTrue(self._set_cap(None))
            self._wait_for(
                lambda load: (
                    load["num_running_reqs"] > _LOWERED_CAP
                    and load["max_running_requests"] == _MAX_RUNNING_REQUESTS
                ),
                timeout=10,
            )
        finally:
            self._admin_post("/abort_request", {"abort_all": True})
            for thread in threads:
                thread.join(timeout=60)


if __name__ == "__main__":
    unittest.main()
