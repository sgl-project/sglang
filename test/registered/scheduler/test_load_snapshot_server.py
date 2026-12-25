"""Integration tests for load snapshot with real servers.

Tests [no dp, normal dp] x [zmq, shm] by launching real servers
and querying /v1/loads.
"""

import json
import unittest
import urllib.request

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.eventually import eventually
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=217, stage="extra-a", runner_config="2-gpu-large")
register_amd_ci(est_time=330, suite="extra-a-test-2-gpu-large-amd")


def _query_loads(base_url):
    resp = urllib.request.urlopen(f"{base_url}/v1/loads", timeout=5)
    return json.loads(resp.read())


def _launch_and_check(test_case, other_args=None, env=None, expected_dp_size=1):
    process = popen_launch_server(
        DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
        DEFAULT_URL_FOR_TEST,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=other_args or [],
        env=env,
    )
    try:
        # The snapshot is published shortly after the server reports ready.
        @eventually(
            timeout=30, interval=0.5, exceptions=(AssertionError, OSError, ValueError)
        )
        def _check_loads():
            data = _query_loads(DEFAULT_URL_FOR_TEST)
            loads = data.get("loads", [])
            test_case.assertGreater(
                len(loads), 0, f"Expected non-empty loads, got: {data}"
            )
            test_case.assertEqual(len(loads), expected_dp_size)
            dp_ranks = sorted(l["dp_rank"] for l in loads)
            test_case.assertEqual(dp_ranks, list(range(expected_dp_size)))
            for load in loads:
                test_case.assertGreater(load["max_total_num_tokens"], 0)

        _check_loads()
    finally:
        kill_process_tree(process.pid)


class TestLoadSnapshotNoDP(CustomTestCase):
    def test_shm_backend(self):
        _launch_and_check(self, expected_dp_size=1)

    def test_zmq_backend(self):
        _launch_and_check(
            self,
            env={"SGLANG_LOAD_SNAPSHOT_USE_ZMQ": "1"},
            expected_dp_size=1,
        )


class TestLoadSnapshotNormalDP(CustomTestCase):
    def test_shm_backend(self):
        _launch_and_check(
            self,
            other_args=["--dp", "2"],
            expected_dp_size=2,
        )

    def test_zmq_backend(self):
        _launch_and_check(
            self,
            other_args=["--dp", "2"],
            env={"SGLANG_LOAD_SNAPSHOT_USE_ZMQ": "1"},
            expected_dp_size=2,
        )


if __name__ == "__main__":
    unittest.main()
