import unittest

import requests

from sglang.test.test_deterministic import BenchArgs, test_deterministic
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

DEFAULT_MODEL = "Qwen/Qwen3-8B"
COMMON_SERVER_ARGS = (
    "--trust-remote-code",
    "--cuda-graph-max-bs-decode",
    "32",
    "--enable-deterministic-inference",
)


class TestDeterministicBase(CustomTestCase):
    @classmethod
    def get_server_args(cls):
        return list(COMMON_SERVER_ARGS)

    @classmethod
    def get_model(cls):
        return DEFAULT_MODEL

    @classmethod
    def setUpClass(cls):
        cls.model = cls.get_model()
        cls.base_url = DEFAULT_URL_FOR_TEST
        # Identity, not a probe for --attention-backend: a subclass that
        # deliberately leaves the backend unspecified is a real test case.
        if cls is TestDeterministicBase:
            raise unittest.SkipTest("Skip the base test class")

        server_args = cls.get_server_args()
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=server_args,
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)

    def _extract_host_and_port(self, url):
        return url.split("://")[-1].split(":")[0], int(url.split(":")[-1])

    def test_single(self):
        args = BenchArgs()
        url = DEFAULT_URL_FOR_TEST
        args.host, args.port = self._extract_host_and_port(url)
        args.test_mode = "single"
        args.n_start = 10
        args.n_trials = 20
        args.temperature = 0.5  # test for deterministic sampling
        results = test_deterministic(args)
        for result in results:
            assert result == 1

    def test_prefix_with_logprobs(self):
        args = BenchArgs()
        url = DEFAULT_URL_FOR_TEST
        args.host, args.port = self._extract_host_and_port(url)
        args.test_mode = "prefix"
        args.n_start = 10
        args.n_trials = 10
        args.temperature = 0.5  # test for deterministic sampling
        args.return_logprob = True  # Enable logprobs comparison
        results = test_deterministic(args)
        for result in results:
            assert result == 1

    def test_radix_cache(self):
        """A radix cache hit must not change the logprobs of a prefill."""
        url = DEFAULT_URL_FOR_TEST
        response = requests.get(f"{url}/server_info", timeout=30)
        response.raise_for_status()
        server_info = response.json()

        # Resolved from RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND.
        if server_info["disable_radix_cache"]:
            self.skipTest(
                "radix cache is disabled under deterministic inference for the "
                f"{server_info['attention_backend']} attention backend"
            )

        args = BenchArgs()
        args.host, args.port = self._extract_host_and_port(url)
        args.test_mode = "radix_cache"
        results = test_deterministic(args)
        for result in results:
            assert result == 1
