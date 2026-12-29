"""Weight updates sent at once to both listeners of an attention-DP Rust server
(SGLANG_RUST_SERVER=1) must both finish, and the server must still serve
generations afterwards. Each listener used to hold its own update lock while
waiting for the other's, so neither update returned and admission stayed
closed (sgl-project/sglang#51333).

Attention DP, not plain ``--dp``: only its listeners are each other's peers, so
only there does an update cross from one listener to another."""

import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    ADMIN_LAUNCH_ARGS_FOR_TEST,
    DEFAULT_MLA_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    admin_post,
    is_rust_server_built,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from sglang.utils import wait_for_http_ready

register_cuda_ci(est_time=120, stage="base-b", runner_config="2-gpu-large")

DP_SIZE = 2

# Arbitrary and generous: reloading the test model takes seconds, while a
# deadlocked update never returns.
UPDATE_TIMEOUT_S = 300


@unittest.skipUnless(is_rust_server_built(), "embedded rust server extension not built")
class TestDataParallelismRustServer(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_MLA_MODEL_NAME_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST
        host, port = cls.base_url.rsplit(":", 1)
        # On one node, attention-DP rank k's listener binds --port + k.
        cls.listener_urls = [f"{host}:{int(port) + rank}" for rank in range(DP_SIZE)]
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--tp",
                DP_SIZE,
                "--attn-dp-size",
                DP_SIZE,
                *ADMIN_LAUNCH_ARGS_FOR_TEST,
            ],
            env={"SGLANG_RUST_SERVER": "1"},
        )
        # The launch waits for rank 0's listener only; each rank warms up alone.
        for url in cls.listener_urls[1:]:
            wait_for_http_ready(
                url + "/health_generate",
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                process=cls.process,
            )
        # An update fails if a rank is still finishing a probe's batch;
        # this flush waits until every rank is idle.
        admin_post(
            cls.base_url + "/flush_cache", params={"timeout": 30}, timeout=60
        ).raise_for_status()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process)

    def test_concurrent_updates_on_every_listener_finish(self):
        def update(url):
            return admin_post(
                url + "/update_weights_from_disk",
                json={"model_path": self.model},
                timeout=UPDATE_TIMEOUT_S,
            )

        with ThreadPoolExecutor(max_workers=DP_SIZE) as pool:
            responses = list(pool.map(update, self.listener_urls))
        for url, response in zip(self.listener_urls, responses):
            self.assertEqual(response.status_code, 200, f"{url}: {response.text}")
            body = response.json()
            self.assertTrue(body["success"], f"{url}: {body}")
            self.assertEqual(
                len(body["num_paused_requests"]),
                DP_SIZE,
                f"{url}: one entry per DP rank: {body}",
            )

        for url in self.listener_urls:
            response = requests.post(
                url + "/generate",
                json={
                    "text": "The capital of France is",
                    "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                },
                timeout=UPDATE_TIMEOUT_S,
            )
            self.assertEqual(response.status_code, 200, f"{url}: {response.text}")
            self.assertTrue(response.json()["text"], f"{url}: {response.text}")


if __name__ == "__main__":
    unittest.main()
