"""flush_cache during a retract pause with HiCache: host backups issued before the
pause are reaped only by the scheduler's HiCache polling, which a paused loop must keep running."""

import random
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    admin_post,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=150, stage="base-b", runner_config="1-gpu-small")


class TestHiCachePauseRetractFlush(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            DEFAULT_MODEL_NAME_FOR_TEST,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--enable-hierarchical-cache",
                "--hicache-write-policy",
                "write_through",
                # Many small prefill chunks: each one inserts into the tree and
                # starts a backup, so one is in flight when the pause lands.
                "--chunked-prefill-size",
                "512",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process.pid)

    def _generate(self, seed):
        rng = random.Random(seed)
        return requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": [rng.randrange(1000, 20000) for _ in range(6000)],
                "sampling_params": {"max_new_tokens": 16},
            },
            timeout=600,
        )

    def test_flush_after_retract_pause(self):
        for cycle in range(3):
            with ThreadPoolExecutor(max_workers=16) as executor:
                futures = [
                    executor.submit(self._generate, cycle * 16 + i) for i in range(16)
                ]
                time.sleep(1.5)
                admin_post(
                    self.base_url + "/pause_generation",
                    json={"mode": "retract"},
                    timeout=30,
                ).raise_for_status()
                try:
                    self.assertFalse(all(f.done() for f in futures))
                    deadline = time.time() + 30
                    while (
                        status := requests.get(
                            self.base_url + "/flush_cache"
                        ).status_code
                    ) != 200:
                        self.assertLess(
                            time.time(),
                            deadline,
                            f"cycle {cycle}: flush_cache kept returning {status}",
                        )
                        time.sleep(1)
                finally:
                    admin_post(
                        self.base_url + "/continue_generation", json={}, timeout=30
                    ).raise_for_status()
                for f in futures:
                    self.assertEqual(f.result().status_code, 200)


if __name__ == "__main__":
    unittest.main()
