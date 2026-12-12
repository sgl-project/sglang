from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=128, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=301, suite="extra-a-test-1-gpu-small-amd")

import time
import unittest

import requests

from sglang.srt.utils import is_hip
from sglang.test.kits.eval_accuracy_kit import MMLUMixin
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

_is_hip = is_hip()


class TestHiCache(CustomTestCase, MMLUMixin):
    mmlu_score_threshold = 0.64
    mmlu_num_examples = 256
    mmlu_num_threads = 32

    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--enable-hierarchical-cache",
                "--mem-fraction-static",
                0.7,
                # No fixed host-pool size on CUDA: the default ratio is
                # reduced to fit the runner's memory (and cgroup limit), where
                # a fixed 100 GB OOM-killed the server on smaller runners.
                *(["--hicache-size", 200] if _is_hip else []),
                "--page-size",
                "64",
                "--hicache-storage-backend",
                "file",
                "--enable-streaming-session",
            ],
            env={"SGLANG_ENABLE_RANK_CONSENSUS_CHECKER": "1"},
        )

    @classmethod
    def tearDownClass(cls):
        terminate_and_kill_process_tree(cls.process)
        time.sleep(5)

    def test_streaming_session_turns(self):
        """A later turn's storage prefetch at enqueue matches the session's own
        record, a prefix no storage lookup can extend."""
        session_id = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 4000, "streaming": True},
        ).json()
        prev_total = None
        for text in [
            "Let me tell you something about France. " * 8,
            "The capital of France is",
            "The population of the city is",
        ]:
            ret = requests.post(
                self.base_url + "/generate",
                json={
                    "text": text,
                    "session_params": {"id": session_id, "rid": None},
                    "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                },
            )
            self.assertEqual(ret.status_code, 200, ret.text)
            meta = ret.json()["meta_info"]
            if prev_total is not None:
                # A turn ending by length leaves its last token's KV uncomputed.
                self.assertIn(meta["cached_tokens"], (prev_total - 1, prev_total))
            prev_total = meta["prompt_tokens"] + meta["completion_tokens"]
        ret = requests.post(
            self.base_url + "/close_session", json={"session_id": session_id}
        )
        self.assertEqual(ret.status_code, 200)


if __name__ == "__main__":
    unittest.main()
