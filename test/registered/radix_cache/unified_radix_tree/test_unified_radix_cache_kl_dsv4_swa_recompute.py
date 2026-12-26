"""DeepSeek-V4-Flash with --enable-swa-recompute on a squeezed SWA pool."""

import os
import tempfile
import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kl_test_utils import (
    test_input_output_logprobs_match_prefill_cache_hit_helper as assert_prefill_cache_hit,
)
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
    try_cached_model,
)

register_cuda_ci(est_time=1000, stage="nightly", runner_config="4-gpu-b200")

MODEL = "deepseek-ai/DeepSeek-V4-Flash"
SERVER_LAUNCH_TIMEOUT = 3600
NUM_PROMPTS = 8


class TestDeepSeekV4FlashSWARecompute(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = try_cached_model(MODEL)
        cls.base_url = DEFAULT_URL_FOR_TEST
        log_fd, cls.log_path = tempfile.mkstemp(suffix=".log")
        os.close(log_fd)
        cls.server_log = open(cls.log_path, "w")
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=SERVER_LAUNCH_TIMEOUT,
            return_stdout_stderr=(cls.server_log, cls.server_log),
            other_args=[
                "--trust-remote-code",
                "--tp",
                "4",
                "--moe-runner-backend",
                "flashinfer_mxfp4",
                "--mem-fraction-static",
                "0.90",
                "--chunked-prefill-size",
                "8192",
                "--max-total-tokens",
                "400000",
                # About 12.5K window rows: each 12-36K-token prompt evicts the
                # windows before it, not their full KV.
                "--swa-full-tokens-ratio",
                "0.032",
                "--max-running-requests",
                "1",
                "--enable-swa-recompute",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)
        cls.server_log.close()
        os.remove(cls.log_path)

    def test_rebuilt_window_matches_a_fresh_prefill(self):
        """Hits on evicted windows are served by a rebuild and decode like a
        full prefill."""
        # A retried attempt counts only the rebuilds it logged itself.
        log_start = os.path.getsize(self.log_path)
        assert_prefill_cache_hit(
            self.base_url,
            {self.model: {"kl_div": 0.01}},
            self.model,
            max_samples=NUM_PROMPTS,
            max_new_tokens=512,
            trust_remote_code=True,
            max_prompt_tokens=24000,
        )
        with open(self.log_path, "rb") as log:
            log.seek(log_start)
            rebuilds = log.read().count(b"#replay-token:")
        self.assertGreaterEqual(rebuilds, NUM_PROMPTS // 2)


if __name__ == "__main__":
    unittest.main()
