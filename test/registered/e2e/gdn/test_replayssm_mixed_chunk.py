import unittest

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_cuda_ci(est_time=45, stage="extra-a", runner_config="1-gpu-small")


class TestReplaySSMMixedChunk(DefaultServerBase):
    model = "Qwen/Qwen3.5-0.8B"
    other_args = [
        "--enable-linear-replayssm",
        "--enable-mixed-chunk",
        "--chunked-prefill-size",
        "256",
        "--disable-radix-cache",
        "--cuda-graph-backend-decode",
        "full",
        "--cuda-graph-max-bs-decode",
        "2",
    ]

    def test_decode_graph_replay(self):
        """The first decode graph replay used to crash the server during warmup."""
        response = requests.post(
            f"{self.base_url}/generate",
            json={
                "input_ids": [[100] * 16, [200] * 512],
                "sampling_params": {"max_new_tokens": 8, "ignore_eos": True},
            },
            timeout=60,
        )
        response.raise_for_status()
        self.assertEqual(
            [r["meta_info"]["completion_tokens"] for r in response.json()], [8, 8]
        )


if __name__ == "__main__":
    unittest.main()
