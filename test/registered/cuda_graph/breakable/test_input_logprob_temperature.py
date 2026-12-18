"""Exercise request-local input logprob temperatures through HTTP graph replay."""

import re
import time
import unittest

import requests
import torch

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")


class TestInputLogprobTemperature(CustomTestCase):
    def _prefill_passes(self, mode):
        response = requests.get(f"{DEFAULT_URL_FOR_TEST}/metrics", timeout=30)
        response.raise_for_status()
        return sum(
            map(
                float,
                re.findall(
                    rf'^sglang:cuda_graph_passes_total\{{[^}}]*mode="{mode}"[^}}]*\}}'
                    r"\s+([0-9.eE+-]+)$",
                    response.text,
                    re.MULTILINE,
                ),
            )
        )

    def _scores(self, *, graph):
        args = ["--enable-metrics", "--disable-radix-cache"]
        if not graph:
            args += ["--disable-prefill-cuda-graph"]
        process = popen_launch_server(
            "Qwen/Qwen3-0.6B",
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=args,
        )
        try:
            mode = "prefill_cuda_graph" if graph else "prefill_none"
            results = []
            for temperature in (None, 0.7, 1.0, 1.2):
                payload = {
                    "input_ids": [100, 200, 300, 400] * 8,
                    "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                    "return_logprob": True,
                    "logprob_start_len": 0,
                }
                if temperature is not None:
                    payload["input_logprob_temperature"] = temperature
                before = self._prefill_passes(mode)
                response = requests.post(
                    f"{DEFAULT_URL_FOR_TEST}/generate", json=payload, timeout=30
                )
                response.raise_for_status()
                rows = response.json()["meta_info"]["input_token_logprobs"]
                self.assertEqual([row[1] for row in rows], payload["input_ids"])
                self.assertIsNone(rows[0][0])
                results.append(torch.tensor([row[0] for row in rows[1:]]))
                # The response can be streamed before the scheduler reports metrics.
                deadline = time.monotonic() + 10
                after = self._prefill_passes(mode)
                while after <= before and time.monotonic() < deadline:
                    time.sleep(0.05)
                    after = self._prefill_passes(mode)
                self.assertGreater(after, before, f"{mode}, temperature={temperature}")
            return results
        finally:
            kill_process_tree(process.pid)

    def test_temperature_reaches_prefill_logits_tail(self):
        graph = self._scores(graph=True)
        eager = self._scores(graph=False)
        for scores in (graph, eager):
            # Unit temperature is unchanged even after a preceding 0.7 request.
            torch.testing.assert_close(scores[0], scores[2], atol=1e-5, rtol=0)
            for nonunit in (scores[1], scores[3]):
                self.assertGreater((nonunit - scores[0]).abs().mean().item(), 0.1)

        for replayed, reference in zip(graph, eager):
            # Padding may select a different GEMM kernel in graph mode.
            torch.testing.assert_close(replayed, reference, atol=0.1, rtol=0)


if __name__ == "__main__":
    unittest.main()
