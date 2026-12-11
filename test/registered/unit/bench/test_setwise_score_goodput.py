"""Setwise score goodput includes only fully returned candidate sets."""

import asyncio
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSetwiseScoreGoodput(CustomTestCase):
    def test_partial_or_extra_candidate_matrices_do_not_inflate_throughput(self):
        directory = Path(__file__).resolve().parents[4] / "benchmark/prefill_only"
        run = runpy.run_path(str(directory / "bench_setwise_score.py"))["_run_set_size"]
        args = SimpleNamespace(
            num_requests=3,
            warmup=0,
            concurrency=1,
            query_tokens=0,
            item_tokens=2,
            apply_softmax=False,
            return_pooled_hidden_states=False,
        )

        def run_batch(outputs):
            clock = iter([0.0, 0.0, 0.125, 0.125, 0.375, 0.375, 0.875, 1.0])
            scores = iter(outputs)

            async def score(**_kwargs):
                return SimpleNamespace(scores=next(scores))

            with patch.dict(
                run.__globals__, time=SimpleNamespace(perf_counter=lambda: next(clock))
            ):
                return asyncio.run(run(SimpleNamespace(async_score=score), args, 1, 2))

        complete = [[1.0], [2.0]]
        partial = [[1.0]]
        mixed = run_batch([[complete], [partial], [complete, complete]])
        self.assertEqual(mixed["requests"], 3)
        self.assertEqual(mixed["cand_per_s"], 2.0)
        self.assertEqual(mixed["failed_requests"], 2)
        self.assertEqual(mixed["req_per_s"], 1.0)
        self.assertEqual(mixed["avg_ms"], 125.0)

        invalid = run_batch([[], [partial], [complete, complete]])
        self.assertEqual(invalid["failed_requests"], 3)
        for metric in (
            "req_per_s",
            "cand_per_s",
            "avg_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
        ):
            self.assertEqual(invalid[metric], 0.0)


if __name__ == "__main__":
    unittest.main()
