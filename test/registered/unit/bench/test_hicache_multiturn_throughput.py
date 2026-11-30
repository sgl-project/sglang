"""Verify failed requests do not contribute to reported HiCache throughput."""

import queue
import runpy
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestHicacheMultiturnThroughput(CustomTestCase):
    def test_failed_request_does_not_count_toward_throughput(self):
        script = (
            Path(__file__).resolve().parents[4] / "benchmark/hicache/bench_multiturn.py"
        )
        cls = runpy.run_path(str(script))["WorkloadGenerator"]

        class ResponseQueue(queue.SimpleQueue):
            def get(self, *args, **kwargs):
                return super().get_nowait()

        # The fixture represents a one-turn workload after both requests returned.
        workload = cls.__new__(cls)
        workload.response_queue = ResponseQueue()
        workload.response_queue.put((0, Namespace(success=False, error="fixture")))
        workload.response_queue.put(
            (
                1,
                Namespace(
                    success=True,
                    generated_text="done",
                    ttft=0.1,
                    tpot=None,
                    itl=[],
                    latency=0.3,
                    prompt_len=10,
                    cached_tokens=5,
                    generated_len=3,
                ),
            )
        )
        workload.api_format = "openai"
        workload.client_records = {1: {"history": [], "round": 0, "total_rounds": 1}}
        workload.performance_metrics = {
            key: []
            for key in (
                "ttft",
                "tpot",
                "itl",
                "latency",
                "prompt_len",
                "cached_tokens",
                "generated_len",
            )
        }
        workload.completed_requests = 0
        workload.enable_round_barrier = False
        workload.request_rate = 2
        workload.request_sender = lambda: None
        workload.finished_time = 2.0
        workload.pbar = Namespace(n=2, total=2, close=lambda: None)

        def thread(target, **kwargs):
            return SimpleNamespace(start=target, join=lambda: None)

        with patch.dict(
            cls.run.__globals__,
            threading=Namespace(Thread=thread),
            time=Namespace(perf_counter=lambda: 0.0),
        ):
            summary = workload.run()["summary"]

        self.assertEqual(workload.completed_requests, 2)
        self.assertEqual(summary["total_requests"], 1)
        self.assertEqual(summary["throughput"], 0.5)


if __name__ == "__main__":
    unittest.main()
