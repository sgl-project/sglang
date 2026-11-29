"""Unit tests for startup_time.py."""

import unittest

from sglang.srt.model_executor.graph_memory_usage import empty_graph_time_usage
from sglang.srt.observability.startup_time import (
    aggregate_scheduler_startup_times,
    build_engine_startup_time,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestStartupTimeAggregation(unittest.TestCase):
    def test_aggregate_handles_none_fields_and_none_cuda_graph(self):
        ranks = [
            {
                "load_weight": None,
                "kv_cache_allocation": 1.5,
                "scheduler_e2e": None,
                "cuda_graph": None,
            },
            {
                "load_weight": 3.25,
                "kv_cache_allocation": None,
                "scheduler_e2e": 6.0,
                "cuda_graph": {"decode": 2.0, "prefill": None},
            },
        ]
        res = build_engine_startup_time(ranks, tokenizer_e2e=0.75)
        self.assertEqual(res["load_weight"], 3.25)
        self.assertEqual(res["kv_cache_allocation"], 1.5)
        self.assertEqual(res["scheduler_e2e"], 6.0)
        self.assertEqual(res["cuda_graph"]["decode"], 2.0)
        self.assertEqual(res["cuda_graph"]["prefill"], 0.0)
        self.assertEqual(res["tokenizer_e2e"], 0.75)

    def test_aggregate_empty_and_none_entries(self):
        res = aggregate_scheduler_startup_times([None, {}])
        self.assertEqual(res["load_weight"], 0.0)
        self.assertEqual(res["kv_cache_allocation"], 0.0)
        self.assertEqual(res["scheduler_e2e"], 0.0)
        self.assertEqual(res["cuda_graph"], empty_graph_time_usage())


if __name__ == "__main__":
    unittest.main()
