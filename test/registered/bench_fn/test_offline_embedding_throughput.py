import unittest

import torch

from sglang.benchmark.datasets import DatasetRow
from sglang.benchmark.offline_throughput import _offline_metrics
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestOfflineEmbeddingThroughput(unittest.TestCase):
    def test_counts_processed_tokens_and_complete_embeddings(self):
        outputs = [
            {"embedding": [1.0, 0.0], "meta_info": {"prompt_tokens": 6}},
            {"embedding": [0.0, 1.0], "meta_info": {"prompt_tokens": 12}},
        ]
        reqs = [DatasetRow(prompt="a", prompt_len=4, output_len=3)] * 2
        result = _offline_metrics("engine", reqs, outputs, 0.5, True)
        self.assertEqual(result["total_input_tokens"], 18)
        self.assertEqual(result["request_throughput"], 4)
        self.assertEqual(result["input_throughput"], 36)
        self.assertNotIn("output_throughput", result)
        with self.assertRaisesRegex(ValueError, "expected 3"):
            _offline_metrics("engine", reqs + reqs[:1], outputs, 0.5, True)
        outputs[0]["embedding"] = []
        with self.assertRaisesRegex(ValueError, "embedding"):
            _offline_metrics("engine", reqs, outputs, 0.5, True)

    def test_generation_keeps_output_throughput(self):
        reqs = [DatasetRow(prompt="hello", prompt_len=4, output_len=3)]
        outputs = [{"meta_info": {"prompt_tokens": 5, "completion_tokens": 2}}]
        result = _offline_metrics("engine", reqs, outputs, 0.5, False)
        self.assertEqual(result["total_input_tokens"], 4)
        self.assertEqual(result["total_output_tokens"], 2)
        self.assertEqual(result["output_throughput"], 4)
        self.assertEqual(result["total_throughput"], 12)

    def test_tensor_encoding_counts_all_rows(self):
        reqs = [DatasetRow(prompt="hello", prompt_len=1, output_len=0)]
        outputs = [
            {"embedding": torch.tensor([0.0, 0.5]), "meta_info": {"prompt_tokens": 3}}
        ]
        result = _offline_metrics("engine", reqs, outputs, 1.0, True)
        self.assertEqual(result["total_input_tokens"], 3)


if __name__ == "__main__":
    unittest.main()
