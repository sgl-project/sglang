import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from sglang.benchmark.datasets import get_dataset
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestMooncakeDataset(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "trace.jsonl"

    def load(self, num_prompts):
        args = Namespace(
            dataset_name="mooncake",
            dataset_path=str(self.path),
            mooncake_workload="mooncake",
            num_prompts=num_prompts,
        )
        return get_dataset(args, tokenizer=None)

    def test_only_parses_requested_rows(self):
        self.path.write_text('{"timestamp": 2}\n\n{"timestamp": 1}\n{\n')

        self.assertEqual(self.load(2), [{"timestamp": 2}, {"timestamp": 1}])
        self.assertEqual(self.load(0), [])
        with self.assertRaises(json.JSONDecodeError):
            self.load(3)

    def test_limits_at_end_of_trace(self):
        self.path.write_text('{"timestamp": 2}\n\n{"timestamp": 1}\n')
        rows = [{"timestamp": 2}, {"timestamp": 1}]

        self.assertEqual(self.load(5), rows)
        self.assertEqual(self.load(sys.maxsize + 1), rows)
        self.assertEqual(self.load(-1), rows[:-1])


if __name__ == "__main__":
    unittest.main()
