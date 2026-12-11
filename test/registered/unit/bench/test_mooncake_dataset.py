"""Mooncake dataset loading should honor the requested trace prefix."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.benchmark.datasets import mooncake
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMooncakeDataset(CustomTestCase):
    def test_limit_counts_records_without_parsing_the_unused_tail(self):
        rows = [{"timestamp": t, "hash_ids": [t]} for t in (10, 20, 30)]
        with tempfile.TemporaryDirectory() as directory:
            trace_path = Path(directory) / "trace.jsonl"
            trace_path.write_text("\n\n".join(map(json.dumps, rows)), encoding="utf-8")
            for limit, parsed in ((0, 0), (2, 2), (4, 3), (-1, 3)):
                with self.subTest(limit=limit):
                    dataset = mooncake.MooncakeDataset(
                        str(trace_path), "mooncake", limit
                    )
                    with patch.object(
                        mooncake.json, "loads", wraps=json.loads
                    ) as loads:
                        self.assertEqual(dataset.load(), rows[:limit])
                    self.assertEqual(loads.call_count, parsed)


if __name__ == "__main__":
    unittest.main()
