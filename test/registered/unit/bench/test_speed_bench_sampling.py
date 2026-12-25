"""SPEED-Bench should tokenize only the rows selected for replay."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sglang.benchmark.datasets import speed_bench
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSpeedBenchSampling(CustomTestCase):
    def test_sampling_keeps_seed_order_and_limits_tokenization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "speed.jsonl"
            prompts = ["p0", "p1", "p2", "p3"]
            records = [
                {"category": "mixed", "turns": [prompt]} for prompt in prompts
            ] + [{"category": "excluded", "turns": ["other"]}]
            path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
            for count in (0, 2, 7):
                with self.subTest(count=count):
                    tokenizer = Mock()
                    tokenizer.apply_chat_template.side_effect = ValueError(
                        "no template"
                    )
                    tokenizer.encode.return_value = [1, 2]
                    baseline_rng = random.Random(42)
                    if count <= len(prompts):
                        expected = baseline_rng.sample(prompts, count)
                    else:
                        expected = (prompts * 2)[:count]
                        baseline_rng.shuffle(expected)
                    dataset = speed_bench.SpeedBenchDataset(
                        str(path), "mixed", 4, count
                    )
                    with patch.object(speed_bench, "random", random.Random(42)):
                        rows = dataset.load(tokenizer)
                    self.assertEqual([row.prompt for row in rows], expected)
                    self.assertEqual([row.prompt_len for row in rows], [2] * count)
                    self.assertEqual([row.output_len for row in rows], [4] * count)
                    self.assertEqual(tokenizer.encode.call_count, len(set(expected)))


if __name__ == "__main__":
    unittest.main()
