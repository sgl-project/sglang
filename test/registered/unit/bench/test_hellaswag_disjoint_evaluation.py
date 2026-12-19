"""Guard against scoring rows that were included as answered demonstrations."""

import json
import runpy
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sglang
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestHellaswagEvaluation(CustomTestCase):
    def test_few_shot_rows_are_not_scored(self):
        script = (
            Path(__file__).resolve().parents[4] / "benchmark/hellaswag/bench_sglang.py"
        )
        main = runpy.run_path(str(script))["main"]
        scored = []

        def run_batch(arguments, **kwargs):
            scored.extend(row["question"] for row in arguments)
            return [{"answer": row["choices"][0]} for row in arguments]

        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "examples.jsonl"
            results = Path(directory) / "results.jsonl"
            rows = [
                {
                    "activity_label": "fixture",
                    "ctx": f"row-{index}",
                    "endings": ["correct", "incorrect"],
                    "label": 0,
                }
                for index in range(4)
            ]
            data.write_text("".join(json.dumps(row) + "\n" for row in rows))
            args = Namespace(
                data_path=str(data),
                result_file=str(results),
                num_shots=2,
                num_questions=4,
                parallel=1,
                backend="fixture",
            )
            with (
                patch.object(
                    sglang, "function", lambda _: SimpleNamespace(run_batch=run_batch)
                ),
                patch.dict(
                    main.__globals__,
                    select_sglang_backend=lambda _: None,
                    set_default_backend=lambda _: None,
                ),
            ):
                main(args)
            result = json.loads(results.read_text())

        self.assertEqual(scored, ["fixture: row-2 ", "fixture: row-3 "])
        self.assertEqual(result["num_requests"], 2)
        self.assertEqual(result["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
