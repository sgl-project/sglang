"""Check that BoolQ scores boolean labels independent of case and whitespace."""

import json
import runpy
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import sglang
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class BenchmarkAnswer(dict):
    def get_meta_info(self, _name):
        return {"completion_tokens": 1}


class TestBoolqAnswerScoring(CustomTestCase):
    def test_normalizes_complete_boolean_labels_only(self):
        script = Path(__file__).resolve().parents[4] / "benchmark/boolq/bench_sglang.py"
        main = runpy.run_path(str(script))["main"]

        def run_batch(arguments, **kwargs):
            self.assertEqual(len(arguments), 4)
            return [
                BenchmarkAnswer(answer=answer)
                for answer in (" true ", "FALSE", "True because...", "False")
            ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            data = path / "questions.jsonl"
            result = path / "result.jsonl"
            rows = [
                {"question": "q?", "passage": " p", "answer": label}
                for label in (True, False, True, False)
            ]
            data.write_text("".join(json.dumps(row) + "\n" for row in rows))
            args = Namespace(
                train_data_path=data,
                test_data_path=data,
                result_file=result,
                num_shots=0,
                num_questions=4,
                parallel=1,
                backend="fixture",
            )
            with (
                patch.object(
                    sglang, "function", lambda _: Namespace(run_batch=run_batch)
                ),
                patch.dict(
                    main.__globals__,
                    select_sglang_backend=lambda _: None,
                    set_default_backend=lambda _: None,
                ),
            ):
                main(args)
            self.assertEqual(json.loads(result.read_text())["accuracy"], 0.75)


if __name__ == "__main__":
    unittest.main()
