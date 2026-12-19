"""Regression for ASR inputs with no clips below the duration limit."""

import contextlib
import io
import runpy
import sys
import unittest
from argparse import Namespace
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from datasets import Dataset

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestAsrEmptyDataset(CustomTestCase):
    def test_all_clips_removed_by_duration_filter(self):
        script = Path(__file__).resolve().parents[4] / "benchmark/asr/bench_sglang.py"
        dataset = Dataset.from_dict({"duration_ms": [30_000, 41_000]})
        evaluate = ModuleType("evaluate")
        evaluate.load = None
        librosa = ModuleType("librosa")
        librosa.__spec__ = ModuleSpec("librosa", loader=None)
        with patch.dict(sys.modules, {"evaluate": evaluate, "librosa": librosa}):
            run = runpy.run_path(str(script))["run_evaluation"]

        args = Namespace(
            api_type="transcription",
            base_url="http://127.0.0.1:1",
            dataset="fixture",
            split="test",
            stream=False,
            n_examples=2,
            model="fixture",
            concurrency=1,
            language=None,
            show_predictions=False,
        )
        tokenizer = Namespace(from_pretrained=lambda *_: object())
        output = io.StringIO()
        with (
            patch.dict(
                run.__globals__,
                load_dataset=lambda *a, **kw: dataset,
                AutoTokenizer=tokenizer,
            ),
            contextlib.redirect_stdout(output),
        ):
            run(args)

        self.assertIn("No audio samples shorter than 30 seconds", output.getvalue())


if __name__ == "__main__":
    unittest.main()
