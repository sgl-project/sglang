"""Unit tests for benchmark.serving accuracy routing (#1096 / #36064)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.benchmark.accuracy import (
    REQUIRED_ACCURACY_DATASETS,
    cli_accuracy_mode,
    resolve_eval_name,
    run_accuracy_eval,
    uses_sgl_eval,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.sgl_eval_utils import SGL_EVAL_BENCHMARKS
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

# Expected scorer backend for each acceptance dataset name.
_EXPECTED_EVAL = {
    "gsm8k": ("gsm8k", False),
    "gpqa": ("gpqa", True),
    "aime24": ("aime24", False),
    "aime25": ("aime25", True),
    "aime26": ("aime26", True),
    "mmmu": ("mmmu", False),
}


class TestAccuracyRouting(CustomTestCase):
    def test_required_datasets_resolve_to_supported_scorer(self):
        self.assertEqual(
            set(REQUIRED_ACCURACY_DATASETS),
            {"gsm8k", "gpqa", "aime24", "aime25", "aime26", "mmmu"},
        )
        for dataset in REQUIRED_ACCURACY_DATASETS:
            eval_name, expect_sgl = _EXPECTED_EVAL[dataset]
            self.assertEqual(resolve_eval_name(dataset), eval_name)
            self.assertEqual(uses_sgl_eval(eval_name), expect_sgl)
            if expect_sgl:
                self.assertIn(eval_name, SGL_EVAL_BENCHMARKS)

    def test_gpqa_aliases_select_diamond_sgl_eval_benchmark(self):
        # sgl-eval registers GPQA-Diamond under the name ``gpqa``.
        self.assertEqual(resolve_eval_name("gpqa"), "gpqa")
        self.assertEqual(resolve_eval_name("gpqa_diamond"), "gpqa")
        self.assertTrue(uses_sgl_eval("gpqa"))
        self.assertIn("gpqa", SGL_EVAL_BENCHMARKS)

    def test_run_accuracy_eval_routes_all_six_datasets(self):
        fake_metrics = {
            "score": 0.5,
            "num_examples": 7,
            "latency": 1.2,
            "output_throughput": 3.4,
        }
        for dataset, (eval_name, expect_sgl) in _EXPECTED_EVAL.items():
            args = SimpleNamespace(
                dataset_name=dataset,
                dataset_path=None,
                max_concurrency=8,
                num_prompts=7,
                host="127.0.0.1",
                port=30000,
                model="dummy-model",
                temperature=0.0,
                top_p=1.0,
                gsm8k_num_shots=5,
                response_answer_regex=None,
                hf_endpoint=None,
            )
            with (
                mock.patch(
                    "sglang.test.run_eval.run_eval", return_value=fake_metrics
                ) as mock_run_eval,
                mock.patch(
                    "sglang.test.sgl_eval_utils.run_sgl_eval",
                    return_value=fake_metrics,
                ) as mock_run_sgl,
            ):
                result = run_accuracy_eval(args, base_url="http://127.0.0.1:30000")
            self.assertEqual(result.dataset, dataset)
            self.assertEqual(result.eval_name, eval_name)
            self.assertAlmostEqual(result.accuracy, 0.5)
            self.assertEqual(result.num_samples, 7)
            if expect_sgl:
                mock_run_sgl.assert_called_once()
                mock_run_eval.assert_not_called()
                self.assertEqual(
                    mock_run_sgl.call_args.args[0].eval_name, eval_name
                )
            else:
                mock_run_eval.assert_called_once()
                mock_run_sgl.assert_not_called()
                self.assertEqual(
                    mock_run_eval.call_args.args[0].eval_name, eval_name
                )


class TestAccuracyCliMode(CustomTestCase):
    def test_eval_accuracy_exits_after_scoring(self):
        for dataset in ("gsm8k", "gpqa", "aime25", "mmmu"):
            self.assertEqual(
                cli_accuracy_mode(
                    dataset, eval_accuracy=True, accuracy_only=False
                ),
                "score_and_exit",
            )
            self.assertEqual(
                cli_accuracy_mode(
                    dataset, eval_accuracy=False, accuracy_only=True
                ),
                "score_and_exit",
            )

    def test_mmmu_throughput_without_accuracy_flag(self):
        self.assertEqual(
            cli_accuracy_mode("mmmu", eval_accuracy=False, accuracy_only=False),
            "throughput",
        )

    def test_pure_accuracy_datasets_refuse_without_flag(self):
        for dataset in ("gsm8k", "gpqa", "aime24", "aime25", "aime26"):
            self.assertEqual(
                cli_accuracy_mode(
                    dataset, eval_accuracy=False, accuracy_only=False
                ),
                "refuse",
            )


if __name__ == "__main__":
    unittest.main()
