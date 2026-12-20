import math
import os
import unittest
from unittest.mock import patch

from sglang.test.accuracy_test_runner import AccuracyTestParams, run_accuracy_test
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.simple_eval_common import map_with_progress
from sglang.test.test_utils import CustomTestCase, ModelLaunchSettings

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestAccuracyTestRunner(CustomTestCase):
    def _run_accuracy(self, metrics, baseline):
        with patch(
            target="sglang.test.accuracy_test_runner.run_sgl_eval",
            return_value=metrics,
        ):
            return run_accuracy_test(
                model=ModelLaunchSettings(model_path="test-model"),
                params=AccuracyTestParams(dataset="gpqa", baseline_accuracy=baseline),
                skip_server_launch=True,
            )

    def test_zero_score_is_preserved(self):
        """A zero score must fail the baseline even with a higher accuracy field."""
        result = self._run_accuracy(
            metrics={"score": 0.0, "accuracy": 0.85}, baseline=0.8
        )

        self.assertFalse(result.passed)
        self.assertEqual(first=result.score, second=0.0)

    def test_mean_score_takes_precedence(self):
        """The repeated-run mean decides the outcome regardless of one run's score."""
        for score, mean_score, baseline, passed in (
            (0.90, 0.50, 0.70, False),
            (0.0, 0.40, 0.30, True),
            (0.90, 0.0, 0.30, False),
        ):
            with self.subTest(score=score, mean_score=mean_score):
                result = self._run_accuracy(
                    metrics={"score": score, "mean_score": mean_score},
                    baseline=baseline,
                )

                self.assertEqual(first=result.passed, second=passed)
                self.assertEqual(first=result.score, second=mean_score)

    def test_accuracy_fallback(self):
        for metrics in (
            {"accuracy": 0.85},
            {"mean_score": None, "score": None, "accuracy": 0.85},
        ):
            with self.subTest(metrics=metrics):
                result = self._run_accuracy(metrics=metrics, baseline=0.8)

                self.assertTrue(result.passed)
                self.assertEqual(first=result.score, second=0.85)

    def test_nonfinite_score_is_rejected(self):
        """A non-finite score must fail with an explicit validation error."""
        for score in (math.nan, math.inf, -math.inf):
            with self.subTest(score=score):
                result = self._run_accuracy(
                    metrics={"score": score, "accuracy": 0.85}, baseline=0.8
                )

                self.assertFalse(result.passed)
                self.assertIsNone(result.score)
                self.assertIn(member="must be finite", container=result.error)

    def test_missing_score_is_rejected(self):
        """Missing scores must fail even when a real zero would meet the baseline."""
        result = self._run_accuracy(metrics={}, baseline=0.0)

        self.assertFalse(result.passed)
        self.assertIsNone(result.score)
        self.assertIn(member="Missing accuracy score", container=result.error)

    def test_baseline_comparison_is_inclusive_and_exact(self):
        score = 0.75
        for baseline, passed in (
            (score, True),
            (math.nextafter(score, math.inf), False),
        ):
            with self.subTest(baseline=baseline):
                result = self._run_accuracy(metrics={"score": score}, baseline=baseline)

                self.assertEqual(first=result.passed, second=passed)


class TestMapWithProgress(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(in_dict=os.environ, debug=""))

    def test_empty_input_returns_empty_list(self):
        """Empty inputs must not require a worker to produce an empty result."""
        for num_threads in (4, 0):
            with self.subTest(num_threads=num_threads):
                result = map_with_progress(f=abs, xs=[], num_threads=num_threads)

                self.assertEqual(first=result, second=[])

    def test_nonempty_input_preserves_order(self):
        result = map_with_progress(f=lambda value: value * 2, xs=[1, 2], num_threads=2)

        self.assertEqual(first=result, second=[2, 4])

    def test_invalid_thread_counts_are_rejected(self):
        for debug, num_threads in (("", 0), ("1", -1)):
            with (
                self.subTest(debug=debug, num_threads=num_threads),
                patch.dict(in_dict=os.environ, debug=debug),
                self.assertRaisesRegex(
                    expected_exception=ValueError, expected_regex="num_threads"
                ),
            ):
                map_with_progress(f=abs, xs=[1], num_threads=num_threads)


if __name__ == "__main__":
    unittest.main()
