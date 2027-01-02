"""Unit tests for benchmark/robotwin/compare.py, the paired closed-loop gate."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_COMPARE = Path(__file__).resolve().parents[4] / "benchmark/robotwin/compare.py"
_spec = importlib.util.spec_from_file_location("robotwin_compare", _COMPARE)
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)


def _write_run(run_dir: Path, *, noise_seed: int, episodes: list[tuple]) -> Path:
    """episodes: (task, seed, success, instruction) per episode."""
    (run_dir / "results").mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"noise_seed": noise_seed}))
    with open(run_dir / "results" / "episodes.jsonl", "w") as f:
        for task, seed, success, instruction in episodes:
            record = {
                "task": task,
                "seed": seed,
                "success": success,
                "instruction": instruction,
            }
            f.write(json.dumps(record) + "\n")
    return run_dir


class TestMcNemarExact(CustomTestCase):
    def test_two_sided_binomial_tail(self):
        # 2 * P(X <= min) for X ~ Binomial(lost + gained, 1/2).
        self.assertEqual(compare._mcnemar_exact(5, 0), 2 / 32)
        self.assertEqual(compare._mcnemar_exact(2, 8), 2 * (1 + 10 + 45) / 1024)
        self.assertEqual(compare._mcnemar_exact(8, 2), compare._mcnemar_exact(2, 8))

    def test_capped_at_one(self):
        self.assertEqual(compare._mcnemar_exact(0, 0), 1.0)
        self.assertEqual(compare._mcnemar_exact(3, 3), 1.0)


class TestBootstrapInterval(CustomTestCase):
    def test_resamples_within_tasks(self):
        """The tasks are a fixed set, not a sample: a difference that is constant
        within every task has a zero-width interval. Resampling across tasks
        would mix the -1 and 0 tasks and widen it."""
        pairs = [("lost_all", 0, True, False)] * 10 + [("same", 0, True, True)] * 10
        low, high = compare._bootstrap_interval(
            pairs, confidence=0.95, resamples=2000, seed=0
        )
        self.assertEqual((low, high), (-0.5, -0.5))

    def test_run_pairs_are_separate_strata(self):
        """Pooled run pairs (ranges of one run, or other noise seeds) are
        resampled pair by pair, even for the same task."""
        pairs = [("task", 0, True, False)] * 10 + [("task", 1, True, True)] * 10
        low, high = compare._bootstrap_interval(
            pairs, confidence=0.95, resamples=2000, seed=0
        )
        self.assertEqual((low, high), (-0.5, -0.5))


class TestVerdict(CustomTestCase):
    def test_lower_bound_on_the_margin_passes(self):
        self.assertEqual(compare._verdict(low=-0.03, high=0.01, margin=0.03), "PASS")

    def test_failures_say_regression_or_inconclusive(self):
        regression = compare._verdict(low=-0.06, high=-0.01, margin=0.03)
        inconclusive = compare._verdict(low=-0.04, high=0.01, margin=0.03)
        self.assertTrue(regression.startswith("FAIL (regression"))
        self.assertTrue(inconclusive.startswith("FAIL (inconclusive"))


class TestPairRuns(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_refuses_runs_on_different_episodes(self):
        base = _write_run(
            self.root / "base", noise_seed=0, episodes=[("a", 1, True, "x")]
        )
        cand = _write_run(
            self.root / "cand", noise_seed=0, episodes=[("a", 2, True, "x")]
        )
        with self.assertRaises(SystemExit):
            compare._pair_runs(base, cand, run=0)

    def test_refuses_different_instructions(self):
        base = _write_run(
            self.root / "base", noise_seed=0, episodes=[("a", 1, True, "x")]
        )
        cand = _write_run(
            self.root / "cand", noise_seed=0, episodes=[("a", 1, True, "y")]
        )
        with self.assertRaises(SystemExit):
            compare._pair_runs(base, cand, run=0)

    def test_reports_independent_noise(self):
        base = _write_run(
            self.root / "base", noise_seed=0, episodes=[("a", 1, True, "x")]
        )
        cand = _write_run(
            self.root / "cand", noise_seed=1, episodes=[("a", 1, False, "x")]
        )
        pairs, same_noise = compare._pair_runs(base, cand, run=3)
        self.assertEqual(pairs, [("a", 3, True, False)])
        self.assertFalse(same_noise)


class TestExitStatus(CustomTestCase):
    """Scripts gate on the exit status: 0 for PASS, 1 for any FAIL."""

    def _run(self, candidate_successes: list[bool]) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = len(candidate_successes)
            base = _write_run(
                root / "base",
                noise_seed=0,
                episodes=[("a", i, True, "x") for i in range(n)],
            )
            cand = _write_run(
                root / "cand",
                noise_seed=0,
                episodes=[("a", i, s, "x") for i, s in enumerate(candidate_successes)],
            )
            return subprocess.run(
                [sys.executable, _COMPARE, "--baseline", base, "--candidate", cand],
                capture_output=True,
            ).returncode

    def test_pass_and_fail(self):
        self.assertEqual(self._run([True] * 100), 0)
        self.assertEqual(self._run([True] * 50 + [False] * 50), 1)


if __name__ == "__main__":
    unittest.main()
