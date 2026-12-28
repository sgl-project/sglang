"""Nightly olmOCR-bench accuracy test for DeepSeek-OCR-2 on CPU (Xeon).

GSM8K does not apply to this OCR model, so olmOCR-bench is run via
``benchmark/ocr/bench_sglang.py`` against a server launched by this test
(defaulting to the first 50 pages per split; set OLMOCR_BENCH_MAX_SAMPLES=-1
for the full 1,403-page benchmark).
The dataset location is passed through the OLMOCR_BENCH_DIR env var.

Registry: nightly-test-cpu-intel suite
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from urllib.parse import urlparse

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import CPU_BASE_ARGS, CPU_LAUNCH_TIMEOUT
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
    write_github_step_summary,
)

# 50 pages/split (~336 pages) takes ~45m including startup, well under the 3h limit.
register_cpu_ci(est_time=3000, suite="nightly-test-cpu-intel")

# test/registered/cpu/<this file> -> parents[3] is the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_BENCH_DIR = _REPO_ROOT / "olmOCR-bench" / "bench_data"

_ALL_SPLITS = {
    "arxiv_math",
    "old_scans_math",
    "table_tests",
    "old_scans",
    "headers_footers",
    "multi_column",
    "long_tiny_text",
}


class TestDeepSeekOCR2OlmBenchXeon(CustomTestCase):
    model = "deepseek-ai/DeepSeek-OCR-2"
    # Unweighted mean of per-split scores on the 50-page/split subset (Xeon measured 80.3%).
    accuracy = 0.78
    # Errored samples are dropped from the score, so cap how many may be dropped.
    max_error_rate = 0.01
    concurrency = int(os.environ.get("OLMOCR_BENCH_CONCURRENCY", "8"))
    split = os.environ.get("OLMOCR_BENCH_SPLIT", "all")
    # Deterministic per-split slice (336/1403 pages); set -1 for the full benchmark.
    max_samples = int(os.environ.get("OLMOCR_BENCH_MAX_SAMPLES", "50"))

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.bench_dir = Path(os.environ.get("OLMOCR_BENCH_DIR", _DEFAULT_BENCH_DIR))
        cls.output_dir = _REPO_ROOT / "ocr_bench_results_full"
        cls.output_dir.mkdir(parents=True, exist_ok=True)
        # Keep the server log so a mid-run crash can be diagnosed afterwards.
        cls.server_log = open(cls.output_dir / "server.log", "w", encoding="utf-8")
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=CPU_LAUNCH_TIMEOUT,
            other_args=list(CPU_BASE_ARGS),
            # bench_sglang renders PDFs synchronously, leaving pooled connections idle past the 5s default.
            env={"SGLANG_TIMEOUT_KEEP_ALIVE": "600"},
            return_stdout_stderr=(cls.server_log, cls.server_log),
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None):
            terminate_and_kill_process_tree(cls.process)
        cls.server_log.close()

    def test_olmocr_bench(self):
        if not self.bench_dir.exists():
            self.fail(
                f"olmOCR-bench data not found at {self.bench_dir}. Download it with: "
                "hf download --repo-type dataset allenai/olmOCR-bench "
                "--local-dir ./olmOCR-bench"
            )

        parsed = urlparse(self.base_url)
        cmd = [
            sys.executable,
            "-m",
            "benchmark.ocr.bench_sglang",
            "--host",
            parsed.hostname,
            "--port",
            str(parsed.port),
            "--model",
            self.model,
            "--bench-dir",
            str(self.bench_dir),
            "--split",
            self.split,
            "--prompt-mode",
            "markdown",
            "--concurrency",
            str(self.concurrency),
            "--request-timeout",
            "1800",
            "--render-dpi",
            "150",
            "--save-raw-outputs",
            "--output-dir",
            str(self.output_dir),
        ]
        if self.max_samples > 0:
            cmd += ["--max-samples", str(self.max_samples)]

        # The output dir is reused across runs; never score a stale summary.
        summary_path = self.output_dir / "summary.json"
        summary_path.unlink(missing_ok=True)

        try:
            subprocess.run(cmd, check=True, cwd=str(_REPO_ROOT))
        except subprocess.CalledProcessError as e:
            self.fail(f"olmOCR-bench run failed for {self.model}: {e}")

        if not summary_path.exists():
            self.fail(f"Benchmark produced no summary at {summary_path}")
        with open(summary_path, encoding="utf-8") as f:
            results = json.load(f)

        total_tests = sum(r.get("total_tests", 0) for r in results.values())
        total_passed = sum(r.get("total_passed", 0) for r in results.values())
        total_errored = sum(r.get("error_samples", 0) for r in results.values())
        total_samples = sum(r.get("total_samples", 0) for r in results.values())
        score = total_passed / total_tests if total_tests else 0.0
        split_scores = [
            r["total_passed"] / r["total_tests"]
            for r in results.values()
            if r.get("total_tests", 0) > 0
        ]
        mean_score = sum(split_scores) / len(split_scores) if split_scores else 0.0
        expected_splits = _ALL_SPLITS if self.split == "all" else {self.split}

        lines = [
            f"## DeepSeek-OCR-2 olmOCR-bench (Xeon, concurrency {self.concurrency})",
            "",
            "| Split | Tests | Passed | Score | Errored |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for split, r in results.items():
            lines.append(
                f"| {split} | {r.get('total_tests', 0)} | "
                f"{r.get('total_passed', 0)} | {r.get('overall_score', 0.0):.1f}% | "
                f"{r.get('error_samples', 0)} |"
            )
        lines.append(
            f"| **TOTAL** | {total_tests} | {total_passed} | "
            f"**{100.0 * score:.1f}%** | {total_errored} |"
        )
        lines.append(f"\nUnweighted split mean: **{100.0 * mean_score:.1f}%**")
        write_github_step_summary("\n".join(lines) + "\n")

        # bench_sglang skips missing splits with only a warning.
        self.assertEqual(
            set(results),
            expected_splits,
            f"olmOCR-bench split coverage mismatch for {self.model}",
        )
        empty_splits = [s for s, r in results.items() if r.get("total_tests", 0) == 0]
        self.assertEqual(empty_splits, [], f"Splits scored 0 tests: {empty_splits}")
        self.assertGreater(
            total_samples, 0, f"olmOCR-bench evaluated 0 samples for {self.model}"
        )
        self.assertLessEqual(
            total_errored / total_samples,
            self.max_error_rate,
            f"{total_errored}/{total_samples} samples errored for {self.model}, "
            f"above the {100.0 * self.max_error_rate:.1f}% limit; see server.log",
        )

        self.assertGreater(
            total_tests, 0, f"olmOCR-bench scored 0 tests for {self.model}"
        )
        self.assertGreaterEqual(
            mean_score,
            self.accuracy,
            f"olmOCR-bench split mean for {self.model} is {100.0 * mean_score:.1f}%, "
            f"below the {100.0 * self.accuracy:.1f}% threshold "
            f"({total_errored} samples errored)",
        )


if __name__ == "__main__":
    unittest.main()
