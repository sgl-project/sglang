"""Nightly olmOCR-bench accuracy test for DeepSeek-OCR-2 on CPU (Xeon).

GSM8K does not apply to this OCR model, so the full olmOCR-bench is run via
``benchmark/ocr/bench_sglang.py`` against a server launched by this test.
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

register_cpu_ci(est_time=7200, suite="nightly-test-cpu-intel")

# test/registered/cpu/<this file> -> parents[3] is the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_BENCH_DIR = _REPO_ROOT / "olmOCR-bench" / "bench_data"


class TestDeepSeekOCR2OlmBenchXeon(CustomTestCase):
    model = "deepseek-ai/DeepSeek-OCR-2"
    # Aggregate score (total_passed / total_tests) must clear this.
    accuracy = 0.75
    concurrency = int(os.environ.get("OLMOCR_BENCH_CONCURRENCY", "4"))
    split = os.environ.get("OLMOCR_BENCH_SPLIT", "all")
    max_samples = int(os.environ.get("OLMOCR_BENCH_MAX_SAMPLES", "-1"))

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.bench_dir = Path(os.environ.get("OLMOCR_BENCH_DIR", _DEFAULT_BENCH_DIR))
        cls.output_dir = _REPO_ROOT / "ocr_bench_results_full"
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=CPU_LAUNCH_TIMEOUT,
            other_args=list(CPU_BASE_ARGS),
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None):
            terminate_and_kill_process_tree(cls.process.pid)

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

        try:
            subprocess.run(cmd, check=True, cwd=str(_REPO_ROOT))
        except subprocess.CalledProcessError as e:
            self.fail(f"olmOCR-bench run failed for {self.model}: {e}")

        summary_path = self.output_dir / "summary.json"
        if not summary_path.exists():
            self.fail(f"Benchmark produced no summary at {summary_path}")
        with open(summary_path, encoding="utf-8") as f:
            results = json.load(f)

        total_tests = sum(r.get("total_tests", 0) for r in results.values())
        total_passed = sum(r.get("total_passed", 0) for r in results.values())
        total_errored = sum(r.get("error_samples", 0) for r in results.values())
        score = total_passed / total_tests if total_tests else 0.0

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
        write_github_step_summary("\n".join(lines) + "\n")

        self.assertGreater(
            total_tests, 0, f"olmOCR-bench scored 0 tests for {self.model}"
        )
        self.assertGreaterEqual(
            score,
            self.accuracy,
            f"olmOCR-bench aggregate for {self.model} is {100.0 * score:.1f}%, "
            f"below the {100.0 * self.accuracy:.0f}% threshold "
            f"({total_errored} samples errored)",
        )


if __name__ == "__main__":
    unittest.main()
