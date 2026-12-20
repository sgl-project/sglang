import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.nightly_bench_utils import (
    BenchmarkResult,
    generate_markdown_report,
    generate_simple_markdown_report,
)
from sglang.test.nightly_utils import NightlyBenchmarkRunner
from sglang.test.performance_test_runner import run_performance_test
from sglang.test.test_utils import CustomTestCase, ModelLaunchSettings

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _result(
    *,
    acc_length: float | None = 2.5,
    input_throughput: float = 1200.0,
    output_throughput: float = 400.0,
) -> BenchmarkResult:
    return BenchmarkResult(
        model_path="test-model",
        run_name="default",
        batch_size=8,
        input_len=128,
        output_len=16,
        total_output_tokens=128,
        latency=0.75,
        input_throughput=input_throughput,
        output_throughput=output_throughput,
        overall_throughput=1600.0,
        last_ttft=0.15,
        last_gen_throughput=50.0,
        acc_length=acc_length,
    )


class TestNightlyBenchUtils(CustomTestCase):
    def test_missing_accept_length(self):
        """Non-speculative runs can omit accept length."""
        self.assertEqual(
            first=_result(acc_length=None).to_markdown_row(),
            second="| 8 | 128 | 0.75 | 1200.00 | 400.00 | n/a | 20.00 | 0.66 | 1.39 |\n",
        )

    def test_detailed_rows_with_invalid_output_throughput(self):
        """Unavailable output throughput cannot yield ITL or output cost."""
        for throughput in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(throughput=throughput):
                result = _result(output_throughput=throughput)
                self.assertEqual(
                    first=result.to_markdown_row(),
                    second="| 8 | 128 | 0.75 | 1200.00 | n/a | 2.5 | n/a | 0.66 | n/a |\n",
                )
                self.assertEqual(
                    first=result.to_markdown_row(include_latency_breakdown=True),
                    second="| 8 | 128 | 16 | 0.75 | 0.15 | n/a | 1200.00 | n/a | n/a |\n",
                )

    def test_zero_input_throughput(self):
        """Missing input throughput leaves the output metrics available."""
        self.assertEqual(
            first=_result(input_throughput=0.0).to_markdown_row(),
            second="| 8 | 128 | 0.75 | n/a | 400.00 | 2.5 | 20.00 | n/a | 1.39 |\n",
        )

    def test_empty_reports(self):
        """Empty benchmark runs have no Markdown heading or table."""
        for builder in (generate_markdown_report, generate_simple_markdown_report):
            with self.subTest(builder=builder.__name__):
                self.assertEqual(first=builder(results=[]), second="")
        self.assertEqual(
            first=generate_simple_markdown_report(results=[], guard_itl=False),
            second="",
        )

    def test_guarded_simple_report_with_invalid_output_throughput(self):
        """Default simple reports label unavailable ITL as missing."""
        for throughput in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(throughput=throughput):
                report = generate_simple_markdown_report(
                    results=[_result(output_throughput=throughput)]
                )
                self.assertEqual(
                    first=report.splitlines()[-1],
                    second="| 8 | 128 | 0.75 | 1200.00 | n/a | n/a |",
                )

    def test_unguarded_simple_report_propagates_zero_division(self):
        """Suites opting out of ITL guards retain a strict division."""
        with self.assertRaises(ZeroDivisionError):
            generate_simple_markdown_report(
                results=[_result(output_throughput=0.0)], guard_itl=False
            )

    def test_positive_markdown_rows_are_unchanged(self):
        result = _result()
        self.assertEqual(
            first=result.to_markdown_row(),
            second="| 8 | 128 | 0.75 | 1200.00 | 400.00 | 2.5 | 20.00 | 0.66 | 1.39 |\n",
        )
        self.assertEqual(
            first=result.to_markdown_row(
                acc_latency=0.35, include_latency_breakdown=True
            ),
            second="| 8 | 128 | 16 | 0.75 | 0.15 | 20.00 | 1200.00 | 400.00 | 0.35 |\n",
        )
        for guard_itl in (True, False):
            with self.subTest(guard_itl=guard_itl):
                report = generate_simple_markdown_report(
                    results=[_result(output_throughput=200.0), result],
                    guard_itl=guard_itl,
                )
                self.assertEqual(
                    first=report.splitlines()[3:],
                    second=["| 8 | 128 | 0.75 | 1200.00 | 400.00 | 20.00 |"],
                )

    def test_itl_baseline_unavailable(self):
        """The baseline reports invalid throughput and retains benchmark data."""
        for throughput in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(throughput=throughput):
                result = _result(output_throughput=throughput)
                runner = NightlyBenchmarkRunner(
                    result_dir=".", test_name="Unit", base_url="http://localhost"
                )
                with patch.object(
                    target=runner,
                    attribute="run_benchmark_for_model",
                    return_value=([result], True, None),
                ):
                    outcome = run_performance_test(
                        model=ModelLaunchSettings(model_path=result.model_path),
                        perf_runner=runner,
                        batch_sizes=[result.batch_size],
                        input_lens=(result.input_len,),
                        output_lens=(result.output_len,),
                        baseline_itl_ms=30.0,
                        emit_report=False,
                    )
                self.assertFalse(outcome.passed)
                self.assertEqual(
                    first=outcome.error,
                    second=f"ITL unavailable: output_throughput={throughput} tok/s (batch_size=8)",
                )
                self.assertEqual(first=outcome.benchmark_results, second=[result])


if __name__ == "__main__":
    unittest.main()
