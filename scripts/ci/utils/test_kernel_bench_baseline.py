import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import kernel_bench_baseline as bench
import yaml

ROOT = Path(bench.__file__).resolve().parents[3]


def _record(*, p50_us: float, timestamp: float = 1.0) -> dict:
    return {
        "schema_version": 1,
        "status": "ok",
        "case_id": "test-case",
        "bench_id": "test/bench_kernel.py",
        "params": {"size": 1024},
        "line": "jit",
        "gate": True,
        "tolerance": {"rel": 0.1, "abs_us": 1.0},
        "metrics": {"p50_us": p50_us},
        "env": {"gpu_name": "test-gpu", "commit": "test-commit"},
        "run": {"id": "test-run", "process": "test-process"},
        "timestamp": timestamp,
    }


def _evaluate_event(
    expression: str, *, event_name: str, cancelled: bool = False
) -> str | bool:
    expression = (
        expression.removeprefix("${{")
        .removesuffix("}}")
        .replace("github.event_name", repr(event_name))
        .replace("!cancelled()", repr(not cancelled))
        .replace("&&", " and ")
        .replace("||", " or ")
    )
    return eval(" ".join(expression.split()), {"__builtins__": {}})


class TestKernelBenchBaseline(unittest.TestCase):
    def test_workflow_pr_events_tag_records_and_enable_comparison(self):
        """The reusable workflow inherits the caller's PR event name."""
        workflow = ROOT / ".github/workflows/pr-test-jit-kernel.yml"
        jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
        step = next(
            s for s in jobs["jit-kernel-test"]["steps"] if s.get("name") == "Run test"
        )
        run_kind = step["env"]["KERNEL_BENCH_RUN_KIND"]
        compare_if = jobs["kernel-bench-compare"]["if"]
        for event, kind, compare in (
            ("pull_request", "pr", True),
            ("pull_request_target", "pr", True),
            ("schedule", "main", False),
            ("workflow_dispatch", "manual", False),
        ):
            with self.subTest(event=event):
                actual = (
                    _evaluate_event(run_kind, event_name=event),
                    _evaluate_event(compare_if, event_name=event),
                )
                self.assertEqual(first=actual, second=(kind, compare))
        self.assertFalse(
            _evaluate_event(
                compare_if, event_name="pull_request_target", cancelled=True
            )
        )

    def test_load_records_recovers_from_truncated_tail(self):
        """A partial final line must not discard earlier complete measurements."""
        record = _record(p50_us=100.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text(
                data=json.dumps(record) + '\n{"schema_version":', encoding="utf-8"
            )
            stderr = io.StringIO()
            with redirect_stderr(new_target=stderr):
                self.assertEqual(
                    first=bench.load_records(inputs=[str(path)]), second=[record]
                )
            self.assertIn(member=f"{path}:2:", container=stderr.getvalue())
            self.assertIn(member="warning", container=stderr.getvalue().lower())
            with self.assertRaises(json.JSONDecodeError):
                bench.load_records(inputs=[str(path)], strict=True)

    def test_window_must_be_positive_in_api_and_cli(self):
        """An invalid window must be rejected before slicing or writing output."""
        for window in (0, -1):
            with self.subTest(window=window, entrypoint="build"):
                with self.assertRaisesRegex(
                    expected_exception=ValueError, expected_regex="window must be >= 1"
                ):
                    bench.build(records=[_record(p50_us=100.0)], window=window)
            with self.subTest(window=window, entrypoint="cli"):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "baseline.json"
                    argv = [
                        bench.__file__,
                        "build",
                        "--inputs",
                        directory,
                        "--out",
                        str(path),
                        "--window",
                        str(window),
                    ]
                    stderr = io.StringIO()
                    with (
                        patch.object(target=sys, attribute="argv", new=argv),
                        redirect_stderr(new_target=stderr),
                    ):
                        with self.assertRaises(SystemExit) as error:
                            bench.main()
                    self.assertEqual(first=error.exception.code, second=2)
                    self.assertIn(
                        member="window must be >= 1", container=stderr.getvalue()
                    )
                    self.assertFalse(path.exists())

    def test_retry_uses_latest_timestamp_in_build_and_compare(self):
        """An earlier slow retry must not push the current median over tolerance."""
        latest = _record(p50_us=100.0, timestamp=2.0)
        earlier = _record(p50_us=200.0, timestamp=1.0)
        baseline = bench.build(records=[latest, earlier], window=7)
        (case,) = baseline["cases"]
        self.assertEqual(first=(case["p50_us"], case["n_runs"]), second=(100.0, 1))
        (row,) = bench.compare(baseline=baseline, records=[latest, earlier])
        self.assertEqual(
            first=(row["cur_us"], row["verdict"]), second=(case["p50_us"], "PASS")
        )

    def test_invalid_latencies_do_not_contribute_to_results(self):
        """Invalid timings must not produce baseline cases or comparison rows."""
        valid = _record(p50_us=100.0)
        baseline = bench.build(records=[valid], window=7)
        for p50_us in (float("nan"), -1.0, float("inf"), float("-inf")):
            invalid = _record(p50_us=p50_us)
            with self.subTest(p50_us=p50_us, source="current"):
                self.assertEqual(
                    first=bench.compare(baseline=baseline, records=[invalid]), second=[]
                )
            with self.subTest(p50_us=p50_us, source="build"):
                self.assertEqual(
                    first=bench.build(records=[invalid], window=7)["cases"], second=[]
                )
            with self.subTest(p50_us=p50_us, source="saved baseline"):
                invalid_base = {
                    **baseline,
                    "cases": [{**baseline["cases"][0], "p50_us": p50_us}],
                }
                self.assertEqual(
                    first=bench.compare(baseline=invalid_base, records=[valid]),
                    second=[],
                )


if __name__ == "__main__":
    unittest.main()
