"""Exercise diffusion fail-fast with real CPU-only pytest subprocesses."""

import ast
import json
import logging
import os
import runpy
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import tabulate

RUNNER_DIR = (
    Path(__file__).resolve().parents[2] / "python/sglang/multimodal_gen/test/runner"
)
run_pytest = runpy.run_path(str(RUNNER_DIR / "pytest_runner.py"))["run_pytest"]


class TestDiffusionFailFast(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory)
        self.enterContext(
            patch.dict(
                os.environ,
                DIFFUSION_RETRY_DIR=directory,
                PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                PYTEST_ADDOPTS="",
                SGLANG_DIFFUSION_RETRY_DEADLINE="",
            )
        )

    def _tests(self, source, *, filename="test_shard.py"):
        path = self.path / filename
        path.write_text(textwrap.dedent(source))
        return str(path)

    def _run(self, target, **kwargs):
        return run_pytest(
            files=[target],
            junit_xml_path=str(self.path / "junit.xml"),
            exitfirst=True,
            **kwargs,
        )

    def test_recovery_continues_only_unexecuted_selected_items(self):
        target = self._tests(
            """
            from pathlib import Path
            import pytest

            @pytest.mark.parametrize("case", ["before", "flaky", "after"])
            def test_item(case):
                trace = Path(__file__).with_suffix(".trace")
                previous = trace.read_text() if trace.exists() else ""
                trace.write_text(previous + case + "\\n")
                if case == "flaky" and case not in previous:
                    raise TimeoutError("transient")

            def test_excluded():
                pytest.fail("pytest -k filter was lost")
            """
        )
        code, executed, results = self._run(target, filter_expr="test_item")
        expected = ["before", "flaky", "after"]
        self.assertEqual(code, 0)
        self.assertCountEqual(executed, expected)
        self.assertEqual(results, dict.fromkeys(expected, "pass"))
        self.assertEqual(
            Path(target).with_suffix(".trace").read_text().splitlines(),
            ["before", "flaky", "flaky", "after"],
        )

    def test_collection_retry_can_recover_and_resume_after_an_item_retry(self):
        target = self._tests(
            """
            from pathlib import Path
            file = Path(__file__)
            collected = file.with_suffix(".collected")
            if not collected.exists():
                collected.touch()
                raise FileNotFoundError("transient collection error")

            def test_flaky():
                marker = file.with_suffix(".marker")
                if not marker.exists():
                    marker.touch()
                    raise TimeoutError("transient item error")

            def test_after():
                file.with_suffix(".after").touch()
            """
        )
        self.assertEqual(run_pytest(files=[target], exitfirst=True)[0], 0)
        self.assertTrue(Path(target).with_suffix(".after").is_file())

    def _two_failure_tests(self):
        return self._tests(
            """
            from pathlib import Path
            import pytest

            @pytest.mark.parametrize("case", ["flaky", "blocked", "after"])
            def test_item(case):
                marker = Path(__file__).with_suffix(".marker")
                if case == "flaky" and not marker.exists():
                    marker.touch()
                    raise TimeoutError("transient")
                if case == "blocked":
                    raise TimeoutError("persistent")
                if case == "after":
                    pytest.fail("ran after an unrecovered failure")
            """
        )

    def test_resumed_segment_shares_the_job_retry_budget(self):
        retry_file = self.path / "diffusion-retries-left"
        retry_file.write_text("1")
        code, _, results = self._run(self._two_failure_tests())
        self.assertEqual(code, 1)
        self.assertEqual(results, {"flaky": "pass", "blocked": "fail"})
        self.assertEqual(retry_file.read_text(), "0")

    def test_resumed_segment_shares_the_retry_deadline(self):
        os.environ["SGLANG_DIFFUSION_RETRY_DEADLINE"] = "600"
        clock = SimpleNamespace(
            time=iter([100, 599]).__next__, monotonic=time.monotonic
        )
        with patch.dict(run_pytest.__globals__, time=clock):
            code, _, results = self._run(self._two_failure_tests())
        self.assertEqual(code, 1)
        self.assertEqual(results, {"flaky": "pass", "blocked": "fail"})
        self.assertEqual((self.path / "diffusion-retries-left").read_text(), "2")

    def test_partition_keeps_failure_report_in_both_execution_modes(self):
        target = self._tests(
            """
            import pytest

            @pytest.mark.parametrize("case", ["first", "later"])
            def test_item(case):
                assert case != "first", "non-retryable regression"
            """
        )
        self._tests("def test_standalone(): pass\n", filename="test_standalone.py")
        source = RUNNER_DIR / "diffusion_suite_runner.py"
        tree = ast.parse(source.read_text())
        funcs = {
            "_run_partition_assignment",
            "_run_standalone_file",
            "_merge_execution_results",
            "_normalize_standalone_key",
            "_resolve_suite_files",
            "get_standalone_file_est_time",
            "write_execution_report",
        }
        # NOTE: Load the real execution path without importing GPU model definitions.
        tree.body = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in funcs
        ]
        namespace = dict(
            __file__=str(self.path / "runner/diffusion_suite_runner.py"),
            Path=Path,
            json=json,
            logger=logging.getLogger(__name__),
            time=time,
            tabulate=tabulate,
            PartitionAssignment=SimpleNamespace,
            _UPDATE_WEIGHTS_FROM_DISK_TEST_FILE="",
            FILE_SUITES={},
            TWO_GPU_UNIT_NODES={},
            run_pytest=run_pytest,
            get_case_est_time=lambda case: 1,
            _get_parametrized_files_for_case_ids=lambda *args: [target],
            STANDALONE_FILE_EST_TIMES={"1-gpu": {"test_standalone.py": 1}},
            DEFAULT_STANDALONE_EST_TIME_SECONDS=300,
        )
        exec(compile(tree, str(source), "exec"), namespace)
        assignment = SimpleNamespace(
            case_ids=["first", "later"], standalone_files=["test_standalone.py"]
        )
        for keep_going in (False, True):
            with self.subTest(continue_on_error=keep_going):
                args = SimpleNamespace(
                    suite="1-gpu",
                    partition_id=0,
                    total_partitions=1,
                    filter=None,
                    continue_on_error=keep_going,
                )
                with patch("builtins.print", wraps=print) as log:
                    code = namespace["_run_partition_assignment"](
                        args=args, target_dir=self.path, assignment=assignment
                    )
                report = json.loads(
                    (self.path / "execution_report_1-gpu_0.json").read_text()
                )
                expected = {"first": "fail"}
                if keep_going:
                    expected.update(later="pass")
                    expected["standalone:test_standalone.py"] = "pass"
                self.assertEqual(code, 1)
                self.assertEqual(report["case_results"], expected)
                self.assertCountEqual(report["executed_cases"], expected)
                self.assertTrue(
                    any(
                        "Failed cases and reasons" in str(call)
                        for call in log.call_args_list
                    )
                )
                self.assertFalse((self.path / "diffusion-retries-left").exists())
