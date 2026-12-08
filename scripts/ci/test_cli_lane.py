"""The cli lane runs the cli group's files of base-a-test-cpu for a PR that only
regenerates python/sglang/cli/_commands/, and every place that passes the
cookbook_commands change flag through stays in step."""

import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import rerun_groups  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compute_partitions = _load(
    "compute_partitions", ROOT / "scripts" / "ci" / "utils" / "compute_partitions.py"
)
path_routing = _load(
    "path_routing", ROOT / "python" / "sglang" / "test" / "ci" / "path_routing.py"
)

LANE = "cli-test-cpu"
COMMAND_FILE = "python/sglang/cli/_commands/Cloudflare--clef.json"


def _workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())


def _call_outputs(workflow):
    # YAML 1.1 reads the `on:` key as True.
    return workflow[True]["workflow_call"]["outputs"]


class TestCliLane(unittest.TestCase):
    def test_run_step_runs_the_group_files_of_the_lane_suites(self):
        job = _workflow("_pr-test-stage-cpu.yml")["jobs"]["run"]
        step = next(s for s in job["steps"] if s.get("name") == "Run test")

        def expression(match):
            text = match.group(0)
            return "0" if "matrix.partition" in text else "1" if ".size" in text else ""

        command = re.sub(r"\$\{\{.*?\}\}", expression, step["run"])
        script = (
            'python3() { if [ "$1" = run_suite.py ]; then printf "%s\\n" "$@"; '
            'else command python3 "$@"; fi; }\n' + command
        )
        with tempfile.TemporaryDirectory() as tmp:

            def arguments(test_group):
                env = dict(
                    os.environ,
                    SUITES="base-a-test-cpu",
                    TEST_GROUP=test_group,
                    RUNNER_TEMP=tmp,
                )
                return subprocess.check_output(
                    ["bash", "-e", "-c", script], cwd=ROOT, env=env, text=True
                ).split()

            args = arguments("cli")
            self.assertEqual(
                args[:7],
                [
                    "run_suite.py",
                    "--hw",
                    "cpu",
                    "--suite",
                    "base-a-test-cpu",
                    "--only-file-list",
                    f"{tmp}/test-group-files.txt",
                ],
            )
            self.assertEqual(
                Path(args[6]).read_text().splitlines(),
                rerun_groups.resolve_group("cli"),
            )
            self.assertNotIn("--only-file-list", arguments(""))

    def test_lane_runs_only_when_base_a_test_cpu_does_not(self):
        tests = compute_partitions.collect_tests(
            compute_partitions.discover_files(str(ROOT)), sanity_check=False
        )
        lanes = [
            lane
            for lane in compute_partitions.load_lanes(WORKFLOWS / "pr-test.yml")
            if lane["name"] == LANE
        ]
        self.assertEqual([lane["suites"] for lane in lanes], [["base-a-test-cpu"]])
        partitions = compute_partitions.compute_lane_partitions(
            tests, str(ROOT), lanes, main_package=False
        )
        self.assertEqual(partitions[LANE]["suites"], "base-a-test-cpu")
        self.assertEqual(partitions[LANE]["size"], 1)
        self.assertNotIn(
            LANE,
            compute_partitions.compute_lane_partitions(
                tests, str(ROOT), lanes, main_package=True
            ),
        )

    def test_lane_covers_the_test_that_reads_the_command_files(self):
        self.assertIn(
            "test/registered/unit/cli/test_serve_backends.py",
            rerun_groups.resolve_group("cli"),
        )


class TestCookbookCommandsFlagPlumbing(unittest.TestCase):
    def test_command_files_gate_the_lane_alone(self):
        filters = path_routing.load_filters()
        routes = [
            name
            for name, globs in filters.items()
            if name != "all_paths" and path_routing.matcher(globs)(COMMAND_FILE)
        ]
        self.assertEqual(routes, ["cookbook_commands"])

    def test_cookbook_commands_output_reaches_the_jobs_that_read_it(self):
        detect = _workflow("_pr-test-detect-changes.yml")
        self.assertIn("cookbook_commands", _call_outputs(detect))
        self.assertIn("cookbook_commands", detect["jobs"]["detect"]["outputs"])
        check = _workflow("_pr-test-check-changes.yml")
        self.assertIn("cookbook_commands", _call_outputs(check))
        self.assertIn("cookbook_commands", check["jobs"]["run"]["outputs"])
        pr_test = _workflow("pr-test.yml")["jobs"]
        self.assertIn("outputs.cookbook_commands == 'true'", pr_test["call-gate"]["if"])
        self.assertEqual(pr_test[LANE]["with"]["gate"], "cookbook_commands")
        self.assertIn(LANE, pr_test["pr-test-finish"]["needs"])


if __name__ == "__main__":
    unittest.main()
