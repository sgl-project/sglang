"""The vlm lanes run the vlm group's files of their suites, and every place that
passes the vlm change flag through, or copies the vlm route, stays in step."""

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


def _workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())


def _call_outputs(workflow):
    # YAML 1.1 reads the `on:` key as True.
    return workflow[True]["workflow_call"]["outputs"]


class TestVlmLane(unittest.TestCase):
    def test_run_step_runs_the_group_files_of_the_lane_suites(self):
        job = _workflow("_pr-test-stage.yml")["jobs"]["run"]
        step = next(s for s in job["steps"] if s.get("name") == "Run test")

        def expression(match):
            text = match.group(0)
            return "0" if "matrix.partition" in text else "1" if ".size" in text else ""

        command = re.sub(r"\$\{\{.*?\}\}", expression, step["run"])
        script = (
            'python3() { if [ "$1" = run_suite.py ]; then printf "%s\\n" "$@"; '
            'else command python3 "$@"; fi; }\n' + command
        )
        suites = "base-b-test-1-gpu-small,extra-a-test-1-gpu-small"
        with tempfile.TemporaryDirectory() as tmp:

            def arguments(test_group):
                env = dict(
                    os.environ, SUITES=suites, TEST_GROUP=test_group, RUNNER_TEMP=tmp
                )
                return subprocess.check_output(
                    ["bash", "-e", "-c", script], cwd=ROOT, env=env, text=True
                ).split()

            args = arguments("vlm")
            self.assertEqual(
                args[:7],
                [
                    "run_suite.py",
                    "--hw",
                    "cuda",
                    "--suite",
                    suites,
                    "--only-file-list",
                    f"{tmp}/test-group-files.txt",
                ],
            )
            self.assertEqual(
                Path(args[6]).read_text().splitlines(),
                rerun_groups.resolve_group("vlm"),
            )
            self.assertNotIn("--only-file-list", arguments(""))

    def test_lanes_drop_the_base_suites_when_the_base_stages_run(self):
        tests = compute_partitions.collect_tests(
            compute_partitions.discover_files(str(ROOT)), sanity_check=False
        )
        lanes = [
            lane
            for lane in compute_partitions.load_lanes(WORKFLOWS / "pr-test.yml")
            if lane["test_group"] == "vlm"
        ]
        self.assertEqual(
            sorted(lane["name"] for lane in lanes),
            ["vlm-test-1-gpu-large", "vlm-test-1-gpu-small", "vlm-test-cpu"],
        )
        for main_package in (False, True):
            partitions = compute_partitions.compute_lane_partitions(
                tests, str(ROOT), lanes, main_package=main_package
            )
            for lane in lanes:
                expected = [
                    s
                    for s in lane["suites"]
                    if not (main_package and s.startswith("base-"))
                ]
                if not expected:
                    self.assertNotIn(lane["name"], partitions)
                else:
                    self.assertEqual(
                        partitions[lane["name"]]["suites"].split(","), expected
                    )
                    if lane["name"] == "vlm-test-cpu":
                        self.assertEqual(partitions[lane["name"]]["size"], 1)


class TestVlmFlagPlumbing(unittest.TestCase):
    def test_vlm_output_reaches_the_jobs_that_read_it(self):
        detect = _workflow("_pr-test-detect-changes.yml")
        self.assertIn("vlm", _call_outputs(detect))
        self.assertIn("vlm", detect["jobs"]["detect"]["outputs"])
        check = _workflow("_pr-test-check-changes.yml")
        self.assertIn("vlm", _call_outputs(check))
        self.assertIn("vlm", check["jobs"]["run"]["outputs"])
        pr_test = _workflow("pr-test.yml")["jobs"]
        self.assertIn("outputs.vlm == 'true'", pr_test["call-gate"]["if"])
        self.assertIn("outputs.vlm == 'true'", pr_test["rust-ext-build"]["if"])
        self.assertIn("vlm-test", pr_test["pr-test-finish"]["needs"])
        self.assertIn("vlm-test-cpu", pr_test["pr-test-finish"]["needs"])
        vlm_cpu = pr_test["vlm-test-cpu"]
        self.assertEqual(vlm_cpu["with"]["gate"], "vlm")
        self.assertEqual(vlm_cpu["with"]["suites"], "base-a-test-cpu")
        self.assertEqual(vlm_cpu["with"]["test_group"], "vlm")
        self.assertNotIn("outputs.vlm != 'true'", pr_test["diffusion-test-cpu"]["if"])
        cpu = _workflow("_pr-test-stage-cpu.yml")["jobs"]["run"]
        self.assertNotIn(".vlm == 'true'", cpu["if"])
        amd = _workflow("pr-test-amd.yml")["jobs"]
        self.assertIn("vlm", amd["check-changes"]["outputs"])
        self.assertIn("vlm-test-1-gpu-small-amd", amd["pr-test-amd-finish"]["needs"])

    def test_non_vlm_ci_and_rust_server_files_do_not_trigger_vlm(self):
        nvidia_vlm = path_routing.matcher(path_routing.load_filters()["vlm"])
        amd_vlm = path_routing.matcher(
            path_routing.load_filters(".github/workflows/pr-test-amd.yml")["vlm"]
        )
        for path in (
            ".github/workflows/pr-test.yml",
            ".github/workflows/_pr-test-stage.yml",
            ".github/workflows/pr-test-amd.yml",
            "scripts/ci/rerun_test_groups.json",
            "test/registered/unit/entrypoints/test_rust_server_extension.py",
        ):
            with self.subTest(path=path):
                self.assertFalse(nvidia_vlm(path))
                self.assertFalse(amd_vlm(path))
        self.assertTrue(nvidia_vlm("scripts/ci/rerun_groups.py"))
        self.assertTrue(amd_vlm("scripts/ci/rerun_groups.py"))

    def test_amd_copies_the_nvidia_route(self):
        nvidia = path_routing.load_filters()
        amd = path_routing.load_filters(".github/workflows/pr-test-amd.yml")
        amd_multimodal = [
            g
            for g in amd["main_package"]
            if g.startswith("python/sglang/srt/multimodal/")
        ]
        self.assertEqual(amd_multimodal, nvidia["text_path_multimodal"])
        missing = [g for g in nvidia["shared_media"] if g not in amd["multimodal_gen"]]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
