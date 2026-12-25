"""The vlm lanes run the vlm group's files of their suites, and every place that
passes the vlm change flag through, or copies the vlm route, stays in step."""

import ast
import importlib.util
import json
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

    def test_vlm_cpu_lane_covers_every_cpu_test_importing_vlm_only_modules(self):
        filters = path_routing.load_filters()
        is_text_path = path_routing.matcher(filters["text_path_multimodal"])
        modules = path_routing.module_paths()
        vlm_only = {
            module
            for module, path in modules.items()
            if path.startswith("python/sglang/srt/multimodal/")
            and not is_text_path(path)
        }

        def resolve_module(name):
            parts = name.split(".")
            while parts:
                candidate = ".".join(parts)
                if candidate in modules:
                    return candidate
                parts.pop()
            return ""

        def vlm_only_deps(filepath):
            tree = ast.parse(
                Path(filepath).read_text(encoding="utf-8"), filename=filepath
            )
            names = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module)
                    names.extend(f"{node.module}.{alias.name}" for alias in node.names)
                elif (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and node.value.startswith("sglang.")
                ):
                    names.append(node.value)
            return sorted({resolve_module(n) for n in names} & vlm_only)

        tests = compute_partitions.collect_tests(
            compute_partitions.discover_files(str(ROOT)), sanity_check=False
        )
        vlm_group = set(rerun_groups.resolve_group("vlm"))
        selected_cpu = set()
        missing = []
        for test in tests:
            if (
                test.backend != compute_partitions.HWBackend.CPU
                or test.nightly
                or test.disabled is not None
                or test.effective_suite != "base-a-test-cpu"
            ):
                continue
            rel = os.path.relpath(test.filename, ROOT)
            if rel in vlm_group:
                selected_cpu.add(rel)
                continue
            deps = vlm_only_deps(test.filename)
            if deps:
                missing.append(f"{rel} -> {deps}")

        self.assertEqual(
            missing,
            [],
            "base-a-test-cpu tests importing VLM-only modules must belong to the "
            "vlm rerun group so vlm-test-cpu runs them on VLM-only PRs.",
        )
        for required in (
            "test/registered/unit/models/test_moss_vl_processor.py",
            "test/registered/unit/models/test_llava.py",
            "test/registered/unit/models/test_llava_processor_pool.py",
        ):
            self.assertIn(required, selected_cpu)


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
        self.assertIn("fromJson(inputs.partitions)['vlm-test-cpu'] == null", cpu["if"])
        amd = _workflow("pr-test-amd.yml")["jobs"]
        self.assertIn("vlm", amd["check-changes"]["outputs"])
        self.assertIn("vlm-test-1-gpu-small-amd", amd["pr-test-amd-finish"]["needs"])

    def test_base_cpu_falls_back_when_vlm_lane_partition_is_missing(self):
        expr = _workflow("_pr-test-stage-cpu.yml")["jobs"]["run"]["if"]

        class _AttrDict(dict):
            def __getattr__(self, key):
                return self.get(key)

            def __getitem__(self, key):
                return self.get(key)

        def eval_cpu_if(gate, self_name, check_changes, partitions):
            py_expr = (
                expr.replace("&&", " and ")
                .replace("||", " or ")
                .replace("null", "None")
            )
            inputs = _AttrDict(
                gate=gate,
                self_name=self_name,
                check_changes=json.dumps(check_changes),
                partitions=json.dumps(partitions),
            )
            return bool(
                eval(
                    " ".join(py_expr.split()),
                    {"__builtins__": {}},
                    {
                        "inputs": inputs,
                        "fromJson": lambda s: _AttrDict(json.loads(s)),
                    },
                )
            )

        vlm_only_flags = {
            "main_package": "false",
            "processor": "false",
            "server_args_docs": "false",
            "vlm": "true",
        }
        with_lane = {
            "base-a-test-cpu": {"size": 12},
            "vlm-test-cpu": {"size": 1},
        }
        pre_lane = {"base-a-test-cpu": {"size": 12}}

        # Post-lane VLM-only PR: vlm-test-cpu runs, base-a-test-cpu skips.
        self.assertFalse(eval_cpu_if("", "base-a-test-cpu", vlm_only_flags, with_lane))
        self.assertTrue(eval_cpu_if("vlm", "vlm-test-cpu", vlm_only_flags, with_lane))

        # Pre-lane VLM-only PR branch (no vlm-test-cpu partition): base-a-test-cpu falls back.
        self.assertTrue(eval_cpu_if("", "base-a-test-cpu", vlm_only_flags, pre_lane))
        self.assertFalse(eval_cpu_if("vlm", "vlm-test-cpu", vlm_only_flags, pre_lane))

        # main_package PR: base-a-test-cpu runs, vlm-test-cpu has no partition and skips.
        main_flags = {**vlm_only_flags, "main_package": "true"}
        self.assertTrue(eval_cpu_if("", "base-a-test-cpu", main_flags, pre_lane))
        self.assertFalse(eval_cpu_if("vlm", "vlm-test-cpu", main_flags, pre_lane))

        # Non-VLM, non-main PR: neither runs.
        diffusion_flags = {**vlm_only_flags, "vlm": "false", "multimodal_gen": "true"}
        self.assertFalse(eval_cpu_if("", "base-a-test-cpu", diffusion_flags, with_lane))
        self.assertFalse(eval_cpu_if("vlm", "vlm-test-cpu", diffusion_flags, with_lane))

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
