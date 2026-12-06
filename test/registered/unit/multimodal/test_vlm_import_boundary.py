"""The vlm route of _pr-test-detect-changes.yml leaves nothing untested.

A PR touching only VLM-only code (srt/multimodal not matched by
text_path_multimodal, and the VLM test dirs) runs the vlm lanes and the CPU
stage instead of the base stages. So no text-path module may import VLM-only
code, and every per-commit test in those dirs runs in a lane or is listed in
main_package.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import os
import re
import unittest

import yaml

from sglang.test.ci.ci_register import HWBackend, collect_tests
from sglang.test.ci.path_routing import (
    REPO_ROOT,
    expand_braces,
    glob_regex,
    imported_modules,
    load_filters,
    matcher,
    module_paths,
    under,
)
from sglang.test.test_utils import CustomTestCase

MULTIMODAL_DIR = "python/sglang/srt/multimodal/"


def _lane_suites() -> set:
    """Suites the vlm lanes of pr-test.yml and pr-test-amd.yml draw from."""
    workflows = os.path.join(REPO_ROOT, ".github", "workflows")
    with open(os.path.join(workflows, "pr-test.yml"), encoding="utf-8") as f:
        job = yaml.safe_load(f)["jobs"]["vlm-test"]
    suites = set()
    for row in job["strategy"]["matrix"]["include"]:
        suites.update(
            job["with"]["suites"]
            .replace("${{ matrix.runner_config }}", row["runner_config"])
            .split(",")
        )
    with open(os.path.join(workflows, "pr-test-amd.yml"), encoding="utf-8") as f:
        amd_job = yaml.safe_load(f)["jobs"]["vlm-test-1-gpu-small-amd"]
    run = next(
        step["run"] for step in amd_job["steps"] if step.get("name") == "Run test"
    )
    suites.update(re.findall(r"--suite (\S+)", run))
    return suites


def _routed_by_path(test) -> bool:
    """A registration that path filters gate: NVIDIA base and extra stages
    (_pr-test-stage.yml) and AMD base stages. The rest run on schedule or
    behind their own filters."""
    if test.nightly or test.disabled is not None:
        return False
    if test.backend == HWBackend.CUDA:
        return test.effective_suite.startswith(("base-", "extra-"))
    if test.backend == HWBackend.AMD:
        return test.effective_suite.startswith("base-")
    return False


class TestVlmImportBoundary(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.filters = load_filters()
        cls.text_path_globs = cls.filters["text_path_multimodal"]
        is_text_path = matcher(cls.text_path_globs)
        cls.vlm_only = {
            module
            for module, path in module_paths().items()
            if path.startswith(MULTIMODAL_DIR) and not is_text_path(path)
        }

    def test_text_path_does_not_import_vlm_only_modules(self):
        violations = []
        for module, path in sorted(module_paths().items()):
            if (
                module in self.vlm_only
                or under(module, "sglang.multimodal_gen")
                or under(module, "sglang.test")
            ):
                continue
            for dep in sorted(imported_modules(module) & self.vlm_only):
                violations.append(f"{path} imports {dep}")
        self.assertEqual(
            violations,
            [],
            "Text-path code imports VLM-only modules. Add each to text_path_multimodal "
            "in .github/workflows/_pr-test-detect-changes.yml (and the AMD copy in "
            "pr-test-amd.yml), or drop the import.",
        )

    def test_lanes_run_every_vlm_only_test(self):
        is_vlm = matcher(self.filters["vlm"])
        listed = set(self.filters["main_package"])
        test_files = [
            os.path.join(dirpath, name)
            for dirpath, _, names in os.walk(
                os.path.join(REPO_ROOT, "test", "registered")
            )
            for name in names
            if name.startswith("test_") and name.endswith(".py")
        ]
        vlm_only = [
            path
            for path in test_files
            if is_vlm(os.path.relpath(path, REPO_ROOT))
            and os.path.relpath(path, REPO_ROOT) not in listed
        ]
        lane_suites = _lane_suites()
        unrouted = sorted(
            f"{os.path.relpath(t.filename, REPO_ROOT)} ({t.effective_suite})"
            for t in collect_tests(vlm_only, sanity_check=False)
            if _routed_by_path(t) and t.effective_suite not in lane_suites
        )
        self.assertEqual(
            unrouted,
            [],
            "These tests run on no vlm lane, so a PR changing only them would skip "
            "them. List each in main_package of _pr-test-detect-changes.yml, as "
            "test_cuda_vmm_transport.py is.",
        )

    def test_every_text_path_entry_names_a_file(self):
        # A renamed module would leave its entry matching nothing and fall to VLM-only.
        tracked = list(module_paths().values()) + [
            os.path.relpath(os.path.join(dirpath, name), REPO_ROOT)
            for dirpath, _, names in os.walk(os.path.join(REPO_ROOT, MULTIMODAL_DIR))
            for name in names
        ]
        stale = [
            pattern
            for glob in self.text_path_globs
            for pattern in expand_braces(glob)
            if not any(glob_regex(pattern).match(path) for path in tracked)
        ]
        self.assertEqual(stale, [])


if __name__ == "__main__":
    unittest.main()
