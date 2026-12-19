"""JIT kernel matrix keeps benchmark-test-1-gpu-large off PRs while preserving
scheduled/manual runs and nightly benchmark coverage."""

import json
import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _eval_gha_expr(raw: str, *, event_name: str, diffusion_kernel_only: bool):
    """Evaluate the GHA matrix expression subset used in pr-test-jit-kernel.yml."""
    match = re.fullmatch(r"\$\{\{\s*(.+?)\s*\}\}", raw)
    if not match:
        raise AssertionError(
            f"Expected single GHA expression without newlines: {raw!r}"
        )
    expr = match.group(1)

    def gha_format(template: str, *args: object) -> str:
        # Mirror GitHub Actions format(): single-pass replacement of {N} without
        # re-scanning substituted arguments for braces.
        return re.sub(r"\{(\d+)\}", lambda m: str(args[int(m.group(1))]), template)

    def gha_from_json(value: str):
        return json.loads(value)

    py_expr = expr
    py_expr = py_expr.replace("github.event_name", repr(event_name))
    py_expr = py_expr.replace(
        "inputs.diffusion_kernel_only", repr(diffusion_kernel_only)
    )
    py_expr = py_expr.replace("&&", " and ").replace("||", " or ")
    return eval(
        py_expr,
        {"__builtins__": {}},
        {"fromJSON": gha_from_json, "fromJson": gha_from_json, "format": gha_format},
    )


def _expand_matrix(matrix: dict, *, event_name: str, diffusion_kernel_only: bool):
    """Expand a GHA strategy.matrix with suite/shard axes and include rows."""
    suites = matrix["suite"]
    shards = matrix["shard"]
    if isinstance(shards, str):
        shards = _eval_gha_expr(
            shards, event_name=event_name, diffusion_kernel_only=diffusion_kernel_only
        )
    includes = matrix["include"]
    if isinstance(includes, str):
        assert "\n" not in includes, (
            f"Unexpected newline in matrix.include: {includes!r}"
        )
        includes = _eval_gha_expr(
            includes, event_name=event_name, diffusion_kernel_only=diffusion_kernel_only
        )

    rows = [{"suite": s, "shard": sh} for s in suites for sh in shards]
    axis_keys = {"suite", "shard"}
    for entry in includes:
        shared_keys = [k for k in entry if k in axis_keys]
        matched = False
        for row in rows:
            if shared_keys and all(row[k] == entry[k] for k in shared_keys):
                row.update(entry)
                matched = True
        if not matched:
            rows.append(dict(entry))
    return rows


class TestJitKernelMatrix(unittest.TestCase):
    def test_benchmark_1_gpu_large_excluded_on_prs_and_kept_on_non_pr_events(self):
        workflow = yaml.safe_load(
            (WORKFLOWS / "pr-test-jit-kernel.yml").read_text(encoding="utf-8")
        )
        matrix = workflow["jobs"]["jit-kernel-test"]["strategy"]["matrix"]

        pr_rows = _expand_matrix(
            matrix, event_name="pull_request_target", diffusion_kernel_only=False
        )
        self.assertEqual(len(pr_rows), 7)
        self.assertNotIn("benchmark-test-1-gpu-large", [r["suite"] for r in pr_rows])
        small_unit_rows = [r for r in pr_rows if r["suite"] == "unit-test-1-gpu-small"]
        self.assertEqual([r["shard"] for r in small_unit_rows], [0, 1, 2])
        for row in small_unit_rows:
            self.assertEqual(row["runner_config"], "1-gpu-small")
            self.assertEqual(row["suite_args"], "--fork-worker-batch-size 20")

        pr_by_suite = {r["suite"]: r for r in pr_rows}
        self.assertEqual(
            pr_by_suite["unit-test-1-gpu-large"],
            {
                "suite": "unit-test-1-gpu-large",
                "runner_config": "1-gpu-large",
                "suite_args": "--fork-worker-batch-size 20",
            },
        )
        self.assertEqual(
            pr_by_suite["unit-test-4-gpu-b200"],
            {"suite": "unit-test-4-gpu-b200", "runner_config": "4-gpu-b200"},
        )
        self.assertEqual(
            pr_by_suite["benchmark-test-1-gpu-small"],
            {
                "suite": "benchmark-test-1-gpu-small",
                "runner_config": "1-gpu-small",
                "kernel_bench": True,
            },
        )
        self.assertEqual(
            pr_by_suite["benchmark-test-1-gpu-b200"],
            {
                "suite": "benchmark-test-1-gpu-b200",
                "runner_config": "1-gpu-b200",
                "kernel_bench": True,
            },
        )

        diffusion_pr_rows = _expand_matrix(
            matrix, event_name="pull_request_target", diffusion_kernel_only=True
        )
        self.assertEqual(len(diffusion_pr_rows), 5)
        self.assertNotIn(
            "benchmark-test-1-gpu-large", [r["suite"] for r in diffusion_pr_rows]
        )
        self.assertEqual(
            [
                r["shard"]
                for r in diffusion_pr_rows
                if r["suite"] == "unit-test-1-gpu-small"
            ],
            [0],
        )

        for event in ("schedule", "workflow_dispatch"):
            with self.subTest(event=event):
                rows = _expand_matrix(
                    matrix, event_name=event, diffusion_kernel_only=False
                )
                self.assertEqual(len(rows), 8)
                by_suite = {r["suite"]: r for r in rows}
                self.assertIn("benchmark-test-1-gpu-large", by_suite)
                self.assertEqual(
                    by_suite["benchmark-test-1-gpu-large"],
                    {
                        "suite": "benchmark-test-1-gpu-large",
                        "runner_config": "1-gpu-large",
                        "kernel_bench": True,
                    },
                )

    def test_nightly_workflow_still_covers_benchmark_1_gpu_large(self):
        nightly = yaml.safe_load(
            (WORKFLOWS / "kernel-bench-nightly.yml").read_text(encoding="utf-8")
        )
        includes = nightly["jobs"]["bench"]["strategy"]["matrix"]["include"]
        self.assertIn(
            {
                "runner_config": "1-gpu-large",
                "suites": "base-b-kernel-benchmark-test-1-gpu-large",
            },
            includes,
        )


if __name__ == "__main__":
    unittest.main()
