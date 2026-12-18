"""Exercise the dependency-free H100 planner and report verifier on the same suite."""

import ast
import json
import os
import runpy
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PLANNER_DIR = _REPO_ROOT / "scripts/ci/utils/diffusion"


@pytest.mark.parametrize(
    "changed, deferred",
    [
        (None, set()),  # scheduled, release or manual full run
        (["runtime/models/dits/base.py"], set()),
        (["runtime/pipelines/wan_pipeline.py", "registry.py"], set()),
        (
            ["runtime/pipelines/wan_pipeline.py", "configs/sample/qwenimage.py"],
            set(),
        ),
        (
            ["runtime/pipelines/wan_pipeline.py"],
            {"qwen_image_edit_ti2i"},
        ),
        (
            ["runtime/models/dits/ltx_2.py"],
            {
                "qwen_image_edit_ti2i",
                "wan2_1_t2v_14b_2gpu",
                "wan2_1_i2v_14b_480P_2gpu",
            },
        ),
    ],
)
def test_h100_plan_and_coverage_match_registered_work(
    tmp_path, monkeypatch, changed, deferred
):
    monkeypatch.syspath_prepend(str(_PLANNER_DIR))
    verifier = runpy.run_path(str(_PLANNER_DIR / "verify_diffusion_coverage.py"))
    env = {**os.environ, "GITHUB_OUTPUT": str(tmp_path / "outputs")}
    env.pop("DIFFUSION_PR_FILES", None)
    if changed is not None:
        files = tmp_path / "files.json"
        files.write_text(
            json.dumps([f"python/sglang/multimodal_gen/{p}" for p in changed])
        )
        env["DIFFUSION_PR_FILES"] = str(files)
    subprocess.run(
        [sys.executable, str(_PLANNER_DIR / "compute_diffusion_partitions.py")],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    outputs = dict(
        line.split("=", 1) for line in (tmp_path / "outputs").read_text().splitlines()
    )
    families = tuple(json.loads(outputs["h100-pr-families"]))
    expected = verifier["get_expected_cases"](_REPO_ROOT, families)
    full = verifier["get_expected_cases"](_REPO_ROOT)
    assert deferred <= set.union(*full.values())
    for suite, key in [("1-gpu", "plan-1gpu"), ("2-gpu", "plan-2gpu")]:
        parts = json.loads(outputs[key])["partitions"]
        scheduled = [case for part in parts for case in part["case_ids"]]
        standalone = [path for part in parts for path in part["standalone_files"]]
        assert expected[suite] == full[suite] - deferred
        assert len(scheduled) == len(set(scheduled))
        assert expected[suite] == set(scheduled) | {
            f"standalone:{p}" for p in standalone
        }


def test_5090_canary_cases_excluded_from_h100_but_known_for_gt_gen(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(_PLANNER_DIR))
    parser = runpy.run_path(str(_PLANNER_DIR / "diffusion_case_parser.py"))
    verifier = runpy.run_path(str(_PLANNER_DIR / "verify_diffusion_coverage.py"))

    case_config = parser["resolve_case_config_path"](
        _REPO_ROOT, _REPO_ROOT / parser["RUN_SUITE_REL_PATH"]
    )
    suites = parser["collect_diffusion_suites"](
        case_config, _REPO_ROOT / parser["BASELINE_REL_PATH"]
    )
    canary_ids = {
        "zimage_image_t2i",
        "flux_2_klein_base_image_t2i",
        "wan2_1_t2v_1.3b",
        "turbo_wan2_1_t2v_1.3b",
    }
    h100_1gpu_ids = {case.case_id for case in suites["1-gpu"].cases}
    canary_suite_ids = {case.case_id for case in suites["1-gpu-5090"].cases}

    assert canary_ids.isdisjoint(h100_1gpu_ids)
    assert canary_ids <= canary_suite_ids
    assert canary_ids.isdisjoint(verifier["get_expected_cases"](_REPO_ROOT)["1-gpu"])

    # Targeted GT-gen dispatch for a 5090 canary must succeed with an empty H100 matrix.
    outputs_path = tmp_path / "gt_outputs"
    env = {**os.environ, "GITHUB_OUTPUT": str(outputs_path)}
    env.pop("DIFFUSION_PR_FILES", None)
    subprocess.run(
        [
            sys.executable,
            str(_PLANNER_DIR / "compute_diffusion_partitions.py"),
            "--parametrized-only",
            "--case-ids",
            "zimage_image_t2i",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    outputs = dict(line.split("=", 1) for line in outputs_path.read_text().splitlines())
    assert json.loads(outputs["matrix-1gpu"]) == {"include": []}


def test_case_parser_handles_list_canaries_kwarg_and_function_shadowing(monkeypatch):
    monkeypatch.syspath_prepend(str(_PLANNER_DIR))
    parser = runpy.run_path(str(_PLANNER_DIR / "diffusion_case_parser.py"))
    source = textwrap.dedent(
        """
        ONE_GPU_CASES = [
            DiffusionTestCase("keep_case"),
            DiffusionTestCase("canary_a"),
            DiffusionTestCase("canary_b"),
        ]
        ONE_GPU_MODELOPT_FP8_CASES = []
        ONE_GPU_5090_CANARY_CASE_IDS = ["canary_a"]
        ONE_GPU_5090_CANARY_CASE_IDS += ["canary_b"]
        ONE_GPU_5090_CASES = _select_5090_canary_cases(
            case_ids=ONE_GPU_5090_CANARY_CASE_IDS
        )

        def _make_extra_5090_case():
            ONE_GPU_5090_CANARY_CASE_IDS = ["shadowed_local"]
            ONE_GPU_CASES = []
            return DiffusionTestCase("extra_5090")

        async def _async_shadow():
            ONE_GPU_5090_CANARY_CASE_IDS = ()

        ONE_GPU_5090_CASES.append(_make_extra_5090_case())
        """
    )
    visitor = parser["DiffusionTestCaseVisitor"]()
    visitor.visit(ast.parse(source))

    assert visitor.case_id_sequences["ONE_GPU_5090_CANARY_CASE_IDS"] == [
        "canary_a",
        "canary_b",
    ]
    assert "ONE_GPU_5090_CANARY_CASE_IDS" not in visitor.cases
    assert visitor.cases["ONE_GPU_CASES"] == ["keep_case", "canary_a", "canary_b"]
    assert visitor.cases["ONE_GPU_MODELOPT_FP8_CASES"] == []
    assert visitor.cases["ONE_GPU_5090_CASES"] == [
        "canary_a",
        "canary_b",
        "extra_5090",
    ]
    assert "extra_5090" in visitor.case_calls


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
