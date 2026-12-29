import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.runtime.observability.perf_logger import RequestPerfRecord
from sglang.multimodal_gen.test.runner.pytest_runner import (
    _estimate_failed_test_time,
    _extract_short_test_summary,
    _is_retryable_failure,
    run_pytest,
)
from sglang.multimodal_gen.test.server import test_server_common as common
from sglang.multimodal_gen.test.server.testcase_configs import (
    DiffusionSamplingParams,
    DiffusionServerArgs,
    DiffusionTestCase,
    ScenarioConfig,
)


@pytest.mark.parametrize("request_override", [None, True, False])
@pytest.mark.parametrize("pin_consistency_quality", [True, False])
def test_cached_consistency_case_preserves_cache_selection(
    request_override, pin_consistency_quality
):
    extras = {} if request_override is None else {"enable_cache_dit": request_override}
    case = DiffusionTestCase(
        "cached_consistency",
        DiffusionServerArgs(
            model_path="test",
            modality="video",
            env_vars={"SGLANG_CACHE_DIT_ENABLED": "true"},
        ),
        DiffusionSamplingParams(prompt="test", extras=extras),
        run_consistency_check=True,
        pin_consistency_quality=pin_consistency_quality,
    )
    if pin_consistency_quality or request_override is False:
        assert case.sampling_params.extras["quality"] == "exact"
    else:
        # An explicit quality tier suppresses the legacy MiniMax cache mode.
        assert "quality" not in case.sampling_params.extras


@pytest.mark.parametrize("pin_consistency_quality", [True, False])
def test_cached_consistency_case_preserves_explicit_quality(pin_consistency_quality):
    case = DiffusionTestCase(
        "explicit_quality",
        DiffusionServerArgs(model_path="test", modality="video", enable_cache_dit=True),
        DiffusionSamplingParams(prompt="test", extras={"quality": "exact"}),
        run_consistency_check=True,
        pin_consistency_quality=pin_consistency_quality,
    )
    assert case.sampling_params.extras["quality"] == "exact"


@pytest.mark.parametrize("generate_baseline", [False, True])
def test_e2e_only_does_not_require_stage_metrics(monkeypatch, generate_baseline):
    monkeypatch.setenv("SGLANG_GEN_BASELINE", str(int(generate_baseline)))
    case = DiffusionTestCase(
        "e2e_only",
        DiffusionServerArgs(model_path="test", modality="image"),
        DiffusionSamplingParams(prompt="test"),
        run_perf_check=False,
    )
    scenario = ScenarioConfig({}, {}, 1000, 0, 0, expected_load_ms=100)
    monkeypatch.setitem(common.BASELINE_CONFIG.scenarios, case.id, scenario)
    monkeypatch.setattr(common, "_PENDING_BASELINE_DUMPS", {})
    server = common.DiffusionServerBase()
    server._perf_results = []
    record = RequestPerfRecord(
        request_id="guard",
        commit_hash="test",
        tag="guard",
        stages=[],
        steps=[],
        total_duration_ms=2000 if generate_baseline else 1000,
    )
    server._validate_and_record(SimpleNamespace(load_time_ms=100), case, record)
    assert len(server._perf_results) == 1
    assert bool(common._PENDING_BASELINE_DUMPS) == generate_baseline


@pytest.mark.parametrize(
    "output",
    [
        "multimodal_gen/test/server/test_server_utils.py: AssertionError",
        "Consistency check failed for example\nTimeoutError",
        "[performance] Validation failed\nConsistency check failed for example",
        "[performance] Validation failed\nAudio consistency check failed for example",
        "[consistency] Frame shape mismatch\n[performance] Validation failed",
    ],
)
def test_validation_failures_are_not_retryable(output):
    assert not _is_retryable_failure(output)


def test_failure_summary_uses_outer_pytest_session():
    output = "\n".join(
        [
            "=== short test summary info ===",
            "FAILED nested/test_retry.py::test_slow - AssertionError: [performance]",
            "=== 1 failed ===",
            "nested failure was expected; outer test PASSED",
            "=== short test summary info ===",
            "FAILED test_parallel.py::test_destroy - AssertionError",
            "=== 1 failed, 10 passed ===",
        ]
    )
    assert _extract_short_test_summary(output) == [
        "FAILED test_parallel.py::test_destroy - AssertionError"
    ]


@pytest.mark.parametrize(
    "output",
    [
        "[performance] Validation failed for 'E2E Latency'",
        "[performance] Validation failed for 'Load Latency (excluding warmup)'",
        "[performance] Validation failed for 'Average Denoise Step'\nTimeoutError",
        "[performance] E2E missing or invalid\nCUDA out of memory",
    ],
)
def test_performance_failures_are_retryable(output):
    assert _is_retryable_failure(output)


@pytest.mark.parametrize(
    "output", ["TimeoutError", "SafetensorError", "CUDA out of memory"]
)
def test_infrastructure_failure_policy_is_unchanged(output):
    assert _is_retryable_failure(output)


@pytest.mark.parametrize("with_deadline", [False, True])
def test_performance_retry_recovers_only_failed_items(
    tmp_path, monkeypatch, with_deadline
):
    monkeypatch.delenv("DIFFUSION_RETRY_DIR", raising=False)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    if with_deadline:
        monkeypatch.setenv("SGLANG_DIFFUSION_RETRY_DEADLINE", str(time.time() + 600))
    else:
        monkeypatch.delenv("SGLANG_DIFFUSION_RETRY_DEADLINE", raising=False)
    test_file = tmp_path / "test_retry.py"
    test_file.write_text(
        "from pathlib import Path\n"
        "def test_slow():\n"
        "    marker = Path(__file__).with_suffix('.attempt')\n"
        "    if not marker.exists():\n"
        "        marker.touch()\n"
        "        assert False, '[performance] Validation failed for E2E Latency'\n"
        "def test_fast():\n"
        "    marker = Path(__file__).with_suffix('.passed')\n"
        "    assert not marker.exists(), 'passing case must not rerun'\n"
        "    marker.touch()\n"
    )
    code, _, _ = run_pytest([str(test_file)])
    assert code == 0
    assert test_file.with_suffix(".attempt").exists()
    assert test_file.with_suffix(".passed").exists()


def test_retry_budget_preserves_failure_and_report(tmp_path, monkeypatch, capfd):
    monkeypatch.delenv("DIFFUSION_RETRY_DIR", raising=False)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("SGLANG_DIFFUSION_RETRY_DEADLINE", str(time.time() - 1))
    test_file = tmp_path / "test_budget.py"
    test_file.write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('case_id', ['slow_case'])\n"
        "def test_slow(case_id):\n"
        "    assert False, '[performance] Validation failed for E2E Latency'\n"
    )
    report = tmp_path / "junit.xml"
    code, executed, results = run_pytest([str(test_file)], junit_xml_path=str(report))
    output = capfd.readouterr().out
    assert code == 1
    assert executed == ["slow_case"]
    assert results == {"slow_case": "fail"}
    assert output.count("Starting pytest attempt") == 1
    assert "Retry budget exhausted" in output
    assert "Pytest Tail Summary" in output


def test_retry_exhaustion_preserves_failure_without_rerunning_passed_items(
    tmp_path, monkeypatch, capfd
):
    monkeypatch.setenv("DIFFUSION_RETRY_DIR", str(tmp_path))
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("SGLANG_DIFFUSION_RETRY_DEADLINE", raising=False)
    test_file = tmp_path / "test_exhaustion.py"
    test_file.write_text(
        "from pathlib import Path\n"
        "import pytest\n"
        "@pytest.mark.parametrize('case_id', ['persistent_failure'])\n"
        "def test_failure(case_id):\n"
        "    with Path(__file__).with_suffix('.failed').open('a') as f:\n"
        "        f.write('attempt\\n')\n"
        "    assert False, '[performance] Validation failed for E2E Latency'\n"
        "def test_passed():\n"
        "    marker = Path(__file__).with_suffix('.passed')\n"
        "    assert not marker.exists(), 'passing case must not rerun'\n"
        "    marker.touch()\n"
    )
    report = tmp_path / "junit.xml"
    code, executed, results = run_pytest([str(test_file)], junit_xml_path=str(report))
    output = capfd.readouterr().out
    assert code == 1
    assert executed == ["persistent_failure"]
    assert results == {"persistent_failure": "fail"}
    assert test_file.with_suffix(".passed").exists()
    assert len(test_file.with_suffix(".failed").read_text().splitlines()) == 4
    assert output.count("Starting pytest attempt") == 4
    assert "Job retry limit reached (3 retries)" in output


def test_retry_estimate_excludes_successful_cases(tmp_path):
    report = tmp_path / "junit.xml"
    report.write_text(
        "<testsuites><testsuite>"
        '<testcase name="passed" time="100" />'
        '<testcase name="failed" time="10"><failure /></testcase>'
        '<testcase name="error" time="20"><error /></testcase>'
        "</testsuite></testsuites>"
    )
    assert _estimate_failed_test_time(str(report), 130) == 30
    assert _estimate_failed_test_time(None, 130) == 130


def test_performance_failure_survives_real_pytest_runner(tmp_path):
    # share imports across failure scenarios while exercising all four real attempts
    problems = [
        "regression",
        "missing_baseline",
        "missing_record",
        "missing_e2e",
        "missing_log",
        "e2e_only_regression",
        "e2e_only_missing_baseline",
        "e2e_only_zero_baseline",
        "e2e_only_nan_baseline",
    ]
    test_file = tmp_path / "test_guard.py"
    test_file.write_text(
        textwrap.dedent(
            """
            import pytest
            from types import SimpleNamespace
            from sglang.multimodal_gen.runtime.observability.perf_logger import RequestPerfRecord
            from sglang.multimodal_gen.test.server import test_server_common as common
            from sglang.multimodal_gen.test.test_utils import wait_for_req_perf_record
            from sglang.multimodal_gen.test.server.testcase_configs import (
                DiffusionSamplingParams, DiffusionServerArgs, DiffusionTestCase, ScenarioConfig,
            )

            @pytest.mark.parametrize("case_id", PROBLEMS)
            def test_guard(case_id, monkeypatch, tmp_path):
                server = common.DiffusionServerBase()
                server._perf_results = []
                case = DiffusionTestCase(
                    case_id,
                    DiffusionServerArgs(model_path="test", modality="image", lora_path="test-lora"),
                    DiffusionSamplingParams(prompt="test"),
                    run_lora_basic_api_check=True, perf_repeat_requests=2,
                    run_consistency_check=False, run_models_api_check=False,
                    run_perf_check=not case_id.startswith("e2e_only_") and case_id not in ("missing_record", "missing_e2e", "missing_log"),
                )
                scenario = ScenarioConfig({}, {}, 1000, 100, 100, expected_load_ms=100)
                if case_id == "e2e_only_zero_baseline":
                    scenario.expected_e2e_ms = 0
                if case_id == "e2e_only_nan_baseline":
                    scenario.expected_e2e_ms = float("nan")
                if case_id in ("missing_baseline", "e2e_only_missing_baseline"):
                    monkeypatch.delitem(common.BASELINE_CONFIG.scenarios, case_id, raising=False)
                else:
                    monkeypatch.setitem(common.BASELINE_CONFIG.scenarios, case_id, scenario)
                monkeypatch.setattr(common.current_platform, "is_cuda", lambda: False)
                monkeypatch.setattr(common.current_platform, "is_hip", lambda: False)
                monkeypatch.setattr(common, "get_generate_fn", lambda **kwargs: None)
                requests = []
                lora_checks = []
                def collect(*args, **kwargs):
                    requests.append(1)
                    if case_id == "missing_record":
                        return None, b""
                    return RequestPerfRecord(
                        request_id="guard", commit_hash="test", tag="guard",
                        stages=[], steps=[100],
                        total_duration_ms=None if case_id == "missing_e2e" else 2000,
                    ), b""
                context = SimpleNamespace(load_time_ms=100)
                if case_id == "missing_log":
                    log_path = tmp_path / "empty-perf.jsonl"
                    log_path.write_text("")
                    context = SimpleNamespace(perf_log_path=log_path, load_time_ms=100)
                    monkeypatch.setattr(server, "_client", lambda ctx: None)
                    def generate(*args):
                        requests.append(1)
                        return "guard", b""
                    monkeypatch.setattr(server, "_run_generation_with_server_watchdog", generate)
                    monkeypatch.setattr(
                        common, "wait_for_req_perf_record",
                        lambda rid, path, timeout: wait_for_req_perf_record(rid, path, timeout=0.01),
                    )
                else:
                    monkeypatch.setattr(server, "run_and_collect", collect)
                monkeypatch.setattr(
                    server, "_test_lora_api_functionality",
                    lambda *args: lora_checks.append(1),
                )
                try:
                    server._test_diffusion_generation_impl(case, context)
                finally:
                    print(
                        f"GUARD_CASE={case_id} GUARD_REQUESTS={len(requests)} "
                        f"LORA_CHECKS={len(lora_checks)} RETAINED_METRICS={len(server._perf_results)}"
                    )

            def test_unrelated_timeout():
                raise TimeoutError("independent infrastructure failure")
            """
        ).replace("PROBLEMS", repr(problems))
    )
    report = tmp_path / "junit.xml"
    env = os.environ.copy()
    env.pop("DIFFUSION_RETRY_DIR", None)
    env.update(
        RUNNER_TEMP=str(tmp_path),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        SGLANG_GEN_BASELINE="0",
        SGLANG_GEN_GT="0",
    )
    command = (
        "from sglang.multimodal_gen.test.runner.pytest_runner import run_pytest; "
        f"result = run_pytest([{str(test_file)!r}], junit_xml_path={str(report)!r}); "
        "print('GUARD_RESULT', result); raise SystemExit(result[0])"
    )
    result = subprocess.run(
        [sys.executable, "-c", command],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "[performance]" in output, output
    assert output.count("Starting pytest attempt") == 4, output
    assert "Job retry limit reached (3 retries)" in output, output
    for problem in problems:
        retained = (
            0 if problem in {"missing_record", "missing_e2e", "missing_log"} else 1
        )
        marker = (
            f"GUARD_CASE={problem} GUARD_REQUESTS=1 "
            f"LORA_CHECKS=0 RETAINED_METRICS={retained}"
        )
        assert output.count(marker) == 4, output
        assert f"'{problem}': 'fail'" in output, output


def test_job_retry_budget_shared_across_container_processes(tmp_path):
    """Separate docker exec processes using DIFFUSION_RETRY_DIR (without
    GITHUB_ACTIONS or RUNNER_TEMP) share three retries across the whole job."""
    retry_dir = tmp_path / "container-tmp"  # intentionally absent to test mkdir
    case_file = tmp_path / "test_group1.py"
    case_file.write_text(
        "from pathlib import Path\n"
        "def test_recovers_on_second_attempt():\n"
        "    marker = Path(__file__).with_suffix('.seen')\n"
        "    if not marker.exists():\n"
        "        marker.touch()\n"
        "        assert False, '[performance] transient cold load'\n"
    )
    standalone_file = tmp_path / "test_group2.py"
    standalone_file.write_text(
        "def test_exhausts_remaining_retries():\n"
        "    assert False, '[performance] persistent regression'\n"
    )
    unit_file = tmp_path / "test_group3.py"
    unit_file.write_text(
        "def test_runs_initial_pass_with_zero_retries_left():\n"
        "    assert False, 'TimeoutError: still gets initial pass'\n"
    )

    # Mirror the AMD docker exec environment: no GITHUB_ACTIONS or RUNNER_TEMP.
    container_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("GITHUB_", "RUNNER_", "SGLANG_DIFFUSION_RETRY", "DIFFUSION_RETRY_")
        )
    }
    container_env.update(
        DIFFUSION_RETRY_DIR=str(retry_dir),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )

    def invoke(target: Path) -> subprocess.CompletedProcess[str]:
        cmd = (
            "from sglang.multimodal_gen.test.runner.pytest_runner import run_pytest; "
            f"code, _, _ = run_pytest([{str(target)!r}]); raise SystemExit(code)"
        )
        return subprocess.run(
            [sys.executable, "-c", cmd],
            cwd=tmp_path,
            env=container_env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    # Process 1 (e.g., server parametrized cases): 1 retry -> 2 left.
    first = invoke(case_file)
    assert first.returncode == 0, first.stdout + first.stderr
    assert first.stdout.count("Starting pytest attempt") == 2, first.stdout
    assert (retry_dir / "diffusion-retries-left").read_text().strip() == "2"

    # Process 2 (e.g., standalone file): initial pass + remaining 2 retries -> 0 left.
    second = invoke(standalone_file)
    assert second.returncode == 1, second.stdout + second.stderr
    assert second.stdout.count("Starting pytest attempt") == 3, second.stdout
    assert "Job retry limit reached (3 retries)" in second.stdout, second.stdout
    assert (retry_dir / "diffusion-retries-left").read_text().strip() == "0"

    # Process 3 (e.g., separate docker exec unit step): initial pass only, 0 retries.
    third = invoke(unit_file)
    assert third.returncode == 1, third.stdout + third.stderr
    assert third.stdout.count("Starting pytest attempt") == 1, third.stdout
    assert "Job retry limit reached (3 retries)" in third.stdout, third.stdout
    assert (retry_dir / "diffusion-retries-left").read_text().strip() == "0"
