"""Shard assignment invariants for the diffusion suites.

Lanes that hardcode ``--total-partitions`` (AMD) must still schedule the whole
suite when standalone files outnumber the shards, and the shards must agree on
who runs what without talking to each other.
"""

import json
import os
import runpy
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.test.partitioning import PartitionItem, assign_partition
from sglang.multimodal_gen.test.runner import diffusion_suite_runner as run_suite
from sglang.multimodal_gen.test.runner.diffusion_suite_runner import (
    PartitionAssignment,
    build_local_partition_assignment,
)
from sglang.multimodal_gen.test.runner.pytest_runner import (
    _server_log_chunks,
    parse_junit_xml_for_case_results,
    parse_junit_xml_for_executed_cases,
)
from sglang.multimodal_gen.test.server.gpu_cases import (
    CUDA_STANDALONE_FILES,
    PARAMETRIZED_CASE_GROUPS,
    STANDALONE_FILES,
    TWO_GPU_CASES,
)
from sglang.multimodal_gen.test.single_test_file.component_accuracy import (
    test_component_accuracy_1_gpu as accuracy_1gpu,
)

_H100_BASELINE_PATH = (
    Path(__file__).resolve().parents[1] / "server/perf_baselines/h100.json"
)
_PLANNER_DIR = Path(__file__).resolve().parents[5] / "scripts/ci/utils/diffusion"


def _items(*est_times: float) -> list[PartitionItem]:
    return [
        PartitionItem(kind="case", item_id=f"case-{idx}", est_time=est_time)
        for idx, est_time in enumerate(est_times)
    ]


def _expected_work(suite: str) -> tuple[list[str], list[str]]:
    case_ids = [
        case.id
        for _, case_group in PARAMETRIZED_CASE_GROUPS[suite]
        for case in case_group
    ]
    return case_ids, list(STANDALONE_FILES.get(suite, []))


@pytest.mark.parametrize("suite", ["1-gpu", "2-gpu"])
def test_ci_plan_preserves_registered_standalone_files(tmp_path, suite):
    """The CUDA CI planner must schedule every standalone file in its registry."""
    repo_root = Path(__file__).resolve().parents[5]
    result = subprocess.run(
        [
            sys.executable,
            str(
                repo_root / "scripts/ci/utils/diffusion/compute_diffusion_partitions.py"
            ),
        ],
        env={**os.environ, "GITHUB_OUTPUT": str(tmp_path / "outputs")},
        check=True,
        capture_output=True,
        text=True,
    )
    output_name = {"1-gpu": "1gpu", "2-gpu": "2gpu"}[suite]
    prefix = f"plan-{output_name}="
    plan = next(
        json.loads(line.removeprefix(prefix))
        for line in result.stdout.splitlines()
        if line.startswith(prefix)
    )
    scheduled = [
        filename
        for partition in plan["partitions"]
        for filename in partition["standalone_files"]
    ]
    assert sorted(scheduled) == sorted(CUDA_STANDALONE_FILES[suite])


def test_assign_partition_covers_every_item_once():
    items = _items(300.0, 120.0, 600.0, 60.0, 180.0)
    assigned = [
        item.item_id for rank in range(3) for item in assign_partition(items, rank, 3)
    ]
    assert sorted(assigned) == sorted(item.item_id for item in items)


def test_assign_partition_is_empty_outside_the_shard_range():
    items = _items(300.0, 120.0)
    assert assign_partition(items, 5, 3) == []
    assert assign_partition(items, -1, 3) == []
    assert assign_partition(items, 0, 0) == []


@pytest.mark.parametrize("suite", sorted(PARAMETRIZED_CASE_GROUPS))
@pytest.mark.parametrize("total_partitions", [1, 2, 3, 4, 8])
def test_suite_is_fully_scheduled_for_any_shard_count(suite, total_partitions):
    expected_case_ids, expected_standalone_files = _expected_work(suite)

    scheduled_case_ids: list[str] = []
    scheduled_standalone_files: list[str] = []
    for partition_id in range(total_partitions):
        assignment = build_local_partition_assignment(
            suite=suite,
            partition_id=partition_id,
            total_partitions=total_partitions,
        )
        scheduled_case_ids.extend(assignment.case_ids)
        scheduled_standalone_files.extend(assignment.standalone_files)

    # More standalone files than shards used to abort the run; they now share
    # shards with the parametrized cases instead.
    assert sorted(scheduled_case_ids) == sorted(expected_case_ids)
    assert sorted(scheduled_standalone_files) == sorted(expected_standalone_files)


@pytest.mark.parametrize("total_partitions", [1, 4, 8])
def test_file_suite_runs_each_file_once(monkeypatch, tmp_path, total_partitions):
    files = [f"test_{i}.py" for i in range(5)]
    for filename in files:
        (tmp_path / filename).touch()
    monkeypatch.setitem(run_suite.FILE_SUITES, "unit", files)
    executed = []

    def run_files(assigned, filter_expr, junit_xml_path, faulthandler_timeout):
        assert assigned
        assert filter_expr == "not ltx2_vae_channels_last"
        assert faulthandler_timeout == 300
        executed.extend(assigned)
        return 1, [], {}

    monkeypatch.setattr(run_suite, "run_pytest", run_files)
    for partition_id in range(total_partitions):
        args = SimpleNamespace(
            suite="unit",
            partition_id=partition_id,
            total_partitions=total_partitions,
            filter="not ltx2_vae_channels_last",
        )
        result = run_suite._run_file_suite(args, tmp_path)
        assert result == (1 if partition_id < len(files) else 0)

    assert sorted(executed) == sorted(str(tmp_path / filename) for filename in files)


@pytest.mark.parametrize("failure", [None, "failed", "missing", "four_gpu"])
def test_b200_servers_share_runner_without_sharing_state(
    monkeypatch, tmp_path, failure
):
    monkeypatch.setenv("SUITE", "base-b-diffusion-test-4-gpu-b200")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("SGLANG_IS_IN_CI", "true")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1,2,0")
    monkeypatch.setattr(run_suite.torch.cuda, "device_count", lambda: 4)
    delays = []
    monkeypatch.setattr(run_suite, "time", SimpleNamespace(sleep=delays.append))
    for key in (
        "SGLANG_TEST_SERVE_ARGS",
        "SGLANG_TEST_SERVER_PORT",
        "SGLANG_GEN_BASELINE",
        "SGLANG_GEN_GT",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(
        run_suite.FOUR_GPU_B200_CASES[0].server_args, "model_path", str(tmp_path)
    )
    calls = {}
    barrier = threading.Barrier(2, timeout=10)
    disabled_ids = {case.id for case in run_suite.ONE_GPU_B200_CASES if case.disabled}

    def record(files, junit_xml_path=None, env=None):
        if env is None:
            assert files == [
                f"{target}/test_server_b200.py::TestDiffusionServerFourGpuB200"
            ]
            assert not calls
            calls["four_gpu"] = True
            return int(failure == "four_gpu"), [], {}
        assert calls["four_gpu"]
        device = env["CUDA_VISIBLE_DEVICES"]
        ids = [node.split("[")[1].rstrip("]") for node in files]
        calls[device] = (ids, env, junit_xml_path)
        barrier.wait()
        results = {
            case_id: "skip" if case_id in disabled_ids else "pass" for case_id in ids
        }
        if failure == "missing" and device == "3":
            results.pop(ids[0])
        return int(failure == "failed" and device == "1"), ids, results

    monkeypatch.setattr(run_suite, "run_pytest", record)
    args = SimpleNamespace(
        suite="1-gpu-b200", partition_id=0, total_partitions=1, filter=None
    )
    target = Path(__file__).resolve().parents[1] / "server"
    assert run_suite._run_file_suite(args, target) == int(failure is not None)
    if failure == "four_gpu":
        assert calls == {"four_gpu": True}
        return
    assert delays == [15]
    a, b = calls["3"], calls["1"]
    assert sorted(a[0] + b[0]) == sorted(
        case.id for case in run_suite.ONE_GPU_B200_CASES
    )
    assert a[0][-1].startswith("minimax_h3_") and b[0][0].startswith("minimax_h3_")
    for key in (
        "SGLANG_TEST_SERVER_PORT",
        "SGLANG_TEST_SERVE_ARGS",
        "SGLANG_PERF_LOG_DIR",
        "PYTEST_ADDOPTS",
    ):
        assert a[1][key] != b[1][key]
    assert a[2] != b[2]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,1,2,0"


@pytest.mark.parametrize("num_gpus", [1, 2])
def test_sharded_component_accuracy_launches_all_ranks(monkeypatch, num_gpus):
    suite = f"{num_gpus}-gpu"
    (rel,) = run_suite.FILE_SUITES[f"component-accuracy-{suite}"]
    target_dir = Path(run_suite.__file__).resolve().parents[1] / "server"
    calls = []

    def fail_component(cmd):
        calls.append(cmd)
        return 1

    monkeypatch.setattr(run_suite.subprocess, "call", fail_component)
    code, executed, results, _ = run_suite._run_standalone_file(suite, rel, target_dir)
    key = f"standalone:{rel}"
    assert (code, executed, results) == (1, [key], {key: "fail"})
    (cmd,) = calls
    launcher = ["torch.distributed.run", "--standalone", "--nproc_per_node=2", "-m"]
    assert cmd == [
        sys.executable,
        "-m",
        *(launcher if num_gpus == 2 else []),
        "pytest",
        "-s",
        "-v",
        str(target_dir / rel),
    ]


def test_component_targets_cover_full_file_once(monkeypatch):
    (filename,) = run_suite.FILE_SUITES["component-accuracy-1-gpu"]
    target_dir = Path(accuracy_1gpu.__file__).parents[2] / "server"
    launched = []

    def record(cmd):
        launched.append(cmd[-1])
        return 0

    monkeypatch.setattr(run_suite.subprocess, "call", record)
    for target in CUDA_STANDALONE_FILES["1-gpu"]:
        if target.partition("::")[0] == filename:
            run_suite._run_standalone_file("1-gpu", target, target_dir)

    expected = [
        f"{target_dir / filename}::{cls}::{method}"
        for cls, obj in vars(accuracy_1gpu).items()
        if cls.startswith("Test")
        for method in dir(obj)
        if method.startswith("test_")
    ]
    assert sorted(launched) == sorted(expected)


def test_two_gpu_qwen_graph_runs_only_parallel_variants(monkeypatch):
    target_dir = Path(__file__).resolve().parents[1] / "server"
    rel = "../unit/test_qwen3_encoder_graph_cuda.py"
    targets = []

    def record(files, **kwargs):
        targets.extend(files)
        return 0, [], {}

    monkeypatch.setattr(run_suite, "run_pytest", record)
    run_suite._run_standalone_file("2-gpu", rel, target_dir)
    assert targets == [
        f"{target_dir / rel}::test_tensor_parallel_encoder_replays_bitwise_like_eager"
    ]


def test_failing_cases_do_not_skip_the_shards_standalone_files(monkeypatch, tmp_path):
    """Standalone files used to own a shard, so cases could not block them."""
    standalone_rel = "../single_test_file/test_disagg_server.py"
    executed_standalone = []

    def fake_run_standalone_file(
        suite, rel, target_dir, extra_filter=None, failure_summary=None
    ):
        executed_standalone.append(rel)
        key = f"standalone:{rel}"
        return 0, [key], {key: "pass"}, {"used_fallback_estimate": False}

    monkeypatch.setattr(
        run_suite, "run_pytest", lambda *a, **k: (1, ["a_case"], {"a_case": "fail"})
    )
    monkeypatch.setattr(run_suite, "_run_standalone_file", fake_run_standalone_file)
    monkeypatch.setattr(
        run_suite, "_get_parametrized_files_for_case_ids", lambda *a, **k: ["a_file.py"]
    )
    monkeypatch.setattr(run_suite, "write_execution_report", lambda **kwargs: "")

    args = SimpleNamespace(
        suite="2-gpu",
        partition_id=0,
        total_partitions=2,
        filter=None,
        continue_on_error=False,
    )
    exit_code = run_suite._run_partition_assignment(
        args,
        tmp_path,
        PartitionAssignment(case_ids=["a_case"], standalone_files=[standalone_rel]),
    )

    assert executed_standalone == [standalone_rel]
    assert exit_code == 1


@pytest.fixture
def log_partition(monkeypatch, tmp_path):
    monkeypatch.delenv("DIFFUSION_RETRY_DIR", raising=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("SGLANG_DIFFUSION_RETRY_DEADLINE", str(time.time() - 1))
    monkeypatch.setattr(run_suite, "get_case_est_time", lambda case: 1)
    monkeypatch.setattr(
        run_suite, "get_standalone_file_est_time", lambda suite, file: (1, False)
    )
    monkeypatch.setattr(
        run_suite,
        "_get_parametrized_files_for_case_ids",
        lambda *args: [str(tmp_path / "test_generation.py")],
    )
    monkeypatch.setattr(
        run_suite, "__file__", str(tmp_path / "runner" / "diffusion_suite_runner.py")
    )

    def run(case_source, standalone_source):
        (tmp_path / "test_generation.py").write_text(textwrap.dedent(case_source))
        (tmp_path / "test_standalone.py").write_text(textwrap.dedent(standalone_source))
        args = SimpleNamespace(
            suite="2-gpu",
            partition_id=0,
            total_partitions=1,
            filter=None,
            continue_on_error=False,
        )
        return run_suite._run_partition_assignment(
            args,
            tmp_path,
            PartitionAssignment(
                case_ids=["case0"], standalone_files=["test_standalone.py"]
            ),
        )

    return run


def test_failure_reasons_follow_successful_standalone_output(log_partition, capfd):
    """A passing standalone run must not bury the earlier case's failure reasons."""
    code = log_partition(
        """
        import pytest
        @pytest.mark.parametrize('case', ['case0'])
        def test_generation(case):
            assert False, ('[performance] Validation failed for memory.\\n'
                           'Actual: 102 MiB\\nExpected: 100 MiB\\nLimit: 101 MiB')
        """,
        """
        def test_standalone():
            print('STANDALONE_FINISHED')
        """,
    )
    output = capfd.readouterr().out
    assert code == 1
    assert output.index("STANDALONE_FINISHED") < output.index(
        "Failed cases and reasons"
    )
    tail = output.split("Failed cases and reasons", 1)[1]
    assert "test_generation[case0]" in tail
    assert "Actual: 102 MiB" in tail
    assert "Expected: 100 MiB" in tail
    assert "Limit: 101 MiB" in tail
    assert output.count("Retry budget exhausted") == 1


@pytest.mark.parametrize("in_container", [False, True])
def test_final_reasons_exclude_recovered_cases(
    log_partition, monkeypatch, capfd, in_container, tmp_path
):
    """Recovered retries must not reappear as failures beside a later failing file."""
    if in_container:
        monkeypatch.delenv("GITHUB_ACTIONS")
        monkeypatch.delenv("RUNNER_TEMP")
        monkeypatch.setenv("DIFFUSION_RETRY_DIR", str(tmp_path))
    monkeypatch.setenv("SGLANG_DIFFUSION_RETRY_DEADLINE", str(time.time() + 600))
    code = log_partition(
        """
        from pathlib import Path
        import pytest
        @pytest.mark.parametrize('case', ['case0'])
        def test_generation(case):
            marker = Path(__file__).with_suffix('.attempt')
            if not marker.exists():
                marker.touch()
                assert False, '[performance] transient failure'
        """,
        """
        def test_standalone():
            assert False, '[performance] standalone failure reason'
        """,
    )
    output = capfd.readouterr().out
    assert code == 1
    assert "Recovered retryable failures on attempt 2" in output
    # one retry recovered the case, leaving two for the standalone file
    assert output.count("Starting pytest attempt") == 2 + 3
    tail = output.split("Failed cases and reasons", 1)[1]
    assert "test_generation" not in tail
    assert "test_standalone" in tail
    assert "standalone failure reason" in tail


def test_server_log_chunks_keep_measurements_together():
    request = [
        b"--- Performance Log: a ---\n",
        b"  e2e=111ms, load=10ms\n",
        b"--- End Performance Log: a ---\n",
    ]
    begin = b"[server-test] BEGIN diffusion testcase: a\n"
    assert list(_server_log_chunks([begin, *request, *request])) == [
        begin,
        b"".join(request),
        b"".join(request),
    ]
    # An interrupted worker still reports the last partial measurement.
    assert list(_server_log_chunks(request[:2])) == [b"".join(request[:2])]


def test_parent_progress_precedes_child_output():
    """Buffered parent progress must appear before the child's direct byte output."""
    runner_path = run_suite.run_pytest.__code__.co_filename
    script = textwrap.dedent(
        f"""
        import importlib.util
        import sys
        spec = importlib.util.spec_from_file_location('pytest_runner', {runner_path!r})
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        print('PARENT_PROGRESS')
        runner._run_pytest_attempt([sys.executable, '-c', "print('CHILD_OUTPUT')"])
        """
    )
    result = subprocess.run(
        [sys.executable, "-E", "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.index("PARENT_PROGRESS") < result.stdout.index("CHILD_OUTPUT")


def test_observed_suite_prefers_thirty_minutes_over_extra_short_shard(monkeypatch):
    """The 154-minute CI suite should use five shards, rather than six at 26m."""
    monkeypatch.syspath_prepend(str(_PLANNER_DIR))
    namespace = runpy.run_path(str(_PLANNER_DIR / "compute_diffusion_partitions.py"))
    assert namespace["compute_partition_count"](9255.4, 1200, 1800, 2400, 10) == 5


@pytest.mark.parametrize("attempt_order", [(2, 10), (10, 2)])
@pytest.mark.parametrize("old_status,new_status", [("error", "pass"), ("pass", "fail")])
def test_coverage_uses_latest_partition_report(
    tmp_path, monkeypatch, attempt_order, old_status, new_status
):
    monkeypatch.syspath_prepend(str(_PLANNER_DIR))
    namespace = runpy.run_path(str(_PLANNER_DIR / "verify_diffusion_coverage.py"))
    partitions = [
        (
            "1-gpu",
            0,
            2,
            attempt,
            {"lora": old_status, "old-only": "pass"}
            if attempt == 2
            else {"lora": new_status},
        )
        for attempt in attempt_order
    ]
    partitions.extend(
        [("1-gpu", 1, 2, 1, {"carried": "pass"}), ("2-gpu", 0, 1, 1, {"tp2": "pass"})]
    )
    for suite, partition, total_partitions, attempt, results in partitions:
        artifact = f"diffusion-report-diffusion-{suite}-h100-{partition}-{attempt}"
        report_dir = tmp_path / artifact / "sglang/multimodal_gen/test"
        report_dir.mkdir(parents=True)
        monkeypatch.setattr(
            run_suite, "__file__", str(report_dir / "runner/diffusion_suite_runner.py")
        )
        run_suite.write_execution_report(
            suite,
            partition,
            total_partitions,
            executed_cases=list(results),
            case_results=results,
        )

    reports = namespace["load_execution_reports"](tmp_path)
    assert len(reports) == 3
    assert namespace["collect_case_results"](reports) == {
        "1-gpu": {"lora": new_status, "carried": "pass"},
        "2-gpu": {"tp2": "pass"},
    }
    executed = namespace["collect_executed_cases"](reports)
    complete, missing = namespace["verify_coverage"](
        {"1-gpu": {"lora", "carried", "old-only"}, "2-gpu": {"tp2"}}, executed
    )
    assert not complete
    assert missing == {"1-gpu": {"old-only"}}


def test_coverage_counts_only_disabled_skips(tmp_path, monkeypatch):
    """Only a case disabled on purpose may be skipped; any other skip fails coverage."""
    junit_xml = tmp_path / "junit.xml"
    junit_xml.write_text(
        textwrap.dedent("""\
        <testsuites><testsuite>
          <testcase name="test_diffusion_generation[ran]"/>
          <testcase name="test_diffusion_generation[disabled]">
            <skipped message="covered elsewhere"/>
          </testcase>
          <testcase name="test_diffusion_generation[runtime]">
            <skipped message="required diffusers pipeline class is not available"/>
          </testcase>
        </testsuite></testsuites>
        """)
    )
    executed = parse_junit_xml_for_executed_cases(str(junit_xml))
    results = parse_junit_xml_for_case_results(str(junit_xml))
    assert results == {"ran": "pass", "disabled": "skip", "runtime": "skip"}

    report_dir = tmp_path / "reports/sglang/multimodal_gen/test"
    report_dir.mkdir(parents=True)
    monkeypatch.setattr(
        run_suite, "__file__", str(report_dir / "runner/diffusion_suite_runner.py")
    )
    run_suite.write_execution_report(
        "1-gpu",
        0,
        1,
        executed_cases=executed,
        case_results=results,
        disabled_cases={"disabled": "covered elsewhere"},
    )

    monkeypatch.syspath_prepend(str(_PLANNER_DIR))
    namespace = runpy.run_path(str(_PLANNER_DIR / "verify_diffusion_coverage.py"))
    reports = namespace["load_execution_reports"](tmp_path / "reports")
    complete, missing = namespace["verify_coverage"](
        {"1-gpu": {"ran", "disabled", "runtime"}},
        namespace["collect_executed_cases"](reports),
    )
    assert not complete
    assert missing == {"1-gpu": {"runtime"}}
    assert namespace["print_results_summary"](
        namespace["collect_case_results"](reports),
        namespace["collect_disabled_cases"](reports),
    ) == (1, 0, 0)


def test_two_gpu_cases_have_h100_full_test_time_estimates():
    """Every 2-gpu case must have an h100 estimated_full_test_time_s.

    NVIDIA LPT sharding falls back to 300s when the field is missing, which
    unbalances the three 2-gpu partitions.
    """
    scenarios = json.loads(_H100_BASELINE_PATH.read_text())["scenarios"]
    missing = [
        case.id
        for case in TWO_GPU_CASES
        if scenarios.get(case.id, {}).get("estimated_full_test_time_s") is None
    ]
    assert missing == []


def test_qwen_quality_variants_use_the_same_generation_request():
    cases = {case.id: case for case in TWO_GPU_CASES}
    lossless = cases["qwen_image_t2i_2_gpus"].sampling_params
    extra_high = cases["qwen_image_t2i_2_gpus_extra_high"].sampling_params

    assert extra_high.prompt == lossless.prompt
    assert extra_high.output_size == lossless.output_size
    assert extra_high.extras == {"quality": "extra-high"}

    scenarios = json.loads(_H100_BASELINE_PATH.read_text())["scenarios"]
    for case_id in ("qwen_image_t2i_2_gpus", "qwen_image_t2i_2_gpus_extra_high"):
        assert cases[case_id].run_perf_check
        assert scenarios[case_id]["expected_e2e_ms"] > 0
