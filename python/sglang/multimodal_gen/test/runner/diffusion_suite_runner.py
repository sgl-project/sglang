"""Internal diffusion-suite adapter used by ``test/run_suite.py`` bridges.

For diffusion 1-gpu/2-gpu suites, cases are partitioned by estimated runtime
using LPT so each CI shard has a similar total runtime.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import tabulate
import torch

from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.test.partitioning import PartitionItem, assign_partition
from sglang.multimodal_gen.test.runner.pytest_runner import (
    partition_items_by_index,
    run_pytest,
)
from sglang.multimodal_gen.test.server.testcase_configs import (
    BASELINE_CONFIG,
    DiffusionTestCase,
)
from sglang.multimodal_gen.test.test_utils import is_in_ci

# TODO: remove duplicated code
if current_platform.is_npu():
    from sglang.multimodal_gen.test.server.ascend.testcase_configs_npu import (
        _UPDATE_WEIGHTS_FROM_DISK_TEST_FILE,
        COMPONENT_ACCURACY_SUITES,
        DEFAULT_EST_TIME_SECONDS,
        DEFAULT_STANDALONE_EST_TIME_SECONDS,
        FILE_SUITES,
        PARAMETRIZED_CASE_GROUPS,
        STANDALONE_FILE_EST_TIMES,
        STANDALONE_FILES,
        STARTUP_OVERHEAD_SECONDS,
        SUITES,
    )
else:
    from sglang.multimodal_gen.test.server.gpu_cases import (  # noqa: F401 It is used by ci scripts
        _UPDATE_WEIGHTS_FROM_DISK_TEST_FILE,
        _UPDATE_WEIGHTS_MODEL_PAIR_ENV,
        _UPDATE_WEIGHTS_MODEL_PAIR_IDS,
        COMPONENT_ACCURACY_FILE_NUM_GPUS,
        COMPONENT_ACCURACY_SUITES,
        DEFAULT_EST_TIME_SECONDS,
        DEFAULT_STANDALONE_EST_TIME_SECONDS,
        FILE_SUITES,
        FOUR_GPU_B200_CASES,
        ONE_GPU_B200_CASES,
        ONE_GPU_CASES,
        PARAMETRIZED_CASE_GROUPS,
        STANDALONE_FILE_EST_TIMES,
        STANDALONE_FILES,
        STARTUP_OVERHEAD_SECONDS,
        STRICT_SUITES,
        SUITES,
        TWO_GPU_CASES,
        TWO_GPU_UNIT_NODES,
    )


logger = init_logger(__name__)


@dataclass(frozen=True)
class PartitionAssignment:
    case_ids: list[str]
    standalone_files: list[str]
    estimated_time: float | None = None
    missing_standalone_estimates: list[str] | None = None


def get_case_est_time(case_id: str) -> float:
    scenario = BASELINE_CONFIG.scenarios.get(case_id)
    if scenario is None:
        return DEFAULT_EST_TIME_SECONDS
    if scenario.estimated_full_test_time_s is not None:
        return scenario.estimated_full_test_time_s
    return scenario.expected_e2e_ms / 1000.0 + STARTUP_OVERHEAD_SECONDS


def get_standalone_file_est_time(
    suite: str, standalone_file: str
) -> tuple[float, bool]:
    suite_est_times = STANDALONE_FILE_EST_TIMES.get(suite, {})
    if standalone_file not in suite_est_times:
        return DEFAULT_STANDALONE_EST_TIME_SECONDS, True
    return suite_est_times[standalone_file], False


def get_suite_files_rel(suite: str, parametrized_only: bool = False) -> list[str]:
    if parametrized_only and suite in PARAMETRIZED_CASE_GROUPS:
        return [filename for filename, _ in PARAMETRIZED_CASE_GROUPS[suite]]
    return SUITES[suite]


def _normalize_standalone_key(standalone_file: str) -> str:
    return f"standalone:{standalone_file}"


def parse_partition_plan(
    suite: str,
    partition_id: int,
    total_partitions: int,
    plan_json: str,
) -> PartitionAssignment:
    plan = json.loads(plan_json)
    if plan.get("suite") != suite:
        raise ValueError(
            f"Partition plan suite mismatch: expected {suite!r}, "
            f"got {plan.get('suite')!r}"
        )

    partition_count = plan.get("partition_count")
    if partition_count != total_partitions:
        raise ValueError(
            f"Partition count mismatch for suite {suite!r}: "
            f"plan={partition_count}, matrix={total_partitions}"
        )

    partitions = plan.get("partitions", [])
    selected_partition = None
    for partition in partitions:
        if partition.get("part") == partition_id:
            selected_partition = partition
            break

    if selected_partition is None:
        raise ValueError(
            f"Partition {partition_id} not found in plan for suite {suite!r}"
        )

    return PartitionAssignment(
        case_ids=list(selected_partition.get("case_ids", [])),
        standalone_files=list(selected_partition.get("standalone_files", [])),
        estimated_time=selected_partition.get("estimated_time"),
        missing_standalone_estimates=list(
            selected_partition.get("missing_standalone_estimates", [])
        ),
    )


def build_local_partition_assignment(
    suite: str,
    partition_id: int,
    total_partitions: int,
) -> PartitionAssignment:
    """Assign this shard's work when CI did not precompute a partition plan.

    Lanes with a hardcoded ``--total-partitions`` (the AMD ones) cannot give
    every standalone file a shard of its own, so standalone files are LPT
    balanced together with the parametrized cases instead.
    """
    items = [
        PartitionItem(kind="case", item_id=case.id, est_time=get_case_est_time(case.id))
        for case in _get_dynamic_suite_cases(suite)
    ]
    for standalone_file in STANDALONE_FILES.get(suite, []):
        items.append(
            PartitionItem(
                kind="standalone",
                item_id=standalone_file,
                est_time=get_standalone_file_est_time(suite, standalone_file)[0],
            )
        )

    my_items = assign_partition(items, partition_id, total_partitions)
    return PartitionAssignment(
        case_ids=[item.item_id for item in my_items if item.kind == "case"],
        standalone_files=[
            item.item_id for item in my_items if item.kind == "standalone"
        ],
    )


def _merge_execution_results(
    executed_cases: list[str],
    case_results: dict[str, str],
    new_executed_cases: list[str],
    new_case_results: dict[str, str],
) -> None:
    executed_cases.extend(
        case_id for case_id in new_executed_cases if case_id not in executed_cases
    )
    case_results.update(new_case_results)


def _format_standalone_estimate_snippet(
    suite: str, standalone_file: str, measured_full_test_time_s: float
) -> str:
    return (
        f'"{suite}": {{\n    "{standalone_file}": {measured_full_test_time_s:.1f},\n}}'
    )


def _print_missing_standalone_estimate_message(
    suite: str,
    standalone_file: str,
    measured_full_test_time_s: float,
) -> None:
    snippet = _format_standalone_estimate_snippet(
        suite, standalone_file, measured_full_test_time_s
    )
    logger.error(
        f"\n{'=' * 60}\n"
        f'Add standalone estimate for suite "{suite}" and file "{standalone_file}":\n\n'
        "File: python/sglang/multimodal_gen/test/server/gpu_cases.py\n\n"
        f"Current partition used fallback estimate: "
        f"{DEFAULT_STANDALONE_EST_TIME_SECONDS:.1f}s\n\n"
        f"{snippet}\n"
        f"{'=' * 60}\n"
    )


def _run_standalone_file(
    suite: str,
    standalone_rel: str,
    target_dir: Path,
    extra_filter: str | None = None,
    failure_summary: list[str] | None = None,
) -> tuple[int, list[str], dict[str, str], dict]:
    if standalone_rel == _UPDATE_WEIGHTS_FROM_DISK_TEST_FILE:
        _maybe_pin_update_weights_model_pair([standalone_rel])

    est_time, used_fallback_estimate = get_standalone_file_est_time(
        suite, standalone_rel
    )
    standalone_file = _resolve_suite_files(target_dir, [standalone_rel], strict=True)[0]
    junit_xml_path = str(
        target_dir / f"junit_results_{suite}_{Path(standalone_rel).stem}.xml"
    )
    start_time = time.perf_counter()
    if standalone_rel.partition("::")[0] in FILE_SUITES.get("component-accuracy", ()):
        # The distributed reference comparisons must run on both ranks.
        exit_code = run_component_accuracy_files(
            [standalone_file], filter_expr=extra_filter
        )
    else:
        nodes = TWO_GPU_UNIT_NODES.get(standalone_rel) if suite == "2-gpu" else None
        targets = (
            [f"{standalone_file}::{node}" for node in nodes]
            if nodes
            else [standalone_file]
        )
        exit_code, _, _ = run_pytest(
            targets,
            filter_expr=extra_filter,
            junit_xml_path=junit_xml_path,
            failure_summary=failure_summary,
        )
    measured_full_test_time_s = round(time.perf_counter() - start_time, 1)
    standalone_key = _normalize_standalone_key(standalone_rel)
    measurement = {
        "suite": suite,
        "standalone_file": standalone_rel,
        "measured_full_test_time_s": measured_full_test_time_s,
        "used_fallback_estimate": used_fallback_estimate,
        "fallback_estimate_s": DEFAULT_STANDALONE_EST_TIME_SECONDS,
        "had_configured_estimate": not used_fallback_estimate,
        "configured_or_fallback_estimate_s": est_time,
    }
    if used_fallback_estimate:
        _print_missing_standalone_estimate_message(
            suite, standalone_rel, measured_full_test_time_s
        )
    return (
        exit_code,
        [standalone_key],
        {standalone_key: "pass" if exit_code == 0 else "fail"},
        measurement,
    )


def parse_args():
    suite_choices = sorted(set(FILE_SUITES) | set(PARAMETRIZED_CASE_GROUPS))
    parser = argparse.ArgumentParser(description="Run multimodal_gen test suite")
    parser.add_argument(
        "--suite",
        type=str,
        required=True,
        choices=suite_choices,
        help="The test suite to run.",
    )
    parser.add_argument(
        "--partition-id",
        type=int,
        default=0,
        help="Index of the current partition (for parallel execution)",
    )
    parser.add_argument(
        "--total-partitions",
        type=int,
        default=1,
        help="Total number of partitions",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default="server",
        help="Base directory for tests relative to this script's parent",
    )
    parser.add_argument(
        "-k",
        "--filter",
        type=str,
        default=None,
        help="Pytest filter expression (passed to pytest -k)",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        default=False,
        help="Continue running remaining tests even if one fails.",
    )
    parser.add_argument(
        "--partition-plan-json",
        type=str,
        default=None,
        help="Full partition plan JSON for the current suite.",
    )
    return parser.parse_args()


def write_execution_report(
    suite: str,
    partition_id: int,
    total_partitions: int,
    executed_cases: list[str],
    is_standalone: bool = False,
    standalone_file: str | None = None,
    case_results: dict[str, str] | None = None,
    missing_standalone_estimates: list[str] | None = None,
    standalone_measurements: list[dict] | None = None,
    disabled_cases: dict[str, str] | None = None,
) -> str:
    report = {
        "suite": suite,
        "partition_id": partition_id,
        "total_partitions": total_partitions,
        "is_standalone": is_standalone,
        "standalone_file": standalone_file,
        "executed_cases": executed_cases,
        "case_results": case_results or {},
        "missing_standalone_estimates": missing_standalone_estimates or [],
        "standalone_measurements": standalone_measurements or [],
        "disabled_cases": disabled_cases or {},
    }

    report_filename = f"execution_report_{suite}_{partition_id}.json"
    report_path = Path(__file__).resolve().parents[1] / report_filename
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Execution report written to: %s", report_path)
    return str(report_path)


def run_component_accuracy_files(files, filter_expr=None, continue_on_error=False):
    exit_code = 0
    for file_path in files:
        file_name = Path(file_path).name.partition("::")[0]
        num_gpus = COMPONENT_ACCURACY_FILE_NUM_GPUS.get(file_name, 1)
        if num_gpus > 1:
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={num_gpus}",
                "-m",
                "pytest",
                "-s",
                "-v",
            ]
        else:
            cmd = [sys.executable, "-m", "pytest", "-s", "-v"]

        if filter_expr:
            cmd.extend(["-k", filter_expr])
        cmd.append(file_path)

        print(f"Running command: {' '.join(cmd)}")
        file_exit_code = subprocess.call(cmd)
        if file_exit_code == 5 and filter_expr:
            print(
                "No tests collected (exit code 5). This is expected when filters "
                "deselect all tests in a file. Treating as success."
            )
            file_exit_code = 0
        if file_exit_code != 0 and exit_code == 0:
            exit_code = file_exit_code
        if file_exit_code != 0 and not continue_on_error:
            return file_exit_code
    return exit_code


def _is_in_ci() -> bool:
    return os.environ.get("SGLANG_IS_IN_CI", "").lower() in ("1", "true", "yes", "on")


def _maybe_pin_update_weights_model_pair(suite_files_rel: list[str]) -> None:
    if not _is_in_ci():
        return
    if _UPDATE_WEIGHTS_FROM_DISK_TEST_FILE not in suite_files_rel:
        return
    if os.environ.get(_UPDATE_WEIGHTS_MODEL_PAIR_ENV):
        print(
            f"Using preset {_UPDATE_WEIGHTS_MODEL_PAIR_ENV}="
            f"{os.environ[_UPDATE_WEIGHTS_MODEL_PAIR_ENV]}"
        )
        return

    selected_pair = random.choice(_UPDATE_WEIGHTS_MODEL_PAIR_IDS)
    os.environ[_UPDATE_WEIGHTS_MODEL_PAIR_ENV] = selected_pair
    print(f"Selected {_UPDATE_WEIGHTS_MODEL_PAIR_ENV}={selected_pair} for this CI run")


def _resolve_suite_files(
    target_dir: Path, suite_files_rel: list[str], strict: bool
) -> list[str]:
    suite_files_abs = []
    for f_rel in suite_files_rel:
        # Check the file on disk but pass the complete pytest node ID to the runner.
        if not (target_dir / f_rel.partition("::")[0]).exists():
            msg = f"Test file {f_rel} not found in {target_dir}."
            if strict:
                print(f"Error: {msg}")
                sys.exit(1)
            print(f"Warning: {msg} Skipping.")
            continue
        suite_files_abs.append(str(target_dir / f_rel))
    return suite_files_abs


def _run_b200_servers(test_file: str) -> int:
    """Run two independent pytest sessions inside the existing four-GPU job."""
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    skip_disabled = is_in_ci() and not get_bool_env_var("SGLANG_GEN_GT")
    expected_results = {
        case.id: "skip" if skip_disabled and case.disabled else "pass"
        for case in ONE_GPU_B200_CASES
    }
    case_ids = list(expected_results)
    if len(case_ids) < 2 or any(
        case.server_args.num_gpus != 1 for case in ONE_GPU_B200_CASES
    ):
        return run_pytest([test_file])[0]

    # The four-rank cases need the whole runner before the single-GPU split.
    if any(Path(c.server_args.model_path).exists() for c in FOUR_GPU_B200_CASES):
        code, _, _ = run_pytest([f"{test_file}::TestDiffusionServerFourGpuB200"])
        if code:
            return code
    else:
        print("Skipping four-GPU B200 cases: no checkpoint mounted", flush=True)

    # reverse one lane so the two H3 cases at the tail load at opposite ends
    groups = (case_ids[1::2], list(reversed(case_ids[::2])))

    def run_group(index: int) -> int:
        device = devices[index].strip()
        port = 11000 + 2000 * index
        group = groups[index]
        # stagger the first pair of model loads outside the measured startup
        if index:
            time.sleep(15)
        print(f"B200 GPU {device} on port {port}: {group}", flush=True)
        with TemporaryDirectory(prefix="diffusion-b200-") as directory:
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=device,
                SGLANG_TEST_SERVER_PORT=str(port),
                SGLANG_TEST_SERVE_ARGS=f"--scheduler-port {port + 2} --master-port {port + 3}",
                SGLANG_PERF_LOG_DIR=directory,
                PYTEST_ADDOPTS=f"{os.getenv('PYTEST_ADDOPTS', '')} -o cache_dir={directory}/pytest",
            )
            nodes = [
                f"{test_file}::TestDiffusionServerOneGpuB200::test_diffusion_generation[{case_id}]"
                for case_id in group
            ]
            code, _, results = run_pytest(
                nodes, junit_xml_path=f"{directory}/junit.xml", env=env
            )
            if code:
                return code
            unexpected = {}
            for case_id in group:
                expected = expected_results[case_id]
                actual = results.get(case_id)
                if actual != expected:
                    unexpected[case_id] = (expected, actual)
            if unexpected:
                print(
                    f"B200 GPU {device} unexpected results (expected, got): {unexpected}"
                )
                return 1
            return 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(run_group, range(2))
    return first or second


def _run_file_suite(args, target_dir: Path) -> int:
    suite_files_rel = FILE_SUITES[args.suite]
    _maybe_pin_update_weights_model_pair(suite_files_rel)
    suite_files_abs = _resolve_suite_files(
        target_dir, suite_files_rel, args.suite in STRICT_SUITES
    )

    if not suite_files_abs:
        print(f"No valid test files found for suite '{args.suite}'.")
        return 1 if args.suite in STRICT_SUITES else 0

    my_files = partition_items_by_index(
        suite_files_abs, args.partition_id, args.total_partitions
    )
    print(
        f"Suite: {args.suite} | Partition: {args.partition_id}/{args.total_partitions} "
        f"| Files: {len(my_files)}/{len(suite_files_abs)}",
        flush=True,
    )
    if not my_files:
        return 0

    # only the full server suite follows the exclusive multi-GPU pre-tests
    if (
        args.suite == "1-gpu-b200"
        and os.environ.get("SUITE") == "base-b-diffusion-test-4-gpu-b200"
        and suite_files_rel == ["test_server_b200.py"]
        and args.total_partitions == 1
        and not args.filter
        and os.environ.get("GITHUB_ACTIONS") == "true"
        and os.environ.get("RUNNER_TEMP")
        and not os.environ.get("SGLANG_TEST_SERVE_ARGS")
        and not os.environ.get("SGLANG_TEST_SERVER_PORT")
        and os.environ.get("SGLANG_GEN_BASELINE") != "1"
        and os.environ.get("SGLANG_GEN_GT") != "1"
        and torch.cuda.device_count() >= 2
    ):
        return _run_b200_servers(my_files[0])

    exit_code, _, _ = run_pytest(
        my_files,
        filter_expr=args.filter,
        junit_xml_path=None,
        # unit tests take at most ~3 min; a hang otherwise dies silently at the step limit
        faulthandler_timeout=300 if args.suite == "unit" else None,
    )
    return exit_code


def _get_dynamic_suite_cases(suite: str) -> list[DiffusionTestCase]:
    cases = []
    for _, case_group in PARAMETRIZED_CASE_GROUPS[suite]:
        cases.extend(case_group)
    return cases


def _get_parametrized_files_for_case_ids(
    suite: str, case_ids: set[str], target_dir: Path
) -> list[str]:
    files = []
    for filename, case_group in PARAMETRIZED_CASE_GROUPS[suite]:
        if any(case.id in case_ids for case in case_group):
            file_path = target_dir / filename
            if file_path.exists():
                files.append(str(file_path))
            else:
                logger.warning("Test file %s not found in %s", filename, target_dir)
    return files


def _run_dynamic_suite(args, target_dir: Path) -> int:
    if args.partition_plan_json:
        assignment = parse_partition_plan(
            suite=args.suite,
            partition_id=args.partition_id,
            total_partitions=args.total_partitions,
            plan_json=args.partition_plan_json,
        )
    else:
        assignment = build_local_partition_assignment(
            suite=args.suite,
            partition_id=args.partition_id,
            total_partitions=args.total_partitions,
        )
    return _run_partition_assignment(args, target_dir, assignment)


def _run_partition_assignment(
    args, target_dir: Path, assignment: PartitionAssignment
) -> int:
    rows = [[args.suite, f"{args.partition_id + 1}/{args.total_partitions}"]]
    print(tabulate.tabulate(rows, headers=["Suite", "Partition"], tablefmt="psql"))

    total_est_time = 0.0
    executed_cases: list[str] = []
    case_results: dict[str, str] = {}
    missing_standalone_estimates: list[str] = []
    standalone_measurements: list[dict] = []
    disabled_cases: dict[str, str] = {}
    overall_exit_code = 0
    failure_summary: list[str] = []

    if assignment.case_ids:
        case_id_set = set(assignment.case_ids)
        disabled_cases = {
            case.id: case.disabled
            for case in _get_dynamic_suite_cases(args.suite)
            if case.disabled and case.id in case_id_set
        }
        total_est_time += sum(
            get_case_est_time(case_id) for case_id in assignment.case_ids
        )
        suite_files = _get_parametrized_files_for_case_ids(
            args.suite, case_id_set, target_dir
        )
        if not suite_files:
            print(f"No valid parametrized test files found for suite '{args.suite}'.")
            return 0

        partition_filter = " or ".join(
            f"[{case_id}]" for case_id in assignment.case_ids
        )
        filter_expr = (
            f"({partition_filter}) and ({args.filter})"
            if args.filter
            else partition_filter
        )

        print(
            f"Running {len(assignment.case_ids)} parametrized cases with estimated total "
            f"{sum(get_case_est_time(case_id) for case_id in assignment.case_ids):.1f}s:"
        )
        for case_id in assignment.case_ids:
            print(f"  - case: {case_id} ({get_case_est_time(case_id):.1f}s)")
        print(f"Test files: {[Path(f).name for f in suite_files]}")
        print(f"Filter expression: {filter_expr}")

        junit_xml_path = str(
            target_dir / f"junit_results_{args.suite}_{args.partition_id}.xml"
        )
        exit_code, new_executed_cases, new_case_results = run_pytest(
            suite_files,
            filter_expr=filter_expr,
            junit_xml_path=junit_xml_path,
            failure_summary=failure_summary,
        )
        _merge_execution_results(
            executed_cases, case_results, new_executed_cases, new_case_results
        )
        # A failing case must not swallow this shard's standalone files: they
        # are separate pytest runs, and they only share a shard because the
        # shard count is fixed. --continue-on-error still decides whether a
        # failing standalone file stops the ones queued behind it.
        if exit_code != 0 and overall_exit_code == 0:
            overall_exit_code = exit_code

    if assignment.standalone_files:
        standalone_estimate = sum(
            get_standalone_file_est_time(args.suite, standalone_file)[0]
            for standalone_file in assignment.standalone_files
        )
        total_est_time += standalone_estimate
        print(
            f"Running {len(assignment.standalone_files)} standalone file(s) with estimated total "
            f"{standalone_estimate:.1f}s:"
        )
        for standalone_file in assignment.standalone_files:
            est_time, used_fallback_estimate = get_standalone_file_est_time(
                args.suite, standalone_file
            )
            fallback_suffix = (
                f", fallback estimate {DEFAULT_STANDALONE_EST_TIME_SECONDS:.1f}s"
                if used_fallback_estimate
                else ""
            )
            print(
                f"  - standalone: {standalone_file} ({est_time:.1f}s{fallback_suffix})"
            )

        for standalone_file in assignment.standalone_files:
            exit_code, new_executed_cases, new_case_results, measurement = (
                _run_standalone_file(
                    args.suite,
                    standalone_file,
                    target_dir,
                    extra_filter=args.filter,
                    failure_summary=failure_summary,
                )
            )
            if measurement["used_fallback_estimate"]:
                missing_standalone_estimates.append(standalone_file)
            standalone_measurements.append(measurement)
            _merge_execution_results(
                executed_cases,
                case_results,
                new_executed_cases,
                new_case_results,
            )
            if exit_code != 0 and overall_exit_code == 0:
                overall_exit_code = exit_code
            if exit_code != 0 and not args.continue_on_error:
                break

    if not assignment.case_ids and not assignment.standalone_files:
        print(f"No work assigned to partition {args.partition_id}. Exiting success.")

    print(f"Partition estimated total time: {total_est_time:.1f}s")
    write_execution_report(
        suite=args.suite,
        partition_id=args.partition_id,
        total_partitions=args.total_partitions,
        executed_cases=executed_cases,
        is_standalone=False,
        standalone_file=None,
        case_results=case_results,
        missing_standalone_estimates=missing_standalone_estimates,
        standalone_measurements=standalone_measurements,
        disabled_cases=disabled_cases,
    )
    if failure_summary:
        print("\n" + "=" * 24 + " Failed cases and reasons " + "=" * 24, flush=True)
        print("\n".join(failure_summary), flush=True)
        print("=" * 74, flush=True)
    return overall_exit_code


def main():
    args = parse_args()
    test_root_dir = Path(__file__).resolve().parents[1]
    target_dir = test_root_dir / args.base_dir

    if not target_dir.exists():
        print(f"Error: Target directory {target_dir} does not exist.")
        sys.exit(1)

    if args.suite in COMPONENT_ACCURACY_SUITES:
        suite_files_rel = FILE_SUITES[args.suite]
        suite_files_abs = _resolve_suite_files(
            target_dir, suite_files_rel, args.suite in STRICT_SUITES
        )

        if not suite_files_abs:
            print(f"No valid test files found for suite '{args.suite}'.")
            sys.exit(1 if args.suite in STRICT_SUITES else 0)

        my_files = partition_items_by_index(
            suite_files_abs, args.partition_id, args.total_partitions
        )
        partition_info = (
            f"{args.partition_id + 1}/{args.total_partitions} "
            f"(0-based id={args.partition_id})"
        )
        headers = ["Suite", "Partition"]
        rows = [[args.suite, partition_info]]
        msg = tabulate.tabulate(rows, headers=headers, tablefmt="psql") + "\n"
        msg += f"Enabled {len(my_files)} file(s):\n"
        for file_path in my_files:
            msg += f"  - {file_path}\n"
        print(msg, flush=True)
        print(
            f"Suite: {args.suite} | Partition: {args.partition_id}/{args.total_partitions}"
        )
        print(f"Selected {len(suite_files_abs)} files:")
        for f in suite_files_abs:
            print(f"  - {os.path.basename(f)}")

        if not my_files:
            print("No files assigned to this partition. Exiting success.")
            sys.exit(0)

        print(f"Running {len(my_files)} files in this shard: {', '.join(my_files)}")

        exit_code = run_component_accuracy_files(
            my_files,
            filter_expr=args.filter,
            continue_on_error=args.continue_on_error,
        )

        msg = "\n" + tabulate.tabulate(rows, headers=headers, tablefmt="psql") + "\n"
        msg += f"Executed {len(my_files)} file(s):\n"
        for file_path in my_files:
            msg += f"  - {file_path}\n"
        print(msg, flush=True)
    elif args.suite in PARAMETRIZED_CASE_GROUPS:
        exit_code = _run_dynamic_suite(args, target_dir)
    else:
        exit_code = _run_file_suite(args, target_dir)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
