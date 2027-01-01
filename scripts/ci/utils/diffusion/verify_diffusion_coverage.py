#!/usr/bin/env python3
"""
Verify 100% coverage of diffusion test cases.

This script checks that all expected test cases were executed across all partitions.
Designed to run in the CI summary job after all partition jobs complete.

Usage:
    python scripts/ci/utils/diffusion/verify_diffusion_coverage.py --reports-dir <path>

Exit codes:
    0 - All cases executed (100% coverage)
    1 - Missing cases detected (coverage < 100%)
"""

import argparse
import json
import os
import sys
from pathlib import Path

from diffusion_case_parser import (
    BASELINE_REL_PATH,
    RUN_SUITE_REL_PATH,
    collect_diffusion_suites,
    resolve_case_config_path,
)

DYNAMIC_SUITES = {"1-gpu", "2-gpu"}


def load_execution_reports(reports_dir: Path) -> list[dict]:
    """Load the latest artifact report for each suite partition."""
    reports = {}
    for json_file in reports_dir.glob("**/execution_report_*.json"):
        with open(json_file, "r", encoding="utf-8") as f:
            report = json.load(f)
        artifact = json_file.relative_to(reports_dir).parts[0]
        attempt = (
            int(artifact.rsplit("-", 1)[1])
            if artifact.startswith("diffusion-report-")
            else 0
        )
        key = (report["suite"], report["partition_id"])
        # a rerun replaces the whole partition, including its coverage and failures
        if key not in reports or attempt > reports[key][0]:
            reports[key] = (attempt, report)
    return [report for _, report in reports.values()]


def get_expected_cases(
    repo_root: Path, pr_families: tuple[str, ...] = ()
) -> dict[str, set[str]]:
    """
    Get all expected cases from case config and run_suite.py.

    Returns:
        Dictionary mapping suite name to set of expected case IDs.
        Standalone files are represented as "standalone:<filename>".
    """
    baseline_path = repo_root / BASELINE_REL_PATH
    run_suite_path = repo_root / RUN_SUITE_REL_PATH
    case_config_path = resolve_case_config_path(repo_root, run_suite_path)

    suites = collect_diffusion_suites(
        case_config_path, baseline_path, pr_families=pr_families
    )

    expected = {}
    for suite_name, suite_info in suites.items():
        if suite_name not in DYNAMIC_SUITES:
            continue
        case_ids = set(case.case_id for case in suite_info.cases)
        # Add standalone files as special case IDs
        for standalone_file in suite_info.standalone_files:
            case_ids.add(f"standalone:{standalone_file}")
        expected[suite_name] = case_ids

    empty_dynamic_suites = [
        suite_name
        for suite_name in DYNAMIC_SUITES
        if suite_name not in expected
        or not any(
            not case_id.startswith("standalone:") for case_id in expected[suite_name]
        )
    ]
    if empty_dynamic_suites:
        raise RuntimeError(
            "Parsed zero parametrized cases for diffusion suites: "
            + ", ".join(sorted(empty_dynamic_suites))
            + ". Refuse to pass coverage verification."
        )

    return expected


def collect_executed_cases(reports: list[dict]) -> dict[str, set[str]]:
    """
    Collect all executed cases from execution reports.

    Returns:
        Dictionary mapping suite name to set of executed case IDs.
    """
    executed = {}
    for report in reports:
        suite = report["suite"]
        if suite not in executed:
            executed[suite] = set()

        executed_cases = report.get("executed_cases", [])
        if executed_cases:
            executed[suite].update(executed_cases)
        elif report["is_standalone"]:
            standalone_file = report["standalone_file"]
            executed[suite].add(f"standalone:{standalone_file}")
        # A skip counts only for cases the runner reported as disabled.
        disabled_cases = report.get("disabled_cases", {})
        executed[suite].update(
            case_id
            for case_id, status in report.get("case_results", {}).items()
            if status == "skip" and case_id in disabled_cases
        )

    return executed


def collect_disabled_cases(reports: list[dict]) -> dict[str, str]:
    disabled_cases: dict[str, str] = {}
    for report in reports:
        disabled_cases.update(report.get("disabled_cases", {}))
    return disabled_cases


def collect_case_results(reports: list[dict]) -> dict[str, dict[str, str]]:
    """
    Collect case results (pass/fail/error status) from execution reports.

    Returns:
        Dictionary mapping suite name to {case_id: status} dictionary.
    """
    results = {}
    for report in reports:
        suite = report["suite"]
        if suite not in results:
            results[suite] = {}

        # Get case_results from report (empty dict for legacy reports)
        case_results = report.get("case_results", {})
        results[suite].update(case_results)

    return results


def collect_missing_standalone_estimates(reports: list[dict]) -> dict[str, set[str]]:
    missing_by_suite: dict[str, set[str]] = {}
    for report in reports:
        suite = report["suite"]
        missing = report.get("missing_standalone_estimates", [])
        if not missing:
            continue
        missing_by_suite.setdefault(suite, set()).update(missing)
    return missing_by_suite


def collect_standalone_measurements(reports: list[dict]) -> dict[tuple[str, str], dict]:
    measurements: dict[tuple[str, str], dict] = {}
    for report in reports:
        for measurement in report.get("standalone_measurements", []):
            key = (measurement["suite"], measurement["standalone_file"])
            measurements[key] = measurement
    return measurements


def print_missing_standalone_estimates_summary(
    missing_by_suite: dict[str, set[str]],
    measurements: dict[tuple[str, str], dict],
) -> None:
    if not missing_by_suite:
        return

    print("\n" + "=" * 60)
    print(
        "Add standalone estimate(s) to "
        "python/sglang/multimodal_gen/test/runner/diffusion_suite_runner.py"
    )
    print("=" * 60)
    print("The following standalone file(s) used fallback estimate 300.0s.")
    print("Update STANDALONE_FILE_EST_TIMES with the measured runtime below:\n")

    for suite in sorted(missing_by_suite):
        print(f'"{suite}": {{')
        for standalone_file in sorted(missing_by_suite[suite]):
            measurement = measurements.get((suite, standalone_file))
            measured_time = (
                measurement["measured_full_test_time_s"] if measurement else 300.0
            )
            print(f'    "{standalone_file}": {measured_time:.1f},')
        print("}\n")


def verify_coverage(
    expected: dict[str, set[str]],
    executed: dict[str, set[str]],
) -> tuple[bool, dict[str, set[str]]]:
    """
    Verify that all expected cases were executed.

    Returns:
        Tuple of (is_complete, missing_cases_by_suite)
    """
    missing = {}
    for suite, expected_cases in expected.items():
        executed_cases = executed.get(suite, set())
        suite_missing = expected_cases - executed_cases
        if suite_missing:
            missing[suite] = suite_missing

    return len(missing) == 0, missing


def print_results_summary(
    case_results: dict[str, dict[str, str]],
    disabled_cases: dict[str, str] | None = None,
) -> tuple[int, int, int]:
    """
    Print test results summary and return counts.

    Returns:
        Tuple of (passed_count, failed_count, error_count)
    """
    # Check if we have any results data
    total_results = sum(len(results) for results in case_results.values())
    if total_results == 0:
        print("\nTest Results: No results data available (legacy reports)")
        return (0, 0, 0)

    # Count by status
    passed_count = 0
    failed_count = 0
    error_count = 0
    failed_cases: dict[str, list[str]] = {}
    disabled_cases = disabled_cases or {}
    disabled_skips: dict[str, list[str]] = {}
    unexpected_skips: dict[str, list[str]] = {}

    for suite, results in case_results.items():
        for case_id, status in results.items():
            if status == "skip":
                skips = (
                    disabled_skips if case_id in disabled_cases else unexpected_skips
                )
                skips.setdefault(suite, []).append(case_id)
            elif status == "pass":
                passed_count += 1
            elif status == "fail":
                failed_count += 1
                if suite not in failed_cases:
                    failed_cases[suite] = []
                failed_cases[suite].append(case_id)
            elif status == "error":
                error_count += 1
                if suite not in failed_cases:
                    failed_cases[suite] = []
                failed_cases[suite].append(f"{case_id} (error)")

    # Print summary
    total = passed_count + failed_count + error_count
    print("\n" + "=" * 60)
    print("Test Results Summary")
    print("=" * 60)
    print(f"  Total executed: {total}")
    print(f"  ✅ Passed: {passed_count}")
    print(f"  ❌ Failed: {failed_count}")
    if error_count > 0:
        print(f"  ⚠️  Errors: {error_count}")
    if disabled_skips:
        count = sum(len(cases) for cases in disabled_skips.values())
        print(f"  ⏭️  Disabled (skipped on purpose): {count}")
        for suite, cases in sorted(disabled_skips.items()):
            print(f"  {suite}:")
            for case_id in sorted(cases):
                print(f"    - {case_id}: {disabled_cases[case_id]}")
    if unexpected_skips:
        count = sum(len(cases) for cases in unexpected_skips.values())
        print(f"  ❌ Skipped unexpectedly (counted as missing): {count}")
        for suite, cases in sorted(unexpected_skips.items()):
            print(f"  {suite}:")
            for case_id in sorted(cases):
                print(f"    - {case_id}")

    # Print failed cases if any
    if failed_cases:
        print("\nFailed cases:")
        for suite, cases in sorted(failed_cases.items()):
            print(f"  {suite}:")
            for case_id in sorted(cases):
                print(f"    - {case_id}")

    return (passed_count, failed_count, error_count)


def main():
    parser = argparse.ArgumentParser(
        description="Verify 100% coverage of diffusion test cases"
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        required=True,
        help="Directory containing execution report JSON files",
    )
    args = parser.parse_args()

    # Determine repository root
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent.parent.parent

    reports_dir = Path(args.reports_dir)

    print("=" * 60)
    print("Diffusion CI Coverage Verification")
    print("=" * 60)

    # Load execution reports
    reports = load_execution_reports(reports_dir)
    print(f"\nLoaded {len(reports)} execution reports")

    if not reports:
        print("\nERROR: No execution reports found!")
        print(f"Expected reports in: {reports_dir}")
        sys.exit(1)

    # Get expected cases
    try:
        families = tuple(
            json.loads(os.environ.get("DIFFUSION_H100_PR_FAMILIES") or "[]")
        )
        expected = get_expected_cases(repo_root, families)
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
    print("\nExpected cases by suite:")
    for suite, cases in expected.items():
        print(f"  {suite}: {len(cases)} cases")

    # Collect executed cases
    executed = collect_executed_cases(reports)
    print("\nExecuted cases by suite:")
    for suite, cases in executed.items():
        print(f"  {suite}: {len(cases)} cases")

    # Collect case results
    case_results = collect_case_results(reports)
    missing_standalone_estimates = collect_missing_standalone_estimates(reports)
    standalone_measurements = collect_standalone_measurements(reports)

    # Verify coverage
    is_complete, missing = verify_coverage(expected, executed)

    if is_complete:
        print("\n" + "=" * 60)
        print("✅ COVERAGE: 100% - All test cases executed")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("❌ COVERAGE FAILURE: Missing test cases detected")
        print("=" * 60)
        for suite, cases in missing.items():
            print(f"\n{suite.upper()} suite - Missing {len(cases)} case(s):")
            for case_id in sorted(cases):
                print(f"  - {case_id}")

    # Print test results summary
    passed_count, failed_count, error_count = print_results_summary(
        case_results, collect_disabled_cases(reports)
    )
    print_missing_standalone_estimates_summary(
        missing_standalone_estimates, standalone_measurements
    )

    # Exit with appropriate code
    if not is_complete:
        sys.exit(1)
    elif missing_standalone_estimates:
        sys.exit(1)
    elif failed_count > 0 or error_count > 0:
        print("\n" + "=" * 60)
        print("⚠️  WARNING: Some tests failed but coverage is complete")
        print("=" * 60)
        sys.exit(0)  # Coverage is complete, failures are visible in results
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
