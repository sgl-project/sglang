"""Discover and run simulator pytest files by suite in isolated subprocesses."""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

SUITE_MARKERS = {
    "gpu": "gpu",
    "pd-e2e": "pd_e2e",
}
SUITE_SUBDIRS = {
    "cpu": "cpu",
    "pd-e2e": "pd_e2e",
    "gpu": "gpu",
}
VALID_SUITES = ("cpu", "pd-e2e", "gpu")
DEFAULT_PYTEST_ARGS = {
    "cpu": ["-q"],
    "gpu": ["-q"],
    "pd-e2e": ["-s", "-v", "-rs"],
}


def _marker_name_from_expr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        node = node.func
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "mark"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "pytest"
    ):
        return node.attr
    return None


def _extract_module_markers(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    markers: set[str] = set()
    for stmt in tree.body:
        value = None
        if isinstance(stmt, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == "pytestmark"
                for target in stmt.targets
            ):
                value = stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "pytestmark"
        ):
            value = stmt.value
        if value is None:
            continue

        elements = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
        for elem in elements:
            name = _marker_name_from_expr(elem)
            if name is not None:
                markers.add(name)
    return markers


def classify_test_file(path: Path) -> str:
    markers = _extract_module_markers(path)
    matched = [suite for suite, marker in SUITE_MARKERS.items() if marker in markers]
    if len(matched) > 1:
        raise ValueError(
            f"{path}: conflicting simulator suite markers: {', '.join(matched)}"
        )
    return matched[0] if matched else "cpu"


def discover_suite_files(test_dir: Path, suite: str) -> list[Path]:
    if suite not in VALID_SUITES:
        raise ValueError(
            f"Unknown simulator suite {suite!r}; expected one of {VALID_SUITES}"
        )
    suite_dir = test_dir / SUITE_SUBDIRS[suite]
    subdir_files = sorted(suite_dir.glob("test_*.py")) if suite_dir.is_dir() else []
    root_files = [
        path
        for path in sorted(test_dir.glob("test_*.py"))
        if classify_test_file(path) == suite
    ]
    return subdir_files + root_files


def verify_junit_no_skips(junit_path: Path, test_file: Path) -> None:
    cases = ET.parse(junit_path).findall(".//testcase")
    if not cases:
        raise AssertionError(f"{test_file}: expected at least one executed test case")
    bad = [
        case.attrib.get("name", "<unknown>")
        for case in cases
        if any(case.find(tag) is not None for tag in ("skipped", "failure", "error"))
    ]
    if bad:
        raise AssertionError(
            f"{test_file}: must execute without skips or failures (bad: {bad})"
        )


def run_suite(
    test_dir: Path,
    suite: str,
    pytest_args: list[str],
    require_no_skips: bool = False,
) -> int:
    files = discover_suite_files(test_dir=test_dir, suite=suite)
    if not files:
        print(
            f"No simulator test files found for suite {suite!r} in {test_dir}",
            file=sys.stderr,
        )
        return 1

    # Run each file in its own pytest process because simulator hooks patch
    # SGLang classes and cache platform/config state at process scope.
    for path in files:
        print(f"=== Running [{suite}] {path.name} ===", flush=True)
        with tempfile.TemporaryDirectory(prefix="sim-pytest-") as tmp_dir:
            cmd = [sys.executable, "-m", "pytest", *pytest_args, str(path)]
            junit_path = None
            if require_no_skips:
                junit_path = Path(tmp_dir) / f"{path.stem}.xml"
                cmd.append(f"--junitxml={junit_path}")
            result = subprocess.run(cmd, check=False)
            if result.returncode != 0:
                return result.returncode
            if junit_path is not None:
                verify_junit_no_skips(junit_path=junit_path, test_file=path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Auto-discover and run sglang-simulator test suites."
    )
    parser.add_argument(
        "--suite",
        required=True,
        choices=VALID_SUITES,
        help="Simulator test suite to run.",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing simulator test_*.py files.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print discovered test files for the suite and exit.",
    )
    parser.add_argument(
        "--require-no-skips",
        action="store_true",
        help="Fail if any test file runs zero cases or skips/fails any case.",
    )
    parser.add_argument(
        "pytest_args",
        nargs=argparse.REMAINDER,
        help="Optional extra pytest flags after '--'.",
    )
    args = parser.parse_args(argv)

    extra_args = list(args.pytest_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    pytest_args = extra_args or list(DEFAULT_PYTEST_ARGS[args.suite])

    if args.list:
        for path in discover_suite_files(test_dir=args.test_dir, suite=args.suite):
            print(path)
        return 0

    return run_suite(
        test_dir=args.test_dir,
        suite=args.suite,
        pytest_args=pytest_args,
        require_no_skips=args.require_no_skips,
    )


if __name__ == "__main__":
    raise SystemExit(main())
