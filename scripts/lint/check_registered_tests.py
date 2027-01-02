#!/usr/bin/env python3
"""
Pre-commit hook: validate CI registry calls under test/registered/.

Reuses ut_parse_one_file() from ci_register.py (AST-based parsing) to match
run_suite.py's collect_tests().
"""

import ast
import glob
import importlib.util
import os
import re
import sys
from pathlib import Path

# Exactly what stage=/runner_config= produces, so a legacy suite= of this shape
# is always expressible the modern way.
_MODERN_SHAPE = re.compile(r"^(.+)-test-(.+)$")

# The only CUDA family still allowed on legacy `suite=`; anything else resolves
# to a suite no workflow invokes and the test silently never runs.
_LEGACY_CUDA_PREFIXES = ("stress",)

_KERNEL_LAYOUT = "test/registered/kernels/{ops,benchmark}/<group>/"

# Where CI names the suites it runs, or a test file it runs by path.
_CI_SOURCES = (
    ".github/workflows/*.yml",
    ".github/actions/**/*.yml",
    "scripts/ci/**/*.sh",
)


def _ci_text() -> str:
    """CI sources without full-line comments, which can name a suite nothing runs."""
    paths = {p for pattern in _CI_SOURCES for p in glob.glob(pattern, recursive=True)}
    return "\n".join(
        line
        for p in sorted(paths)
        for line in Path(p).read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )


def _defines_testcase(tree: ast.AST) -> bool:
    """True if the file defines unittest classes, statically or via type()."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            if any("TestCase" in ast.unparse(b) for b in node.bases):
                return True
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "type"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Tuple)
                and any("TestCase" in ast.unparse(e) for e in node.args[1].elts)
            ):
                return True
    return False


def _main_runs_tests(tree: ast.Module) -> bool:
    for stmt in tree.body:
        if not (
            isinstance(stmt, ast.If)
            and ast.unparse(stmt.test).replace("'", '"') == '__name__ == "__main__"'
        ):
            continue
        body = ast.unparse(ast.Module(body=stmt.body, type_ignores=[]))
        if "unittest.main" in body or "pytest.main" in body:
            return True
    return False


def _contains_call(tree: ast.AST, name: str) -> bool:
    return any(
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == name)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == name)
        )
        for node in ast.walk(tree)
    )


def taxonomy_errors(path: str, tree: ast.AST) -> list[str]:
    parts = path.split("/")
    if parts[:2] != ["test", "registered"] or len(parts) < 3:
        return []
    relative_parts = parts[2:]
    root = relative_parts[0]

    if root in ("kernel", "kernels"):
        canonical = (
            root == "kernels"
            and len(relative_parts) >= 4
            and relative_parts[1] in ("ops", "benchmark")
        )
        return (
            [] if canonical else [f"{path}: kernel tests live under {_KERNEL_LAYOUT}"]
        )

    if root != "unit":
        return []
    if _contains_call(tree, "popen_launch_server"):
        return [f"{path}: unit tests may not launch a server"]
    return []


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    # Import ci_register directly to avoid pulling in all of sglang
    ci_register = _load_module(
        "ci_register",
        os.path.join("python", "sglang", "test", "ci", "ci_register.py"),
    )
    cuda = ci_register.HWBackend.CUDA
    runner_configs = _load_module(
        "runner_configs", os.path.join("scripts", "ci", "runner_configs.py")
    )
    known_runner_configs = set(runner_configs.load())
    # No CUDA/CPU workflow passes `run_suite.py --nightly`, so a nightly=True
    # registration on these backends is filtered out of every run.
    no_nightly_flag = (cuda, ci_register.HWBackend.CPU)
    amd = ci_register.HWBackend.AMD

    # Same exclusion as run_suite.py: pytest+package structure files.
    files = sorted(
        Path(f).as_posix()
        for f in glob.glob("test/registered/**/*.py", recursive=True)
        if os.path.basename(f) not in ("conftest.py", "__init__.py")
    )
    if not files:
        return 0

    missing = []
    no_main_entry = []  # (file) -- enabled registry, but no __main__ that runs
    legacy_shape = []  # (file, suite, stage, runner_config) -- has a -test- split
    non_dispatchable = []  # (file, suite) -- legacy CUDA suite no workflow invokes
    nightly_flagged = []  # (file, backend, suite) -- nightly=True on CUDA/CPU
    amd_nightly_mismatch = []  # (file, suite, nightly) -- flag disagrees with suite
    unknown_runner_config = []  # (file, runner_config) -- absent from runner_configs.yml
    dead_tests = []  # (file) -- TestCase classes that `python3 file.py` never runs
    # (file, backend, suite) -- non-CUDA; CUDA suites are built from stage and
    # runner_config, which the checks above cover.
    unrun_candidates = []
    taxonomy_violations = []
    for f in files:
        try:
            registries, has_main_entry = ci_register.ut_parse_one_file(f)
        except Exception:
            continue
        if len(registries) == 0:
            missing.append(f)
            continue
        with open(f, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=f)
        taxonomy_violations.extend(taxonomy_errors(f, tree))
        # Same rule as collect_tests(), which run_suite.py applies to every
        # registered file before filtering by --hw/--suite.
        if ci_register.missing_main_entry(registries, has_main_entry):
            no_main_entry.append(f)
        # TestCase classes are dead unless __main__ runs them; CI runs the
        # registered file as `python3 file.py`.
        elif _defines_testcase(tree) and not _main_runs_tests(tree):
            dead_tests.append(f)
        for r in registries:
            if r.backend != cuda and r.disabled is None:
                unrun_candidates.append((f, r.backend.name, r.effective_suite))
            if r.nightly and r.backend in no_nightly_flag:
                nightly_flagged.append((f, r.backend.name, r.effective_suite))
            # AMD PR jobs run run_suite.py without --nightly and nightly jobs with
            # it, so a flag that disagrees with the suite name never runs.
            if r.backend == amd and r.nightly != (r.effective_suite or "").startswith(
                "nightly-"
            ):
                amd_nightly_mismatch.append((f, r.effective_suite, r.nightly))
            if (
                r.backend == cuda
                and r.runner_config is not None
                and r.runner_config not in known_runner_configs
            ):
                unknown_runner_config.append((f, r.runner_config))
            # Pure legacy form on a CUDA registry: suite set, stage/runner unset.
            if not (
                r.backend == cuda
                and r.suite is not None
                and r.stage is None
                and r.runner_config is None
            ):
                continue
            if r.suite.split("-", 1)[0] in _LEGACY_CUDA_PREFIXES:
                continue
            m = _MODERN_SHAPE.match(r.suite)
            if m:
                legacy_shape.append((f, r.suite, m.group(1), m.group(2)))
            else:
                non_dispatchable.append((f, r.suite))

    ci_text = _ci_text()
    unrun = [
        (f, backend, suite)
        for f, backend, suite in unrun_candidates
        if not re.search(rf"(?<![\w-]){re.escape(suite)}(?![\w.-])", ci_text)
        and f.removeprefix("test/") not in ci_text
    ]

    exit_code = 0
    if unrun:
        print(
            "ERROR: Test(s) register a suite that no workflow runs, and no "
            "workflow runs the file by path, so they never run. Add the suite to "
            'a workflow, register an existing suite, or set disabled="<reason>":\n'
        )
        for f, backend, suite in unrun:
            print(f'  {f}\n    {backend} suite="{suite}"')
        print()
        exit_code = 1
    if missing:
        print("ERROR: Files in test/registered/ missing CI registry call:")
        print("  Move manual-only tests to test/manual/.\n")
        for f in missing:
            print(f"  {f}")
        print()
        exit_code = 1
    if no_main_entry:
        print(
            "ERROR: Test file(s) with an enabled CI registry have no "
            '`if __name__ == "__main__":` block that runs anything. '
            "run_suite.py rejects every such file before it filters by "
            "--hw/--suite, so one of them fails all run_suite.py jobs on every "
            'backend. End the file with `sys.exit(pytest.main([__file__, "-v"]))` '
            "(pytest-style) or `unittest.main()` (unittest.TestCase):\n"
        )
        for f in no_main_entry:
            print(f"  {f}")
        print()
        exit_code = 1
    if legacy_shape:
        print(
            "ERROR: CUDA test(s) register a `{stage}-test-{runner_config}`-shaped "
            'suite via the legacy `suite="..."` form, which is not dispatchable '
            "via /rerun-test. Switch to the modern `stage=`/`runner_config=` form "
            "(same stage, same runner):\n"
        )
        for f, suite, stage, runner_config in legacy_shape:
            print(
                f"  {f}\n"
                f'    suite="{suite}"'
                f'  ->  stage="{stage}", runner_config="{runner_config}"'
            )
        print()
        exit_code = 1
    if non_dispatchable:
        print(
            'ERROR: CUDA test(s) register a legacy `suite="..."` that is neither a '
            "nightly/stress/weekly suite nor the modern `stage=`/`runner_config=` "
            "form. This name matches no suite the PR-test workflows invoke, so the "
            "test silently never runs. Switch to the modern form:\n"
        )
        for f, suite in non_dispatchable:
            print(f'  {f}\n    suite="{suite}"  ->  stage="...", runner_config="..."')
        print()
        exit_code = 1
    if nightly_flagged:
        print(
            "ERROR: CUDA/CPU test(s) register with nightly=True. No CUDA/CPU "
            "workflow passes `run_suite.py --nightly`, so these tests never run. "
            'Drop nightly=True; `stage="nightly"` (or "weekly") alone selects '
            "the scheduled suite:\n"
        )
        for f, backend, suite in nightly_flagged:
            print(f'  {f}\n    {backend} suite="{suite}"')
        print()
        exit_code = 1
    if amd_nightly_mismatch:
        print(
            "ERROR: AMD test(s) whose nightly= flag disagrees with the suite. "
            "nightly-test-amd.yml passes `run_suite.py --nightly` and the AMD "
            "PR-test jobs do not, so these tests never run. Set nightly=True "
            "exactly on `nightly-*` suites:\n"
        )
        for f, suite, nightly in amd_nightly_mismatch:
            print(f'  {f}\n    suite="{suite}", nightly={nightly}')
        print()
        exit_code = 1
    if unknown_runner_config:
        print(
            "ERROR: CUDA test(s) register a runner_config missing from "
            "scripts/ci/runner_configs.yml, so /rerun-test cannot dispatch them. "
            "Add the runner_config there or register on an existing one:\n"
        )
        for f, runner_config in unknown_runner_config:
            print(f'  {f}\n    runner_config="{runner_config}"')
        print()
        exit_code = 1
    if dead_tests:
        print(
            "ERROR: Test file(s) define TestCase classes that CI never runs: "
            "the registered file is executed as `python3 file.py`, but its "
            '`if __name__ == "__main__"` block does not call unittest.main() '
            "or pytest.main(), so the classes are silently skipped while the "
            "file reports success. Make __main__ run the tests (put any CLI "
            "entry point behind an explicit flag):\n"
        )
        for f in dead_tests:
            print(f"  {f}")
        print()
        exit_code = 1
    if taxonomy_violations:
        print("ERROR: Registered-test taxonomy violations:")
        for error in taxonomy_violations:
            print(f"  {error}")
        print()
        exit_code = 1

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
