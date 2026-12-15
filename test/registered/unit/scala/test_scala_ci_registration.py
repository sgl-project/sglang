# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang's CI gates, replayed over the SCALA files (CPU, nothing is launched).

``test/run_suite.py`` validates every file under ``test/registered`` before it
selects a suite, so one SCALA test file without a registry on an existing
suite, or without a ``__main__`` entry, stops every suite on every backend.
The lint job runs ``pre-commit`` over the whole tree, where a SCALA file that
imports a name through a module that only re-imports it, or a script with a
shebang and no execute bit, fails it. The direct pytest loop SCALA is
developed with goes through neither.
"""

import importlib.util
import re
import stat
import subprocess
import sys
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import collect_tests, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_ROOT = Path(__file__).resolve().parents[4]
_SCALA_TESTS = Path(__file__).resolve().parent
# The dispatcher skips these two names: pytest and package structure.
_NOT_TESTS = ("conftest.py", "__init__.py")
# The hooks that take the files to check as arguments, as pre-commit runs them.
_FILE_LINTS = ("check_indirect_imports.py", "check_no_bare_pytest_main.py")


def _is_scala(path: Path) -> bool:
    """A file in a ``scala`` folder, or named for SCALA (not ``scalar_type``)."""
    return "scala" in path.parts[:-1] or "scala" in re.split(r"[._]", path.name)


def _scala_files(*roots: str, pattern: str = "*") -> list[str]:
    """Repository-relative SCALA files under ``roots``, bytecode caches aside."""
    paths = (
        path.relative_to(_ROOT)
        for root in roots
        for path in (_ROOT / root).rglob(pattern)
        if path.is_file() and not path.is_symlink()
    )
    return sorted(
        str(path)
        for path in paths
        if "__pycache__" not in path.parts and _is_scala(path)
    )


def _load_run_suite():
    spec = importlib.util.spec_from_file_location(
        "scala_ci_run_suite", _ROOT / "test" / "run_suite.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestScalaCiRegistration(CustomTestCase):
    def test_every_scala_test_file_passes_the_dispatcher_validation(self):
        files = sorted(
            path for path in _SCALA_TESTS.glob("*.py") if path.name not in _NOT_TESTS
        )
        self.assertIn(Path(__file__).resolve(), files)
        registries, errors = [], []
        # One file at a time: the dispatcher stops at its first offender.
        for path in files:
            try:
                registries.extend(collect_tests([str(path)], sanity_check=True))
            except ValueError as error:
                errors.append(str(error))
        try:
            _load_run_suite().validate_all_suites(registries)
        except ValueError as error:
            errors.append(str(error))
        self.assertEqual(errors, [])

    def test_scala_python_files_pass_the_file_lints(self):
        files = _scala_files("python", "test", pattern="*.py")
        self.assertIn(str(Path(__file__).resolve().relative_to(_ROOT)), files)
        for lint in _FILE_LINTS:
            with self.subTest(lint=lint):
                # From the repository root, where the hooks resolve modules.
                result = subprocess.run(
                    [sys.executable, f"scripts/lint/{lint}", *files],
                    cwd=_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_scala_scripts_with_a_shebang_are_executable(self):
        # The mode on disk is the one a commit records.
        not_executable = []
        for name in _scala_files("scala", "python", "test"):
            path = _ROOT / name
            with path.open("rb") as file:
                has_shebang = file.read(2) == b"#!"
            if has_shebang and not path.stat().st_mode & stat.S_IXUSR:
                not_executable.append(name)
        self.assertEqual(not_executable, [])


if __name__ == "__main__":
    unittest.main()
