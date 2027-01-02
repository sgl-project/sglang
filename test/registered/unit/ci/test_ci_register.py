"""run_suite.py's collect_tests() and the check-registered-tests pre-commit hook
share one rule for a registered file's `if __name__ == "__main__":` entry."""

import sys

import pytest

from sglang.test.ci.ci_register import (
    collect_tests,
    missing_main_entry,
    register_cpu_ci,
    ut_parse_one_file,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_ENABLED = 'register_cpu_ci(est_time=1, suite="base-a-test-cpu")\n'
_DISABLED = 'register_cpu_ci(est_time=1, suite="base-a-test-cpu", disabled="x")\n'
_TEST = "def test_ok():\n    assert True\n"
_MAIN = '\nif __name__ == "__main__":\n    sys.exit(pytest.main([__file__, "-v"]))\n'
_EMPTY_MAIN = '\nif __name__ == "__main__":\n    pass\n'


@pytest.mark.parametrize(
    "source, missing",
    [
        (_ENABLED + _TEST, True),
        (_ENABLED + _TEST + _EMPTY_MAIN, True),
        (_ENABLED + _DISABLED + _TEST, True),
        (_DISABLED + _TEST, False),
        (_ENABLED + _TEST + _MAIN, False),
    ],
    ids=["pytest-style", "main-without-call", "mixed", "disabled-only", "with-main"],
)
def test_missing_main_entry(tmp_path, source, missing):
    path = str(tmp_path / "test_fixture.py")
    with open(path, "w") as f:
        f.write(source)
    registries, has_main_entry = ut_parse_one_file(path)
    assert missing_main_entry(registries, has_main_entry) is missing
    if missing:
        with pytest.raises(ValueError, match="__main__"):
            collect_tests([path])
    else:
        assert collect_tests([path]) == registries


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
