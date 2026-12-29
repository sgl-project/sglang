import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from run_tests import (
    VALID_SUITES,
    classify_test_file,
    discover_suite_files,
    run_suite,
    verify_junit_no_skips,
)

TEST_DIR = Path(__file__).resolve().parent


def test_discover_partitions_all_simulator_test_files():
    all_files = sorted(TEST_DIR.glob("test_*.py"))
    by_suite = {
        suite: discover_suite_files(test_dir=TEST_DIR, suite=suite)
        for suite in VALID_SUITES
    }

    combined = [path for files in by_suite.values() for path in files]
    assert sorted(combined) == all_files
    assert len(combined) == len(set(combined))

    assert [p.name for p in by_suite["gpu"]] == ["test_baseline_collection_sglang.py"]
    assert [p.name for p in by_suite["pd-e2e"]] == [
        "test_simulation_pd_blocking_e2e.py",
        "test_simulation_pd_e2e.py",
    ]
    cpu_names = {p.name for p in by_suite["cpu"]}
    assert "test_simulation_pp.py" in cpu_names
    assert "test_run_tests.py" in cpu_names


def test_classify_handles_marker_forms_and_rejects_conflicts(tmp_path):
    plain = tmp_path / "test_plain.py"
    plain.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    assert classify_test_file(plain) == "cpu"

    gpu_single = tmp_path / "test_gpu_single.py"
    gpu_single.write_text(
        "import pytest\npytestmark = pytest.mark.gpu\n", encoding="utf-8"
    )
    assert classify_test_file(gpu_single) == "gpu"

    gpu_call = tmp_path / "test_gpu_call.py"
    gpu_call.write_text(
        "import pytest\npytestmark = pytest.mark.gpu()\n", encoding="utf-8"
    )
    assert classify_test_file(gpu_call) == "gpu"

    pd_list = tmp_path / "test_pd_list.py"
    pd_list.write_text(
        'import pytest\npytestmark = [pytest.mark.pd_e2e, pytest.mark.filterwarnings("ignore")]\n',
        encoding="utf-8",
    )
    assert classify_test_file(pd_list) == "pd-e2e"

    conflict = tmp_path / "test_conflict.py"
    conflict.write_text(
        "import pytest\npytestmark = [pytest.mark.gpu, pytest.mark.pd_e2e]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicting simulator suite markers"):
        classify_test_file(conflict)


def test_verify_junit_no_skips_rejects_empty_and_skipped(tmp_path):
    ok_xml = tmp_path / "ok.xml"
    ok_xml.write_text(
        '<testsuite><testcase name="test_a"/></testsuite>', encoding="utf-8"
    )
    verify_junit_no_skips(junit_path=ok_xml, test_file=Path("test_a.py"))

    empty_xml = tmp_path / "empty.xml"
    empty_xml.write_text("<testsuite/>", encoding="utf-8")
    with pytest.raises(AssertionError, match="at least one executed test case"):
        verify_junit_no_skips(junit_path=empty_xml, test_file=Path("test_empty.py"))

    skip_xml = tmp_path / "skip.xml"
    skip_xml.write_text(
        '<testsuite><testcase name="test_s"><skipped/></testcase></testsuite>',
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="without skips or failures"):
        verify_junit_no_skips(junit_path=skip_xml, test_file=Path("test_skip.py"))


def test_run_suite_invokes_isolated_pytest_per_file(tmp_path, monkeypatch):
    (tmp_path / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (tmp_path / "test_b.py").write_text("def test_b(): pass\n", encoding="utf-8")
    (tmp_path / "test_g.py").write_text(
        "import pytest\npytestmark = pytest.mark.gpu\n", encoding="utf-8"
    )

    calls = []

    def fake_run(cmd, check=False):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc = run_suite(
        test_dir=tmp_path,
        suite="cpu",
        pytest_args=["-q"],
        require_no_skips=False,
    )
    assert rc == 0
    assert calls == [
        [sys.executable, "-m", "pytest", "-q", str(tmp_path / "test_a.py")],
        [sys.executable, "-m", "pytest", "-q", str(tmp_path / "test_b.py")],
    ]


def test_discover_supports_suite_subdirectories(tmp_path):
    for subdir, filename in (
        ("cpu", "test_cpu_unit.py"),
        ("pd_e2e", "test_pd_flow.py"),
        ("gpu", "test_gpu_collect.py"),
    ):
        (tmp_path / subdir).mkdir()
        (tmp_path / subdir / filename).write_text(
            "def test_ok(): pass\n", encoding="utf-8"
        )

    assert discover_suite_files(test_dir=tmp_path, suite="cpu") == [
        tmp_path / "cpu" / "test_cpu_unit.py"
    ]
    assert discover_suite_files(test_dir=tmp_path, suite="pd-e2e") == [
        tmp_path / "pd_e2e" / "test_pd_flow.py"
    ]
    assert discover_suite_files(test_dir=tmp_path, suite="gpu") == [
        tmp_path / "gpu" / "test_gpu_collect.py"
    ]
