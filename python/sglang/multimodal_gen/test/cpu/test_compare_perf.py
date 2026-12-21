# SPDX-License-Identifier: Apache-2.0

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks" / "compare_perf.py"


def _run_compare(*files):
    return subprocess.run(
        args=[sys.executable, str(SCRIPT), *(str(file) for file in files)],
        capture_output=True,
        text=True,
        check=False,
    )


def _write_benchmark(path, *, total_ms, steps):
    path.write_text(
        data=json.dumps(
            {
                "total_duration_ms": total_ms,
                "steps": [
                    {"name": name, "duration_ms": duration} for name, duration in steps
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("file_names", "exit_code", "message"),
    [
        ((), 2, "the following arguments are required: files"),
        (("base.json",), 2, "Need at least 2 files"),
        (("base.json", "missing.json"), 1, "missing.json"),
        (("base.json", "broken.json"), 1, "Expecting property name"),
    ],
    ids=["no-files", "one-file", "missing-file", "invalid-json"],
)
def test_cli_input_errors(tmp_path, file_names, exit_code, message):
    """Invalid inputs must fail the calling process and leave stdout empty."""
    _write_benchmark(tmp_path / "base.json", total_ms=0, steps=[])
    (tmp_path / "broken.json").write_text(data="{", encoding="utf-8")

    result = _run_compare(*(tmp_path / name for name in file_names))

    assert result.returncode == exit_code
    assert result.stdout == ""
    assert message in result.stderr


@pytest.mark.parametrize(("new_ms", "percent"), [(500.0, None), (0.0, 0.0)])
def test_calculate_diff_with_zero_baseline(new_ms, percent):
    """The zero-baseline sentinel must distinguish a new duration from a tie."""
    calculate_diff = runpy.run_path(str(SCRIPT))["calculate_diff"]

    assert calculate_diff(base=0.0, new=new_ms) == (new_ms, percent)


def test_two_file_report_with_zero_baseline(tmp_path):
    """A new duration must have no percentage in either two-file table."""
    baseline = _write_benchmark(
        tmp_path / "base.json", total_ms=0, steps=[("encoder", 0)]
    )
    new = _write_benchmark(
        tmp_path / "new.json", total_ms=500, steps=[("encoder", 500)]
    )

    result = _run_compare(baseline, new)

    assert result.returncode == 0
    assert result.stderr == ""
    assert "| **E2E Latency** | 0.00 ms | 500.00 ms | **+500.00 ms (n/a)** | - |" in (
        result.stdout
    )
    assert "| encoder | 0.00 | 500.00 | +500.00 | n/a | 🔴 |" in result.stdout


def test_two_file_report_keeps_columns_and_tolerances(tmp_path):
    baseline = _write_benchmark(
        tmp_path / "base.json",
        total_ms=1000,
        steps=[("encoder", 100), ("denoising_step_0", 200), ("denoising_step_tail", 1)],
    )
    new = _write_benchmark(
        tmp_path / "new.json",
        total_ms=1020,
        steps=[
            ("denoising_step_0", 130),
            ("denoising_step_1", 190),
            ("encoder", 221),
            ("denoising_step_tail", 1),
        ],
    )

    result = _run_compare(baseline, new)

    assert result.returncode == 0
    assert result.stderr == ""
    assert (
        "| **E2E Latency** | 1000.00 ms | 1020.00 ms | **+20.00 ms (+2.0%)** | ⚪️ |"
        in (result.stdout)
    )
    stage_table = [
        line
        for line in result.stdout.split("#### 2. Stage Breakdown\n")[1].splitlines()
        if line.startswith("|")
    ]
    assert stage_table == [
        "| Stage Name | Baseline (ms) | New (ms) | Diff (ms) | Diff (%) | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        "| Denoising Loop (1->2 steps) | 200.00 | 320.00 | +120.00 | +60.0% | ⚪️ |",
        "| encoder | 100.00 | 221.00 | +121.00 | +121.0% | 🔴 |",
        "| denoising_step_tail | 1.00 | 1.00 | +0.00 | +0.0% | ⚪️ |",
    ]


def test_multi_file_report_orders_stages_and_tracks_steps(tmp_path):
    """Three files must retain baseline order and annotate missing denoising steps."""
    baseline = _write_benchmark(
        tmp_path / "base.json",
        total_ms=0,
        steps=[("encoder", 100), ("denoising_step_0", 50)],
    )
    first = _write_benchmark(
        tmp_path / "first.json",
        total_ms=500,
        steps=[("denoising_step_0", 60), ("denoising_step_1", 60), ("upsample", 500)],
    )
    second = _write_benchmark(
        tmp_path / "second.json",
        total_ms=300,
        steps=[("decode", 300), ("upsample", 500)],
    )

    result = _run_compare(baseline, first, second)

    assert result.returncode == 0
    assert result.stderr == ""
    stage_table = [
        line
        for line in result.stdout.split("#### 2. Stage Breakdown\n")[1].splitlines()
        if line.startswith("|")
    ]
    assert stage_table == [
        "| Stage Name | Baseline | first.json | second.json |",
        "| :--- | :--- | :--- | :--- |",
        "| encoder | 100.00 | 0.00 (-100.0%) ⚪️ | 0.00 (-100.0%) ⚪️ |",
        "| Denoising Loop (1->2->0 steps) | 50.00 | 120.00 (+140.0%) ⚪️ | 0.00 (-100.0%) ⚪️ |",
        "| upsample | 0.00 | 500.00 (n/a) 🔴 | 500.00 (n/a) 🔴 |",
        "| decode | 0.00 | 0.00 (+0.0%) ⚪️ | 300.00 (n/a) 🔴 |",
    ]
    assert (
        "| **E2E Latency** | 0.00 ms | 500.00 ms (n/a) - | 300.00 ms (n/a) - |"
        in result.stdout
    )
