"""Run-level calibration must not pool requests or hide an uncalibrated bucket."""

import pytest
from sglang_simulator.tools.calibration import check_calibration


def _run(ttft, *, tag="short", lengths=(4, 4, 4)):
    return {
        "tag": tag,
        "workload_id": "replay-A",
        "backend": "sglang",
        "dataset_name": "autobench",
        "request_rate": "trace",
        "max_concurrency": None,
        "completed": len(lengths),
        "input_lens": list(lengths),
        "output_lens": [4] * len(lengths),
        "errors": [""] * len(lengths),
        "total_input_tokens": sum(lengths),
        "total_output_tokens": 4 * len(lengths),
        "mean_ttft_ms": ttft,
        "output_throughput": 12,
    }


def test_small_bucket_can_fail_even_when_weighted_error_passes():
    def long_run(ttft):
        return _run(ttft, tag="long", lengths=(4096,))

    report = check_calibration(
        measured=[_run(100)] * 10 + [long_run(100)] * 30,
        simulated=[_run(100), long_run(140)],
        limits={"mean_ttft_ms": 0.2},
    )
    short, long = report["buckets"]
    assert [short["weight"], long["weight"]] == [0.75, 0.25]
    assert report["request_weighted_absolute_relative_error"]["mean_ttft_ms"] == 0.1
    assert long["metrics"]["mean_ttft_ms"]["decision"] == "fail"
    assert report["decision"] == "fail"


def test_simultaneous_median_intervals_and_insufficient_repeats():
    samples = [_run(x) for x in (1, 98, 99, 100, 100, 100, 101, 102, 1000)]
    limits = {"mean_ttft_ms": 0.05}
    result = check_calibration(measured=samples, simulated=[_run(102)], limits=limits)
    metric = result["buckets"][0]["metrics"]["mean_ttft_ms"]
    # P(Bin(9, 0.5) <= 1) = 10/512 fits a 2.5% tail but not a 1.25% tail.
    assert metric["measured_interval"] == [98, 102]
    assert metric["relative_error_interval"] == pytest.approx([0, 4 / 98])
    assert result["decision"] == "pass"
    joint = check_calibration(
        measured=samples,
        simulated=[_run(102)],
        limits={**limits, "output_throughput": 0.05},
    )
    assert joint["decision"] == "inconclusive"
    few = check_calibration(
        measured=[_run(100)] * 5, simulated=[_run(100)], limits=limits
    )
    assert few["decision"] == "inconclusive"
    assert few["buckets"][0]["metrics"]["mean_ttft_ms"]["measured_interval"] is None


def test_equal_token_totals_cannot_substitute_for_the_same_workload():
    limits = {"mean_ttft_ms": 0.1}
    with pytest.raises(ValueError, match="Unmatched"):
        check_calibration(
            measured=[_run(100, lengths=(3, 4, 5))],
            simulated=[_run(100)],
            limits=limits,
        )
    with pytest.raises(ValueError, match="Incomplete"):
        check_calibration(
            measured=[{**_run(100), "errors": ["", "timeout", ""]}],
            simulated=[_run(100)],
            limits=limits,
        )


@pytest.mark.parametrize(
    "change",
    [
        {"mean_ttft_ms": True},
        {"input_lens": [3.5, 4.5, 4]},
        {"input_lens": [True, 7, 4]},
        {"dataset_name": ""},
        {"request_rate": -1},
        {"max_concurrency": -1},
        {"total_input_vision_tokens": 1},
    ],
)
def test_invalid_rows_cannot_pass_by_matching_themselves(change):
    row = {**_run(1), **change}
    with pytest.raises(ValueError):
        check_calibration(
            measured=[row] * 10, simulated=[row], limits={"mean_ttft_ms": 0.1}
        )


def test_closed_budget_and_failure_precedence():
    measurements = [_run(100)] * 10
    limits = {"mean_ttft_ms": 0.2}
    exact = check_calibration(
        measured=measurements, simulated=[_run(120)], limits=limits
    )
    assert exact["decision"] == "pass"
    mixed = check_calibration(
        measured=measurements + [_run(100, tag="few")],
        simulated=[_run(121), _run(100, tag="few")],
        limits=limits,
    )
    assert mixed["decision"] == "fail"


def test_matching_lengths_do_not_establish_workload_identity():
    limits = {"mean_ttft_ms": 0.1}
    original = _run(100)
    changed = {**original, "workload_id": "replay-B"}
    with pytest.raises(ValueError, match="workload_id"):
        check_calibration(
            measured=[original] * 9 + [changed], simulated=[original], limits=limits
        )

    old = original.copy()
    del old["workload_id"]
    with pytest.raises(ValueError, match="workload_id"):
        check_calibration(measured=[old] * 10, simulated=[old], limits=limits)

    result = check_calibration(
        measured=[original] * 10, simulated=[original], limits=limits
    )
    assert result["buckets"][0]["workload_id"] == original["workload_id"]
