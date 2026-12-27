"""Check one fixed simulation against repeated serving benchmarks per workload."""

import argparse
import json
import math
from collections.abc import Iterable
from pathlib import Path
from statistics import median

from scipy.stats import binom

_METRICS = {
    f"{stat}_{kind}_ms"
    for stat in ("mean", "median", "p90", "p95", "p99")
    for kind in ("ttft", "tpot", "e2e_latency")
} | {"request_throughput", "output_throughput"}


def _number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _bucket(row: dict) -> tuple:
    for field in ("tag", "dataset_name", "backend"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"Expected a nonempty {field}")
    rate = row["request_rate"]
    if rate == math.inf:
        rate = "inf"
    if rate not in ("trace", "inf") and not (_number(rate) and rate > 0):
        raise ValueError("Invalid request_rate")
    cap = row["max_concurrency"]
    if cap is not None and (type(cap) is not int or cap <= 0):
        raise ValueError("Invalid max_concurrency")
    return row["tag"], row["dataset_name"], rate, cap


def _shape(row: dict) -> tuple:
    count = row["completed"]
    inputs, outputs = row["input_lens"], row["output_lens"]
    errors = row["errors"]
    if not (
        type(count) is int
        and all(isinstance(seq, list) for seq in (inputs, outputs, errors))
        and len(inputs) == len(outputs) == len(errors) == count > 0
        and all(error == "" for error in errors)
        and all(type(n) is int and n > 0 for n in inputs)
        and all(type(n) is int and n > 0 for n in outputs)
        and row.get("total_input_vision_tokens", 0) in (0, -1)
        and type(row["total_input_tokens"]) is int
        and type(row["total_output_tokens"]) is int
        and sum(inputs) == row["total_input_tokens"]
        and sum(outputs) == row["total_output_tokens"]
    ):
        raise ValueError(f"Incomplete or inconsistent run for {row['tag']}")
    identity = row.get("workload_id")
    if not isinstance(identity, str) or not identity.strip():
        raise ValueError(
            "Missing workload_id. Regenerate both detailed reports from text requests"
        )
    return row["backend"], inputs, outputs, identity


def _value(row: dict, metric: str) -> float:
    value = row[metric]
    # Unsupported simulator fields use -1. Non-streaming TTFT can be zero.
    if not _number(value) or value <= 0:
        raise ValueError(f"Expected positive finite {metric} for {row['tag']}")
    return value


def _compare(*, prediction: float, samples: list, limit: float, tail: float) -> dict:
    ordered = sorted(samples)
    center = median(ordered)
    result = {
        "prediction": prediction,
        "measured_median": center,
        "relative_error": (prediction - center) / center,
        "measured_interval": None,
        "relative_error_interval": None,
        "decision": "inconclusive",
    }

    # The number of independent runs below the population median is Bin(n, 1/2)
    # for continuous observations. Ties make the coverage conservative.
    n = len(ordered)
    rank = int(binom.ppf(tail, n, 0.5))
    if binom.cdf(rank, n, 0.5) <= tail:
        rank += 1
    if rank == 0:
        return result

    low, high = ordered[rank - 1], ordered[-rank]
    # Relative error decreases as the measured reference increases.
    left = (prediction - high) / high
    right = (prediction - low) / low
    result["measured_interval"] = [low, high]
    result["relative_error_interval"] = [left, right]
    if left >= -limit and right <= limit:
        result["decision"] = "pass"
    elif right < -limit or left > limit:
        result["decision"] = "fail"
    return result


def check_calibration(
    *,
    measured: Iterable[dict],
    simulated: Iterable[dict],
    limits: dict[str, float],
    confidence: float = 0.95,
) -> dict:
    """Compare server_traffic --output-details rows at simultaneous confidence."""
    if not limits:
        raise ValueError("Supply at least one relative error limit")
    if not _number(confidence) or not 0 < confidence < 1:
        raise ValueError("Confidence must be strictly between zero and one")
    for metric, limit in limits.items():
        if metric not in _METRICS or not _number(limit) or limit < 0:
            raise ValueError(f"Invalid metric or relative error limit: {metric}")

    predictions, shapes, observations = {}, {}, {}
    for row in simulated:
        key = _bucket(row)
        if key in predictions:
            raise ValueError(f"Expected one fixed prediction per bucket: {key}")
        shapes[key] = _shape(row)
        predictions[key] = {name: _value(row, name) for name in limits}
        observations[key] = {name: [] for name in limits}

    if not predictions:
        raise ValueError("No simulated runs")
    for row in measured:
        key = _bucket(row)
        if key not in shapes or _shape(row) != shapes[key]:
            raise ValueError(
                f"Unmatched workload, workload_id or request lengths: {key}"
            )
        for name in limits:
            observations[key][name].append(_value(row, name))

    # Bonferroni controls joint coverage even when latency and throughput covary.
    tail = (1 - confidence) / (2 * len(predictions) * len(limits))
    total = sum(len(shape[1]) for shape in shapes.values())
    summary = dict.fromkeys(limits, 0.0)
    decisions = set()
    buckets = []
    for key, prediction in predictions.items():
        runs = len(observations[key][next(iter(limits))])
        if not runs:
            raise ValueError(f"No measurements for {key}")
        count = len(shapes[key][1])
        weight = count / total
        metrics = {}
        for name, limit in limits.items():
            result = _compare(
                prediction=prediction[name],
                samples=observations[key][name],
                limit=limit,
                tail=tail,
            )
            metrics[name] = result
            summary[name] += weight * abs(result["relative_error"])
            decisions.add(result["decision"])
        tag, dataset, rate, concurrency = key
        buckets.append(
            {
                "tag": tag,
                "workload_id": shapes[key][3],
                "dataset_name": dataset,
                "request_rate": rate,
                "max_concurrency": concurrency,
                "requests": count,
                "weight": weight,
                "measured_runs": runs,
                "metrics": metrics,
            }
        )
    return {
        "decision": next(d for d in ("fail", "inconclusive", "pass") if d in decisions),
        "confidence": confidence,
        "limits": limits,
        "request_weighted_absolute_relative_error": summary,
        "buckets": buckets,
    }


def _rows(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured", required=True, type=Path)
    parser.add_argument("--simulated", required=True, type=Path)
    parser.add_argument(
        "--limit", required=True, action="append", metavar="METRIC=RATIO"
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args()
    try:
        limits = {}
        for spec in args.limit:
            name, value = spec.split("=", 1)
            if name in limits:
                raise ValueError(f"Duplicate limit for {name}")
            limits[name] = float(value)
        report = check_calibration(
            measured=_rows(args.measured),
            simulated=_rows(args.simulated),
            limits=limits,
            confidence=args.confidence,
        )
        print(json.dumps(report, allow_nan=False))
    except (KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
        parser.error(f"{exc}. Use matched server_traffic --output-details JSONL files")
    return {"pass": 0, "fail": 1, "inconclusive": 3}[report["decision"]]


if __name__ == "__main__":
    raise SystemExit(main())
