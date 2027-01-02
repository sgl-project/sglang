"""Compare the cost of serving the same trace in SGLang Simulator OFFLINE runs."""

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path


def _positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("expected a positive finite value")
    return value


def _read_run(directory, *, ttft_ms, tpot_ms):
    metrics = json.loads((directory / "metrics.json").read_text())
    duration = _positive(metrics["duration"])
    lengths = Counter()
    qualified = total_input = total_output = 0
    last_event = 0.0
    seen = set()
    with (directory / "request.jsonl").open() as requests:
        for line in requests:
            row = json.loads(line)
            rid = row["rid"]
            if not rid or rid in seen:
                raise ValueError(f"{directory}: missing or duplicate request ID {rid}")
            seen.add(rid)
            prompt, output = row["input_length"], row["output_length"]
            if not (
                isinstance(prompt, int)
                and prompt > 0
                and isinstance(output, int)
                and output > 0
            ):
                raise ValueError(f"{directory}: invalid token counts for {rid}")
            times = row["gen_token_latencies"]
            if len(times) != output or any(
                not math.isfinite(t) or t < 0 for t in times
            ):
                raise ValueError(f"{directory}: invalid token latencies for {rid}")

            # OFFLINE records TTFT followed by inter-token gaps in seconds.
            ttft = times[0] * 1000
            tpot = math.fsum(times[1:]) * 1000 / (output - 1) if output > 1 else 0
            qualified += ttft <= ttft_ms and tpot <= tpot_ms
            lengths[prompt, output] += 1
            total_input += prompt
            total_output += output
            last_event = max(last_event, _positive(row["last_event_time"]))

    if not (
        len(seen) == metrics["num_requests"] == metrics["completed"] > 0
        and total_input == metrics["total_input"]
        and total_output == metrics["total_output"]
        and math.isclose(duration, last_event)
    ):
        raise ValueError(f"{directory}: incomplete or mismatched OFFLINE files")
    return metrics, lengths, qualified


def compare(args):
    successes = args.successful_tasks
    if successes is not None and len(successes) != len(args.run):
        raise ValueError("supply one successful task count per run")
    if args.capacity_fraction > 1:
        raise ValueError("capacity fraction cannot exceed one")

    # Binary rounding at exact capacity can add an entire deployment.
    required_goodput = Fraction(str(args.target_goodput)) / Fraction(
        str(args.capacity_fraction)
    )
    results = []
    baseline_lengths = None
    for i, (directory, rate, size) in enumerate(args.run):
        hourly_cost, instances = _positive(rate), int(size)
        if instances < 1:
            raise ValueError("instances must be positive")
        metrics, lengths, qualified = _read_run(
            Path(directory), ttft_ms=args.ttft_ms, tpot_ms=args.tpot_ms
        )
        if baseline_lengths is None:
            baseline_lengths = lengths
        elif lengths != baseline_lengths:
            raise ValueError("runs have different input/output length distributions")

        tasks = successes[i] if successes is not None else None
        if tasks is not None and not 0 <= tasks <= metrics["completed"]:
            raise ValueError("expected at most one successful task per request")

        duration = metrics["duration"]
        cost = hourly_cost * duration / 3600
        goodput = qualified / duration
        copies = (
            math.ceil(required_goodput * Fraction(str(duration)) / qualified)
            if qualified
            else None
        )
        tokens = metrics["total_input"] + metrics["total_output"]
        report = {
            "directory": directory,
            "hourly_cost": hourly_cost,
            "instances": instances,
            "duration_s": duration,
            "completed": metrics["completed"],
            "prefix_cache_reused_ratio": metrics["prefix_cache_reused_ratio"],
            "slo_requests": qualified,
            "slo_goodput_rps": goodput,
            "successful_tasks": tasks,
            "run_cost": cost,
            "cost_per_million_tokens": cost * 1e6 / tokens,
            "cost_per_million_output_tokens": cost * 1e6 / metrics["total_output"],
            "cost_per_successful_task": cost / tasks if tasks else None,
            "cost_per_slo_request": cost / qualified if qualified else None,
            "required_deployments": copies,
            "required_instances": copies * instances if copies else None,
            "projected_fleet_cost": copies * hourly_cost * args.hours
            if copies
            else None,
        }
        if results:
            baseline = results[0]
            unit_margin = fleet_margin = None
            if baseline["required_deployments"] and copies:
                unit_ratio = goodput / baseline["slo_goodput_rps"]
                fleet_ratio = baseline["required_deployments"] / copies
                unit_margin = baseline["hourly_cost"] * unit_ratio - hourly_cost
                fleet_margin = baseline["hourly_cost"] * fleet_ratio - hourly_cost
            report["extra_hourly_cost_at_unit_break_even"] = unit_margin
            report["extra_hourly_cost_at_fleet_break_even"] = fleet_margin
        results.append(report)
    return {
        "ttft_ms": args.ttft_ms,
        "tpot_ms": args.tpot_ms,
        "target_goodput_rps": args.target_goodput,
        "capacity_fraction": args.capacity_fraction,
        "hours": args.hours,
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        required=True,
        metavar=("DIR", "HOURLY_COST", "INSTANCES"),
        help="OFFLINE directory, all-in hourly cost and instance count for the "
        "entire deployment. First run is the baseline.",
    )
    parser.add_argument("--ttft-ms", type=_positive, required=True)
    parser.add_argument("--tpot-ms", type=_positive, required=True)
    parser.add_argument(
        "--target-goodput",
        type=_positive,
        required=True,
        help="Required SLO-compliant requests/s.",
    )
    parser.add_argument(
        "--capacity-fraction",
        type=_positive,
        default=1.0,
        help="Fraction of observed goodput to budget per deployment.",
    )
    parser.add_argument(
        "--hours", type=_positive, default=1.0, help="Fleet planning horizon."
    )
    parser.add_argument(
        "--successful-tasks",
        type=int,
        nargs="+",
        help="Externally evaluated task successes, in run order.",
    )
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
