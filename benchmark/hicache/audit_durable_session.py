"""Freeze measured baseline data and audit a matching durable-session run."""

import argparse
import hashlib
import json
from pathlib import Path

from bench_durable_session import CASES, MODES, percentiles, summarize

RUN_FIELDS = {
    "base_python",
    "bootstrap_port",
    "capacity_only",
    "checkpoint_timeout",
    "deps",
    "file_storage_root",
    "modes",
    "output",
    "prefill_port",
    "prefill_url",
    "request_timeout",
    "startup_timeout",
}
FAULT_FIELDS = {"crash_restart", "publication_crash", "rank_state_miss"}


def read_json(path):
    return json.loads(path.read_text())


def read_config(run, origin):
    config = read_json(run / "configuration.json")
    if any(config.get(flag) for flag in FAULT_FIELDS):
        raise ValueError(f"{run} is a fault-injection run")
    verify_equal(origin["model"], str(Path(config["model"]).resolve()), "Model path")
    for role in ("writer", "reader", "prefill"):
        selected = config.get(f"{role}_gpus")
        devices = origin["devices"].get(role, [])
        gpu_ids = selected.split(",") if selected else []
        if len(gpu_ids) != len(devices) or any(
            gpu_id != str(device["index"])
            and not (gpu_id.startswith("GPU-") and device["uuid"].startswith(gpu_id))
            for gpu_id, device in zip(gpu_ids, devices)
        ):
            raise ValueError(f"{run} {role} devices differ from the capacity report")
    return {
        name: value
        for name, value in config.items()
        if name not in RUN_FIELDS | FAULT_FIELDS
    }


def provenance(revision, capacity, base_patch=None):
    report = read_json(capacity)
    result = {
        "base_revision": revision.read_text().strip(),
        "model": report["model"],
        "checkpoint_bytes": report["checkpoint_bytes"],
        "gpu_checkpoint_payload_bytes": report[
            "gpu_checkpoint_payload_bytes_per_worker"
        ],
        "devices": {
            role: [
                {
                    name: device[name]
                    for name in ("index", "uuid", "name", "total_bytes")
                }
                for device in worker["devices"]
            ]
            for role, worker in report["workers"].items()
        },
    }
    if base_patch is not None:
        result["base_patch_sha256"] = hashlib.sha256(base_patch.read_bytes()).hexdigest()
    return result


def read_complete_result(run, mode, samples):
    if mode not in read_json(run / "summary.json"):
        raise ValueError(f"{run}/{mode} has no completed summary")
    result = read_json(run / mode / "result.json")
    workload = result["workload"]
    if set(workload) != set(CASES) or any(
        len(rows) != samples for rows in workload.values()
    ):
        raise ValueError(f"{run}/{mode} has an incomplete workload")
    return result


def summarize_complete_result(result):
    workload = result["workload"]
    transcript = {
        case: [
            [
                row["id"],
                row["prompt"],
                row["suffix"],
                row["seed"]["output"],
                row["resume"]["output"],
            ]
            for row in rows
        ]
        for case, rows in workload.items()
    }
    encoded = json.dumps(transcript, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest(), summarize(result)


def read_mode(run, mode, samples):
    return summarize_complete_result(read_complete_result(run, mode, samples))


def timings(summary):
    return {
        case: {
            **{
                f"{metric}.{pct}": summary[case][metric][pct]
                for metric in ("ttft_ms", "ready_ms", "tpot_ms")
                for pct in ("p50", "p95", "p99")
            },
            "output_tokens_per_active_s": summary[case]["output_tokens_per_active_s"],
        }
        for case in CASES
    }


def verify_equal(expected, actual, label):
    if expected != actual:
        raise ValueError(f"{label} differs from the fixed baseline")


def active_seconds(bursts, side, turn):
    return sum(
        max(pair[side][turn]["end_s"] for pair in burst)
        - min(pair[side][turn]["start_s"] for pair in burst)
        for burst in bursts
    )


def matched_case_timings(before, after):
    pairs = list(zip(before, after, strict=True))
    for fixed, measured in pairs:
        for key in ("id", "prompt", "suffix"):
            verify_equal(fixed[key], measured[key], f"{fixed['id']} {key}")
    # The benchmark launches the rows in consecutive groups of two.
    bursts = [pairs[i : i + 2] for i in range(0, len(pairs), 2)]
    matching_inputs = [
        burst
        for burst in bursts
        if all(
            fixed["seed"]["output"] == measured["seed"]["output"]
            for fixed, measured in burst
        )
    ]
    matching_outputs = [
        burst
        for burst in matching_inputs
        if all(
            fixed["resume"]["output"] == measured["resume"]["output"]
            for fixed, measured in burst
        )
    ]
    tokens = sum(
        len(fixed["resume"]["output"])
        for burst in matching_outputs
        for fixed, _ in burst
    )
    before_resume = active_seconds(matching_outputs, 0, "resume")
    after_resume = active_seconds(matching_outputs, 1, "resume")
    if tokens and min(before_resume, after_resume) <= 0:
        raise ValueError("Matching outputs require positive active generation time")
    seed_increase = (
        active_seconds(matching_outputs, 1, "seed")
        - active_seconds(matching_outputs, 0, "seed")
    )
    return {
        "total_bursts": len(bursts),
        "matching_resume_inputs": {
            "bursts": len(matching_inputs),
            "requests": sum(map(len, matching_inputs)),
            "saved_per_request": {
                metric: percentiles(
                    [
                        fixed["resume"][metric] - measured["resume"][metric]
                        for burst in matching_inputs
                        for fixed, measured in burst
                    ]
                )
                for metric in ("ttft_ms", "ready_ms", "replay_tokens")
            },
        },
        "matching_resume_inputs_and_outputs": {
            "bursts": len(matching_outputs),
            "requests": sum(map(len, matching_outputs)),
            "output_tokens": tokens,
            "before_output_tokens_per_active_s": tokens / before_resume if tokens else None,
            "after_output_tokens_per_active_s": tokens / after_resume if tokens else None,
            "tpot_ms_saved": percentiles(
                [
                    fixed["resume"]["tpot_ms"] - measured["resume"]["tpot_ms"]
                    for burst in matching_outputs
                    for fixed, measured in burst
                ]
            ),
            "seed_active_time_increase_ms": 1000 * seed_increase,
            "resume_active_time_saved_ms": 1000 * (before_resume - after_resume),
            "net_active_time_saved_ms": 1000
            * (before_resume - after_resume - seed_increase),
        },
    }


def matched_mode_timings(raw):
    return {
        f"{left}_to_{right}": {
            case: matched_case_timings(
                raw[left]["workload"][case], raw[right]["workload"][case]
            )
            for case in CASES
        }
        for left, right in (
            ("base", "disabled"),
            ("base", "facts"),
            ("facts", "checkpoint"),
        )
    }


def freeze(runs, origin):
    if len({run.resolve() for run in runs}) != len(runs) or len(runs) < 2:
        raise ValueError("Provide at least two distinct fixed-base runs")
    config = read_config(runs[0], origin)
    transcript, summary = read_mode(runs[0], "base", config["samples"])
    measured = [timings(summary)]
    for run in runs[1:]:
        verify_equal(config, read_config(run, origin), f"{run} configuration")
        digest, summary = read_mode(run, "base", config["samples"])
        verify_equal(transcript, digest, f"{run} transcript")
        measured.append(timings(summary))
    observed = {}
    for case in CASES:
        observed[case] = {}
        for metric in measured[0][case]:
            values = [repeat[case][metric] for repeat in measured]
            observed[case][metric] = [min(values), max(values)]
    return {
        "provenance": origin,
        "configuration": config,
        "transcript": transcript,
        "repeat_timing": measured,
        "observed_bounds": observed,
    }


def compare(run, baseline, origin):
    verify_equal(baseline["provenance"], origin, "Checkpoint, GPU groups, or revision")
    config = read_config(run, origin)
    verify_equal(baseline["configuration"], config, "Benchmark configuration")
    summaries = {}
    raw = {}
    for mode in MODES:
        raw[mode] = read_complete_result(run, mode, config["samples"])
        digest, summary = summarize_complete_result(raw[mode])
        verify_equal(baseline["transcript"], digest, f"{mode} transcript")
        summaries[mode] = summary

    bounds = baseline["observed_bounds"]
    outside = {
        mode: {
            case: {
                metric: value
                for metric, value in case_timings.items()
                if not bounds[case][metric][0] <= value <= bounds[case][metric][1]
            }
            for case, case_timings in timings(summaries[mode]).items()
        }
        for mode in ("base", "disabled")
    }
    return {
        "provenance": origin,
        "configuration": config,
        "transcript": baseline["transcript"],
        "observed_baseline_bounds": bounds,
        "outside_observed_bounds": outside,
        "comparison": summaries,
        "matched_mode_timings": matched_mode_timings(raw),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--capacity", type=Path, required=True)
    parser.add_argument(
        "--base-patch",
        type=Path,
        help="Record a shared prerequisite patch applied to the fixed base and candidate",
    )
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze").add_argument("run", type=Path, nargs="+")
    comparison = stages.add_parser("compare")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        origin = provenance(args.revision, args.capacity, args.base_patch)
        if args.stage == "freeze":
            report = freeze(args.run, origin)
        else:
            report = compare(args.run, read_json(args.baseline), origin)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
