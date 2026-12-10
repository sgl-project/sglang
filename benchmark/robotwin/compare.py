# SPDX-License-Identifier: Apache-2.0
"""Paired closed-loop gate between two eval_robotwin.py runs.

A run directory holds run.json (with the client's noise_seed) and
results/*.jsonl, one record per episode with task, seed, instruction and
success; runs of other clients in this layout compare the same way.
Episodes are matched by (task, seed). The gate passes when the lower
bound of the confidence interval of the success-rate difference (candidate
minus baseline) stays above -margin, and exits non-zero otherwise.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _load_run(run_dir: Path) -> tuple[dict, dict]:
    config = json.loads((run_dir / "run.json").read_text())
    episodes = {}
    for path in sorted((run_dir / "results").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            episodes[(record["task"], record["seed"])] = record
    return config, episodes


def _pair_runs(
    baseline_dir: Path, candidate_dir: Path, *, run: int
) -> tuple[list[tuple], bool]:
    """(task, run, baseline success, candidate success) per episode, and whether noise matched."""
    baseline_config, baseline = _load_run(baseline_dir)
    candidate_config, candidate = _load_run(candidate_dir)
    if baseline.keys() != candidate.keys():
        unmatched = sorted(baseline.keys() ^ candidate.keys())
        raise SystemExit(
            f"{baseline_dir} and {candidate_dir} differ in {len(unmatched)} episodes, "
            f"e.g. {unmatched[:3]}; finish both runs on the same episodes"
        )
    pairs = []
    for key in sorted(baseline):
        if baseline[key]["instruction"] != candidate[key]["instruction"]:
            raise SystemExit(f"episode {key} ran with different instructions")
        pairs.append((key[0], run, baseline[key]["success"], candidate[key]["success"]))
    same_noise = baseline_config["noise_seed"] == candidate_config["noise_seed"]
    return pairs, same_noise


def _mcnemar_exact(lost: int, gained: int) -> float:
    """Two-sided exact McNemar p-value on the discordant pairs."""
    discordant = lost + gained
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(lost, gained) + 1))
    return min(1.0, 2 * tail / 2**discordant)


def _bootstrap_interval(
    pairs: list[tuple], *, confidence: float, resamples: int, seed: int
) -> tuple[float, float]:
    """Percentile interval of the mean paired difference.

    Episodes are resampled within each task of each run pair: the tasks are the
    benchmark's fixed set, not a sample.
    """
    rng = np.random.default_rng(seed)
    totals = np.zeros(resamples)
    for stratum in sorted({(task, run) for task, run, _, _ in pairs}):
        differences = np.array(
            [
                int(cand) - int(base)
                for task, run, base, cand in pairs
                if (task, run) == stratum
            ]
        )
        picks = rng.integers(0, len(differences), size=(resamples, len(differences)))
        totals += differences[picks].sum(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(totals / len(pairs), [tail, 1 - tail])
    return float(low), float(high)


def _task_rows(pairs: list[tuple]) -> list[dict]:
    rows = []
    for task in sorted({task for task, _, _, _ in pairs}):
        outcomes = [(base, cand) for name, _, base, cand in pairs if name == task]
        rows.append(
            {
                "task": task,
                "episodes": len(outcomes),
                "baseline": sum(base for base, _ in outcomes),
                "candidate": sum(cand for _, cand in outcomes),
                "lost": sum(base and not cand for base, cand in outcomes),
                "gained": sum(cand and not base for base, cand in outcomes),
            }
        )
    return rows


def _verdict(*, low: float, high: float, margin: float) -> str:
    if low >= -margin:
        return "PASS"
    if high < 0:
        return "FAIL (regression: the whole interval is below zero)"
    return "FAIL (inconclusive: the interval reaches below the margin; add episodes)"


def _report(
    pairs: list[tuple],
    *,
    same_noise: bool,
    margin_pp: float,
    confidence: float,
    resamples: int,
    seed: int,
) -> dict:
    rows = _task_rows(pairs)
    episodes = len(pairs)
    baseline = sum(row["baseline"] for row in rows)
    candidate = sum(row["candidate"] for row in rows)
    lost = sum(row["lost"] for row in rows)
    gained = sum(row["gained"] for row in rows)
    low, high = _bootstrap_interval(
        pairs, confidence=confidence, resamples=resamples, seed=seed
    )
    margin = margin_pp / 100
    return {
        "episodes": episodes,
        "tasks": len(rows),
        "same_initial_noise": same_noise,
        "baseline_success": baseline / episodes,
        "candidate_success": candidate / episodes,
        "difference": (candidate - baseline) / episodes,
        "confidence": confidence,
        "interval": [low, high],
        "lost": lost,
        "gained": gained,
        "mcnemar_p": _mcnemar_exact(lost, gained),
        "margin": margin,
        "verdict": _verdict(low=low, high=high, margin=margin),
        "per_task": rows,
    }


def _print_report(report: dict) -> None:
    print(f"{'task':32s} {'base':>9s} {'cand':>9s} {'lost':>5s} {'gained':>6s}")
    for row in report["per_task"]:
        if row["lost"] or row["gained"]:
            base = f"{row['baseline']}/{row['episodes']}"
            cand = f"{row['candidate']}/{row['episodes']}"
            print(
                f"{row['task']:32s} {base:>9s} {cand:>9s} "
                f"{row['lost']:5d} {row['gained']:6d}"
            )
    low, high = report["interval"]
    print(
        f"\n{report['episodes']} paired episodes over {report['tasks']} tasks, "
        f"initial noise {'matched' if report['same_initial_noise'] else 'independent'}"
    )
    print(
        f"baseline {100 * report['baseline_success']:.1f}%  "
        f"candidate {100 * report['candidate_success']:.1f}%  "
        f"difference {100 * report['difference']:+.1f} pp "
        f"({100 * report['confidence']:.0f}% CI {100 * low:+.1f} to {100 * high:+.1f})"
    )
    print(
        f"discordant episodes: {report['lost']} lost, {report['gained']} gained "
        f"(exact McNemar p = {report['mcnemar_p']:.3g})"
    )
    print(f"gate (margin {100 * report['margin']:.1f} pp): {report['verdict']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--candidate",
        type=Path,
        nargs="+",
        required=True,
        help="Run directories, paired with --baseline in order and pooled",
    )
    parser.add_argument(
        "--margin-pp",
        type=float,
        default=3.0,
        help="Tolerated success-rate drop in percentage points",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap seed")
    parser.add_argument("--json", type=Path, help="Also write the report as JSON")
    args = parser.parse_args()
    if len(args.baseline) != len(args.candidate):
        parser.error("--baseline and --candidate need the same number of runs")

    pairs, same_noise = [], True
    for run, (baseline_dir, candidate_dir) in enumerate(
        zip(args.baseline, args.candidate, strict=True)
    ):
        run_pairs, run_same_noise = _pair_runs(baseline_dir, candidate_dir, run=run)
        pairs += run_pairs
        same_noise = same_noise and run_same_noise
    report = _report(
        pairs,
        same_noise=same_noise,
        margin_pp=args.margin_pp,
        confidence=args.confidence,
        resamples=args.resamples,
        seed=args.seed,
    )
    _print_report(report)
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=1) + "\n")
    raise SystemExit(0 if report["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
