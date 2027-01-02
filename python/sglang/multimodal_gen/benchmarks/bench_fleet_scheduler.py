# SPDX-License-Identifier: Apache-2.0
"""Compare FIFO, EDF, and buffer-aware multi-robot action fleet scheduling.

Runs a reproducible multi-robot arrival trace with heterogeneous action step
counts and robot buffer budgets through the production ``select_fleet_batch``
and ``GpuTimePredictor`` implementations, reporting underrun rate and slack
percentiles for FIFO, EDF, and buffer-aware scheduling on identical inputs.
"""

from __future__ import annotations

import argparse
import json
import math

import msgspec
import numpy as np

from sglang.multimodal_gen.runtime.vla.fleet_scheduler.policy import (
    ActionFleetSchedulingPolicy,
    FleetCandidate,
    select_fleet_batch,
)
from sglang.multimodal_gen.runtime.vla.fleet_scheduler.predictor import GpuTimePredictor


class RobotJob(msgspec.Struct, frozen=True):
    job_id: int
    robot_id: int
    arrival_s: float
    num_steps: int
    buffer_remaining_ms: float
    signature: str


def generate_fleet_trace(
    *,
    num_jobs: int = 400,
    seed: int = 42,
    mean_interarrival_ms: float = 42.0,
) -> list[RobotJob]:
    """Generate a mixed-fleet trace of fast-step and heavy-step robot policies.

    Heavy-step robots (10 denoise steps, ~72ms GPU) arrive with 115-165ms of
    buffered actions; light-step robots (2 denoise steps, ~18ms GPU) arrive with
    90-140ms of buffered actions. Both share one server GPU.
    """
    rng = np.random.default_rng(seed)
    jobs: list[RobotJob] = []
    t_s = 0.0
    for idx in range(num_jobs):
        t_s += float(rng.exponential(mean_interarrival_ms)) / 1000.0
        heavy = bool(rng.random() < 0.45)
        steps = 10 if heavy else 2
        buf_ms = (
            float(rng.uniform(115.0, 165.0))
            if heavy
            else float(rng.uniform(90.0, 140.0))
        )
        jobs.append(
            RobotJob(
                job_id=idx,
                robot_id=idx % 12,
                arrival_s=t_s,
                num_steps=steps,
                buffer_remaining_ms=buf_ms,
                signature=f"steps_{steps}",
            )
        )
    return jobs


def _true_gpu_ms(batch_size: int, num_steps: int) -> float:
    base = 10.0 + 6.2 * num_steps
    return base * (1.0 + 0.35 * (batch_size - 1))


def simulate_policy(
    jobs: list[RobotJob],
    *,
    policy: ActionFleetSchedulingPolicy,
    max_batch_size: int = 4,
    drop_expired: bool = False,
) -> dict[str, float | int | str]:
    predictor = GpuTimePredictor(initial_ms=50.0, ema_alpha=0.25, batch_slope=0.35)
    # Warm the predictor with one observation of each policy profile.
    predictor.observe(1, 2, _true_gpu_ms(1, 2))
    predictor.observe(1, 10, _true_gpu_ms(1, 10))

    pending_idx = 0
    queue: list[RobotJob] = []
    now_s = 0.0
    slacks_ms: list[float] = []
    underruns = 0
    dropped = 0
    batches = 0

    while pending_idx < len(jobs) or queue:
        if not queue:
            now_s = max(now_s, jobs[pending_idx].arrival_s)
        while pending_idx < len(jobs) and jobs[pending_idx].arrival_s <= now_s:
            queue.append(jobs[pending_idx])
            pending_idx += 1

        cands = [
            FleetCandidate(
                queue_index=i,
                arrival_s=job.arrival_s,
                sequence=job.job_id,
                num_inference_steps=job.num_steps,
                buffer_remaining_ms=job.buffer_remaining_ms,
            )
            for i, job in enumerate(queue)
        ]
        dec = select_fleet_batch(
            cands,
            now_s=now_s,
            policy=policy,
            predictor=predictor,
            drop_expired=drop_expired,
            dynamic_batching_enabled=max_batch_size > 1,
            max_batch_size=max_batch_size,
            can_batch=lambda i, j: queue[i].signature == queue[j].signature,
        )
        dropped += len(dec.expired_indices)
        underruns += len(dec.expired_indices)
        batch_jobs = [queue[i] for i in dec.selected_indices]
        for i in sorted(
            set(dec.selected_indices) | set(dec.expired_indices), reverse=True
        ):
            del queue[i]

        if not batch_jobs:
            continue

        batches += 1
        steps = max(j.num_steps for j in batch_jobs)
        gpu_ms = _true_gpu_ms(len(batch_jobs), steps)
        finish_s = now_s + gpu_ms / 1000.0
        predictor.observe(len(batch_jobs), steps, gpu_ms)
        for job in batch_jobs:
            total_ms = (finish_s - job.arrival_s) * 1000.0
            slack = job.buffer_remaining_ms - total_ms
            slacks_ms.append(slack)
            if slack < 0.0:
                underruns += 1
        now_s = finish_s

    arr = np.asarray(slacks_ms, dtype=np.float64)
    return {
        "policy": policy,
        "jobs": len(jobs),
        "batches": batches,
        "underruns": underruns,
        "underrun_rate_pct": round(100.0 * underruns / max(1, len(jobs)), 2),
        "dropped": dropped,
        "p05_slack_ms": (
            round(float(np.percentile(arr, 5)), 2) if len(arr) else math.nan
        ),
        "p50_slack_ms": (
            round(float(np.percentile(arr, 50)), 2) if len(arr) else math.nan
        ),
        "min_slack_ms": round(float(arr.min()), 2) if len(arr) else math.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-jobs", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mean-interarrival-ms", type=float, default=42.0)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--drop-expired", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    jobs = generate_fleet_trace(
        num_jobs=args.num_jobs,
        seed=args.seed,
        mean_interarrival_ms=args.mean_interarrival_ms,
    )
    rows = [
        simulate_policy(
            jobs,
            policy=p,
            max_batch_size=args.max_batch_size,
            drop_expired=args.drop_expired,
        )
        for p in ("fifo", "edf", "buffer_aware")
    ]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(
        f"{'policy':<14s} {'underruns':>10s} {'rate%':>8s} {'p05_slack':>10s} "
        f"{'p50_slack':>10s} {'min_slack':>10s} {'batches':>8s}"
    )
    for r in rows:
        print(
            f"{r['policy']:<14s} {r['underruns']:>10d} {r['underrun_rate_pct']:>8.2f} "
            f"{r['p05_slack_ms']:>10.2f} {r['p50_slack_ms']:>10.2f} "
            f"{r['min_slack_ms']:>10.2f} {r['batches']:>8d}"
        )


if __name__ == "__main__":
    main()
