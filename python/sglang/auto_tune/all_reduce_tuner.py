"""All-reduce tuner: several rounds of every backend, then the champion tables. It does not start a server and does not
load a model.

    python -m sglang.auto_tune.all_reduce_tuner --devices 0,1,2,3,4,5,6,7 --sizes 16384 65536 1048576 \\
        --n-rounds 3 --output-dir tune_out

This is a plain Python process, not a torchrun one. It

  1. makes the directory of this sweep, ``--output-dir`` with the time it started, and roots everything the sweep
     writes in it (``_sweep_directory``),
  2. runs ``round`` (the scan, then one torchrun per mode and backend, see there) ``--n-rounds`` times, each time with
     its own seed from ``--seeds``, so every pass takes a new random order of the backends,
  3. summarizes the raw results into the champion tables (``summary_round``).

Whatever a backend inherits from the one before it, such as GPU clocks, heat or leftover workspaces, falls on a
different neighbour each time. A backend that hangs or crashes costs only its own torchrun (``--run-timeout``). The
failures are listed at the end and the exit code is 1.
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from sglang.auto_tune.round import (
    add_round_arguments,
    check_supported_architecture,
    parse_checked,
    report_failures,
    resolve_round,
    run_round,
)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Time every all-reduce backend per message size, eagerly and inside a CUDA graph, in several "
        "rounds with the backend order shuffled, and write the raw per-call results and the champions into one "
        "directory of this sweep.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
example:
  python -m sglang.auto_tune.all_reduce_tuner --devices 0,1,2,3,4,5,6,7 --qr-quant INT4 --n-rounds 3 \\
      --modes eager graph --output-dir tune_out --sizes 16384 65536 131072
""",
    )
    add_round_arguments(parser)
    parser.add_argument(
        "--n-rounds",
        type=int,
        default=3,
        help="How many times every backend is timed. Every pass of a round takes a new random permutation of the "
        "backends. Default 3.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="One seed per round, to repeat a schedule. Default: random, and the seeds used are printed.",
    )
    parser.add_argument(
        "--output-dir",
        default="all_reduce_tune",
        help="The directory of this sweep, with the time it started added to the name. Everything the sweep writes "
        "goes inside it: the raw results of every run under --raw-results-dir, their stacks and bug reports, and "
        "summary_<mode>.csv and summary_<mode>.json at the end, so --raw-results-dir and --stack-dir name places "
        "inside it and cannot be absolute. Default all_reduce_tune.",
    )
    parser.add_argument(
        "--allow-lossy",
        action="store_true",
        help="Let lossy backends compete for the champion in the summary.",
    )
    return parser


def _sweep_directory(args: argparse.Namespace) -> Path:
    """Make the directory of this sweep, ``--output-dir`` with the time it started, and root the run in it.

    Everything the sweep writes goes inside: the raw results of every worker with their notes, stacks and bug
    reports, and the champion tables at the end. ``--raw-results-dir`` and ``--stack-dir`` name places inside it, so
    an absolute one, which would scatter the sweep, is refused. The directory is new, so no later summary can pool
    two sweeps that were never meant to be compared.
    """
    for option, value in (
        ("--raw-results-dir", args.raw_results_dir),
        ("--stack-dir", args.stack_dir),
    ):
        if Path(value).is_absolute():
            sys.exit(
                f"{option} names a place inside --output-dir, so it cannot be absolute: {value}"
            )
    sweep = Path(f"{args.output_dir}_{time.strftime('%Y%m%dT%H%M%S')}")
    try:
        sweep.mkdir(parents=True)
    except FileExistsError:
        sys.exit(
            f"{sweep} exists already, and a sweep writes into a directory of its own"
        )
    args.raw_results_dir = str(sweep / args.raw_results_dir)
    args.stack_dir = str(sweep / args.stack_dir)
    return sweep


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_checked(create_parser(), argv)
    check_supported_architecture()
    if args.n_rounds < 1:
        sys.exit("--n-rounds must be at least 1")
    if args.seeds is not None and len(args.seeds) != args.n_rounds:
        sys.exit(
            f"--seeds needs one seed per round: {args.n_rounds}, got {len(args.seeds)}"
        )
    # Before the scan: its own notes about the classes it did not plan belong to this sweep too.
    sweep = _sweep_directory(args)
    names, devices = resolve_round(args)
    seeds = args.seeds or [
        random.SystemRandom().randrange(2**32) for _ in range(args.n_rounds)
    ]
    print(
        f"\n{len(names)} backends, {args.n_rounds} rounds, {args.n_iter} timed calls per size, modes "
        f"{', '.join(args.modes)}, GPUs {','.join(devices)} (TP{len(devices)}), seeds {' '.join(map(str, seeds))}, "
        f"writing to {sweep}",
        flush=True,
    )

    failures: List[str] = []
    for round_, seed in enumerate(seeds):
        failures += run_round(args, names, devices, round_, seed)

    summarize = [
        sys.executable, "-m", "sglang.auto_tune.summary_round", args.raw_results_dir,
        "--output-dir", str(sweep),
        *(["--allow-lossy"] if args.allow_lossy else []),
    ]  # fmt: skip
    print(f"\nSummarizing into {sweep}", flush=True)
    if subprocess.run(summarize).returncode:
        failures.append("the summary failed")
    report_failures(failures)


if __name__ == "__main__":
    main()
