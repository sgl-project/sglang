"""All-reduce tuner: several rounds of every backend, then the champion tables. It does not start a server and does not
load a model.

    python -m sglang.auto_tune.all_reduce_tuner --devices 0,1,2,3,4,5,6,7 --sizes 16384 65536 1048576 \\
        --n-rounds 3 --raw-results-dir raw_results --output-dir tune_out

This is a plain Python process, not a torchrun one. It

  1. runs ``round`` (the scan, then one torchrun per mode and backend, see there) ``--n-rounds`` times, each time with
     its own seed from ``--seeds``, so every pass takes a new random order of the backends,
  2. with ``--output-dir``, summarizes the raw results into the champion tables (``summary_round``).

Whatever a backend inherits from the one before it, such as GPU clocks, heat or leftover workspaces, falls on a
different neighbour each time. A backend that hangs or crashes costs only its own torchrun (``--run-timeout``). The
failures are listed at the end and the exit code is 1. Without ``--output-dir``, summarize afterwards:

    python -m sglang.auto_tune.summary_round raw_results --output-dir tune_out
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
from typing import List, Optional

from sglang.auto_tune.round import (
    add_round_arguments,
    parse_checked,
    report_failures,
    resolve_round,
    run_round,
)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Time every all-reduce backend per message size, eagerly and inside a CUDA graph, in several "
        "rounds with the backend order shuffled, write the raw per-call results and optionally the champions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
example:
  python -m sglang.auto_tune.all_reduce_tuner --devices 0,1,2,3,4,5,6,7 --qr-quant INT4 --n-rounds 3 \\
      --modes eager graph --raw-results-dir raw_results --output-dir tune_out \\
      --sizes 16384 65536 131072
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
        help="Summarize the raw results into summary_<mode>.csv and champions_<mode>.csv here once the rounds are "
        "done. Default: no summary.",
    )
    parser.add_argument(
        "--allow-lossy",
        action="store_true",
        help="With --output-dir: let lossy backends compete for the champion.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_checked(create_parser(), argv)
    if args.n_rounds < 1:
        sys.exit("--n-rounds must be at least 1")
    if args.seeds is not None and len(args.seeds) != args.n_rounds:
        sys.exit(
            f"--seeds needs one seed per round: {args.n_rounds}, got {len(args.seeds)}"
        )
    names, devices = resolve_round(args)
    seeds = args.seeds or [
        random.SystemRandom().randrange(2**32) for _ in range(args.n_rounds)
    ]
    print(
        f"\n{len(names)} backends, {args.n_rounds} rounds, {args.n_iter} timed calls per size, modes "
        f"{', '.join(args.modes)}, GPUs {','.join(devices)} (TP{len(devices)}), seeds {' '.join(map(str, seeds))}",
        flush=True,
    )

    failures: List[str] = []
    for round_, seed in enumerate(seeds):
        failures += run_round(args, names, devices, round_, seed)

    summarize = [
        sys.executable, "-m", "sglang.auto_tune.summary_round", args.raw_results_dir,
        "--output-dir", args.output_dir or "<dir>",
        *(["--allow-lossy"] if args.allow_lossy else []),
    ]  # fmt: skip
    if args.output_dir:
        print(f"\nSummarizing into {args.output_dir}", flush=True)
        if subprocess.run(summarize).returncode:
            failures.append("the summary failed")
    else:
        print(f"\nRaw results are under {args.raw_results_dir}. Summarize them with:")
        print("  " + " ".join(["python", *summarize[1:]]))
    report_failures(failures)


if __name__ == "__main__":
    main()
