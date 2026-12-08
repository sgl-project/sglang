"""All-reduce tuner launcher. It does not start a server and does not load a model.

    python -m sglang.auto_tune.run_allreduce --tp 8 --sizes 16384 65536 1048576 --runs 3 \
        --raw-results-dir raw_results

This is a plain Python process, not a torchrun one. It

  1. scans the AITER and SGLang trees for the communicators the tuner can build (source files only, no GPU),
  2. for every run, every mode and every backend starts ``torchrun -m sglang.auto_tune.timed_benchmark`` on the
     ``--tp`` GPUs, which times that one backend and writes its raw CSV (see ``raw_results``).

The runs are the same sweep started at a different backend each time: run ``r`` takes the scanned order rotated by
``r`` places (A B C, then B C A, then C A B). Whatever a backend inherits from the one before it, such as GPU clocks,
heat or leftover workspaces, then falls on a different neighbour each time, and the summary pools the runs.

Each timed_benchmark process is a fresh torchrun session, so a backend that hangs or crashes costs only its own run:
``--run-timeout`` kills it and the sweep goes on. The runs that failed are listed at the end and the exit code is 1.

Then summarize:

    python -m sglang.auto_tune.summarize_allreduce raw_results --output-dir tune_out
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from typing import Iterator, List, Optional, Sequence, Tuple

from sglang.auto_tune.allreduce_tuner import (
    DEFAULT_NUM_WARMUP,
    MODES,
    add_scan_arguments,
    plan_scanned_backends,
    scan_cli_args,
    scan_kwargs,
)

_STACK_PERIOD_S = 20
_RUN_TIMEOUT_S = 900


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Time every all-reduce backend per message size, eagerly and inside a CUDA graph, in several "
        "runs with the backend order rotated, and write the raw per-iteration results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
example:
  python -m sglang.auto_tune.run_allreduce --tp 8 --qr-quant INT4 --runs 3 \\
      --modes eager graph --raw-results-dir raw_results \\
      --sizes 16384 65536 131072
""",
    )
    parser.add_argument("--tp", "--tp-size", dest="tp_size", type=int, required=True)
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        required=True,
        help="Message sizes in bytes. Each is timed as a bf16 tensor.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="eager: calls launched from Python, for SGLANG_TUNED_EAGER_CONFIG. graph: calls captured into a CUDA "
        "graph, for SGLANG_TUNED_GRAPH_CONFIG. Default both.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="How many times the whole sweep is run. Run r starts the backend order at place r (cyclic rotation). "
        "Default 3.",
    )
    parser.add_argument(
        "--ingraph-calls",
        type=int,
        default=10,
        help="Graph mode: all-reduces captured back to back in one graph. Default 10.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_NUM_WARMUP,
        help=f"Untimed calls (eager) or replays (graph) before each timed loop. Default {DEFAULT_NUM_WARMUP}.",
    )
    parser.add_argument("--iters-small", type=int, default=50, help="Timed iterations for sizes <= 1MB. Default 50.")
    parser.add_argument("--iters-large", type=int, default=20, help="Timed iterations for sizes > 1MB. Default 20.")
    parser.add_argument(
        "--raw-results-dir",
        default="raw_results",
        help="Raw CSVs go to <dir>/<backend>_<mode>/<backend>_<timestamp>.csv. Default raw_results.",
    )
    parser.add_argument(
        "--run-timeout",
        type=float,
        default=_RUN_TIMEOUT_S,
        help=f"Seconds one backend's torchrun may take before it is killed, with its workers. Default {_RUN_TIMEOUT_S}. "
        "0 waits forever.",
    )
    parser.add_argument(
        "--timeout",
        dest="stack_period_s",
        type=float,
        default=_STACK_PERIOD_S,
        help="Seconds of no progress before a timed_benchmark process dumps every rank's stack, repeating. "
        f"Default {_STACK_PERIOD_S}. 0 turns the dumps off.",
    )
    add_scan_arguments(parser)
    return parser


def rotated(names: Sequence[str], run: int) -> List[str]:
    """``names`` as run ``run`` times them: cyclically rotated left by ``run`` places."""
    shift = run % len(names)
    return list(names[shift:]) + list(names[:shift])


def schedule(names: Sequence[str], modes: Sequence[str], runs: int) -> Iterator[Tuple[int, str, str]]:
    """(run, mode, backend) in the order they are started: a run finishes all its modes before the next one starts."""
    for run in range(runs):
        for mode in modes:
            for name in rotated(names, run):
                yield run, mode, name


def benchmark_command(args: argparse.Namespace, mode: str, backend: str) -> List[str]:
    """The torchrun command line that times ``backend`` in ``mode`` on ``--tp`` GPUs."""
    return [
        sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={args.tp_size}",
        "-m", "sglang.auto_tune.timed_benchmark",
        "--reduce-backend", backend,
        "--mode", mode,
        "--sizes", *map(str, args.sizes),
        "--ingraph-calls", str(args.ingraph_calls),
        "--warmup", str(args.warmup),
        "--iters-small", str(args.iters_small),
        "--iters-large", str(args.iters_large),
        "--raw-results-dir", args.raw_results_dir,
        "--timeout", str(args.stack_period_s),
        *scan_cli_args(args),
    ]  # fmt: skip


def run_benchmark(command: Sequence[str], timeout_s: float) -> Optional[str]:
    """Run one timed_benchmark session. None when it succeeded, else why it did not.

    The session gets its own process group, so a timeout kills this torchrun and its workers and nothing else.
    """
    process = subprocess.Popen(command, start_new_session=True)
    try:
        code = process.wait(timeout=timeout_s or None)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        return f"killed after {timeout_s:.0f}s"
    except BaseException:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise
    return None if code == 0 else f"exit code {code}"


def main(argv: Optional[List[str]] = None) -> None:
    args = create_parser().parse_args(argv)
    if args.runs < 1:
        sys.exit("--runs must be at least 1")
    if args.tp_size < 1:
        sys.exit("--tp must be at least 1")
    if args.ingraph_calls < 1 or args.iters_small < 1 or args.iters_large < 1 or args.warmup < 0:
        sys.exit("--ingraph-calls, --iters-small and --iters-large must be at least 1, --warmup 0 or more")
    if any(size <= 0 or size % 2 for size in args.sizes):
        sys.exit("--sizes must be positive multiples of 2 bytes (bf16 tensors)")

    names = list(plan_scanned_backends(**scan_kwargs(args), verbose=True))
    if not names:
        sys.exit("the scan found no backend to time")
    print(f"\n{len(names)} backends, {args.runs} runs, modes {', '.join(args.modes)}", flush=True)

    failures: List[str] = []
    jobs = list(schedule(names, args.modes, args.runs))
    for index, (run, mode, backend) in enumerate(jobs, start=1):
        print(f"\n[{index}/{len(jobs)}] run {run + 1} {mode}: {backend}", flush=True)
        why = run_benchmark(benchmark_command(args, mode, backend), args.run_timeout)
        if why:
            failures.append(f"run {run + 1} {mode} {backend}: {why}")
            print(f"  FAILED: {why}", flush=True)

    print(f"\nRaw results are under {args.raw_results_dir}. Summarize them with:")
    print(f"  python -m sglang.auto_tune.summarize_allreduce {args.raw_results_dir} --output-dir <dir>")
    if failures:
        print(f"\n{len(failures)} of {len(jobs)} runs failed:", file=sys.stderr)
        for line in failures:
            print(f"  {line}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
