"""All-reduce tuner launcher. It does not start a server and does not load a model.

    python -m sglang.auto_tune.run_allreduce --devices 0,1,2,3,4,5,6,7 --sizes 16384 65536 1048576 \
        --n-runs 3 --n-iter 2 --raw-results-dir raw_results

This is a plain Python process, not a torchrun one. It

  1. scans the AITER and SGLang trees for the communicators the tuner can build (source files only, no GPU),
  2. starts ``torchrun -m sglang.auto_tune.timed_benchmark`` on the ``--devices`` GPUs, one rank each, for every
     backend, mode and run. It gets ``HIP_VISIBLE_DEVICES`` and ``CUDA_VISIBLE_DEVICES`` set to the device list, so
     rank ``i`` runs on the ``i``-th GPU of the list and the tensor-parallel size is the number of GPUs.

The schedule: a run is one pass per mode. In a pass the backends come in a random permutation, and each backend gets
one torchrun, in which the worker repeats its timing round ``--n-iter`` times back to back. The worker keeps the rows
of every round in one pandas frame, with a ``timestamp`` column that tells the rounds apart, and writes one CSV when
the last round is done (see ``raw_results``): nothing is written per round. ``--n-runs`` repeats the run, with a new
permutation every pass. Whatever a backend inherits from the one before it, such as GPU clocks, heat or leftover
workspaces, then falls on a different neighbour each time. ``--seed`` fixes the permutations.

A backend that hangs or crashes costs only its own torchrun: ``--run-timeout`` kills it, with the rounds it had not
written yet, and the sweep goes on. A torchrun that raises writes the rounds that finished. The failures are listed at
the end and the exit code is 1.

Then summarize:

    python -m sglang.auto_tune.summarize_allreduce raw_results --output-dir tune_out
"""

from __future__ import annotations

import argparse
import os
import random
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
        "runs with the backend order shuffled, and write the raw per-iteration results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
example:
  python -m sglang.auto_tune.run_allreduce --devices 0,1,2,3,4,5,6,7 --qr-quant INT4 --n-runs 3 --n-iter 2 \\
      --modes eager graph --raw-results-dir raw_results \\
      --sizes 16384 65536 131072
""",
    )
    parser.add_argument(
        "--devices",
        "--gpus",
        dest="devices",
        metavar="LIST",
        help="GPUs to time on, comma separated, as in HIP_VISIBLE_DEVICES, for example 0,1,2,3. One rank per GPU, "
        "so the tensor-parallel size is the number of GPUs. Default: HIP_VISIBLE_DEVICES, else "
        "CUDA_VISIBLE_DEVICES, else every GPU of the node.",
    )
    parser.add_argument(
        "--tp",
        "--tp-size",
        dest="tp_size",
        type=int,
        help="Optional. Use only the first TP GPUs of the device list. Without it, all of them are used.",
    )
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
        "--n-iter",
        type=int,
        default=1,
        help="How many times a backend's whole timing round is repeated back to back in its torchrun, before the "
        "next backend. The rounds are kept in memory and written as one CSV. Default 1.",
    )
    parser.add_argument(
        "--n-runs",
        "--runs",
        dest="n_runs",
        type=int,
        default=3,
        help="How many times the run is repeated. Every pass of a run takes a new random permutation of the "
        "backends. Default 3.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed of the random permutations, to repeat a schedule. Default: random, and the seed used is printed.",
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
    parser.add_argument(
        "--iters-small",
        type=int,
        default=50,
        help="Timed iterations for sizes <= 1MB. Default 50.",
    )
    parser.add_argument(
        "--iters-large",
        type=int,
        default=20,
        help="Timed iterations for sizes > 1MB. Default 20.",
    )
    parser.add_argument(
        "--raw-results-dir",
        default="raw_results",
        help="Raw CSVs go to <dir>/<backend>_<mode>/<backend>_<timestamp>.csv. Default raw_results.",
    )
    parser.add_argument(
        "--run-timeout",
        type=float,
        default=_RUN_TIMEOUT_S,
        help=f"Seconds one torchrun, which times all --n-iter rounds of a backend, may take before it is killed, with "
        f"its workers. Raise it with --n-iter. Default {_RUN_TIMEOUT_S}. 0 waits forever.",
    )
    parser.add_argument(
        "--timeout",
        dest="stack_period_s",
        type=float,
        default=_STACK_PERIOD_S,
        help="Seconds a timed_benchmark process may make no progress before every rank writes its stack and "
        f"rank 0 prints the tails. Default {_STACK_PERIOD_S}. 0 turns it off.",
    )
    parser.add_argument(
        "--no-device-time",
        dest="device_time",
        action="store_false",
        help="Time each call only on the host, skipping the second pass that measures it on the device. The "
        "summary then reports host times, which cannot resolve a call shorter than a synchronize.",
    )
    add_scan_arguments(parser)
    return parser


def schedule(
    names: Sequence[str], modes: Sequence[str], n_runs: int, rng: random.Random
) -> Iterator[Tuple[int, str, str]]:
    """(run, mode, backend) of every torchrun in the order they are started.

    A run finishes all its modes before the next one starts. Every (run, mode) pass takes a fresh random permutation
    of ``names``.
    """
    for run in range(n_runs):
        for mode in modes:
            for name in rng.sample(list(names), len(names)):
                yield run, mode, name


def resolve_devices(devices: Optional[str], tp: Optional[int]) -> List[str]:
    """The GPUs to time on, as the words HIP_VISIBLE_DEVICES takes, one rank per GPU.

    ``devices`` is the ``--devices`` list. Without it the list is HIP_VISIBLE_DEVICES, else
    CUDA_VISIBLE_DEVICES, else every GPU of the node. ``tp`` keeps the first ``tp`` of them.
    """
    if devices is None:
        devices = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get(
            "CUDA_VISIBLE_DEVICES"
        )
    if devices is None:
        try:
            import torch

            devices = ",".join(str(index) for index in range(torch.cuda.device_count()))
        except ImportError:
            sys.exit(
                "no GPU list: pass --devices, for example --devices 0,1,2,3,4,5,6,7"
            )
    listed = [word.strip() for word in devices.split(",") if word.strip()]
    if not listed:
        sys.exit("no GPU found: pass --devices, for example --devices 0,1,2,3,4,5,6,7")
    if len(set(listed)) != len(listed):
        sys.exit(f"--devices lists a GPU twice: {devices}")
    if tp is not None:
        if not 1 <= tp <= len(listed):
            sys.exit(
                f"--tp {tp} needs between 1 and {len(listed)} GPUs, the device list is {','.join(listed)}"
            )
        listed = listed[:tp]
    return listed


def benchmark_command(args: argparse.Namespace, mode: str, backend: str) -> List[str]:
    """The torchrun command line that times ``backend`` in ``mode`` on ``--devices``, one rank per GPU."""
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
        "--n-iter", str(args.n_iter),
        "--timeout", str(args.stack_period_s),
        *([] if args.device_time else ["--no-device-time"]),
        *scan_cli_args(args),
    ]  # fmt: skip


def run_benchmark(
    command: Sequence[str], timeout_s: float, devices: Sequence[str]
) -> Optional[str]:
    """Run one timed_benchmark session on ``devices``. None when it succeeded, else why it did not.

    The session gets its own process group, so a timeout kills this torchrun and its workers and nothing else.
    Both visibility variables name the same list, so rank ``i`` runs on the ``i``-th GPU of it.
    """
    visible = ",".join(devices)
    env = {
        **os.environ,
        "HIP_VISIBLE_DEVICES": visible,
        "CUDA_VISIBLE_DEVICES": visible,
    }
    process = subprocess.Popen(command, start_new_session=True, env=env)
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
    if args.n_runs < 1 or args.n_iter < 1:
        sys.exit("--n-runs and --n-iter must be at least 1")
    devices = resolve_devices(args.devices, args.tp_size)
    args.tp_size = len(devices)
    if (
        args.ingraph_calls < 1
        or args.iters_small < 1
        or args.iters_large < 1
        or args.warmup < 0
    ):
        sys.exit(
            "--ingraph-calls, --iters-small and --iters-large must be at least 1, --warmup 0 or more"
        )
    if any(size <= 0 or size % 2 for size in args.sizes):
        sys.exit("--sizes must be positive multiples of 2 bytes (bf16 tensors)")

    names = list(plan_scanned_backends(**scan_kwargs(args), verbose=True))
    if not names:
        sys.exit("the scan found no backend to time")
    seed = (
        args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    )
    print(
        f"\n{len(names)} backends, {args.n_runs} runs, {args.n_iter} iterations each, modes {', '.join(args.modes)}, "
        f"GPUs {','.join(devices)} (TP{args.tp_size}), seed {seed}",
        flush=True,
    )

    failures: List[str] = []
    passes = list(schedule(names, args.modes, args.n_runs, random.Random(seed)))
    for index, (run, mode, backend) in enumerate(passes, start=1):
        print(
            f"\n[{index}/{len(passes)}] run {run + 1} {mode}, {args.n_iter} iteration(s): {backend}",
            flush=True,
        )
        why = run_benchmark(
            benchmark_command(args, mode, backend), args.run_timeout, devices
        )
        if why:
            failures.append(f"run {run + 1} {mode} {backend}: {why}")
            print(f"  FAILED: {why}", flush=True)

    print(f"\nRaw results are under {args.raw_results_dir}. Summarize them with:")
    print(
        f"  python -m sglang.auto_tune.summarize_allreduce {args.raw_results_dir} --output-dir <dir>"
    )
    if failures:
        print(f"\n{len(failures)} of {len(passes)} torchruns failed:", file=sys.stderr)
        for line in failures:
            print(f"  {line}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
