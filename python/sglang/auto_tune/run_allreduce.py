"""All-reduce tuner. It does not start a server and does not load a model.

One process cannot all-reduce with itself, so torchrun starts one process per
GPU. ``--sizes`` is the message sizes in bytes. Each is timed as a bf16 tensor.

    torchrun --nproc_per_node=8 -m sglang.auto_tune.run_allreduce \
        --tp 8 --sizes 16384 32768 --graph 0 --output-dir /tmp/ar-tune

``--graph 0`` (default) times eager calls and writes
``allreduce_configs_eager.json`` for ``SGLANG_TUNED_EAGER_CONFIG``.
``--graph 1`` times calls captured into a CUDA graph and writes
``allreduce_configs_graph.json`` for ``SGLANG_TUNED_GRAPH_CONFIG``.

``--source server`` is a separate run that times the server's own
``GroupCoordinator.all_reduce`` instead of the scanned communicators, and
writes ``allreduce_server_<mode>.json``. It is a reference for comparison and
cannot be loaded as a tuned table.

How a run goes. Every rank runs all of it, on its own GPU, unless a step says
rank 0:

    torchrun --nproc_per_node=8
      |
      +-- rank r on GPU r (r = 0..7): the same program in every process
            |
            main()
              1. parse and check the arguments
              2. _init_distributed: set_device(LOCAL_RANK), then
                 init_process_group("nccl")
              3. check that --tp equals the number of processes
              4. run_allreduce_tuning -> tune_allreduce (--source server opens
                 only GroupCoordinator.all_reduce, the rest is the same)
                   for each size, for each backend:
                     barrier -> _agree -> pass 1 timing -> _combine_ranks
                     -> pass 2 timing (eager only) -> _combine_ranks
                     -> keep the smallest time
                   the ranks meet at every barrier and _combine_ranks
              5. rank 0 only: print the progress, write
                 allreduce_configs_<mode>.json and print the summary
              6. destroy_process_group
"""

from __future__ import annotations

import argparse
import os
import sys

from sglang.auto_tune.aiter_comms import (
    DEFAULT_AITER_DIR,
    DEFAULT_SCAN_DIRS,
    DEFAULT_SGLANG_DIR,
)
from sglang.auto_tune.allreduce_tuner import (
    _SYNC_EVERY,
    DEFAULT_NUM_WARMUP,
    QR_QUANT_REGIMES,
    SOURCES,
    print_allreduce_summary,
    run_allreduce_tuning,
)


_STACK_DIR = os.environ.get("ALLREDUCE_TUNE_STACK_DIR", "/tmp/ar-tune-stacks")
_STACK_PERIOD_S = 20


def _bool01(value: str) -> bool:
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected 0 or 1")


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Time every all-reduce kernel per message size, eagerly "
        "or inside a CUDA graph, and write the fastest per size.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  torchrun --nproc_per_node=8 -m sglang.auto_tune.run_allreduce \\
      --tp 8 --qr-quant INT4 --graph 0 --median 1 -n 200 \\
      --output-dir /tmp/ar-tune \\
      --sizes 16384 65536 131072

  torchrun --nproc_per_node=8 -m sglang.auto_tune.run_allreduce \\
      --tp 8 --qr-quant INT4 --graph 1 --output-dir /tmp/ar-tune \\
      --sizes 16384 65536
""",
    )
    parser.add_argument("--tp", "--tp-size", dest="tp_size", type=int, required=True)
    parser.add_argument(
        "--graph",
        type=_bool01,
        default=False,
        help=(
            "0 (default): eager calls, for SGLANG_TUNED_EAGER_CONFIG. "
            "1: calls captured into a CUDA graph inside each communicator's "
            "capture context and replayed, for SGLANG_TUNED_GRAPH_CONFIG."
        ),
    )
    parser.add_argument(
        "--ingraph-calls",
        type=int,
        default=10,
        help=(
            "Graph mode: all-reduces captured back to back in one graph. "
            "The time is per call. Default 10."
        ),
    )
    parser.add_argument(
        "-n",
        "--num-iters",
        dest="num_iters",
        type=int,
        default=100,
        help=(
            "Timed calls per kernel and size in eager mode, timed graph "
            "replays in graph mode. Warm-up is extra. Default 100."
        ),
    )
    parser.add_argument(
        "--median",
        type=_bool01,
        default=True,
        help=(
            "Each call (eager) or replay (graph) counts as the time of the "
            "slowest rank. 1 (default): winner from the median of those "
            "times. 0: their mean."
        ),
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        required=True,
        help="Message sizes in bytes. Each is timed as a bf16 tensor.",
    )
    parser.add_argument(
        "--aiter-dir",
        default=DEFAULT_AITER_DIR,
        help=(
            "AITER source tree to parse for communicator classes and "
            f"quantizations. Default {DEFAULT_AITER_DIR}."
        ),
    )
    parser.add_argument(
        "--sglang-dir",
        default=DEFAULT_SGLANG_DIR,
        help=(
            "Directory that contains the sglang package. Its device "
            f"communicators are parsed and logged. Default {DEFAULT_SGLANG_DIR}."
        ),
    )
    parser.add_argument(
        "--qr-quant",
        default="INT4",
        choices=list(QR_QUANT_REGIMES),
        help=(
            "HIP QuickReduce and FlyDSL codec. Default INT4. A row is "
            "opened only when the scan declares this quant."
        ),
    )
    parser.add_argument(
        "--qr-cast-bf16-to-fp16",
        type=int,
        choices=(0, 1),
        default=1,
        help=(
            "ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16 for HIP QuickReduce. 1 (the "
            "server default) casts inside the timed kernel."
        ),
    )
    parser.add_argument(
        "--scandir",
        nargs="+",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "Directories or files to parse for communicator classes. A "
            "relative path is taken under --aiter-dir or --sglang-dir, "
            "whichever has it; an absolute path must be inside one of them. "
            "'*' is allowed. Give it to replace the defaults, so list the "
            "SGLang directory too if it should still be scanned. Repeat the "
            "flag, or pass several paths after one --scandir. Default: "
            + ", ".join(DEFAULT_SCAN_DIRS)
            + "."
        ),
    )
    parser.add_argument(
        "--num-warmups",
        type=int,
        default=DEFAULT_NUM_WARMUP,
        help=(
            "Untimed calls (eager) or replays (graph) before each timed loop, "
            f"so kernels and workspaces are built first. Default {DEFAULT_NUM_WARMUP}. "
            "0 times from the first call."
        ),
    )
    parser.add_argument(
        "--fly-algorithm",
        default="mesh",
        choices=("mesh", "ring"),
        help=(
            "FlyQuickAllReduce schedule, also applied to QuickAllReduceInt4. "
            "AITER registers two. mesh (default): each rank pushes to all "
            "N-1 peers on both the reduce-scatter and the all-gather, two "
            "hops, the xGMI schedule, and QuickAllReduceInt4's own default. "
            "ring: 2(N-1) hops, each a single write to one neighbor, the "
            "PCIe schedule."
        ),
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        action="append",
        default=[],
        metavar="CLASS",
        help=(
            "Communicators to leave out of the timing. Each value is a full "
            "class name, for example "
            "aiter.ops.flydsl.quick_allreduce_int4.QuickAllReduceInt4, or "
            "the class name alone. Use it when a class is obsolete on this "
            "AITER pin, or when its accuracy is not acceptable. Repeat the "
            "flag, or pass several names after one --skip."
        ),
    )
    parser.add_argument(
        "--ignore-acr-max-size",
        type=_bool01,
        default=False,
        help=(
            "1: time AITER past AITER_CUSTOM_AR_MAX_SIZE, up to half its "
            "registered pool. The server runs such a row the same way."
        ),
    )
    parser.add_argument(
        "--ignore-scr-max-size",
        type=_bool01,
        default=False,
        help=(
            "1: time SGLang's custom all-reduce past its max size, up to "
            "its buffer. The server runs such a row the same way."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="allreduce_tune_out",
        help="Rank 0 writes allreduce_configs_<eager|graph>.json here.",
    )
    parser.add_argument(
        "--sync-every",
        type=int,
        default=_SYNC_EVERY,
        help=(
            "Barrier across ranks every this many timed calls (eager) or "
            f"replays (graph). Default {_SYNC_EVERY}. 0 never barriers inside "
            "the loop, which is what hangs: the kernels spin-wait on their "
            "peers, so the ranks must not drift far apart."
        ),
    )
    parser.add_argument(
        "--device-time",
        type=_bool01,
        default=True,
        help=(
            "Eager mode only. 1 (default): also time each backend with a spin "
            "kernel keeping the launch queue ahead of the GPU, and report that "
            "device time next to the dispatch time. It takes about as long "
            "again as the eager timing. 0: skip it."
        ),
    )
    parser.add_argument(
        "--source",
        choices=SOURCES,
        default="tuner",
        help=(
            "tuner (default): time every communicator the scan finds. server: "
            "time only the server's GroupCoordinator.all_reduce, which picks "
            "its own kernel for each size, as a reference to compare the "
            "tuner's table against. Use a separate torchrun session for each. "
            "The server run writes allreduce_server_<eager|graph>.json, "
            "which SGLANG_TUNED_*_CONFIG cannot load. --skip, --scandir, "
            "--qr-quant and the other tuner options are ignored."
        ),
    )
    parser.add_argument(
        "--timeout",
        dest="stack_period_s",
        type=float,
        default=_STACK_PERIOD_S,
        help=(
            "Seconds of no progress before every rank's stack is dumped, "
            f"repeating. Default {_STACK_PERIOD_S}. 0 turns the dumps off. "
            "Raise it when a size legitimately takes longer than this, so "
            "the dumps do not bury the results."
        ),
    )
    return parser


def _enable_stack_dumps(rank: int, period_s: float = _STACK_PERIOD_S) -> None:
    """Print every rank's stack into this terminal while the run is hung.

    A rank inside torch.cuda.synchronize is waiting on a kernel. A rank inside
    broadcast_object_list or barrier is waiting on a peer. ``period_s`` is how
    long a rank may make no progress before it dumps; 0 turns the dumps off.
    """
    import faulthandler
    import threading

    if period_s <= 0:
        return

    os.makedirs(_STACK_DIR, exist_ok=True)
    stream = open(os.path.join(_STACK_DIR, f"rank{rank}.txt"), "w")
    faulthandler.enable(file=stream, all_threads=True)
    faulthandler.dump_traceback_later(period_s, repeat=True, file=stream)
    if rank != 0:
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    def _report() -> None:
        import time

        time.sleep(period_s + 5)
        while True:
            parts = ["\n===== where each rank is ====="]
            for other in range(world_size):
                try:
                    with open(os.path.join(_STACK_DIR, f"rank{other}.txt")) as fh:
                        lines = fh.readlines()
                except OSError:
                    lines = []
                tail = "".join(lines[-8:]).rstrip() or "(no dump yet)"
                parts.append(f"--- rank {other} ---\n{tail}")
            print("\n".join(parts), file=sys.stderr, flush=True)
            time.sleep(period_s)

    threading.Thread(target=_report, name="stack-report", daemon=True).start()


def _init_distributed(stack_period_s: float = _STACK_PERIOD_S) -> None:
    import torch
    import torch.distributed as dist

    if "LOCAL_RANK" not in os.environ:
        sys.exit(
            "All-reduce tuning needs one process per GPU:\n"
            "torchrun --nproc_per_node=8 -m sglang.auto_tune.run_allreduce "
            "--tp 8 --sizes <bytes>..."
        )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    _enable_stack_dumps(
        int(os.environ.get("RANK", os.environ["LOCAL_RANK"])), stack_period_s
    )
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")


def main(argv: list[str] | None = None) -> None:
    args = create_parser().parse_args(argv)
    if args.num_iters < 1:
        sys.exit("-n must be at least 1")
    if args.ingraph_calls < 1:
        sys.exit("--ingraph-calls must be at least 1")
    if args.sync_every < 0:
        sys.exit("--sync-every must be 0 or more")
    if args.num_warmups < 0:
        sys.exit("--num-warmups must be 0 or more")
    if any(size <= 0 or size % 2 for size in args.sizes):
        sys.exit("--sizes must be positive multiples of 2 bytes (bf16 tensors)")
    _init_distributed(args.stack_period_s)

    import torch.distributed as dist

    rank = dist.get_rank()
    try:
        if args.tp_size != dist.get_world_size():
            if rank == 0:
                print(
                    f"--tp {args.tp_size} does not match the torchrun world "
                    f"size {dist.get_world_size()}. Use "
                    f"--nproc_per_node={args.tp_size}.",
                    file=sys.stderr,
                )
            sys.exit(1)

        results = run_allreduce_tuning(
            args.sizes,
            tp_size=args.tp_size,
            mode="graph" if args.graph else "eager",
            output_dir=args.output_dir if rank == 0 else None,
            verbose=(rank == 0),
            qr_quant=args.qr_quant,
            num_iters=args.num_iters,
            ingraph_calls=args.ingraph_calls,
            ignore_acr_max_size=args.ignore_acr_max_size,
            ignore_scr_max_size=args.ignore_scr_max_size,
            qr_cast_bf16_to_fp16=bool(args.qr_cast_bf16_to_fp16),
            fly_algorithm=args.fly_algorithm,
            num_warmups=args.num_warmups,
            use_median=args.median,
            sync_every=args.sync_every,
            device_time=args.device_time,
            source=args.source,
            aiter_dir=args.aiter_dir,
            sglang_dir=args.sglang_dir,
            skip=tuple(name for names in args.skip for name in names),
            scandirs=tuple(path for paths in args.scandir for path in paths),
        )
        if rank == 0:
            print_allreduce_summary(results)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
