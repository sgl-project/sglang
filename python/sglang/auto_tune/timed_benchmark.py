"""Time one all-reduce backend at each message size, one call (eager) or graph replay at a time, and keep
every iteration.

    torchrun --nproc_per_node=8 -m sglang.auto_tune.timed_benchmark \
        --reduce-backend aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce \
        --mode graph --sizes 32768 1048576 --raw-results-dir raw_results

``--reduce-backend`` is a full class name from the communicator scan (the launcher, ``run_allreduce``, lists them).
``--mode eager`` times each call as it is launched from Python. ``--mode graph`` captures ``--ingraph-calls`` calls
into a CUDA graph inside the backend's capture context and times each replay.

``bench_impl`` returns the ``iterations`` frame, one row per timed iteration and rank (the writer adds a
``timestamp`` column; see ``raw_results``). Nothing is averaged here. Rank 0 gathers the frames of all ranks and
writes them to ``<raw results dir>/<backend>_<mode>/<backend>_<timestamp>.csv``, which ``summarize_allreduce`` reads.

Every size is timed twice, because neither pass alone measures a call well:

- the host pass fills ``t0`` and ``t1``, ``time.perf_counter()`` seconds with the device synchronized at both, so
  ``t1 - t0`` holds the Python call, the launch, the kernel with its wait for the slowest peer, and the
  synchronize. That last part does not shrink with the message, so a short call is reported as the cost of a
  synchronize, for every backend alike.
- the device pass fills ``dev_us`` from CUDA events, with a spin kernel keeping the GPU busy while the host queues
  a whole burst of calls. No launch gap and no synchronize falls inside those spans, so they resolve the small
  sizes the host pass flattens. The first call of each burst has no entry: the ranks leave the barrier apart and
  it absorbs the difference. ``--no-device-time`` turns the pass off.

The accuracy columns say how far the backend's output is from a reference, so a lossy codec can be told apart from
an exact one: ``rel_l2`` and ``max_abs`` against a float32 ``dist.all_reduce``, and in graph mode ``graph_rel_l2``
and ``graph_max_abs`` of a replay against the same calls launched eagerly, which is the only check that touches the
path graph mode times.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time
from typing import IO, Callable, List, Optional, Tuple

import pandas as pd
import torch
import torch.distributed as dist

from sglang.auto_tune.allreduce_tuner import (
    _SYNC_EVERY,
    DEFAULT_NUM_WARMUP,
    MODES,
    OPEN_ERRORS,
    BarrierFn,
    StepFn,
    _agree,
    _agree_max,
    _Backend,
    _capture_graph,
    _check_backend,
    _cpu_group,
    _normalize_sizes,
    _open_scanned_backends,
    _reason_from,
    _reclaim_size_cache,
    _replay,
    add_scan_arguments,
    dispatch_us,
    graph_vs_eager_error,
    scan_kwargs,
    spin_cycles_per_us,
    spin_us_for,
    time_device,
)
from sglang.auto_tune.raw_results import COLUMNS, RawResults
from sglang.auto_tune.run_meta import RunMeta

_STACK_DIR = os.environ.get("ALLREDUCE_TUNE_STACK_DIR", "/tmp/ar-tune-stacks")
_STACK_PERIOD_S = 20


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time one all-reduce backend per message size, per iteration, eagerly or in a CUDA graph."
    )
    parser.add_argument(
        "--reduce-backend",
        required=True,
        help="Full class name of the communicator to time, as the scan names it.",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="eager",
        help="eager (default): one launched call per iteration. graph: one replay of a captured graph per iteration.",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=get_message_sizes(),
        help="Message sizes in bytes, each timed as a bf16 tensor. Default 32 KiB to 256 MiB, doubling.",
    )
    parser.add_argument(
        "--ingraph-calls",
        type=int,
        default=10,
        help="Graph mode: all-reduces captured back to back in one graph, so the launch and the synchronize of "
        "the host pass are shared by all of them. Default 10.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_NUM_WARMUP,
        help=f"Warmup calls (eager) or replays (graph) per size. Default {DEFAULT_NUM_WARMUP}.",
    )
    parser.add_argument(
        "--iters-small",
        type=int,
        default=50,
        help="Timed iterations for sizes <= 1MB.",
    )
    parser.add_argument(
        "--iters-large",
        type=int,
        default=20,
        help="Timed iterations for sizes > 1MB.",
    )
    parser.add_argument(
        "--raw-results-dir",
        default="raw_results",
        help="Rank 0 writes <dir>/<backend>_<mode>/<backend>_<timestamp>.csv here.",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=1,
        help="How many times the whole timing round (every size) is repeated in this process. Rank 0 adds the rows of "
        "each round to one frame, with the time the round ended in the timestamp column, and writes the CSV once, "
        "after the last round. Default 1.",
    )
    parser.add_argument(
        "--timeout",
        dest="stack_period_s",
        type=float,
        default=_STACK_PERIOD_S,
        help=(
            "Seconds the worker may make no progress before every rank writes its stack to "
            f"{_STACK_DIR}/rank<n>.txt and rank 0 prints the tails. Default {_STACK_PERIOD_S}. 0 turns it off."
        ),
    )
    parser.add_argument(
        "--no-device-time",
        dest="device_time",
        action="store_false",
        help="Skip the second, queue-filled pass that measures the device time of each call. The dev_us column is "
        "then empty and the summary falls back to the host times, which cannot resolve a call shorter than a "
        "synchronize.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Rank 0 prints the scan and how the backend was opened.",
    )
    add_scan_arguments(parser)
    args = parser.parse_args(argv)
    if args.ingraph_calls < 1:
        parser.error("--ingraph-calls must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup must be 0 or more")
    if args.iters_small < 1 or args.iters_large < 1:
        parser.error("--iters-small and --iters-large must be at least 1")
    if args.n_iter < 1:
        parser.error("--n-iter must be at least 1")
    try:
        args.sizes = _normalize_sizes(args.sizes)
    except ValueError as error:
        parser.error(str(error))
    return args


def get_env_rank_world() -> Tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    return rank, world_size, local_rank


class StackWatchdog:
    """Where every rank stands when the run stops making progress.

    Process-wide, because ``faulthandler`` is. ``arm`` starts it, the worker calls ``beat`` whenever it passes a
    point it should reach again soon, and ``close`` stops it. A pending dump that nothing cancelled fires after
    ``period_s``, so a dump means that no beat arrived for that long, not that the run is slow. A rank caught
    inside ``torch.cuda.synchronize`` is waiting on a kernel, one inside ``barrier`` or ``broadcast_object_list``
    is waiting on a peer, and reading the eight ranks together says which of the two happened.
    """

    _stream: Optional[IO[str]] = None
    _period_s: float = 0.0

    @classmethod
    def arm(cls, rank: int, period_s: float = _STACK_PERIOD_S) -> None:
        """Dump this rank into ``_STACK_DIR`` after ``period_s`` without a beat. ``period_s`` 0 arms nothing."""
        import faulthandler

        if period_s <= 0:
            return
        os.makedirs(_STACK_DIR, exist_ok=True)
        # Open for as long as the dumps are armed; ``close`` is what closes it.
        cls._stream = open(os.path.join(_STACK_DIR, f"rank{rank}.txt"), "w")
        cls._period_s = period_s
        faulthandler.enable(file=cls._stream, all_threads=True)
        faulthandler.dump_traceback_later(period_s, file=cls._stream)
        if rank == 0:
            cls._start_reporter()

    @classmethod
    def beat(cls) -> None:
        """The worker is still moving: drop the pending dump and wait another ``period_s``.

        Each call starts a timer thread, so the worker beats where it meets the other ranks, not on every call.
        """
        import faulthandler

        if cls._stream is None:
            return
        faulthandler.cancel_dump_traceback_later()
        faulthandler.dump_traceback_later(cls._period_s, file=cls._stream)

    @classmethod
    def close(cls) -> None:
        """Stop the dumps and close the file, so a finished worker leaves nothing armed."""
        import faulthandler

        if cls._stream is None:
            return
        faulthandler.cancel_dump_traceback_later()
        cls._stream.close()
        cls._stream = None

    @classmethod
    def _start_reporter(cls) -> None:
        """Rank 0: print the tail of every rank's dump to this terminal, while there are new dumps."""
        import threading

        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        paths = [
            os.path.join(_STACK_DIR, f"rank{other}.txt") for other in range(world_size)
        ]
        period_s = cls._period_s

        def report() -> None:
            seen = [-1] * world_size
            while True:
                time.sleep(period_s)
                sizes = [
                    os.path.getsize(path) if os.path.exists(path) else -1
                    for path in paths
                ]
                if (
                    sizes == seen
                ):  # nobody dumped since the last look: the run is moving
                    continue
                seen = sizes
                parts = ["\n===== where each rank is ====="]
                for other, path in enumerate(paths):
                    try:
                        with open(path) as handle:
                            lines = handle.readlines()
                    except OSError:
                        lines = []
                    tail = "".join(lines[-8:]).rstrip() or "(no dump yet)"
                    parts.append(f"--- rank {other} ---\n{tail}")
                print("\n".join(parts), file=sys.stderr, flush=True)

        threading.Thread(target=report, name="stack-report", daemon=True).start()


def init_dist(stack_period_s: float = _STACK_PERIOD_S) -> None:
    """One process per GPU: bind the GPU, arm the stack dumps and join the process group, as the tuner does."""
    if "LOCAL_RANK" not in os.environ:
        sys.exit(
            "Needs one process per GPU:\n"
            "torchrun --nproc_per_node=8 -m sglang.auto_tune.timed_benchmark "
            "--reduce-backend <class name> ..."
        )
    rank, world_size, local_rank = get_env_rank_world()
    torch.cuda.set_device(local_rank)
    StackWatchdog.arm(rank, stack_period_s)
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
        )


def get_device(local_rank: int) -> torch.device:
    torch.cuda.set_device(local_rank)
    return torch.device(f"cuda:{local_rank}")


def human_size(num_bytes: int) -> str:
    units = [("B", 1), ("K", 1024), ("M", 1024 * 1024), ("G", 1024 * 1024 * 1024)]
    for suf, base in reversed(units):
        if num_bytes % base == 0 and num_bytes >= base:
            val = num_bytes // base
            return f"{val}{suf}"
    return f"{num_bytes}B"


def get_message_sizes() -> List[int]:
    """The sizes timed when ``--sizes`` is not given: 32 KiB to 256 MiB, doubling.

    The top is above what a decode step sends, on purpose. A prefill of a large model at TP8 reaches tens of MiB,
    and the sizes past that are where a backend's registered buffer or its max-size cap ends: a backend that
    declines one is skipped there, which is the answer the champion table needs.
    """
    return [
        32 * 1024,
        64 * 1024,
        128 * 1024,
        256 * 1024,
        512 * 1024,
        1 * 1024 * 1024,
        2 * 1024 * 1024,
        4 * 1024 * 1024,
        8 * 1024 * 1024,
        16 * 1024 * 1024,
        32 * 1024 * 1024,
        64 * 1024 * 1024,
        128 * 1024 * 1024,
        256 * 1024 * 1024,
    ]


@torch.inference_mode()
def measure_accuracy(
    name: str, backend: _Backend, inp: torch.Tensor
) -> Tuple[float, float]:
    """(rel_l2, max_abs) of one call of ``backend`` against a float32 ``dist.all_reduce`` of the same input.

    A collective: every rank calls it for the same sizes. The call gets a copy, because some backends reduce in
    place. A non-finite output has ``inf`` for both, so it is never taken for an exact one.
    """
    reference = inp.float()
    dist.all_reduce(reference)
    out = backend.call(inp.clone())
    if out is None:
        raise RuntimeError(f"[{name}] the call returned None after its check passed")
    error = out.float() - reference
    rel_l2 = (error.norm() / reference.norm().clamp_min(1e-30)).item()
    max_abs = error.abs().max().item()
    if not (math.isfinite(rel_l2) and math.isfinite(max_abs)):
        return float("inf"), float("inf")
    return rel_l2, max_abs


@dataclasses.dataclass
class SizeTiming:
    """Times one opened backend at one message size, in the mode the run was started with.

    Built once per ``bench_impl`` and called for every size. ``run`` returns the rows of that size: the host pass,
    the device pass and the accuracy checks. Every method of it is a collective, so every rank must call it for the
    same sizes.
    """

    name: str
    backend: _Backend
    mode: str
    ingraph_calls: int
    warmup: int
    device_time: bool
    barrier: BarrierFn
    cpu_group: Optional[dist.ProcessGroup]

    def run(self, inp: torch.Tensor, size_bytes: int, num_iters: int) -> pd.DataFrame:
        """``num_iters`` rows timing ``inp``: warm up, check the accuracy of the timed path, then time it twice."""
        step = self.step_for(inp, size_bytes)
        rel_l2, max_abs = measure_accuracy(self.name, self.backend, inp)
        graph_rel_l2 = graph_max_abs = float("nan")
        if self.mode == "graph":
            graph, captured = _capture_graph(
                step,
                self.backend.capture,
                self.ingraph_calls,
                self.barrier,
                self.warmup,
            )
            _replay(graph, self.warmup, self.barrier, _SYNC_EVERY)
            graph_rel_l2, graph_max_abs = graph_vs_eager_error(
                step, graph, captured, inp, self.ingraph_calls, self.barrier
            )
            run: Callable[[], object] = graph.replay
        else:
            for _ in range(self.warmup):
                torch.cuda.synchronize()
                step()
                torch.cuda.synchronize()
            self.barrier()
            run = step

        t0, t1 = self.host_times(run, num_iters)
        dev_us = self.device_times(run, num_iters)
        return pd.DataFrame(
            {
                "it": range(num_iters),
                "rank": dist.get_rank(),
                "size": size_bytes,
                "t0": t0,
                "t1": t1,
                "calls": self.ingraph_calls if self.mode == "graph" else 1,
                "dev_us": pd.Series(dev_us, dtype="float64"),
                "rel_l2": rel_l2,
                "max_abs": max_abs,
                "graph_rel_l2": graph_rel_l2,
                "graph_max_abs": graph_max_abs,
            }
        )

    def step_for(self, inp: torch.Tensor, size_bytes: int) -> StepFn:
        """One timed call on ``inp``."""

        def step() -> torch.Tensor:
            out = self.backend.call(inp)
            if out is None:
                raise RuntimeError(
                    f"[{self.name}] {human_size(size_bytes)}: the call returned None after its check passed"
                )
            return out

        return step

    def host_times(
        self, run: Callable[[], object], num_iters: int
    ) -> Tuple[List[float], List[float]]:
        """``(t0, t1)``: perf_counter seconds around each call, the device synchronized and the ranks met at both.

        This holds everything a step of the server pays for the all-reduce, the launch and the wait for the slowest
        peer included, but it cannot be smaller than a synchronize, so for a short call it is a floor rather than a
        measurement. ``device_times`` is what resolves those.
        """
        t0, t1 = [], []
        for _ in range(num_iters):
            dist.barrier(group=self.cpu_group)
            torch.cuda.synchronize()
            started = time.perf_counter()
            run()
            torch.cuda.synchronize()
            t1.append(time.perf_counter())
            t0.append(started)
            dist.barrier(group=self.cpu_group)
        return t0, t1

    def device_times(
        self, run: Callable[[], object], num_iters: int
    ) -> List[Optional[float]]:
        """Device microseconds of each call, from a pass that keeps the launch queue ahead of the GPU.

        No synchronize and no launch gap falls inside these spans, so they resolve a call that is shorter than a
        synchronize, which the host pass cannot. All None when the pass is off: the first call of each burst is
        dropped, see ``time_device`` in the tuner.
        """
        if not self.device_time:
            return [None] * num_iters
        # The dispatch of the slowest rank, so every rank spins the same and the bursts start together.
        dispatch = _agree_max(dispatch_us(run), self.cpu_group)
        return time_device(
            run,
            num_iters,
            self.barrier,
            spin_us_for(dispatch, _SYNC_EVERY),
            spin_cycles_per_us(),
        )


@torch.inference_mode()
def bench_impl(
    name: str,
    backend: _Backend,
    sizes: List[int],
    device: torch.device,
    warmup: int,
    iters_small: int,
    iters_large: int,
    mode: str = "eager",
    ingraph_calls: int = 10,
    cpu_group: Optional[dist.ProcessGroup] = None,
    device_time: bool = True,
) -> pd.DataFrame:
    """Time ``backend`` at every size and return this rank's ``iterations`` frame.

    One row per timed iteration: ``it``, ``rank``, ``size`` (bytes), ``t0`` and ``t1`` (the host pass),
    ``calls`` (all-reduces between them: 1 eager, ``ingraph_calls`` for a graph replay), ``dev_us`` (the device
    pass) and the accuracy columns, which hold one value per size. Nothing is averaged. A size the backend
    declines on any rank, or that raises on any rank outside a collective, is dropped on every rank and has no
    rows.
    """
    rank = dist.get_rank()
    frames = []

    def barrier() -> None:
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)
        # Leaving a barrier is the worker's proof of progress: every rank was here.
        StackWatchdog.beat()

    timing = SizeTiming(
        name=name,
        backend=backend,
        mode=mode,
        ingraph_calls=ingraph_calls,
        warmup=warmup,
        device_time=device_time,
        barrier=barrier,
        cpu_group=cpu_group,
    )
    for size_bytes in sizes:
        inp = torch.randn(size_bytes // 2, dtype=torch.bfloat16, device=device)
        barrier()
        reason = _check_backend(backend, inp)
        # Every rank must take the same branch, or the ones that go on wait for the one that skipped.
        if not _agree(reason is None, cpu_group):
            if rank == 0:
                print(
                    f"[{name}] {human_size(size_bytes)}: skipped, {reason or 'another rank declined the tensor'}",
                    flush=True,
                )
            continue

        num_iters = iters_small if size_bytes <= (1 * 1024 * 1024) else iters_large
        iterations: Optional[pd.DataFrame]
        try:
            iterations, failure = timing.run(inp, size_bytes, num_iters), None
        except Exception as error:
            iterations, failure = None, _reason_from(error, "timing")
        # A rank that gave up here while the others go on to the next size would leave
        # them waiting, so the size is dropped on every rank. A rank that raised inside
        # a collective is past saving here; that is what the launcher's --run-timeout is for.
        if _agree(failure is None, cpu_group):
            frames.append(iterations)
        elif rank == 0:
            print(
                f"[{name}] {human_size(size_bytes)}: dropped, {failure or 'another rank failed while timing'}",
                flush=True,
            )
        del inp
        _reclaim_size_cache()
        barrier()

    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=list(COLUMNS))
    )


def gather_iterations(
    local: pd.DataFrame, cpu_group: Optional[dist.ProcessGroup]
) -> Optional[pd.DataFrame]:
    """Every rank's frame as one frame on rank 0, None on the other ranks."""
    frames = [None] * dist.get_world_size(group=cpu_group)
    dist.all_gather_object(frames, local, group=cpu_group)
    return pd.concat(frames, ignore_index=True) if dist.get_rank() == 0 else None


class TimedBenchmark:
    """The rounds of one backend, accumulated in memory and written once."""

    @staticmethod
    def run_rounds(
        args: argparse.Namespace,
        backend: _Backend,
        device: torch.device,
        cpu_group: dist.ProcessGroup,
        world_size: int,
    ) -> None:
        """Time every size ``--n-iter`` times, back to back, then write one CSV with all the rounds.

        Rank 0 adds the rows of each round to one frame, stamped with the time the round ended, and nothing touches
        the disk until the rounds are done. The frame is written even when a round raises, with the rounds that
        finished. A backend that declines every size ends the loop at once and writes nothing.
        """
        rank = dist.get_rank()
        rounds: List[pd.DataFrame] = []
        try:
            for _ in range(args.n_iter):
                iterations = bench_impl(
                    name=args.reduce_backend,
                    backend=backend,
                    sizes=args.sizes,
                    device=device,
                    warmup=args.warmup,
                    iters_small=args.iters_small,
                    iters_large=args.iters_large,
                    mode=args.mode,
                    ingraph_calls=args.ingraph_calls,
                    cpu_group=cpu_group,
                    device_time=args.device_time,
                )
                merged = gather_iterations(iterations, cpu_group)
                declined = [merged is None or merged.empty] if rank == 0 else [None]
                # Every rank stops together.
                dist.broadcast_object_list(declined, src=0, group=cpu_group)
                if declined[0]:
                    break
                if rank == 0:
                    rounds.append(merged.assign(timestamp=RawResults.timestamp()))
        finally:
            if rank == 0:
                TimedBenchmark.write(args, rounds, world_size)

    @staticmethod
    def write(
        args: argparse.Namespace, rounds: List[pd.DataFrame], world_size: int
    ) -> None:
        """Rank 0: write the accumulated rounds as one CSV with its meta file, or say that there is nothing."""
        if not rounds:
            print(
                f"[{args.reduce_backend}] {args.mode}: skipped: it declined every size, nothing written",
                flush=True,
            )
            return
        frame = pd.concat(rounds, ignore_index=True)
        path = RawResults.write(
            frame, args.raw_results_dir, args.reduce_backend, args.mode
        )
        RawResults.write_meta(path, RunMeta.collect(args, world_size))
        print(
            f"[{args.reduce_backend}] {args.mode}: {len(rounds)} round(s) written to {path}",
            flush=True,
        )


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    rank, world_size, local_rank = get_env_rank_world()

    if world_size not in (2, 4, 6, 8):
        print(
            f"[rank {rank}] WARNING: world_size={world_size} not in supported set (2,4,6,8). "
            "Custom AR may disable itself.",
            file=sys.stderr,
        )

    init_dist(args.stack_period_s)
    device = get_device(local_rank)
    cpu_group = _cpu_group(dist.group.WORLD)

    backends = _open_scanned_backends(
        **scan_kwargs(args),
        cpu_group=cpu_group,
        device=device,
        verbose=args.verbose and rank == 0,
        only=args.reduce_backend,
    )
    backend = backends.get(args.reduce_backend)
    try:
        if backend is None:
            # A backend that cannot run in this setup is a skip, not a failed run.
            if rank == 0:
                why = OPEN_ERRORS.get(
                    args.reduce_backend, "the scan here did not plan it"
                )
                print(
                    f"[{args.reduce_backend}] skipped: could not be opened here, {why}",
                    flush=True,
                )
        else:
            if backend.prepare is not None:
                backend.prepare(args.sizes)
            TimedBenchmark.run_rounds(args, backend, device, cpu_group, world_size)
    finally:
        # Close together: a rank that frees its IPC buffers early can leave a peer still using them.
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)
        if backend is not None:
            try:
                backend.close()
            except Exception as error:
                print(
                    f"[rank {rank}] closing {args.reduce_backend} raised {type(error).__name__}: {error}",
                    file=sys.stderr,
                )
        dist.destroy_process_group()
        StackWatchdog.close()


if __name__ == "__main__":
    main()
