"""Time one all-reduce backend at each message size and keep every timed call.

    python -m torch.distributed.run --standalone --nproc_per_node=8 -m sglang.auto_tune.all_reduce_worker \
        --reduce-backend aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce \
        --mode graph --sizes 32768 1048576 --raw-results-dir raw_results

``round`` starts this under torchrun, one rank per GPU; this file is what every rank runs. ``--reduce-backend`` is a
full class name from the communicator scan. ``--mode eager`` times each call as it is launched from Python (the server
does that for prefill: a custom all-reduce copies its input into the registered staging buffer first, and the copy is
part of the time). ``--mode graph`` captures ``--ingraph-calls`` calls into a CUDA graph inside the backend's capture
context and times each replay (a captured custom all-reduce reads its input in place, which is what a decode replay
runs).

``main`` opens the backend once, calls ``run_backend`` for every size, gathers the rows of all ranks on rank 0 and
writes one CSV with a meta file beside it (see ``round``), which ``summary_round`` reads. ``run_backend`` is the
measurement of one size on one rank: it checks the precision, runs ``--warmup`` calls or replays, then ``--n-iter``
timed ones in bursts of ``--burst``, queued back to back behind a spin kernel of ``--spin-time`` microseconds
(``time_bursts``). The first call of every burst is dropped. A kept call is one row per rank, with ``t0`` and ``t1`` its
start and end on the host clock; the summary takes the last arrival over the ranks from them. Nothing is averaged here.

Which backends compete is whatever the SGLang and AITER scans find that ``open_backend`` can construct. A class that
offers quantization regimes (HIP QuickReduce, FlyDSL) runs the requested quant if it is one of its own regimes.
Otherwise it runs its lossless default FP when it has one; a class whose only regimes are lossy (FlyDSL's INT4) is left
out. A backend that declines a size, or that cannot be opened here, is a note and a skip, not a failed run.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import gc
import math
import os
import shlex
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import (
    Callable,
    ContextManager,
    Dict,
    List,
    Optional,
    Sequence,
    TextIO,
    Tuple,
    cast,
)

import msgspec
import torch
import torch.distributed as dist
from torch.cuda import CUDAGraph
from torch.distributed import ProcessGroup

from sglang.auto_tune.all_reduce_backends import (
    AllReduceBackend,
    agree,
    open_backend,
)
from sglang.auto_tune.round import (
    MODES,
    add_note,
    add_run_arguments,
    collect_meta,
    parse_checked,
    plan_scanned_backends,
    scan_kwargs,
    write_results,
)
from sglang.auto_tune.scan_comms import unscanned_source

# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------


def _input_seed(rank: int, size_bytes: int, role: str) -> int:
    """One rank's input seed, so a failure can be regenerated: ``role`` is ``timed`` or ``graph``."""
    return zlib.crc32(f"{role}:{size_bytes}:{rank}".encode())


def _random_input(numel: int, device: torch.device, seed: int) -> torch.Tensor:
    """``numel`` bf16 normal values on ``device``, the same for the same ``seed``."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randn(numel, dtype=torch.bfloat16, device=device, generator=generator)


def _relative_error(
    out: torch.Tensor, reference: torch.Tensor, reported_indices: int = 32
) -> Tuple[float, str]:
    """(``||out - ref|| / ||ref||``, where it is not finite), ``inf`` and a text when anything is not."""
    out32 = out.float()
    smallest = torch.finfo(torch.float32).tiny
    error = ((out32 - reference).norm() / reference.norm().clamp_min(smallest)).item()
    if math.isfinite(error):
        return error, ""
    bad_out = ~torch.isfinite(out32.flatten())
    bad_ref = ~torch.isfinite(reference.flatten())
    count = int(bad_out.sum().item())
    nan = int(torch.isnan(out32).sum().item())
    first = torch.nonzero(bad_out).flatten()[:reported_indices].tolist()
    text = (
        f"output: {count} of {out32.numel()} elements are not finite ({nan} NaN, {count - nan} inf), "
        f"first at flat indices {first}; reference: {int(bad_ref.sum().item())} not finite"
    )
    if not count and not bad_ref.any():
        text = "no element is not finite, the float32 norm of the error overflowed"
    return math.inf, text


def report_nonfinite(
    raw_dir: str,
    backend: str,
    mode: str,
    check: str,
    tensor: torch.Tensor,
    seed: int,
    description: str,
) -> None:
    """Write the bug report of one non-finite output of this rank, print it and note it.

    Not a collective: every rank reports for itself. ``check`` is ``eager`` (one call against a float32
    ``dist.all_reduce``) or ``graph`` (a replay against the same calls launched eagerly), ``tensor`` the input it ran on
    and ``seed`` what ``_input_seed`` gave it. The report is Markdown, ready to paste into an issue: the class, the
    input tensor with the seed that regenerates it bit for bit, the elements that are not finite and the command that
    ran it.
    """
    rank, world_size = dist.get_rank(), dist.get_world_size()
    nbytes = tensor.numel() * tensor.element_size()
    from sglang.srt.utils import is_hip

    props = torch.cuda.get_device_properties(tensor.device)
    arch = props.gcnArchName if is_hip() else props.name
    values = tensor.float()
    pointer = tensor.data_ptr()
    header = (
        f"# {backend}: output is not finite "
        f"({mode} mode, {check} check, {nbytes} bytes, rank {rank} of {world_size})"
    )
    text = f"""{header}

`{backend}` returned NaN or inf for a finite {tensor.dtype} input of {nbytes} bytes on rank {rank} of {world_size}.

- {description}
- input: shape {tuple(tensor.shape)}, device `{tensor.device}` ({arch}), contiguous {tensor.is_contiguous()},
  data_ptr % 16 = {pointer % 16}, min {values.min().item():.6g},
  max {values.max().item():.6g}, mean |x| {values.abs().mean().item():.6g}
- environment: torch {torch.__version__}, HIP {torch.version.hip}, CUDA {torch.version.cuda}
- written {time.strftime("%Y-%m-%dT%H:%M:%S")}

The input is regenerated bit for bit by

```python
g = torch.Generator(device="{tensor.device}"); g.manual_seed({seed})
x = torch.randn({tensor.numel()}, dtype={tensor.dtype}, device="{tensor.device}", generator=g)
```

The other ranks use their own seeds, see `_input_seed` in `sglang/auto_tune/all_reduce_worker.py`. Under
`torchrun --nproc-per-node {world_size}` the worker command line was

```
{shlex.join(sys.argv)}
```
"""
    folder = Path(raw_dir) / "bug_reports"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{backend}_{check}_{nbytes}B_rank{rank}.md"
    path.write_text(text)
    print(
        f"[{backend}] the output of the {check} check is not finite on rank {rank}: {description}. Bug report: {path}",
        flush=True,
    )
    add_note(
        raw_dir,
        backend,
        mode,
        "non-finite output",
        f"{check} check, {nbytes}B, rank {rank}: {path}",
    )


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def _spin_cycles_per_us(calibration_time: float) -> float:
    """Cycles ``torch.cuda._sleep`` spins per microsecond here, from a spin of ``calibration_time`` milliseconds."""
    # Measured, never a constant: _sleep counts a clock whose rate differs between GPUs and between builds.
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    cycles, elapsed_ms = 1, 0.0
    while elapsed_ms < calibration_time:
        cycles *= 2
        start.record()
        torch.cuda._sleep(cycles)
        end.record()
        end.synchronize()
        elapsed_ms = start.elapsed_time(end)
    return cycles / (elapsed_ms * 1000)


def time_bursts(
    call: Callable[[], object],
    n_iter: int,
    burst: int,
    spin_time: float,
    cycles_per_us: float,
    barrier: Callable[[], None],
) -> List[Tuple[int, float, float]]:
    """``(iter, t0, t1)`` of every kept call.

    The calls run in bursts of ``burst``, queued back to back behind a spin kernel of ``spin_time`` microseconds, which
    is ``cycles_per_us`` cycles of ``torch.cuda._sleep`` each (see ``_spin_cycles_per_us``), so the
    GPU is busy while the host launches the burst and the start and end events of a call span only the kernels it
    queued. ``t0`` and ``t1`` are those two events in ``time.perf_counter()`` seconds: each burst reads the host clock
    and records an anchor event on the idle queue right after it, and an event's time is the anchor's plus its distance
    from the anchor on the GPU. The ranks of a node share the host clock, so the summary can take the last arrival over
    the ranks.

    The first call of every burst is dropped: the ranks leave the barrier apart, so their spins end apart and that call
    waits for the last rank.
    """
    spin_cycles = int(spin_time * cycles_per_us)
    kept: List[Tuple[int, float, float]] = []
    for begin in range(0, n_iter, burst):
        count = min(burst, n_iter - begin)
        anchor = torch.cuda.Event(enable_timing=True)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(count)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(count)]
        barrier()
        host = time.perf_counter()
        anchor.record()
        torch.cuda._sleep(spin_cycles)
        for start, end in zip(starts, ends):
            start.record()
            call()
            end.record()
        # ``barrier`` synchronizes this rank's device, so every event of the burst has completed when it returns.
        barrier()
        for offset in range(1, count):
            kept.append(
                (
                    begin + offset,
                    host + anchor.elapsed_time(starts[offset]) / 1e3,
                    host + anchor.elapsed_time(ends[offset]) / 1e3,
                )
            )
    return kept


def capture_graph(
    step: Callable[[torch.Tensor], torch.Tensor],
    capture: Optional[Callable[[], ContextManager[None]]],
    inps: List[torch.Tensor],
    barrier: Callable[[], None],
    n_warmup: int,
) -> Tuple[CUDAGraph, torch.Tensor]:
    """Warm ``step`` up eagerly, then capture one call per tensor in ``inps`` back to back into a graph.

    A class that brings no ``capture`` scope is captured plainly, with nothing registered with the peers; whether its
    replay then reads what it should is what ``graph_error`` measures.

    Returns the graph and the output buffer of its last captured call, which a replay writes and ``graph_error`` reads.
    """
    # Eager warm-up first: it builds kernels and workspaces outside the graph. Inside a capture context a non-captured
    # call is a warm-up that returns zeros, so it would not exercise the kernel.
    for _ in range(n_warmup):
        step(inps[0])
    barrier()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    # Exiting ``capture`` registers the captured inputs with the peers. That is a collective, so it runs after the
    # capture ends, on every rank.
    with capture() if capture is not None else contextlib.nullcontext():
        with torch.cuda.graph(graph, stream=stream):
            for x in inps:
                out = step(x)
    # Registration only agreed on the peers' addresses, it did not wait for them. A rank that replays now hands its
    # kernel an address a peer has yet to publish.
    barrier()
    return graph, out


def eager_error(
    backend: AllReduceBackend, inp: torch.Tensor
) -> Tuple[float, str, bool]:
    """(relative error, where it is not finite, whether it reduced into its input) of one call of ``backend``,
    against a float32 ``dist.all_reduce``.

    A collective: every rank calls it for the same sizes. The call gets a copy, because some backends reduce in place,
    so ``inp`` is as it was, and whether it did is what the copy also answers.
    """
    reference = inp.float()
    dist.all_reduce(reference)
    given = inp.clone()
    out = backend.call(given)
    error, bad = _relative_error(out, reference)
    return error, bad, out.data_ptr() == given.data_ptr()


def graph_error(
    step: Callable[[torch.Tensor], torch.Tensor],
    graph: CUDAGraph,
    captured_out: torch.Tensor,
    inps: List[torch.Tensor],
    sources: List[torch.Tensor],
    barrier: Callable[[], None],
) -> Tuple[float, str]:
    """(relative error, where it is not finite) of one graph replay against the same calls launched eagerly.

    The timed path in graph mode is the replay, and the eager check never touches it: a graph registered with a peer
    address that was not published yet reads stale memory and still returns finite numbers. Both sides here run the
    same calls on the same distinct inputs ``sources``, so the loss of the codec itself cancels out and what is left
    is the registration. It is a collective: every rank runs it. The last thing it does is refill each buffer in
    ``inps`` from ``sources``, so the timed calls that follow read the inputs both sides were checked on.
    """
    for x, src in zip(inps, sources):
        x.copy_(src)
    for x in inps:
        out = step(x)
    # A copy, because the next call may write the buffer this output lives in again.
    expected = out.float().clone()
    barrier()
    for x, src in zip(inps, sources):
        x.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    barrier()
    result = _relative_error(captured_out, expected)
    for x, src in zip(inps, sources):
        x.copy_(src)
    return result


def _visible_device(local_rank: int) -> str:
    """The GPU of ``local_rank`` as ``HIP_VISIBLE_DEVICES`` (or ``CUDA_VISIBLE_DEVICES``) names it."""
    visible = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    )
    devices = visible.split(",") if visible else []
    return devices[local_rank] if local_rank < len(devices) else str(local_rank)


class TimingPlan(msgspec.Struct, frozen=True):
    """What every size is timed under, fixed before the first one is.

    Built once in ``main``, from the command line and from the spin calibration this process measured. The timed path
    reads a field of it instead of an ``argparse`` namespace, so no size can be measured under a setting the size
    before it did not see.
    """

    mode: str
    quant: str
    n_iter: int
    burst: int
    n_warmup: int
    ingraph_calls: int
    spin_time: float
    cycles_per_us: float
    raw_dir: str


@torch.inference_mode()
def run_backend(
    timing: TimingPlan,
    backend: AllReduceBackend,
    device: torch.device,
    size: int,
    barrier: Callable[[], None],
) -> List[Dict[str, object]]:
    """The rows of one rank for one backend at one size (``round`` is added by the caller).

    A collective, every rank runs it for the same sizes. First the precision: the backend's output against a float32
    ``dist.all_reduce`` of the same input and, in graph mode, a graph replay against the same calls launched eagerly;
    the larger error is every row's ``precision_error``, ``inf`` when an output is not finite (and a bug report is
    written, see ``report_nonfinite``). Then ``n_warmup`` calls or replays, a barrier, and the timed bursts of
    ``time_bursts``. In graph mode ``ingraph_calls`` calls are captured into a graph and one replay is one timed call.
    """
    rank = dist.get_rank()
    seed = _input_seed(rank, size, "timed")
    inp = _random_input(size // 2, device, seed)
    error, bad, in_place = eager_error(backend, inp)

    def step(x: torch.Tensor) -> torch.Tensor:
        # What is timed is one out-of-place all-reduce, the call a server makes. A backend that reduces into its
        # input is given a copy, the way ``GroupCoordinator._all_reduce_out_place`` clones for PyMscclpp and for its
        # own in-place fallback, so that copy is counted where the server pays it.
        return backend.call(x.clone() if in_place else x)

    if bad:
        report_nonfinite(
            timing.raw_dir, backend.name, timing.mode, "eager", inp, seed, bad
        )
    if timing.mode == "graph":
        inps = [
            _random_input(size // 2, device, _input_seed(rank, size, f"timed-{i}"))
            for i in range(timing.ingraph_calls)
        ]
        graph, captured = capture_graph(
            step, backend.capture, inps, barrier, timing.n_warmup
        )
        # Warm the replay up, with a barrier after each so the ranks stay together. None of this is timed.
        for _ in range(timing.n_warmup):
            graph.replay()
            barrier()
        graph_seed = _input_seed(rank, size, f"graph-{timing.ingraph_calls - 1}")
        sources = [
            _random_input(size // 2, device, _input_seed(rank, size, f"graph-{i}"))
            for i in range(timing.ingraph_calls)
        ]
        replay_error, bad = graph_error(step, graph, captured, inps, sources, barrier)
        if bad:
            report_nonfinite(
                timing.raw_dir, backend.name, timing.mode, "graph", sources[-1], graph_seed, bad
            )  # fmt: skip
        error = max(error, replay_error)
        call: Callable[[], object] = graph.replay
    else:
        for _ in range(timing.n_warmup):
            step(inp)

        def call() -> torch.Tensor:
            return step(inp)
    barrier()
    kept = time_bursts(
        call=call,
        n_iter=timing.n_iter,
        burst=timing.burst,
        spin_time=timing.spin_time,
        cycles_per_us=timing.cycles_per_us,
        barrier=barrier,
    )
    return [
        {
            "iter": i,
            "device": _visible_device(device.index),
            "size": size,
            "backend": backend.name,
            "mode": timing.mode,
            "quant": timing.quant,
            "t0": t0,
            "t1": t1,
            "precision_error": error,
        }
        for i, t0, t1 in kept
    ]


def time_size(
    timing: TimingPlan,
    backend: AllReduceBackend,
    device: torch.device,
    size: int,
    barrier: Callable[[], None],
    group: ProcessGroup,
) -> List[Dict[str, object]]:
    """``run_backend`` at one size, or ``[]`` when the backend declines the size or fails on any rank.

    A rank that skipped the size while the others go on into its collectives would leave them waiting, so the check
    and the outcome are agreed across the ranks. A rank that raised inside a collective is past saving here; that is
    what the launcher's ``--run-timeout`` is for.
    """
    rank = dist.get_rank()
    barrier()
    try:
        reason = backend.check(
            torch.empty(size // 2, dtype=torch.bfloat16, device=device)
        )
    except Exception as error:
        reason = f"check raised {type(error).__name__}: {error}"
    if not agree(reason is None, group):
        if rank == 0:
            print(
                f"[{backend.name}] {size}B: skipped, {reason or 'another rank declined the tensor'}",
                flush=True,
            )
        return []
    rows: List[Dict[str, object]] = []
    failure = None
    try:
        rows = run_backend(
            timing=timing,
            backend=backend,
            device=device,
            size=size,
            barrier=barrier,
        )
    except Exception as error:
        failure = f"timing raised {type(error).__name__}: {error}"
    ok = agree(failure is None, group)
    if not ok and rank == 0:
        print(
            f"[{backend.name}] {size}B: dropped, {failure or 'another rank failed while timing'}",
            flush=True,
        )
    # Give this size's cached blocks back to the driver, so the next size does not run out of memory. Synchronize
    # first: a block is free only once the kernels that read it are done. The communicator's own workspaces are still
    # referenced, so they stay.
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    barrier()
    return rows if ok else []


# ---------------------------------------------------------------------------
# The process
# ---------------------------------------------------------------------------


class StackWatchdog:
    """Where every rank stands when the run stops making progress.

    The worker calls ``beat`` whenever it passes a point it should reach again soon. A pending dump that nothing
    cancelled fires after ``period_s``, so a dump means that no beat arrived for that long, not that the run is slow. A
    rank caught inside ``torch.cuda.synchronize`` is waiting on a kernel, one inside ``barrier`` or
    ``all_gather_object`` is waiting on a peer, and reading the eight ranks together says which of the two happened.
    Every rank writes ``<directory>/rank<n>.txt``; rank 0 also prints the last ``tail_lines`` of all of them to stderr
    when they grow.
    ``period_s`` 0 arms nothing. ``faulthandler`` is process-wide, so there is one watchdog per process.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        period_s: float,
        directory: str,
        tail_lines: int = 8,
    ) -> None:
        self.period_s = period_s
        self.tail_lines = tail_lines
        self.stream: Optional[TextIO] = None
        if period_s <= 0:
            return
        os.makedirs(directory, exist_ok=True)
        self.stream = open(os.path.join(directory, f"rank{rank}.txt"), "w")
        faulthandler.enable(file=self.stream, all_threads=True)
        faulthandler.dump_traceback_later(period_s, file=self.stream)
        if rank == 0:
            paths = [
                os.path.join(directory, f"rank{other}.txt")
                for other in range(world_size)
            ]
            threading.Thread(
                target=self.report, args=(paths,), name="stack-report", daemon=True
            ).start()

    def beat(self) -> None:
        """The worker is still moving: drop the pending dump and wait another ``period_s``."""
        if self.stream is not None:
            faulthandler.cancel_dump_traceback_later()
            faulthandler.dump_traceback_later(self.period_s, file=self.stream)

    def close(self) -> None:
        """Stop the dumps and close the file, so a finished worker leaves nothing armed."""
        if self.stream is not None:
            faulthandler.cancel_dump_traceback_later()
            self.stream.close()
            self.stream = None

    def report(self, paths: Sequence[str]) -> None:
        """Print the tail of every rank's dump to this terminal, while there are new dumps."""
        seen = [-1] * len(paths)
        while True:
            time.sleep(self.period_s)
            sizes = [
                os.path.getsize(path) if os.path.exists(path) else -1 for path in paths
            ]
            if sizes == seen:  # nobody dumped since the last look: the run is moving
                continue
            seen = sizes
            parts = ["\n===== where each rank is ====="]
            for other, path in enumerate(paths):
                try:
                    with open(path) as handle:
                        lines = handle.readlines()
                except OSError:
                    lines = []
                tail = "".join(lines[-self.tail_lines :]).rstrip() or "(no dump yet)"
                parts.append(f"--- rank {other} ---\n{tail}")
            print("\n".join(parts), file=sys.stderr, flush=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Time one all-reduce backend per message size, per call, eagerly or in a CUDA graph."
    )
    parser.add_argument(
        "--reduce-backend",
        required=True,
        help="The communicator to time, as the scan names it: a full class name, or <class name>@<regime> for a "
        "class that competes at two regimes.",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="eager",
        help="eager (default): one launched call per iteration. graph: one replay of a captured graph per iteration.",
    )
    parser.add_argument(
        "--round",
        type=int,
        default=0,
        help="The launcher round this process belongs to, written to every row. Default 0.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Rank 0 prints the scan.",
    )
    add_run_arguments(parser)
    return parse_checked(parser, argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if "LOCAL_RANK" not in os.environ:
        sys.exit(
            "Needs one process per GPU:\n"
            "python -m torch.distributed.run --standalone --nproc_per_node=8 -m sglang.auto_tune.all_reduce_worker "
            "--reduce-backend <class name> ..."
        )
    # The openers read a class's attributes the way the scanned source declares them, so the source the scan read has
    # to be the source this process imports. Before anything is timed, because the timings would mean nothing. A tree
    # the run did not name was not scanned, so it brings no class to check.
    for package, scanned_dir in (
        ("aiter", args.aiter_dir),
        ("sglang", args.sglang_dir),
    ):
        if scanned_dir is None:
            continue
        mismatch = unscanned_source(package, scanned_dir)
        if mismatch:
            sys.exit(f"the results cannot be guaranteed correct: {mismatch}")
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    watchdog = StackWatchdog(rank, world_size, args.stack_period_s, args.stack_dir)
    dist.init_process_group(
        backend="nccl", init_method="env://", rank=rank, world_size=world_size
    )
    # Custom all-reduce, QuickReduce and PyNccl attach to a gloo process group, as in the server. The group spans the
    # world, so this process is a member of it and never gets the non-member sentinel ``new_group`` may return.
    group = cast(ProcessGroup, dist.new_group(backend="gloo"))

    def barrier() -> None:
        torch.cuda.synchronize()
        dist.barrier(group=group)
        # Leaving a barrier is the worker's proof of progress: every rank was here.
        watchdog.beat()

    plan = plan_scanned_backends(
        **scan_kwargs(args), verbose=args.verbose and rank == 0
    )
    backend: Optional[AllReduceBackend] = None
    try:
        if args.reduce_backend not in plan:
            sys.exit(
                f"{args.reduce_backend} is not a backend of the scan. The scan has: {', '.join(plan)}"
            )
        backend, why = open_backend(
            plan[args.reduce_backend]["params"], group, device, args.fly_algorithm
        )
        if backend is None:
            # A backend that cannot run in this setup is a skip, not a failed run.
            if rank == 0:
                print(
                    f"[{args.reduce_backend}] skipped: could not be opened here, {why}",
                    flush=True,
                )
                add_note(
                    args.raw_results_dir,
                    args.reduce_backend,
                    args.mode,
                    "not opened",
                    why,
                )
            return
        prep_error = ""
        try:
            backend.prepare(args.sizes)
        except Exception as error:
            prep_error = f"{type(error).__name__}: {error}"
            print(
                f"[rank {rank}] {args.reduce_backend} prepare failed: {prep_error}",
                file=sys.stderr,
                flush=True,
            )
        if not agree(not prep_error, group):
            if rank == 0:
                add_note(
                    args.raw_results_dir,
                    args.reduce_backend,
                    args.mode,
                    "prepare failed",
                    prep_error or "another rank failed during prepare()",
                )
            return
        timing = TimingPlan(
            mode=args.mode,
            quant=args.qr_quant,
            n_iter=args.n_iter,
            burst=args.burst,
            n_warmup=args.warmup,
            ingraph_calls=args.ingraph_calls,
            spin_time=args.spin_time,
            # Calibrated once: the rate of the spin clock does not change between the sizes.
            cycles_per_us=_spin_cycles_per_us(args.calibration_time),
            raw_dir=args.raw_results_dir,
        )
        rows: List[Dict[str, object]] = []
        for size in args.sizes:
            rows += time_size(
                timing=timing,
                backend=backend,
                device=device,
                size=size,
                barrier=barrier,
                group=group,
            )
        gathered: List[Optional[List[Dict[str, object]]]] = [None] * world_size
        dist.all_gather_object(gathered, rows, group=group)
        if rank != 0:
            return
        every_row = [
            {"round": args.round, **row} for part in gathered for row in part or []
        ]
        if not every_row:
            print(
                f"[{args.reduce_backend}] {args.mode}: skipped: it declined every size, nothing written",
                flush=True,
            )
            add_note(
                args.raw_results_dir, args.reduce_backend, args.mode, "declined every size",
                "no size passed the backend's own check",
            )  # fmt: skip
            return
        # Collected before the CSV is written: a setup that cannot be collected must not leave a CSV without meta.
        meta = collect_meta(args, world_size)
        # How this backend was opened, so the server can open the same one without scanning any source.
        meta["opener"] = plan[args.reduce_backend]["params"]
        said = ""
        if args.mode == "graph":
            # Only the class's own capture scope registers the captured buffers with the peers, and most classes
            # bring none. Both are timed, so both are said here and kept beside the rows: a graph captured plainly
            # is a weaker measurement, even when its ``precision_error`` comes out small.
            own = backend.has_own_capture
            meta["capture"] = "own" if own else "none"
            said = (
                " (captured in the class's own capture())"
                if own
                else " (captured plainly: the class brings no capture())"
            )
        path = write_results(
            every_row, meta, args.raw_results_dir, args.reduce_backend, args.mode
        )
        print(
            f"[{args.reduce_backend}] {args.mode}: written to {path}{said}", flush=True
        )
    finally:
        # Close together: a rank that frees its IPC buffers early can leave a peer still using them.
        torch.cuda.synchronize()
        dist.barrier(group=group)
        if backend is not None:
            try:
                backend.close()
            except Exception as error:
                print(
                    f"[rank {rank}] closing {args.reduce_backend} raised {type(error).__name__}: {error}",
                    file=sys.stderr,
                )
        dist.destroy_process_group()
        watchdog.close()


if __name__ == "__main__":
    main()
