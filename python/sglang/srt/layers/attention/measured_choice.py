"""Choose among interchangeable attention kernels by timing them on the call's own tensors.

Shared by diffusion's attention backend autotune and the vision `auto` attention
backend. Which kernel is fastest depends on the GPU, the head size and the sequence
layout, and synthetic shapes misjudge it: the real inputs are often strided views of
a packed qkv buffer, which some kernels take more slowly than dense ones.

A call under a millisecond is timed twice. Back to back, it costs whichever of its
host work and its GPU work is longer; queued behind a GPU sleep, it costs its GPU
work alone. A layer runs in one regime or the other depending on everything around
it, so a candidate replaces the incumbent only when it is clearly faster back to
back and no slower on the GPU. Longer calls are GPU bound and are timed together in
one window, in turn and back again: GPU clocks drop by about 10% over the first
~50 ms of heavy work (measured on B200), so kernels timed one after another would
each meet different clocks.
"""

from __future__ import annotations

import functools
import math
import time
from typing import Any, Callable, Iterable, Mapping, Optional

import msgspec
import torch

# A candidate has to beat the incumbent by more than the spread of these timings.
MIN_RELATIVE_GAIN = 0.02
WARMUP_ITERS = 3
TIMED_ITERS = 8
# Every kernel is timed this many times, starting from a different one each round,
# and keeps its median.
ROUNDS = 3
# A kernel that disagrees this much is not computing the same attention,
# whatever its timing says.
MAX_OUTPUT_DEVIATION = 0.05
# Enough timed work per measurement for a stable mean; long calls need fewer repeats.
_TIMED_WORK_MS = 5.0
# From this long, a call is GPU bound whatever host work it carries.
_LONG_CALL_MS = 1.0
# Calls slower than this are GPU bound however much host work they carry,
# so the GPU-only timing need not wait for more of their host work to queue.
_HOST_WORK_CEILING_MS = 0.2
# A candidate this much slower than another kernel in both timings cannot win,
# whatever the clocks do; it is timed no further. The incumbent is the baseline
# and is always timed in full.
_HOPELESS_RATIO = 1.25


class Timing(msgspec.Struct, frozen=True):
    """Milliseconds per call: back to back (host gaps included), and GPU work only."""

    wall_ms: float
    gpu_ms: float

    def ratios_to(self, other: Timing) -> tuple[float, float]:
        return (
            self.wall_ms / max(other.wall_ms, 1e-6),
            self.gpu_ms / max(other.gpu_ms, 1e-6),
        )

    def __str__(self) -> str:
        return f"{self.wall_ms:.3f}/{self.gpu_ms:.3f}ms"


class Measurement(msgspec.Struct, frozen=True):
    """The outcome of one choice: the incumbent's label unless a candidate won clearly.

    ``first_ms`` is each agreeing kernel's first call on these inputs, synchronized;
    less its wall time, it is what meeting a new shape costs that kernel.
    """

    winner: str
    timings: dict[str, Timing]
    rejected: dict[str, str]
    first_ms: dict[str, float] = {}

    def report(self) -> str:
        timed = ", ".join(f"{label} {timing}" for label, timing in self.timings.items())
        skipped = "".join(f", {label}: {why}" for label, why in self.rejected.items())
        return f"wall/gpu: {timed}{skipped}"


@functools.lru_cache(maxsize=None)
def _sleep_cycles_per_ms(device_index: int) -> float:
    del device_index  # one calibration per device, run on the current one
    cycles = 1 << 22
    torch.cuda.synchronize()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    torch.cuda._sleep(cycles)
    end.record()
    end.synchronize()
    return cycles / max(start.elapsed_time(end), 1e-3)


def _elapsed_ms(
    run: Callable[[], Any], *, iters: int, queue_behind_ms: float = 0.0
) -> float:
    torch.cuda.synchronize()
    if queue_behind_ms > 0:
        torch.cuda._sleep(
            int(queue_behind_ms * _sleep_cycles_per_ms(torch.cuda.current_device()))
        )
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(iters):
        run()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def time_round(
    runs: Mapping[str, Callable[[], Any]], *, incumbent: str
) -> dict[str, Timing]:
    """One timing of each call in ``runs``, all of which have run before, so
    compiles and plans are done. A long call that is hopeless next to the
    fastest, the incumbent's too, is timed only once: no noise of one long call
    closes that gap."""
    probes = {label: _elapsed_ms(run, iters=1) for label, run in runs.items()}
    fastest_ms = min(probes.values())
    timings = {
        label: Timing(wall_ms=probe_ms, gpu_ms=probe_ms)
        for label, probe_ms in probes.items()
        if probe_ms >= _LONG_CALL_MS and probe_ms > _HOPELESS_RATIO * fastest_ms
    }
    timed = {label: run for label, run in runs.items() if label not in timings}
    if fastest_ms >= _LONG_CALL_MS:
        timings.update(_interleaved(timed, fastest_ms=fastest_ms))
    else:
        for label, run in timed.items():
            timings[label] = _back_to_back_and_queued(run, probe_ms=probes[label])
    return timings


def _interleaved(
    runs: Mapping[str, Callable[[], Any]], *, fastest_ms: float
) -> dict[str, Timing]:
    labels = list(runs)
    cycles = 2 * max(1, math.ceil(_TIMED_WORK_MS / (2 * fastest_ms)))
    order = [
        label
        for cycle in range(cycles)
        for label in (labels if cycle % 2 == 0 else labels[::-1])
    ]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(order) + 1)]
    torch.cuda.synchronize()
    events[0].record()
    for index, label in enumerate(order):
        runs[label]()
        events[index + 1].record()
    events[-1].synchronize()
    totals = dict.fromkeys(labels, 0.0)
    for index, label in enumerate(order):
        totals[label] += events[index].elapsed_time(events[index + 1])
    return {
        label: Timing(wall_ms=total / cycles, gpu_ms=total / cycles)
        for label, total in totals.items()
    }


def _back_to_back_and_queued(run: Callable[[], Any], *, probe_ms: float) -> Timing:
    iters = min(TIMED_ITERS, max(2, math.ceil(_TIMED_WORK_MS / max(probe_ms, 1e-3))))
    for _ in range(WARMUP_ITERS):
        run()
    wall_ms = _elapsed_ms(run, iters=iters)
    # The sleep has to outlast enqueuing every call; a call that waits on the GPU
    # drains the queue anyway, and is charged its host gaps as GPU time.
    host_ms = min(wall_ms, _HOST_WORK_CEILING_MS)
    gpu_ms = _elapsed_ms(run, iters=iters, queue_behind_ms=1.5 * host_ms * iters + 0.05)
    return Timing(wall_ms=wall_ms, gpu_ms=min(gpu_ms, wall_ms))


def _leading_tensor(out: Any) -> Any:
    return out[0] if isinstance(out, (tuple, list)) else out


def outputs_agree(
    got: Any,
    want: Any,
    *,
    max_deviation: float = MAX_OUTPUT_DEVIATION,
    max_relative_l2: Optional[float] = None,
) -> bool:
    """Whether ``got`` computes the same attention as ``want``: the largest
    difference relative to ``want``'s largest value, and optionally the relative
    L2 error, stay within bounds."""
    got, want = _leading_tensor(got), _leading_tensor(want)
    if not (isinstance(got, torch.Tensor) and isinstance(want, torch.Tensor)):
        return False
    if got.shape != want.shape:
        return False
    got, want = got.float(), want.float()
    difference = got - want
    if not bool(torch.isfinite(difference).all()):
        return False
    scale = want.abs().max().clamp_min(1e-3)
    if difference.abs().max() / scale > max_deviation:
        return False
    if max_relative_l2 is None:
        return True
    return bool(difference.norm() <= max_relative_l2 * want.norm().clamp_min(1e-6))


def replaces_incumbent(timing: Timing, incumbent: Timing, min_gain: float) -> bool:
    wall_ratio, gpu_ratio = timing.ratios_to(incumbent)
    return wall_ratio < 1.0 - min_gain and gpu_ratio <= 1.0


def no_slower(timing: Timing, incumbent: Timing) -> bool:
    return max(timing.ratios_to(incumbent)) <= 1.0


def _hopeless(timing: Timing, others: Iterable[Timing]) -> bool:
    return any(min(timing.ratios_to(other)) >= _HOPELESS_RATIO for other in others)


def _median(samples: list[Timing]) -> Timing:
    middle = len(samples) // 2
    return Timing(
        wall_ms=sorted(sample.wall_ms for sample in samples)[middle],
        gpu_ms=sorted(sample.gpu_ms for sample in samples)[middle],
    )


def _first_call(run: Callable[[], Any]) -> tuple[Any, float]:
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    started = time.perf_counter()
    output = run()
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return output, (time.perf_counter() - started) * 1e3


def _agreeing(
    *,
    incumbent: str,
    runs: Mapping[str, Callable[[], Any]],
    agrees: Callable[[Any, Any], bool],
    rejected: dict[str, str],
    first_ms: dict[str, float],
) -> list[str]:
    """The incumbent, then each candidate that runs and matches its output."""
    reference, first_ms[incumbent] = _first_call(runs[incumbent])
    contenders = [incumbent]
    for label, run in runs.items():
        if label == incumbent:
            continue
        try:
            output, first_ms[label] = _first_call(run)
            agreed = agrees(output, reference)
            del output
        except Exception as exc:
            rejected[label] = f"failed ({type(exc).__name__}: {exc})"
            continue
        if agreed:
            contenders.append(label)
        else:
            rejected[label] = f"disagrees with {incumbent}"
    return contenders


def choose_fastest(
    *,
    incumbent: str,
    runs: Mapping[str, Callable[[], Any]],
    timer: Callable[..., dict[str, Timing]],
    agrees: Callable[[Any, Any], bool] = outputs_agree,
    min_relative_gain: float = MIN_RELATIVE_GAIN,
    rounds: int = ROUNDS,
) -> Measurement:
    """The candidate in ``runs`` that improves most on the incumbent, if any does.

    ``runs`` maps labels to zero-argument calls on the same inputs and includes
    ``incumbent``; ``timer(runs, incumbent=...)`` times one round of them, as
    `time_round` does. A candidate that raises or disagrees with the incumbent's
    output is skipped. One whose median back-to-back time is not
    ``min_relative_gain`` below the incumbent's, or whose median GPU time is
    above it, never replaces it. If timing fails, the incumbent stays.
    """
    rejected: dict[str, str] = {}
    first_ms: dict[str, float] = {}
    contenders = _agreeing(
        incumbent=incumbent,
        runs=runs,
        agrees=agrees,
        rejected=rejected,
        first_ms=first_ms,
    )
    samples: dict[str, list[Timing]] = {label: [] for label in contenders}
    for round_index in range(rounds):
        if len(contenders) == 1:
            break
        shift = round_index % len(contenders)
        order = contenders[shift:] + contenders[:shift]
        try:
            timed = timer({label: runs[label] for label in order}, incumbent=incumbent)
        except Exception as exc:
            rejected["timing"] = f"failed ({type(exc).__name__}: {exc})"
            return Measurement(
                winner=incumbent, timings={}, rejected=rejected, first_ms=first_ms
            )
        for label, timing in timed.items():
            samples[label].append(timing)
        latest = {label: samples[label][-1] for label in contenders}
        contenders = [
            label
            for label in contenders
            if label == incumbent or not _hopeless(latest[label], latest.values())
        ]

    timings = {label: _median(timed) for label, timed in samples.items() if timed}
    if incumbent not in timings:
        return Measurement(
            winner=incumbent, timings=timings, rejected=rejected, first_ms=first_ms
        )
    baseline = timings[incumbent]
    eligible = [
        label
        for label in contenders
        if label != incumbent
        and replaces_incumbent(timings[label], baseline, min_relative_gain)
    ]
    winner = min(
        eligible,
        key=lambda label: max(timings[label].ratios_to(baseline)),
        default=incumbent,
    )
    return Measurement(
        winner=winner, timings=timings, rejected=rejected, first_ms=first_ms
    )
