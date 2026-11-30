"""Bounded device-time samples for reversible interval trials."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import isfinite, lcm
from random import Random
from statistics import fmean, median
from typing import NamedTuple

import torch
import torch.distributed as dist

from sglang.srt.model_executor.forward_mode import ForwardMode

MIN_TIMINGS = 32
MIN_PHASE_TIMINGS = 20  # One full P95 rank per observed phase.
MIN_SHAPE_TIMINGS = 8
MIN_COVERAGE = 0.75
MIN_ROUTING_OVERLAP = 0.75
MIN_PHASE_OVERLAP = 0.75
MAX_FORWARD_P95_RATIO = 1.02
MAX_SUBGROUP_P95_RATIO = 1.03
MAX_AMORTIZED_TIME_RATIO = 0.99

INSUFFICIENT_COVERAGE = "insufficient coverage"
INSUFFICIENT_GAIN = "insufficient amortized gain"
P95_REGRESSION = "forward P95 regression"
RETAINED = "retained"
_DECODE_MODES = (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.IDLE)
_MAX_CACHED_STAGING_BYTES = 1 << 20


def _context_bucket(seq_lens_sum, batch_size):
    return seq_lens_sum // (128 * max(batch_size, 1))


def _forward_phase(shapes):
    """Classify one shared forward from the modes of its active ranks."""
    phases = set()
    for shape in shapes:
        if shape is None:
            return "unknown"
        mode = ForwardMode(shape[0])
        if mode == ForwardMode.IDLE:
            continue
        if mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            phases.add("decode")
        elif mode == ForwardMode.EXTEND:
            phases.add("prefill")
        else:
            phases.add(mode.name.lower())
    return next(iter(phases)) if len(phases) == 1 else "mixed"


@dataclass
class TimingWindow:
    samples: dict
    incomplete: int = 0
    all_idle: int = 0
    missing_batch_metadata: int = 0
    incomplete_by_phase: dict[str, int] = field(default_factory=dict)
    by_rank: tuple[TimingWindow, ...] = ()

    def by_phase(self):
        windows = {
            phase: TimingWindow({}, incomplete=n)
            for phase, n in self.incomplete_by_phase.items()
        }
        for shape, rows in self.samples.items():
            phase = _forward_phase(shape)
            if phase not in windows:
                windows[phase] = TimingWindow({})
            windows[phase].samples[shape] = rows
        return windows

    @property
    def active_complete(self):
        return sum(map(len, self.samples.values()))

    @property
    def eligible(self):
        return self.active_complete + self.incomplete

    def coverage(self, matched=None):
        eligible = self.eligible
        coverage = {
            "scheduled": eligible + self.all_idle,
            "all_idle": self.all_idle,
            "active_complete": self.active_complete,
            "incomplete": self.incomplete,
            "missing_batch_metadata": self.missing_batch_metadata,
        }
        if matched is not None:
            coverage["matched_fraction"] = matched / eligible if eligible else None
        return coverage

    def shape_fractions(self):
        total = self.active_complete
        return {
            shape: len(rows) / total for shape, rows in self.samples.items() if rows
        }

    def samples_in_repeated_shapes(self):
        return sum(
            len(rows)
            for rows in self.samples.values()
            if len(rows) >= MIN_SHAPE_TIMINGS
        )


@dataclass
class IntervalTrial:
    previous: int
    baseline: TimingWindow | None
    baseline_tax: float
    first_check: int
    recorder_generation: int
    routing_counts: torch.Tensor | None
    check_ms: float = 0.0
    written_offset: int | None = None

    def accepts_window(self, ring, step):
        return self.recorder_generation == ring.generation and (
            self.written_offset is None
            or ring.samples_written - step == self.written_offset
        )

    def decide(self, observed, check_tax, route_overlap, *, colocated=False):
        _, details = compare_trial(
            self.baseline, observed, self.baseline_tax, check_tax
        )
        if colocated:
            phases, phase_overlap = _compare_phase_tails(self.baseline, observed)
            details["by_phase"] = phases
            details["phase_mix_overlap"] = phase_overlap
            outcomes = {phase["outcome"] for phase in phases.values()}
            if (
                details["outcome"] == INSUFFICIENT_COVERAGE
                or INSUFFICIENT_COVERAGE in outcomes
            ):
                details["outcome"] = INSUFFICIENT_COVERAGE
            elif phase_overlap < MIN_PHASE_OVERLAP:
                details["outcome"] = "phase mix changed"
            elif P95_REGRESSION in outcomes:
                details["outcome"] = P95_REGRESSION
        if details["outcome"] == RETAINED and self.baseline.by_rank:
            details.update(
                _compare_rank_tails(self.baseline, observed, colocated=colocated)
            )
        details["routing_overlap"] = route_overlap
        if details["outcome"] != INSUFFICIENT_COVERAGE and (
            route_overlap is None or route_overlap < MIN_ROUTING_OVERLAP
        ):
            details["timing_outcome"] = details["outcome"]
            details["outcome"] = (
                "insufficient routing data"
                if route_overlap is None
                else "routing mix changed"
            )
        return details["outcome"] == RETAINED, details


@dataclass
class RejectedTrial:
    batch_mix: dict | None
    routing_counts: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class _BatchShape:
    execution_mode: ForwardMode
    batch_size: int = 0
    num_tokens: int = 0
    context_bucket: int | None = None
    prefill_shape: tuple[int, ...] = ()
    pending_seq_lens: torch.Tensor | None = None

    def ready_key(self, phase_mode: ForwardMode, can_run_graph: bool):
        if phase_mode == ForwardMode.IDLE:
            return (int(phase_mode), can_run_graph)
        context = self.context_bucket
        if self.pending_seq_lens is not None:
            lengths = self.pending_seq_lens[: self.batch_size]
            context = _context_bucket(int(lengths.sum()), self.batch_size)
        key = (
            int(phase_mode),
            self.batch_size,
            self.num_tokens,
            context,
            *self.prefill_shape,
        )
        if phase_mode != self.execution_mode:
            key += (int(self.execution_mode),)
        return (*key, can_run_graph)


class _RankTiming(NamedTuple):
    shape: tuple | None
    milliseconds: float | None
    missing_metadata: bool = False


@dataclass(slots=True)
class _ForwardTiming:
    step: int
    phase_mode: ForwardMode | None
    batch_shape: _BatchShape | None
    start: torch.Event | None = None
    end: torch.Event | None = None
    can_run_graph: bool = False
    sample: _RankTiming | None = None

    def read(self):
        if self.sample is not None:
            return self.sample
        phase = (int(self.phase_mode),) if self.phase_mode is not None else None
        if self.batch_shape is None:
            return _RankTiming(phase, None, missing_metadata=True)
        if not self.end.query():
            return _RankTiming(phase, None)
        milliseconds = self.start.elapsed_time(self.end)
        if not isfinite(milliseconds) or milliseconds <= 0:
            return _RankTiming(phase, None)
        # Only the ready key may read the pinned sequence lengths. The object
        # collective receives host scalars, never a pending copy or event.
        shape = self.batch_shape.ready_key(self.phase_mode, self.can_run_graph)
        return _RankTiming(shape, milliseconds)


class ForwardSampler:
    def __init__(self):
        self.stride = 0
        self.block_end = 0
        self.sample_step = 0

    def due(self, step, interval):
        """Pick the same jittered step on every rank, independently of local traffic."""
        stride = (interval + MIN_TIMINGS - 1) // MIN_TIMINGS
        if stride == 1:
            return True
        if stride != self.stride or step >= self.block_end:
            start = step - step % stride
            self.stride = stride
            self.block_end = start + stride
            self.sample_step = start + Random(start).randrange(stride)
        return step == self.sample_step


class ForwardTimings:
    def __init__(self, *, colocated=False, full_attention_dp=False):
        self.colocated = colocated
        self.full_attention_dp = full_attention_dp
        self.events = deque(maxlen=256)
        self._staging = {}
        self._staging_bytes = 0

    def _capture_batch_shape(self, batch):
        mode = batch.forward_mode
        if mode == ForwardMode.IDLE:
            return _BatchShape(mode)
        if batch.input_ids is None:
            return None
        size = batch.batch_size
        prefill_shape = ()
        if mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
            queries = getattr(batch, "extend_seq_lens_cpu", None)
            prefixes = getattr(batch, "extend_prefix_lens_cpu", None)
            if not isinstance(queries, (list, tuple)) or not isinstance(
                prefixes, (list, tuple)
            ):
                return None
            if len(queries) != size or len(prefixes) != size:
                return None
            # For q new queries after p cached tokens, the visible key lengths
            # are p+1 through p+q. Bucket the query-weighted context length.
            query_tokens = visible_keys = 0
            for q, p in zip(queries, prefixes):
                if not isinstance(q, int) or not isinstance(p, int):
                    return None
                query_tokens += q
                visible_keys += q * p + q * (q + 1) // 2
            prefill_shape = (query_tokens, _context_bucket(visible_keys, query_tokens))
            if self.colocated and mode == ForwardMode.MIXED:
                prefill = getattr(batch, "mixed_prefill_reqs", None)
                if not isinstance(prefill, int) or not 0 <= prefill <= size:
                    return None
                prefill_shape += (prefill,)
        seq_lens_sum = getattr(batch, "seq_lens_sum", None)
        pending = None
        if not isinstance(seq_lens_sum, int):
            lengths = getattr(batch, "seq_lens_cpu", None)
            if lengths is None or lengths.ndim != 1 or lengths.numel() < size:
                lengths = getattr(batch, "seq_lens", None)
                if lengths is None or lengths.ndim != 1 or lengths.numel() < size:
                    return None
            lengths = lengths[:size]
            if lengths.device.type == "cpu":
                seq_lens_sum = int(lengths.sum())
            else:
                # Queue the copy before the start event on the same stream.
                pending = self._stage_seq_lens(lengths)
        context = _context_bucket(seq_lens_sum, size) if pending is None else None
        return _BatchShape(
            mode, size, batch.input_ids.numel(), context, prefill_shape, pending
        )

    def _stage_seq_lens(self, lengths):
        size = lengths.numel()
        capacity = 1 << max(size - 1, 0).bit_length()
        key = (lengths.dtype, capacity)
        free = self._staging.get(key)
        if free:
            pending = free.pop()
            self._staging_bytes -= pending.nbytes
        else:
            pending = torch.empty(
                capacity, device="cpu", dtype=lengths.dtype, pin_memory=True
            )
        pending[:size].copy_(lengths, non_blocking=True)
        return pending

    def begin(self, step, batch):
        # Read host metadata before forward mutates batch sizes for padding.
        shape = self._capture_batch_shape(batch)
        phase = batch.forward_mode
        if (
            self.colocated
            and phase == ForwardMode.EXTEND
            and getattr(batch, "mixed_prefill_reqs", None) == 0
        ):
            # DP attention can run decode requests through the extend graph.
            # Attribute their time to decode, but match the actual execution shape.
            phase = ForwardMode.DECODE
        if shape is None:
            # The batch size or context may be missing while its mode is known.
            self.events.append(
                _ForwardTiming(step, phase if self.colocated else None, None)
            )
            return None
        module = torch.get_device_module()
        start = module.Event(enable_timing=True)
        end = module.Event(enable_timing=True)
        start.record()
        return _ForwardTiming(step, phase, shape, start, end)

    def finish(self, timing, can_run_graph):
        timing.end.record()
        timing.can_run_graph = can_run_graph
        self.events.append(timing)

    def collect(self, group, rank, group_size):
        local = {}
        for timing in self.events:
            sample = local[timing.step] = timing.read()
            if sample.milliseconds is not None and timing.batch_shape is not None:
                pending = timing.batch_shape.pending_seq_lens
                # The copied data was read after the end event. Reuse only
                # consumed buffers, never entries we dropped while in flight.
                if pending is not None:
                    timing.sample = sample
                    timing.batch_shape = None
                    if (
                        self._staging_bytes + pending.nbytes
                        <= _MAX_CACHED_STAGING_BYTES
                    ):
                        key = (pending.dtype, pending.numel())
                        self._staging.setdefault(key, []).append(pending)
                        self._staging_bytes += pending.nbytes
        ranks = [None] * group_size if rank == 0 else None
        dist.gather_object(local, ranks, dst=0, group=group)
        if rank == 0:
            return self._summarize(ranks)
        return None

    def _summarize(self, ranks):
        observations = defaultdict(list)
        by_rank = (
            tuple(TimingWindow(defaultdict(list)) for _ in ranks)
            if self.full_attention_dp
            else ()
        )
        incomplete_by_phase = defaultdict(int)
        steps = set().union(*ranks)
        incomplete = 0
        idle = 0
        missing_metadata = 0
        for step in steps:
            samples = [rows.get(step) for rows in ranks]
            shapes = tuple(row.shape if row is not None else None for row in samples)
            if all(shape and shape[0] == ForwardMode.IDLE for shape in shapes):
                idle += 1
                continue
            compare_ranks = by_rank and (
                self.colocated
                or all(shape is None or shape[0] in _DECODE_MODES for shape in shapes)
            )
            if any(row is None or row.milliseconds is None for row in samples):
                incomplete += 1
                if compare_ranks:
                    # This step cannot contribute to the common forward
                    # window. Count each potentially active rank in coverage.
                    for window, shape in zip(by_rank, shapes):
                        if shape is None or shape[0] != ForwardMode.IDLE:
                            window.incomplete += 1
                if any(row is not None and row.missing_metadata for row in samples):
                    missing_metadata += 1
                if self.colocated:
                    incomplete_by_phase[_forward_phase(shapes)] += 1
                continue
            if compare_ranks:
                # Independent attention replicas can receive the same work
                # in a different order. Each rank's time still includes MoE
                # collectives with peers, so retain the shared shape as well.
                shapes = tuple(sorted(shapes))
                for window, row in zip(by_rank, samples):
                    if row.shape[0] != ForwardMode.IDLE:
                        window.samples[row.shape, shapes].append(row.milliseconds)
            observations[shapes].append(max(row.milliseconds for row in samples))
        return TimingWindow(
            dict(observations),
            incomplete,
            idle,
            missing_metadata,
            dict(incomplete_by_phase),
            by_rank,
        )


def _has_baseline_samples(baseline, minimum):
    return baseline.samples_in_repeated_shapes() >= max(
        minimum, MIN_COVERAGE * baseline.eligible
    )


def _rank_shape_reference(baseline, observed=None):
    """Use the baseline forward median for each comparable shared shape."""
    return {
        shape: median(rows)
        for shape, rows in baseline.samples.items()
        if len(rows) >= MIN_SHAPE_TIMINGS
        and (
            observed is None
            or len(observed.samples.get(shape, ())) >= MIN_SHAPE_TIMINGS
        )
    }


def _rank_shape(local_shape, colocated):
    # Colocated workers can have too few timings for any exact local shape.
    return (local_shape[0], local_shape[-1]) if colocated else local_shape


def _normalize_rank_window(window, reference, baseline, *, colocated):
    samples = defaultdict(list)
    incomplete = window.incomplete
    for (local_shape, shared_shape), rows in window.samples.items():
        expected = reference.get(shared_shape)
        if expected is None:
            incomplete += len(rows)
        else:
            # A rank can consistently finish earlier than the worker's
            # slowest rank. Center its well-sampled cohorts on their own
            # baseline so normally fast cohorts still contribute to its tail.
            local_before = baseline.samples.get((local_shape, shared_shape), ())
            if len(local_before) >= MIN_SHAPE_TIMINGS:
                expected = median(local_before)
            samples[_rank_shape(local_shape, colocated)].extend(
                ms / expected for ms in rows
            )
    return TimingWindow(samples, incomplete=incomplete)


def _rank_workload_counts(window, *, colocated):
    counts = defaultdict(int)
    for (local_shape, _), rows in window.samples.items():
        counts[_rank_shape(local_shape, colocated)] += len(rows)
    return counts


def routing_overlap(previous, current, group):
    """Overlap of normalized (source rank, layer, logical expert) route counts."""
    totals = torch.tensor(
        [
            float(counts.sum(dtype=torch.float64)) if counts is not None else 0.0
            for counts in (previous, current)
        ],
        dtype=torch.float64,
        device="cpu",
    )
    dist.all_reduce(totals, group=group)
    before, after = totals.tolist()
    if not before or not after:
        return None
    if previous is not None and current is not None:
        shared = torch.minimum(
            previous.double() / before, current.double() / after
        ).sum()
    else:
        shared = totals.new_zeros(())
    dist.reduce(shared, dst=0, group=group)
    return min(1.0, shared.item()) if dist.get_rank(group) == 0 else None


def baseline_hold_reason(
    baseline, rejected_mix, route_overlap=None, *, colocated=False
):
    if not _has_baseline_samples(baseline, MIN_TIMINGS):
        return "waiting for comparable baseline device samples"
    if colocated:
        for phase, window in sorted(baseline.by_phase().items()):
            if not _has_baseline_samples(window, MIN_PHASE_TIMINGS):
                return f"waiting for comparable {phase} baseline samples"
    if baseline.by_rank:
        reference = _rank_shape_reference(baseline)
        for rank in baseline.by_rank:
            window = _normalize_rank_window(rank, reference, rank, colocated=colocated)
            if window.eligible and not _has_baseline_samples(window, MIN_PHASE_TIMINGS):
                return "waiting for comparable per-rank baseline samples"
    if rejected_mix:
        overlap = sum(
            min(weight, rejected_mix.get(shape, 0))
            for shape, weight in baseline.shape_fractions().items()
        )
        if overlap >= MIN_COVERAGE and (
            route_overlap is None or route_overlap >= MIN_ROUTING_OVERLAP
        ):
            return "candidate already regressed on a similar batch mix and routing mix"
    return None


def _baseline_quantiles(groups):
    """Median and nearest-rank P95 at the observed trial shape frequencies."""
    # Each baseline timing represents trial_count / len(before) samples.
    # Integral weights preserve exact percentile boundaries without expanding
    # the sample list, even when shape frequencies have different denominators.
    scale = lcm(*(len(before) for before, _ in groups))
    rows = sorted(
        (ms, trial_count * (scale // len(before)))
        for before, trial_count in groups
        for ms in before
    )
    size = scale * sum(trial_count for _, trial_count in groups)

    def at(position):
        for ms, weight in rows:
            position -= weight
            if position <= 0:
                return ms
        raise AssertionError("percentile outside matched baseline")

    return (at((size + 1) // 2) + at(size // 2 + 1)) / 2, at(size - size // 20)


def compare_trial(
    baseline,
    trial,
    baseline_tax,
    trial_tax,
    *,
    minimum=MIN_TIMINGS,
    max_p95_ratio=MAX_FORWARD_P95_RATIO,
):
    """Compare matched forward distributions at the trial's batch-shape mix."""
    total = trial.active_complete
    baseline_total = baseline.active_complete
    baseline_matched = 0
    matched = 0
    before_groups = []
    after_samples = []
    total_before = total_after = 0.0
    worst_common_tail_ratio = None
    worst_common_shape = None
    for shape, after in trial.samples.items():
        before = baseline.samples.get(shape, ())
        if min(len(before), len(after)) < MIN_SHAPE_TIMINGS:
            continue
        n = len(after)
        before_groups.append((before, n))
        after_samples.extend(after)
        total_before += n * (fmean(before) + baseline_tax)
        total_after += n * (fmean(after) + trial_tax)
        # A common batch shape's tail regression can be hidden by gains for
        # another shape. Require enough samples for a P95 in both periods.
        if min(n, len(before)) >= 20 and n >= 0.1 * total:
            before_tail = sorted(before)[len(before) - len(before) // 20 - 1]
            after_tail = sorted(after)[n - n // 20 - 1]
            ratio = after_tail / before_tail
            if worst_common_tail_ratio is None or ratio > worst_common_tail_ratio:
                worst_common_tail_ratio = ratio
                worst_common_shape = shape
        matched += n
        baseline_matched += len(before)
    details = {
        "matched_samples": matched,
        "trial_samples": total,
        "matched_baseline_samples": baseline_matched,
        "baseline_samples": baseline_total,
        "baseline_timing_coverage": baseline.coverage(baseline_matched),
        "trial_timing_coverage": trial.coverage(matched),
    }
    if (
        min(matched, baseline_matched) < minimum
        or matched < trial.eligible * MIN_COVERAGE
        or baseline_matched < baseline.eligible * MIN_COVERAGE
    ):
        return False, {**details, "outcome": INSUFFICIENT_COVERAGE}
    before_median, before_tail = _baseline_quantiles(before_groups)
    after_samples.sort()
    after_median = (after_samples[(matched - 1) // 2] + after_samples[matched // 2]) / 2
    after_tail = after_samples[matched - matched // 20 - 1]
    median_ratio = (after_median + trial_tax) / (before_median + baseline_tax)
    mean_ratio = total_after / total_before
    tail_ratio = after_tail / before_tail
    if tail_ratio > max_p95_ratio or (
        worst_common_tail_ratio is not None
        and worst_common_tail_ratio > MAX_SUBGROUP_P95_RATIO
    ):
        outcome = P95_REGRESSION
    elif max(median_ratio, mean_ratio) >= MAX_AMORTIZED_TIME_RATIO:
        outcome = INSUFFICIENT_GAIN
    else:
        outcome = RETAINED
    return outcome == RETAINED, {
        **details,
        "outcome": outcome,
        "amortized_median_change": median_ratio - 1,
        "amortized_mean_change": mean_ratio - 1,
        "normal_forward_p95_change": tail_ratio - 1,
        "baseline_forward_p95_ms": before_tail,
        "trial_forward_p95_ms": after_tail,
        "worst_common_shape": worst_common_shape,
        "worst_common_shape_p95_change": (
            None if worst_common_tail_ratio is None else worst_common_tail_ratio - 1
        ),
    }


def _compare_rank_tails(baseline, observed, *, colocated=False):
    """Check placement-sensitive workload and tail changes on physical ranks."""
    before_total = sum(window.active_complete for window in baseline.by_rank)
    after_total = sum(window.active_complete for window in observed.by_rank)
    if not before_total or not after_total:
        return {"outcome": INSUFFICIENT_COVERAGE}
    reference = _rank_shape_reference(baseline, observed)
    overlap = 0.0
    outcomes = set()
    worst_tail = None
    worst_rank = None
    worst_shape = None
    for rank, (before, after) in enumerate(zip(baseline.by_rank, observed.by_rank)):
        after_counts = _rank_workload_counts(after, colocated=colocated)
        for shape, count in _rank_workload_counts(before, colocated=colocated).items():
            overlap += min(
                count / before_total,
                after_counts.get(shape, 0) / after_total,
            )
        if before.eligible or after.eligible:
            _, result = compare_trial(
                _normalize_rank_window(before, reference, before, colocated=colocated),
                _normalize_rank_window(after, reference, before, colocated=colocated),
                0,
                0,
                minimum=MIN_PHASE_TIMINGS,
                max_p95_ratio=MAX_SUBGROUP_P95_RATIO,
            )
            outcomes.add(result["outcome"])
            for field in ("normal_forward_p95_change", "worst_common_shape_p95_change"):
                tail = result.get(field)
                if tail is not None and (worst_tail is None or tail > worst_tail):
                    worst_tail = tail
                    worst_rank = rank
                    worst_shape = (
                        result["worst_common_shape"]
                        if field == "worst_common_shape_p95_change"
                        else None
                    )

    outcome = RETAINED
    if INSUFFICIENT_COVERAGE in outcomes:
        outcome = INSUFFICIENT_COVERAGE
    elif overlap < MIN_COVERAGE:
        outcome = "rank workload mix changed"
    elif P95_REGRESSION in outcomes:
        outcome = P95_REGRESSION
    return {
        "outcome": outcome,
        "rank_workload_overlap": overlap,
        "worst_rank_p95_change": worst_tail,
        "worst_rank": worst_rank,
        "worst_rank_shape": worst_shape,
    }


def _compare_phase_tails(baseline, observed):
    before, after = baseline.by_phase(), observed.by_phase()
    empty = TimingWindow({})
    phases = {}
    baseline_total, observed_total = baseline.eligible, observed.eligible
    overlap = 0.0
    for name in sorted(before.keys() | after.keys()):
        # Reuse the same shape matching and P95 guards as the pooled decision.
        # The amortized gain is required across the worker as a whole.
        reference, trial = before.get(name, empty), after.get(name, empty)
        if baseline_total and observed_total:
            overlap += min(
                reference.eligible / baseline_total,
                trial.eligible / observed_total,
            )
        _, metrics = compare_trial(reference, trial, 0, 0, minimum=MIN_PHASE_TIMINGS)
        outcome = metrics["outcome"]
        phases[name] = {
            "outcome": outcome
            if outcome in (INSUFFICIENT_COVERAGE, P95_REGRESSION)
            else "passed",
            "baseline_timing_coverage": metrics["baseline_timing_coverage"],
            "trial_timing_coverage": metrics["trial_timing_coverage"],
            "baseline_forward_p95_ms": metrics.get("baseline_forward_p95_ms"),
            "trial_forward_p95_ms": metrics.get("trial_forward_p95_ms"),
            "worst_common_shape_p95_change": metrics.get(
                "worst_common_shape_p95_change"
            ),
        }
    return phases, overlap
