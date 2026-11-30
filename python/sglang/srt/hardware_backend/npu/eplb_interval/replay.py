"""Forward-only replay of candidate synchronous EPLB check schedules."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt

import torch
import torch.distributed as dist

# Held-out rank load is a routing proxy. Small differences can justify a
# measured trial when a longer interval also reduces checks and slot moves.
_ROUTING_LOAD_MARGIN = 0.02


def _stratum_widths(steps, n):
    return [(i + 1) * steps // n - i * steps // n for i in range(n)]


@dataclass
class ShadowLayout:
    physical: torch.Tensor  # CPU, [layer, slot]
    destinations: torch.Tensor  # local source's [layer, logical expert] -> EP rank
    dispatch_slots: torch.Tensor  # physical replica selected by this source

    @classmethod
    def from_slots(cls, physical, dispatch_slots, slots_per_rank):
        return cls(physical, dispatch_slots.long() // slots_per_rank, dispatch_slots)

    @classmethod
    def snapshot(cls, table, layers):
        """Own the selected rows across subsequent in-place layout updates."""
        return cls.from_slots(
            table.physical_to_logical_map_cpu[layers].clone(),
            table.logical_to_rank_dispatch_physical_map[layers].to("cpu", copy=True),
            table.num_local_physical_experts,
        )

    def matches_installed(self, table, layers):
        # Compare in place. Only fetch device routes if the host slots match.
        return torch.equal(
            self.physical, table.physical_to_logical_map_cpu[layers]
        ) and torch.equal(
            self.dispatch_slots,
            table.logical_to_rank_dispatch_physical_map[layers].cpu(),
        )

    def same_mapping(self, other):
        return torch.equal(self.physical, other.physical) and torch.equal(
            self.dispatch_slots, other.dispatch_slots
        )


@dataclass
class IntervalScore:
    identical_layout_and_dispatch: bool = True
    peak: float = 0
    worst_share: float = 0
    max_rank_load: int = 0
    forward_load_squares: float = 0
    checks: int = 0
    changed_slots: int = 0
    incoming_slots: int = 0
    sampled_forwards: int = 0
    represented_forwards: int = 0
    active_samples: int = 0

    @property
    def forward_load_rms(self):
        return (
            sqrt(self.forward_load_squares / self.represented_forwards)
            if self.represented_forwards
            else 0
        )

    def evidence(self):
        fields = asdict(self)
        del fields["forward_load_squares"]
        return dict(fields, forward_load_rms=self.forward_load_rms)


def _measure_loads(loads, steps):
    """Score [plan, sample, layer, rank] loads on the coordinator."""
    # Every plan routes the same tokens. Only their destinations can differ.
    totals = loads[0].sum(dim=-1)
    active = totals.any(dim=-1).sum().item()
    peaks = loads.amax(dim=-1)
    shares = (peaks / totals.clamp_min(1)).amax(dim=(1, 2))
    # The slowest rank may change on every layer and forward. Weight each
    # sample by how many forwards it represents after taking those maxima.
    n = loads.shape[1]
    forward_loads = peaks.sum(dim=-1)
    # Put more weight on expensive forwards without letting a single
    # layer's largest sampled count decide the trial by itself.
    squared = forward_loads.double().square()
    if steps % n == 0:
        width = steps // n
        peak_loads = (forward_loads.sum(dim=-1) * width).tolist()
        squared_loads = (squared.sum(dim=-1) * width).tolist()
    else:
        widths = _stratum_widths(steps, n)
        peak_loads = [
            sum(peak * width for peak, width in zip(sample_peaks, widths))
            for sample_peaks in forward_loads.tolist()
        ]
        squared_loads = [
            sum(value * width for value, width in zip(sample_squares, widths))
            for sample_squares in squared.tolist()
        ]
    return (
        peak_loads,
        squared_loads,
        shares.tolist(),
        peaks.amax(dim=(1, 2)).tolist(),
        active,
    )


class IntervalReplay:
    """Each arm sees the same subsequent samples; only its virtual map changes."""

    def __init__(
        self,
        interval,
        window,
        initial,
        ep_size,
        max_interval,
        *,
        coordinator=True,
        min_timed_forwards=0,
    ):
        self.current = interval
        self.coordinator = coordinator
        self.window = window
        self.ep_size = ep_size
        intervals = {
            max(1, interval // 2),
            interval,
            min(2 * interval, max_interval),
        }
        self.layouts = dict.fromkeys(sorted(intervals), initial)
        # Identical installation steps name the same plan on every rank.
        self.installed_at = dict.fromkeys(self.layouts, 0)
        self.scores = {i: IntervalScore() for i in self.layouts}
        self.step = 0
        self.span = 2 * max(intervals)
        # Keep both spans phase-aligned and long enough to establish a timing
        # baseline even at I=1. Recommendation-only replay needs no timings.
        horizon = 2 * self.span
        self.span *= max(1, (min_timed_forwards + horizon - 1) // horizon)
        self.first_scores = None
        self.pending_periods = []
        self._compared = {}

    def next_block(self):
        # Observe every candidate boundary, including non-divisible I/W.
        return min(
            self.window,
            self.span - self.step % self.span,
            *(i - self.step % i for i in self.layouts),
        )

    def _score_block(self, samples, steps, group):
        shape = (*samples.shape[:2], self.ep_size)
        indices = {}
        loads = samples.new_zeros(
            (len(set(self.installed_at.values())), *shape), dtype=torch.int64
        )
        for period, layout in self.layouts.items():
            stamp = self.installed_at[period]
            # Layouts are immutable between installs. One differing source or
            # one differing block rules out exact equivalence for this span.
            pair = (stamp, self.installed_at[self.current])
            score = self.scores[period]
            if (
                pair[0] != pair[1]
                and score.identical_layout_and_dispatch
                and self._compared.get(period) != pair
            ):
                score.identical_layout_and_dispatch = layout.same_mapping(
                    self.layouts[self.current]
                )
                self._compared[period] = pair
            if stamp not in indices:
                index = indices[stamp] = len(indices)
                dest = layout.destinations.unsqueeze(0).expand_as(samples)
                loads[index].scatter_add_(-1, dest, samples)
        if group is not None:
            dist.reduce(loads, dst=0, group=group)
        if self.coordinator:
            peaks, squares, shares, max_loads, active = _measure_loads(loads, steps)
            for period, score in self.scores.items():
                index = indices[self.installed_at[period]]
                score.peak += peaks[index]
                score.forward_load_squares += squares[index]
                score.worst_share = max(score.worst_share, shares[index])
                score.max_rank_load = max(score.max_rank_load, max_loads[index])
                score.active_samples += active
                score.sampled_forwards += samples.shape[0]
                score.represented_forwards += steps

    def observe(self, local_samples, steps, group, plan):
        """Score held-out rows before fitting the plan for the next forward."""
        assert not self.pending_periods, "resolve the preceding plan before scoring"
        self._score_block(local_samples.long(), steps, group)
        self.step += steps
        if self.step == 2 * self.span:
            if group is not None:
                spans = (self.first_scores, self.scores)
                same = torch.tensor(
                    [
                        [s.identical_layout_and_dispatch for s in span.values()]
                        for span in spans
                    ],
                    dtype=torch.int32,
                    device="cpu",
                )
                dist.reduce(same, dst=0, op=dist.ReduceOp.MIN, group=group)
                if self.coordinator:
                    for span, row in zip(spans, same.tolist()):
                        for score, value in zip(span.values(), row):
                            score.identical_layout_and_dispatch = bool(value)
            return True
        if self.step == self.span:
            self.first_scores = self.scores
            self.scores = {i: IntervalScore() for i in self.layouts}
            self._compared.clear()
        self.pending_periods = [i for i in self.layouts if self.step % i == 0]
        if self.pending_periods:
            layout = plan()
            if layout is not None:
                self.install(layout)
        return False

    def install(self, layout):
        """Charge the check to the span in which its layout will serve traffic."""
        changes = {}
        for period in self.pending_periods:
            if self.coordinator:
                score = self.scores[period]
                score.checks += 1
                stamp = self.installed_at[period]
                if stamp not in changes:
                    changes[stamp] = self._slot_changes(
                        self.layouts[period].physical, layout.physical
                    )
                changed, incoming = changes[stamp]
                score.changed_slots += changed
                score.incoming_slots += incoming
            self.layouts[period] = layout
            self.installed_at[period] = self.step
        self.pending_periods.clear()

    def _slot_changes(self, old, new):
        changed = torch.count_nonzero(old != new).item()
        if not changed:
            return 0, 0
        # Check membership in the old rank-local inventory. Sorting avoids
        # materializing a pairwise [layers, ranks, slots, slots] comparison.
        inventory = old.reshape(old.shape[0], self.ep_size, -1).sort(dim=-1).values
        requested = new.reshape_as(inventory).contiguous()
        positions = torch.searchsorted(inventory, requested).clamp_max_(
            inventory.shape[-1] - 1
        )
        incoming = torch.count_nonzero(
            inventory.gather(-1, positions) != requested
        ).item()
        return changed, incoming

    def result(self, *, allow_trial=False, excluded=()):
        spans = (self.first_scores, self.scores)
        target, reason = self._choose_interval(
            spans, allow_trial=allow_trial, excluded=excluded
        )
        evidence = {
            str(interval): [span[interval].evidence() for span in spans]
            for interval in self.layouts
        }
        return target, reason, evidence

    def _choose_interval(self, spans, *, allow_trial, excluded):
        if any(
            2 * s[self.current].active_samples < s[self.current].sampled_forwards
            for s in spans
        ):
            return None, "insufficient active traffic"
        # Compare two chronological spans. These are routing proxies; do not
        # convert differences into device milliseconds without calibration.
        longer = max(self.layouts)
        shorter = min(self.layouts)
        pairs = [(s[self.current], s[longer]) for s in spans]
        load_limit = 1 + _ROUTING_LOAD_MARGIN if allow_trial else 1
        can_extend = longer not in excluded and all(
            candidate.checks < current.checks
            and candidate.changed_slots <= current.changed_slots
            and candidate.incoming_slots <= current.incoming_slots
            and candidate.peak <= current.peak * load_limit
            and candidate.forward_load_rms <= current.forward_load_rms * load_limit
            for current, candidate in pairs
        )
        can_shorten = (
            shorter < self.current
            and shorter not in excluded
            and all(
                s[shorter].peak < s[self.current].peak * (1 - _ROUTING_LOAD_MARGIN)
                and s[shorter].forward_load_rms <= s[self.current].forward_load_rms
                for s in spans
            )
        )
        # If both directions qualify, require a clear improvement in both
        # load scores before trying a higher check frequency.
        if can_shorten and (
            not can_extend
            or all(
                s[shorter].forward_load_rms
                < s[self.current].forward_load_rms * (1 - _ROUTING_LOAD_MARGIN)
                for s in spans
            )
        ):
            return shorter, "lower held-out rank load; extra check cost needs timing"
        if can_extend and all(
            candidate.identical_layout_and_dispatch for _, candidate in pairs
        ):
            return (
                longer,
                "fewer checks with identical layout and dispatch throughout both spans",
            )
        if can_extend and all(
            candidate.peak <= current.peak
            and candidate.forward_load_rms <= current.forward_load_rms
            for current, candidate in pairs
        ):
            return longer, "fewer checks with no higher sampled rank load or slot churn"
        if can_extend:
            return (
                longer,
                "fewer checks with similar sampled rank load; device trial required",
            )
        return self.current, "no consistent advantage over current interval"
