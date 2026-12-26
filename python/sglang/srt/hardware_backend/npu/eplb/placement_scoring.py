"""Load and routing scores used by the Ascend EPLB planner."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

MIN_RANK_LOAD_SAVING = 0.01  # Fraction of an ideally balanced rank's load.
_MAX_WINDOW_TAIL_REGRESSION_RISK = 0.05
_P95_ROUNDING_TOLERANCE = 1e-12


def window_p95_index(active_steps: int) -> int:
    """Return the zero-based nearest-rank P95 index, or -1 for an empty window."""
    return math.ceil(0.95 * active_steps) - 1


class RankLoads(NamedTuple):
    """Observed per-step load across ranks, for all layers or one selected layer."""

    peak: np.ndarray
    total: np.ndarray

    def select(self, layers) -> RankLoads:
        return RankLoads(self.peak[:, layers], self.total[:, layers])


def estimate_migration_gain(
    logical_counts, candidate_rank_experts, observed: RankLoads
):
    """Compare the recorded rank peak with an even split across candidate replicas."""
    replicas = np.bincount(
        candidate_rank_experts.ravel(), minlength=logical_counts.shape[-1]
    )
    # Keep each float64 gather near 512 KiB even for long recorder windows.
    steps = max(1, (64 * 1024) // candidate_rank_experts.size)
    after_peak = np.empty(len(logical_counts))
    for start in range(0, len(after_peak), steps):
        block = slice(start, start + steps)
        per_replica = logical_counts[block] / replicas
        after_peak[block] = (
            per_replica[:, candidate_rank_experts].sum(axis=-1).max(axis=1)
        )
    return peak_gain(
        observed.peak, after_peak, observed.total, len(candidate_rank_experts)
    )


def static_rank_load_bound(
    slots, destinations, sources, ranks, *, per_rank=False, peak_sum_limit=None
):
    """Return step peaks or per-rank loads. Stop if the peak sum cannot improve."""
    loads, _ = _static_rank_loads(
        slots[:, None], destinations[:, None], sources[:, None], ranks, peak_sum_limit
    )
    if loads is None:
        return None
    return loads[:, :, 0] if per_rank else loads[:, :, 0].max(axis=1)


def _group_starts(group):
    return np.concatenate(([0], 1 + np.flatnonzero(group[1:] != group[:-1])))


def _static_rank_loads(slots, destinations, sources, ranks, peak_sum_limit):
    """Return [step, rank, layer] loads and an optional mask of viable layers.

    A layer can be dropped when even one rank's lower bound reaches the
    current sum of peaks. Dropped layers have no usable load estimates.
    """
    # Group physical slots by destination rank, then layer. Each column
    # contributes at most its step count and the total sent there by its sources.
    steps, layers, width = slots.shape
    columns = layers * width
    capacity = np.zeros(ranks * columns, dtype=np.int64)
    offsets = np.multiply(destinations, columns, dtype=np.intp, order="C")
    offsets += np.arange(columns).reshape(layers, width)
    np.add.at(capacity, offsets.ravel(), sources.ravel())
    del offsets
    shape = (ranks, layers)
    if steps == 1:
        return capacity.reshape(*shape, width).sum(-1)[None], None

    active = np.flatnonzero(capacity)
    if not len(active):
        return np.zeros((steps, *shape), dtype=np.int64), None
    group = active // width  # rank * layers + layer
    slot = active % columns  # layer * width + physical slot
    starts = _group_starts(group)
    caps = capacity[active]
    keep = None
    if peak_sum_limit is not None:
        # A capped column contributes its full mass if no step exceeds
        # the cap. Otherwise at least one step contributes the cap.
        high = slots.max(axis=0).ravel()[slot]
        mass = sources.sum(axis=0).ravel()[slot]
        lower = np.where(caps >= high, mass, caps)
        floor = np.zeros(shape, dtype=np.int64)
        floor.flat[group[starts]] = np.add.reduceat(lower, starts)
        keep = floor.max(axis=0) < peak_sum_limit
        if not np.any(keep):
            return None, keep
        if not np.all(keep):
            selected = keep[group % layers]
            group, slot, caps = group[selected], slot[selected], caps[selected]
            if not len(group):
                return np.zeros((steps, *shape), dtype=np.int64), keep
            starts = _group_starts(group)

    if slots.dtype == np.int32 and caps.sum() <= np.iinfo(np.int32).max:
        caps = caps.astype(np.int32)
    result = np.zeros((steps, ranks * layers), dtype=np.int64)
    # Bound the gather on long windows, including slots sent to several ranks.
    chunk = max(1, (64 * 1024) // max(len(slot), columns))
    for start in range(0, steps, chunk):
        block = slice(start, start + chunk)
        loads = np.take(slots[block].reshape(-1, columns), slot, axis=1)
        np.minimum(loads, caps, out=loads)
        result[block, group[starts]] = np.add.reduceat(
            loads, starts, axis=1, dtype=caps.dtype
        )
    return result.reshape(steps, *shape), keep


def static_layer_gains(current, routes, slots, sources, observed, local, rows):
    """Score the primary static assignments together on one node."""
    steps, layers, width = slots.shape
    ranks = width // local
    # Budget 1 MiB apiece for the int64 offsets, capacities and rank loads,
    # with a minimum batch of one layer.
    batch = max(1, (128 * 1024) // (ranks * max(width, steps)))
    gains = {}
    for start in range(0, layers, batch):
        block = slice(start, start + batch)
        ids = np.arange(start, min(start + batch, layers))
        # Advanced indexing copies the picks, so converting to ranks in
        # place leaves the source dispatch table intact.
        destinations = routes[ids[:, None], current[block]].transpose(2, 0, 1)
        destinations //= local
        loads, keep = _static_rank_loads(
            slots[:, block],
            destinations,
            sources[:, block],
            ranks,
            observed.peak[:, block].sum(axis=0),
        )
        if loads is None:
            continue
        peak = loads.max(axis=1)
        for row in rows:
            i = row - start
            if not 0 <= i < len(ids) or (keep is not None and not keep[i]):
                continue
            gain = peak_gain(
                observed.peak[:, row], peak[:, i], observed.total[:, row], ranks
            )
            if gain:
                gains[row] = gain
    return gains


def _random_rank_peak_bound(samples, probability, before, totals, active_sources=None):
    """Bound the mean busiest-rank load and reject unsafe window tails."""
    # Accumulate moments and support bounds from the assignment marginals.
    can_reach_rank = probability > 0
    weights = np.concatenate(
        (
            probability,
            probability * (1 - probability),
            can_reach_rank,
            can_reach_rank & (probability < 1),
        ),
        axis=1,
    )
    mean, variance_sum, max_assignments, random_assignments = np.split(
        samples @ weights, 4, axis=1
    )
    # Sources can share a generator state. With K active sources,
    # Cauchy-Schwarz bounds the combined variance by K times their sum.
    source_count_bound = (
        np.maximum(active_sources, 1)[:, None]
        if active_sources is not None
        else np.full((len(totals), 1), probability.shape[1])
    )
    if not _random_window_tail_is_safe(
        before,
        totals,
        mean,
        variance_sum,
        max_assignments,
        random_assignments,
        source_count_bound,
    ):
        return None
    variance = source_count_bound * variance_sum
    # For any threshold c, max(X) <= c + sum((X_i - c)_+).
    # Cauchy-Schwarz bounds each expected excess using its variance.
    threshold = mean.max(1, keepdims=True)
    gap = mean - threshold
    excess = (np.sqrt(variance + gap * gap) + gap) / 2
    peak = threshold[:, 0] + np.minimum(
        excess, np.maximum(max_assignments - threshold, 0)
    ).sum(1)
    return np.minimum(peak, max_assignments.max(1))


def _random_window_tail_is_safe(
    before_peak,
    totals,
    mean,
    variance_sum,
    max_assignments,
    random_assignments,
    source_count_bound,
):
    """Bound the probability that the candidate raises the recorded rank-share P95."""
    active = totals > 0
    p95_index = window_p95_index(np.count_nonzero(active))
    if p95_index < 0:
        return True
    active_totals = totals[active]
    before_share = before_peak[active] / active_totals
    before_p95 = np.partition(before_share, p95_index)[p95_index]
    # A step breaches the old P95 when any rank reaches this integer load.
    first_breach = (
        np.floor((before_p95 + _P95_ROUNDING_TOLERANCE) * active_totals)[:, None] + 1
    )
    active_mean = mean[active]
    active_random_assignments = random_assignments[active]
    certain_breach = (
        (active_random_assignments == 0) & (active_mean >= first_breach)
    ).any(axis=1)
    # P95 rises when more than the top 5% of active steps breach.
    # Count certain breaches before bounding the random ones.
    breaches_to_raise_p95 = len(certain_breach) - p95_index
    random_breaches_needed = breaches_to_raise_p95 - int(certain_breach.sum())
    if random_breaches_needed <= 0:
        return False
    possible_breach = (
        (max_assignments[active] >= first_breach)
        & (active_random_assignments > 0)
        & ~certain_breach[:, None]
    )
    gap = np.maximum(first_breach - active_mean, 0)[possible_breach]
    # Apply Hölder to the K source moment-generating functions before using
    # Bernstein and Hoeffding within each source. The exponents lose a factor
    # of K, so sources may be arbitrarily correlated (including identical draws).
    sources = np.broadcast_to(source_count_bound[active], active_mean.shape)
    scaled_gap_squared = gap**2 / sources[possible_breach]
    bernstein_exponent = scaled_gap_squared / (
        2 * (variance_sum[active][possible_breach] + gap / 3)
    )
    hoeffding_exponent = (
        2 * scaled_gap_squared / active_random_assignments[possible_breach]
    )
    rank_breach_bound = np.zeros_like(active_mean)
    rank_breach_bound[possible_breach] = np.exp(
        -np.maximum(bernstein_exponent, hoeffding_exponent)
    )
    # Union bound over destination ranks, then Markov over the window. Neither
    # needs independence across destination ranks or across steps.
    expected_breach_bound = np.minimum(rank_breach_bound.sum(axis=1), 1).sum()
    return expected_breach_bound <= (
        random_breaches_needed * _MAX_WINDOW_TAIL_REGRESSION_RISK
    )


def _replica_rank_probabilities(inverse, ranks, local_experts):
    """Probability of dispatching each logical expert to each destination rank."""
    # Dynamic dispatch uses randint(0, 65536) modulo the number of copies.
    # The first remainder columns therefore get one extra draw.
    num_draws = 65536
    valid_slots = inverse >= 0
    expert, column = np.nonzero(valid_slots)
    copies = valid_slots.sum(1)[expert]
    draws = num_draws // copies + (column < num_draws % copies)
    destination = inverse[expert, column] // local_experts
    probability = np.zeros((len(inverse), ranks))
    np.add.at(probability, (expert, destination), draws / num_draws)
    return probability


def score_dispatch_migration(
    logical_counts,
    physical_counts,
    observed: RankLoads,
    current_layout,
    candidate_replicas,
    local_experts,
    ranks_per_node,
    *,
    static_dispatch=None,
    source_totals=None,
    score_locality=True,
    active_sources=None,
):
    """Score recorded load and node locality under the proposed dispatch policy.

    Source totals group physical-slot counts by rank for static dispatch and
    by node otherwise. Active sources count contributing ranks in each step.
    """
    before_peak, totals = observed
    ranks = physical_counts.shape[1] // local_experts
    remote_saved = 0
    deterministic_dispatch = static_dispatch is not None or len(current_layout) == len(
        candidate_replicas
    )
    compare_nodes = score_locality and ranks > ranks_per_node
    if compare_nodes:
        slot_nodes = np.arange(len(current_layout)) // (local_experts * ranks_per_node)
    if deterministic_dispatch:
        if static_dispatch is None:
            # A single copy fixes the destination for every source node.
            destinations = candidate_replicas[current_layout, 0] // local_experts
            peak = (
                logical_counts[:, np.argsort(candidate_replicas[:, 0])]
                .reshape(len(logical_counts), ranks, local_experts)
                .sum(2)
                .max(1)
            )
        else:
            destinations = static_dispatch[current_layout].T // local_experts
            # A tie can still save cross-node traffic. Skip the extra scan
            # on bursty windows too, where slot maxima give a loose bound.
            peak_sum_limit = None
            if (
                not compare_nodes
                and len(totals) > 1
                and len(totals) * totals.max() <= 2 * totals.sum()
            ):
                peak_sum_limit = before_peak.sum()
            peak = static_rank_load_bound(
                physical_counts,
                destinations,
                source_totals,
                ranks,
                peak_sum_limit=peak_sum_limit,
            )
            if peak is None:
                return 0.0
        if compare_nodes:
            source_nodes = np.arange(len(source_totals))
            if static_dispatch is not None:
                source_nodes //= ranks_per_node
            remote_saved = (
                source_totals[source_nodes[:, None] != slot_nodes].sum()
                - source_totals[
                    source_nodes[:, None] != destinations // ranks_per_node
                ].sum()
            )
    else:
        probability = _replica_rank_probabilities(
            candidate_replicas, ranks, local_experts
        )
        peak = _random_rank_peak_bound(
            logical_counts, probability, before_peak, totals, active_sources
        )
        if peak is None:
            return 0.0
        if compare_nodes:
            nodes = ranks // ranks_per_node
            local_probability = probability.reshape(
                len(candidate_replicas), nodes, ranks_per_node
            ).sum(2)
            current_local = np.arange(nodes)[:, None] == slot_nodes
            remote_saved = (
                source_totals * (local_probability[current_layout].T - current_local)
            ).sum()
    if remote_saved < 0:
        return 0.0
    return peak_gain(
        before_peak,
        peak,
        totals,
        ranks,
        # Random dispatch already checked the window risk using the load distribution.
        compare_peak_share_p95=deterministic_dispatch,
        remote_saved=remote_saved,
    )


def peak_gain(
    before_peak,
    after_peak,
    totals,
    ranks,
    *,
    compare_peak_share_p95=True,
    remote_saved=0,
):
    gain = (before_peak - after_peak).sum()
    min_saving = MIN_RANK_LOAD_SAVING * totals.sum() / ranks
    if gain < 0 or (gain <= min_saving and remote_saved <= 0):
        return 0.0
    # Compare the busiest rank's share of each step. With mixed batch sizes
    # this percentile differs from the P95 of absolute assignment counts.
    if compare_peak_share_p95:
        active = totals > 0
        tail = window_p95_index(np.count_nonzero(active))
        mass = totals[active]
        before_p95 = np.partition(before_peak[active] / mass, tail)[tail]
        after_p95 = np.partition(after_peak[active] / mass, tail)[tail]
        if after_p95 > before_p95 + _P95_ROUNDING_TOLERANCE:
            return 0.0
    return gain if gain > 0 else remote_saved / ranks
