"""CPU placement and migration selection for asynchronous Ascend EPLB."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
import torch

from sglang.srt.hardware_backend.npu.eplb.placement_scoring import (
    MIN_RANK_LOAD_SAVING,
    RankLoads,
    estimate_migration_gain,
    peak_gain,
    score_dispatch_migration,
    static_layer_gains,
    static_rank_load_bound,
    window_p95_index,
)

if TYPE_CHECKING:
    from sglang.srt.eplb.eplb_algorithms import EplbAlgorithm

_LOAD_PROFILE_BUCKETS = 8
_MAX_SCORING_STEPS = 64
_EXCHANGE_BATCH_LAYERS = 16
_LAYERS_PER_ALTERNATE_SEARCH = 8
_MIN_COMPACTION_SKIP_FRACTION = 0.25
# Retry with a tighter load gap if retaining more residents hurts balance.
_STATIC_MATCH_LOAD_TOLERANCES = (1.0, 0.1)
# Approximate the fixed per-layer vote and writeback cost in receive rows.
_LAYER_INSTALL_OVERHEAD_ROWS = 4
# Single-copy EP8 replays favored saving 1.5% of ideal rank load per row
# of transfer cost. A one-row exchange must recover the install cost too.
_MIN_UNIQUE_SAVING_PER_ROW = 0.015


class MigrationPlacement(NamedTuple):
    """Ordered layers to migrate and CPU routing tables.

    Each table has one row per entry in layers, in installation order.
    The inverse lists physical slots per logical expert, with -1 padding.
    """

    layers: tuple[int, ...]
    physical_to_logical: torch.Tensor
    logical_to_physical: torch.Tensor
    static_dispatch: torch.Tensor | None = None  # [layer, logical expert, source rank]


class RecordedWindow(NamedTuple):
    """Recorder snapshot buffers. Only planner rank 0 keeps the reduced tensors."""

    slot_counts: torch.Tensor | None = None  # [step, layer, physical slot]
    source_totals: torch.Tensor | None = None  # [source group, layer, physical slot]
    active_sources: torch.Tensor | None = None  # [step, layer]

    def solver_counts(
        self, current: torch.Tensor, num_logical_experts: int, spec: PlanningSpec
    ) -> torch.Tensor:
        """Return logical counts at the time resolution required by the solver."""
        from sglang.srt.eplb.eplb_algorithms import EplbAlgorithm
        from sglang.srt.eplb.expert_distribution import (
            _convert_global_physical_count_to_logical_count,
        )

        slots = self.slot_counts
        assert slots is not None
        if spec.dispatch_mode == "unique":
            return slots.gather(-1, current.argsort(dim=-1).expand_as(slots))

        # The scalar DeepSeek solvers sum over steps. Static dispatch already
        # has the same totals grouped by source. Merge replicas just once.
        # Vector solvers and random dispatch need the original step axis.
        if spec.dispatch_mode == "static" and spec.algorithm in (
            EplbAlgorithm.deepseek,
            EplbAlgorithm.deepseek_hierarchical,
        ):
            assert self.source_totals is not None
            slots = self.source_totals.sum(dim=0, keepdim=True)
        return _convert_global_physical_count_to_logical_count(
            slots, current.size(0), num_logical_experts, current
        )

    def map_counts(
        self, transform: Callable[[torch.Tensor], torch.Tensor]
    ) -> RecordedWindow:
        """Apply the same copy or layer selection to every recorded tensor."""
        return RecordedWindow(*(transform(t) if t is not None else None for t in self))


@dataclass(frozen=True)
class PlanningSpec:
    physical_experts: int
    local_experts: int
    groups: int | None
    nodes: int
    algorithm: EplbAlgorithm
    dispatch_mode: Literal["unique", "random", "static"] = "unique"
    score_locality: bool = True
    # Adds a reduction to the recorder snapshot.
    collect_active_sources: bool = False

    @property
    def source_groups(self) -> int:
        """Number of source histograms: one per rank, one per node, or none."""
        if self.dispatch_mode == "static":
            return self.physical_experts // self.local_experts
        if self.score_locality and self.nodes > 1:
            return self.nodes
        return 0

    def compute(self, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.srt.eplb.eplb_algorithms import rebalance_experts

        physical, logical, _ = rebalance_experts(
            tokens_per_expert=counts,
            num_physical_experts=self.physical_experts,
            num_local_physical_experts=self.local_experts,
            num_groups=self.groups,
            num_nodes=self.nodes,
            algorithm=self.algorithm,
        )
        return physical, logical


def _summarize_rank_loads(slot_counts, spec, layer_ids):
    """Measure each step's busiest rank and rule out layers that cannot improve."""
    steps, layers, slots = slot_counts.shape
    ranks = slots // spec.local_experts
    rank_load = slot_counts.reshape(steps, layers, ranks, spec.local_experts).sum(
        axis=3
    )
    peaks = rank_load.max(axis=2)
    step_totals = rank_load.sum(axis=2)
    if spec.nodes == 1:
        # No placement can lower a step's peak below the average rank load.
        total = step_totals.sum(axis=0)
        headroom = peaks.sum(axis=0) * ranks - total
        layer_ids = tuple(
            i for i in layer_ids if headroom[i] > MIN_RANK_LOAD_SAVING * total[i]
        )
    elif not peaks.any():
        layer_ids = ()
    return RankLoads(peaks, step_totals), layer_ids


def plan_migration(
    window: RecordedWindow,
    current: torch.Tensor,
    spec: PlanningSpec,
    ranks_per_node: int,
    layer_ids: tuple[int, ...],
    *,
    num_logical_experts: int,
    narrowed_layers: frozenset[int] | set[int] = frozenset(),
) -> MigrationPlacement | None:
    """Refine the solver layout, admit layers against the recorded window, then order moves.

    `physical` maps slots to experts; `logical` lists the slots for each expert.
    Inputs use model layer IDs. The result contains only the rows to install.
    """
    assert window.slot_counts is not None
    observed, eligible_layers = _summarize_rank_loads(
        window.slot_counts.numpy(), spec, layer_ids
    )
    if not eligible_layers:
        return None

    uses_static_dispatch = spec.dispatch_mode == "static"
    num_layers = current.size(0)
    # The planner uses row indices. A compact row can have a different model layer ID.
    layer_for_row = tuple(range(num_layers))
    eligible_rows = eligible_layers
    narrowed_rows = narrowed_layers
    # Copying a nearly full window can cost more than solving it directly.
    # Static picks also need the full layer order for the seeded draw sequence.
    if (
        not uses_static_dispatch
        and num_layers - len(eligible_layers)
        >= num_layers * _MIN_COMPACTION_SKIP_FRACTION
    ):
        layer_for_row = tuple(sorted(eligible_layers))
        row_for_layer = {layer: row for row, layer in enumerate(layer_for_row)}
        layer_index = torch.tensor(layer_for_row, dtype=torch.long, device="cpu")
        window = window.map_counts(lambda t: t.index_select(1, layer_index))
        current = current.index_select(0, layer_index)
        observed = observed.select(layer_for_row)
        narrowed_rows = {
            row_for_layer[layer] for layer in narrowed_layers if layer in row_for_layer
        }
        eligible_rows = tuple(row_for_layer[layer] for layer in eligible_layers)

    counts = window.solver_counts(current, num_logical_experts, spec)
    physical, logical = spec.compute(counts)
    if physical.shape != current.shape:
        raise ValueError("EPLB plan changed physical capacity")
    replicated = physical.size(1) > logical.size(1)
    # Aggregate counts cannot predict the load on replicas pinned to source
    # ranks. Keep the base planner's rank assignments for static dispatch.
    refine_on_one_node = spec.nodes == 1 and not uses_static_dispatch
    fallbacks = {}
    if refine_on_one_node and replicated:
        base_physical, base_logical = physical, logical
        physical, logical = _balance_recorded_steps(
            physical,
            logical,
            counts,
            spec.local_experts,
            current,
            eligible_rows,
            observed=observed,
        )
        # Refinement uses a cheaper score. Retry the base layout if final admission fails.
        fallbacks = {
            i: (base_physical[i : i + 1], base_logical[i : i + 1])
            for i in eligible_rows
            if not torch.equal(base_logical[i], logical[i])
        }
    if not uses_static_dispatch:
        physical, logical = _align_placement(
            current,
            physical,
            logical,
            spec.local_experts,
            ranks_per_node,
            layer_ids=eligible_rows,
        )
    known_gains = {}
    static_dispatch = None
    if refine_on_one_node and not replicated:
        physical, logical, known_gains = _prefer_fewer_moves(
            current,
            physical,
            logical,
            counts,
            spec.local_experts,
            eligible_rows,
            observed=observed,
            slot_counts=window.slot_counts.numpy(),
        )
    moved = (physical != current).any(dim=1).tolist()
    candidates = tuple(
        i for i in eligible_rows if moved[i] or i in fallbacks or i in narrowed_rows
    )
    if spec.dispatch_mode != "unique" or spec.nodes > 1:
        known_gains, static_dispatch = _admit_dispatch_layers(
            candidates,
            current,
            physical,
            logical,
            spec,
            ranks_per_node,
            window=window,
            counts=counts,
            observed=observed,
            fallbacks=fallbacks,
            narrowed_rows=narrowed_rows,
        )
        candidates = tuple(known_gains)
        if static_dispatch is not None and candidates:
            # Static alignment only permutes slots within a rank. Admission
            # depends on destination ranks, so only match slots for accepted
            # layers. Remap the original seeded picks with their replicas.
            physical, logical = _align_placement(
                current,
                physical,
                logical,
                spec.local_experts,
                ranks_per_node,
                static_dispatch=static_dispatch,
                layer_ids=candidates,
            )
            # A rank-local permutation may have restored the entire layer.
            candidates = tuple(
                row
                for row in candidates
                if row in narrowed_rows or not torch.equal(physical[row], current[row])
            )
    layers_to_move = _select_layers_for_migration(
        candidates,
        current,
        physical,
        counts,
        spec.local_experts,
        known_gains,
        observed=observed,
        charge_transfers=spec.nodes == 1 and spec.dispatch_mode == "unique",
    )
    if not layers_to_move:
        return None
    install_order = torch.tensor(layers_to_move, dtype=torch.long, device="cpu")
    return MigrationPlacement(
        layers=tuple(layer_for_row[row] for row in layers_to_move),
        physical_to_logical=physical.index_select(0, install_order),
        logical_to_physical=logical.index_select(0, install_order),
        static_dispatch=static_dispatch.index_select(0, install_order)
        if static_dispatch is not None
        else None,
    )


def _align_placement(
    old,
    physical,
    logical,
    local_experts,
    ranks_per_node,
    *,
    static_dispatch=None,
    layer_ids=None,
):
    """Keep resident rows in place. Static picks are remapped in place within ranks."""
    if torch.equal(old, physical):
        return physical, logical

    from scipy.optimize import linear_sum_assignment

    layers, capacity = physical.shape
    live_rows = old.numpy().reshape(layers, -1, local_experts)
    planned_rows = physical.numpy().reshape(live_rows.shape)
    slots = np.arange(capacity).reshape(-1, local_experts)
    order = np.tile(slots, (layers, 1, 1))
    offsets = np.arange(local_experts)
    alignment_width = len(slots) if static_dispatch is not None else ranks_per_node
    for layer in range(layers) if layer_ids is None else layer_ids:
        for start in range(0, len(slots), alignment_width):
            node = slice(start, start + alignment_width)
            live, planned = live_rows[layer, node], planned_rows[layer, node]
            if np.array_equal(live, planned):
                continue
            if static_dispatch is not None:
                sources = np.arange(len(planned))
            else:
                # One receive supplies all local replicas of an expert.
                resident, wanted, receives = _receive_cost(
                    live, planned, logical.shape[1]
                )
                endpoint = receives
                if ranks_per_node == len(slots):
                    endpoint = np.maximum(receives, _send_upper_bound(resident, wanted))
                sources = _assign_ranks(receives, endpoint)
            aligned = order[layer, node]
            aligned[:] = slots[start + sources]
            matches = live[:, :, None] == planned[sources, None, :]
            diagonal = matches.diagonal(axis1=1, axis2=2)
            # Skip rank rows where identity already retains every possible hit.
            needs_assignment = diagonal.sum(1) < matches.any(axis=2).sum(1)
            for dest in np.flatnonzero(needs_assignment):
                slot_score = matches[dest].astype(np.int32) * (local_experts + 1)
                slot_score[offsets, offsets] += diagonal[dest]
                _, rows = linear_sum_assignment(slot_score, maximize=True)
                if slot_score[offsets, rows].sum() > slot_score.trace():
                    aligned[dest] = aligned[dest, rows]

    if static_dispatch is None:
        return _reindex_placement(physical, logical, order)

    # Static swaps already leave resident experts in place. Remap only
    # layers whose local slots were actually permuted.
    changed = np.flatnonzero((order != slots).any(axis=(1, 2)))
    if len(changed):
        picks = static_dispatch[changed]
        physical[changed], logical[changed] = _reindex_placement(
            physical[changed], logical[changed], order[changed], static_dispatch=picks
        )
        static_dispatch[changed] = picks
    return physical, logical


def _receive_cost(live, planned, num_experts):
    ranks = np.arange(len(live))[:, None]
    resident = np.zeros((len(live), num_experts), dtype=np.int32)
    wanted = np.zeros_like(resident)
    resident[ranks, live] = 1
    wanted[ranks, planned] = 1
    return resident, wanted, wanted.sum(axis=1) - resident @ wanted.T


def _min_remote_rows(live, planned, num_experts):
    from scipy.optimize import linear_sum_assignment

    _, _, cost = _receive_cost(live, planned, num_experts)
    return cost[linear_sum_assignment(cost)].sum()


def _send_upper_bound(resident, wanted):
    """Bound each single-node sender's rows for every prospective target group."""
    owners = resident.sum(axis=0)
    destinations = wanted.sum(axis=0)
    # The updater divides remote destinations evenly among current owners,
    # giving one extra destination to the first owners in rank order.
    position = resident.cumsum(axis=0) - 1
    quotient, remainder = np.divmod(destinations, owners)
    sends = (resident * (quotient + (position < remainder))).sum(axis=1)
    # A resident hit removes the last destination. Other owners may keep a
    # copy too, so this is an upper bound, exact for single-owner experts.
    saves_send = resident * (position == (destinations - 1) % owners)
    return sends[:, None] - saves_send @ wanted.T


def _assign_ranks(receives, endpoint):
    """Map live ranks to planned rank groups, prioritizing total receives."""
    from scipy.optimize import linear_sum_assignment

    ranks = np.arange(len(receives))
    _, assignment = linear_sum_assignment(receives)
    min_total_receives = receives[ranks, assignment].sum()
    endpoint_upper = endpoint[ranks, assignment].max()
    endpoint_lower = max(
        (min_total_receives + len(ranks) - 1) // len(ranks),
        endpoint.min(axis=0).max(),
        endpoint.min(axis=1).max(),
    )
    # Lower the busiest endpoint while preserving the minimum total receives.
    # An edge above the cap costs more by itself than an optimal assignment.
    while endpoint_lower < endpoint_upper:
        cap = (endpoint_lower + endpoint_upper) // 2
        capped_receives = np.where(endpoint <= cap, receives, min_total_receives + 1)
        _, candidate = linear_sum_assignment(capped_receives)
        if capped_receives[ranks, candidate].sum() == min_total_receives:
            assignment = candidate
            endpoint_upper = endpoint[ranks, candidate].max()
        else:
            endpoint_lower = cap + 1
    # Keep the solver's rank order when identity reaches both optima.
    if (
        receives.trace() == min_total_receives
        and endpoint.diagonal().max() <= endpoint_upper
    ):
        return ranks
    return assignment


def _reindex_placement(physical, logical, order, *, static_dispatch=None):
    """Move slots while preserving the planner's replica order and -1 padding."""
    layers, capacity = physical.shape
    old_slot_at_new_slot = torch.from_numpy(order.reshape(layers, capacity)).long()
    new_slot_for_old_slot = logical.new_empty((layers, capacity + 1))
    # The extra entry preserves -1 replica padding when indexed from the end.
    new_slot_for_old_slot[:, -1] = -1
    new_slot_ids = torch.arange(capacity, dtype=logical.dtype).expand_as(
        old_slot_at_new_slot
    )
    new_slot_for_old_slot.scatter_(1, old_slot_at_new_slot, new_slot_ids)
    layer_ids = torch.arange(layers)[:, None, None]
    if static_dispatch is not None:
        static_dispatch.copy_(new_slot_for_old_slot[layer_ids, static_dispatch.long()])
    return physical.gather(1, old_slot_at_new_slot), new_slot_for_old_slot[
        layer_ids, logical.long()
    ]


def _exchange_slots(expert_ids, features, slots, offers):
    """Solve independent layer assignments together. Rows of each cost matrix are ranks."""
    from scipy.optimize import linear_sum_assignment

    batches = np.arange(len(expert_ids))[:, None]
    layer_axis = batches[:, :, None]
    ranks = np.arange(len(slots))
    order = np.tile(slots, (len(batches), 1, 1))
    initial = expert_ids.reshape(order.shape)
    load = features[layer_axis, initial].sum(axis=2)
    resident = np.zeros((*order.shape[:2], features.shape[1]), dtype=np.int32)
    np.add.at(resident, (layer_axis, ranks[:, None], initial), 1)

    for sweep in offers:
        for offsets in sweep:
            offered = order[:, ranks, offsets]
            experts = expert_ids[batches, offered]
            vectors = features[batches, experts]
            base = load - vectors
            cost = base @ vectors.swapaxes(1, 2)
            blocked = resident[layer_axis, ranks[:, None], experts[:, None, :]]
            cost[(blocked > 0) & (experts[:, :, None] != experts[:, None, :])] = np.inf
            take = np.stack([linear_sum_assignment(matrix)[1] for matrix in cost])
            better = (
                cost[batches, ranks, take].sum(1) < cost.trace(axis1=1, axis2=2) - 1e-14
            )
            take = np.where(better[:, None], take, ranks)
            order[:, ranks, offsets] = offered[batches, take]
            resident[batches, ranks, experts] -= 1
            resident[batches, ranks, experts[batches, take]] += 1
            load = np.where(better[:, None, None], base + vectors[batches, take], load)
    return order


def _build_step_profiles(samples, totals, replicas, eligible_layers):
    """Group active steps by token count and normalize loads per replica."""
    layers, experts = replicas.shape
    features = np.zeros((layers, experts, _LOAD_PROFILE_BUCKETS))
    scoring_steps = {}
    for layer in eligible_layers:
        active = np.flatnonzero(totals[:, layer])
        by_size = active[np.argsort(totals[active, layer], kind="stable")]
        # The search uses a bounded sample. Migration admission still checks
        # the full window.
        scoring_steps[layer] = (
            by_size[np.linspace(0, len(active) - 1, _MAX_SCORING_STEPS, dtype=np.intp)]
            if len(active) > _MAX_SCORING_STEPS
            else active
        )
        groups = np.array_split(by_size, min(_LOAD_PROFILE_BUCKETS, len(active)))
        profiles = [
            samples[group, layer].sum(axis=0) / totals[group, layer].sum()
            for group in groups
        ]
        features[layer, :, : len(groups)] = (
            np.stack(profiles, axis=1) / replicas[layer, :, None]
        )
    return features, scoring_steps


def _alternate_budget(num_layers: int) -> int:
    # Limit extra solver work to one alternate per eight eligible layers.
    return (
        num_layers + _LAYERS_PER_ALTERNATE_SEARCH - 1
    ) // _LAYERS_PER_ALTERNATE_SEARCH


def _balance_recorded_steps(
    physical,
    logical,
    counts,
    local_experts,
    current,
    layer_ids,
    *,
    observed,
):
    """Refine replica placement, spending extra searches on layers with headroom."""
    layers, capacity = physical.shape
    slots = np.arange(capacity).reshape(-1, local_experts)
    ranks = np.arange(len(slots))
    columns = np.broadcast_to(np.arange(local_experts), slots.shape)
    offers = (columns.T, ((columns + ranks[:, None]) % local_experts).T)

    ids = physical.numpy()
    samples = counts.numpy()
    order = np.tile(slots, (layers, 1, 1))
    totals = observed.total
    eligible = np.intersect1d(
        np.flatnonzero(np.count_nonzero(totals, axis=0) >= 2), layer_ids
    )
    if not len(eligible):
        return physical, logical
    replicas = np.stack([np.bincount(row, minlength=logical.shape[1]) for row in ids])
    features, scoring_steps = _build_step_profiles(samples, totals, replicas, eligible)

    def exchange(layer_ids, schedules):
        # Bound temporary [layers, ranks, ranks] assignment matrices.
        for start in range(0, len(layer_ids), _EXCHANGE_BATCH_LAYERS):
            batch = layer_ids[start : start + _EXCHANGE_BATCH_LAYERS]
            yield batch, _exchange_slots(ids[batch], features[batch], slots, schedules)

    for batch, placement in exchange(eligible, offers):
        order[batch] = placement

    def score(peak, mass):
        tail = window_p95_index(len(mass))
        return np.array([peak.sum(), np.partition(peak / mass, tail)[tail]])

    def sampled_rank_load(layer, placement):
        steps = scoring_steps[layer]
        mass = totals[steps, layer]
        per_copy = samples[steps, layer] / replicas[layer]
        peak = per_copy[:, ids[layer, placement]].sum(axis=2).max(axis=1)
        return peak, mass, per_copy

    baseline = {}
    headroom = {}
    for layer in eligible:
        peak, mass, per_copy = sampled_rank_load(layer, order[layer])
        baseline[layer] = score(peak, mass)
        # No layout can beat the average rank or the busiest single replica.
        lower = np.maximum(mass / len(ranks), per_copy.max(axis=1))
        headroom[layer] = (1 - score(lower, mass) / baseline[layer]).sum()

    budget = _alternate_budget(len(headroom))
    shortlist = sorted(headroom, key=headroom.get, reverse=True)[:budget]
    shortlist = np.array([i for i in shortlist if headroom[i] > 1e-12], dtype=np.intp)
    # A fixed permutation gives a different exchange neighborhood on each
    # pass without making placement depend on the process's random state.
    rng = np.random.default_rng(0)
    alternate = [rng.random(slots.shape).argsort(axis=1).T for _ in offers]
    alternatives = []
    for batch, candidates in exchange(shortlist, alternate):
        for layer, candidate in zip(batch, candidates, strict=True):
            target = ids[layer, candidate]
            layer_loads = observed.select(layer)
            layer_counts = samples[:, layer]
            if not estimate_migration_gain(layer_counts, target, layer_loads):
                continue
            primary = ids[layer, order[layer]]
            primary_gain = estimate_migration_gain(layer_counts, primary, layer_loads)
            if primary_gain:
                # Only an alternative to an admissible primary spends the shared budget.
                peak, mass, _ = sampled_rank_load(layer, candidate)
                improvement = 1 - (score(peak, mass) / baseline[layer]).mean()
                if improvement <= 1e-12:
                    continue
            live = current[layer].numpy().reshape(slots.shape)
            extra = _min_remote_rows(live, target, logical.shape[1]) - _min_remote_rows(
                live, primary, logical.shape[1]
            )
            if not primary_gain:
                # A rejected primary bounds the fallback's cost but saves no rows
                # that could pay for another layer's migration.
                if extra <= 0:
                    order[layer] = candidate
                continue
            alternatives.append((extra, improvement, layer, candidate))

    # Apply row savings first, then spend them in order of gain per extra row.
    credit = 0
    for extra, _, layer, candidate in sorted(
        alternatives, key=lambda item: (item[0] > 0, -item[1] / max(item[0], 1))
    ):
        if extra <= credit:
            order[layer] = candidate
            credit -= extra

    return _reindex_placement(physical, logical, order)


def _paired_swaps(source, slots, observed, *, loads=None, movable=None):
    """Try up to two disjoint swaps per rank.

    Static placements supply projected loads including replicas and restrict
    swaps to singletons. Each movable slot has its exact per-step counts.
    """
    ranks, local = source.shape
    profiles = slots.T.reshape(ranks, local, -1)
    if loads is None:
        loads = profiles.sum(axis=1, dtype=np.float64)
    if movable is None:
        movable = np.ones_like(source, dtype=bool)
    candidate = source.copy()
    best, best_gain, best_rate = None, 0, 0

    def nearest(rank, target):
        residual = profiles[rank] - target[:, None, :]
        error = np.einsum("ijk,ijk->ij", residual, residual)
        error[~movable[rank]] = np.inf
        return error.argmin(axis=1)

    for _ in range(2):
        order = loads.sum(axis=1).argsort()
        light, heavy = order[: ranks // 2], order[::-1][: ranks // 2]
        # Aim to transfer half the per-step gap. First pick the outgoing
        # expert, then compensate for its residual with the return expert.
        gap = loads[heavy] - loads[light]
        high = nearest(heavy, gap * 0.5)
        low = nearest(light, profiles[heavy, high] - gap * 0.5)
        delta = profiles[heavy, high].astype(np.float64) - profiles[light, low]
        # The new gap is gap - 2 * delta. Keep only pairs that reduce
        # its squared norm over the window, then check the actual peaks.
        improves = (delta * (gap - delta)).sum(axis=1) > 0
        keep = movable[heavy, high] & movable[light, low] & improves
        if not keep.any():
            break
        a = heavy[keep], high[keep]
        b = light[keep], low[keep]
        candidate[a], candidate[b] = source[b], source[a]
        movable[a] = movable[b] = False
        loads[heavy[keep]] -= delta[keep]
        loads[light[keep]] += delta[keep]
        gain = peak_gain(observed.peak, loads.max(axis=0), observed.total, ranks)
        rows = (candidate != source).sum(axis=1).max()
        rate = gain / (_LAYER_INSTALL_OVERHEAD_ROWS + rows)
        if rate > best_rate:
            best, best_gain, best_rate = candidate.copy(), gain, rate
    return best, best_gain, best_rate


def _prefer_fewer_moves(
    old, physical, logical, counts, local_experts, layer_ids, *, observed, slot_counts
):
    """Compare paired swaps and the solver by peak savings per migration cost."""
    layers, capacity = old.shape
    live = old.numpy().reshape(layers, -1, local_experts)
    target = physical.numpy().reshape(live.shape)
    result = target.copy()
    samples = counts.numpy()
    cheaper_gains = {}
    for layer in layer_ids:
        source, reference = live[layer], target[layer]
        if not np.array_equal(np.sort(source, axis=None), np.arange(capacity)):
            continue
        loads = observed.select(layer)
        candidate, gain, rate = _paired_swaps(source, slot_counts[:, layer], loads)
        if not gain:
            continue
        # The solver aligns residents and the swaps touch each slot once.
        # With one copy per expert every changed slot needs one remote row.
        reference_cost = (
            _LAYER_INSTALL_OVERHEAD_ROWS + (source != reference).sum(axis=1).max()
        )
        # Skip scoring the full plan when even perfect balance cannot win.
        headroom = loads.peak.sum() - loads.total.sum() / len(source)
        if headroom > rate * reference_cost:
            reference_gain = estimate_migration_gain(
                samples[:, layer], reference, loads
            )
            if reference_gain / reference_cost > rate:
                continue
        result[layer] = candidate
        cheaper_gains[layer] = gain
    if not cheaper_gains:
        return physical, logical, cheaper_gains
    physical = torch.from_numpy(result.reshape(layers, capacity))
    logical = logical.clone()
    slots = torch.arange(capacity, dtype=logical.dtype)
    for layer in cheaper_gains:
        logical[layer].fill_(-1)
        logical[layer, :, 0].scatter_(0, physical[layer].long(), slots)
    return physical, logical, cheaper_gains


def fill_replica_slots(inverse, row, counts):
    """Index all slots of each expert in physical order, preserving -1 padding."""
    order = row.argsort(kind="stable")
    offsets = np.arange(len(row)) - np.repeat(counts.cumsum() - counts, counts)
    inverse[row[order], offsets] = order


def _try_static_swaps(rejected, gains, current, sources, local, physical, logical):
    """Retry high-imbalance layers with at most one exchange per rank.

    Moving only single-copy experts keeps the replica set intact. The caller
    still has to score the resulting static picks against every recorded step.
    """
    if not rejected and not gains:
        return [], set(), []
    mass = sources.sum(axis=0)
    load = mass.reshape(len(mass), -1, local).sum(axis=2)
    num_ranks = load.shape[1]
    totals = load.sum(axis=1)
    excess = load.max(axis=1) * num_ranks - totals

    # A singleton exchange moves at most one row per rank. A layer that
    # receives more than that in total also has a higher peak receive count.
    same_layer = []
    dense = []
    for layer, gain in gains.items():
        ideal = totals[layer] / num_ranks
        rows = _receive_rows(
            current[layer].reshape(num_ranks, local),
            physical[layer].reshape(num_ranks, local),
        )
        if rows.sum() > num_ranks:
            dense.append(layer)
            if not _covers_transfer_cost(gain, ideal, rows.max()):
                same_layer.append(layer)

    # Appending the extra candidates preserves the seeded replica picks
    # for the original retries. Try at most one extra swap per dense plan.
    rejected.sort(key=excess.__getitem__, reverse=True)
    same_layer.sort(key=excess.__getitem__, reverse=True)
    budget = _alternate_budget(len(rejected))
    extra = rejected[budget : budget + min(len(dense), budget)]
    retries = []
    primary = rejected[:budget] + same_layer[: _alternate_budget(len(same_layer))]
    for layer in primary + extra:
        row = current[layer]
        counts = np.bincount(row, minlength=logical.shape[1])
        # Keep the inverse within the width reserved by the primary solver.
        if counts.max() > logical.shape[2]:
            continue
        movable = (counts[row] == 1).reshape(-1, local)
        order = load[layer].argsort()
        pairs = len(order) // 2
        light, heavy = order[:pairs], order[::-1][:pairs]
        gap = load[layer, heavy] - load[layer, light]
        # Each rank belongs to at most one pair. Minimize the remaining
        # gap for every pair together, excluding experts with replicas.
        weight = mass[layer].reshape(num_ranks, local)
        high = 2 * weight[heavy] - gap[:, None]
        low = 2 * weight[light]
        error = np.abs(high[:, :, None] - low[:, None, :])
        error[~movable[heavy]] = np.iinfo(error.dtype).max
        error.swapaxes(1, 2)[~movable[light]] = np.iinfo(error.dtype).max
        # Row-major argmin preserves the heavy-then-light slot tie break.
        hi, lo = np.divmod(error.reshape(pairs, local * local).argmin(1), local)
        keep = error[np.arange(pairs), hi, lo] < gap
        if not keep.any():
            continue
        a = heavy[keep] * local + hi[keep]
        b = light[keep] * local + lo[keep]
        target = row.copy()
        target[a], target[b] = row[b], row[a]
        inverse = np.full_like(logical[layer], -1)
        fill_replica_slots(inverse, target, counts)
        retries.append((layer, target, inverse))
    return retries, set(extra), dense


def _score_static_swaps(
    current, target, inverse, picks, slots, sources, observed, local, *, primary=None
):
    """Keep the best admissible exchange within the paired swap's row budget."""
    from scipy.optimize import linear_sum_assignment

    ranks = len(current) // local
    destinations = picks[current].T // local
    bound = static_rank_load_bound(slots, destinations, sources, ranks, per_rank=True)
    peak = bound.max(1)
    best = peak_gain(observed.peak, peak, observed.total, ranks)
    if primary is not None:
        # A burst can hide regressions on smaller steps. Only replace an
        # admitted plan if the swap also preserves every observed live peak.
        if not best or np.any(peak > observed.peak):
            return 0.0
        baseline = static_rank_load_bound(
            slots, primary[current].T // local, sources, ranks
        )
        return best if np.all(peak <= baseline) else 0.0

    # A full pairing gives every rank a singleton to offer in a rotation.
    changed = np.flatnonzero(current != target)
    if ranks <= 2 or len(changed) != ranks:
        return best

    # Undo the disjoint pairs in the load bound. Replica dispatch stays fixed,
    # so each alternative only changes the contributions of its singletons.
    # Each pair is its own inverse. The old owner of the incoming expert
    # is also the destination of this rank's outgoing expert.
    incoming = inverse[current[changed], 0]
    paired_counts = slots[:, changed].astype(np.int64)
    bound += paired_counts - slots[:, incoming]
    # Sum the source histograms instead of scanning every recorded step again.
    mass = sources.sum(0).reshape(ranks, local)
    load = mass.sum(1)
    steps = slots.reshape(len(slots), ranks, local).sum(2)
    single = (np.bincount(current)[current] == 1).reshape(ranks, local)
    excess = np.maximum(load - load.mean(), 0)
    # Moving the hottest singleton can overshoot a small imbalance. If the
    # pairs failed, only try to offload each rank's excess over the mean.
    closest = np.where(single, np.abs(mass - excess[:, None]), np.inf).argmin(1)
    candidates = (closest,)
    if best:
        hottest = np.where(single, mass, -1).argmax(1)
        candidates = (hottest, closest)

    def assign(counts):
        # In the sum of squared loads, only the cross term between remaining
        # and incoming traffic depends on the assignment.
        cost = (steps - counts).T @ counts.astype(np.float64)
        return linear_sum_assignment(cost)[1]

    winner = None
    rank_ids = np.arange(ranks)
    for offsets in candidates:
        offered = rank_ids * local + offsets
        counts = slots[:, offered].astype(np.int64)
        take = assign(counts)
        if np.array_equal(take, rank_ids):
            continue
        candidate_peak = (bound - counts + counts[:, take]).max(1)
        gain = peak_gain(observed.peak, candidate_peak, observed.total, ranks)
        if gain <= best:
            continue
        if not best:
            # This would add a migration. Require the same saving and P95
            # checks in both halves so a short burst cannot carry the window.
            mid = len(candidate_peak) // 2
            if not all(
                peak_gain(observed.peak[s], candidate_peak[s], observed.total[s], ranks)
                for s in (slice(None, mid), slice(mid, None))
            ):
                continue
        best = gain
        winner = offered, take

    if winner is None:
        # Reassign the paired singletons only if a rank can stay put and
        # both halves of the window improve on the original pairs.
        if not best or len(peak) < 2:
            return best
        take = assign(paired_counts)
        # An identity assignment can score well from replica dispatch alone,
        # but unchanged layouts are filtered before installation.
        if not 0 < np.count_nonzero(take != rank_ids) < ranks:
            return best
        candidate_peak = (bound - paired_counts + paired_counts[:, take]).max(1)
        mid = len(peak) // 2
        saved = peak - candidate_peak
        if saved[:mid].sum() <= 0 or saved[mid:].sum() <= 0:
            return best
        gain = peak_gain(observed.peak, candidate_peak, observed.total, ranks)
        if gain <= best:
            return best
        best = gain
        offered = changed
        update = changed
    else:
        # Restore both sides of the original pairs before installing the cycle.
        offered, take = winner
        target[:] = current
        update = np.union1d(changed, offered)

    target[offered] = current[offered[take]]
    inverse[target[update], 0] = update
    picks[target[update]] = update[:, None]
    return best


def _resident_singleton_matches(current, inverse, counts, local):
    """Yield local matches, trying a broad load range before a tighter one.

    Only permute slots that already require a transfer. Replicas, static picks
    for replicated experts, and all local hits stay on their planned ranks.
    """
    from scipy.optimize import linear_sum_assignment

    singleton = np.bincount(current, minlength=len(inverse)) == 1
    singleton &= (inverse >= 0).sum(axis=1) == 1
    owner = np.empty(len(inverse), dtype=np.intp)
    owner[current] = np.arange(len(current)) // local
    experts = np.flatnonzero(singleton & (owner != inverse[:, 0] // local))
    if len(experts) < 2:
        return

    load = counts[:, experts].sum(axis=0)
    order = load.argsort(kind="stable")
    experts, load = experts[order], load[order]
    slots = inverse[experts, 0]
    src, dst = owner[experts], slots // local
    mean = load.mean()
    for tolerance in _STATIC_MATCH_LOAD_TOLERANCES:
        # Capping costs lets the solver leave poor matches for another rank.
        limit = mean * tolerance
        free = np.ones(len(slots), dtype=bool)
        chosen = np.full(len(experts), -1, dtype=np.intp)
        for rank in range(len(current) // local):
            residents = np.flatnonzero(src == rank)
            targets = np.flatnonzero(dst == rank)
            cost = np.abs(load[residents, None] - load[targets])
            i, j = linear_sum_assignment(np.minimum(cost, limit))
            keep = cost[i, j] < limit
            matched = targets[j[keep]]
            chosen[residents[i[keep]]] = matched
            free[matched] = False
        if free.all():
            return
        # Both lists are load-sorted. Pair the remaining experts and slots in order.
        chosen[chosen < 0] = np.flatnonzero(free)
        yield experts, slots[chosen]


def _repair_static_match(
    live, primary, target, picks, slots, sources, observed, local, minimum
):
    """Recover the solver's savings after keeping more experts on their ranks."""
    ranks = len(live) // local
    # The bound accounts for replica traffic. Only singletons in both layouts
    # have an exact step profile that can be subtracted from it and moved.
    loads = static_rank_load_bound(
        slots, picks[live].T // local, sources, ranks, per_rank=True
    )
    movable = (np.bincount(live)[target] == 1) & (np.bincount(target)[target] == 1)
    owner = np.empty(len(live), dtype=np.intp)
    owner[live] = np.arange(len(live))
    current = live.reshape(ranks, local)
    candidate, gain, _ = _paired_swaps(
        target.reshape(ranks, local),
        slots[:, owner[target]],
        observed,
        loads=loads.T.astype(np.float64),
        movable=movable.reshape(ranks, local),
    )
    if candidate is None or gain < minimum:
        return None
    before = _receive_rows(current, primary.reshape(ranks, local))
    after = _receive_rows(current, candidate)
    if after.sum() >= before.sum() or after.max() > before.max():
        return None
    return candidate.ravel(), gain


def _admit_dispatch_layers(
    candidate_rows,
    current,
    physical,
    logical,
    spec,
    ranks_per_node,
    *,
    window,
    counts,
    observed,
    fallbacks,
    narrowed_rows,
):
    """Return accepted gains and static picks, applying passing fallbacks in place."""
    if not candidate_rows:
        return {}, None

    static_dispatch = None
    if spec.dispatch_mode == "static":
        from sglang.srt.eplb.expert_location import (
            compute_logical_to_rank_dispatch_physical_map,
        )

        static_dispatch = compute_logical_to_rank_dispatch_physical_map(
            logical, spec.source_groups, spec.physical_experts, ep_rank=None
        )

    assert window.slot_counts is not None
    physical_counts = window.slot_counts.numpy()
    logical_counts = counts.numpy()
    current_layout = current.numpy()

    # Slice NumPy views in the scoring loop. Accepted rows write through
    # to the solver's CPU tensors, so only trial layouts need copies.
    planned = physical.numpy()
    replicas = logical.numpy()
    routes = static_dispatch.numpy() if static_dispatch is not None else None
    sources = window.source_totals.numpy() if window.source_totals is not None else None
    active = (
        window.active_sources.numpy() if window.active_sources is not None else None
    )

    def score(row, target, inverse, dispatch=None):
        if row not in narrowed_rows and np.array_equal(target, current_layout[row]):
            return 0.0
        return score_dispatch_migration(
            logical_counts[:, row],
            physical_counts[:, row],
            observed.select(row),
            current_layout[row],
            inverse,
            spec.local_experts,
            ranks_per_node,
            static_dispatch=dispatch,
            source_totals=sources[:, row] if sources is not None else None,
            score_locality=spec.score_locality,
            active_sources=active[:, row] if active is not None else None,
        )

    # On one node static dispatch has no cross-node locality term.
    # Batch dense primary plans only. Keep the scalar path for sparse
    # candidates, alternatives and the other routing policies.
    gains = {}
    primary_rows = candidate_rows
    if (
        routes is not None
        and spec.nodes == 1
        and spec.source_groups <= ranks_per_node
        and len(candidate_rows) * 2 >= len(planned)
    ):
        gains = static_layer_gains(
            current_layout,
            routes,
            physical_counts,
            sources,
            observed,
            spec.local_experts,
            candidate_rows,
        )
        primary_rows = ()
    for row in primary_rows:
        dispatch = routes[row] if routes is not None else None
        gain = score(row, planned[row], replicas[row], dispatch)
        if gain:
            gains[row] = gain
            continue

        fallback = fallbacks.get(row)
        if fallback is None:
            continue
        fallback_physical, fallback_logical = _align_placement(
            current[row : row + 1], *fallback, spec.local_experts, ranks_per_node
        )
        if torch.equal(fallback_logical[0], logical[row]):
            continue
        fallback_gain = score(
            row, fallback_physical[0].numpy(), fallback_logical[0].numpy()
        )
        if fallback_gain:
            physical[row].copy_(fallback_physical[0])
            logical[row].copy_(fallback_logical[0])
            gains[row] = fallback_gain

    if routes is not None and spec.nodes == 1 and planned.shape[1] > replicas.shape[1]:
        assert sources is not None
        # Keep the solver's replica placement. A cheaper permutation still
        # has to pass the same P95 guard and preserve the original score.
        for row, previous_gain in gains.items():
            matches = _resident_singleton_matches(
                current_layout[row],
                replicas[row],
                logical_counts[:, row],
                spec.local_experts,
            )
            broad_match = None
            for experts, slots in matches:
                target = planned[row].copy()
                inverse = replicas[row].copy()
                picks = routes[row].copy()
                target[slots] = experts
                inverse[experts, 0] = slots
                picks[experts] = slots[:, None]
                gain = score(row, target, inverse, picks)
                if gain >= previous_gain:
                    break
                # The broad match retains the most residents. Two swap rounds
                # could move two rows per rank, so skip smaller transfers.
                if broad_match is None and len(experts) > 2 * spec.source_groups:
                    broad_match = target, inverse, picks
            else:
                if broad_match is None:
                    continue
                target, inverse, picks = broad_match
                repaired = _repair_static_match(
                    current_layout[row],
                    planned[row],
                    target,
                    picks,
                    physical_counts[:, row],
                    sources[:, row],
                    observed.select(row),
                    spec.local_experts,
                    previous_gain,
                )
                if repaired is None:
                    continue
                new_target, gain = repaired
                changed = np.flatnonzero(new_target != target)
                target = new_target
                inverse[target[changed], 0] = changed
                picks[target[changed]] = changed[:, None]
            planned[row] = target
            replicas[row] = inverse
            routes[row] = picks
            gains[row] = gain

        retries, extra, dense = _try_static_swaps(
            [i for i in candidate_rows if i not in gains],
            gains,
            current_layout,
            sources,
            spec.local_experts,
            planned,
            replicas,
        )
        if retries:
            dispatches = compute_logical_to_rank_dispatch_physical_map(
                torch.from_numpy(np.stack([inverse for _, _, inverse in retries])),
                spec.source_groups,
                spec.physical_experts,
                ep_rank=None,
            ).numpy()
            alternatives = {}
            for (row, target, inverse), picks in zip(retries, dispatches, strict=True):
                gain = _score_static_swaps(
                    current_layout[row],
                    target,
                    inverse,
                    picks,
                    physical_counts[:, row],
                    sources[:, row],
                    observed.select(row),
                    spec.local_experts,
                    primary=routes[row] if row in gains else None,
                )
                if gain:
                    planned[row] = target
                    replicas[row] = inverse
                    routes[row] = picks
                    if row in extra:
                        alternatives[row] = gain
                    else:
                        if row in dense:
                            dense.remove(row)  # Already replaced by its own swap.
                        gains[row] = gain
            _prefer_sparse_layers(gains, alternatives, dense)
    return gains, static_dispatch


def _prefer_sparse_layers(gains, alternatives, dense):
    """Keep the layer count fixed and preserve or improve projected savings."""
    offers = sorted(alternatives, key=alternatives.get, reverse=True)
    for layer, swap in zip(sorted(dense, key=gains.get), offers, strict=False):
        if alternatives[swap] < gains[layer]:
            break
        del gains[layer]
        gains[swap] = alternatives[swap]


def _receive_rows(live, target):
    """Count each incoming expert once per rank, excluding local replicas."""
    ranks = np.arange(len(live))[:, None]
    incoming = np.zeros((len(live), live.size), dtype=bool)
    incoming[ranks, target] = True
    incoming[ranks, live] = False
    return incoming.sum(axis=1)


def _covers_transfer_cost(gain, ideal, rows):
    cost = rows + _LAYER_INSTALL_OVERHEAD_ROWS
    return gain * _LAYER_INSTALL_OVERHEAD_ROWS > MIN_RANK_LOAD_SAVING * ideal * cost


def _select_layers_for_migration(
    candidate_rows,
    old,
    physical,
    counts,
    local_experts,
    known_gains,
    *,
    observed,
    charge_transfers,
):
    """Order admitted layers by load saved per estimated migration cost."""
    load = counts.numpy()
    before = old.numpy()
    after = physical.numpy()
    priorities = {}
    for layer in candidate_rows:
        live = before[layer].reshape(-1, local_experts)
        target = after[layer].reshape(live.shape)
        gain = known_gains.get(layer)
        if gain is None:
            gain = estimate_migration_gain(
                load[:, layer], target, observed.select(layer)
            )
        if not gain:
            continue
        peak_receive_rows = _receive_rows(live, target).max()
        priority = gain / (peak_receive_rows + _LAYER_INSTALL_OVERHEAD_ROWS)
        if charge_transfers:
            # Single-host unique plans have no replica or locality benefit.
            ideal = observed.total[:, layer].sum() / len(live)
            if priority <= _MIN_UNIQUE_SAVING_PER_ROW * ideal:
                continue
        priorities[layer] = priority

    return tuple(sorted(priorities, key=priorities.get, reverse=True))
