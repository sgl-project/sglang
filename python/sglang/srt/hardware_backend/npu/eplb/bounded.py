"""Split a placement into bounded, independently installable expert layouts."""

from collections import defaultdict
from operator import ne

import numpy as np
import torch

from sglang.srt.hardware_backend.npu.eplb.placement import (
    MigrationPlacement,
    fill_replica_slots,
)


def _move_cycles(old: list[int], target: list[int]) -> list[list[int]]:
    """Match slots carrying the same expert, then pair the surplus replicas."""
    sources = defaultdict(list)
    for slot, (a, b) in enumerate(zip(old, target, strict=True)):
        if a != b:
            sources[a].append(slot)

    # A destination points to the old slot it takes. Only replica count changes
    # can leave unmatched ends. Each expert has a permanent or matched copy.
    edges = {}
    extra = []
    for slot, (a, b) in enumerate(zip(old, target, strict=True)):
        if a != b:
            if sources[b]:
                edges[slot] = sources[b].pop()
            else:
                extra.append(slot)
    surplus = (i for slots in sources.values() for i in slots)
    edges.update(zip(extra, surplus, strict=True))
    cycles = []
    while edges:
        slot = next(iter(edges))
        path = []
        while slot in edges:
            path.append(slot)
            slot = edges.pop(slot)
        cycles.append(path)
    return sorted(cycles, key=len, reverse=True)


def _transitions(
    old: list[int],
    target: list[int],
    local: int,
    limit: int,
    *,
    use_layer_exchange=False,
):
    """Yield safe intermediate layouts, leaving the exact final row to the caller."""
    # Unchanged slots need no scratch. If every rank fits, publish the
    # solver's layout directly without building the move graph.
    changes = [
        sum(map(ne, old[i : i + local], target[i : i + local]))
        for i in range(0, len(old), local)
    ]
    peak = max(changes)
    if peak <= limit:
        return

    def fits(completed):
        # Parked slots still need a final write.
        return all(
            total - written <= limit
            for total, written in zip(changes, completed, strict=True)
        )

    cycles = _move_cycles(old, target)
    # Layer exchange gathers outgoing rows in the unused staging tail. For a
    # two-step move, leave room for sends in both steps when possible.
    half = (peak + 1) // 2
    if use_layer_exchange and half < limit:
        middle = old.copy()
        _, done = _advance_cycles(middle, target, local, half, cycles)
        if fits(done):
            yield middle
            return

    current = old.copy()
    pending, done = _advance_cycles(current, target, local, limit, cycles)
    if peak <= 2 * limit:
        if fits(done):
            yield current
            return

        # Preserve the forward cuts first. If none fit, try extending
        # each cut backwards around the same cycle.
        trials = 16
        for i in range(1, 2 * trials):
            rotated = []
            for path in cycles:
                start = round((i % trials) * len(path) / trials)
                rotated.append(path[start:] + path[:start])
            middle = old.copy()
            _, done = _advance_cycles(
                middle, target, local, limit, rotated, extend=i >= trials
            )
            if fits(done):
                yield middle
                return
    while pending:
        yield current.copy()
        pending, _ = _advance_cycles(current, target, local, limit, pending)


def _advance_cycles(current, target, local, limit, pending, *, extend=False):
    """Apply one install and return unfinished cycles and final writes per rank."""
    remaining = [limit] * (len(current) // local)
    later = []
    parked = []
    for path in pending:
        count = 0
        for slot in path:
            rank = slot // local
            if not remaining[rank]:
                break
            remaining[rank] -= 1
            count += 1
        if extend and count < len(path):
            # A full rank can block the next slot while the other end
            # of the cycle still fits. Rotate that suffix to the front
            # so the combined segment needs just one parking slot.
            start = len(path)
            while start > count and remaining[path[start - 1] // local]:
                start -= 1
                remaining[path[start] // local] -= 1
            if start < len(path):
                count += len(path) - start
                path = path[start:] + path[:start]
        if count < len(path):
            if count < 2:
                remaining[path[0] // local] += count
                later.append(path)
                continue
            # Close this prefix by parking its displaced expert in the
            # last slot. Resume there next time. A limit >= 2 guarantees
            # progress even when consecutive slots share one rank.
            count -= 1
            current[path[count]] = current[path[0]]
            parked.append(path[count] // local)
            later.append(path[count:])
        for slot in path[:count]:
            current[slot] = target[slot]
    done = [limit - free for free in remaining]
    for rank in parked:
        done[rank] -= 1
    return later, done


def split_placement(
    plan: MigrationPlacement,
    current: torch.Tensor,
    local: int,
    limit: int,
    *,
    use_layer_exchange: bool = False,
) -> MigrationPlacement:
    """Expand on rank zero only. Preserve the solver's exact final dispatch."""
    if limit < 2:
        raise ValueError("Bounded EPLB staging requires at least two rows")
    layers = []
    final = []
    intermediate = []
    rows = []
    for i, layer in enumerate(plan.layers):
        target = plan.physical_to_logical[i].tolist()
        for row in _transitions(
            current[layer].tolist(),
            target,
            local,
            limit,
            use_layer_exchange=use_layer_exchange,
        ):
            intermediate.append(len(layers))
            layers.append(layer)
            rows.append(row)
        final.append(len(layers))
        layers.append(layer)
        rows.append(target)
    if not intermediate:
        return plan

    # Build a dense inverse for each intermediate state. Every slot remains
    # addressable, including a replica temporarily parked on another rank.
    logical = plan.logical_to_physical
    width = logical.size(-1)
    size = logical.size(1)
    physical = torch.tensor(rows, dtype=plan.physical_to_logical.dtype, device="cpu")
    middle = physical.numpy()[intermediate]
    counts = np.stack([np.bincount(row, minlength=size) for row in middle])
    if not counts.all():
        raise ValueError("Intermediate EPLB placement lost a logical expert")
    inverse = logical.new_full((len(rows), size, max(width, int(counts.max()))), -1)
    inverse[final, :, :width] = logical
    for index, row, freq in zip(intermediate, middle, counts, strict=True):
        fill_replica_slots(inverse[index].numpy(), row, freq)

    static = plan.static_dispatch
    if static is not None:
        from sglang.srt.eplb.expert_location import (
            compute_logical_to_rank_dispatch_physical_map,
        )

        static = static.new_empty((len(rows), *static.shape[1:]))
        static[final] = plan.static_dispatch
        static[intermediate] = compute_logical_to_rank_dispatch_physical_map(
            inverse[intermediate], static.size(-1), physical.size(1), ep_rank=None
        )
    return MigrationPlacement(tuple(layers), physical, inverse, static)
