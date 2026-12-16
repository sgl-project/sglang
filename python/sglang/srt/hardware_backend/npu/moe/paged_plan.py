"""Host-side planning for eager TP1 expert paging."""

from collections import defaultdict


def fixed_layer_budget(device, total_bytes, num_layers, *, heat=None, load=None):
    """Policy hook: bytes available to one layer on this device, staging included.

    A coordinator can substitute a per-device allocation from heat and load samples.
    Zero disables the extra byte cap; the explicit resident count still bounds HBM.
    """
    if total_bytes < 0 or num_layers < 1:
        raise ValueError("Invalid paged expert budget or layer count")
    return total_bytes // num_layers if total_bytes else None


def resident_count(requested, expert_count, top_k, page_bytes, budget_bytes, staging=1):
    slots = min(requested, expert_count)
    if budget_bytes is not None:
        slots = min(slots, budget_bytes // page_bytes - staging)
    if slots < top_k:
        raise ValueError(
            "Paged expert budget must fit top-k demand pages and the staging pages"
        )
    return slots


def group_routes(rows, expert_count):
    """Flatten in original token/top-k order; -1 is the dispatcher padding ID."""
    groups = defaultdict(list)
    for index, expert in enumerate(rows):
        if 0 <= expert < expert_count:
            groups[expert].append(index)
        elif expert != -1:
            raise ValueError(f"Unexpected routed expert {expert} for E={expert_count}")
    return groups


def grouped_positions(wave, groups, slots, slot_map=None):
    """Positions in grouped-matmul input order, and row counts for physical slots."""
    counts = [0] * slots
    positions = []
    physical = wave.slots if slot_map is None else (slot_map[s] for s in wave.slots)
    for slot, expert in sorted(zip(physical, wave.experts, strict=True)):
        indices = groups[expert]
        counts[slot] = len(indices)
        positions.extend(indices)
    return positions, counts
