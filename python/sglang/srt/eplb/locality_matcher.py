"""Locality-preserving EPLB placement matching, per-layer hysteresis, and EWMA smoothing.

Reduces expert-weight migration traffic during EPLB rebalancing without sacrificing
load balance:
1. Two-level exact-isomorphism matching permutes proposed node bags and intra-node
   GPU bags via deterministic maximum-weight bipartite matching (Hungarian algorithm)
   to maximize expert overlap with the currently installed layout while preserving
   the exact per-GPU load distribution produced by the EPLB solver.
2. Multiset in-place slot preservation keeps retained expert replicas (including
   same-GPU duplicates) at their existing local slot indices, converting same-GPU
   2x-HBM staging copies into zero-byte unchanged slots.
3. Per-layer hysteresis filtering skips layers that are already balanced or whose
   projected balancedness gain is below a configured minimum, and optional EWMA
   smoothing damps noisy single-window routing spikes.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import msgspec
import torch


class MovementStats(msgspec.Struct, frozen=True):
    """Exact breakdown of slot-level movement between two physical-to-logical maps."""

    total_slots: int
    unchanged_slots: int
    same_gpu_moves: int
    same_node_moves: int
    cross_node_moves: int

    @property
    def total_moves(self) -> int:
        return self.same_gpu_moves + self.same_node_moves + self.cross_node_moves

    @property
    def p2p_moves(self) -> int:
        return self.same_node_moves + self.cross_node_moves


class LayerSelectionResult(msgspec.Struct, frozen=True):
    """Output of per-layer hysteresis selection for a rebalance round."""

    selected_layer_ids: Tuple[int, ...]
    skipped_layer_ids: Tuple[int, ...]
    old_balancedness: Dict[int, float]
    new_balancedness: Dict[int, float]
    recovery_layer_ids: Tuple[int, ...] = ()
    invalid_new_layer_ids: Tuple[int, ...] = ()


def solve_deterministic_max_weight_assignment(
    weights: Sequence[Sequence[int]],
) -> List[int]:
    """Solve exact maximum-weight bipartite matching on an ``N x N`` integer matrix.

    Returns ``assign`` of length ``N`` where row ``dst`` is matched to column
    ``assign[dst]``, maximizing ``sum(weights[dst][assign[dst]])``.

    Ties are broken deterministically in exact integer arithmetic:
    1. Strictly prefer identity matches (``src == dst``) among maximum-weight solutions.
    2. Break any remaining ties by canonical ascending index order so every distributed
       rank computes the exact same permutation without communication.
    """
    n = len(weights)
    if n == 0:
        return []
    if n == 1:
        if len(weights[0]) != 1:
            raise ValueError("weights must be a square matrix")
        return [0]

    for row in weights:
        if len(row) != n:
            raise ValueError("weights must be a square matrix")

    # Scale primary weights by (n + 1) so the +1 identity tie-break bonus (total <= n)
    # can never trade away even 1 unit of primary overlap.
    scale = n + 1
    scaled_scores = [
        [int(weights[dst][src]) * scale + (1 if dst == src else 0) for src in range(n)]
        for dst in range(n)
    ]
    max_score = max(val for row in scaled_scores for val in row)
    # 1-indexed non-negative minimization matrix for Kuhn-Munkres / Hungarian algorithm.
    cost: List[List[int]] = [[0] * (n + 1)]
    for dst in range(n):
        cost.append([0] + [max_score - scaled_scores[dst][src] for src in range(n)])

    inf = (max_score - min(val for row in scaled_scores for val in row) + 1) * (
        n + 1
    ) + 1
    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_cost = cost[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_cost[j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assign = [0] * n
    for j in range(1, n + 1):
        assign[p[j] - 1] = j - 1
    return assign


def _multiset_overlap(lhs: Counter[int], rhs: Counter[int]) -> int:
    """Return the multiset intersection cardinality ``sum(min(lhs[k], rhs[k]))``."""
    if len(lhs) > len(rhs):
        lhs, rhs = rhs, lhs
    total = 0
    for key, count in lhs.items():
        other = rhs.get(key, 0)
        if other:
            total += count if count < other else other
    return total


def _align_gpu_slots_in_place(
    old_slots: Sequence[int],
    new_slots: Sequence[int],
) -> List[int]:
    """Reorder ``new_slots`` to maximize exact slot matches against ``old_slots``.

    Preserves the exact multiset of ``new_slots`` (including duplicate expert replicas)
    while leaving every retained replica at its prior local slot index so
    ``expert_location_updater`` treats it as a zero-byte unchanged slot rather than a
    same-GPU 2x-HBM copy.
    """
    num_slots = len(new_slots)
    remaining: Counter[int] = Counter(new_slots)
    aligned: List[Optional[int]] = [None] * num_slots

    for slot_idx in range(num_slots):
        expert_id = old_slots[slot_idx]
        if remaining.get(expert_id, 0) > 0:
            aligned[slot_idx] = expert_id
            remaining[expert_id] -= 1

    # Collect arriving experts in deterministic proposed order respecting remaining counts.
    arriving: List[int] = []
    for expert_id in new_slots:
        if remaining.get(expert_id, 0) > 0:
            arriving.append(expert_id)
            remaining[expert_id] -= 1

    arrive_iter = iter(arriving)
    return [val if val is not None else next(arrive_iter) for val in aligned]


def match_expert_placement_min_movement(
    old_physical_to_logical_map: torch.Tensor,
    new_physical_to_logical_map: torch.Tensor,
    *,
    num_gpus: int,
    num_nodes: int = 1,
    active_ranks: Optional[Sequence[bool]] = None,
) -> torch.Tensor:
    """Permute node bags, intra-node GPU bags, and local slots to minimize movement.

    Exact isomorphism invariant:
    - When ``active_ranks`` contains inactive (faulted/retired) GPUs, inactive GPUs
      remain fixed in place and matching runs only across active GPUs (matching
      ``elasticity_aware.py``'s flat global fallback).
    - Otherwise, each node receives an entire node bag from
      ``new_physical_to_logical_map`` (preserving hierarchical group-to-node packing),
      each GPU within a node receives an entire GPU bag from that node bag
      (preserving the exact per-GPU load balance and balancedness), and each GPU
      retains overlapping experts (as a multiset) in their exact old local slot indices.
    """
    if old_physical_to_logical_map.ndim != 2 or new_physical_to_logical_map.ndim != 2:
        raise ValueError(
            "physical_to_logical maps must be 2D [num_layers, num_physical_experts]"
        )
    if old_physical_to_logical_map.shape != new_physical_to_logical_map.shape:
        raise ValueError(
            f"Map shapes must match: old={tuple(old_physical_to_logical_map.shape)} "
            f"vs new={tuple(new_physical_to_logical_map.shape)}"
        )
    num_layers, num_physical_experts = new_physical_to_logical_map.shape
    if num_gpus <= 0 or num_physical_experts % num_gpus != 0:
        raise ValueError(
            f"num_gpus ({num_gpus}) must positively divide num_physical_experts "
            f"({num_physical_experts})"
        )
    if num_nodes <= 0 or num_gpus % num_nodes != 0:
        raise ValueError(
            f"num_nodes ({num_nodes}) must positively divide num_gpus ({num_gpus})"
        )

    active_gpu_indices: Optional[List[int]] = None
    if active_ranks is not None:
        if len(active_ranks) != num_gpus:
            raise ValueError(
                f"active_ranks length ({len(active_ranks)}) must equal num_gpus ({num_gpus})"
            )
        active_flags = [bool(x) for x in active_ranks]
        if not all(active_flags):
            active_gpu_indices = [g for g, ok in enumerate(active_flags) if ok]

    slots_per_gpu = num_physical_experts // num_gpus
    gpus_per_node = num_gpus // num_nodes
    slots_per_node = gpus_per_node * slots_per_gpu

    old_rows = old_physical_to_logical_map.detach().cpu().tolist()
    new_rows = new_physical_to_logical_map.detach().cpu().tolist()
    matched_rows: List[List[int]] = []

    for layer_idx in range(num_layers):
        old_layer = old_rows[layer_idx]
        new_layer = new_rows[layer_idx]

        # Sparse inactive GPUs (elasticity-aware fault mode): keep inactive GPUs fixed
        # and match only across active GPUs.
        if active_gpu_indices is not None:
            out_layer = list(new_layer)
            num_active = len(active_gpu_indices)
            if num_active > 0:
                old_active_bags = [
                    old_layer[g * slots_per_gpu : (g + 1) * slots_per_gpu]
                    for g in active_gpu_indices
                ]
                new_active_bags = [
                    new_layer[g * slots_per_gpu : (g + 1) * slots_per_gpu]
                    for g in active_gpu_indices
                ]
                if num_active > 1:
                    old_c = [Counter(bag) for bag in old_active_bags]
                    new_c = [Counter(bag) for bag in new_active_bags]
                    weights = [
                        [
                            _multiset_overlap(old_c[dst_i], new_c[src_i])
                            for src_i in range(num_active)
                        ]
                        for dst_i in range(num_active)
                    ]
                    active_assign = solve_deterministic_max_weight_assignment(weights)
                else:
                    active_assign = [0]
                for dst_i, gpu_id in enumerate(active_gpu_indices):
                    src_i = active_assign[dst_i]
                    aligned_slots = _align_gpu_slots_in_place(
                        old_active_bags[dst_i], new_active_bags[src_i]
                    )
                    start = gpu_id * slots_per_gpu
                    out_layer[start : start + slots_per_gpu] = aligned_slots
            matched_rows.append(out_layer)
            continue

        # Level 1: Node-bag permutation minimizing cross-node movement.
        if num_nodes > 1:
            old_node_counters = [
                Counter(old_layer[n * slots_per_node : (n + 1) * slots_per_node])
                for n in range(num_nodes)
            ]
            new_node_counters = [
                Counter(new_layer[n * slots_per_node : (n + 1) * slots_per_node])
                for n in range(num_nodes)
            ]
            node_weights = [
                [
                    _multiset_overlap(
                        old_node_counters[dst_n], new_node_counters[src_n]
                    )
                    for src_n in range(num_nodes)
                ]
                for dst_n in range(num_nodes)
            ]
            node_assign = solve_deterministic_max_weight_assignment(node_weights)
        else:
            node_assign = [0]

        out_layer = [0] * num_physical_experts

        # Level 2 & 3: Intra-node GPU-bag permutation + intra-GPU slot preservation.
        for dst_node in range(num_nodes):
            src_node = node_assign[dst_node]
            dst_gpu_base = dst_node * gpus_per_node
            src_gpu_base = src_node * gpus_per_node

            old_gpu_bags = [
                old_layer[
                    (dst_gpu_base + g) * slots_per_gpu : (dst_gpu_base + g + 1)
                    * slots_per_gpu
                ]
                for g in range(gpus_per_node)
            ]
            new_gpu_bags = [
                new_layer[
                    (src_gpu_base + g) * slots_per_gpu : (src_gpu_base + g + 1)
                    * slots_per_gpu
                ]
                for g in range(gpus_per_node)
            ]

            if gpus_per_node > 1:
                old_gpu_counters = [Counter(bag) for bag in old_gpu_bags]
                new_gpu_counters = [Counter(bag) for bag in new_gpu_bags]
                gpu_weights = [
                    [
                        _multiset_overlap(
                            old_gpu_counters[dst_g], new_gpu_counters[src_g]
                        )
                        for src_g in range(gpus_per_node)
                    ]
                    for dst_g in range(gpus_per_node)
                ]
                gpu_assign = solve_deterministic_max_weight_assignment(gpu_weights)
            else:
                gpu_assign = [0]

            for dst_g in range(gpus_per_node):
                src_g = gpu_assign[dst_g]
                aligned_slots = _align_gpu_slots_in_place(
                    old_gpu_bags[dst_g], new_gpu_bags[src_g]
                )
                start = (dst_gpu_base + dst_g) * slots_per_gpu
                out_layer[start : start + slots_per_gpu] = aligned_slots

        matched_rows.append(out_layer)

    return torch.tensor(
        matched_rows,
        dtype=new_physical_to_logical_map.dtype,
        device=new_physical_to_logical_map.device,
    )


def rebuild_logical_to_all_physical_map(
    physical_to_logical_map: torch.Tensor,
    num_logical_experts: int,
    *,
    active_ranks: Optional[Sequence[bool]] = None,
) -> torch.Tensor:
    """Rebuild ``logical_to_all_physical_map`` matching ``deepseek`` / ``elasticity_aware``."""
    if physical_to_logical_map.ndim != 2:
        raise ValueError(
            "physical_to_logical_map must be 2D [num_layers, num_physical_experts]"
        )
    if num_logical_experts <= 0:
        raise ValueError(f"num_logical_experts must be > 0, got {num_logical_experts}")

    num_layers, num_physical = physical_to_logical_map.shape
    rows = physical_to_logical_map.detach().cpu().tolist()

    slots_per_gpu: Optional[int] = None
    active_flags: Optional[List[bool]] = None
    if active_ranks is not None:
        num_gpus = len(active_ranks)
        if num_gpus <= 0 or num_physical % num_gpus != 0:
            raise ValueError(
                f"active_ranks length ({num_gpus}) must positively divide "
                f"num_physical ({num_physical})"
            )
        active_flags = [bool(x) for x in active_ranks]
        if not all(active_flags):
            slots_per_gpu = num_physical // num_gpus

    per_layer: List[List[List[int]]] = []
    max_replicas = 1
    for layer_row in rows:
        buckets: List[List[int]] = [[] for _ in range(num_logical_experts)]
        for phys_id, log_id in enumerate(layer_row):
            if (
                slots_per_gpu is not None
                and active_flags is not None
                and not active_flags[phys_id // slots_per_gpu]
            ):
                continue
            if 0 <= log_id < num_logical_experts:
                buckets[log_id].append(phys_id)
                if len(buckets[log_id]) > max_replicas:
                    max_replicas = len(buckets[log_id])
        per_layer.append(buckets)

    log2phy = torch.full(
        (num_layers, num_logical_experts, max_replicas),
        -1,
        dtype=torch.int64,
    )
    for layer_idx, buckets in enumerate(per_layer):
        for log_id, phys_ids in enumerate(buckets):
            for replica_idx, phys_id in enumerate(phys_ids):
                log2phy[layer_idx, log_id, replica_idx] = phys_id

    return log2phy.to(device=physical_to_logical_map.device)


def compute_movement_stats(
    old_physical_to_logical_map: torch.Tensor,
    new_physical_to_logical_map: torch.Tensor,
    *,
    num_gpus: int,
    num_nodes: int = 1,
    layer_ids: Optional[Sequence[int]] = None,
) -> MovementStats:
    """Count exact unchanged, same-GPU, same-node P2P, and cross-node P2P slots."""
    old_rows = old_physical_to_logical_map.detach().cpu().tolist()
    new_rows = new_physical_to_logical_map.detach().cpu().tolist()
    num_layers = len(new_rows)
    num_physical = len(new_rows[0]) if num_layers else 0
    slots_per_gpu = num_physical // num_gpus
    gpus_per_node = num_gpus // num_nodes
    slots_per_node = gpus_per_node * slots_per_gpu

    eval_layers = range(num_layers) if layer_ids is None else layer_ids
    total_slots = 0
    unchanged = 0
    same_gpu = 0
    same_node = 0
    cross_node = 0

    for layer_idx in eval_layers:
        old_l = old_rows[layer_idx]
        new_l = new_rows[layer_idx]
        old_gpu_sets = [
            set(old_l[g * slots_per_gpu : (g + 1) * slots_per_gpu])
            for g in range(num_gpus)
        ]
        old_node_sets = [
            set(old_l[n * slots_per_node : (n + 1) * slots_per_node])
            for n in range(num_nodes)
        ]
        for dst_slot in range(num_physical):
            total_slots += 1
            target = new_l[dst_slot]
            if old_l[dst_slot] == target:
                unchanged += 1
                continue
            dst_gpu = dst_slot // slots_per_gpu
            if target in old_gpu_sets[dst_gpu]:
                same_gpu += 1
                continue
            dst_node = dst_gpu // gpus_per_node
            if target in old_node_sets[dst_node]:
                same_node += 1
            else:
                cross_node += 1

    return MovementStats(
        total_slots=total_slots,
        unchanged_slots=unchanged,
        same_gpu_moves=same_gpu,
        same_node_moves=same_node,
        cross_node_moves=cross_node,
    )


def compute_layer_balancedness(
    physical_to_logical_map: torch.Tensor,
    logical_count: torch.Tensor,
    *,
    num_gpus: int,
    layer_ids: Optional[Sequence[int]] = None,
    active_ranks: Optional[Sequence[bool]] = None,
) -> Dict[int, float]:
    """Compute per-layer GPU load balancedness (``mean(gpu_load) / max(gpu_load)``)."""
    counts = logical_count.detach().to(dtype=torch.float64, device="cpu")
    if counts.ndim == 3:
        counts = counts.sum(dim=0)
    if counts.ndim != 2:
        raise ValueError(
            f"logical_count must be 2D [L, E] or 3D [T, L, E], got {tuple(logical_count.shape)}"
        )

    p2l_rows = physical_to_logical_map.detach().cpu().tolist()
    count_rows = counts.tolist()
    num_layers = len(p2l_rows)
    num_physical = len(p2l_rows[0]) if num_layers else 0
    if num_gpus <= 0 or num_physical % num_gpus != 0:
        raise ValueError(
            f"num_gpus ({num_gpus}) must positively divide num_physical ({num_physical})"
        )
    slots_per_gpu = num_physical // num_gpus
    if active_ranks is not None:
        if len(active_ranks) != num_gpus:
            raise ValueError(
                f"active_ranks length ({len(active_ranks)}) must equal num_gpus ({num_gpus})"
            )
        active_gpu_ids = [g for g, ok in enumerate(active_ranks) if bool(ok)]
    else:
        active_gpu_ids = list(range(num_gpus))
    active_gpu_set = set(active_gpu_ids)
    eval_layers = range(num_layers) if layer_ids is None else layer_ids

    balancedness: Dict[int, float] = {}
    for layer_idx in eval_layers:
        if not active_gpu_ids:
            balancedness[layer_idx] = 1.0
            continue
        row = p2l_rows[layer_idx]
        layer_counts = count_rows[layer_idx]
        replica_cnt: Counter[int] = Counter(
            log_id
            for phys_id, log_id in enumerate(row)
            if (phys_id // slots_per_gpu) in active_gpu_set
        )
        gpu_loads = {g: 0.0 for g in active_gpu_ids}
        for phys_id, log_id in enumerate(row):
            gpu_id = phys_id // slots_per_gpu
            if gpu_id in active_gpu_set and 0 <= log_id < len(layer_counts):
                gpu_loads[gpu_id] += layer_counts[log_id] / replica_cnt[log_id]
        loads_list = list(gpu_loads.values())
        max_load = max(loads_list)
        if max_load <= 0.0:
            balancedness[layer_idx] = 1.0
        else:
            mean_load = sum(loads_list) / len(loads_list)
            balancedness[layer_idx] = mean_load / max_load
    return balancedness


def _inspect_active_layer_coverage(
    row: Sequence[int],
    *,
    num_logical_experts: int,
    slots_per_gpu: int,
    active_gpu_set: set[int],
) -> Tuple[set[int], int]:
    """Return ``(missing_logical_experts, invalid_active_slots)`` on active GPUs.

    Checks every logical expert in ``range(num_logical_experts)`` (including
    zero-load experts that may still be routed in future steps) and counts any
    invalid/unassigned physical slots (``< 0`` or ``>= num_logical_experts``)
    hosted on active GPUs.
    """
    covered: set[int] = set()
    invalid_active_slots = 0
    for phys_id, log_id in enumerate(row):
        if (phys_id // slots_per_gpu) not in active_gpu_set:
            continue
        if 0 <= log_id < num_logical_experts:
            covered.add(log_id)
        else:
            invalid_active_slots += 1
    missing = set(range(num_logical_experts)) - covered
    return missing, invalid_active_slots


def select_layers_for_rebalance(
    old_physical_to_logical_map: torch.Tensor,
    new_physical_to_logical_map: torch.Tensor,
    logical_count: torch.Tensor,
    *,
    candidate_layer_ids: Sequence[int],
    num_gpus: int,
    min_gain: float = 0.0,
    target_balancedness: float = 1.0,
    active_ranks: Optional[Sequence[bool]] = None,
) -> LayerSelectionResult:
    """Filter candidate MoE layers with strict availability-first priority:

    1. **Expert availability & coverage completeness**: never install a new
       layout that drops logical experts currently covered on active GPUs or
       introduces invalid/unassigned slots on active GPUs.
    2. **Fault recovery & slot repair**: when the new layout restores one or
       more missing logical experts (including zero-load experts) or repairs
       invalid slots on recovered online GPUs, ALWAYS select the layer and
       bypass ``target_balancedness`` / ``min_gain`` hysteresis.
    3. **Load balance hysteresis**: skip identical maps, layers already at or
       above ``target_balancedness``, or layers with gain below ``min_gain``.
    """
    if min_gain < 0.0:
        raise ValueError(f"min_gain must be >= 0.0, got {min_gain}")
    if not (0.0 <= target_balancedness <= 1.0):
        raise ValueError(
            f"target_balancedness must be in [0.0, 1.0], got {target_balancedness}"
        )
    if num_gpus <= 0:
        raise ValueError(f"num_gpus must be > 0, got {num_gpus}")
    if active_ranks is not None and len(active_ranks) != num_gpus:
        raise ValueError(
            f"len(active_ranks) ({len(active_ranks)}) must equal num_gpus ({num_gpus})"
        )

    old_bal = compute_layer_balancedness(
        old_physical_to_logical_map,
        logical_count,
        num_gpus=num_gpus,
        layer_ids=candidate_layer_ids,
        active_ranks=active_ranks,
    )
    new_bal = compute_layer_balancedness(
        new_physical_to_logical_map,
        logical_count,
        num_gpus=num_gpus,
        layer_ids=candidate_layer_ids,
        active_ranks=active_ranks,
    )

    old_cpu = old_physical_to_logical_map.detach().cpu()
    new_cpu = new_physical_to_logical_map.detach().cpu()
    old_rows = old_cpu.tolist()
    new_rows = new_cpu.tolist()
    num_physical = len(old_rows[0]) if old_rows else 0
    if num_physical > 0 and num_physical % num_gpus != 0:
        raise ValueError(
            f"num_physical ({num_physical}) must be divisible by num_gpus ({num_gpus})"
        )
    slots_per_gpu = num_physical // num_gpus if num_physical else 1
    num_logical_experts = int(logical_count.shape[-1])
    if active_ranks is not None:
        active_gpu_set = {g for g, ok in enumerate(active_ranks) if bool(ok)}
    else:
        active_gpu_set = set(range(num_gpus))

    selected: List[int] = []
    skipped: List[int] = []
    recovery: List[int] = []
    invalid_new: List[int] = []
    for layer_idx in candidate_layer_ids:
        old_missing, old_invalid = _inspect_active_layer_coverage(
            old_rows[layer_idx],
            num_logical_experts=num_logical_experts,
            slots_per_gpu=slots_per_gpu,
            active_gpu_set=active_gpu_set,
        )
        new_missing, new_invalid = _inspect_active_layer_coverage(
            new_rows[layer_idx],
            num_logical_experts=num_logical_experts,
            slots_per_gpu=slots_per_gpu,
            active_gpu_set=active_gpu_set,
        )

        # Priority 1: never regress expert availability or active slot validity.
        if (new_missing - old_missing) or new_invalid > old_invalid:
            skipped.append(layer_idx)
            invalid_new.append(layer_idx)
            continue

        # Priority 2: fault recovery / coverage restoration / online GPU slot repair
        # MUST NOT be skipped by target_balancedness or min_gain hysteresis.
        if len(new_missing) < len(old_missing) or new_invalid < old_invalid:
            selected.append(layer_idx)
            recovery.append(layer_idx)
            continue

        if torch.equal(old_cpu[layer_idx], new_cpu[layer_idx]):
            skipped.append(layer_idx)
            continue
        cur_b = old_bal[layer_idx]
        nxt_b = new_bal[layer_idx]
        if target_balancedness < 1.0 and cur_b >= target_balancedness:
            skipped.append(layer_idx)
            continue
        if min_gain > 0.0 and (nxt_b - cur_b) < min_gain:
            skipped.append(layer_idx)
            continue
        selected.append(layer_idx)

    return LayerSelectionResult(
        selected_layer_ids=tuple(selected),
        skipped_layer_ids=tuple(skipped),
        old_balancedness=old_bal,
        new_balancedness=new_bal,
        recovery_layer_ids=tuple(recovery),
        invalid_new_layer_ids=tuple(invalid_new),
    )


def update_ewma_logical_count(
    prev_ewma: Optional[torch.Tensor],
    current_logical_count: torch.Tensor,
    decay: float,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Smooth per-window logical expert counts with an exponential moving average.

    Returns ``(next_ewma_state, logical_count_for_eplb)``. When ``decay == 0.0``,
    returns ``(None, current_logical_count)`` untouched.
    """
    if not (0.0 <= decay < 1.0):
        raise ValueError(f"SGLANG_EPLB_EWMA_DECAY must be in [0.0, 1.0), got {decay}")
    if decay == 0.0:
        return None, current_logical_count

    cur = current_logical_count.detach().to(dtype=torch.float32)
    is_3d = cur.ndim == 3
    cur_2d = cur.sum(dim=0) if is_3d else cur
    if prev_ewma is None or prev_ewma.shape != cur_2d.shape:
        next_ewma = cur_2d.clone()
    else:
        next_ewma = (
            decay * prev_ewma.to(device=cur_2d.device, dtype=torch.float32)
            + (1.0 - decay) * cur_2d
        )
    out = next_ewma.unsqueeze(0) if is_3d else next_ewma
    return next_ewma, out
