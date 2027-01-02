# This file is copied from https://github.com/deepseek-ai/EPLB/blob/main/eplb.py since that one is not a pypi package
from typing import Optional, Tuple

import numpy as np
import torch


def balanced_packing(
    weight: torch.Tensor, num_packs: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pack n weighted objects to m packs, such that each bin contains exactly n/m objects and the weights of all packs
    are as balanced as possible.

    Parameters:
        weight: [X, n], the weight of each item
        num_packs: number of packs

    Returns:
        pack_index: [X, n], the pack index of each item
        rank_in_pack: [X, n], the rank of the item in the pack
    """
    num_layers, num_groups = weight.shape
    assert num_groups % num_packs == 0
    groups_per_pack = num_groups // num_packs

    if groups_per_pack == 1:
        pack_index = torch.arange(
            weight.size(-1), dtype=torch.int64, device=weight.device
        ).expand(weight.shape)
        rank_in_pack = torch.zeros_like(weight, dtype=torch.int64)
        return pack_index, rank_in_pack

    order = weight.float().sort(-1, descending=True).indices.cpu().numpy()
    pack_index, rank_in_pack = _greedy_packing(
        order, weight.detach().cpu().double().numpy(), num_packs, groups_per_pack
    )
    return torch.from_numpy(pack_index), torch.from_numpy(rank_in_pack)


def _greedy_packing(
    order: np.ndarray, weight: np.ndarray, num_packs: int, groups_per_pack: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy packing for all layers at once.

    Per layer, items are taken in ``order`` (heaviest first) and each goes to
    the lightest pack that still has room, lowest pack index on ties. Pack
    weights accumulate in float64 in the same order as the per-layer Python
    loop this replaces, so the result is identical; stepping all layers
    together keeps the Python loop at ``num_groups`` iterations instead of
    ``num_layers * num_groups * num_packs``.

    Parameters:
        order: [X, n], item ids of each layer sorted by descending weight
        weight: [X, n], float64 weight of each item
    """
    num_layers, num_groups = order.shape
    layers = np.arange(num_layers)
    pack_weights = np.zeros((num_layers, num_packs), dtype=np.float64)
    pack_items = np.zeros((num_layers, num_packs), dtype=np.int64)
    pack_index = np.full((num_layers, num_groups), -1, dtype=np.int64)
    rank_in_pack = np.full((num_layers, num_groups), -1, dtype=np.int64)
    for k in range(num_groups):
        group = order[:, k]
        has_room = pack_items < groups_per_pack
        # argmin returns the first minimum, matching min() over ascending ids.
        pack = np.where(has_room, pack_weights, np.inf).argmin(axis=1)
        assert has_room[layers, pack].all()
        pack_index[layers, group] = pack
        rank_in_pack[layers, group] = pack_items[layers, pack]
        pack_weights[layers, pack] += weight[layers, group]
        pack_items[layers, pack] += 1
    return pack_index, rank_in_pack


def replicate_experts(
    weight: torch.Tensor, num_phy: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Replicate `num_log` experts to `num_phy` replicas, such that the maximum load of all replicas is minimized.

    Parameters:
        weight: [X, num_log]
        num_phy: total number of experts after replication

    Returns:
        phy2log: [X, num_phy], logical expert id of each physical expert
        rank: [X, num_phy], the replica rank
        logcnt: [X, num_log], number of replicas for each logical expert
    """
    n, num_log = weight.shape
    num_redundant = num_phy - num_log
    assert num_redundant >= 0
    device = weight.device
    phy2log = torch.arange(num_phy, dtype=torch.int64, device=device).repeat(n, 1)
    rank = torch.zeros(n, num_phy, dtype=torch.int64, device=device)
    logcnt = torch.ones(n, num_log, dtype=torch.int64, device=device)
    arangen = torch.arange(n, dtype=torch.int64, device=device)
    for i in range(num_log, num_phy):
        redundant_indices = (weight / logcnt).max(dim=-1).indices
        phy2log[:, i] = redundant_indices
        rank[:, i] = logcnt[arangen, redundant_indices]
        logcnt[arangen, redundant_indices] += 1
    return phy2log, rank, logcnt


def rebalance_experts_hierarchical(
    weight: torch.Tensor,
    num_physical_experts: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
):
    """
    Parameters:
        weight: [num_moe_layers, num_logical_experts]
        num_physical_experts: number of physical experts after replication
        num_groups: number of expert groups
        num_nodes: number of server nodes, where the intra-node network (e.g, NVLink) is faster
        num_gpus: number of GPUs, must be a multiple of `num_nodes`

    Returns:
        physical_to_logical_map: [num_moe_layers, num_physical_experts]
        logical_to_physical_map: [num_moe_layers, num_logical_experts, X]
        logical_count: [num_moe_layers, num_logical_experts]
    """
    num_layers, num_logical_experts = weight.shape
    assert num_logical_experts % num_groups == 0
    group_size = num_logical_experts // num_groups
    assert num_groups % num_nodes == 0
    groups_per_node = num_groups // num_nodes
    assert num_gpus % num_nodes == 0
    assert num_physical_experts % num_gpus == 0
    phy_experts_per_gpu = num_physical_experts // num_gpus

    def inverse(perm: torch.Tensor) -> torch.Tensor:
        inv = torch.empty_like(perm)
        inv.scatter_(
            1,
            perm,
            torch.arange(perm.size(1), dtype=torch.int64, device=perm.device).expand(
                perm.shape
            ),
        )
        return inv

    # Step 1: pack groups to nodes
    tokens_per_group = weight.unflatten(-1, (num_groups, group_size)).sum(-1)
    group_pack_index, group_rank_in_pack = balanced_packing(tokens_per_group, num_nodes)
    log2mlog = (
        (
            (group_pack_index * groups_per_node + group_rank_in_pack) * group_size
        ).unsqueeze(-1)
        + torch.arange(group_size, dtype=torch.int64, device=group_pack_index.device)
    ).flatten(-2)
    mlog2log = inverse(log2mlog)

    # Step 2: construct redundant experts within nodes
    # [num_layers * num_nodes, num_logical_experts // num_nodes]
    tokens_per_mlog = weight.gather(-1, mlog2log).view(
        -1, num_logical_experts // num_nodes
    )
    phy2mlog, phyrank, mlogcnt = replicate_experts(
        tokens_per_mlog, num_physical_experts // num_nodes
    )

    # Step 3: pack physical_experts to GPUs
    # [num_layers * num_nodes, num_physical_experts // num_nodes]
    tokens_per_phy = (tokens_per_mlog / mlogcnt).gather(-1, phy2mlog)
    pack_index, rank_in_pack = balanced_packing(tokens_per_phy, num_gpus // num_nodes)
    phy2pphy = pack_index * phy_experts_per_gpu + rank_in_pack
    pphy2phy = inverse(phy2pphy)

    pphy2mlog = phy2mlog.gather(
        -1, pphy2phy
    )  # [num_layers * num_nodes, num_log_per_nodes]
    pphy2mlog = (
        pphy2mlog.view(num_layers, num_nodes, -1)
        + torch.arange(
            0,
            num_logical_experts,
            num_logical_experts // num_nodes,
            device=group_pack_index.device,
        ).view(1, -1, 1)
    ).flatten(-2)
    pphy2log = mlog2log.gather(-1, pphy2mlog)
    pphyrank = phyrank.gather(-1, pphy2phy).view(num_layers, -1)
    logcnt = mlogcnt.view(num_layers, -1).gather(-1, log2mlog)
    return pphy2log, pphyrank, logcnt


def _match_remaining_nodes(
    source: np.ndarray,
    target: np.ndarray,
    load: np.ndarray,
    per_node: int,
    num_nodes: int,
) -> None:
    """Maximize same-node matches within each sorted (layer, load) tie."""
    # With two nodes the sorted match already exhausts one side of each
    # node. With more, a middle node can have unmatched slots on both sides.
    remote = np.flatnonzero(source // per_node != target // per_node)
    if remote.size < 2:
        return
    weights = load[remote]
    # Slot numbers already separate layers. Reserve a fresh range of node
    # IDs for each new load so both arrays remain sorted across ties.
    offset = np.zeros_like(remote)
    offset[1:] = np.cumsum(weights[1:] != weights[:-1]) * num_nodes
    src = source[remote]
    owners = offset + src // per_node
    nodes = offset + target[remote] // per_node

    # Match the nth target of a node to its nth source. This removes as
    # many sources as targets per tie, so the leftovers still line up.
    ordinal = np.arange(len(nodes)) - np.searchsorted(nodes, nodes)
    pairs = np.searchsorted(owners, nodes) + ordinal
    matched = pairs < np.searchsorted(owners, nodes, side="right")
    unused = np.ones_like(matched)
    unused[pairs[matched]] = False
    pairs[~matched] = np.flatnonzero(unused)
    source[remote] = src[pairs]


def _swap_remote_experts(
    layout: np.ndarray,
    source_node: np.ndarray,
    weight: np.ndarray,
    capacity: int,
    per_node: int,
    headroom: list[float],
) -> None:
    """Exchange singles or same-rank pairs between nodes within the load cap."""
    # A diagonal entry is a single. A pair must be coming from the same node.
    i, j = np.triu_indices(capacity)
    incoming = source_node.reshape(-1, capacity)
    origin = incoming[:, i]
    ranks, pairs = np.nonzero((origin >= 0) & (origin == incoming[:, j]))
    if not ranks.size:
        return
    a = ranks * capacity + i[pairs]
    b = ranks * capacity + j[pairs]
    loads = weight.ravel()[layout].astype(np.float64)
    single = a == b
    total = loads[a] + np.where(single, 0.0, loads[b])

    # Node IDs span layers. Group by unordered node pair and group size,
    # then compare neighboring loads only for opposite transfer directions.
    src, dst = source_node[a], a // per_node
    order = np.lexsort((total, single, np.maximum(src, dst), np.minimum(src, dst)))
    left, right = order[:-1], order[1:]
    match = (
        (single[left] == single[right])
        & (src[left] == dst[right])
        & (src[right] == dst[left])
    )
    left, right = left[match], right[match]
    difference = total[right] - total[left]
    priority = np.argsort(difference, kind="stable")
    left, right = left[priority], right[priority]
    used = bytearray(layout.size)
    for x, y, u, v, diff in zip(
        a[left].tolist(),
        b[left].tolist(),
        a[right].tolist(),
        b[right].tolist(),
        difference[priority].tolist(),
        strict=True,
    ):
        if used[x] or used[y] or used[u] or used[v]:
            continue
        first, second = x // capacity, u // capacity
        if diff > headroom[first]:
            continue
        headroom[first] -= diff
        headroom[second] += diff
        used[x] = used[y] = used[u] = used[v] = 1
        layout[x], layout[u] = layout[u], layout[x]
        if x != y:
            layout[y], layout[v] = layout[v], layout[y]


def _reduce_migrations(
    previous: np.ndarray,
    proposed: np.ndarray,
    weight: np.ndarray,
    num_gpus: int,
    num_nodes: int,
) -> np.ndarray:
    """Keep singleton experts local without increasing any layer's peak load."""
    layers, width = proposed.shape
    capacity = width // num_gpus
    # Give each layer disjoint expert and rank ranges, so no swap can cross
    # layers. Each incoming expert examines only its old rank's slots.
    offset = np.arange(layers)[:, None] * weight.shape[1]
    old = (previous + offset).ravel()
    plan = (proposed + offset).ravel()
    slots = np.arange(plan.size)
    rank = slots // capacity
    copies = np.bincount(plan, minlength=weight.size)
    # Only the new layout must have one copy. Choose one previous owner
    # per such expert: prefer the same slot, then the same rank, then the
    # highest old slot. Replicated entries in proposed_rank are ignored.
    proposed_rank = np.zeros(weight.size, dtype=np.int64)
    proposed_rank[plan] = rank
    old_slot = np.full(weight.size, -1, dtype=np.int64)
    priority = slots + (proposed_rank[old] == rank) * slots.size
    priority[old == plan] += slots.size
    np.maximum.at(old_slot, old, priority)
    unique = (copies == 1) & (old_slot >= 0)
    old_slot %= slots.size
    owner = old_slot[plan] // capacity
    incoming = unique[plan] & (owner != rank)
    slot_load = weight.ravel()[plan] / copies[plan]
    load = slot_load.reshape(layers, num_gpus, capacity).sum(axis=2)
    room = (load.max(axis=1, keepdims=True) - load).ravel()

    # Consider only slots that initially need transfers. Each accepted
    # exchange settles at least one expert on its chosen previous owner.
    x = slots[incoming]
    y = owner[x, None] * capacity + np.arange(capacity)
    delta = slot_load[x, None] - slot_load[y]
    pairs, columns = np.nonzero(
        incoming[y] & (delta <= room[owner[x], None]) & (-delta <= room[rank[x], None])
    )
    left, right = x[pairs], y[pairs, columns]
    # A reciprocal pair is found from both ends. Consider it only once.
    reciprocal = owner[right] == rank[left]
    keep = ~reciprocal | (left < right)
    left, right = left[keep], right[keep]
    change = slot_load[left] - slot_load[right]
    # Prefer reciprocal swaps, then smaller load changes, then slot order.
    order = np.lexsort((np.abs(change), ~reciprocal[keep]))

    # Index experts by their original plan slot. A displaced expert can still
    # return home later in a cycle, so only lock slots that are already local.
    at_slot = slots.tolist()
    position = at_slot.copy()
    owners = owner.tolist()
    loads = slot_load.tolist()
    headroom = room.tolist()
    settled = bytearray(plan.size)
    for expert, target in zip(left[order].tolist(), right[order].tolist(), strict=True):
        current = position[expert]
        if settled[current] or settled[target]:
            continue
        # The target may now hold a different expert than the one scored above.
        displaced = at_slot[target]
        diff = loads[expert] - loads[displaced]
        a, b = target // capacity, current // capacity
        if diff > headroom[a] or -diff > headroom[b]:
            continue
        headroom[a] -= diff
        headroom[b] += diff
        at_slot[current], at_slot[target] = displaced, expert
        position[expert], position[displaced] = target, current
        settled[target] = 1
        if owners[displaced] == b:
            settled[current] = 1

    result = plan[at_slot]
    movable = unique[result]
    if num_nodes > 1 and num_gpus % num_nodes == 0:
        per_node = width // num_nodes
        cross = movable & (old_slot[result] // per_node != slots // per_node)
        if width > weight.shape[1]:
            # The chosen owner may be remote even when another old copy is
            # on this node. A rank swap can also change the destination.
            destination = np.zeros_like(old_slot)
            destination[result] = slots
            resident = np.zeros(weight.size, dtype=bool)
            local = destination[old] // per_node == slots // per_node
            resident[old[local]] = True
            cross &= ~resident[result]

            # A remote import can displace one of several old copies. If
            # the survivor is local on the source node, exchanging equal
            # loads can keep both local. Use each survivor just once.
            dst = slots[cross & unique[old]]
            other = destination[old[dst]]
            pair = (
                ~cross[other]
                & (old_slot[result[dst]] // per_node == other // per_node)
                & (weight.ravel()[result[dst]] == weight.ravel()[old[dst]])
            )
            src, first = np.unique(other[pair], return_index=True)
            dst = dst[pair][first]
            result[dst], result[src] = result[src], result[dst]
            cross[dst] = False
        dst = slots[cross]
        ids = result[dst]
        keys = (weight.ravel()[ids], dst // width)
        # Within each (layer, load) tie, pair destinations in rank order
        # with experts in old rank order. No rank changes its load.
        dst = dst[np.lexsort(keys)]
        src = old_slot[ids[np.lexsort((old_slot[ids], *keys))]]
        if num_nodes > 2:
            _match_remaining_nodes(
                src, dst, weight.ravel()[old[src]], per_node, num_nodes
            )
        result[dst] = old[src]
        if capacity > 1:
            source_node = np.full_like(slots, -1)
            remote = src // per_node != dst // per_node
            source_node[dst[remote]] = src[remote] // per_node
            _swap_remote_experts(
                layout=result,
                source_node=source_node,
                weight=weight,
                capacity=capacity,
                per_node=per_node,
                headroom=headroom,
            )

    # Reuse the chosen old slot if the new occupant is also movable.
    # Each restored slot removes one source and one destination on that rank.
    original = old_slot[result]
    local = movable & movable[original] & (original // capacity == rank)
    free = movable.copy()
    free[original[local]] = False
    result[free] = result[movable & ~local]
    result[original[local]] = old[original[local]]
    return result.reshape(layers, width) - offset


def rebalance_experts(
    weight: torch.Tensor,
    num_replicas: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
    enable_hierarchical: bool,
    previous_layout: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Entry point for expert-parallelism load balancer.

    Parameters:
        weight: [layers, num_logical_experts], the load statistics for all logical experts
        num_replicas: number of physical experts, must be a multiple of `num_gpus`
        num_groups: number of expert groups
        num_nodes: number of server nodes, where the intra-node network (e.g, NVLink) is faster
        num_gpus: number of GPUs, must be a multiple of `num_nodes`
        previous_layout: installed [layers, physical experts] map for flat locality packing

    Returns:
        physical_to_logical_map: [layers, num_replicas], the expert index of each replica
        logical_to_physical_map: [layers, num_logical_experts, X], the replica indices for each expert
        expert_count: [layers, num_logical_experts], number of physical replicas for each logical expert
    """

    num_layers, num_logical_experts = weight.shape
    weight = weight.float().cpu()
    if enable_hierarchical:
        # use hierarchical load-balance policy
        phy2log, phyrank, logcnt = rebalance_experts_hierarchical(
            weight, num_replicas, num_groups, num_nodes, num_gpus
        )
    else:
        # use global load-balance policy
        phy2log, phyrank, logcnt = rebalance_experts_hierarchical(
            weight, num_replicas, 1, 1, num_gpus
        )
    if previous_layout is not None:
        # Swapped slots are singletons, so phyrank stays zero and the
        # existing inverse-map scatter below uses the new positions.
        if previous_layout.shape != phy2log.shape:
            raise ValueError(
                "Locality packing requires the same number of layers and slots"
            )
        old = previous_layout.cpu().numpy()
        proposed = phy2log.numpy()
        # Limit temporary pair tables to 64K entries or one layer, whichever is larger.
        pairs_per_layer = num_replicas * (num_replicas // num_gpus)
        batch = max(1, 65536 // pairs_per_layer)
        for start in range(0, num_layers, batch):
            part = slice(start, start + batch)
            proposed[part] = _reduce_migrations(
                old[part], proposed[part], weight[part].numpy(), num_gpus, num_nodes
            )
    maxlogcnt = logcnt.max().item()
    log2phy: torch.Tensor = torch.full(
        (num_layers, num_logical_experts, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=logcnt.device,
    )
    log2phy.view(num_layers, -1).scatter_(
        -1,
        phy2log * maxlogcnt + phyrank,
        torch.arange(num_replicas, dtype=torch.int64, device=log2phy.device).expand(
            num_layers, -1
        ),
    )
    return phy2log, log2phy, logcnt


__all__ = ["rebalance_experts"]
