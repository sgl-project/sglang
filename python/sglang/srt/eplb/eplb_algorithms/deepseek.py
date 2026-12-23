# This file is copied from https://github.com/deepseek-ai/EPLB/blob/main/eplb.py since that one is not a pypi package
import logging
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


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


def _build_log2phy(
    phy2log: torch.Tensor,
    phyrank: torch.Tensor,
    logcnt: torch.Tensor,
) -> torch.Tensor:
    num_layers, num_logical_experts = logcnt.shape
    num_replicas = phy2log.shape[1]
    maxlogcnt = int(logcnt.max().item())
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
    return log2phy


def _inverse_perm(perm: torch.Tensor) -> torch.Tensor:
    inv = torch.empty_like(perm)
    inv.scatter_(
        1,
        perm,
        torch.arange(perm.size(1), dtype=torch.int64, device=perm.device).expand(
            perm.shape
        ),
    )
    return inv


def _pack_tree_replicas_to_gpus(
    *,
    outer_phy2log: np.ndarray,
    weight_np: np.ndarray,
    logcnt_np: np.ndarray,
    sub_fanouts: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recursively pack outer-domain replicas down arbitrary tree levels to GPUs.

    ``outer_phy2log`` has shape ``(num_layers, num_outer, phy_per_outer)``.
    ``sub_fanouts`` gives the branching factor at each remaining hardware level
    below the outermost domain (e.g., ``(nodes_per_tor, gpus_per_node)`` for
    3-level ``ToR -> Node -> GPU``, or ``(cliques_per_tor, nodes_per_clique,
    gpus_per_node)`` for 4-level ``ToR -> NVLink-Domain -> Node -> GPU``).
    """
    num_layers, num_outer, phy_per_outer = outer_phy2log.shape
    cur_phy = torch.from_numpy(
        outer_phy2log.reshape(num_layers * num_outer, phy_per_outer)
    )
    cur_w = torch.from_numpy(
        np.take_along_axis(
            weight_np / logcnt_np,
            outer_phy2log.reshape(num_layers, -1),
            axis=1,
        ).reshape(num_layers * num_outer, phy_per_outer)
    )

    for fanout in sub_fanouts:
        if fanout <= 1:
            continue
        cur_rows, cur_width = cur_phy.shape
        assert cur_width % fanout == 0
        next_width = cur_width // fanout
        pack_idx, rank_in_pack = balanced_packing(cur_w, fanout)
        slot = pack_idx * next_width + rank_in_pack
        inv_slot = _inverse_perm(slot)
        cur_phy = cur_phy.gather(-1, inv_slot).view(cur_rows * fanout, next_width)
        cur_w = cur_w.gather(-1, inv_slot).view(cur_rows * fanout, next_width)

    phy2log = cur_phy.view(num_layers, -1)

    # Assign replica rank 0..logcnt[e]-1 sequentially per layer.
    p2l_np = phy2log.numpy()
    num_logical = weight_np.shape[1]
    phyrank_np = np.empty_like(p2l_np)
    for layer in range(num_layers):
        seen = np.zeros(num_logical, dtype=np.int64)
        row = p2l_np[layer]
        for pos in range(row.shape[0]):
            e = row[pos]
            phyrank_np[layer, pos] = seen[e]
            seen[e] += 1

    logcnt = torch.from_numpy(logcnt_np)
    phyrank = torch.from_numpy(phyrank_np)
    return phy2log, phyrank, logcnt


def _assign_dhondt_replicas_to_outer_domains(
    *,
    w_np: np.ndarray,
    num_replicas: int,
    num_outer: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute load-optimal D'Hondt counts and spread replicas across domains.

    Every expert with ``count >= num_outer`` is guaranteed at least one local
    replica in every outermost domain (e.g., every ToR/SU), eliminating
    cross-domain traffic for the hottest experts while preserving D'Hondt GPU
    load balance.
    """
    num_layers, num_logical = w_np.shape
    phy_per_outer = num_replicas // num_outer
    num_redundant = num_replicas - num_logical

    outer_phy2log = np.empty((num_layers, num_outer, phy_per_outer), dtype=np.int64)
    logcnt_np = np.ones((num_layers, num_logical), dtype=np.int64)

    for layer in range(num_layers):
        wl = w_np[layer]
        cnt = logcnt_np[layer]
        # 1. Exact D'Hondt replica allocation for optimal per-GPU load balance.
        for _ in range(num_redundant):
            e = int(np.argmax(wl / cnt))
            cnt[e] += 1

        # 2. Spread each expert's replicas across distinct domains first
        #    (descending by per-replica weight) to maximize domain locality.
        per_rep_w = wl / cnt
        order = np.argsort(-per_rep_w, kind="stable")
        dom_items = np.zeros(num_outer, dtype=np.int64)
        dom_loads = np.zeros(num_outer, dtype=np.float64)

        for e_idx in order:
            e = int(e_idx)
            c = int(cnt[e])
            rw = float(per_rep_w[e])
            rem = c
            while rem > 0:
                if rem >= num_outer and bool(np.all(dom_items < phy_per_outer)):
                    for d in range(num_outer):
                        outer_phy2log[layer, d, dom_items[d]] = e
                        dom_items[d] += 1
                        dom_loads[d] += rw
                    rem -= num_outer
                else:
                    used = np.zeros(num_outer, dtype=np.bool_)
                    step = min(rem, num_outer)
                    for _ in range(step):
                        has_room = dom_items < phy_per_outer
                        prefer = has_room & (~used)
                        mask = prefer if prefer.any() else has_room
                        d = int(np.where(mask, dom_loads, np.inf).argmin())
                        outer_phy2log[layer, d, dom_items[d]] = e
                        dom_items[d] += 1
                        dom_loads[d] += rw
                        used[d] = True
                    rem -= step

    return outer_phy2log, logcnt_np


def rebalance_experts_tree_hierarchical(
    *,
    weight: torch.Tensor,
    num_replicas: int,
    level_fanouts: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """General K-level tree-hierarchical EPLB (e.g. ToR -> NVLink -> Node -> GPU).

    Uses D'Hondt replication spread across every outermost domain
    (``level_fanouts[0]``) to preserve GPU load balance while keeping hot
    experts local to every domain, then recursively packs down
    ``level_fanouts[1:]`` to individual GPUs.
    """
    fanouts = [int(f) for f in level_fanouts if int(f) > 1]
    num_layers, num_logical = weight.shape
    num_gpus = 1
    for f in fanouts:
        num_gpus *= f
    weight = weight.float().cpu()
    if len(fanouts) < 2 or num_replicas <= num_logical or num_replicas % num_gpus != 0:
        return rebalance_experts(weight, num_replicas, 1, 1, num_gpus, False)

    w_np = weight.detach().cpu().double().numpy()
    outer_phy2log, logcnt_np = _assign_dhondt_replicas_to_outer_domains(
        w_np=w_np,
        num_replicas=num_replicas,
        num_outer=fanouts[0],
    )
    phy2log, phyrank, logcnt = _pack_tree_replicas_to_gpus(
        outer_phy2log=outer_phy2log,
        weight_np=w_np,
        logcnt_np=logcnt_np,
        sub_fanouts=fanouts[1:],
    )
    return phy2log, _build_log2phy(phy2log, phyrank, logcnt), logcnt


def _rebalance_tor_per_tor_replicas(
    weight: torch.Tensor,
    num_replicas: int,
    num_tors: int,
    num_nodes: int,
    num_gpus: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ungrouped 3-level EPLB: domain-aware D'Hondt spread across ToRs -> Nodes -> GPUs."""
    nodes_per_tor = num_nodes // num_tors
    gpus_per_node = num_gpus // num_nodes
    return rebalance_experts_tree_hierarchical(
        weight=weight,
        num_replicas=num_replicas,
        level_fanouts=(num_tors, nodes_per_tor, gpus_per_node),
    )


def _rebalance_tor_non_uniform_replicas(
    *,
    weight: torch.Tensor,
    num_replicas: int,
    nodes_per_tor: Sequence[int],
    num_nodes: int,
    num_gpus: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ungrouped 3-level EPLB for non-uniform ToR sizes (e.g. ``nodes_per_tor=(3, 1)``).

    Computes exact global D'Hondt replica counts, spreads each expert's replicas
    across distinct ToRs (balancing per-node load while respecting each ToR's
    exact slot capacity), and packs each ToR's replicas down ``Nodes -> GPUs``.
    """
    num_layers, num_logical = weight.shape
    num_tors = len(nodes_per_tor)
    phy_per_node = num_replicas // num_nodes
    gpus_per_node = num_gpus // num_nodes
    phy_per_gpu = num_replicas // num_gpus
    num_redundant = num_replicas - num_logical
    domain_caps = [int(n) * phy_per_node for n in nodes_per_tor]
    domain_nodes = np.asarray(nodes_per_tor, dtype=np.float64)

    w_np = weight.detach().cpu().double().numpy()
    logcnt_np = np.ones((num_layers, num_logical), dtype=np.int64)
    per_tor_phy: list[np.ndarray] = [
        np.empty((num_layers, cap), dtype=np.int64) for cap in domain_caps
    ]

    for layer in range(num_layers):
        wl = w_np[layer]
        cnt = logcnt_np[layer]
        for _ in range(num_redundant):
            e = int(np.argmax(wl / cnt))
            cnt[e] += 1

        per_rep_w = wl / cnt
        order = np.argsort(-per_rep_w, kind="stable")
        dom_items = np.zeros(num_tors, dtype=np.int64)
        dom_loads = np.zeros(num_tors, dtype=np.float64)

        for e_idx in order:
            e = int(e_idx)
            rem = int(cnt[e])
            rw = float(per_rep_w[e])
            while rem > 0:
                used = np.zeros(num_tors, dtype=np.bool_)
                step = min(rem, num_tors)
                for _ in range(step):
                    has_room = dom_items < domain_caps
                    prefer = has_room & (~used)
                    mask = prefer if prefer.any() else has_room
                    norm_loads = np.where(mask, dom_loads / domain_nodes, np.inf)
                    d = int(norm_loads.argmin())
                    per_tor_phy[d][layer, dom_items[d]] = e
                    dom_items[d] += 1
                    dom_loads[d] += rw
                    used[d] = True
                rem -= step

    # Pack each ToR's replicas down its nodes and local GPUs.
    tor_chunks: list[torch.Tensor] = []
    for d, n_nodes in enumerate(nodes_per_tor):
        n_d = int(n_nodes)
        cur_phy = torch.from_numpy(per_tor_phy[d])
        cur_w = torch.from_numpy(
            np.take_along_axis(w_np / logcnt_np, per_tor_phy[d], axis=1)
        )
        if n_d > 1:
            pack_idx, rank_in_pack = balanced_packing(cur_w, n_d)
            slot = pack_idx * phy_per_node + rank_in_pack
            inv_slot = _inverse_perm(slot)
            cur_phy = cur_phy.gather(-1, inv_slot).view(num_layers * n_d, phy_per_node)
            cur_w = cur_w.gather(-1, inv_slot).view(num_layers * n_d, phy_per_node)
        if gpus_per_node > 1:
            pack_idx, rank_in_pack = balanced_packing(cur_w, gpus_per_node)
            slot = pack_idx * phy_per_gpu + rank_in_pack
            inv_slot = _inverse_perm(slot)
            cur_phy = cur_phy.gather(-1, inv_slot)
        tor_chunks.append(cur_phy.view(num_layers, domain_caps[d]))

    phy2log = torch.cat(tor_chunks, dim=-1)
    p2l_np = phy2log.numpy()
    phyrank_np = np.empty_like(p2l_np)
    for layer in range(num_layers):
        seen = np.zeros(num_logical, dtype=np.int64)
        row = p2l_np[layer]
        for pos in range(row.shape[0]):
            e = row[pos]
            phyrank_np[layer, pos] = seen[e]
            seen[e] += 1

    logcnt = torch.from_numpy(logcnt_np)
    phyrank = torch.from_numpy(phyrank_np)
    return phy2log, _build_log2phy(phy2log, phyrank, logcnt), logcnt


def rebalance_experts_tor_hierarchical(
    weight: torch.Tensor,
    num_replicas: int,
    num_groups: int,
    num_tors: int,
    num_nodes: int,
    num_gpus: int,
    *,
    hierarchy_fanouts: Optional[Sequence[int]] = None,
    nodes_per_tor: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-level hierarchical EPLB (ToR -> [NVLink-Domain ->] Node -> GPU).

    Supports:
      1. Grouped models (``num_groups > 1``, ``num_groups % num_nodes == 0``):
         packs expert groups to ToRs, then within each ToR to nodes, replicates
         within each node, and packs to local GPUs.
      2. Ungrouped models with redundant experts (``num_replicas > num_logical``):
         replicates the hottest global experts across every outermost domain
         (ToR, NVLink domain, or node via ``hierarchy_fanouts`` /
         ``nodes_per_tor``, including non-uniform ToR sizes and 2-level
         single-ToR multi-node layouts) first, then packs recursively down
         every hardware level to GPUs.

    Logs a warning and falls back to standard ``rebalance_experts`` when no
    multi-level hierarchy applies or ungrouped ``R == 0``.
    """
    num_layers, num_logical = weight.shape
    weight = weight.float().cpu()

    if num_groups <= 1 and num_replicas > num_logical and num_replicas % num_gpus == 0:
        # Non-uniform multi-ToR layout (e.g., nodes_per_tor=(3, 1) or (8, 1, 1)).
        if (
            nodes_per_tor is not None
            and len(nodes_per_tor) > 1
            and all(int(n) > 0 for n in nodes_per_tor)
            and sum(int(n) for n in nodes_per_tor) == num_nodes
            and num_gpus % num_nodes == 0
            and len(set(int(n) for n in nodes_per_tor)) > 1
        ):
            return _rebalance_tor_non_uniform_replicas(
                weight=weight,
                num_replicas=num_replicas,
                nodes_per_tor=nodes_per_tor,
                num_nodes=num_nodes,
                num_gpus=num_gpus,
            )

        # Uniform K-level tree (K >= 2): handles both multi-ToR/MNNVL trees
        # (e.g. (2, 2, 8)) and single-ToR multi-node trees (e.g. (4, 8)).
        if hierarchy_fanouts is not None and len(hierarchy_fanouts) >= 2:
            prod = 1
            for f in hierarchy_fanouts:
                prod *= int(f)
            if prod == num_gpus:
                return rebalance_experts_tree_hierarchical(
                    weight=weight,
                    num_replicas=num_replicas,
                    level_fanouts=hierarchy_fanouts,
                )

        if (
            hierarchy_fanouts is None
            and num_tors == 1
            and num_nodes > 1
            and num_gpus % num_nodes == 0
        ):
            return rebalance_experts_tree_hierarchical(
                weight=weight,
                num_replicas=num_replicas,
                level_fanouts=(num_nodes, num_gpus // num_nodes),
            )

    valid_3level = (
        num_tors > 1
        and num_nodes > num_tors
        and num_nodes % num_tors == 0
        and num_gpus % num_nodes == 0
        and num_replicas % num_gpus == 0
    )
    if not valid_3level:
        can_hier = num_groups > 1 and num_nodes > 1 and num_groups % num_nodes == 0
        logger.warning(
            "deepseek_tor_hierarchical falling back to %s (num_tors=%d, "
            "num_nodes=%d, num_gpus=%d, num_groups=%d, num_logical=%d, "
            "num_replicas=%d, nodes_per_tor=%s, hierarchy_fanouts=%s)",
            "deepseek_hierarchical" if can_hier else "deepseek",
            num_tors,
            num_nodes,
            num_gpus,
            num_groups,
            num_logical,
            num_replicas,
            nodes_per_tor,
            hierarchy_fanouts,
        )
        return rebalance_experts(
            weight, num_replicas, num_groups, num_nodes, num_gpus, can_hier
        )

    # Regime 1: grouped experts packed ToR -> Node -> GPU.
    if (
        num_groups > 1
        and num_logical % num_groups == 0
        and num_groups % num_tors == 0
        and num_groups % num_nodes == 0
    ):
        group_size = num_logical // num_groups
        groups_per_tor = num_groups // num_tors
        nodes_per_tor = num_nodes // num_tors
        groups_per_node = groups_per_tor // nodes_per_tor
        phy_per_node = num_replicas // num_nodes
        gpus_per_node = num_gpus // num_nodes
        phy_per_gpu = num_replicas // num_gpus

        # Level 1: pack expert groups across ToRs.
        tokens_per_group = weight.unflatten(-1, (num_groups, group_size)).sum(-1)
        tor_pack, tor_rank = balanced_packing(tokens_per_group, num_tors)
        grp2tgrp = tor_pack * groups_per_tor + tor_rank
        tgrp2grp = _inverse_perm(grp2tgrp)

        # Level 2: pack each ToR's groups across its nodes.
        tokens_per_tgrp = tokens_per_group.gather(-1, tgrp2grp).view(
            num_layers * num_tors, groups_per_tor
        )
        node_pack, node_rank = balanced_packing(tokens_per_tgrp, nodes_per_tor)
        tgrp2ngrp = node_pack * groups_per_node + node_rank
        ngrp2tgrp = _inverse_perm(tgrp2ngrp).view(num_layers, num_tors, groups_per_tor)
        ngrp2tgrp = (
            ngrp2tgrp
            + torch.arange(0, num_groups, groups_per_tor, dtype=torch.int64).view(
                1, num_tors, 1
            )
        ).flatten(-2)
        ngrp2grp = tgrp2grp.gather(-1, ngrp2tgrp)

        mlog2log = (
            (ngrp2grp * group_size).unsqueeze(-1)
            + torch.arange(group_size, dtype=torch.int64)
        ).flatten(-2)
        log2mlog = _inverse_perm(mlog2log)

        # Level 3: replicate within nodes and pack physical experts to local GPUs.
        tokens_per_mlog = weight.gather(-1, mlog2log).view(-1, num_logical // num_nodes)
        phy2mlog, phyrank, mlogcnt = replicate_experts(tokens_per_mlog, phy_per_node)
        tokens_per_phy = (tokens_per_mlog / mlogcnt).gather(-1, phy2mlog)
        gpu_pack, gpu_rank = balanced_packing(tokens_per_phy, gpus_per_node)
        phy2pphy = gpu_pack * phy_per_gpu + gpu_rank
        pphy2phy = _inverse_perm(phy2pphy)

        pphy2mlog = phy2mlog.gather(-1, pphy2phy)
        pphy2mlog = (
            pphy2mlog.view(num_layers, num_nodes, -1)
            + torch.arange(
                0, num_logical, num_logical // num_nodes, dtype=torch.int64
            ).view(1, -1, 1)
        ).flatten(-2)
        pphy2log = mlog2log.gather(-1, pphy2mlog)
        pphyrank = phyrank.gather(-1, pphy2phy).view(num_layers, -1)
        logcnt = mlogcnt.view(num_layers, -1).gather(-1, log2mlog)
        return pphy2log, _build_log2phy(pphy2log, pphyrank, logcnt), logcnt

    # Regime 2: ungrouped model with redundant experts -> per-ToR hot replicas.
    if num_replicas > num_logical:
        return _rebalance_tor_per_tor_replicas(
            weight=weight,
            num_replicas=num_replicas,
            num_tors=num_tors,
            num_nodes=num_nodes,
            num_gpus=num_gpus,
        )

    # Ungrouped R == 0 has no replication slack; fall back to global packing.
    logger.warning(
        "deepseek_tor_hierarchical falling back to flat deepseek for ungrouped "
        "R == 0 (num_replicas=%d == num_logical=%d, num_tors=%d, num_nodes=%d)",
        num_replicas,
        num_logical,
        num_tors,
        num_nodes,
    )
    return rebalance_experts(
        weight, num_replicas, num_groups, num_nodes, num_gpus, False
    )


def rebalance_experts(
    weight: torch.Tensor,
    num_replicas: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
    enable_hierarchical: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Entry point for expert-parallelism load balancer.

    Parameters:
        weight: [layers, num_logical_experts], the load statistics for all logical experts
        num_replicas: number of physical experts, must be a multiple of `num_gpus`
        num_groups: number of expert groups
        num_nodes: number of server nodes, where the intra-node network (e.g, NVLink) is faster
        num_gpus: number of GPUs, must be a multiple of `num_nodes`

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
    return phy2log, _build_log2phy(phy2log, phyrank, logcnt), logcnt


__all__ = [
    "rebalance_experts",
    "rebalance_experts_tor_hierarchical",
    "rebalance_experts_tree_hierarchical",
]
