# SPDX-License-Identifier: Apache-2.0
"""Choose local GPU ordinals without changing the logical parallel groups."""

from itertools import combinations, pairwise, permutations
from typing import TYPE_CHECKING

from sglang.multimodal_gen.runtime.distributed.cuda_topology import query_gpu_topology
from sglang.multimodal_gen.runtime.distributed.utils import RankGenerator
from sglang.multimodal_gen.runtime.utils.logging_utils import logger

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.server_args import ServerArgs


# Ordinal tiers only. A smaller tier has higher priority.
_PCIE_TIER = {"PIX": 2, "PXB": 2, "PHB": 3, "NODE": 4, "SYS": 5}


def _link_priority(path: int | str, peer_access: bool) -> tuple[int, int]:
    if not peer_access:
        return 6, 0
    if isinstance(path, int):
        return 1, -path
    return _PCIE_TIER[path], 0


def _rank_pairs(args: "ServerArgs") -> dict[str, list[tuple[int, int]]]:
    """Follow the same axis order and rank strides as initialize_model_parallel."""
    ranks = RankGenerator(
        args.tp_size,
        args.sp_degree,
        args.pp_size,
        args.cfg_parallel_degree or 1,
        args.dp_size,
    )
    pairs = {}
    ulysses = []
    for axis in ranks.order.split("-"):
        if axis == "dp" or ranks.name_to_size[axis] == 1:
            continue  # Independent replicas exchange no activations.
        edges = []
        for group in ranks.get_ranks(axis):
            if axis == "pp":
                edges.extend(pairwise(group))
            elif axis == "sp" and args.ring_degree > 1:
                # Ulysses exchanges within rows, Ring along strided columns.
                u = args.ulysses_degree
                for start in range(0, len(group), u):
                    ulysses.extend(combinations(group[start : start + u], 2))
                for lane in range(u):
                    ring = group[lane::u]
                    edges.extend(pairwise(ring))
                    if len(ring) > 2:
                        edges.append((ring[0], ring[-1]))
            else:
                edges.extend(combinations(group, 2))
        pairs[axis] = edges
    if ulysses:
        pairs["sp"].extend(ulysses)
        pairs["ulysses"] = ulysses
    return pairs


def plan_gpu_placement(server_args: "ServerArgs") -> tuple[int, ...]:
    """Prefer locality on TP, then SP, PP and CFG, in that order."""
    n = server_args.num_gpus
    original = tuple(range(n))
    if n == 1 or server_args.dp_size == n:
        return original

    paths, peers = query_gpu_topology(original)
    links = {}
    for i, j in combinations(original, 2):
        links[i, j] = links[j, i] = _link_priority(paths[i][j], peers[i][j])

    if len(set(links.values())) == 1:
        logger.info("Keeping GPU order %s: uniform link priority", original)
        return original

    # Only non-uniform topologies require an exhaustive search over n! orders.
    if n > 8:
        raise ValueError(
            "--enable-topology-aware-placement supports at most 8 GPUs "
            f"when link priorities differ, got {n}"
        )

    pairs = _rank_pairs(server_args)
    ulysses = pairs.pop("ulysses", ())

    def priority(order):
        # Compare each axis worst link first. Only break ties by NVLink
        # width after comparing the path tiers of *all* axes.
        tiers, widths = [], []
        for edges in pairs.values():
            group = sorted((links[order[i], order[j]] for i, j in edges), reverse=True)
            for tier, width in group:
                tiers.append(tier)
                widths.append(width)
        # Ring can overlap KV transfers with attention, so favor Ulysses on ties.
        if ulysses:
            return (
                tiers,
                widths,
                sorted((links[order[i], order[j]] for i, j in ulysses), reverse=True),
            )
        return tiers, widths

    # permutations yields the original order first, so min preserves it on ties.
    best = min(permutations(original), key=priority)
    logger.info(
        "Topology-aware placement (rank -> CUDA ordinal): %s -> %s", original, best
    )
    return best
