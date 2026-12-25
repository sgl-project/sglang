"""FlashRebalance transfer planner: replica owner selection and deduplicated receives."""

from collections import defaultdict
from dataclasses import dataclass

__all__ = ["FlashRebalancePlan", "build_rebalance_plan"]


@dataclass
class FlashRebalancePlan:
    send_counts: list
    recv_counts: list
    src: list
    incoming: list
    dst: list


def _partition(sources, destinations):
    """Split destinations in rank order like the upstream _ChunkUtils."""
    if not destinations:
        return
    small, extra = divmod(len(destinations), len(sources))
    i = 0
    for j, rank in enumerate(sources):
        for _ in range(small + (j < extra)):
            yield rank, destinations[i]
            i += 1


def build_rebalance_plan(old, new, rank, capacity, ppn):
    """Choose a single source per logical expert per new rank. Also stage local moves."""
    world = len(old) // capacity
    owners = defaultdict(dict)
    for idx, expert in enumerate(old):
        owners[expert].setdefault(idx // capacity, idx % capacity)
    needs = defaultdict(lambda: defaultdict(list))
    for idx, expert in enumerate(new):
        if old[idx] != expert:
            needs[expert][idx // capacity].append(idx % capacity)

    edges = defaultdict(list)
    # Prefer local replicas, then other ranks on the destination node.
    # A remote expert is sent once per destination rank even when several
    # slots on that rank need it. Both ends walk logical IDs in order.
    for expert in sorted(needs):
        dest = needs[expert]
        by_node, requests = defaultdict(list), defaultdict(list)
        for r in owners[expert]:
            by_node[r // ppn].append(r)
        for r in dest:
            if r in owners[expert]:
                edges[r, r].append((expert, owners[expert][r], dest[r]))
            elif r // ppn in by_node:
                requests[r // ppn].append(r)
            else:
                requests[-1].append(r)
        # TODO(yz-wqf): Make cross-node source selection topology-aware for
        # hierarchical fabrics (e.g., RoCEv2 / InfiniBand ToR switches and
        # scalable units (SU)) to prefer closer replicas and reduce network hops.
        for node, to in requests.items():
            sources = list(owners[expert]) if node == -1 else by_node[node]
            for src, dst in _partition(sources, to):
                edges[src, dst].append((expert, owners[expert][src], dest[dst]))

    send_counts, recv_counts, src, incoming, dst = [], [], [], [], []
    start = 0
    for p in range(world):
        sends, receives = edges[rank, p], edges[p, rank]
        send_counts.append(len(sends))
        recv_counts.append(len(receives))
        for _, slot, _ in sends:
            src.append(slot)
        for _, _, slots in receives:
            for slot in slots:
                incoming.append(start)
                dst.append(slot)
            start += 1
    return FlashRebalancePlan(send_counts, recv_counts, src, incoming, dst)
