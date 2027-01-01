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
    # Only experts held before or needed after can touch this rank. Keep all
    # their owners and remote requests so both peers partition identically.
    local = slice(rank * capacity, (rank + 1) * capacity)
    relevant = set(old[local])
    relevant.update(new[local])
    owners = defaultdict(dict)
    for idx, expert in enumerate(old):
        if expert in relevant:
            owners[expert].setdefault(idx // capacity, idx % capacity)
    needs = defaultdict(lambda: defaultdict(list))
    for idx, expert in enumerate(new):
        if old[idx] == expert or expert not in relevant:
            continue
        target = idx // capacity
        # A copy local to another rank never participates in source selection.
        if target == rank or target not in owners[expert]:
            needs[expert][target].append(idx % capacity)

    sends = defaultdict(list)
    receives = defaultdict(list)
    # Prefer local replicas, then other ranks on the destination node.
    # A remote expert is sent once per destination rank even when several
    # slots on that rank need it. Both ends walk logical IDs in order.
    for expert in sorted(needs):
        dest = needs[expert]
        if len(owners[expert]) == 1:
            src = next(iter(owners[expert]))
            if src == rank:
                for peer in dest:
                    sends[peer].append(owners[expert][src])
            if rank in dest:
                receives[src].append(dest[rank])
            continue

        by_node, requests = defaultdict(list), defaultdict(list)
        for r in owners[expert]:
            by_node[r // ppn].append(r)
        for r in dest:
            if r in owners[expert]:
                sends[r].append(owners[expert][r])
                receives[r].append(dest[r])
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
                if src == rank:
                    sends[dst].append(owners[expert][rank])
                if dst == rank:
                    receives[src].append(dest[rank])

    send_counts, recv_counts, src, incoming, dst = [], [], [], [], []
    start = 0
    for p in range(world):
        send_slots = sends.get(p, ())
        recv_slots = receives.get(p, ())
        send_counts.append(len(send_slots))
        recv_counts.append(len(recv_slots))
        src.extend(send_slots)
        for slots in recv_slots:
            for slot in slots:
                incoming.append(start)
                dst.append(slot)
            start += 1
    return FlashRebalancePlan(send_counts, recv_counts, src, incoming, dst)
