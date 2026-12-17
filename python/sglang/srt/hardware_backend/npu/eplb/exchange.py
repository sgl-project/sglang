"""Single-node HCCL AllToAllV using the unused tail of expert staging."""

from __future__ import annotations

from itertools import chain, zip_longest
from typing import NamedTuple

import torch
import torch.distributed as dist

from sglang.srt.eplb.expert_location_updater import _ChunkUtils


class _Round(NamedTuple):
    send_splits: list[int]
    recv_splits: list[int]
    send_rows: slice
    recv_rows: slice


def _plan_exchange(old, new, comm_ranks, rank, world_size, capacity):
    """Derive the same rounds on every rank, retaining only local row indices."""
    outgoing = [[] for _ in range(world_size)]
    for expert, (owners, peers) in sorted(comm_ranks.items()):
        # Same replica assignment as the single-node P2P updater.
        chunks = _ChunkUtils(chunk_values=owners, element_values=peers)
        for dst in peers:
            src = chunks.chunk_value_from_element_value(dst)
            outgoing[src].append((src, dst, expert))

    # Interleave senders so one busy source cannot fill a peer's staging
    # before that peer has had a chance to use its own send space.
    pending = [move for move in chain.from_iterable(zip_longest(*outgoing)) if move]
    free = [capacity] * world_size
    resident = {expert: slot for slot, expert in enumerate(old)}
    staged = {}
    indices = []
    rounds = []
    while pending:
        sends = [[] for _ in range(world_size)]
        receives = [[] for _ in range(world_size)]
        sent = [0] * world_size
        deferred = []
        for src, dst, expert in pending:
            # Receives permanently extend the prefix. Multiple sends need
            # disjoint tail rows only for this round. A single send reads
            # live weights directly, so even a full rank can make progress.
            if sent[src] >= max(1, free[src]) or sent[dst] > max(1, free[dst] - 1):
                deferred.append((src, dst, expert))
                continue
            free[dst] -= 1
            sent[src] += 1
            if src == rank:
                sends[dst].append(resident[expert])
            if dst == rank:
                receives[src].append(expert)
        pending = deferred
        send_start, recv_start = len(indices), len(staged)
        indices.extend(chain.from_iterable(sends))
        for expert in chain.from_iterable(receives):
            staged[expert] = len(staged)
        rounds.append(
            _Round(
                list(map(len, sends)),
                list(map(len, receives)),
                slice(send_start, len(indices)),
                slice(recv_start, len(staged)),
            )
        )

    # Defer resident copies until no round needs the tail for sends.
    local_start = len(indices)
    rows = []
    for slot, (before, after) in enumerate(zip(old, new, strict=True)):
        if before == after:
            continue
        if after not in staged:
            staged[after] = len(staged)
            indices.append(resident[after])
        rows.append((staged[after], slot))
    # A compact prefix with unique sources enables one scatter per field.
    return rounds, indices, local_start, sorted(rows)


def warm_up_all_to_all(send, recv, world_size, group):
    """Warm the collective and both byte-row kernels before serving requests."""
    splits = [send.numel() // world_size] * world_size
    dist.all_to_all_single(recv[0], send, splits, splits, group=group)

    # Reuse disjoint warmup storage. The first gather and scatter otherwise
    # initialize on the migration worker and forward thread during decode.
    source = send.view(2, -1)
    target = recv[0].view_as(source)
    picks = torch.tensor([1, 0], dtype=torch.int32, device=send.device)
    torch.index_select(source, 0, picks, out=target)
    if send.device.type == "npu":
        import torch_npu

        if hasattr(torch_npu, "npu_scatter_nd_update_"):
            torch_npu.npu_scatter_nd_update_(source, picks[:, None], target)


def stage_all_to_all(weights, buffers, old, new, comm_ranks, rank, world_size, group):
    rounds, indices, local_start, rows = _plan_exchange(
        old, new, comm_ranks, rank, world_size, buffers[0].size(0)
    )
    picks = torch.tensor(indices, dtype=torch.int32, device="cpu", pin_memory=True).to(
        weights[0].device, non_blocking=True
    )
    for step in rounds:
        start, end = step.send_rows.start, step.send_rows.stop
        count = end - start
        tail = step.recv_rows.stop
        for weight, buffer in zip(weights, buffers, strict=True):
            if count == 1:
                slot = indices[start]
                send = weight[slot : slot + 1]
            else:
                send = buffer[tail : tail + count]
                if count:
                    torch.index_select(weight, 0, picks[step.send_rows], out=send)
            # Idle ranks participate with zero splits. The default synchronous
            # call orders tail reuse on this stream after HCCL reads it.
            dist.all_to_all_single(
                buffer[step.recv_rows],
                send,
                step.recv_splits,
                step.send_splits,
                group=group,
            )
    if len(indices) > local_start:
        offset = rounds[-1].recv_rows.stop if rounds else 0
        local = picks[local_start:]
        for weight, buffer in zip(weights, buffers, strict=True):
            torch.index_select(
                weight, 0, local, out=buffer[offset : offset + len(local)]
            )
    return rows
