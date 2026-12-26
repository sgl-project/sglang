"""Single-node HCCL exchanges using the existing expert staging buffers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from itertools import chain
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.eplb.expert_location_updater import _ChunkUtils
from sglang.srt.hardware_backend.npu.eplb.transport import (
    _HCCL_BATCH_OP_LIMIT,
    _SMALL_FIELD_BYTES,
)

# Ordered forwards wait for HCCL submission, so packing a few more rows
# can avoid a stall. Without that fence, limit the cost of strided writeback.
_MAX_ORDERED_ROWS = 12
_MAX_UNORDERED_ROWS = 8


class _Round(NamedTuple):
    send_splits: list[int]
    recv_splits: list[int]
    send_rows: slice
    recv_rows: slice


class ExchangePlan(NamedTuple):
    rounds: list[_Round]
    indices: list[int]
    local_start: int
    rows: list[tuple[int, int]]


class PackedExchange(ExchangePlan):
    """One round using disjoint packed send and receive buffers."""


class SingleRowRotation(PackedExchange):
    """At most one slot changes on each rank, so multiple layers can share a transfer."""


def plan_rotation(
    source, target, rank, world_size, local, *, packed_rows=1, grouped_p2p=False
) -> PackedExchange | None:
    """Recognize a permutation of singleton experts from the shared CPU layout."""
    old, new = source.numpy(), target.numpy()
    changed = np.flatnonzero(old != new)
    # P2P skips idle ranks. AllToAllV needs a majority to amortize the collective.
    minimum = 2 if grouped_p2p else world_size // 2 + 1
    if not minimum <= len(changed) <= max(1, packed_rows) * world_size:
        return None
    ranks = (changed // local).tolist()
    single = len(set(ranks)) == len(ranks)
    if not single:
        if grouped_p2p:
            if np.bincount(ranks).max() > packed_rows:
                return None
        elif len(changed) != 2 * world_size or any(
            owner != i // 2 for i, owner in enumerate(ranks)
        ):
            return None
    outgoing, incoming = old[changed], new[changed]
    if (np.bincount(old)[outgoing] != 1).any():
        return None
    owners = dict(zip(outgoing.tolist(), ranks, strict=True))
    destinations = dict(zip(incoming.tolist(), ranks, strict=True))
    if owners.keys() != destinations.keys():
        return None

    send, recv = [0] * world_size, [0] * world_size
    indices, rows = [], []
    if not single:
        # Reject local copies on every rank before building the local plan.
        if any(owners[e] == dst for e, dst in destinations.items()):
            return None

        # Group by peer and use the expert ID to break ties on both ends.
        local_indices = [i for i, owner in enumerate(ranks) if owner == rank]

        def ordered_slots(experts, peers):
            return sorted(
                (peers[experts[i]], experts[i], int(changed[i]) % local)
                for i in local_indices
            )

        for peer, _, slot in ordered_slots(outgoing, destinations):
            send[peer] += 1
            indices.append(slot)
        for peer, _, slot in ordered_slots(incoming, owners):
            recv[peer] += 1
            rows.append((len(rows), slot))
    elif rank in ranks:
        index = int(changed[ranks.index(rank)])
        send[destinations[old[index]]] = 1
        recv[owners[new[index]]] = 1
        slot = index % local
        indices.append(slot)
        rows.append((0, slot))
    span = slice(0, len(rows))
    kind = SingleRowRotation if single else PackedExchange
    return kind([_Round(send, recv, span, span)], indices, len(indices), rows)


class RotationBatch(NamedTuple):
    """Live row views in peer order and separate writeback rows for each layer."""

    fields: list[torch.Tensor]
    sends: list[int]
    receives: list[int]
    rows: list[list[tuple[int, int]]]

    @classmethod
    def prepare(cls, weights, plans: list[SingleRowRotation]) -> RotationBatch:
        """Combine independent rotations without combining their installs."""
        # Each layer contributes at most one local row. Order by peer,
        # then by layer position so a common peer sees the same order.
        outgoing = []
        incoming = []
        size = len(plans[0].rounds[0].send_splits)
        sends, receives = [0] * size, [0] * size
        for i, plan in enumerate(plans):
            if not plan.indices:
                continue
            (step,) = plan.rounds
            dst, src = step.send_splits.index(1), step.recv_splits.index(1)
            sends[dst] += 1
            receives[src] += 1
            outgoing.append((dst, i, plan.indices[0]))
            incoming.append((src, i, plan.rows[0][1]))
        fields = [
            w[slot : slot + 1] for _, i, slot in sorted(outgoing) for w in weights[i]
        ]
        rows = [[] for _ in plans]
        for index, (_, i, slot) in enumerate(sorted(incoming)):
            rows[i].append((index, slot))
        return cls(fields, sends, receives, rows)


class RotationBuffers(NamedTuple):
    """Disjoint send and receive views borrowed from weight staging."""

    send: torch.Tensor
    recv: torch.Tensor
    fields: tuple[torch.Tensor, ...]
    use_all_to_all: bool

    @classmethod
    def allocate_p2p(cls, weights, rows: int, *, ordered: bool):
        # The two layouts are mutually exclusive. Dense transfers use contiguous
        # fields, while sparse transfers split the same storage into two halves.
        widths = [w.size(1) for w in weights]
        sizes = [rows * width for width in widths]
        storage = weights[0].new_empty(sum(sizes))
        staging = [field.view(rows, -1) for field in storage.split(sizes)]
        limit = _MAX_ORDERED_ROWS if ordered else _MAX_UNORDERED_ROWS
        packed = cls._from_storage(storage, widths, limit, use_all_to_all=False)
        return staging, packed

    @classmethod
    def create(cls, staging) -> RotationBuffers | None:
        """AllToAllV only borrows the largest field and packs at most two rows."""
        storage = max(staging, key=torch.Tensor.numel).view(-1)
        widths = [field.size(1) for field in staging]
        return cls._from_storage(storage, widths, 2, use_all_to_all=True)

    @classmethod
    def _from_storage(cls, storage, widths, limit, *, use_all_to_all):
        width = sum(widths)
        rows = min(limit, storage.numel() // (2 * width))
        if len(widths) < 2 or not rows:
            return None
        send, recv = storage[: 2 * rows * width].view(2 * rows, width).split(rows)
        return cls(send, recv, recv.split(widths, dim=1), use_all_to_all)

    def fits(self, source, target, comm_ranks, world_size: int) -> bool:
        # All ranks use the same layout. Count local copies against receive
        # space, and bound fan-out even when one expert gains several replicas.
        limit = self.send.size(0)
        if len(comm_ranks) > world_size * limit:
            return False
        # A rank stages each expert once, even if it fills several slots.
        old = source.numpy().reshape(world_size, -1)
        new = target.numpy().reshape(world_size, -1)
        for before, after in zip(old, new, strict=True):
            if len(set(after[before != after])) > limit:
                return False
        sends = [0] * world_size
        for owners, peers in comm_ranks.values():
            per_owner = (len(peers) + len(owners) - 1) // len(owners)
            for owner in owners:
                sends[owner] += per_owner
        return max(sends) <= limit

    def stage(self, weights, plan: PackedExchange, group, on_submitted):
        """Pack outgoing rows in peer order and append any local copies."""
        (step,) = plan.rounds
        count = plan.local_start
        fields = [w[i : i + 1] for i in plan.indices[:count] for w in weights]
        self._exchange(
            fields, count, step.send_splits, step.recv_splits, group, on_submitted
        )
        if count < len(plan.indices):
            local = plan.indices[count:]
            start = step.recv_rows.stop
            fields = [w[i : i + 1] for i in local for w in weights]
            torch.cat(
                fields, dim=1, out=self.recv[start : start + len(local)].view(1, -1)
            )
        return plan.rows

    def stage_rotations(self, batch: RotationBatch, group, on_submitted):
        fields, sends, receives, rows = batch
        self._exchange(fields, sum(sends), sends, receives, group, on_submitted)
        return rows

    def _exchange(self, fields, count, send_splits, recv_splits, group, on_submitted):
        send = self.send[:count]
        if count:
            torch.cat(fields, dim=1, out=send.view(1, -1))
        works = _exchange_rows(
            send,
            self.recv[: sum(recv_splits)],
            send_splits,
            recv_splits,
            group,
            use_all_to_all=self.use_all_to_all,
        )
        try:
            on_submitted()
        finally:
            for work in works:
                work.wait()


def _exchange_rows(send, recv, send_splits, recv_splits, group, *, use_all_to_all):
    if use_all_to_all:
        # Idle ranks still join AllToAllV with zero splits.
        work = dist.all_to_all_single(
            recv, send, recv_splits, send_splits, group=group, async_op=True
        )
        return [work]

    ops = []
    _append_peer_ops(ops, send, recv, send_splits, recv_splits, group)
    return dist.batch_isend_irecv(ops) if ops else []


def _append_peer_ops(ops, send, recv, send_splits, recv_splits, group):
    # Each peer's rows are contiguous, including multiple layers sent to one peer.
    for op, rows, splits in (
        (dist.isend, send, send_splits),
        (dist.irecv, recv, recv_splits),
    ):
        start = 0
        for peer, count in enumerate(splits):
            if count:
                ops.append(dist.P2POp(op, rows[start : start + count], peer, group))
                start += count


def _ordered_moves(comm_ranks, world_size, by_pair):
    """Assign sends as in P2P and give every rank the same global move order."""
    queues = defaultdict(list)
    remaining = [0] * world_size
    for expert, (owners, peers) in comm_ranks.items():
        chunks = (
            _ChunkUtils(chunk_values=owners, element_values=peers)
            if len(owners) > 1
            else None
        )
        for dst in peers:
            src = chunks.chunk_value_from_element_value(dst) if chunks else owners[0]
            queues[src, dst if by_pair else None].append((expert, dst))
            remaining[src] += 1

    moves = []
    for (src, _), queue in queues.items():
        # Interleave by sender for small buffers. Otherwise spread each
        # pair's rows evenly: a four-row queue gets 1/8, 3/8, 5/8, 7/8,
        # and a single row gets 1/2. Rank ids break ties across queues.
        queue.sort()
        for i, (expert, dst) in enumerate(queue):
            position = (i + 0.5) / len(queue) if by_pair else i
            moves.append((position, src, dst, expert))
    moves.sort()
    return moves, remaining


def _exchange_rounds(comm_ranks, rank, world_size, capacity, *, lookahead):
    """Schedule globally so peers agree on splits without exchanging counts."""
    by_pair = capacity >= world_size
    moves, counts = _ordered_moves(comm_ranks, world_size, by_pair)
    # Only try a second split while the preceding transfer is in flight.
    # If all moves fit in one buffer, every rank can send and receive in one round.
    compare = lookahead and by_pair and len(moves) > capacity
    args = moves, counts, rank, world_size, capacity
    rounds, peak_sum = _schedule_rounds(*args, score=compare)
    if not compare or len(rounds) == 1:
        return rounds

    # AllToAllV waits for the busiest pair in each round. Sum these peaks
    # across rounds, keeping the original split on ties or trade-offs.
    other, other_peak_sum = _schedule_rounds(*args, score=True, reserve_tail=True)
    if other_peak_sum > peak_sum or len(other) > len(rounds):
        return rounds
    if other_peak_sum < peak_sum or len(other) < len(rounds):
        return other
    return rounds


def _schedule_rounds(
    moves, counts, rank, world_size, capacity, *, score, reserve_tail=False
):
    pending = moves
    remaining = counts.copy()
    free = [capacity] * world_size
    rounds = []
    peak_sum = 0
    while pending:
        # Keep space for outgoing rows, leaving at least one receive free
        # for progress. With tiny buffers, reservations can delay small moves.
        reserved = [0] * world_size
        if capacity >= world_size:
            for peer, count in enumerate(remaining):
                if count <= 2 or free[peer] <= 2:
                    continue
                # Normally protect half the pending sends. The alternative
                # reserves just over half the free tail, capped by demand.
                if reserve_tail:
                    reserved[peer] = min(count, free[peer] // 2 + 1)
                else:
                    reserved[peer] = min(free[peer] - 1, (count + 1) // 2)
        sends = [[] for _ in range(world_size)]
        receives = [[] for _ in range(world_size)]
        sent = [0] * world_size
        pair_rows = [0] * (world_size * world_size) if score else None
        deferred = []
        for move in pending:
            _, src, dst, expert = move
            # Only a single send can read live weights directly. Larger
            # sends must fit in the tail until this round finishes.
            if (sent[src] and sent[src] >= free[src]) or free[dst] <= reserved[dst]:
                deferred.append(move)
                continue
            free[dst] -= 1
            if pair_rows is not None:
                pair_rows[src * world_size + dst] += 1
            sent[src] += 1
            remaining[src] -= 1
            if sent[src] > 1 and sent[src] > reserved[src]:
                reserved[src] = sent[src]
            if src == rank:
                sends[dst].append(expert)
            if dst == rank:
                receives[src].append(expert)
        if len(deferred) == len(pending):
            raise ValueError("Insufficient EPLB staging capacity for incoming experts")
        rounds.append((sends, receives))
        if pair_rows is not None:
            peak_sum += max(pair_rows)
        pending = deferred
    return rounds, peak_sum


def _plan_exchange(
    old, new, comm_ranks, rank, world_size, capacity, *, lookahead=False
):
    """Map this rank's expert IDs to live slots and a compact staging prefix."""
    resident = {expert: slot for slot, expert in enumerate(old)}
    staged = {}
    indices = []
    rounds = []
    for sends, receives in _exchange_rounds(
        comm_ranks, rank, world_size, capacity, lookahead=lookahead
    ):
        send_start, recv_start = len(indices), len(staged)
        indices.extend(resident[expert] for expert in chain.from_iterable(sends))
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
    if len(staged) > capacity:
        raise ValueError("Insufficient EPLB staging capacity for local experts")
    # A compact prefix with unique sources enables one scatter per field.
    return ExchangePlan(rounds, indices, local_start, sorted(rows))


def warm_up_exchange(send, recv, world_size, group, *, use_all_to_all):
    """Warm byte-row kernels and, when selected, the AllToAllV collective."""
    if use_all_to_all:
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
            if not use_all_to_all:
                source, target = source.view(torch.int8), target.view(torch.int8)
            torch_npu.npu_scatter_nd_update_(source, picks[:, None], target)


def _stage_small_fields(fields, plan: ExchangePlan, group, picks):
    """Pack the narrow fields across rounds before reusing a large field's staging."""
    rounds = plan.rounds
    world_size = len(rounds[0].send_splits)
    # All ranks must choose the same batches, including ranks with no sends.
    if 2 * world_size * len(rounds) > _HCCL_BATCH_OP_LIMIT:
        return fields
    small, large = [], []
    for weight, buffer in fields:
        if weight.size(1) <= _SMALL_FIELD_BYTES:
            small.append((weight, buffer))
        else:
            large.append((weight, buffer))
    # With fewer fields, unpacking can cost more than the saved peer ops.
    if len(small) < 6 or not large:
        return fields

    scratch = max((b for _, b in large), key=torch.Tensor.numel)
    local = small[0][0].size(0)
    widths = [w.size(1) for w, _ in small]
    width = sum(widths)
    # An expert may fan out to multiple peers. Bound sends by the total
    # number of destination slots, never by this rank's share of the plan.
    if (local + local * world_size + scratch.size(0)) * width > scratch.numel():
        return fields

    counts = [local, plan.local_start, rounds[-1].recv_rows.stop]
    storage = scratch.view(-1)[: sum(counts) * width].view(-1, width)
    packed, send, recv = storage.split(counts)
    if len(send):
        torch.cat([w for w, _ in small], dim=1, out=packed)
        torch.index_select(packed, 0, picks[: len(send)], out=send)

    ops = []
    for tx, rx, src, dst in rounds:
        _append_peer_ops(ops, send[src], recv[dst], tx, rx, group)
    if ops:
        for work in dist.batch_isend_irecv(ops):
            work.wait()
    if len(recv):
        for (_, buffer), data in zip(small, recv.split(widths, dim=1), strict=True):
            buffer[: len(recv)].copy_(data)
    return large


def stage_exchange(
    weights,
    buffers,
    plan: ExchangePlan,
    group,
    *,
    gather_indices: torch.Tensor,
    use_all_to_all: bool,
    on_submitted: Callable[[], None],
):
    rounds, indices, local_start, rows = plan
    # A one-row rotation can run entirely on views, including on idle ranks.
    # A packed batch can gather sends from multiple rounds at once.
    has_local_copies = local_start < len(indices)
    multi_round_p2p = not use_all_to_all and len(rounds) > 1
    if (
        multi_round_p2p
        or has_local_copies
        or any(sum(step.send_splits) > 1 for step in rounds)
    ):
        host = torch.tensor(indices, dtype=torch.int32, device="cpu", pin_memory=True)
        picks = gather_indices[: len(indices)]
        picks.copy_(host, non_blocking=True)
    fields = list(zip(weights, buffers, strict=True))
    if multi_round_p2p:
        fields = _stage_small_fields(fields, plan, group, picks)
    # Each field has its own staging tail. Overlap the next field's gather
    # with HCCL, waiting only when we reuse the same field in a later round.
    pending: list[list[dist.Work]] = [[] for _ in fields]
    for send_splits, recv_splits, send_rows, recv_rows in rounds:
        count = send_rows.stop - send_rows.start
        # Every field shares the same row selection. A single row can be
        # sent directly from live weights, even when the staging tail is full.
        if count == 1:
            slot = indices[send_rows.start]
            source = slice(slot, slot + 1)
        else:
            source = slice(recv_rows.stop, recv_rows.stop + count)
        selection = picks[send_rows] if count > 1 else None
        # Start large weights as soon as each gather is ready. Submit the
        # small scale, offset and bias rows in one batch without packing.
        batch_small = (
            not use_all_to_all
            and 2 * len(send_splits) * len(fields) <= _HCCL_BATCH_OP_LIMIT
        )
        small_ops = []
        first_small = None
        for i, (weight, buffer) in enumerate(fields):
            for work in pending[i]:
                work.wait()
            send = weight[source] if count == 1 else buffer[source]
            if selection is not None:
                torch.index_select(weight, 0, selection, out=send)
            if batch_small and weight.size(1) <= _SMALL_FIELD_BYTES:
                if first_small is None:
                    first_small = i
                _append_peer_ops(
                    small_ops, send, buffer[recv_rows], send_splits, recv_splits, group
                )
                pending[i] = []
                continue
            pending[i] = _exchange_rows(
                send,
                buffer[recv_rows],
                send_splits,
                recv_splits,
                group,
                use_all_to_all=use_all_to_all,
            )
        if first_small is not None and small_ops:
            # Wait on the whole batch before reusing its first field.
            pending[first_small] = dist.batch_isend_irecv(small_ops)
    # All ranks have the same round order. Once the last field is enqueued
    # locally, overlap routing H2D with the outstanding transfers.
    try:
        on_submitted()
    finally:
        for work in chain.from_iterable(pending):
            work.wait()
    # Resident copies and writeback may now consume the full staging area.
    if has_local_copies:
        offset = rounds[-1].recv_rows.stop if rounds else 0
        local = picks[local_start:]
        for weight, buffer in zip(weights, buffers, strict=True):
            torch.index_select(
                weight, 0, local, out=buffer[offset : offset + len(local)]
            )
    return rows
