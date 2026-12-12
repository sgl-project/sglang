# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Deterministic EPLB transfer planning, without tensors or collectives."""

from collections import defaultdict
from itertools import groupby
from typing import Iterator

import msgspec


class ExpertCopy(msgspec.Struct):
    logical_id: int
    src_slot: int
    dst_slots: list[int]


class ExpertRecv(msgspec.Struct):
    logical_id: int
    src_rank: int
    dst_slots: list[int]


class ExpertSend(msgspec.Struct):
    logical_id: int
    src_slot: int
    dst_rank: int


class RankTransferPlan(msgspec.Struct):
    local_copies: list[ExpertCopy] = msgspec.field(default_factory=list)
    remote_recvs: list[ExpertRecv] = msgspec.field(default_factory=list)
    remote_sends: list[ExpertSend] = msgspec.field(default_factory=list)

    @property
    def num_inputs(self) -> int:
        return len(self.local_copies) + len(self.remote_recvs)

    @property
    def send_slots(self) -> list[int]:
        return sorted({send.src_slot for send in self.remote_sends})

    @property
    def recv_peers(self) -> list[tuple[int, list[ExpertRecv]]]:
        return [
            (peer, list(items))
            for peer, items in groupby(self.remote_recvs, lambda r: r.src_rank)
        ]

    @property
    def send_peers(self) -> list[tuple[int, list[ExpertSend]]]:
        return [
            (peer, list(items))
            for peer, items in groupby(self.remote_sends, lambda s: s.dst_rank)
        ]

    @property
    def stage_counts(self) -> list[int]:
        return [
            count
            for count in [
                len(self.local_copies),
                *(len(items) for _, items in self.recv_peers),
                *(len(items) for _, items in self.send_peers),
            ]
            if count
        ]

    @property
    def index_bytes(self) -> int:
        # One gather index per local/send row and one primary destination per
        # local/recv row. Extra replica destinations use allocation-free copies.
        return align_workspace(
            8 * (len(self.local_copies) + len(self.remote_sends) + self.num_inputs)
        )


class ExpertTransferPlan(msgspec.Struct):
    ranks: list[RankTransferPlan]

    @property
    def max_staged_slots(self) -> int:
        # Reserve for every send even on contiguous ranks. This common upper
        # bound keeps tile coordinates identical even when ranks use different
        # strides or cannot agree layouts collectively during elastic migration.
        return max((p.num_inputs + len(p.remote_sends) for p in self.ranks), default=0)


def _assign_sources(
    sources: list[int], destinations: list[int]
) -> Iterator[tuple[int, int]]:
    """Use the legacy balanced, contiguous assignment to ordered source ranks."""
    short, long = divmod(len(destinations), len(sources))
    start = 0
    for index, source in enumerate(sources):
        end = start + short + (index < long)
        for destination in destinations[start:end]:
            yield source, destination
        start = end


def build_expert_transfer_plan(
    old_map: list[int],
    new_map: list[int],
    num_local_experts: int,
    num_gpu_per_node: int,
) -> ExpertTransferPlan:
    """Index each map once; receive each logical expert once per destination rank.

    Source priority and load distribution match the original updater: local
    rank, balanced sources on the same node, then balanced global sources.
    Slots in the result are rank-local; peers remain global ranks.
    """
    assert len(old_map) == len(new_map)
    assert num_local_experts > 0 and len(old_map) % num_local_experts == 0
    assert num_gpu_per_node > 0
    ranks = [RankTransferPlan() for _ in range(len(old_map) // num_local_experts)]
    # Keep the first old slot on each rank, as in the legacy sender.
    sources = defaultdict(dict)
    destinations = defaultdict(lambda: defaultdict(list))
    for physical, logical in enumerate(old_map):
        rank, slot = divmod(physical, num_local_experts)
        sources[logical].setdefault(rank, slot)
    for physical, (old, new) in enumerate(zip(old_map, new_map)):
        if old != new:
            rank, slot = divmod(physical, num_local_experts)
            destinations[new][rank].append(slot)

    for logical, dst_by_rank in sorted(destinations.items()):
        src_by_rank = sources[logical]
        if not src_by_rank:
            raise ValueError(f"No source for logical expert {logical}")
        src_by_node = defaultdict(list)
        remote_by_node = defaultdict(list)
        for rank in src_by_rank:
            src_by_node[rank // num_gpu_per_node].append(rank)
        for rank, slots in dst_by_rank.items():
            if rank in src_by_rank:
                ranks[rank].local_copies.append(
                    ExpertCopy(logical, src_by_rank[rank], slots)
                )
            else:
                remote_by_node[rank // num_gpu_per_node].append(rank)

        assignments = []
        cross_node_destinations = []
        for node, dst_ranks in remote_by_node.items():
            if node in src_by_node:
                assignments.extend(_assign_sources(src_by_node[node], dst_ranks))
            else:
                cross_node_destinations.extend(dst_ranks)
        assignments.extend(
            _assign_sources(list(src_by_rank), sorted(cross_node_destinations))
        )
        for src, dst in assignments:
            ranks[dst].remote_recvs.append(ExpertRecv(logical, src, dst_by_rank[dst]))
            ranks[src].remote_sends.append(ExpertSend(logical, src_by_rank[src], dst))

    for rank in ranks:
        rank.remote_recvs.sort(key=lambda recv: (recv.src_rank, recv.logical_id))
        rank.remote_sends.sort(key=lambda send: (send.dst_rank, send.logical_id))
    return ExpertTransferPlan(ranks)


def align_workspace(nbytes: int) -> int:
    return (nbytes + 15) // 16 * 16


def plan_transfer_tiles(
    tensor_sizes: list[tuple[int, int]],
    max_staged_slots: int,
    budget: int,
    *,
    row_sizes: list[int] | None = None,
    stage_counts: list[list[int]] | None = None,
    atomic_groups: list[list[int]] | None = None,
) -> Iterator[list[tuple[int, int, int]]]:
    """Return rounds of (tensor_index, start, end) in logical flattened order.

    Compact migration has one round containing all tensors. Otherwise each
    round handles one tensor's coordinate tile or an atomic storage group.
    All inputs are common across ranks, so the planner needs no collective.
    row_sizes preserves rectangular slices; stage_counts lists each rank's
    local/recv-peer/send-peer block sizes, including replicated sends. The
    caller subtracts persistent index storage from budget before planning.

    Aliased or internally overlapping views are atomic: snapshot the entire
    connected group before any writeback. Such a group may exceed budget; the
    executor must use temporary full-group staging for that round. Independent
    tensors still obey the hard workspace bound.
    """
    if max_staged_slots == 0:
        return
    counts_by_rank = stage_counts if stage_counts is not None else [[max_staged_slots]]

    def required_bytes(sizes):
        return max(
            (
                sum(
                    align_workspace(numel * itemsize * count)
                    for numel, itemsize in sizes
                    for count in counts
                )
                for counts in counts_by_rank
            ),
            default=0,
        )

    compact_bytes = required_bytes(tensor_sizes)
    if compact_bytes <= budget:
        yield [(i, 0, numel) for i, (numel, _) in enumerate(tensor_sizes) if numel]
        return
    atomic_by_tensor = {i: group for group in atomic_groups or [] for i in group}
    minimum = max(
        (
            required_bytes([(1, itemsize)])
            for i, (numel, itemsize) in enumerate(tensor_sizes)
            if numel and i not in atomic_by_tensor
        ),
        default=0,
    )
    if budget < minimum:
        raise ValueError(
            "EPLB migration workspace cannot hold one coordinate: "
            f"need at least {minimum} bytes"
        )
    for i, (numel, itemsize) in enumerate(tensor_sizes):
        if i in atomic_by_tensor:
            group = atomic_by_tensor[i]
            if i == group[0]:
                yield [(j, 0, tensor_sizes[j][0]) for j in group if tensor_sizes[j][0]]
            continue
        if not numel:
            continue
        # Peer blocks and every typed tensor start at a 16-byte boundary.
        low, high = 1, budget // (max_staged_slots * itemsize)
        while low < high:
            mid = (low + high + 1) // 2
            if required_bytes([(mid, itemsize)]) <= budget:
                low = mid
            else:
                high = mid - 1
        width = low
        row_size = row_sizes[i] if row_sizes is not None else 1
        if width >= row_size:
            width = width // row_size * row_size
        for start in range(0, numel, width):
            yield [(i, start, min(start + width, numel))]
