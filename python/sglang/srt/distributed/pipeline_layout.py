"""Rank placement and replicated activation routing for unequal-width PP stages."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate


@dataclass(frozen=True)
class PipelineLayout:
    widths: tuple[int, ...]

    def __post_init__(self):
        if not self.widths or any(w < 1 for w in self.widths):
            raise ValueError("each pipeline stage needs a positive TP width")

    @property
    def offsets(self):
        return (0, *accumulate(self.widths))

    def locate(self, rank):
        offsets = self.offsets
        if not 0 <= rank < offsets[-1]:
            raise ValueError(f"rank {rank} outside pipeline of size {offsets[-1]}")
        stage = bisect_right(offsets, rank) - 1
        return stage, rank - offsets[stage]

    def group_ranks(self):
        offsets = self.offsets
        return [list(range(start, stop)) for start, stop in zip(offsets, offsets[1:])]

    def attention_group_ranks(self, cp_sizes):
        # A stage of width w and CP size c has c query shards of w // c consecutive
        # ranks (attention TP); a CP group joins one TP position across the shards.
        tp_groups, cp_groups = [], []
        for stage, (start, width, cp) in enumerate(
            zip(self.offsets, self.widths, cp_sizes)
        ):
            if cp < 1 or width % cp:
                raise ValueError(f"CP size {cp} does not divide stage {stage} width")
            tp = width // cp
            tp_groups += [
                list(range(start + shard * tp, start + (shard + 1) * tp))
                for shard in range(cp)
            ]
            cp_groups += [
                list(range(start + lane, start + width, tp)) for lane in range(tp)
            ]
        return tp_groups, cp_groups

    def expert_group_ranks(self, ep_sizes):
        # A stage of width w and EP size e has w // e expert-TP ranks per expert
        # shard: a TP group is consecutive ranks, an EP group strides across them.
        ep_groups, tp_groups = [], []
        for stage, (start, width, ep) in enumerate(
            zip(self.offsets, self.widths, ep_sizes)
        ):
            if ep < 1 or width % ep:
                raise ValueError(f"EP size {ep} does not divide stage {stage} width")
            tp = width // ep
            tp_groups += [
                list(range(start + shard * tp, start + (shard + 1) * tp))
                for shard in range(ep)
            ]
            ep_groups += [
                list(range(start + lane, start + width, tp)) for lane in range(tp)
            ]
        return ep_groups, tp_groups

    def workers_on_node(self, node, nnodes):
        """Pack whole stages on a host when possible, with WORLD rank 0 on node 0."""
        size, remainder = divmod(sum(self.widths), nnodes)
        if remainder or not 0 <= node < nnodes:
            raise ValueError("pipeline GPU count must divide evenly across nodes")
        hosts = [[] for _ in range(nnodes)]
        for group in self.group_ranks():
            host = next((h for h in hosts if len(h) + len(group) <= size), None)
            if host is None:
                # Stages wider than a host can span consecutive hosts.
                return [(*self.locate(node * size + gpu), gpu) for gpu in range(size)]
            host.extend(group)
        return [(*self.locate(rank), gpu) for gpu, rank in enumerate(hosts[node])]

    def destinations(self, lane, source_stage, dest_stage):
        return range(
            self.offsets[dest_stage] + lane,
            self.offsets[dest_stage + 1],
            self.widths[source_stage],
        )

    def source(self, lane, source_stage):
        return self.offsets[source_stage] + lane % self.widths[source_stage]


def stage_sizes(widths, sizes):
    """Per-stage parallel width (query shards, expert groups); one when unset."""
    return tuple(sizes) if sizes else (1,) * len(widths)


class UnequalPipelineGroup:
    """Pipeline neighbors for fully replicated residuals on different TP groups.

    The transport owns a separate all-rank communicator. Each receiver maps to
    exactly one sender. Widening fans out, narrowing needs no cross-stage gather.
    """

    def __init__(self, transport, layout, rank):
        self.transport = transport
        self.layout = layout
        self.rank_in_group, self.lane = layout.locate(rank)
        self.world_size = len(layout.widths)
        self.cpu_group = transport.cpu_group
        self.device_group = transport.device_group

    @property
    def is_first_rank(self):
        return self.rank_in_group == 0

    @property
    def is_last_rank(self):
        return self.rank_in_group + 1 == self.world_size

    def _destinations(self, dst):
        dst = (self.rank_in_group + 1) % self.world_size if dst is None else dst
        return self.layout.destinations(self.lane, self.rank_in_group, dst)

    def _source(self, src):
        src = (self.rank_in_group - 1) % self.world_size if src is None else src
        return self.layout.source(self.lane, src)

    def send_tensor_dict(
        self, tensor_dict, dst=None, all_gather_group=None, async_send=False
    ):
        works = []
        for peer in self._destinations(dst):
            works.extend(
                self.transport.send_tensor_dict(
                    tensor_dict, dst=peer, async_send=async_send
                )
                or []
            )
        return works

    def recv_tensor_dict(self, src=None, all_gather_group=None):
        return self.transport.recv_tensor_dict(src=self._source(src))

    def send_object(self, obj, dst, async_send=False, tag=0):
        works = []
        for peer in self._destinations(dst):
            works.extend(
                self.transport.send_object(obj, peer, async_send=async_send, tag=tag)
                or []
            )
        return works

    def recv_object(self, src, tag=0):
        return self.transport.recv_object(self._source(src), tag=tag)

    def consensus_replicas(self):
        """(this rank's WORLD rank, the later-stage WORLD ranks whose lane maps to
        this rank on stage 0): who replicates state to a stage-0 rank."""
        rank = self.layout.offsets[self.rank_in_group] + self.lane
        peers = [
            self.layout.offsets[stage] + lane
            for stage in range(1, self.world_size)
            for lane in range(self.layout.widths[stage])
            if self.layout.source(lane, 0) == rank
        ]
        return rank, peers

    def broadcast_object(self, obj=None, src=0):
        """Each rank receives the object of the stage ``src`` rank on its lane.

        A collective over every rank, so all stages must call it together.
        """
        gathered = self.transport.all_gather_object(obj)
        return gathered[self.layout.source(self.lane, src)]

    def graph_capture(self, context):
        return self.transport.graph_capture(context)

    def destroy(self):
        self.transport.destroy()
