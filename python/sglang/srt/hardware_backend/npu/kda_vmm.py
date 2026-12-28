"""CANN VMM transport for the KDA DWDP double-buffered prefetcher."""

import logging
import socket
import sys
import weakref
from contextlib import ExitStack

import torch
import torch.distributed as dist

from sglang.srt.hardware_backend.npu.vmm import FabricHandleAPI as _FabricHandleAPI
from sglang.srt.hardware_backend.npu.vmm import (
    VmmMappings,
    acl_call,
    allocation_properties,
    enable_peer_access,
    mapped_tensor,
    peer_pids,
    rank_identity,
    setup_phase,
)
from sglang.srt.layers.communication.dense_dwdp.store import ShardStore
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import round_up

logger = logging.getLogger(__name__)


def _release(device, resources):
    if not sys.is_finalizing():
        torch.npu.synchronize(device)
        resources.close()


class NpuVmmShardStore(ShardStore):
    """Map each rank's immutable shard and issue copies through torch_npu's queue."""

    def map_shards(self, group, group_rank: int) -> None:
        import acl

        self.group, self.group_rank = group, group_rank
        rt = acl.rt
        device = self.slots.device
        es = self.slots.element_size()
        world = dist.get_world_size(self.group)

        def exchange(value):
            values = [None] * world
            dist.all_gather_object(values, value, group=self.group)
            return values

        with setup_phase(exchange, "KDA identity"):
            identity = rank_identity(
                rt, device, get_parallel().node_rank, socket.gethostname()
            )
        identities = exchange(identity)
        with setup_phase(exchange, "KDA layout"):
            fabric = (
                _FabricHandleAPI()
                if len({ident[0] for ident in identities}) > 1
                else None
            )
            prop, gran = allocation_properties(rt, device)
            unbound = [
                layer
                for layer, layout in zip(self.unit_layers, self.layouts)
                if layout is None
            ]
            if unbound:
                raise RuntimeError(f"DWDP: layers {unbound} were never bound")
            self._unit_offset = []
            numel = 0
            for layout in self.layouts:
                self._unit_offset.append(numel)
                numel += layout.shard_numel
            nbytes = numel * es
            size = round_up(nbytes, gran)
        with ExitStack() as resources:
            with setup_phase(exchange, "KDA export"):
                mappings = VmmMappings(
                    rt, fabric=fabric is not None, resources=resources
                )
                local = mappings.allocate(size, prop)
                pids = peer_pids(identities, self.group_rank)
                if fabric:
                    token = fabric.export_handle(local, pids)
                else:
                    token = acl_call(rt.mem_export_to_shareable_handle, local, 0, 0)
                    acl_call(rt.mem_set_pid_to_shareable_handle, token, pids)
            shares = exchange(token)
            with setup_phase(exchange, "KDA mapping"):
                for rank, share in enumerate(shares):
                    handle = local
                    if rank != self.group_rank:
                        enable_peer_access(rt, identity, identities[rank])
                        handle = mappings.own(
                            fabric.import_handle(share)
                            if fabric
                            else acl_call(
                                rt.mem_import_from_shareable_handle, share, device.index
                            )
                        )
                    addr = mappings.map_shard(handle, size)
                    tensor = mapped_tensor(
                        addr,
                        device,
                        nbytes,
                        size=(numel,),
                        stride=(1,),
                        nbytes=nbytes,
                        dtype=self.dtype,
                        data_ptr=addr,
                        device=device,
                        npu_format=2,
                        layout=torch.strided,
                        requires_grad=False,
                    )
                    self.peers.append(tensor)
                self.shard = self.peers[self.group_rank]
                # One copy stream serializes every staging-buffer read and write.
                max_piece = max(
                    (
                        p.rows * p.cols
                        for layout in self.layouts
                        for p in layout.pieces
                        if not layout.specs[p.param].row_blocks
                    ),
                    default=0,
                )
                self._staging = self.slots.new_empty(max_piece)
                self._ops = [self._npu_ops(u) for u in range(len(self.layouts))]
            weakref.finalize(self, _release, device, resources.pop_all())
        logger.info("KDA DWDP: mapped %d CANN VMM peer shards on %s", world - 1, device)

    def _npu_ops(self, u):
        slot = self.slots[u % self.slots.shape[0]]
        ops = []
        for op in self.layouts[u].copy_ops(self.group_rank):
            offset = self._unit_offset[u] + op.src_offset
            count = op.rows * op.cols
            src = (
                self.peers[op.src_rank].narrow(0, offset, count).view(op.rows, op.cols)
            )
            dst = slot.as_strided(
                src.shape,
                (op.dst_pitch or op.cols, 1),
                slot.storage_offset() + op.dst_offset,
            )
            if op.dst_pitch and op.src_rank != self.group_rank:
                tmp = self._staging[:count].view_as(src)
                ops.append((tmp, src))
                src = tmp
            ops.append((dst, src))
        return ops

    def copy_unit(self, u, stream):
        # SlotPrefetcher has made stream current. Keep copies and events in the
        # same torch_npu submission queue, including when task queuing is enabled.
        for dst, src in self._ops[u]:
            dst.copy_(src, non_blocking=True)

    def nbytes(self):
        shard, slots = super().nbytes()
        return shard, slots + self._staging.nbytes
