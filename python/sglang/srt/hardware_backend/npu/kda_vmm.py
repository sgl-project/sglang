"""CANN VMM transport for the KDA DWDP double-buffered prefetcher."""

import ctypes
import logging
import socket
import sys
import weakref
from contextlib import ExitStack, contextmanager

import torch
import torch.distributed as dist

from sglang.srt.layers.communication.dense_dwdp.store import ShardStore
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


def _check(ret: int, operation: str) -> None:
    if ret != 0:
        raise RuntimeError(f"NPU DWDP: {operation} failed with ACL error {ret}")


class _FabricHandleAPI:
    """CANN V2 ABI, which is not exposed by all pyACL versions."""

    def __init__(self):
        self.lib = ctypes.CDLL("libascendcl.so")
        for name, args in (
            (
                "aclrtMemExportToShareableHandleV2",
                [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p],
            ),
            (
                "aclrtMemSetPidToShareableHandleV2",
                [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_size_t,
                ],
            ),
            (
                "aclrtMemImportFromShareableHandleV2",
                [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_void_p),
                ],
            ),
        ):
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, ctypes.c_int

    def export_handle(self, handle: int, peer_pids: list[int]) -> bytes:
        share = ctypes.create_string_buffer(128)  # aclrtMemFabricHandle.data[128]
        _check(
            self.lib.aclrtMemExportToShareableHandleV2(handle, 0, 2, share),
            "aclrtMemExportToShareableHandleV2(FABRIC)",
        )
        pids = (ctypes.c_int32 * len(peer_pids))(*peer_pids)
        _check(
            self.lib.aclrtMemSetPidToShareableHandleV2(share, 2, pids, len(pids)),
            "aclrtMemSetPidToShareableHandleV2(FABRIC)",
        )
        return share.raw

    def import_handle(self, share: bytes) -> int:
        if len(share) != 128:
            raise ValueError("NPU DWDP: invalid FABRIC handle size")
        share = ctypes.create_string_buffer(share, 128)
        handle = ctypes.c_void_p()
        _check(
            self.lib.aclrtMemImportFromShareableHandleV2(
                share, 2, 0, ctypes.byref(handle)
            ),
            "aclrtMemImportFromShareableHandleV2(FABRIC)",
        )
        return handle.value


def _value(result, operation):
    value, ret = result
    _check(ret, operation)
    return value


def _release(device, resources):
    if not sys.is_finalizing():
        torch.npu.synchronize(device)
        resources.close()


class NpuVmmShardStore(ShardStore):
    """Map each rank's immutable shard and issue copies through torch_npu's queue."""

    def map_shards(self, group, group_rank: int) -> None:
        import acl
        import torch_npu

        self.group, self.group_rank = group, group_rank
        rt = acl.rt
        device = self.slots.device
        es = self.slots.element_size()
        world = dist.get_world_size(self.group)

        def exchange(value):
            values = [None] * world
            dist.all_gather_object(values, value, group=self.group)
            return values

        @contextmanager
        def setup_phase():
            # All group members must reach the next metadata exchange, even if
            # one rank cannot allocate or import a handle on this topology.
            error = None
            try:
                yield
            except Exception as exc:
                error = f"rank {self.group_rank}: {exc}"
            errors = [msg for msg in exchange(error) if msg]
            if errors:
                raise RuntimeError("NPU KDA VMM setup failed: " + "; ".join(errors))

        host = (get_parallel().node_rank, socket.gethostname())
        with setup_phase():
            pid = _value(rt.device_get_bare_tgid(), "device_get_bare_tgid")
        identities = exchange((host, device.index, pid))
        with setup_phase():
            fabric = (
                _FabricHandleAPI()
                if len({ident[0] for ident in identities}) > 1
                else None
            )
            prop = dict(
                handleType=0,
                allocationType=0,
                memAttr=4,
                location=dict(type=1, id=device.index),
                reserve=0,
            )
            gran = _value(
                rt.mem_get_allocation_granularity(prop, 0), "allocation granularity"
            )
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
            size = (nbytes + gran - 1) // gran * gran
        with ExitStack() as resources:
            with setup_phase():
                local = _value(rt.malloc_physical(size, prop, 0), "malloc_physical")
                resources.callback(rt.free_physical, local)
                pids = [
                    ident[2]
                    for i, ident in enumerate(identities)
                    if i != self.group_rank
                ]
                if fabric:
                    token = fabric.export_handle(local, pids)
                else:
                    token = _value(
                        rt.mem_export_to_shareable_handle(local, 0, 0), "export handle"
                    )
                    _check(
                        rt.mem_set_pid_to_shareable_handle(token, pids),
                        "authorize peers",
                    )
            shares = exchange(token)
            with setup_phase():
                for rank, share in enumerate(shares):
                    handle = local
                    if rank != self.group_rank:
                        peer_host, peer_device, _ = identities[rank]
                        if peer_host == host and peer_device != device.index:
                            _check(
                                rt.device_enable_peer_access(peer_device, 0),
                                "device_enable_peer_access",
                            )
                        handle = (
                            fabric.import_handle(share)
                            if fabric
                            else _value(
                                rt.mem_import_from_shareable_handle(
                                    share, device.index
                                ),
                                "import handle",
                            )
                        )
                        resources.callback(rt.free_physical, handle)
                    addr = _value(
                        rt.reserve_mem_address(size, 0, 0, int(fabric is not None)),
                        "reserve_mem_address",
                    )
                    resources.callback(rt.release_mem_address, addr)
                    _check(rt.map_mem(addr, size, 0, handle, 0), "map_mem")
                    resources.callback(rt.unmap_mem, addr)
                    storage = torch_npu._C._construct_storage_from_data_pointer(
                        addr, device, nbytes
                    )
                    tensor = (
                        torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
                            dict(
                                size=(numel,),
                                stride=(1,),
                                nbytes=nbytes,
                                dtype=self.dtype,
                                data_ptr=addr,
                                storage_offset=0,
                                device=device,
                                npu_format=2,
                                layout=torch.strided,
                                requires_grad=False,
                            ),
                            storage,
                        )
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
