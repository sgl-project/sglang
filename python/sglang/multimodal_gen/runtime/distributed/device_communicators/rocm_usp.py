import logging
import socket

import torch
import torch.distributed as dist

from .ipc_kv_gather import _alloc_staging, _export_ipc, _import_ipc

logger = logging.getLogger(__name__)


class _PeerExchange:
    def __init__(self, group, source):
        self.group = group.ulysses_group
        self.rank = group.ulysses_rank
        self.size = source.numel()
        self.token = torch.zeros(1, device=source.device, dtype=torch.int32)
        self.local = _alloc_staging(source.view(4, -1)[0].view(torch.int16))
        self.handle = _export_ipc(self.local)
        self.mappings = []

    def connect(self, peers):
        for offset in range(4):
            dest = (self.rank + offset) % 4
            host, device, size, handle = peers[dest]
            if host != socket.gethostname() or size != self.size:
                raise RuntimeError("Expected equal local shards")
            if dest == self.rank:
                mapping = self.local
            else:
                if not torch.cuda.can_device_access_peer(
                    self.local.device.index, device
                ):
                    raise RuntimeError("No peer access")
                mapping = _import_ipc(
                    handle, self.local.shape, torch.int16, self.local.device
                )
            self.mappings.append(mapping)

    def exchange(self, source, output):
        """Order reuse before peer writes and order all writes before reading."""
        chunks = source.view(torch.int16).view(4, -1)
        dist.all_reduce(self.token, group=self.group)
        for offset, mapping in enumerate(self.mappings):
            mapping.view(4, -1)[self.rank].copy_(chunks[(self.rank + offset) % 4])
        dist.all_reduce(self.token, group=self.group)
        output.view(torch.int16).copy_(self.local.flatten())


def _agree(group, ok):
    flag = torch.tensor(int(ok), device="cpu", dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return bool(flag.item())


def _initialize(group, source, output):
    state = None
    metadata = None
    try:
        if torch.cuda.get_device_properties(source.device).gcnArchName.startswith(
            "gfx1250"
        ):
            state = _PeerExchange(group, source)
            metadata = (
                socket.gethostname(),
                source.device.index,
                state.size,
                state.handle,
            )
    except RuntimeError as error:
        logger.warning("ROCm IPC allocation failed: %s", error)
    peers = [None] * 4
    dist.all_gather_object(peers, metadata, group=group.cpu_group)
    if None in peers:
        return None
    try:
        state.connect(peers)
        ready = True
    except RuntimeError as error:
        logger.warning("ROCm IPC peer mapping failed: %s", error)
        ready = False
    if not _agree(group, ready):
        state.mappings.clear()
        dist.barrier(group=group.cpu_group)
        return None
    expected = torch.empty_like(output)
    dist.all_to_all_single(expected, source, group=group.ulysses_group)
    state.exchange(source, output)
    if not _agree(
        group, torch.equal(expected.view(torch.int16), output.view(torch.int16))
    ):
        state.mappings.clear()
        dist.barrier(group=group.cpu_group)
        logger.warning("ROCm IPC comparison failed; using RCCL")
        return None
    logger.info("Verified ROCm IPC exchange for %d elements", source.numel())
    return state


def try_exchange(group, source, output, role):
    if (
        role not in ("usp_packed_qkv_recv", "usp_output")
        or group.ulysses_world_size != 4
        or group.world_size != 4
        or dist.get_process_group_ranks(group.ulysses_group)
        != dist.get_process_group_ranks(group.cpu_group)
        or source.dtype != torch.bfloat16
        or not 64 * 1024**2 <= source.nbytes <= 512 * 1024**2
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    states = group.rocm_usp_buffers
    if role not in states:
        states[role] = _initialize(group, source, output)
        return states[role] is not None
    state = states[role]
    if state is None or state.size != source.numel():
        return False
    state.exchange(source, output)
    return True
