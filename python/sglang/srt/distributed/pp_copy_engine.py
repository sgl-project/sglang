"""Pipeline-parallel tensor transport over copy engines, without SM or CPU waits.

Each PP rank owns `num_slots` staging slots and two flag words in symmetric memory,
mapped by every rank of the PP group. Messages go from a rank to the next one
around the ring (proxies forward, outputs back from the last stage to the first).

    sender, message n:   wait for its forward (event)
                         wait own empty >= n - num_slots   (slot free again)
                         copy the tensors into slot n % num_slots
                         write the receiver's full = n
    receiver, message n: wait own full >= n
                         copy the slot from the sender's staging into fresh tensors
                         write the sender's empty = n

Copies run on copy engines (cuMemcpyDtoDAsync), a flag write is a one-word memset and
a wait is a stream memory operation, so a receive posted early holds no SM while the
forward runs, unlike an NCCL receive kernel. The sender's next forward only has to wait
for its own staging copy, never for the receiver. The metadata of every message (keys,
shapes, dtypes, slot offsets) travels on the PP group's CPU channel, in send order.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import msgspec
import torch

logger = logging.getLogger(__name__)

# Staging slots per rank: the sender stages a message while the receiver still
# pulls the previous one.
NUM_SLOTS = 2
# The staging layout aligns every tensor so copies stay on full transfer granules.
_ALIGN_BYTES = 256
# Flag words of a rank's int32 flag buffer.
_FULL = 0  # written by the previous rank: last message it staged for us
_EMPTY = 1  # written by the next rank: last message it pulled from us


class CopyEngineEntry(msgspec.Struct, frozen=True, array_like=True):
    key: str
    shape: Tuple[int, ...]
    dtype: torch.dtype
    offset: int


class CopyEngineDescriptor(msgspec.Struct, frozen=True, array_like=True):
    """The CPU-side half of one message: sequence number, slot and tensor layout."""

    seq: int
    slot: int
    entries: Tuple[CopyEngineEntry, ...]


class _Driver:
    """The three driver calls the transport issues; replaced by a recorder in tests."""

    def __init__(self):
        import cuda.bindings.driver as cuda

        self._cuda = cuda

    def _check(self, status, what):
        if status != self._cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"PP copy-engine {what} failed: {status}")

    def copy(self, stream: torch.cuda.Stream, dst: int, src: int, nbytes: int) -> None:
        cuda = self._cuda
        (status,) = cuda.cuMemcpyDtoDAsync(
            dst, src, nbytes, cuda.CUstream(stream.cuda_stream)
        )
        self._check(status, "copy")

    def write(self, stream: torch.cuda.Stream, address: int, value: int) -> None:
        cuda = self._cuda
        # cuStreamWriteValue32 rejects memory mapped from another node. The memset runs
        # after the stream's earlier copies, so the flag still follows the data.
        (status,) = cuda.cuMemsetD32Async(
            cuda.CUdeviceptr(address),
            value & 0xFFFFFFFF,
            1,
            cuda.CUstream(stream.cuda_stream),
        )
        self._check(status, "flag write")

    def wait(self, stream: torch.cuda.Stream, address: int, value: int) -> None:
        cuda = self._cuda
        # GEQ compares cyclically, so the counters may wrap.
        (status,) = cuda.cuStreamWaitValue32(
            cuda.CUstream(stream.cuda_stream),
            cuda.CUdeviceptr(address),
            value & 0xFFFFFFFF,
            cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
        )
        self._check(status, "flag wait")


def _layout(
    tensors: Sequence[Tuple[str, torch.Tensor]],
) -> Tuple[Tuple[CopyEngineEntry, ...], int]:
    """Aligned offset of each tensor in a staging slot, and the bytes they span."""
    entries: List[CopyEngineEntry] = []
    offset = 0
    for key, tensor in tensors:
        offset = (offset + _ALIGN_BYTES - 1) // _ALIGN_BYTES * _ALIGN_BYTES
        entries.append(
            CopyEngineEntry(
                key=key,
                shape=tuple(tensor.shape),
                dtype=tensor.dtype,
                offset=offset,
            )
        )
        offset += tensor.numel() * tensor.element_size()
    return tuple(entries), offset


def plan_layout(
    tensors: Sequence[Tuple[str, torch.Tensor]], slot_bytes: int
) -> Optional[Tuple[CopyEngineEntry, ...]]:
    """Aligned offsets of each tensor in one staging slot; None when they do not fit."""
    entries, end = _layout(tensors)
    return entries if end <= slot_bytes else None


def proxy_message_bytes(
    *,
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    hc_hidden_size: Optional[int],
    pp_proxy_topk_size: Optional[int],
    pp_proxy_residual_num_blocks: Optional[int],
    pp_proxy_dspark_hidden_size: int,
) -> int:
    """Staging bytes of the proxy a stage receives after a `num_tokens` forward."""
    from sglang.srt.model_executor.runner_utils.buffers import (
        allocate_pp_proxy_tensors,
    )

    with torch.device("meta"):
        tensors = allocate_pp_proxy_tensors(
            max_num_tokens=num_tokens,
            max_hidden_tokens=num_tokens,
            hidden_size=hidden_size,
            dtype=dtype,
            hc_hidden_size=hc_hidden_size,
            pp_proxy_topk_size=pp_proxy_topk_size,
            pp_proxy_residual_num_blocks=pp_proxy_residual_num_blocks,
            pp_proxy_dspark_hidden_size=pp_proxy_dspark_hidden_size,
        )
    return _layout(list(tensors.items()))[1]


def copy_engine_refusal(
    *, backend: str, disaggregation_mode: str, on_cuda: bool, attn_tp_size: int
) -> Optional[str]:
    """Why the configuration keeps the PP transport on NCCL, the same on every
    rank; None when the copy engine may run if every rank can."""
    if backend == "nccl":
        return "--pp-transport-backend nccl"
    if backend == "auto" and disaggregation_mode != "prefill":
        return "not a PD prefill server"
    if not on_cuda:
        return "not on NVIDIA CUDA"
    if attn_tp_size > 1:
        # The NCCL path slices a message and all-gathers it over attention TP.
        return "attention TP size > 1"
    return None


def _has_driver_bindings() -> bool:
    try:
        import cuda.bindings.driver  # noqa: F401
    except ImportError:
        return False
    return True


def agree_on_copy_engine(
    *, cpu_group, device: torch.device, slot_bytes: int
) -> Tuple[Optional[str], int]:
    """Collective over the PP group's CPU group, which every rank must enter: why
    the ranks keep NCCL (None: they all can run the copy engine), and the largest
    slot any rank needs for its incoming messages."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        in_one_nvlink_domain,
    )

    try:
        reachable = in_one_nvlink_domain(cpu_group, device)
    except Exception:
        # The NVML link query runs after the probe's last collective.
        logger.exception("PP copy-engine NVLink probe failed")
        reachable = False
    votes = [None] * torch.distributed.get_world_size(group=cpu_group)
    torch.distributed.all_gather_object(
        votes, (reachable, _has_driver_bindings(), slot_bytes), group=cpu_group
    )
    refusal = None
    if not all(vote[0] for vote in votes):
        refusal = "not every PP rank reaches the others over NVLink"
    elif not all(vote[1] for vote in votes):
        refusal = "cuda.bindings.driver is missing on a PP rank"
    return refusal, max(vote[2] for vote in votes)


class PPCopyEngineBuffers(msgspec.Struct, frozen=True, kw_only=True):
    """This rank's staging slots and flags, and every PP rank's, mapped here."""

    staging: torch.Tensor
    flags: torch.Tensor
    peer_staging_ptrs: Tuple[int, ...]
    peer_flag_ptrs: Tuple[int, ...]
    rank: int
    world_size: int
    slot_bytes: int
    num_slots: int


class PPCopyEngineTransport:
    """Copy-engine sends to the next PP rank and receives from the previous one."""

    def __init__(
        self,
        *,
        buffers: PPCopyEngineBuffers,
        send_stream: torch.cuda.Stream,
        recv_stream: torch.cuda.Stream,
        device_module,
        driver=None,
    ):
        self._staging = buffers.staging
        self._flags = buffers.flags
        self._slot_bytes = buffers.slot_bytes
        self._num_slots = buffers.num_slots
        self._send_stream = send_stream
        self._recv_stream = recv_stream
        self._device_module = device_module
        self._driver = driver if driver is not None else _Driver()
        next_rank = (buffers.rank + 1) % buffers.world_size
        prev_rank = (buffers.rank - 1) % buffers.world_size
        flag_bytes = self._flags.element_size()
        self._own_full = self._flags.data_ptr() + _FULL * flag_bytes
        self._own_empty = self._flags.data_ptr() + _EMPTY * flag_bytes
        self._next_full = buffers.peer_flag_ptrs[next_rank] + _FULL * flag_bytes
        self._prev_empty = buffers.peer_flag_ptrs[prev_rank] + _EMPTY * flag_bytes
        self._prev_staging = buffers.peer_staging_ptrs[prev_rank]
        self._send_seq = 0
        self._recv_seq = 0

    @property
    def send_stream(self) -> torch.cuda.Stream:
        return self._send_stream

    def send(
        self,
        tensors: Sequence[Tuple[str, torch.Tensor]],
        *,
        ready_event: Optional[torch.Event],
    ) -> Optional[Tuple[CopyEngineDescriptor, torch.Event]]:
        """Stage `tensors` for the next rank once `ready_event` fires. Returns the
        descriptor to send on the CPU channel and the event after the staging copy
        (the sources may be reused after it), or None when they exceed a slot."""
        entries = plan_layout(tensors, self._slot_bytes)
        if entries is None:
            return None
        seq = self._send_seq + 1
        slot = seq % self._num_slots
        base = self._staging.data_ptr() + slot * self._slot_bytes
        stream = self._send_stream
        with self._device_module.stream(stream):
            if ready_event is not None:
                stream.wait_event(ready_event)
            if seq > self._num_slots:
                self._driver.wait(stream, self._own_empty, seq - self._num_slots)
            for (_, source), entry in zip(tensors, entries):
                tensor = source.contiguous()
                for held in (source, tensor):
                    if held.is_cuda:
                        held.record_stream(stream)
                self._driver.copy(
                    stream,
                    base + entry.offset,
                    tensor.data_ptr(),
                    tensor.numel() * tensor.element_size(),
                )
            self._driver.write(stream, self._next_full, seq)
            done = self._device_module.Event()
            done.record(stream)
        self._send_seq = seq
        return CopyEngineDescriptor(seq=seq, slot=slot, entries=entries), done

    def recv(
        self, descriptor: CopyEngineDescriptor, *, device
    ) -> Tuple[Dict[str, torch.Tensor], torch.Event]:
        """Pull one message staged by the previous rank into fresh tensors. Messages
        must be received in the order they were sent."""
        if descriptor.seq != self._recv_seq + 1:
            raise RuntimeError(
                f"PP copy-engine message {descriptor.seq} received after "
                f"{self._recv_seq}; messages must arrive in send order"
            )
        base = self._prev_staging + descriptor.slot * self._slot_bytes
        stream = self._recv_stream
        out: Dict[str, torch.Tensor] = {}
        with self._device_module.stream(stream):
            self._driver.wait(stream, self._own_full, descriptor.seq)
            for entry in descriptor.entries:
                tensor = torch.empty(entry.shape, dtype=entry.dtype, device=device)
                self._driver.copy(
                    stream,
                    tensor.data_ptr(),
                    base + entry.offset,
                    tensor.numel() * tensor.element_size(),
                )
                out[entry.key] = tensor
            self._driver.write(stream, self._prev_empty, descriptor.seq)
            done = self._device_module.Event()
            done.record(stream)
        self._recv_seq = descriptor.seq
        return out, done


def _connect_nccl_neighbours(group, rank: int, world_size: int, device) -> None:
    """Create the PP ring's NCCL pair communicators now: NCCL creates one on first use
    and blocks the host until the peer joins, which a slot fallback would otherwise do
    mid-run, while the ring's gloo sends may wait on this host. One global pair order
    keeps these blocking joins from forming a cycle."""
    probe = torch.zeros(1, device=device)
    pairs = sorted(
        {tuple(sorted((r, (r + 1) % world_size))) for r in range(world_size)}
    )
    for low, high in pairs:
        if rank == low:
            torch.distributed.send(
                probe, torch.distributed.get_global_rank(group, high), group=group
            )
        elif rank == high:
            torch.distributed.recv(
                probe, torch.distributed.get_global_rank(group, low), group=group
            )


def allocate_pp_copy_engine_buffers(
    *,
    group,
    rank: int,
    world_size: int,
    slot_bytes: int,
    device,
    num_slots: int = NUM_SLOTS,
) -> PPCopyEngineBuffers:
    """Collective over the PP group: allocate and map every rank's staging slots and
    flags, and connect the NCCL neighbours a message larger than a slot takes."""
    import torch.distributed._symmetric_memory as symm_mem

    staging = symm_mem.empty(
        (num_slots * slot_bytes,), dtype=torch.uint8, device=device
    )
    flags = symm_mem.empty((2,), dtype=torch.int32, device=device)
    flags.zero_()
    staging_handle = symm_mem.rendezvous(staging, group)
    flag_handle = symm_mem.rendezvous(flags, group)
    _connect_nccl_neighbours(group, rank, world_size, device)
    torch.cuda.synchronize()
    flag_handle.barrier(channel=0)
    return PPCopyEngineBuffers(
        staging=staging,
        flags=flags,
        peer_staging_ptrs=tuple(staging_handle.buffer_ptrs),
        peer_flag_ptrs=tuple(flag_handle.buffer_ptrs),
        rank=rank,
        world_size=world_size,
        slot_bytes=slot_bytes,
        num_slots=num_slots,
    )
