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
import os
import socket
import time
from typing import Dict, List, Optional, Sequence, Tuple

import msgspec
import torch

logger = logging.getLogger(__name__)

# Staging slots per rank: the sender stages a message while the receiver still
# pulls the previous one.
NUM_SLOTS = 2
# Arbitrary: how long setup waits for the ring check's message before refusing.
_RING_CHECK_TIMEOUT_S = 30.0
_IMEX_CHANNELS = "/dev/nvidia-caps-imex-channels"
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

    def create_stream(self, device: torch.device) -> torch.cuda.Stream:
        """A stream of our own: a pooled torch stream may be one another component
        takes later, which would then queue behind a flag wait. Never destroyed,
        since torch may still record events on it (a freed block a copy used)."""
        cuda = self._cuda
        status, handle = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
        self._check(status, "stream creation")
        return torch.cuda.ExternalStream(int(handle), device=device)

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
    mm_input_embeds: bool,
    routed_experts_layers: int,
    routed_experts_topk: int,
) -> int:
    """Staging bytes of the proxy a stage receives after a `num_tokens` forward,
    keyed in the order the model and the TP worker add its tensors."""
    from sglang.srt.model_executor.runner_utils.buffers import (
        allocate_pp_proxy_tensors,
    )
    from sglang.srt.state_capturer.routed_experts import PP_ROUTED_EXPERTS_KEY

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
        if mm_input_embeds:
            tensors["mm_input_embeds"] = torch.empty(
                (num_tokens, hidden_size), dtype=dtype
            )
        if routed_experts_layers:
            # The rows of every layer before this stage, [T, layers, top-k].
            tensors[PP_ROUTED_EXPERTS_KEY] = torch.empty(
                (num_tokens, routed_experts_layers, routed_experts_topk),
                dtype=torch.int32,
            )
    return _layout(list(tensors.items()))[1]


def copy_engine_refusal(
    *,
    backend: str,
    disaggregation_mode: str,
    on_cuda: bool,
    attn_tp_size: int,
    enable_memory_saver: bool,
    enable_pd_role_switch: bool,
) -> Optional[str]:
    """Why the configuration keeps the PP transport on NCCL, the same on every
    rank; None when the copy engine may run if every rank can."""
    if backend == "nccl":
        return "--pp-transport-backend nccl"
    if backend == "auto" and disaggregation_mode != "prefill":
        return "not a PD prefill server"
    if backend == "auto" and enable_memory_saver:
        return "--enable-memory-saver"
    if backend == "auto" and enable_pd_role_switch:
        return "--enable-pd-role-switch"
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


def _vote(cpu_group, refusal: Optional[str]) -> Optional[str]:
    """Collective over the PP group's CPU group: the first refusal of any rank, in
    rank order, so every rank returns the same; None when none refuses."""
    votes = [None] * torch.distributed.get_world_size(group=cpu_group)
    torch.distributed.all_gather_object(votes, refusal, group=cpu_group)
    return next((vote for vote in votes if vote is not None), None)


def _has_imex_channel() -> bool:
    return os.path.isdir(_IMEX_CHANNELS) and bool(os.listdir(_IMEX_CHANNELS))


def _handle_exchange_refusal(probes: Sequence[Tuple[str, int, bool]]) -> Optional[str]:
    """Why the rendezvous would fail on some ranks only, from every rank's (host,
    pid, IMEX channel): a rank failing inside it leaves its peers blocked there."""
    if all(imex for _, _, imex in probes):
        return None
    if len({host for host, _, _ in probes}) > 1:
        return "a PP rank has no IMEX channel for cross-node memory handles"
    # Without fabric handles the ranks pass memory fds to each other's pids.
    if not all(os.path.exists(f"/proc/{pid}") for _, pid, _ in probes):
        return "a PP rank cannot see its peers' processes to share memory fds"
    return None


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
    probe = (socket.gethostname(), os.getpid(), _has_imex_channel())
    votes = [None] * torch.distributed.get_world_size(group=cpu_group)
    torch.distributed.all_gather_object(
        votes, (reachable, _has_driver_bindings(), slot_bytes, probe), group=cpu_group
    )
    refusal = None
    if not all(vote[0] for vote in votes):
        refusal = "not every PP rank reaches the others over NVLink"
    elif not all(vote[1] for vote in votes):
        refusal = "cuda.bindings.driver is missing on a PP rank"
    else:
        refusal = _handle_exchange_refusal([vote[3] for vote in votes])
    # The pid check reads this rank's view of /proc, so the ranks vote on it.
    return _vote(cpu_group, refusal), max(vote[2] for vote in votes)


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
                if source.numel() == 0:
                    # An idle attention-DP rank's proxy has 0 rows; the flags still go.
                    continue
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
                if tensor.numel():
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


def _allocate_staging(
    *, rank: int, slot_bytes: int, num_slots: int, device: torch.device
) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[str]]:
    import torch.distributed._symmetric_memory as symm_mem

    try:
        staging = symm_mem.empty(
            (num_slots * slot_bytes,), dtype=torch.uint8, device=device
        )
        flags = symm_mem.empty((2,), dtype=torch.int32, device=device)
        flags.zero_()
    except Exception as e:
        return None, f"PP rank {rank} could not allocate the staging: {e!r}"
    return (staging, flags), None


def _rendezvous(
    *,
    staging: torch.Tensor,
    flags: torch.Tensor,
    group,
    rank: int,
    device: torch.device,
) -> Tuple[Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]], Optional[str]]:
    import torch.distributed._symmetric_memory as symm_mem

    try:
        # A rank raising in here leaves its peers blocked inside the exchange;
        # agree_on_copy_engine refuses the setups where only some ranks would.
        staging_ptrs = tuple(symm_mem.rendezvous(staging, group).buffer_ptrs)
        flag_ptrs = tuple(symm_mem.rendezvous(flags, group).buffer_ptrs)
        # Peers write these flags only after the next vote, so they read zero.
        torch.cuda.synchronize(device)
    except Exception as e:
        return None, f"PP rank {rank} could not map its peers' staging: {e!r}"
    return (staging_ptrs, flag_ptrs), None


def _ring_check_message(
    *, rank: int, device: torch.device
) -> List[Tuple[str, torch.Tensor]]:
    values = torch.arange(64, dtype=torch.int32, device=device) + ((rank + 1) << 16)
    return [("ring_check", values)]


def _pull_ring_check(
    *,
    transport: PPCopyEngineTransport,
    descriptor: CopyEngineDescriptor,
    rank: int,
    sender: int,
    device: torch.device,
) -> Optional[str]:
    try:
        out, pulled = transport.recv(descriptor, device=device)
        deadline = time.monotonic() + _RING_CHECK_TIMEOUT_S
        while not pulled.query():
            if time.monotonic() > deadline:
                # Open our own flag so the parked pull drains before the fallback.
                transport._flags[_FULL].fill_(descriptor.seq)
                pulled.synchronize()
                return f"PP rank {rank} never got rank {sender}'s ring check"
            time.sleep(0.001)
        expected = _ring_check_message(rank=sender, device=device)[0][1]
        if not torch.equal(out["ring_check"], expected):
            return f"PP rank {rank} got rank {sender}'s ring check corrupted"
    except Exception as e:
        return f"PP rank {rank} could not pull the ring check: {e!r}"
    return None


def _check_ring(
    *, buffers: PPCopyEngineBuffers, cpu_group, device: torch.device
) -> Tuple[Optional[PPCopyEngineTransport], Optional[str]]:
    """Send one small message around the ring through the real `send` / `recv` and
    compare it by content: a peer write the driver rejects (cross-node) fails here."""
    rank, world_size = buffers.rank, buffers.world_size
    transport = descriptor = refusal = None
    try:
        driver = _Driver()
        transport = PPCopyEngineTransport(
            buffers=buffers,
            send_stream=driver.create_stream(device),
            recv_stream=driver.create_stream(device),
            device_module=torch.cuda,
            driver=driver,
        )
        ready = torch.cuda.Event()
        message = _ring_check_message(rank=rank, device=device)
        ready.record()
        descriptor, _ = transport.send(message, ready_event=ready)
    except Exception as e:
        refusal = f"PP rank {rank} could not send the ring check: {e!r}"
    descriptors = [None] * world_size
    torch.distributed.all_gather_object(descriptors, descriptor, group=cpu_group)
    sender = (rank - 1) % world_size
    # Without the sender's descriptor its own refusal stands in the vote.
    if refusal is None and descriptors[sender] is not None:
        refusal = _pull_ring_check(
            transport=transport,
            descriptor=descriptors[sender],
            rank=rank,
            sender=sender,
            device=device,
        )
    return transport, refusal


def set_up_pp_copy_engine(
    *,
    cpu_group,
    device_group,
    rank: int,
    world_size: int,
    slot_bytes: int,
    device: torch.device,
    num_slots: int = NUM_SLOTS,
) -> Tuple[Optional[PPCopyEngineTransport], Optional[str]]:
    """Collective over the PP group: allocate, map and check every rank's staging
    slots and flags, the ranks voting after each step. On a refusal every rank
    drops what it allocated and returns the reason; otherwise the transport."""
    allocated, refusal = _allocate_staging(
        rank=rank, slot_bytes=slot_bytes, num_slots=num_slots, device=device
    )
    refusal = _vote(cpu_group, refusal)
    if refusal is not None:
        return None, refusal
    staging, flags = allocated
    peer_ptrs, refusal = _rendezvous(
        staging=staging, flags=flags, group=device_group, rank=rank, device=device
    )
    refusal = _vote(cpu_group, refusal)
    if refusal is not None:
        return None, refusal
    _connect_nccl_neighbours(
        group=device_group, rank=rank, world_size=world_size, device=device
    )
    buffers = PPCopyEngineBuffers(
        staging=staging,
        flags=flags,
        peer_staging_ptrs=peer_ptrs[0],
        peer_flag_ptrs=peer_ptrs[1],
        rank=rank,
        world_size=world_size,
        slot_bytes=slot_bytes,
        num_slots=num_slots,
    )
    transport, refusal = _check_ring(
        buffers=buffers, cpu_group=cpu_group, device=device
    )
    refusal = _vote(cpu_group, refusal)
    if refusal is not None:
        # Nothing may still copy into or out of the staging once it is freed.
        torch.cuda.synchronize(device)
        return None, refusal
    return transport, None
