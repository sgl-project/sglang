"""Pipeline-parallel proxy transport over NCCL one-sided RMA.

The forward packs a stage's proxy tensors into one slot of a symmetric NCCL
window. A separate TX stream writes the slot into the next stage's window with
``ncclPutSignal``. The receiver's stream waits for the signal and the next
forward reads the tensors in place; ``ncclSignal`` returns the slot once that
forward is done and, on a middle stage, once the proxy the forward exports out
of the slot has been copied into the stage's own send slot. With ``NCCL_CTA_POLICY_ZERO`` no transfer launches a kernel:
NVLink peers move the bytes on copy engines, network peers through NCCL's
GPUDirect RDMA proxy thread. A CPU message on the PP group carries the layout
and the non-tensor values, and names no slot when the tensors do not fit, in
which case the caller sends them over NCCL send/recv instead.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import msgspec
import torch

from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    allocate_symmetric_window,
)
from sglang.srt.distributed.device_communicators.pynccl_wrapper import (
    NCCL_CTA_POLICY_ZERO,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator, P2PWork

logger = logging.getLogger(__name__)

# Arbitrary; keeps every tensor view in a slot aligned for vectorized kernels.
_TENSOR_ALIGN_BYTES = 256
_SLOT_ALIGN_BYTES = 1 << 12
# hidden_states and residual, the proxy a decoder layer stack hands over.
_HIDDEN_TENSORS_PER_TOKEN = 2
# Arbitrary headroom for small side tensors and alignment padding.
_SLOT_HEADROOM_BYTES = 1 << 20


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def pp_rma_proxy_slot_bytes(
    *,
    hidden_size: int,
    dtype: torch.dtype,
    max_num_tokens: int,
    slot_mb: Optional[int],
) -> int:
    """Bytes of one proxy slot: ``slot_mb`` when set, else room for the
    hidden_states and residual of ``max_num_tokens`` tokens."""
    if slot_mb is not None:
        return _align_up(slot_mb << 20, _SLOT_ALIGN_BYTES)
    token_bytes = _HIDDEN_TENSORS_PER_TOKEN * hidden_size * dtype.itemsize
    return _align_up(
        max(max_num_tokens, 1) * token_bytes + _SLOT_HEADROOM_BYTES, _SLOT_ALIGN_BYTES
    )


def pp_rma_proxy_window_bytes(*, slot_bytes: int, num_slots: int, pp_size: int) -> int:
    """Bytes of the symmetric window each PP rank allocates."""
    return _num_regions(pp_size) * num_slots * slot_bytes


def _num_regions(pp_size: int) -> int:
    # With two stages a rank only sends or only receives; middle stages of a
    # longer pipeline do both, so their send and receive slots must not alias.
    return 1 if pp_size == 2 else 2


class _SlotTensor(msgspec.Struct, frozen=True):
    """A device tensor stored in a slot; offsets in bytes from the slot start."""

    dtype: torch.dtype
    shape: Tuple[int, ...]
    offset: int


class _EmptyTensor(msgspec.Struct, frozen=True):
    dtype: torch.dtype
    shape: Tuple[int, ...]


class _ProxyLayout(msgspec.Struct, frozen=True):
    # None when the tensors did not fit a slot and follow over NCCL send/recv.
    slot: Optional[int]
    entries: Dict[str, Any] = {}


class _StagedProxy(msgspec.Struct, frozen=True):
    layout: _ProxyLayout
    nbytes: int
    fallback: Optional[Dict[str, Any]] = None


def _plan_layout(
    tensors: Dict[str, Any], device: torch.device
) -> Tuple[Dict[str, Any], List[Tuple[torch.Tensor, _SlotTensor]], int]:
    entries: Dict[str, Any] = {}
    copies: List[Tuple[torch.Tensor, _SlotTensor]] = []
    end = 0
    for key, value in tensors.items():
        if not isinstance(value, torch.Tensor) or value.device != device:
            entries[key] = value
            continue
        if value.numel() == 0:
            entries[key] = _EmptyTensor(dtype=value.dtype, shape=tuple(value.shape))
            continue
        offset = _align_up(end, _TENSOR_ALIGN_BYTES)
        entry = _SlotTensor(dtype=value.dtype, shape=tuple(value.shape), offset=offset)
        end = offset + value.numel() * value.element_size()
        entries[key] = entry
        copies.append((value, entry))
    return entries, copies, end


def _slot_view(slot: torch.Tensor, entry: _SlotTensor) -> torch.Tensor:
    nbytes = entry.dtype.itemsize
    for dim in entry.shape:
        nbytes *= dim
    return (
        slot[entry.offset : entry.offset + nbytes].view(entry.dtype).view(entry.shape)
    )


class PPProxyRmaTransport:
    """Moves proxy tensor dicts from each PP stage to the next over NCCL RMA.

    Every rank of the PP group constructs it (window registration is
    collective). Sends and receives must pair up in order, as for the NCCL
    send/recv path: one receive and release per submitted proxy.
    """

    def __init__(
        self,
        *,
        pp_group: GroupCoordinator,
        comm: PyNcclCommunicator,
        slot_bytes: int,
        num_slots: int,
        tx_stream: Optional[torch.cuda.Stream],
        rx_stream: Optional[torch.cuda.Stream],
    ):
        assert num_slots >= 1, f"num_slots must be >= 1, got {num_slots}"
        self._pp_group = pp_group
        self._comm = comm
        self._device = comm.device
        self._num_slots = num_slots
        self._next_rank = (pp_group.rank_in_group + 1) % pp_group.world_size
        self._prev_rank = (pp_group.rank_in_group - 1) % pp_group.world_size
        # Every rank sizes the same window: registration is collective.
        self._slot_bytes = max(pp_group.all_gather_object(slot_bytes))
        window_bytes = pp_rma_proxy_window_bytes(
            slot_bytes=self._slot_bytes,
            num_slots=num_slots,
            pp_size=pp_group.world_size,
        )
        self._buffer, self._window = allocate_symmetric_window(comm, window_bytes)
        region_bytes = num_slots * self._slot_bytes
        self._recv_base = 0 if _num_regions(pp_group.world_size) == 1 else region_bytes
        self._send_slots = [
            self._buffer[i * self._slot_bytes : (i + 1) * self._slot_bytes]
            for i in range(num_slots)
        ]
        self._recv_slots = [
            self._buffer[
                self._recv_base + i * self._slot_bytes : self._recv_base
                + (i + 1) * self._slot_bytes
            ]
            for i in range(num_slots)
        ]
        self._tx_stream = tx_stream
        self._rx_stream = rx_stream
        self._connect_ring()
        self._tx_seq = 0
        self._holds_recv_slot = False
        self._slot_free: List[Optional[torch.cuda.Event]] = [None] * num_slots
        self._staged: Optional[_StagedProxy] = None
        logger.info(
            f"PP proxy NCCL RMA transport on pp rank {pp_group.rank_in_group}: "
            f"{num_slots} slots of {self._slot_bytes / (1 << 20):.1f} MiB, "
            f"window {window_bytes / (1 << 20):.1f} MiB"
        )

    def _connect_ring(self) -> None:
        """Open the RMA connections of both directions while every rank is here.

        NCCL opens them inside the first operation on a pair, and that setup
        exchanges data over the whole communicator, so it only completes when no
        rank is held up elsewhere. A pipeline never reaches that point together:
        a middle stage's first put waits for the setup, while the next stage
        waits on the CPU for the layout that put announces. Every rank issues
        the same four operations around the ring here instead, which pairs them
        up and leaves both directions connected before the first proxy.
        """
        probe = self._buffer[:4]
        stream = torch.cuda.current_stream(self._device)
        self._comm.put_signal(
            probe,
            peer=self._next_rank,
            peer_window=self._window,
            peer_offset=self._recv_base,
            stream=stream,
        )
        self._comm.wait_signal(peer=self._prev_rank, stream=stream)
        self._comm.signal(peer=self._prev_rank, stream=stream)
        self._comm.wait_signal(peer=self._next_rank, stream=stream)
        stream.synchronize()
        self._pp_group.barrier()

    @classmethod
    def create(
        cls,
        *,
        pp_group: GroupCoordinator,
        slot_bytes: int,
        num_slots: int,
        tx_stream: Optional[torch.cuda.Stream],
        rx_stream: Optional[torch.cuda.Stream],
    ) -> Optional[PPProxyRmaTransport]:
        """Collective over ``pp_group``; None on every rank when any rank's
        NCCL lacks one-sided RMA."""
        comm = PyNcclCommunicator(
            group=pp_group.cpu_group,
            device=pp_group.device,
            cta_policy=NCCL_CTA_POLICY_ZERO,
            num_rma_ctx=1,
        )
        if not all(pp_group.all_gather_object(comm.supports_rma)):
            logger.warning(
                "--enable-pp-rma-proxy ignored: the loaded NCCL library lacks "
                "one-sided RMA (needs NCCL >= 2.29) on some PP rank"
            )
            return None
        return cls(
            pp_group=pp_group,
            comm=comm,
            slot_bytes=slot_bytes,
            num_slots=num_slots,
            tx_stream=tx_stream,
            rx_stream=rx_stream,
        )

    @property
    def slot_bytes(self) -> int:
        return self._slot_bytes

    def prepare_proxy_on_forward_stream(self, tensors: Dict[str, Any]) -> None:
        """Snapshot the proxy before the forward releases its inputs or replays."""
        assert self._staged is None, "previous proxy was not submitted"
        entries, copies, nbytes = _plan_layout(tensors, self._device)
        if nbytes > self._slot_bytes:
            logger.warning_once(
                f"PP proxy of {nbytes / (1 << 20):.1f} MiB exceeds the "
                f"{self._slot_bytes / (1 << 20):.1f} MiB RMA slot and falls back "
                "to NCCL send/recv; raise --pp-rma-proxy-slot-mb to avoid it"
            )
            # NCCL may still be reading an in-place residual when the upstream
            # stage reuses its slot. Copy aliases before returning the credit.
            window_ptr = self._buffer.untyped_storage().data_ptr()
            fallback = {
                key: (
                    value.clone()
                    if isinstance(value, torch.Tensor)
                    and value.untyped_storage().data_ptr() == window_ptr
                    else value
                )
                for key, value in tensors.items()
            }
            self._staged = _StagedProxy(_ProxyLayout(slot=None), 0, fallback)
            return

        slot = self._tx_seq % self._num_slots
        if copies:
            from sglang.srt.model_executor.runner_utils.buffers import (
                _grouped_foreach_copy_,
            )

            # Local reuse waits only for the previous put from this slot.
            # Remote reuse is fenced separately on the TX stream.
            free = self._slot_free[slot]
            if free is not None:
                torch.cuda.current_stream(self._device).wait_event(free)
            _grouped_foreach_copy_(
                [_slot_view(self._send_slots[slot], entry) for _, entry in copies],
                [source for source, _ in copies],
            )
        self._staged = _StagedProxy(_ProxyLayout(slot, entries), nbytes)

    def submit_staged_send(
        self, *, ready_event: torch.cuda.Event
    ) -> Tuple[List[P2PWork], Optional[Dict[str, Any]]]:
        """Send the layout and enqueue RMA, or return tensors for NCCL send/recv."""
        staged = self._staged
        assert staged is not None, "proxy was not prepared"
        self._staged = None
        works = self._send_layout(staged.layout)
        slot = staged.layout.slot
        if slot is None:
            return works, staged.fallback

        stream = self._tx_stream
        with torch.cuda.stream(stream):
            stream.wait_event(ready_event)
            if self._tx_seq >= self._num_slots:
                self._comm.wait_signal(peer=self._next_rank, stream=stream)
            if staged.nbytes:
                self._comm.put_signal(
                    self._send_slots[slot][: staged.nbytes],
                    peer=self._next_rank,
                    peer_window=self._window,
                    peer_offset=self._recv_base + slot * self._slot_bytes,
                    stream=stream,
                )
            else:
                self._comm.signal(peer=self._next_rank, stream=stream)
            self._slot_free[slot] = stream.record_event()
        self._tx_seq += 1
        return works, None

    def recv(self) -> Optional[Tuple[Dict[str, Any], torch.cuda.Event]]:
        """Receive the next proxy: tensors viewing the slot and the rx-stream
        event they are ready after; None when they come over NCCL send/recv."""
        assert not self._holds_recv_slot, "release_recv_slot was not called"
        layout: _ProxyLayout = self._pp_group.recv_object(
            src=self._prev_rank, tag=P2PTag.PP_PROXY_RMA
        )
        if layout.slot is None:
            return None
        recv_slot = self._recv_slots[layout.slot]
        stream = self._rx_stream
        with torch.cuda.stream(stream):
            self._comm.wait_signal(peer=self._prev_rank, stream=stream)
            ready = torch.cuda.Event()
            ready.record(stream)
            tensors = {
                key: self._unpack(entry, recv_slot)
                for key, entry in layout.entries.items()
            }
        self._holds_recv_slot = True
        return tensors, ready

    def release_recv_slot(self, *, consumed_event: torch.cuda.Event) -> None:
        """Return credit after forward and any packing out of the received slot."""
        if not self._holds_recv_slot:
            return
        self._holds_recv_slot = False
        stream = self._rx_stream
        with torch.cuda.stream(stream):
            stream.wait_event(consumed_event)
            self._comm.signal(peer=self._prev_rank, stream=stream)

    def _send_layout(self, layout: _ProxyLayout) -> List[P2PWork]:
        return self._pp_group.send_object(
            layout, dst=self._next_rank, async_send=True, tag=P2PTag.PP_PROXY_RMA
        )

    def _unpack(self, entry: Any, recv_slot: torch.Tensor) -> Any:
        if isinstance(entry, _SlotTensor):
            return _slot_view(recv_slot, entry)
        if isinstance(entry, _EmptyTensor):
            return torch.empty(entry.shape, dtype=entry.dtype, device=self._device)
        return entry
