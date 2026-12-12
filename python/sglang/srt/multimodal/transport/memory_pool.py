"""Shared stream-ordered lifecycle for GPU multimodal feature pools."""

import logging
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

CONTROL_WORD_BYTES = 4
DATA_ALIGNMENT = 256
DEFAULT_MAX_INFLIGHT_SLICES = 4096
# Arbitrary; a published slice is normally ready on the first read.
_READY_POLL_INITIAL_SEC = 0.0005
_READY_POLL_MAX_SEC = 0.05


class InactivePoolLeaseError(RuntimeError):
    """The requested pool generation is no longer active."""


def get_mm_feature_consumer_count() -> int:
    """Number of scheduler ranks receiving one routed multimodal request."""
    parallel = get_parallel()
    if parallel.attn_dp_enabled:
        return parallel.tp_size // parallel.num_dp_ranks
    return parallel.tp_size


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _driver_modules():
    from cuda.bindings import driver as cuda

    from sglang.srt.utils.cuda_vmm_utils import check_drv

    return cuda, check_drv


def stream_wait_value32(
    device_id: int, address: int, value: int, transport_name: str
) -> None:
    cuda, check_drv = _driver_modules()
    stream = torch.cuda.current_stream(device_id)
    check_drv(
        cuda.cuStreamWaitValue32(stream.cuda_stream, address, value, 0),
        f"cuStreamWaitValue32(mm {transport_name})",
    )


def stream_write_value32(
    device_id: int, address: int, value: int, transport_name: str
) -> None:
    cuda, check_drv = _driver_modules()
    stream = torch.cuda.current_stream(device_id)
    check_drv(
        cuda.cuStreamWriteValue32(stream.cuda_stream, address, value, 0),
        f"cuStreamWriteValue32(mm {transport_name})",
    )


def read_values32(
    device_id: int, addresses: Sequence[int], transport_name: str
) -> List[int]:
    """Read device words without queueing behind the compute stream."""
    cuda, check_drv = _driver_modules()
    # Pool streams are non-blocking, so the copies cannot wait on a spinning
    # compute stream.
    side_stream = torch.cuda.Stream(device=device_id)
    host_words = torch.empty(len(addresses), dtype=torch.int32, pin_memory=True)
    for index, address in enumerate(addresses):
        check_drv(
            cuda.cuMemcpyDtoHAsync(
                host_words.data_ptr() + index * CONTROL_WORD_BYTES,
                address,
                CONTROL_WORD_BYTES,
                side_stream.cuda_stream,
            ),
            f"cuMemcpyDtoHAsync(mm {transport_name})",
        )
    side_stream.synchronize()
    return host_words.tolist()


def wait_values32_on_host(
    *,
    device_id: int,
    targets: Sequence[Tuple[int, int]],
    timeout_sec: float,
    transport_name: str,
) -> List[bool]:
    """Poll (address, value) words under one shared deadline; report which arrived."""
    deadline = time.monotonic() + timeout_sec
    poll_sec = _READY_POLL_INITIAL_SEC
    reached = [False] * len(targets)
    pending = list(range(len(targets)))
    while True:
        current = read_values32(
            device_id, [targets[index][0] for index in pending], transport_name
        )
        # Slot generations only grow, so >= matches cuStreamWaitValue32 GEQ.
        for index, value in zip(pending, current):
            reached[index] = value >= targets[index][1]
        pending = [index for index in pending if not reached[index]]
        if not pending or time.monotonic() >= deadline:
            return reached
        time.sleep(poll_sec)
        poll_sec = min(poll_sec * 2, _READY_POLL_MAX_SEC)


def confirm_published_together(
    consumers: Sequence[Tuple["StreamOrderedPoolConsumerMixin", int]],
    device_id: int,
) -> List[bool]:
    """Wait for each (consumer, base_address) slice under one shared deadline,
    so a burst of unpublished slices costs one timeout, not one each."""
    pending = [
        (consumer, base_address)
        for consumer, base_address in consumers
        if not consumer._publish_confirmed and not consumer._publish_timed_out
    ]
    if pending:
        timeout_sec = envs.SGLANG_MM_FEATURE_READY_TIMEOUT_SEC.get()
        reached = wait_values32_on_host(
            device_id=device_id,
            targets=[
                (base_address + consumer.ready_byte_offset, consumer.generation)
                for consumer, base_address in pending
            ],
            timeout_sec=timeout_sec,
            transport_name=pending[0][0].transport_name,
        )
        for (consumer, _), published in zip(pending, reached, strict=True):
            consumer._record_publication(published=published, timeout_sec=timeout_sec)
    return [consumer._publish_confirmed for consumer, _ in consumers]


def resolve_consumer_rank(
    total_consumer_count: int,
    consumer_rank: Optional[int] = None,
    transport_name: str = "GPU",
) -> int:
    if total_consumer_count == 1:
        return 0
    if consumer_rank is None:
        try:
            # DP groups are contiguous; attention/DCP subgroup ranks can alias
            rank = int(get_parallel().tp_rank) % total_consumer_count
        except Exception as exc:
            raise RuntimeError(
                f"Cannot resolve the {transport_name} consumer rank before "
                "parallel state initialization"
            ) from exc
    else:
        rank = int(consumer_rank)
    if not 0 <= rank < total_consumer_count:
        raise RuntimeError(
            f"{transport_name} consumer rank {rank} is outside "
            f"[0, {total_consumer_count})"
        )
    return rank


class StreamOrderedPoolConsumerMixin:
    """Ready/wait/ack protocol for stream-ordered GPU feature proxies."""

    def _init_stream_ordered_consumer(
        self,
        *,
        ready_byte_offset: int,
        ack_byte_offset: int,
        generation: int,
        total_consumer_count: int,
        transport_name: str,
    ) -> None:
        if total_consumer_count <= 0:
            raise ValueError("total_consumer_count must be positive")
        self.ready_byte_offset = ready_byte_offset
        self.ack_byte_offset = ack_byte_offset
        self.generation = generation
        self.total_consumer_count = total_consumer_count
        self.transport_name = transport_name
        self._consumer_acknowledged = False
        self._publish_confirmed = False
        self._publish_timed_out = False

    def _record_publication(self, *, published: bool, timeout_sec: float) -> None:
        if published:
            self._publish_confirmed = True
            return
        self._publish_timed_out = True
        logger.error(
            "%s multimodal feature slice (ready offset %d, generation %d) was not "
            "published within %.1fs; failing its request",
            self.transport_name,
            self.ready_byte_offset,
            self.generation,
            timeout_sec,
        )

    def _confirm_published(self, base_address: int, device_id: int) -> None:
        """Bound the wait for the producer on the host; raise TimeoutError."""
        if not confirm_published_together([(self, base_address)], device_id)[0]:
            raise TimeoutError(
                f"{self.transport_name} multimodal feature was not published within "
                f"{envs.SGLANG_MM_FEATURE_READY_TIMEOUT_SEC.get():.1f}s; failing the "
                "request instead of blocking the scheduler. Raise "
                "SGLANG_MM_FEATURE_READY_TIMEOUT_SEC if the producer is slow."
            )

    def _wait_until_ready(self, base_address: int, device_id: int) -> None:
        # cuStreamWaitValue32 has no timeout, so confirm publication on the host
        # before enqueueing it on the compute stream.
        self._confirm_published(base_address, device_id)
        stream_wait_value32(
            device_id,
            base_address + self.ready_byte_offset,
            self.generation,
            self.transport_name,
        )

    def _acknowledge_on_stream(
        self,
        base_address: int,
        device_id: int,
        consumer_count: int,
        consumer_rank: Optional[int] = None,
    ) -> None:
        if self._consumer_acknowledged:
            return
        if consumer_count == self.total_consumer_count:
            consumer_ranks = range(self.total_consumer_count)
        elif consumer_count == 1:
            consumer_ranks = (
                resolve_consumer_rank(
                    self.total_consumer_count,
                    consumer_rank,
                    self.transport_name,
                ),
            )
        else:
            raise ValueError(
                f"{self.transport_name} acknowledgements support one consumer "
                "or the complete consumer group, got "
                f"{consumer_count}/{self.total_consumer_count}"
            )

        for rank in consumer_ranks:
            stream_write_value32(
                device_id,
                base_address + self.ack_byte_offset + rank * CONTROL_WORD_BYTES,
                self.generation,
                self.transport_name,
            )
        self._consumer_acknowledged = True


@dataclass(frozen=True)
class PoolLease:
    start: int
    end: int
    nbytes: int
    slot: int
    generation: int
    ready_byte_offset: int
    ack_byte_offset: int


class StreamOrderedMmFeaturePool:
    """Bounded GPU pool with generation-safe producer/consumer leases."""

    def __init__(
        self,
        *,
        memory_size: int,
        byte_tensor: torch.Tensor,
        base_address: int,
        device_id: int,
        consumer_count: int,
        recycle_interval: float,
        transport_name: str,
        max_inflight_slices: int = DEFAULT_MAX_INFLIGHT_SLICES,
    ) -> None:
        if memory_size <= 0:
            raise ValueError("memory_size must be positive")
        if consumer_count <= 0:
            raise ValueError("consumer_count must be positive")
        if max_inflight_slices <= 0:
            raise ValueError("max_inflight_slices must be positive")
        if recycle_interval <= 0:
            raise ValueError("recycle_interval must be positive")
        if (
            not byte_tensor.is_cuda
            or byte_tensor.device.index != device_id
            or byte_tensor.dtype != torch.uint8
            or not byte_tensor.is_contiguous()
            or byte_tensor.numel() < memory_size
        ):
            raise ValueError(
                "byte_tensor must be a sufficiently large contiguous uint8 tensor "
                f"on cuda:{device_id}"
            )

        self.memory_size = memory_size
        self.byte_tensor = byte_tensor
        self.base_address = base_address
        self.device_id = device_id
        self.consumer_count = consumer_count
        self.control_words_per_slot = 1 + consumer_count
        self.max_inflight_slices = max_inflight_slices
        self.transport_name = transport_name
        control_bytes = (
            max_inflight_slices * self.control_words_per_slot * CONTROL_WORD_BYTES
        )
        self.data_start = align_up(control_bytes, DATA_ALIGNMENT)
        if memory_size <= self.data_start:
            raise ValueError(
                f"{transport_name} pool is too small after control metadata: "
                f"pool={memory_size}, control={self.data_start}"
            )

        control_word_count = max_inflight_slices * self.control_words_per_slot
        self._control_words = (
            byte_tensor[: control_word_count * CONTROL_WORD_BYTES]
            .view(torch.int32)
            .view(max_inflight_slices, self.control_words_per_slot)
        )
        self._control_words.zero_()
        torch.cuda.synchronize(device_id)

        self._available_ranges = [(self.data_start, memory_size)]
        self._available_slots = list(reversed(range(max_inflight_slices)))
        self._slot_generations = [0] * max_inflight_slices
        self._occupied: dict[int, PoolLease] = {}
        self._lock = threading.Lock()
        self._recycle_interval = recycle_interval
        self._recycler_stop_event = threading.Event()
        self._recycle_thread = threading.Thread(
            target=self._recycle_loop,
            name=f"{transport_name}MmFeaturePoolRecycler",
            daemon=True,
        )
        self._recycle_thread.start()

    @property
    def active_lease_count(self) -> int:
        with self._lock:
            return len(self._occupied)

    def _allocate_locked(self, nbytes: int) -> Optional[PoolLease]:
        allocation_bytes = align_up(nbytes, DATA_ALIGNMENT)
        candidates = [
            (end - start, index, start, end)
            for index, (start, end) in enumerate(self._available_ranges)
            if end - start >= allocation_bytes
        ]
        if not candidates or not self._available_slots:
            return None
        _, index, start, end = min(candidates)
        self._available_ranges.pop(index)
        if start + allocation_bytes < end:
            self._available_ranges.append((start + allocation_bytes, end))
        slot = self._available_slots.pop()
        generation = self._slot_generations[slot] + 1
        if generation > 0x7FFFFFFF:
            raise RuntimeError(f"{self.transport_name} pool slot generation exhausted")
        self._slot_generations[slot] = generation
        ready_byte_offset = slot * self.control_words_per_slot * CONTROL_WORD_BYTES
        lease = PoolLease(
            start=start,
            end=start + allocation_bytes,
            nbytes=nbytes,
            slot=slot,
            generation=generation,
            ready_byte_offset=ready_byte_offset,
            ack_byte_offset=ready_byte_offset + CONTROL_WORD_BYTES,
        )
        self._occupied[slot] = lease
        return lease

    def _release_locked(self, lease: PoolLease) -> None:
        active_lease = self._occupied.get(lease.slot)
        if active_lease != lease:
            raise RuntimeError(
                f"Cannot release inactive {self.transport_name} pool lease "
                f"(slot={lease.slot}, generation={lease.generation})"
            )
        del self._occupied[lease.slot]
        self._available_slots.append(lease.slot)
        self._available_ranges.append((lease.start, lease.end))

    def _merge_ranges_locked(self) -> None:
        merged = []
        for start, end in sorted(self._available_ranges):
            if merged and merged[-1][1] == start:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        self._available_ranges = merged

    def _recycle_ready_leases_locked(self) -> None:
        if not self._occupied:
            return
        leases = list(self._occupied.values())
        slot_indices = torch.tensor(
            [lease.slot for lease in leases],
            dtype=torch.long,
            device=f"cuda:{self.device_id}",
        )
        expected = torch.tensor(
            [lease.generation for lease in leases],
            dtype=torch.int32,
            device=f"cuda:{self.device_id}",
        ).unsqueeze(1)
        completed = (
            (self._control_words.index_select(0, slot_indices) == expected)
            .all(dim=1)
            .cpu()
            .tolist()
        )
        for lease, is_complete in zip(leases, completed):
            if is_complete:
                self._release_locked(lease)
        self._merge_ranges_locked()

    def _recycle_loop(self) -> None:
        torch.cuda.set_device(self.device_id)
        while not self._recycler_stop_event.is_set():
            try:
                with self._lock, torch.cuda.device(self.device_id):
                    self._recycle_ready_leases_locked()
            except Exception:
                logger.warning(
                    "%s multimodal pool recycle failed",
                    self.transport_name,
                    exc_info=True,
                )
            self._recycler_stop_event.wait(self._recycle_interval)

    def copy_tensor(
        self, tensor: torch.Tensor
    ) -> tuple[Optional[PoolLease], Optional[torch.Tensor]]:
        if not tensor.is_cuda:
            raise ValueError(f"{self.transport_name} requires a CUDA tensor")
        source = tensor.contiguous()
        nbytes = source.numel() * source.element_size()
        if nbytes == 0:
            raise ValueError(f"{self.transport_name} cannot transport an empty tensor")
        with self._lock:
            lease = self._allocate_locked(nbytes)
        if lease is None:
            return None, None

        try:
            with torch.cuda.device(self.device_id):
                destination = self.byte_tensor[lease.start : lease.start + lease.nbytes]
                destination.copy_(
                    source.view(torch.uint8).reshape(-1), non_blocking=True
                )
                stream_write_value32(
                    self.device_id,
                    self.base_address + lease.ready_byte_offset,
                    lease.generation,
                    self.transport_name,
                )
        except Exception:
            with self._lock:
                self._release_locked(lease)
                self._merge_ranges_locked()
            raise
        return lease, destination

    def copy_lease_to_host(
        self, *, start: int, nbytes: int, ready_byte_offset: int, generation: int
    ) -> torch.Tensor:
        """Copy a lease's bytes to host once its producer copy has landed."""
        # torch.cuda.device() does not bind a context in a new thread,
        # and the driver wait below needs one.
        torch.cuda.set_device(self.device_id)
        stream_wait_value32(
            self.device_id,
            self.base_address + ready_byte_offset,
            generation,
            self.transport_name,
        )
        return self.byte_tensor[start : start + nbytes].to("cpu", copy=True)

    def cancel_lease(
        self,
        *,
        ready_byte_offset: int,
        ack_byte_offset: int,
        generation: int,
    ) -> None:
        """Acknowledge every consumer for a lease that was not dispatched."""
        slot_stride = self.control_words_per_slot * CONTROL_WORD_BYTES
        if (
            ready_byte_offset % slot_stride != 0
            or ack_byte_offset != ready_byte_offset + CONTROL_WORD_BYTES
        ):
            raise RuntimeError(f"Invalid {self.transport_name} pool lease offsets")
        slot = ready_byte_offset // slot_stride

        with self._lock:
            lease = self._occupied.get(slot)
            if (
                lease is None
                or lease.generation != generation
                or lease.ready_byte_offset != ready_byte_offset
                or lease.ack_byte_offset != ack_byte_offset
            ):
                raise InactivePoolLeaseError(
                    f"Cannot cancel inactive {self.transport_name} pool lease "
                    f"(slot={slot}, generation={generation})"
                )

            with torch.cuda.device(self.device_id):
                stream_wait_value32(
                    self.device_id,
                    self.base_address + ready_byte_offset,
                    generation,
                    self.transport_name,
                )
                for rank in range(self.consumer_count):
                    stream_write_value32(
                        self.device_id,
                        self.base_address + ack_byte_offset + rank * CONTROL_WORD_BYTES,
                        generation,
                        self.transport_name,
                    )

    def shutdown(self) -> None:
        self._recycler_stop_event.set()
        if self._recycle_thread.is_alive():
            self._recycle_thread.join()
