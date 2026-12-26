"""Shared stream-ordered lifecycle for GPU and NPU multimodal feature pools."""

import logging
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch

from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import get_device_module, is_npu

logger = logging.getLogger(__name__)

_is_npu = is_npu()

# CANN's aclrtValueWrite/aclrtValueWait have a 64-bit effective width and
# require 8-byte-aligned device addresses; the CUDA driver value ops the pool
# uses are 32-bit.
CONTROL_WORD_BYTES = 8 if _is_npu else 4
CONTROL_WORD_DTYPE = torch.int64 if _is_npu else torch.int32
_DEVICE_TYPE = "npu" if _is_npu else "cuda"
DATA_ALIGNMENT = 256
DEFAULT_MAX_INFLIGHT_SLICES = 4096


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


@lru_cache(maxsize=1)
def _driver_modules():
    from cuda.bindings import driver as cuda

    from sglang.srt.utils.cuda_vmm_utils import check_drv

    return cuda, check_drv


def _acl_module():
    import acl

    return acl


def stream_wait_value(
    device_id: int, address: int, value: int, transport_name: str
) -> None:
    """Enqueue a stream-ordered wait until the pool word at ``address`` reaches ``value``.

    NPU: producer-local addresses only (A5 CANN rejects value ops on
    IPC-imported memory); consumers never wait, the producer fence orders
    their reads instead.
    """
    if _is_npu:
        acl = _acl_module()
        stream = get_device_module().current_stream(device_id).npu_stream
        ret = acl.rt.value_wait(address, value, 0, stream)
        if ret != 0:
            raise RuntimeError(
                f"acl.rt.value_wait failed (ret={ret}, mm {transport_name})"
            )
        return
    cuda, check_drv = _driver_modules()
    stream = torch.cuda.current_stream(device_id)
    check_drv(
        cuda.cuStreamWaitValue32(stream.cuda_stream, address, value, 0),
        f"cuStreamWaitValue32(mm {transport_name})",
    )


def stream_write_value(
    device_id: int, address: int, value: int, transport_name: str
) -> None:
    """Enqueue a stream-ordered write of ``value`` to the pool word at ``address``.

    NPU: producer-local addresses only; consumers acknowledge through the
    imported pool view with a plain kernel write instead.
    """
    if _is_npu:
        acl = _acl_module()
        stream = get_device_module().current_stream(device_id).npu_stream
        ret = acl.rt.value_write(address, value, 0, stream)
        if ret != 0:
            raise RuntimeError(
                f"acl.rt.value_write failed (ret={ret}, mm {transport_name})"
            )
        return
    cuda, check_drv = _driver_modules()
    stream = torch.cuda.current_stream(device_id)
    check_drv(
        cuda.cuStreamWriteValue32(stream.cuda_stream, address, value, 0),
        f"cuStreamWriteValue32(mm {transport_name})",
    )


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

    def _wait_until_ready(self, base_address: int, device_id: int) -> None:
        if _is_npu:
            # The producer fence made the bytes complete before the proxy was
            # dispatched; aclrtValueWait cannot check that on an imported
            # address anyway.
            logger.debug(
                "%s producer fence replaces the ready wait (generation=%d)",
                self.transport_name,
                self.generation,
            )
            return
        stream_wait_value(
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
        *,
        pool_bytes: Optional[torch.Tensor] = None,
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

        if _is_npu:
            # aclrtValueWrite rejects the imported address: acknowledge with a
            # plain stream-ordered kernel write instead.
            if pool_bytes is None:
                raise RuntimeError(
                    f"{self.transport_name} acknowledgement requires the "
                    "imported pool bytes view on NPU"
                )
            first_rank = min(consumer_ranks)
            word_count = len(consumer_ranks)
            start = self.ack_byte_offset + first_rank * CONTROL_WORD_BYTES
            ack_words = pool_bytes[
                start : start + word_count * CONTROL_WORD_BYTES
            ].view(CONTROL_WORD_DTYPE)
            ack_words.fill_(self.generation)
            self._consumer_acknowledged = True
            return

        for rank in consumer_ranks:
            stream_write_value(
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
    """Bounded device pool with generation-safe producer/consumer leases."""

    # class defaults keep __new__-constructed unit test stubs free of getattr checks
    _recycle_stream: Optional[object] = None
    _control_words_host: Optional[torch.Tensor] = None
    _recycle_lock: Optional[threading.Lock] = None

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
            byte_tensor.device.type != _DEVICE_TYPE
            or byte_tensor.device.index != device_id
            or byte_tensor.dtype != torch.uint8
            or not byte_tensor.is_contiguous()
            or byte_tensor.numel() < memory_size
        ):
            raise ValueError(
                "byte_tensor must be a sufficiently large contiguous uint8 tensor "
                f"on {_DEVICE_TYPE}:{device_id}"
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
            .view(CONTROL_WORD_DTYPE)
            .view(max_inflight_slices, self.control_words_per_slot)
        )
        self._control_words.zero_()
        get_device_module().synchronize(device_id)

        self._available_ranges = [(self.data_start, memory_size)]
        self._available_slots = list(reversed(range(max_inflight_slices)))
        self._slot_generations = [0] * max_inflight_slices
        self._occupied: dict[int, PoolLease] = {}
        # NPU only: streams that carried pool copies since the last dispatch
        # fence, keyed by raw stream handle.
        self._copy_streams: dict[int, object] = {}
        self._lock = threading.Lock()
        # strictly ordered outside self._lock so CUDA polling never blocks allocators
        self._recycle_lock = threading.Lock()
        # dedicated stream + pinned mirror avoid default-stream barriers and GPU kernels
        self._recycle_stream = get_device_module().Stream(device=device_id)
        self._control_words_host = torch.empty(
            (max_inflight_slices, self.control_words_per_slot),
            dtype=CONTROL_WORD_DTYPE,
            pin_memory=True,
        )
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
        row_count = max(lease.slot for lease in leases) + 1
        words = (
            self._control_words[:row_count].cpu().numpy()
            if self._control_words.device.type != "cpu"
            else self._control_words[:row_count].numpy()
        )
        released = False
        for lease in leases:
            if bool((words[lease.slot] == lease.generation).all()):
                self._release_locked(lease)
                released = True
        if released:
            self._merge_ranges_locked()

    def _recycle_ready_leases(self) -> None:
        """Poll control words via copy-engine DMA off self._lock and the default stream."""
        if self._recycle_lock is None or self._recycle_stream is None:
            with self._lock:
                self._recycle_ready_leases_locked()
            return

        with self._recycle_lock:
            # 1. snapshot active leases briefly under allocator lock
            with self._lock:
                if not self._occupied:
                    return
                leases = tuple(self._occupied.values())

            # 2. DMA active control-word prefix to pinned host without launching GPU kernels
            row_count = max(lease.slot for lease in leases) + 1
            host_view = self._control_words_host[:row_count]
            with (
                get_device_module().device(self.device_id),
                get_device_module().stream(self._recycle_stream),
            ):
                host_view.copy_(self._control_words[:row_count], non_blocking=True)
                self._recycle_stream.synchronize()

            words = host_view.numpy()
            completed = [
                lease
                for lease in leases
                if bool((words[lease.slot] == lease.generation).all())
            ]
            if not completed:
                return

            # 3. release only leases still occupying their slot at the same generation
            with self._lock:
                released = False
                for lease in completed:
                    if self._occupied.get(lease.slot) == lease:
                        self._release_locked(lease)
                        released = True
                if released:
                    self._merge_ranges_locked()

    def _recycle_loop(self) -> None:
        get_device_module().set_device(self.device_id)
        while not self._recycler_stop_event.is_set():
            try:
                self._recycle_ready_leases()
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
        if tensor.device.type != _DEVICE_TYPE:
            raise ValueError(
                f"{self.transport_name} requires a tensor on {_DEVICE_TYPE}"
            )
        source = tensor.contiguous()
        nbytes = source.numel() * source.element_size()
        if nbytes == 0:
            raise ValueError(f"{self.transport_name} cannot transport an empty tensor")
        with self._lock:
            lease = self._allocate_locked(nbytes)
        if lease is None:
            return None, None

        try:
            with get_device_module().device(self.device_id):
                destination = self.byte_tensor[lease.start : lease.start + lease.nbytes]
                destination.copy_(
                    source.view(torch.uint8).reshape(-1), non_blocking=True
                )
                stream_write_value(
                    self.device_id,
                    self.base_address + lease.ready_byte_offset,
                    lease.generation,
                    self.transport_name,
                )
                if _is_npu:
                    # NPU consumers never wait on the ready word: the dispatch
                    # fence drains this stream before proxies leave instead.
                    stream = get_device_module().current_stream(self.device_id)
                    with self._lock:
                        self._copy_streams[stream.npu_stream] = stream
        except Exception:
            if _is_npu:
                # copy_() may still be in flight; drain it before lease reuse.
                with get_device_module().device(self.device_id):
                    get_device_module().current_stream(self.device_id).synchronize()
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
        get_device_module().set_device(self.device_id)
        stream_wait_value(
            self.device_id,
            self.base_address + ready_byte_offset,
            generation,
            self.transport_name,
        )
        return self.byte_tensor[start : start + nbytes].to("cpu", copy=True)

    def fence_for_dispatch(self) -> None:
        """Make every pool copy issued so far complete before proxies ship.

        A5 (950PR/DT) CANN rejects value ops on IPC-imported addresses, so
        NPU consumers issue none: this producer fence guarantees the bytes
        are complete once a proxy is received. A no-op on CUDA, where the
        consumer-side ready/ack value protocol orders everything.
        """
        if not _is_npu:
            return
        # Drain under the pool lock: a concurrent copy_tensor blocks on the
        # lock to record its stream and is therefore covered by a later fence,
        # and the clear only runs after every synchronize succeeded, so a
        # failed drain keeps the streams tracked for the caller's rollback.
        with self._lock:
            for stream in self._copy_streams.values():
                stream.synchronize()
            self._copy_streams.clear()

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

            with get_device_module().device(self.device_id):
                stream_wait_value(
                    self.device_id,
                    self.base_address + ready_byte_offset,
                    generation,
                    self.transport_name,
                )
                for rank in range(self.consumer_count):
                    stream_write_value(
                        self.device_id,
                        self.base_address + ack_byte_offset + rank * CONTROL_WORD_BYTES,
                        generation,
                        self.transport_name,
                    )

    def shutdown(self) -> None:
        self._recycler_stop_event.set()
        if self._recycle_thread.is_alive():
            self._recycle_thread.join()
