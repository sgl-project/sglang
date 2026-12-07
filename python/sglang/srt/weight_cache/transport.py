# SPDX-License-Identifier: Apache-2.0
"""Pluggable tensor transport backends for weight_cache."""

from __future__ import annotations

import array
import hashlib
import logging
import os
import socket
import struct
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch

from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import MultiprocessingSerializer, is_hip, is_npu, is_xpu
from sglang.srt.utils.device import tensor_from_pointer

from .protocol import UnsupportedQuantForIPCError, hash_quant_config, send_msg
from .vmm_driver import CudaVmmDriver, HipVmmDriver, XpuVmmDriver
from .vmm_layout import (
    LAYOUT_VERSION,
    check_layout_device,
    check_layout_version,
    pack_slot,
    plan_vmm_pack,
    validate_vmm_layout,
    view_from_entry,
)

logger = logging.getLogger(__name__)

AUTO_BACKEND = "auto"
TORCH_IPC_BACKEND = "torch_ipc"
VMM_FD_BACKEND = "vmm_fd"

# vmm_fd packs the daemon's storages into allocations of at most this size; a
# slot larger than that (one storage, or overlapping storages that share one)
# gets an allocation of its own. Packing fills one allocation at a time, then
# drops its references to the originals it copied and calls empty_cache(). The
# caching allocator returns memory only in whole segments, and a segment can
# also hold storages that a later allocation packs or other tensors that are
# still alive, so some copied originals stay reserved until the rest of their
# segment is freed. The extra memory needed while packing is the allocation
# being filled, up to about max(this cap, the largest slot), plus those
# originals.
#
# The cap trades that transient against attach time: on every fetch, each
# allocation is exported by the daemon, then received, imported and mapped by
# the engine. A smaller cap tends to mean more allocations and a slower
# attach, a larger cap a larger packing transient. 1 GiB sits in between.
VMM_FD_MAX_ALLOC_BYTES = 1 << 30

_FD_INDEX_STRUCT = struct.Struct("<Q")

# Receive fds with close-on-exec set, so that a program another thread execs
# while they are open does not inherit them (Linux only).
_RECV_FD_FLAGS = getattr(socket, "MSG_CMSG_CLOEXEC", 0)


def _send_fd(sock: socket.socket, fd: int, index: int) -> None:
    payload = _FD_INDEX_STRUCT.pack(index)
    fds = array.array("i", [int(fd)])
    sent = sock.sendmsg(
        [payload], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds.tobytes())]
    )
    if sent != len(payload):
        raise RuntimeError(f"sendmsg sent {sent} bytes, expected {len(payload)}")


def _recv_fd(sock: socket.socket) -> Tuple[int, int]:
    fd_item_size = array.array("i").itemsize
    data, ancdata, msg_flags, _ = sock.recvmsg(
        _FD_INDEX_STRUCT.size, socket.CMSG_SPACE(fd_item_size), _RECV_FD_FLAGS
    )
    # The kernel has already installed every fd in this message in our process,
    # so take them all before any check: each error below must close them.
    fds = array.array("i")
    for level, cmsg_type, cmsg_data in ancdata:
        if level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            fds.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fd_item_size)])
    try:
        if msg_flags & socket.MSG_CTRUNC:
            raise RuntimeError(
                "fd message truncated: more ancillary data than one fd was sent"
            )
        # A stream socket may return the header in pieces; the fd arrives with
        # the first piece.
        while 0 < len(data) < _FD_INDEX_STRUCT.size:
            more = sock.recv(_FD_INDEX_STRUCT.size - len(data))
            if not more:
                break
            data += more
        if len(data) != _FD_INDEX_STRUCT.size:
            raise RuntimeError(
                f"received truncated fd header: {len(data)} < {_FD_INDEX_STRUCT.size}"
            )
        if len(fds) != 1:
            raise RuntimeError(f"expected one fd, got {len(fds)}")
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise
    return int(_FD_INDEX_STRUCT.unpack(data)[0]), int(fds[0])


def send_fds(sock: socket.socket, fds: Sequence[int]) -> None:
    """Send ``fds`` in order, one SCM_RIGHTS message each. The caller keeps
    (and must close) its own copies."""
    for index, fd in enumerate(fds):
        _send_fd(sock, fd, index)


def recv_fds(sock: socket.socket, count: int) -> List[int]:
    """Receive ``count`` fds sent by ``send_fds``, in order. On any error every
    fd received so far is closed before the exception propagates."""
    fds: List[int] = []
    try:
        for expected in range(count):
            index, fd = _recv_fd(sock)
            fds.append(fd)
            if index != expected:
                raise RuntimeError(f"received fd #{index}, expected #{expected}")
        return fds
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise


def _prefix_offsets(sizes: Sequence[int]) -> List[int]:
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += size
    return offsets


class WeightCacheTransportBackend(ABC):
    name: str

    @abstractmethod
    def prepare_export(
        self, state_tensors: MutableMapping[str, Tuple[torch.Tensor, bool]]
    ) -> Dict[str, Dict[str, Any]]:
        """Prepare daemon-side entries; the backend may consume the mapping."""

    @abstractmethod
    def send_fetch_state_response(
        self,
        conn: socket.socket,
        *,
        config: Dict[str, Any],
        entries: Dict[str, Dict[str, Any]],
        pid: int,
        preloaded_weights_bytes: int = 0,
    ) -> None:
        """Send a successful fetch_state response."""

    @abstractmethod
    def recv_fetch_state_response(
        self, sock: socket.socket, result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Client-side receive hook after recv_msg."""

    @abstractmethod
    def import_tensor(self, entry: Dict[str, Any]) -> torch.Tensor:
        """Import a single tensor from one entry."""

    def close(self) -> None:
        """Release what the backend mapped or exported. Idempotent."""

    def registerable_region(self, address: int, nbytes: int) -> Tuple[int, int]:
        """The device range to register so ``[address, address + nbytes)`` is covered.

        An RDMA engine (Mooncake's Transfer Engine, for one) cannot register an
        arbitrary sub-range: it needs the owning allocation, both because tiny
        fragmented registrations are mishandled and because registering the
        whole owning region deduplicates aliased weights for free.

        Who owns a weight's memory depends on the transport, which is why this
        is a backend method rather than a free function:

        - ``torch_ipc`` exports tensors the caching allocator owns, so the
          answer is the allocator *segment* containing the address -- the
          underlying device allocation, not the block suballocated out of it,
          since block granularity is exactly the fragmentation named above.
          That is this default.
        - ``vmm_fd`` copies weights into its own driver allocations, which are
          deliberately *outside* the caching allocator, so the allocator
          snapshot does not cover them at all and this default would
          (correctly) refuse. ``VmmFdTransportBackend`` overrides it.

        Returns ``(base, size)``. Raises ``ValueError`` if nothing owns the
        range, which is a real error: registering memory the engine does not own
        would hand an RDMA peer an address that may be unmapped.
        """
        if nbytes <= 0:
            raise ValueError(f"nbytes must be positive, got {nbytes}")
        end = address + nbytes
        for segment in current_platform.memory_snapshot():
            for block in segment.get("blocks", ()):
                base = block.get("address")
                size = block.get("size")
                if not (
                    type(base) is int
                    and type(size) is int
                    and base >= 0
                    and size > 0
                    and block.get("state") == "active_allocated"
                    and base <= address
                    and end <= base + size
                ):
                    continue
                # Register the whole owning segment -- the allocator's
                # underlying device allocation -- rather than the block. Blocks
                # are suballocations, so block-granular registration is the
                # "many tiny fragmented registrations" case that an RDMA engine
                # can accept and then mishandle, and it would stop aliased
                # weights from sharing one registration.
                segment_base = segment.get("address")
                segment_size = segment.get("total_size")
                if (
                    type(segment_base) is int
                    and type(segment_size) is int
                    and segment_base >= 0
                    and segment_size > 0
                    and segment_base <= address
                    and end <= segment_base + segment_size
                ):
                    return (segment_base, segment_size)
                # A snapshot without usable segment bounds still has the block,
                # which is correct if coarser-grained deduplication is lost.
                return (base, size)
        raise ValueError(
            f"{self.name}: no active allocation owns [{address}, {end}); the "
            f"range is not registerable through this transport"
        )

    def export_region(self, address: int, nbytes: int) -> Tuple[int, int, int]:
        """Export the allocation owning ``[address, address + nbytes)``.

        Returns ``(fd, base, size)``; the fd becomes the caller's to close. The
        peer transfer path wants one allocation rather than the whole packed
        layout, which is what makes this narrower than
        ``send_fetch_state_response``.

        Only a transport whose memory the driver can hand out as a POSIX file
        descriptor can answer this. torch_ipc cannot: a CUDA IPC handle is
        bound to the exporting process and is not a descriptor, which is why
        this is not a hard requirement of the base class.
        """
        raise NotImplementedError(
            f"{self.name} cannot export an allocation as a file descriptor, so "
            f"it cannot serve a peer daemon. Run the daemons with "
            f"--weight-cache-transport vmm_fd."
        )


def _vmm_driver():
    """The POSIX-fd VMM driver for the active device.

    Selected here rather than per-platform subclasses: the packing, fd framing
    and layout are device-neutral, and only the handful of driver calls differ.
    """
    if is_hip():
        return HipVmmDriver()
    if is_xpu():
        return XpuVmmDriver()
    if not current_platform.is_cuda_alike():
        # Otherwise this would go on to load the CUDA driver on a device that
        # has none, and fail with ctypes noise instead of the reason.
        raise RuntimeError(
            f"[weight_cache] The vmm_fd transport has no implementation for "
            f"{current_platform.device_type!r}: it needs CUDA VMM, HIP VMM or "
            f"Level Zero VMM. Use --weight-cache-transport torch_ipc."
        )
    return CudaVmmDriver()


def _check_npu_zero_copy(
    state_tensors: MutableMapping[str, Tuple[torch.Tensor, bool]],
) -> None:
    # torch_npu must be imported before the first ForkingPickler dump of an
    # NPU tensor so its reducer is registered; otherwise the tensor falls
    # back to a CPU copy instead of zero-copy IPC. Probe once and warn (rather
    # than error) if zero-copy is unavailable, so weight caching still works
    # by copying the weights through the CPU.
    import torch.multiprocessing.reductions as _reductions
    import torch_npu  # noqa: F401

    first = next(iter(state_tensors.values()), None)
    if first is not None:
        rebuild_fn, _ = _reductions.reduce_tensor(first[0].data)
        if getattr(rebuild_fn, "__name__", None) != "rebuild_npu_tensor":
            logger.warning(
                "NPU weight-cache zero-copy IPC is unavailable: tensor "
                "reduced to %r instead of torch_npu's rebuild_npu_tensor; "
                "falling back to a CPU copy. Zero-copy requires Ascend HDK "
                ">= 25.3.RC1 and CANN >= 8.3.RC1, and is unsupported on "
                "Ascend 950DT.",
                rebuild_fn,
            )


class TorchIpcTransportBackend(WeightCacheTransportBackend):
    name = TORCH_IPC_BACKEND

    def prepare_export(
        self, state_tensors: MutableMapping[str, Tuple[torch.Tensor, bool]]
    ) -> Dict[str, Dict[str, Any]]:
        if is_npu():
            _check_npu_zero_copy(state_tensors)
        entries: Dict[str, Dict[str, Any]] = {}
        for name, (tensor, is_param) in state_tensors.items():
            entries[name] = {
                "handle": MultiprocessingSerializer.serialize(
                    tensor.data, output_str=True
                ),
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "is_param": is_param,
            }
        return entries

    def send_fetch_state_response(
        self,
        conn: socket.socket,
        *,
        config: Dict[str, Any],
        entries: Dict[str, Dict[str, Any]],
        pid: int,
        preloaded_weights_bytes: int = 0,
    ) -> None:
        send_msg(
            conn,
            {
                "status": "ok",
                "config": config,
                "entries": entries,
                "pid": pid,
                "transport_backend": self.name,
                "preloaded_weights_bytes": preloaded_weights_bytes,
            },
        )

    def recv_fetch_state_response(
        self, sock: socket.socket, result: Dict[str, Any]
    ) -> Dict[str, Any]:
        return result

    def import_tensor(self, entry: Dict[str, Any]) -> torch.Tensor:
        return MultiprocessingSerializer.deserialize(entry["handle"])


class VmmFdTransportBackend(WeightCacheTransportBackend):
    """Share weights as device VMM allocations passed as POSIX file descriptors.

    Daemon (``for_export`` + ``prepare_export``): copy every storage into a
    few large device-local allocations that can be exported as POSIX fds
    (layout in ``vmm_layout``), dropping its reference to each original once
    it is copied. Each ``fetch_state`` gets the layout, then one freshly
    exported fd per allocation over ``SCM_RIGHTS``.

    Engine (``recv_fetch_state_response`` + ``import_tensor``): reserve one
    virtual address range, import and map every allocation into it, and build
    the tensors on top. The driver frees an allocation only after all
    of its mappings and handles are released, so the engine's mappings keep
    its weights valid even if the daemon exits. ``close`` unmaps them and
    frees the address range; the IPC loader calls it only when a load fails,
    since the tensors of a loaded model do not own the mappings (they stay
    until the process exits).
    """

    name = VMM_FD_BACKEND

    def __init__(
        self,
        *,
        device: Optional[torch.device] = None,
        prop: Any = None,
        granularity: int = 0,
        max_alloc_bytes: int = VMM_FD_MAX_ALLOC_BYTES,
    ):
        self._driver = _vmm_driver()
        # Daemon-side allocation parameters, filled in by for_export().
        self._device = device
        self._prop = prop
        self._granularity = granularity
        self._max_alloc_bytes = max_alloc_bytes
        self._reservation = None  # VmmReservation holding every allocation
        self._handles: List[Any] = []  # daemon: retained handles to export
        self._alloc_sizes: List[int] = []
        self._alloc_offsets: List[int] = []  # allocation starts in the reservation
        # Engine: one storage per slot, so aliases share it.
        self._storages: Dict[Tuple[int, int, int], torch.UntypedStorage] = {}
        self.exported_bytes = 0

    @property
    def _device_index(self) -> int:
        """The index of the device these allocations live on.

        ``torch.device("cuda")`` carries no index and means "the current
        device", which the platform and driver calls cannot be handed as None.
        """
        if self._device is not None and self._device.index is not None:
            return self._device.index
        return torch.accelerator.current_device_index()

    @property
    def num_allocations(self) -> int:
        """Allocations packed (daemon) or mapped (engine)."""
        return len(self._alloc_sizes)

    def registerable_region(self, address: int, nbytes: int) -> Tuple[int, int]:
        """The packed allocation containing ``address``.

        These allocations come from the device driver directly, not the caching
        allocator, so the base implementation's snapshot walk cannot see them.
        Returns the one allocation that owns the range -- never the whole
        reservation, which spans several independently mapped allocations and
        whose gaps may be unmapped.
        """
        if nbytes <= 0:
            raise ValueError(f"nbytes must be positive, got {nbytes}")
        if self._reservation is None:
            raise ValueError(f"{self.name}: nothing is mapped yet")
        end = address + nbytes
        base = self._reservation.base
        for offset, size in zip(self._alloc_offsets, self._alloc_sizes):
            alloc_base = base + offset
            if alloc_base <= address and end <= alloc_base + size:
                return (alloc_base, size)
        raise ValueError(
            f"{self.name}: no mapped allocation owns [{address}, {end}); "
            f"reservation starts at {base} with {self.num_allocations} "
            f"allocation(s)"
        )

    def export_region(self, address: int, nbytes: int) -> Tuple[int, int, int]:
        """Export the packed allocation that owns this range. See the base."""
        base, size = self.registerable_region(address, nbytes)
        offset = base - self._reservation.base
        try:
            alloc_index = self._alloc_offsets.index(offset)
        except ValueError:
            raise ValueError(
                f"{self.name}: no allocation starts at offset {offset}"
            ) from None
        if alloc_index >= len(self._handles):
            # Only the packing side retains handles. An engine's imported
            # mappings cannot be exported onward: Level Zero and CUDA both
            # hand out descriptors for allocations this process created.
            raise ValueError(
                f"{self.name}: allocation {alloc_index} has no retained handle, "
                f"so this process cannot export it. Only the daemon that packed "
                f"an allocation can serve it to a peer."
            )
        return (self._driver.export_fd(self._handles[alloc_index]), base, size)

    def export_entry(self, entry: Mapping[str, Any]) -> Tuple[int, int, int]:
        """Export the allocation holding ``entry``'s storage.

        Returns ``(fd, allocation_size, offset_in_allocation)``, which is what a
        peer needs to map this one allocation and find the storage inside it.
        The address arithmetic lives here because only the backend knows where
        its reservation and allocations are.
        """
        if self._reservation is None:
            raise ValueError(f"{self.name}: nothing is exported yet")
        alloc_index = entry["alloc_index"]
        if not 0 <= alloc_index < len(self._alloc_offsets):
            raise ValueError(
                f"{self.name}: entry names allocation {alloc_index}, which this "
                f"backend does not have"
            )
        address = (
            self._reservation.base
            + self._alloc_offsets[alloc_index]
            + entry["offset"]
        )
        fd, alloc_base, alloc_size = self.export_region(
            address, entry["storage_nbytes"]
        )
        return (fd, alloc_size, address - alloc_base)

    @classmethod
    def for_peer_import(cls, fd: int, size: int) -> VmmFdTransportBackend:
        """Map one allocation received from a peer daemon as a POSIX fd.

        The engine path maps a whole layout; a peer fetch wants a single
        allocation, so the imported allocation is index 0 of this backend and a
        caller rewrites the entry's ``alloc_index`` accordingly. Mapping,
        lifetime and ``mapping_holds_reference`` are the shared ones, so a peer
        import is not a second implementation of any of that.
        """
        backend = cls()
        backend._map_imported([fd], [size])
        return backend

    @classmethod
    def for_export(cls, device_id: int) -> VmmFdTransportBackend:
        """Daemon-side backend for ``device_id``.

        Creates and exports one granule as a probe, so a GPU or driver that
        cannot share POSIX-fd VMM memory fails before the model is loaded.
        """
        backend = cls(device=current_platform.get_device(device_id))
        driver = backend._driver
        backend._prop = driver.prop(device_id)
        backend._granularity = driver.granularity(backend._prop)
        handle = driver.create(backend._granularity, backend._prop)
        try:
            os.close(driver.export_fd(handle))
        finally:
            driver.release(handle)
        return backend

    def prepare_export(
        self, state_tensors: MutableMapping[str, Tuple[torch.Tensor, bool]]
    ) -> Dict[str, Dict[str, Any]]:
        """Pack ``state_tensors`` into exportable allocations.

        Consumes the source mapping; each slot retains its source storages until
        copied. The caller releases the model and other source owners first so
        copied originals can be reclaimed before the next allocation. Partial
        packing failures leave the daemon unusable and it exits.
        """
        if self._reservation is not None:
            raise RuntimeError("vmm_fd state was already exported")
        tic = time.perf_counter()
        plan = plan_vmm_pack(
            state_tensors,
            device=self._device,
            granularity=self._granularity,
            max_alloc_bytes=self._max_alloc_bytes,
        )
        state_tensors.clear()
        if not plan.alloc_sizes:
            return plan.entries
        # Hand back what torch still caches (e.g. from the released model), so
        # that the free memory read here is what the first allocation can use.
        current_platform.empty_cache()
        free_bytes, _ = current_platform.get_available_memory(self._device_index)
        self._log_pack_plan(plan, free_bytes)

        offsets = _prefix_offsets(plan.alloc_sizes)
        self._reservation = self._driver.reserve(
            sum(plan.alloc_sizes),
            self._prop,
            self._device_index,
            self._granularity,
        )
        slots_by_alloc = [[] for _ in plan.alloc_sizes]
        for slot in plan.slots:
            slots_by_alloc[slot.alloc_index].append(slot)
        for alloc_index, size in enumerate(plan.alloc_sizes):
            slots = slots_by_alloc[alloc_index]
            self._driver.prepare_allocation(self._device, size, slots)
            self._handles.append(
                self._reservation.map(offsets[alloc_index], size, retain_handle=True)
            )
            alloc_base = self._reservation.base + offsets[alloc_index]
            for slot in slots:
                dst = tensor_from_pointer(
                    alloc_base + slot.offset,
                    slot.nbytes,
                    device_id=self._device_index,
                )
                pack_slot(slot, dst)
            # Wait for the copies, then hand the replaced originals back to
            # the driver so that they can back the next allocation.
            current_platform.synchronize()
            current_platform.empty_cache()

        self._alloc_sizes = list(plan.alloc_sizes)
        self._alloc_offsets = offsets
        self.exported_bytes = sum(plan.alloc_sizes)
        logger.info(
            "[weight_cache] vmm_fd: packed %d tensors (%d storages) into %d "
            "allocation(s), %.2f GiB, in %.2fs",
            len(plan.entries),
            len(plan.slots),
            self.num_allocations,
            self.exported_bytes / (1 << 30),
            time.perf_counter() - tic,
        )
        return plan.entries

    def _log_pack_plan(self, plan, free_bytes: int) -> None:
        """Log the sizes ``plan`` will allocate and the free device memory,
        before anything is allocated or copied.

        Free memory below the largest allocation only gets a warning: packing
        returns originals to the driver as it copies them, so the free memory
        before packing is not the exact need, and an allocation that does not
        fit makes cuMemCreate fail before any engine attaches.
        """
        largest = max(plan.slots, key=lambda slot: slot.nbytes)
        slot_key = (largest.alloc_index, largest.offset, largest.nbytes)
        name = next(
            (
                name
                for name, entry in plan.entries.items()
                if (entry["alloc_index"], entry["offset"], entry["storage_nbytes"])
                == slot_key
            ),
            None,
        )
        largest_alloc = max(plan.alloc_sizes)
        logger.info(
            "[weight_cache] vmm_fd: pack plan: %d slot(s) in %d allocation(s), "
            "cap %d bytes, largest slot %d bytes%s, largest allocation %d bytes, "
            "%d bytes in total, %d bytes free",
            len(plan.slots),
            len(plan.alloc_sizes),
            self._max_alloc_bytes,
            largest.nbytes,
            f" ({name})" if name is not None else "",
            largest_alloc,
            sum(plan.alloc_sizes),
            free_bytes,
        )
        if free_bytes < largest_alloc:
            logger.warning(
                "[weight_cache] vmm_fd: %d bytes of device memory are free, less "
                "than the largest allocation (%d bytes); packing may not have "
                "enough memory.",
                free_bytes,
                largest_alloc,
            )

    def _export_fds(self) -> List[int]:
        """Export a fresh POSIX fd per allocation; the caller closes them."""
        fds: List[int] = []
        try:
            for handle in self._handles:
                fds.append(self._driver.export_fd(handle))
        except BaseException:
            for fd in fds:
                os.close(fd)
            raise
        return fds

    def send_fetch_state_response(
        self,
        conn: socket.socket,
        *,
        config: Dict[str, Any],
        entries: Dict[str, Dict[str, Any]],
        pid: int,
        preloaded_weights_bytes: int = 0,
    ) -> None:
        response = {
            "status": "ok",
            "config": config,
            "entries": entries,
            "pid": pid,
            "transport_backend": self.name,
            "preloaded_weights_bytes": preloaded_weights_bytes,
            "allocation_sizes": list(self._alloc_sizes),
            "layout_version": LAYOUT_VERSION,
            # A packed layout is only mappable by the same device class: the
            # handles and the page size are the driver's, not portable.
            "device_type": current_platform.device_type,
        }
        fds = self._export_fds()
        try:
            send_msg(conn, response)
            send_fds(conn, fds)
        finally:
            for fd in fds:
                os.close(fd)

    def recv_fetch_state_response(
        self, sock: socket.socket, result: Dict[str, Any]
    ) -> Dict[str, Any]:
        sizes = result.get("allocation_sizes")
        # Reject a bad layout before reading any fd. Closing the socket makes
        # the kernel drop the fds still queued on it.
        # A daemon that predates either field sends neither, and is read as
        # version 1 on this device.
        check_layout_version(result.get("layout_version"))
        check_layout_device(result.get("device_type"), current_platform.device_type)
        validate_vmm_layout(result["entries"], sizes)
        fds = recv_fds(sock, len(sizes))
        try:
            self._map_imported(fds, sizes)
        finally:
            for fd in fds:
                os.close(fd)
        return result

    def _release_imported(self, handles: Sequence[Any]) -> None:
        """Drop import handles. Never raises: callers are cleaning up, often
        while another exception is already on its way out."""
        for handle in handles:
            try:
                self._driver.release(handle)
            except RuntimeError as error:
                logger.warning("vmm_fd: releasing imported handle: %s", error)

    def _map_imported(self, fds: Sequence[int], sizes: Sequence[int]) -> None:
        """Import each allocation and map them into a contiguous address range."""
        driver = self._driver
        tic = time.perf_counter()
        if self._reservation is not None:
            raise RuntimeError("vmm_fd backend already holds a mapping")
        # The engine maps into whichever accelerator it is running on. Same
        # API DeviceMixin.memory_reserved() uses, so this stays correct for
        # CUDA, HIP and XPU without a device import here.
        device_id = torch.accelerator.current_device_index()
        self._device = current_platform.get_device(device_id)
        if not sizes:
            return
        offsets = _prefix_offsets(sizes)
        handles = []
        try:
            for fd, size in zip(fds, sizes):
                handles.append(driver.import_fd(fd, size, device_id=device_id))
            prop = driver.imported_prop(handles[0], device_id)
            granularity = driver.granularity(prop)
            if any(size % granularity for size in sizes):
                raise RuntimeError(
                    f"vmm_fd allocation sizes {list(sizes)} are not multiples of "
                    f"the {granularity}-byte allocation granularity"
                )
            reservation = driver.reserve(
                sum(sizes), prop, device_id, granularity, importing=True
            )
            try:
                for handle, offset, size in zip(handles, offsets, sizes):
                    reservation.map_existing(offset, size, handle)
            except BaseException:
                reservation.close()
                raise
        except BaseException:
            # Nothing is mapped, so nothing else can be holding these.
            self._release_imported(handles)
            raise
        if driver.mapping_holds_reference:
            # CUDA and HIP: the mapping took its own reference, so this
            # process's import handles have done their job.
            self._release_imported(handles)
        else:
            # Level Zero: the handle is the thing keeping the dma-buf alive, so
            # it is retained until close(), which releases it after unmapping.
            self._handles = handles
        self._reservation = reservation
        self._alloc_sizes = list(sizes)
        self._alloc_offsets = offsets
        logger.info(
            "[weight_cache] vmm_fd: mapped %d allocation(s), %.2f GiB, at 0x%x in %.3fs",
            len(sizes),
            sum(sizes) / (1 << 30),
            reservation.base,
            time.perf_counter() - tic,
        )

    def import_tensor(self, entry: Dict[str, Any]) -> torch.Tensor:
        if self._reservation is None:
            raise RuntimeError("vmm_fd: no allocation is mapped")
        key = (entry["alloc_index"], entry["offset"], entry["storage_nbytes"])
        storage = self._storages.get(key)
        if storage is None:
            alloc_index, offset, nbytes = key
            pointer = self._reservation.base + self._alloc_offsets[alloc_index]
            storage = tensor_from_pointer(
                pointer + offset, nbytes, device_id=self._device_index
            ).untyped_storage()
            self._storages[key] = storage
        return view_from_entry(storage, entry, self._device)

    def close(self) -> None:
        """Unmap every allocation and free the address range; the daemon also
        releases its allocation handles. Tensors built on these mappings must
        not be used afterwards."""
        self._storages.clear()
        self._handles = []
        reservation, self._reservation = self._reservation, None
        if reservation is not None:
            reservation.close()


def resolve_daemon_transport(requested: Optional[str]) -> str:
    """The backend a daemon serves for ``--weight-cache-transport``.

    ``auto`` keeps torch_ipc wherever the platform serves it, so CUDA stays on
    torch_ipc until vmm_fd has GPU parity results, and a platform that serves
    only vmm_fd gets the one transport it has. A platform that declares none is
    left to the daemon's own gate, which names the problem properly.
    """
    transports = current_platform.weight_cache_transports()
    if requested in (None, "", AUTO_BACKEND):
        if TORCH_IPC_BACKEND in transports or not transports:
            return TORCH_IPC_BACKEND
        return transports[0]
    if requested not in (TORCH_IPC_BACKEND, VMM_FD_BACKEND):
        raise ValueError(f"Unknown weight cache transport {requested!r}")
    if transports and requested not in transports:
        raise ValueError(
            f"[weight_cache] The {requested!r} transport is not available on "
            f"{current_platform.device_type!r}, which serves "
            f"{list(transports)}. Start the daemon with "
            f"--weight-cache-transport {transports[0]} or auto."
        )
    return requested


def create_daemon_transport_backend(
    name: str, device_id: int
) -> WeightCacheTransportBackend:
    if name == VMM_FD_BACKEND:
        if is_npu():
            raise RuntimeError(
                "[weight_cache] The vmm_fd transport needs CUDA VMM and is not "
                "available on NPU. Use --weight-cache-transport torch_ipc."
            )
        backend = VmmFdTransportBackend.for_export(device_id)
    elif name == TORCH_IPC_BACKEND:
        backend = TorchIpcTransportBackend()
    else:
        raise ValueError(f"Unknown weight cache transport {name!r}")
    logger.info("[weight_cache] Using transport backend: %s", backend.name)
    return backend


def check_served_transport(requested: Optional[str], served: str) -> None:
    """Refuse a daemon whose transport differs from the one the engine named."""
    if requested in (None, "", AUTO_BACKEND) or requested == served:
        return
    raise RuntimeError(
        f"[weight_cache] This engine requires the {requested!r} transport, but "
        f"the daemon serves {served!r}. Start the daemon with "
        f"--weight-cache-transport {requested}, or start the engine with "
        f"--weight-cache-transport auto."
    )


def weight_cache_quant_hash(
    quant_method: str,
    quant_config: Any,
    *,
    transport: Optional[str],
    moe_runner_backend: str,
) -> str:
    """Fingerprint HIP VMM's same-shape unquantized expert weight layouts."""
    from sglang.srt.platforms import current_platform

    config_hash = hash_quant_config(quant_config)
    if transport != VMM_FD_BACKEND or quant_method or not current_platform.is_rocm():
        return config_hash

    from sglang.srt.layers.moe.utils import resolve_moe_runner_backend
    from sglang.srt.layers.quantization.unquant import (
        aiter_unquantized_moe_preshuffle_enabled,
    )

    # AUTO can choose either layout. Per-layer CK eligibility is determined by
    # the model, but this packing switch can differ between the two processes.
    # Use the configured runner: the scheduler skips MoE flag init for dense models.
    runner = resolve_moe_runner_backend(moe_runner_backend)
    layout = (
        "aiter_16x16"
        if aiter_unquantized_moe_preshuffle_enabled(runner)
        else "row_major"
    )
    return hashlib.sha256(f"{config_hash}:{layout}".encode()).hexdigest()


def check_hip_vmm_support(transport: str, quant_method: str) -> None:
    if transport != VMM_FD_BACKEND or not is_hip():
        return

    if get_exec().moe.enable_eplb:
        raise ValueError(
            "--enable-eplb moves expert weights in place, but HIP vmm_fd "
            "maps shared weights read-only. Disable EPLB or the weight cache."
        )

    if quant_method == "fp8":
        from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz

        # The disk loader converts the weights to e4m3fnuz and adjusts the scales.
        # The IPC loader expects the original e4m3fn dtype.
        if is_fp8_fnuz():
            raise UnsupportedQuantForIPCError(
                "HIP vmm_fd does not support block-wise FP8 weights on gfx94 "
                "(including MI300X): the loaded e4m3fnuz weights do not match "
                "the engine's e4m3fn model layout. "
                "Use --weight-cache-mode off for this configuration."
            )


def get_client_transport_backend(name: Optional[str]) -> WeightCacheTransportBackend:
    if name in (None, "", TORCH_IPC_BACKEND):
        return TorchIpcTransportBackend()
    if name == VMM_FD_BACKEND:
        return VmmFdTransportBackend()
    raise RuntimeError(f"Unknown weight cache transport backend {name!r}")
