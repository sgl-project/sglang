# SPDX-License-Identifier: Apache-2.0
"""Pluggable tensor transport backends for weight_cache."""

from __future__ import annotations

import array
import logging
import os
import socket
import struct
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, MutableMapping, Optional, Sequence, Tuple

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from sglang.srt.utils import MultiprocessingSerializer, is_npu

from .protocol import send_msg
from .schema import SnapshotManifest
from .vmm_layout import pack_slot, plan_vmm_pack, validate_vmm_layout, view_from_entry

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


class WeightTransport(ABC):
    """Moves one rank's storages from an owner to a reader, and withdraws them.

    It knows nothing about models or other ranks. A reader's transport is made by
    the loader's lookup for one load, so it may hold that load's session, such as
    the daemon connection that vmm_fd sends its file descriptors over.
    """

    @abstractmethod
    def publish(self, *, storages: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Owner: make ``storages`` readable; returns the manifest's ``source``.

        It may consume ``storages`` (vmm_fd repacks them), so nothing reads them after.
        """

    @abstractmethod
    def fetch(
        self, *, manifest: SnapshotManifest, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        """Reader: every storage of ``manifest`` as uint8 bytes, all or nothing.

        Returns once the bytes are visible on the current stream; raises otherwise,
        leaving no mapped tensors exposed and the transport safe to close. Maps a
        storage only if it is "shared_ro" and on this GPU (``device_uuid``), and
        then read-only; copies the rest, and checks ``digest`` when it is set.
        """

    @abstractmethod
    def close(self) -> None:
        """Withdraw what publish or fetch set up. Idempotent."""

    @property
    @abstractmethod
    def zero_copy(self) -> bool:
        """Reader, after fetch: whether any storage maps memory another process holds.

        Such weights must not be written in place.
        """


def _weak_storage_refs(state_tensors, plan) -> List[List[Tuple[Any, Any]]]:
    """A weak reference to every distinct non-empty storage behind
    ``state_tensors``, with its slot, grouped by the allocation the slot is
    packed into.

    This covers every storage, not only the ones a slot copies: two storages
    can start at the same address, and either can keep the memory alive. It
    adds no strong reference to any storage beyond the plan's own.
    """
    slot_at = {
        (slot.alloc_index, slot.offset, slot.nbytes): slot
        for slot in plan.slots
        if slot.nbytes
    }
    refs = [[] for _ in plan.alloc_sizes]
    seen = set()
    for name, (tensor, _) in state_tensors.items():
        storage = tensor.untyped_storage()
        if storage.nbytes() and storage._cdata not in seen:
            seen.add(storage._cdata)
            entry = plan.entries[name]
            slot = slot_at[
                (entry["alloc_index"], entry["offset"], entry["storage_nbytes"])
            ]
            refs[slot.alloc_index].append((StorageWeakRef(storage), slot))
    return refs


def _distinct_slots(records) -> list:
    """The slots of ``(weak storage ref, slot)`` records, each once, in order."""
    slots, seen = [], set()
    for _, slot in records:
        if id(slot) not in seen:
            seen.add(id(slot))
            slots.append(slot)
    return slots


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
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Send a successful fetch_state response, with the fields of
        ``extra`` (the protocol version, the load-diff manifest)."""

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
        extra: Optional[Dict[str, Any]] = None,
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
                **(extra or {}),
            },
        )

    def recv_fetch_state_response(
        self, sock: socket.socket, result: Dict[str, Any]
    ) -> Dict[str, Any]:
        return result

    def import_tensor(self, entry: Dict[str, Any]) -> torch.Tensor:
        return MultiprocessingSerializer.deserialize(entry["handle"])


class VmmFdTransportBackend(WeightCacheTransportBackend):
    """Share weights as CUDA VMM allocations passed as POSIX file descriptors.

    Daemon (``for_export`` + ``prepare_export``): copy every storage into a
    few large ``cuMemCreate`` allocations that can be exported as POSIX fds
    (layout in ``vmm_layout``), dropping its reference to each original once
    it is copied. Each ``fetch_state`` gets the layout, then one freshly
    exported fd per allocation over ``SCM_RIGHTS``.

    Engine (``recv_fetch_state_response`` + ``import_tensor``): reserve one
    virtual address range, import and map every allocation into it, and build
    the tensors on top. CUDA frees a ``cuMemCreate`` allocation only after all
    of its mappings and handles are released, so the engine's mappings keep
    its weights valid even if the daemon exits. ``close`` unmaps them and
    frees the address range. The IPC loader only closes it before any tensors
    may reference its mappings. After that the mappings stay until process exit.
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
    def num_allocations(self) -> int:
        """Allocations packed (daemon) or mapped (engine)."""
        return len(self._alloc_sizes)

    @classmethod
    def for_export(cls, device_id: int) -> VmmFdTransportBackend:
        """Daemon-side backend for ``device_id``.

        Creates and exports one granule as a probe, so a GPU or driver that
        cannot share POSIX-fd VMM memory fails before the model is loaded.
        """
        from sglang.srt.utils.cuda_vmm_utils import (
            _get_cuda_driver,
            check_drv,
            get_allocation_granularity,
            make_device_allocation_prop,
        )

        drv = _get_cuda_driver()
        posix_fd = (
            drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        prop = make_device_allocation_prop(device_id, handle_types=int(posix_fd))
        granularity = get_allocation_granularity(prop)
        handle = check_drv(
            drv.cuMemCreate(granularity, prop, 0), "cuMemCreate(vmm_fd probe)"
        )
        try:
            fd = check_drv(
                drv.cuMemExportToShareableHandle(handle, posix_fd, 0),
                "cuMemExportToShareableHandle(vmm_fd probe)",
            )
            os.close(int(fd))
        finally:
            check_drv(drv.cuMemRelease(handle), "cuMemRelease(vmm_fd probe)")
        return cls(
            device=torch.device("cuda", device_id),
            prop=prop,
            granularity=granularity,
        )

    def prepare_export(
        self, state_tensors: MutableMapping[str, Tuple[torch.Tensor, bool]]
    ) -> Dict[str, Dict[str, Any]]:
        """Pack ``state_tensors`` into exportable allocations.

        Consumes the source mapping; each slot retains its source storages until
        copied. The caller releases the model and other source owners first so
        copied originals can be reclaimed before the next allocation. Copied
        originals that something else still references are reported as soon as
        their allocation is filled. Partial packing failures leave the daemon
        unusable and it exits.
        """
        from sglang.srt.utils.cuda_vmm_utils import VmmReservation, tensor_from_pointer

        if self._reservation is not None:
            raise RuntimeError("vmm_fd state was already exported")
        tic = time.perf_counter()
        plan = plan_vmm_pack(
            state_tensors,
            device=self._device,
            granularity=self._granularity,
            max_alloc_bytes=self._max_alloc_bytes,
        )
        # A copied original that is still referenced from somewhere else (a
        # module-level cache, a leftover view) is not freed, so packing holds it
        # next to its copy. Weak references to every input storage show which
        # ones as soon as their allocation is filled, instead of when device
        # memory runs out.
        storage_refs = _weak_storage_refs(state_tensors, plan)
        state_tensors.clear()
        if not plan.alloc_sizes:
            return plan.entries
        # Hand back what torch still caches (e.g. from the released model), so
        # that the free memory read here is what the first allocation can use.
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(self._device)
        self._log_pack_plan(plan, free_bytes)

        offsets = _prefix_offsets(plan.alloc_sizes)
        self._reservation = VmmReservation(
            sum(plan.alloc_sizes),
            self._prop,
            self._device.index,
            alignment=self._granularity,
        )
        slots_by_alloc = [[] for _ in plan.alloc_sizes]
        for slot in plan.slots:
            slots_by_alloc[slot.alloc_index].append(slot)
        retained = []
        for alloc_index, size in enumerate(plan.alloc_sizes):
            self._handles.append(
                self._reservation.map(offsets[alloc_index], size, retain_handle=True)
            )
            alloc_base = self._reservation.base + offsets[alloc_index]
            for slot in slots_by_alloc[alloc_index]:
                dst = tensor_from_pointer(
                    alloc_base + slot.offset,
                    slot.nbytes,
                    device_id=self._device.index,
                )
                pack_slot(slot, dst)
            # Wait for the copies, then hand the replaced originals back to
            # the driver so that they can back the next allocation.
            torch.cuda.synchronize(self._device)
            torch.cuda.empty_cache()
            alive = [
                record
                for record in storage_refs[alloc_index]
                if not record[0].expired()
            ]
            storage_refs[alloc_index] = []
            if alive and not retained:
                self._warn_retained(
                    plan,
                    _distinct_slots(alive),
                    f"after filling allocation {alloc_index + 1} of "
                    f"{len(plan.alloc_sizes)}",
                )
            retained.extend(alive)
        # An owner can also let go while later allocations are filled.
        retained = [record for record in retained if not record[0].expired()]
        if retained:
            self._warn_retained(plan, _distinct_slots(retained), "after packing")

        self._alloc_sizes = list(plan.alloc_sizes)
        self._alloc_offsets = offsets
        self.exported_bytes = sum(plan.alloc_sizes)
        logger.info(
            "[weight_cache] vmm_fd: packed %d tensors (%d storages) into %d "
            "allocation(s), %.2f GiB, in %.2fs",
            len(plan.entries),
            len(plan.slots),
            len(plan.alloc_sizes),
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

    @staticmethod
    def _warn_retained(plan, slots, when: str) -> None:
        """Warn that ``slots`` were copied but still have source storages that
        something else references. This tracks storage ownership; memory held
        some other way is not seen."""
        names = {}
        for name, entry in plan.entries.items():
            key = (entry["alloc_index"], entry["offset"], entry["storage_nbytes"])
            names.setdefault(key, name)
        examples = [
            names[(slot.alloc_index, slot.offset, slot.nbytes)] for slot in slots[:3]
        ]
        logger.warning(
            "[weight_cache] vmm_fd: %s, %d copied slot(s) (%d packed bytes) still "
            "have source storages referenced elsewhere, e.g. %s; their memory may "
            "stay allocated next to the packed copies.",
            when,
            len(slots),
            sum(slot.nbytes for slot in slots),
            ", ".join(examples),
        )

    def _export_fds(self) -> List[int]:
        """Export a fresh POSIX fd per allocation; the caller closes them."""
        from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver, check_drv

        drv = _get_cuda_driver()
        posix_fd = (
            drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        fds: List[int] = []
        try:
            for handle in self._handles:
                fd = check_drv(
                    drv.cuMemExportToShareableHandle(handle, posix_fd, 0),
                    "cuMemExportToShareableHandle(vmm_fd)",
                )
                fds.append(int(fd))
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
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        fds = self._export_fds()
        try:
            send_msg(
                conn,
                {
                    "status": "ok",
                    "config": config,
                    "entries": entries,
                    "pid": pid,
                    "transport_backend": self.name,
                    "preloaded_weights_bytes": preloaded_weights_bytes,
                    "allocation_sizes": list(self._alloc_sizes),
                    **(extra or {}),
                },
            )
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
        validate_vmm_layout(result["entries"], sizes)
        fds = recv_fds(sock, len(sizes))
        try:
            self._map_imported(fds, sizes)
        finally:
            for fd in fds:
                os.close(fd)
        return result

    def _map_imported(self, fds: Sequence[int], sizes: Sequence[int]) -> None:
        """Import every allocation and map them back to back, in order, into
        one reserved address range on the current device."""
        from sglang.srt.utils.cuda_vmm_utils import (
            VmmReservation,
            _get_cuda_driver,
            check_drv,
            get_allocation_granularity,
        )

        if self._reservation is not None:
            raise RuntimeError("vmm_fd backend already holds a mapping")
        device_id = torch.cuda.current_device()
        self._device = torch.device("cuda", device_id)
        if not fds:
            return
        drv = _get_cuda_driver()
        posix_fd = (
            drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        offsets = _prefix_offsets(sizes)
        handles = []
        try:
            for index, fd in enumerate(fds):
                handles.append(
                    check_drv(
                        drv.cuMemImportFromShareableHandle(fd, posix_fd),
                        f"cuMemImportFromShareableHandle(vmm_fd allocation {index})",
                    )
                )
            prop = check_drv(
                drv.cuMemGetAllocationPropertiesFromHandle(handles[0]),
                "cuMemGetAllocationPropertiesFromHandle(vmm_fd)",
            )
            granularity = get_allocation_granularity(prop)
            if any(size % granularity for size in sizes):
                raise RuntimeError(
                    f"vmm_fd allocation sizes {list(sizes)} are not multiples of "
                    f"the {granularity}-byte allocation granularity"
                )
            reservation = VmmReservation(
                sum(sizes), prop, device_id, alignment=granularity
            )
            try:
                for handle, offset, size in zip(handles, offsets, sizes):
                    reservation.map_existing(offset, size, handle)
            except BaseException:
                reservation.close()
                raise
        finally:
            # Each mapping holds its own reference to the memory, so the
            # imported handles can go whether or not mapping succeeded.
            for handle in handles:
                err = drv.cuMemRelease(handle)
                err = err[0] if isinstance(err, tuple) else err
                if err != drv.CUresult.CUDA_SUCCESS:
                    logger.warning("cuMemRelease(vmm_fd import) -> %s", err)
        self._reservation = reservation
        self._alloc_sizes = list(sizes)
        self._alloc_offsets = offsets
        logger.info(
            "[weight_cache] vmm_fd: mapped %d allocation(s), %.2f GiB, at 0x%x",
            len(sizes),
            sum(sizes) / (1 << 30),
            reservation.base,
        )

    def import_tensor(self, entry: Dict[str, Any]) -> torch.Tensor:
        from sglang.srt.utils.cuda_vmm_utils import tensor_from_pointer

        if self._reservation is None:
            raise RuntimeError("vmm_fd: no allocation is mapped")
        key = (entry["alloc_index"], entry["offset"], entry["storage_nbytes"])
        storage = self._storages.get(key)
        if storage is None:
            alloc_index, offset, nbytes = key
            pointer = self._reservation.base + self._alloc_offsets[alloc_index]
            storage = tensor_from_pointer(
                pointer + offset, nbytes, device_id=self._device.index
            ).untyped_storage()
            self._storages[key] = storage
        return view_from_entry(storage, entry, self._device)

    def close(self) -> None:
        """Unmap every allocation and free the address range; the daemon also
        releases its allocation handles. Tensors built on these mappings must
        not be used afterwards. Work already queued on the device (a failed
        load's checks) finishes first."""
        self._storages.clear()
        self._handles = []
        reservation, self._reservation = self._reservation, None
        if reservation is not None:
            if self._device is not None and self._device.type == "cuda":
                try:
                    torch.cuda.synchronize(self._device)
                except RuntimeError:
                    logger.exception("vmm_fd: could not synchronize before unmapping")
            reservation.close()


def resolve_daemon_transport(requested: Optional[str]) -> str:
    """The backend a daemon serves for ``--weight-cache-transport``."""
    if requested in (None, "", AUTO_BACKEND):
        # auto stays on torch_ipc until vmm_fd has GPU parity results.
        return TORCH_IPC_BACKEND
    if requested in (TORCH_IPC_BACKEND, VMM_FD_BACKEND):
        return requested
    raise ValueError(f"Unknown weight cache transport {requested!r}")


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


def get_client_transport_backend(name: Optional[str]) -> WeightCacheTransportBackend:
    if name in (None, "", TORCH_IPC_BACKEND):
        return TorchIpcTransportBackend()
    if name == VMM_FD_BACKEND:
        return VmmFdTransportBackend()
    raise RuntimeError(f"Unknown weight cache transport backend {name!r}")
