# SPDX-License-Identifier: Apache-2.0
"""Pluggable tensor transport backends for weight_cache."""

from __future__ import annotations

import array
import logging
import os
import pickle
import socket
import struct
import time
from abc import ABC, abstractmethod
from typing import (
    Any,
    Callable,
    Dict,
    List,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
)

import torch

from sglang.srt.utils import MultiprocessingSerializer, is_npu

from .protocol import MAX_MSG_SIZE, recv_msg, send_msg
from .schema import SnapshotManifest, StorageMeta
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


class VmmFdUnavailable(RuntimeError):
    """This GPU, driver or installation cannot share CUDA VMM memory by file
    descriptor; nothing was allocated."""


class WeightTransport(ABC):
    """Moves one rank's storages from an owner to a reader, and withdraws them.

    It knows nothing about models or other ranks. A reader's transport is made by
    the loader's lookup for one load, so it may hold that load's session, such as
    the daemon connection that vmm_fd sends its file descriptors over.
    """

    @abstractmethod
    def publish(
        self,
        *,
        storages: Dict[str, torch.Tensor],
        metas: Optional[Dict[str, StorageMeta]] = None,
    ) -> Dict[str, Any]:
        """Owner: make ``storages`` readable; returns the manifest's ``source``.

        It may consume ``storages`` (vmm_fd repacks them), so nothing reads them after.
        ``metas`` is what the manifest says about each storage, its content
        digest included: a store names its objects by it.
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

    @property
    def owner_shares(self) -> bool:
        """Owner, after publish: whether a reader reads this owner's own memory,
        by mapping it or by copying from it at fetch. False when publish copied
        the bytes out, as a store does: that owner's weights stay its own, and
        it may write them."""
        return True

    def drain(self, *, timeout: float) -> bool:
        """Owner, once its version is retracted: wait up to ``timeout`` seconds
        for the fetches in flight, and say whether no reader reads this owner's
        memory any more. A transport whose readers map the memory cannot take
        it back, and says no."""
        return not self.owner_shares


class WeightCacheTransportBackend(ABC):
    name: str

    @abstractmethod
    def prepare_export(
        self, state_tensors: MutableMapping[str, Tuple[torch.Tensor, bool]]
    ) -> Dict[str, Dict[str, Any]]:
        """Prepare daemon-side entries; the backend may consume the mapping."""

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


class VmmFdTransportBackend(WeightCacheTransportBackend):
    """Share weights as CUDA VMM allocations passed as POSIX file descriptors.

    Daemon (``for_export`` + ``prepare_export``): copy every storage into a
    few large ``cuMemCreate`` allocations that can be exported as POSIX fds
    (layout in ``vmm_layout``), dropping its reference to each original once
    it is copied. VmmFdTransport sends each reader the layout, then one
    freshly exported fd per allocation over ``SCM_RIGHTS``.

    Engine (``_map_imported`` + ``import_tensor``, from VmmFdTransport.fetch):
    reserve one virtual address range, import and map every allocation into
    it (read-only for a reader), and build the tensors on top. CUDA frees a
    ``cuMemCreate`` allocation only after all of its mappings and handles are
    released, so the engine's mappings keep its weights valid even if the
    daemon exits. ``close`` unmaps them and frees the address range; the
    snapshot loader keeps a loaded model's mappings until process exit.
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
        # A reader maps the owner's allocations read-only (VmmFdTransport).
        self.read_only = False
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

        try:
            drv = _get_cuda_driver()
        except ImportError as e:
            raise VmmFdUnavailable(str(e)) from e
        device = check_drv(drv.cuDeviceGet(device_id), "cuDeviceGet(vmm_fd probe)")
        attributes = drv.CUdevice_attribute
        for attribute in (
            attributes.CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            attributes.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
        ):
            supported = check_drv(
                drv.cuDeviceGetAttribute(attribute, device),
                "cuDeviceGetAttribute(vmm_fd probe)",
            )
            if not supported:
                raise VmmFdUnavailable(f"GPU {device_id} lacks {attribute.name}")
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
        copied originals can be reclaimed before the next allocation. Partial
        packing failures leave the daemon unusable and it exits.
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
                sum(sizes),
                prop,
                device_id,
                alignment=granularity,
                read_only=self.read_only,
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
        # vmm_fd: engines map it read-only, which CUDA IPC cannot, and it works
        # with expandable_segments. NPU has no CUDA VMM. A GPU or driver that
        # cannot export it falls back in the daemon (create_daemon_transport_backend).
        return TORCH_IPC_BACKEND if is_npu() else VMM_FD_BACKEND
    if requested in (TORCH_IPC_BACKEND, VMM_FD_BACKEND):
        return requested
    raise ValueError(f"Unknown weight cache transport {requested!r}")


def create_daemon_transport_backend(
    name: str, device_id: int, *, requested: Optional[str] = None
) -> tuple[str, Optional["VmmFdTransportBackend"]]:
    """The transport and export backend a daemon makes before it loads, so that
    an unusable transport fails first: vmm_fd's; torch_ipc needs none. Under
    'auto' (``requested``), a vmm_fd that this GPU, driver or installation does
    not support (VmmFdUnavailable) falls back to torch_ipc."""
    if name == VMM_FD_BACKEND and requested in (None, "", AUTO_BACKEND):
        try:
            return create_daemon_transport_backend(name, device_id, requested=name)
        except VmmFdUnavailable as e:  # any other failure is the daemon's to report
            logger.warning(
                "[weight_cache] vmm_fd cannot share memory here (%s); 'auto' "
                "falls back to torch_ipc.",
                e,
            )
            return create_daemon_transport_backend(
                TORCH_IPC_BACKEND, device_id, requested=TORCH_IPC_BACKEND
            )
    if name == VMM_FD_BACKEND:
        if is_npu():
            raise RuntimeError(
                "[weight_cache] The vmm_fd transport needs CUDA VMM and is not "
                "available on NPU. Use --weight-cache-transport torch_ipc."
            )
        backend = VmmFdTransportBackend.for_export(device_id)
    elif name == TORCH_IPC_BACKEND:
        backend = None
    else:
        raise ValueError(f"Unknown weight cache transport {name!r}")
    logger.info("[weight_cache] Using transport: %s", name)
    return name, backend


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


def _check_payload_size(nbytes: int) -> None:
    """Owner, while publishing: refuse a payload no reader could read, so that
    the publication vote stops every rank before anything is visible."""
    if nbytes > MAX_MSG_SIZE - (1 << 20):
        raise RuntimeError(
            f"a reader's payload would take {nbytes} bytes, more than the "
            f"{MAX_MSG_SIZE}-byte message cap"
        )


def _check_payload(
    manifest: SnapshotManifest, gpu: Any, host: Any, nbytes: Optional[Dict] = None
) -> None:
    """Reader, before opening a handle or mapping an fd: the owner's payload
    names exactly the manifest's storages, each once, its host storages as
    bytes of their size and, where it states them (``nbytes``), its GPU
    storages at their size."""
    if not isinstance(gpu, dict) or not isinstance(host, dict):
        raise RuntimeError("the owner sent a malformed payload")
    if gpu.keys() & host.keys() or gpu.keys() | host.keys() != manifest.storages.keys():
        raise RuntimeError("the owner's payload names other storages than its manifest")
    for name, data in host.items():
        if type(data) is not bytes or len(data) != manifest.storages[name].nbytes:
            raise RuntimeError(
                f"storage {name}: not {manifest.storages[name].nbytes} bytes"
            )
    for name, size in (nbytes or {}).items():
        if size != manifest.storages[name].nbytes:
            raise RuntimeError(
                f"storage {name}: not {manifest.storages[name].nbytes} bytes"
            )


def _on_host(tensor: torch.Tensor) -> bool:
    """A storage in host memory: sent as bytes, never mapped."""
    return tensor.device.type == "cpu"


def _place_fetched(
    manifest: SnapshotManifest,
    imported: Dict[str, torch.Tensor],
    host: Dict[str, bytes],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], bool]:
    """Reader: every storage of ``manifest`` as uint8 bytes, all or nothing,
    and whether any maps the owner's memory. A storage the owner shares
    ("shared_ro") on this GPU stays mapped; any other one is copied, so that
    this process owns it; host storages arrive as bytes."""
    from sglang.srt.platforms import current_platform

    if set(imported) | set(host) != set(manifest.storages) or set(imported) & set(host):
        raise RuntimeError(
            "the owner's storages are not the manifest's: "
            f"{sorted(set(imported) | set(host))[:5]} vs "
            f"{sorted(manifest.storages)[:5]}"
        )
    here, target = None, torch.device("cpu")
    if device.type != "cpu":
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        here = current_platform.get_device_uuid(index)
        target = torch.device(device.type, index)
    out: Dict[str, torch.Tensor] = {}
    mapped = False
    digested = []
    for name, meta in manifest.storages.items():
        if name in host:
            tensor = torch.frombuffer(bytearray(host[name]), dtype=torch.uint8)
        else:
            tensor = imported[name]
        # One run of the storage's bytes, checked before anything is copied.
        if (
            tensor.dtype != torch.uint8
            or tensor.dim() != 1
            or tensor.numel() != meta.nbytes
            or (meta.nbytes > 1 and tensor.stride() != (1,))
        ):
            raise RuntimeError(f"storage {name}: not {meta.nbytes} bytes")
        copied = True
        if name not in host:
            if (
                meta.sharing == "shared_ro"
                and meta.device_uuid == here
                and tensor.device == target
            ):
                mapped, copied = True, False
            else:
                # This process's own copy, on this rank's device.
                tensor = tensor.to(target, copy=True)
        # A copy is checked here; the owner's own memory, mapped, is what the
        # validator digests next, and is not digested twice.
        if copied and meta.digest is not None:
            digested.append((name, tensor, meta.digest))
        out[name] = tensor
    if digested:
        from .load_diff_format import storage_digests

        algorithms = {want.partition(":")[0] for _, _, want in digested}
        if algorithms != {"blake3"}:
            raise RuntimeError(f"storage digests of unknown kind: {sorted(algorithms)}")
        found = storage_digests([tensor for _, tensor, _ in digested])
        wrong = [
            name
            for (name, _, want), got in zip(digested, found)
            if want != f"blake3:{got.hex()}"
        ]
        if wrong:
            raise RuntimeError(f"storages whose bytes are not the owner's: {wrong[:5]}")
    return out, mapped


class TorchIpcTransport(WeightTransport):
    """CUDA IPC handles (torch's multiprocessing reducer).

    Owner: publish keeps the storages alive; send_payload hands one reader
    handles of its own on its connection. Reader: made with
    ``request``, which opens a connection to the owner positioned at the
    payload; fetch maps the storages the owner shares on this GPU and copies
    the others."""

    def __init__(self, request: Optional[Callable[[], socket.socket]] = None):
        self._request = request
        self._storages: Dict[str, torch.Tensor] = {}
        self._host: Dict[str, bytes] = {}
        self._handle_bytes = 0
        self._fetched: Dict[str, torch.Tensor] = {}
        self._mapped = False

    def publish(
        self,
        *,
        storages: Dict[str, torch.Tensor],
        metas: Optional[Dict[str, StorageMeta]] = None,
    ) -> Dict[str, Any]:
        if is_npu():
            _check_npu_zero_copy({name: (t, True) for name, t in storages.items()})
        self._storages = dict(storages)
        self._host = {
            name: t.contiguous().numpy().tobytes()
            for name, t in self._storages.items()
            if _on_host(t)
        }
        # A storage that CUDA IPC cannot export (memory its caching allocator
        # does not own) fails here, in the publication vote, rather than at
        # every fetch. These handles are never handed out (each reader gets
        # its own): like the storages, they stay for the daemon's lifetime.
        self._handle_bytes = max(
            (
                len(MultiprocessingSerializer.serialize(t, output_str=True))
                for t in self._storages.values()
                if not _on_host(t)
            ),
            default=0,
        )
        _check_payload_size(self.payload_nbytes())
        return {"kind": TORCH_IPC_BACKEND}

    def _payload(self) -> Dict[str, Any]:
        # Handles of its own for every reader: torch counts the uses of each
        # serialization, and a reader's release ends one.
        handles = {
            name: MultiprocessingSerializer.serialize(t, output_str=True)
            for name, t in self._storages.items()
            if not _on_host(t)
        }
        return {"handles": handles, "bytes": self._host}

    def payload_nbytes(self) -> int:
        """Owner: a bound on the size of one reader's payload message, from the
        largest handle publish made."""
        handles = {
            name: "x" * (2 * self._handle_bytes)
            for name, t in self._storages.items()
            if not _on_host(t)
        }
        return len(
            pickle.dumps(
                {"handles": handles, "bytes": self._host},
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        )

    def send_payload(self, conn: socket.socket) -> None:
        """Owner: everything one reader's fetch needs, on its connection."""
        send_msg(conn, self._payload())

    def fetch(
        self, *, manifest: SnapshotManifest, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        if self._request is None:
            raise RuntimeError("this transport was not made for a reader")
        sock = self._request()
        try:
            payload = recv_msg(sock)
        finally:
            sock.close()
        if not isinstance(payload, dict):
            raise RuntimeError("the owner sent a malformed payload")
        handles, host = payload.get("handles"), payload.get("bytes")
        _check_payload(manifest, handles, host)
        imported = {
            name: MultiprocessingSerializer.deserialize(handle)
            for name, handle in handles.items()
        }
        self._fetched, self._mapped = _place_fetched(manifest, imported, host, device)
        return dict(self._fetched)

    def close(self) -> None:
        self._storages, self._host, self._fetched = {}, {}, {}

    @property
    def zero_copy(self) -> bool:
        return self._mapped


class VmmFdTransport(WeightTransport):
    """CUDA VMM allocations shared by file descriptor.

    Owner: publish packs the storages into exportable allocations (and
    consumes them); send_payload sends their layout and one fresh fd per
    allocation. Reader: made with ``request`` like TorchIpcTransport; fetch
    maps the owner's allocations read-only. The mapping keeps the memory
    alive after the owner exits."""

    def __init__(
        self,
        request: Optional[Callable[[], socket.socket]] = None,
        *,
        backend: Optional[VmmFdTransportBackend] = None,
    ):
        """``backend``: an owner's export backend, made before the model loads
        (VmmFdTransportBackend.for_export) so that a GPU that cannot share
        VMM memory fails first."""
        self._request = request
        self._backend = backend
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._host: Dict[str, bytes] = {}
        self._mapped = False

    def publish(
        self,
        *,
        storages: Dict[str, torch.Tensor],
        metas: Optional[Dict[str, StorageMeta]] = None,
    ) -> Dict[str, Any]:
        if self._backend is None:
            self._backend = VmmFdTransportBackend.for_export(
                torch.cuda.current_device()
            )
        self._host = {
            name: t.contiguous().numpy().tobytes()
            for name, t in storages.items()
            if _on_host(t)
        }
        gpu = {name: (t, True) for name, t in storages.items() if not _on_host(t)}
        storages.clear()  # packing consumes them
        self._entries = self._backend.prepare_export(gpu)
        _check_payload_size(self.payload_nbytes())
        return {"kind": VMM_FD_BACKEND}

    def _payload(self) -> Dict[str, Any]:
        assert self._backend is not None
        return {
            "entries": self._entries,
            "allocation_sizes": list(self._backend._alloc_sizes),
            "bytes": self._host,
        }

    def payload_nbytes(self) -> int:
        """Owner: the size of one reader's payload message, the fds aside."""
        return len(pickle.dumps(self._payload(), protocol=pickle.HIGHEST_PROTOCOL))

    def send_payload(self, conn: socket.socket) -> None:
        """Owner: the allocations' layout, then one fresh fd per allocation."""
        assert self._backend is not None
        fds = self._backend._export_fds()
        try:
            send_msg(conn, self._payload())
            send_fds(conn, fds)
        finally:
            for fd in fds:
                os.close(fd)

    def fetch(
        self, *, manifest: SnapshotManifest, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        if self._request is None:
            raise RuntimeError("this transport was not made for a reader")
        backend = VmmFdTransportBackend()
        backend.read_only = True
        sock = self._request()
        try:
            meta = recv_msg(sock)
            sizes = meta["allocation_sizes"]
            # A bad layout or payload is refused before any fd is read; closing
            # the socket makes the kernel drop the fds still queued on it.
            validate_vmm_layout(meta["entries"], sizes)
            for name, entry in meta["entries"].items():
                # The owner exports each storage as one run of bytes.
                if (
                    entry.get("dtype") != "uint8"
                    or entry.get("shape") != [entry.get("storage_nbytes")]
                    or entry.get("stride") != [1]
                    or entry.get("storage_offset") != 0
                ):
                    raise RuntimeError(f"storage {name}: not one run of bytes")
            host = meta.get("bytes")
            _check_payload(
                manifest,
                meta["entries"],
                host,
                {name: e["storage_nbytes"] for name, e in meta["entries"].items()},
            )
            fds = recv_fds(sock, len(sizes))
            try:
                backend._map_imported(fds, sizes)
            finally:
                for fd in fds:
                    os.close(fd)
            imported = {
                name: backend.import_tensor(entry)
                for name, entry in meta["entries"].items()
            }
            fetched, self._mapped = _place_fetched(manifest, imported, host, device)
        except BaseException:
            backend.close()
            raise
        finally:
            sock.close()
        self._backend = backend
        return fetched

    def close(self) -> None:
        backend, self._backend = self._backend, None
        self._entries, self._host = {}, {}
        if backend is not None:
            backend.close()

    @property
    def zero_copy(self) -> bool:
        return self._mapped
