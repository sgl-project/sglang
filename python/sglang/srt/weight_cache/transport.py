# SPDX-License-Identifier: Apache-2.0
"""Pluggable tensor transport backends for weight_cache."""

from __future__ import annotations

import array
import dataclasses
import logging
import os
import pickle
import select
import socket
import struct
import threading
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
    Set,
    Tuple,
)

import torch

from sglang.srt.utils import MultiprocessingSerializer, is_npu

from .protocol import MAX_MSG_SIZE, recv_msg, send_msg
from .schema import SnapshotManifest, StorageMeta
from .vmm_layout import (
    PinnedVmmLayout,
    pack_slot,
    plan_vmm_pack,
    plan_vmm_pack_pinned,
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
        self._owned_handle_indices: Set[int] = set()
        self._handles_owned_by_pool = False
        self._alloc_sizes: List[int] = []
        self._alloc_offsets: List[int] = []  # allocation starts in the reservation
        # Engine: one storage per slot, so aliases share it.
        self._storages: Dict[Tuple[int, int, int], torch.UntypedStorage] = {}
        self._pinned_layout: Optional[PinnedVmmLayout] = None
        self.exported_bytes = 0

    @property
    def num_allocations(self) -> int:
        """Allocations packed (daemon) or mapped (engine)."""
        return len(self._alloc_sizes)

    @property
    def pinned_layout(self) -> Optional[PinnedVmmLayout]:
        return self._pinned_layout

    @property
    def is_mapped(self) -> bool:
        return self._reservation is not None and bool(self._reservation.mapped_ranges)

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
        self,
        state_tensors: MutableMapping[str, Tuple[torch.Tensor, bool]],
        *,
        storage_roles: Optional[Dict[str, str]] = None,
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
            storage_roles=storage_roles,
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

        self._owned_handle_indices = set(range(len(self._handles)))
        self._alloc_sizes = list(plan.alloc_sizes)
        self._alloc_offsets = offsets
        self._pinned_layout = PinnedVmmLayout.from_plan(plan)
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

    def prepare_export_pinned(
        self,
        state_tensors: MutableMapping[str, Tuple[torch.Tensor, bool]],
        pinned: PinnedVmmLayout,
        *,
        changed_alloc_indices: Optional[Sequence[int]] = None,
        reuse_handles: Optional[Sequence[Any]] = None,
        release_owner_va: bool = True,
    ) -> Tuple[Dict[str, Dict[str, Any]], List[int]]:
        """Pack ``state_tensors`` into the exact VMM geometry frozen in ``pinned``.

        When ``changed_alloc_indices`` and ``reuse_handles`` are given, only
        those allocation indices receive fresh physical allocations; unchanged
        allocations reuse ``reuse_handles[i]``. If ``release_owner_va`` is
        True, the temporary daemon packing VA is unmapped/freed once all bytes
        are synchronized while the physical handles stay retained in
        ``self._handles`` (so ``cuMemRelease`` is the sole owner of GPU pages).

        Returns ``(entries, created_alloc_indices)``.
        """
        from sglang.srt.utils.cuda_vmm_utils import VmmReservation, tensor_from_pointer

        if self._reservation is not None or self._handles:
            raise RuntimeError("vmm_fd backend already holds exported state")
        tic = time.perf_counter()
        plan = plan_vmm_pack_pinned(
            state_tensors,
            pinned=pinned,
            device=self._device,
            changed_alloc_indices=changed_alloc_indices,
        )
        state_tensors.clear()
        if not plan.alloc_sizes:
            self._pinned_layout = pinned
            return plan.entries, []

        if changed_alloc_indices is None:
            to_create = list(range(len(plan.alloc_sizes)))
        else:
            if reuse_handles is None or len(reuse_handles) != len(plan.alloc_sizes):
                raise ValueError(
                    "reuse_handles must match pinned.alloc_sizes for delta packing"
                )
            to_create = sorted({int(i) for i in changed_alloc_indices})
        to_create_set = set(to_create)

        torch.cuda.empty_cache()
        offsets = _prefix_offsets(plan.alloc_sizes)
        slots_by_alloc: List[List[Any]] = [[] for _ in plan.alloc_sizes]
        for slot in plan.slots:
            slots_by_alloc[slot.alloc_index].append(slot)

        reservation = VmmReservation(
            sum(plan.alloc_sizes),
            self._prop,
            self._device.index,
            alignment=self._granularity,
        )
        handles: List[Any] = [None] * len(plan.alloc_sizes)
        created_handles: List[Any] = []
        try:
            for alloc_index, size in enumerate(plan.alloc_sizes):
                if alloc_index not in to_create_set:
                    assert reuse_handles is not None
                    handles[alloc_index] = reuse_handles[alloc_index]
                    continue
                handle = reservation.map(offsets[alloc_index], size, retain_handle=True)
                handles[alloc_index] = handle
                created_handles.append(handle)
                alloc_base = reservation.base + offsets[alloc_index]
                for slot in slots_by_alloc[alloc_index]:
                    dst = tensor_from_pointer(
                        alloc_base + slot.offset,
                        slot.nbytes,
                        device_id=self._device.index,
                    )
                    pack_slot(slot, dst)
                torch.cuda.synchronize(self._device)
                torch.cuda.empty_cache()
        except BaseException:
            reservation.close(release_handles=True)
            raise

        if release_owner_va:
            # Unmap & free the temporary VA while keeping the physical handles
            # alive for export/pool ownership.
            reservation.close(release_handles=False)
            self._reservation = None
        else:
            self._reservation = reservation

        self._handles = handles
        # Only track handles newly created by this backend; borrowed parent
        # handles (reuse_handles) must never be released if this candidate closes
        # before being transferred to VmmAllocationPool.
        self._owned_handle_indices = set(to_create)
        self._alloc_sizes = list(plan.alloc_sizes)
        self._alloc_offsets = offsets
        self._pinned_layout = pinned
        self.exported_bytes = sum(plan.alloc_sizes[i] for i in to_create)
        logger.info(
            "[weight_cache] vmm_fd: pinned-packed %d/%d allocation(s) (%.2f GiB new) in %.2fs",
            len(to_create),
            len(plan.alloc_sizes),
            self.exported_bytes / (1 << 30),
            time.perf_counter() - tic,
        )
        return plan.entries, to_create

    def begin_direct_vmm_stage(
        self,
        pinned: PinnedVmmLayout,
    ) -> Dict[str, torch.Tensor]:
        """Allocate fresh VMM physical handles matching ``pinned`` and return RW
        ``uint8`` storage views pointing DIRECTLY into the target VMM pages.

        Callers install these storages onto a ``meta``-device model skeleton and
        stream RL trainer weights directly into ``model.load_weights()`` —
        eliminating BOTH the full-model PyTorch caching-allocator allocation and
        the post-load VMM repack copy.
        """
        from sglang.srt.utils.cuda_vmm_utils import VmmReservation, tensor_from_pointer

        if self._reservation is not None or self._handles:
            raise RuntimeError("vmm_fd backend already holds exported state")
        if not pinned.alloc_sizes:
            self._pinned_layout = pinned
            return {}

        torch.cuda.empty_cache()
        offsets = _prefix_offsets(pinned.alloc_sizes)
        reservation = VmmReservation(
            sum(pinned.alloc_sizes),
            self._prop,
            self._device.index,
            alignment=self._granularity,
        )
        handles: List[Any] = []
        try:
            for alloc_index, size in enumerate(pinned.alloc_sizes):
                handle = reservation.map(
                    offsets[alloc_index], size, retain_handle=True
                )
                handles.append(handle)
                # Zero-fill padding bytes so BLAKE3 digests are deterministic.
                alloc_view = tensor_from_pointer(
                    reservation.base + offsets[alloc_index],
                    size,
                    device_id=self._device.index,
                )
                alloc_view.zero_()
            torch.cuda.synchronize(self._device)
        except BaseException:
            if self._device is not None and self._device.type == "cuda":
                try:
                    torch.cuda.synchronize(self._device)
                except Exception:
                    pass
            reservation.close(release_handles=True)
            raise

        self._reservation = reservation
        self._handles = handles
        self._owned_handle_indices = set(range(len(handles)))
        self._alloc_sizes = list(pinned.alloc_sizes)
        self._alloc_offsets = offsets
        self._pinned_layout = pinned
        self.exported_bytes = sum(pinned.alloc_sizes)

        rw_storages: Dict[str, torch.Tensor] = {}
        for name, entry in pinned.entries.items():
            aidx = int(entry["alloc_index"])
            ptr = reservation.base + offsets[aidx] + int(entry["offset"])
            rw_storages[name] = tensor_from_pointer(
                ptr, int(entry["storage_nbytes"]), device_id=self._device.index
            )
        return rw_storages

    def finalize_direct_vmm_stage(
        self,
        *,
        release_owner_va: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Finalize a ``begin_direct_vmm_stage`` write: synchronize CUDA, unmap
        the temporary daemon RW VA (retaining the populated physical handles),
        and return ``pinned.entries`` with ZERO repack copy."""
        if self._pinned_layout is None:
            raise RuntimeError("finalize_direct_vmm_stage called without active stage")
        if self._device is not None and self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        if release_owner_va:
            self.unmap_owner_va()
        logger.info(
            "[weight_cache] vmm_fd: finalized direct-VMM stage (%d allocation(s), %.2f GiB, 0 repack copies)",
            len(self._handles),
            self.exported_bytes / (1 << 30),
        )
        return dict(self._pinned_layout.entries)

    def abort_direct_vmm_stage(self) -> None:
        """Abort an in-progress or finalized-but-unpublished direct-VMM stage
        and release all still-owned physical handles without leaking."""
        reservation, self._reservation = self._reservation, None
        if reservation is not None:
            if self._device is not None and self._device.type == "cuda":
                try:
                    torch.cuda.synchronize(self._device)
                except Exception:
                    pass
            reservation.close(release_handles=True)
        elif (
            self._handles
            and self._owned_handle_indices
            and not getattr(self, "_handles_owned_by_pool", False)
        ):
            for idx in sorted(self._owned_handle_indices):
                if 0 <= idx < len(self._handles) and self._handles[idx] is not None:
                    try:
                        _default_release_vmm_handle(self._handles[idx])
                    except Exception:
                        pass
        self._handles.clear()
        self._owned_handle_indices.clear()
        self._alloc_sizes.clear()
        self._alloc_offsets.clear()
        self._pinned_layout = None
        self.exported_bytes = 0

    def unmap_owner_va(self) -> None:
        """Daemon: unmap the owner's packing VA while retaining physical handles."""
        reservation, self._reservation = self._reservation, None
        if reservation is not None:
            if self._device is not None and self._device.type == "cuda":
                torch.cuda.synchronize(self._device)
            reservation.close(release_handles=False)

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

    def _export_fds(
        self, alloc_indices: Optional[Sequence[int]] = None
    ) -> List[int]:
        """Export a fresh POSIX fd per selected allocation; the caller closes them."""
        from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver, check_drv

        drv = _get_cuda_driver()
        posix_fd = (
            drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        indices = (
            range(len(self._handles))
            if alloc_indices is None
            else [int(i) for i in alloc_indices]
        )
        fds: List[int] = []
        try:
            for idx in indices:
                if not (0 <= idx < len(self._handles)):
                    raise IndexError(
                        f"vmm_fd alloc_index {idx} out of range (0..{len(self._handles) - 1})"
                    )
                handle = self._handles[idx]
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
        self._granularity = granularity
        self._alloc_sizes = list(sizes)
        self._alloc_offsets = offsets
        logger.info(
            "[weight_cache] vmm_fd: mapped %d allocation(s), %.2f GiB, at 0x%x",
            len(sizes),
            sum(sizes) / (1 << 30),
            reservation.base,
        )

    def unmap_pages(
        self, alloc_indices: Optional[Sequence[int]] = None
    ) -> List[Tuple[int, int]]:
        """Reader: unmap physical allocations while preserving the VA reservation.

        Existing ``UntypedStorage`` / tensor views and CUDA Graphs keep their
        virtual addresses. No GPU kernel may read weight tensors until
        ``remap_imported`` attaches physical pages back into these ranges.
        """
        if self._reservation is None:
            return []
        if self._device is not None and self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        if alloc_indices is None:
            return self._reservation.unmap_range(None, release_handles=False)
        targets = []
        for idx in alloc_indices:
            i = int(idx)
            if not (0 <= i < len(self._alloc_sizes)):
                raise IndexError(
                    f"vmm_fd alloc_index {i} out of range (0..{len(self._alloc_sizes) - 1})"
                )
            targets.append((self._alloc_offsets[i], self._alloc_sizes[i]))
        return self._reservation.unmap_range(targets, release_handles=False)

    def remap_imported(
        self,
        fds: Sequence[int],
        sizes: Sequence[int],
        *,
        alloc_indices: Optional[Sequence[int]] = None,
    ) -> None:
        """Reader: import new POSIX FDs and map them into the existing VA reservation.

        Every remapped range lands at the exact same ``self._reservation.base +
        self._alloc_offsets[idx]`` virtual address with ``PROT_READ`` access.
        The caller remains responsible for closing ``fds`` (typically in a
        ``finally`` block).
        """
        from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver, check_drv

        if self._reservation is None:
            raise RuntimeError("vmm_fd: cannot remap without an active VA reservation")
        indices = (
            list(range(len(self._alloc_sizes)))
            if alloc_indices is None
            else [int(i) for i in alloc_indices]
        )
        if len(fds) != len(indices) or len(sizes) != len(indices):
            raise ValueError(
                f"vmm_fd remap count mismatch: {len(fds)} fds, {len(sizes)} sizes, "
                f"{len(indices)} target allocations"
            )
        for idx, sz in zip(indices, sizes):
            if not (0 <= idx < len(self._alloc_sizes)):
                raise IndexError(
                    f"vmm_fd alloc_index {idx} out of range (0..{len(self._alloc_sizes) - 1})"
                )
            if int(sz) != self._alloc_sizes[idx]:
                raise ValueError(
                    f"vmm_fd remap size mismatch on allocation {idx}: "
                    f"got {sz}, pinned {self._alloc_sizes[idx]}"
                )
        if not indices:
            return

        if self._device is not None and self._device.type == "cuda":
            torch.cuda.synchronize(self._device)

        drv = _get_cuda_driver()
        posix_fd = (
            drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        handles = []
        try:
            for pos, fd in enumerate(fds):
                handles.append(
                    check_drv(
                        drv.cuMemImportFromShareableHandle(fd, posix_fd),
                        f"cuMemImportFromShareableHandle(vmm_fd remap {pos})",
                    )
                )
            # Unmap any target ranges that are currently mapped (e.g. Mode B live
            # hot-swap); Mode A wake after suspend_vmm already unmapped them.
            currently_mapped = set(self._reservation.mapped_ranges)
            to_unmap = [
                (self._alloc_offsets[idx], self._alloc_sizes[idx])
                for idx in indices
                if (self._alloc_offsets[idx], self._alloc_sizes[idx]) in currently_mapped
            ]
            if to_unmap:
                self._reservation.unmap_range(to_unmap, release_handles=False)
            items = [
                (self._alloc_offsets[idx], self._alloc_sizes[idx], handle)
                for idx, handle in zip(indices, handles)
            ]
            self._reservation.remap_existing(items)
        finally:
            for handle in handles:
                err = drv.cuMemRelease(handle)
                err = err[0] if isinstance(err, tuple) else err
                if err != drv.CUresult.CUDA_SUCCESS:
                    logger.warning("cuMemRelease(vmm_fd remap import) -> %s", err)
        logger.info(
            "[weight_cache] vmm_fd: remapped %d/%d allocation(s) in place at 0x%x",
            len(indices),
            len(self._alloc_sizes),
            self._reservation.base,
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
        releases its allocation handles (unless transferred to a VmmAllocationPool).
        Tensors built on these mappings must not be used afterwards. Work already
        queued on the device (a failed load's checks) finishes first."""
        self._storages.clear()
        handles, self._handles = self._handles, []
        owned_indices, self._owned_handle_indices = self._owned_handle_indices, set()
        owned_by_pool = self._handles_owned_by_pool
        self._handles_owned_by_pool = False
        reservation, self._reservation = self._reservation, None
        if reservation is not None:
            if self._device is not None and self._device.type == "cuda":
                try:
                    torch.cuda.synchronize(self._device)
                except RuntimeError:
                    logger.exception("vmm_fd: could not synchronize before unmapping")
            if owned_by_pool:
                reservation.close(release_handles=False)
            else:
                reservation.close()
        elif handles and not owned_by_pool:
            from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver

            drv = _get_cuda_driver()
            for idx, handle in enumerate(handles):
                if handle is None or idx not in owned_indices:
                    continue
                err = drv.cuMemRelease(handle)
                err = err[0] if isinstance(err, tuple) else err
                if err != drv.CUresult.CUDA_SUCCESS:
                    logger.warning("cuMemRelease(vmm_fd owner close) -> %s", err)


@dataclasses.dataclass
class _PoolAllocation:
    alloc_id: int
    handle: Any
    size: int
    release_fn: Callable[[Any], None]
    version_refs: int = 0
    lease_refs: int = 0
    released: bool = False


@dataclasses.dataclass
class _ActiveLease:
    lease_id: int
    r_fd: int
    alloc_ids: Tuple[int, ...]
    owner_tag: str
    version_key: Optional[Tuple[str, str]] = None
    closed: bool = False


def _default_release_vmm_handle(handle: Any) -> None:
    if handle is None:
        return
    from sglang.srt.utils.cuda_vmm_utils import _get_cuda_driver

    drv = _get_cuda_driver()
    err = drv.cuMemRelease(handle)
    err = err[0] if isinstance(err, tuple) else err
    if err != drv.CUresult.CUDA_SUCCESS:
        logger.warning("cuMemRelease(VmmAllocationPool) -> %s", err)


class VmmAllocationPool:
    """Daemon-side refcounted owner of immutable physical VMM handles + pipe leases.

    Every physical allocation has two independent reference counts:
    - ``version_refs``: number of pinned (non-evicted) versions referencing it.
    - ``lease_refs``: number of live client pipe leases referencing it.

    A physical handle is released via ``cuMemRelease`` as soon as both counts
    reach zero. Client leases use ``os.pipe()``: the daemon registers the read
    end ``r_fd`` in its selector and sends the write end ``w_fd`` over
    ``SCM_RIGHTS``, closing its own ``w_fd`` ONLY AFTER ``send_fds`` succeeds.
    When the client closes its lease (on hot-swap commit or sleep) or dies
    (even via ``SIGKILL`` across containers/PID namespaces), ``r_fd`` signals
    EOF (``POLLHUP``) and the pool immediately decrements ``lease_refs`` and
    frees any unpinned allocations.
    """

    def __init__(
        self,
        *,
        release_fn: Optional[Callable[[Any], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._release_fn = release_fn or _default_release_vmm_handle
        self._next_alloc_id = 1
        self._next_lease_id = 1
        self._allocs: Dict[int, _PoolAllocation] = {}
        self._version_allocs: Dict[Tuple[str, str], Tuple[int, ...]] = {}
        self._leases: Dict[int, _ActiveLease] = {}
        self._lease_by_rfd: Dict[int, int] = {}

    def register_version(
        self,
        version_key: Tuple[str, str],
        items: Sequence[Tuple[Any, int, Optional[int]]],
    ) -> Tuple[int, ...]:
        """Register allocations for ``version_key = (tag, version)``.

        Each item is ``(handle, size, existing_alloc_id)``. When
        ``existing_alloc_id`` is not None, the version shares that already-live
        allocation (used for delta/EPLB updates where unchanged blocks are
        reused); otherwise a new pool allocation is created.
        """
        with self._lock:
            if version_key in self._version_allocs:
                raise ValueError(f"version {version_key!r} is already registered in pool")
            resolved_ids: List[int] = []
            created_ids: List[int] = []
            try:
                for handle, size, existing_id in items:
                    if existing_id is not None:
                        alloc = self._allocs.get(existing_id)
                        if alloc is None or alloc.released:
                            raise KeyError(
                                f"reused alloc_id {existing_id} is no longer live"
                            )
                        alloc.version_refs += 1
                        resolved_ids.append(existing_id)
                    else:
                        aid = self._next_alloc_id
                        self._next_alloc_id += 1
                        self._allocs[aid] = _PoolAllocation(
                            alloc_id=aid,
                            handle=handle,
                            size=int(size),
                            release_fn=self._release_fn,
                            version_refs=1,
                        )
                        resolved_ids.append(aid)
                        created_ids.append(aid)
            except BaseException:
                # Roll back partial increments/creations without releasing caller handles
                for aid in resolved_ids:
                    if aid in created_ids:
                        self._allocs.pop(aid, None)
                    elif aid in self._allocs:
                        self._allocs[aid].version_refs -= 1
                raise
            ids_t = tuple(resolved_ids)
            self._version_allocs[version_key] = ids_t
            return ids_t

    def version_alloc_ids(self, version_key: Tuple[str, str]) -> Optional[Tuple[int, ...]]:
        with self._lock:
            return self._version_allocs.get(version_key)

    def unpin_version(self, version_key: Tuple[str, str]) -> int:
        """Drop ``version_refs`` for ``version_key`` and release unleased blocks.

        Returns the number of physical allocations released immediately.
        """
        to_release: List[_PoolAllocation] = []
        with self._lock:
            ids = self._version_allocs.pop(version_key, None)
            if ids is None:
                return 0
            for aid in ids:
                alloc = self._allocs.get(aid)
                if alloc is None:
                    continue
                alloc.version_refs = max(0, alloc.version_refs - 1)
                if alloc.version_refs == 0 and alloc.lease_refs == 0 and not alloc.released:
                    alloc.released = True
                    self._allocs.pop(aid, None)
                    to_release.append(alloc)
        for alloc in to_release:
            alloc.release_fn(alloc.handle)
        return len(to_release)

    def open_lease(
        self,
        version_key: Tuple[str, str],
        *,
        owner_tag: str = "",
    ) -> Tuple[int, int, int]:
        """Acquire a lease covering ALL allocations of ``version_key``.

        Returns ``(lease_id, r_fd, w_fd)``. The caller MUST:
        1. Watch ``r_fd`` in its selector (or call ``poll_expired_leases``).
        2. Send ``w_fd`` over ``SCM_RIGHTS`` BEFORE closing the daemon's ``w_fd``.
        3. Call ``abort_lease(lease_id)`` if sending fails.
        4. Always ``os.close(w_fd)`` in a ``finally`` block after ``send_fds``.
        """
        r_fd, w_fd = os.pipe()
        try:
            os.set_blocking(r_fd, False)
            with self._lock:
                ids = self._version_allocs.get(version_key)
                if ids is None:
                    raise KeyError(f"version {version_key!r} is not pinned in pool")
                for aid in ids:
                    alloc = self._allocs.get(aid)
                    if alloc is None or alloc.released:
                        raise RuntimeError(
                            f"allocation {aid} of version {version_key!r} is already released"
                        )
                for aid in ids:
                    self._allocs[aid].lease_refs += 1
                lease_id = self._next_lease_id
                self._next_lease_id += 1
                lease = _ActiveLease(
                    lease_id=lease_id,
                    r_fd=r_fd,
                    alloc_ids=ids,
                    owner_tag=owner_tag,
                    version_key=version_key,
                )
                self._leases[lease_id] = lease
                self._lease_by_rfd[r_fd] = lease_id
        except BaseException:
            os.close(r_fd)
            os.close(w_fd)
            raise
        return lease_id, r_fd, w_fd

    def _release_lease_locked(
        self, lease: _ActiveLease
    ) -> List[_PoolAllocation]:
        if lease.closed:
            return []
        lease.closed = True
        self._leases.pop(lease.lease_id, None)
        self._lease_by_rfd.pop(lease.r_fd, None)
        to_release: List[_PoolAllocation] = []
        for aid in lease.alloc_ids:
            alloc = self._allocs.get(aid)
            if alloc is None:
                continue
            alloc.lease_refs = max(0, alloc.lease_refs - 1)
            if alloc.version_refs == 0 and alloc.lease_refs == 0 and not alloc.released:
                alloc.released = True
                self._allocs.pop(aid, None)
                to_release.append(alloc)
        return to_release

    def abort_lease(self, lease_id: int) -> int:
        """Roll back a lease whose ``send_fds`` failed before delivery."""
        to_release: List[_PoolAllocation] = []
        r_fd: Optional[int] = None
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None or lease.closed:
                return 0
            r_fd = lease.r_fd
            to_release = self._release_lease_locked(lease)
        if r_fd is not None:
            try:
                os.close(r_fd)
            except OSError:
                pass
        for alloc in to_release:
            alloc.release_fn(alloc.handle)
        return len(to_release)

    def on_lease_fd_event(
        self,
        r_fd: int,
        *,
        on_expired: Optional[Callable[[int], None]] = None,
    ) -> Tuple[bool, int]:
        """Handle a readability/POLLHUP event on ``r_fd``.

        Returns ``(expired, released_alloc_count)``. Invokes ``on_expired(r_fd)``
        (e.g. ``selector.unregister``) BEFORE ``os.close(r_fd)`` so a recycled FD
        number can never collide with a stale selector registration.
        """
        try:
            data = os.read(r_fd, 64)
        except BlockingIOError:
            return False, 0
        except OSError:
            data = b""
        if data != b"":
            # Client wrote stray bytes without closing; keep lease alive.
            return False, 0
        to_release: List[_PoolAllocation] = []
        with self._lock:
            lease_id = self._lease_by_rfd.get(r_fd)
            if lease_id is None:
                return False, 0
            lease = self._leases.get(lease_id)
            if lease is None:
                return False, 0
            to_release = self._release_lease_locked(lease)
        if on_expired is not None:
            try:
                on_expired(r_fd)
            except Exception:
                logger.exception("on_expired callback failed for lease r_fd=%s", r_fd)
        try:
            os.close(r_fd)
        except OSError:
            pass
        for alloc in to_release:
            alloc.release_fn(alloc.handle)
        return True, len(to_release)

    def poll_expired_leases(
        self, *, on_expired: Optional[Callable[[int], None]] = None
    ) -> int:
        """Non-blocking sweep of all active lease read-ends for EOF."""
        with self._lock:
            rfds = list(self._lease_by_rfd.keys())
        if not rfds:
            return 0
        try:
            ready, _, _ = select.select(rfds, [], [], 0.0)
        except (OSError, ValueError):
            ready = rfds
        expired = 0
        for r_fd in ready:
            did_expire, _ = self.on_lease_fd_event(r_fd, on_expired=on_expired)
            if did_expire:
                expired += 1
        return expired

    def pin_internal(self, version_key: Tuple[str, str]) -> Tuple[int, ...]:
        """Hold an in-process reference on all allocations of ``version_key``
        (e.g. while ``_rebalance_experts_impl`` reads and reuses parent handles)
        so concurrent ``evict`` cannot release them mid-operation. Pair with
        ``unpin_internal(alloc_ids)`` in a ``finally`` block."""
        with self._lock:
            ids = self._version_allocs.get(version_key)
            if ids is None:
                raise KeyError(f"version {version_key!r} is not pinned in pool")
            for aid in ids:
                alloc = self._allocs.get(aid)
                if alloc is None or alloc.released:
                    raise RuntimeError(
                        f"allocation {aid} of version {version_key!r} is already released"
                    )
            for aid in ids:
                self._allocs[aid].lease_refs += 1
            return ids

    def unpin_internal(self, alloc_ids: Sequence[int]) -> int:
        """Release an in-process pin acquired via ``pin_internal``."""
        to_release: List[_PoolAllocation] = []
        with self._lock:
            for aid in alloc_ids:
                alloc = self._allocs.get(int(aid))
                if alloc is None:
                    continue
                alloc.lease_refs = max(0, alloc.lease_refs - 1)
                if (
                    alloc.version_refs == 0
                    and alloc.lease_refs == 0
                    and not alloc.released
                ):
                    alloc.released = True
                    self._allocs.pop(int(aid), None)
                    to_release.append(alloc)
        for alloc in to_release:
            alloc.release_fn(alloc.handle)
        return len(to_release)

    def close_all(self) -> None:
        """Shutdown: close every remaining lease fd and release all live handles."""
        with self._lock:
            rfds = [lease.r_fd for lease in self._leases.values() if not lease.closed]
            for lease in self._leases.values():
                lease.closed = True
            self._leases.clear()
            self._lease_by_rfd.clear()
            self._version_allocs.clear()
            allocs = [a for a in self._allocs.values() if not a.released]
            for a in allocs:
                a.released = True
            self._allocs.clear()
        for r_fd in rfds:
            try:
                os.close(r_fd)
            except OSError:
                pass
        for alloc in allocs:
            alloc.release_fn(alloc.handle)

    @property
    def active_lease_count(self) -> int:
        with self._lock:
            return len(self._leases)

    def leased_version_keys(self) -> set:
        """Return every ``(tag, version)`` key that currently has an active
        reader lease opened directly against that version (never falsely
        pinning unrelated versions that merely share static EPLB blocks)."""
        with self._lock:
            return {
                lease.version_key
                for lease in self._leases.values()
                if not lease.closed and lease.version_key is not None
            }

    @property
    def live_alloc_count(self) -> int:
        with self._lock:
            return len(self._allocs)

    @property
    def live_bytes(self) -> int:
        with self._lock:
            return sum(a.size for a in self._allocs.values())

    @property
    def pinned_versions(self) -> List[Tuple[str, str]]:
        with self._lock:
            return list(self._version_allocs.keys())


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


def _verify_raw_ro_storages(
    manifest: SnapshotManifest, storages: Dict[str, torch.Tensor]
) -> None:
    """Validate byte layout and BLAKE3 content digests for read-only Tier 1
    storages before any slice is copied into a target model."""
    if set(storages) != set(manifest.storages):
        raise RuntimeError(
            "the owner's storages are not the manifest's: "
            f"{sorted(storages)[:5]} vs {sorted(manifest.storages)[:5]}"
        )
    digested = []
    for name, meta in manifest.storages.items():
        tensor = storages[name]
        if (
            tensor.dtype != torch.uint8
            or tensor.dim() != 1
            or tensor.storage_offset() != 0
            or tensor.numel() != meta.nbytes
            or (meta.nbytes > 1 and tensor.stride() != (1,))
        ):
            raise RuntimeError(f"storage {name}: not {meta.nbytes} bytes")
        if meta.digest is not None:
            digested.append((name, tensor, meta.digest))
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

    def fetch_raw_ro(self, *, manifest: SnapshotManifest) -> Dict[str, torch.Tensor]:
        """Reader (Tier 1 cross-parallelism): return read-only uint8 views of
        each storage WITHOUT copying the whole source model onto this GPU."""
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
        out: Dict[str, torch.Tensor] = {}
        for name, handle in handles.items():
            out[name] = MultiprocessingSerializer.deserialize(handle)
        for name, raw_bytes in host.items():
            out[name] = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
        _verify_raw_ro_storages(manifest, out)
        self._fetched = out
        return dict(out)

    def close(self) -> None:
        self._storages, self._host, self._fetched = {}, {}, {}

    @property
    def zero_copy(self) -> bool:
        return self._mapped


@dataclasses.dataclass
class PreparedVmmSwap:
    """Staged VMM hot-swap payload fetched before Vote 1 (zero side effects)."""

    manifest: SnapshotManifest
    entries: Dict[str, Dict[str, Any]]
    alloc_sizes: List[int]
    alloc_indices: List[int]
    alloc_fds: List[int]
    host_bytes: Dict[str, bytes]
    device: torch.device
    lease_fd: Optional[int] = None
    old_lease_fd: Optional[int] = None
    alloc_ids: Optional[Tuple[int, ...]] = None
    daemon_instance_id: Optional[str] = None
    applied: bool = False

    def abort(self) -> None:
        """Close any unconsumed FDs and staged lease FD; if already applied
        (Vote 2/3 failure entering corrupted state), also close ``old_lease_fd``
        so superseded GPU blocks do not stay pinned."""
        fds, self.alloc_fds = self.alloc_fds, []
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        if self.lease_fd is not None:
            fd, self.lease_fd = self.lease_fd, None
            try:
                os.close(fd)
            except OSError:
                pass
        if self.applied and self.old_lease_fd is not None:
            self.close_old_lease()

    def close_old_lease(self) -> None:
        """Release the superseded lease FD after Vote 3 commit."""
        if self.old_lease_fd is not None:
            fd, self.old_lease_fd = self.old_lease_fd, None
            try:
                os.close(fd)
            except OSError:
                pass


class VmmFdTransport(WeightTransport):
    """CUDA VMM allocations shared by file descriptor.

    Owner: publish packs the storages into exportable allocations (and
    consumes them); send_payload sends their layout and one fresh fd per
    allocation (plus an optional pipe lease write-end fd). Reader: made with
    ``request`` like TorchIpcTransport; fetch maps the owner's allocations
    read-only and retains the VA reservation and lease fd so runtime hot-swap
    and Sleep/Wake can unmap/remap physical pages at the exact same virtual
    addresses without breaking CUDA Graphs."""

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
        self._lease_fd: Optional[int] = None
        self._pinned_layout: Optional[PinnedVmmLayout] = None
        # Owner: pool alloc_ids per allocation index; Reader: currently mapped alloc_ids.
        self._alloc_ids: Optional[Tuple[int, ...]] = None
        self._daemon_instance_id: Optional[str] = None
        # Reader-side non-shared storages (private GPU copies & host storages),
        # updated in-place via .copy_() on hot-swap to keep data_ptr() invariant.
        self._local_storages: Dict[str, torch.Tensor] = {}
        self._host_storage_names: Set[str] = set()

    @property
    def alloc_ids(self) -> Optional[Tuple[int, ...]]:
        return self._alloc_ids

    @property
    def daemon_instance_id(self) -> Optional[str]:
        return self._daemon_instance_id

    def set_alloc_ids(
        self, alloc_ids: Sequence[int], *, daemon_instance_id: Optional[str] = None
    ) -> None:
        self._alloc_ids = tuple(int(i) for i in alloc_ids)
        if daemon_instance_id is not None:
            self._daemon_instance_id = daemon_instance_id

    @property
    def backend(self) -> Optional[VmmFdTransportBackend]:
        return self._backend

    @property
    def pinned_layout(self) -> Optional[PinnedVmmLayout]:
        if self._pinned_layout is not None:
            return self._pinned_layout
        return self._backend.pinned_layout if self._backend is not None else None

    @property
    def has_lease(self) -> bool:
        return self._lease_fd is not None

    @property
    def is_suspended(self) -> bool:
        return self._backend is not None and not self._backend.is_mapped

    def attach_direct_vmm_stage(
        self,
        entries: Dict[str, Dict[str, Any]],
        pinned: PinnedVmmLayout,
    ) -> None:
        """Bind already-populated direct-VMM entries onto this transport."""
        self._host = {}
        self._entries = dict(entries)
        self._pinned_layout = pinned

    def publish(
        self,
        *,
        storages: Dict[str, torch.Tensor],
        metas: Optional[Dict[str, StorageMeta]] = None,
        pinned: Optional[PinnedVmmLayout] = None,
        storage_roles: Optional[Dict[str, str]] = None,
        changed_alloc_indices: Optional[Sequence[int]] = None,
        reuse_handles: Optional[Sequence[Any]] = None,
        release_owner_va: bool = False,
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
        if pinned is not None:
            self._entries, _ = self._backend.prepare_export_pinned(
                gpu,
                pinned,
                changed_alloc_indices=changed_alloc_indices,
                reuse_handles=reuse_handles,
                release_owner_va=release_owner_va,
            )
            self._pinned_layout = pinned
        else:
            if storage_roles is not None:
                self._entries = self._backend.prepare_export(
                    gpu, storage_roles=storage_roles
                )
            else:
                self._entries = self._backend.prepare_export(gpu)
            self._pinned_layout = self._backend.pinned_layout
            if release_owner_va:
                self._backend.unmap_owner_va()
        _check_payload_size(self.payload_nbytes())
        return {"kind": VMM_FD_BACKEND}

    def _payload(
        self,
        *,
        alloc_indices: Optional[Sequence[int]] = None,
        has_lease_fd: bool = False,
    ) -> Dict[str, Any]:
        assert self._backend is not None
        payload: Dict[str, Any] = {
            "entries": self._entries,
            "allocation_sizes": list(self._backend._alloc_sizes),
            "bytes": self._host,
        }
        if alloc_indices is not None:
            payload["alloc_indices"] = [int(i) for i in alloc_indices]
        if has_lease_fd:
            payload["has_lease_fd"] = True
        if self._alloc_ids is not None:
            payload["alloc_ids"] = list(self._alloc_ids)
        if self._daemon_instance_id is not None:
            payload["daemon_instance_id"] = self._daemon_instance_id
        pinned = self.pinned_layout
        if pinned is not None and any(r != "static" for r in pinned.alloc_roles):
            payload["allocation_roles"] = list(pinned.alloc_roles)
        return payload

    def payload_nbytes(self) -> int:
        """Owner: the size of one reader's payload message, the fds aside."""
        return len(pickle.dumps(self._payload(), protocol=pickle.HIGHEST_PROTOCOL))

    def send_payload(
        self,
        conn: socket.socket,
        *,
        alloc_indices: Optional[Sequence[int]] = None,
        lease_w_fd: Optional[int] = None,
    ) -> None:
        """Owner: send the layout, optional lease write-end fd, and allocation fds.

        When ``lease_w_fd`` is provided, the caller owns ``lease_w_fd`` and must
        close it in its own ``finally`` block AFTER this call returns.
        """
        assert self._backend is not None
        fds = (
            self._backend._export_fds()
            if alloc_indices is None
            else self._backend._export_fds(alloc_indices=alloc_indices)
        )
        try:
            send_msg(
                conn,
                self._payload(
                    alloc_indices=alloc_indices,
                    has_lease_fd=lease_w_fd is not None,
                ),
            )
            wire_fds = ([lease_w_fd] if lease_w_fd is not None else []) + fds
            send_fds(conn, wire_fds)
        finally:
            for fd in fds:
                os.close(fd)

    @staticmethod
    def _validate_entries_bytes(entries: Dict[str, Dict[str, Any]]) -> None:
        for name, entry in entries.items():
            # The owner exports each storage as one run of bytes.
            if (
                entry.get("dtype") != "uint8"
                or entry.get("shape") != [entry.get("storage_nbytes")]
                or entry.get("stride") != [1]
                or entry.get("storage_offset") != 0
            ):
                raise RuntimeError(f"storage {name}: not one run of bytes")

    def fetch(
        self, *, manifest: SnapshotManifest, device: torch.device
    ) -> Dict[str, torch.Tensor]:
        if self._request is None:
            raise RuntimeError("this transport was not made for a reader")
        backend = VmmFdTransportBackend()
        backend.read_only = True
        lease_fd: Optional[int] = None
        sock = self._request()
        try:
            meta = recv_msg(sock)
            sizes = meta["allocation_sizes"]
            # A bad layout or payload is refused before any fd is read; closing
            # the socket makes the kernel drop the fds still queued on it.
            validate_vmm_layout(meta["entries"], sizes)
            self._validate_entries_bytes(meta["entries"])
            host = meta.get("bytes")
            _check_payload(
                manifest,
                meta["entries"],
                host,
                {name: e["storage_nbytes"] for name, e in meta["entries"].items()},
            )
            raw_alloc_ids = meta.get("alloc_ids")
            alloc_ids = (
                tuple(int(i) for i in raw_alloc_ids)
                if isinstance(raw_alloc_ids, list) and len(raw_alloc_ids) == len(sizes)
                else None
            )
            daemon_instance_id = meta.get("daemon_instance_id")
            has_lease_fd = bool(meta.get("has_lease_fd", False))
            raw_fds = recv_fds(sock, len(sizes) + (1 if has_lease_fd else 0))
            if has_lease_fd:
                lease_fd, alloc_fds = raw_fds[0], raw_fds[1:]
            else:
                alloc_fds = raw_fds
            try:
                backend._map_imported(alloc_fds, sizes)
            finally:
                for fd in alloc_fds:
                    os.close(fd)
            imported = {
                name: backend.import_tensor(entry)
                for name, entry in meta["entries"].items()
            }
            fetched, self._mapped = _place_fetched(manifest, imported, host, device)
            pinned = PinnedVmmLayout.from_wire(
                meta["entries"], sizes, alloc_roles=meta.get("allocation_roles")
            )
            local_storages: Dict[str, torch.Tensor] = {}
            host_names: Set[str] = set()
            for name, tensor in fetched.items():
                if name in host:
                    local_storages[name] = tensor
                    host_names.add(name)
                elif (
                    name in imported
                    and tensor.untyped_storage().data_ptr()
                    != imported[name].untyped_storage().data_ptr()
                ):
                    local_storages[name] = tensor
        except BaseException:
            if lease_fd is not None:
                try:
                    os.close(lease_fd)
                except OSError:
                    pass
            backend.close()
            raise
        finally:
            sock.close()
        self._backend = backend
        self._lease_fd = lease_fd
        self._pinned_layout = pinned
        self._alloc_ids = alloc_ids
        self._daemon_instance_id = daemon_instance_id
        self._local_storages = local_storages
        self._host_storage_names = host_names
        return fetched

    def fetch_raw_ro(self, *, manifest: SnapshotManifest) -> Dict[str, torch.Tensor]:
        """Reader (Tier 1 cross-parallelism): map source VMM allocations
        read-only (local HBM or peer GPU via NVLink) WITHOUT copying the entire
        source model onto this GPU. Caller copies only matched component slices
        and closes this transport immediately afterwards."""
        if self._request is None:
            raise RuntimeError("this transport was not made for a reader")
        backend = VmmFdTransportBackend()
        backend.read_only = True
        lease_fd: Optional[int] = None
        sock = self._request()
        try:
            meta = recv_msg(sock)
            sizes = meta["allocation_sizes"]
            validate_vmm_layout(meta["entries"], sizes)
            self._validate_entries_bytes(meta["entries"])
            host = meta.get("bytes")
            _check_payload(
                manifest,
                meta["entries"],
                host,
                {name: e["storage_nbytes"] for name, e in meta["entries"].items()},
            )
            has_lease_fd = bool(meta.get("has_lease_fd", False))
            raw_fds = recv_fds(sock, len(sizes) + (1 if has_lease_fd else 0))
            if has_lease_fd:
                lease_fd, alloc_fds = raw_fds[0], raw_fds[1:]
            else:
                alloc_fds = raw_fds
            try:
                backend._map_imported(alloc_fds, sizes)
            finally:
                for fd in alloc_fds:
                    os.close(fd)
            out: Dict[str, torch.Tensor] = {
                name: backend.import_tensor(entry)
                for name, entry in meta["entries"].items()
            }
            for name, raw_bytes in (host or {}).items():
                out[name] = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
            _verify_raw_ro_storages(manifest, out)
        except BaseException:
            if lease_fd is not None:
                try:
                    os.close(lease_fd)
                except OSError:
                    pass
            backend.close()
            raise
        finally:
            sock.close()
        self._backend = backend
        self._lease_fd = lease_fd
        return out

    def suspend_vmm(self) -> None:
        """Reader (Mode A Sleep): unmap physical pages while keeping the VA
        reservation and close the active lease fd so the daemon can free pages."""
        if self._backend is not None:
            self._backend.unmap_pages()
        self._alloc_ids = None
        self._daemon_instance_id = None
        if self._lease_fd is not None:
            fd, self._lease_fd = self._lease_fd, None
            try:
                os.close(fd)
            except OSError:
                pass

    def prepare_hotswap_fetch(
        self,
        request_fn: Callable[[], socket.socket],
        *,
        manifest: SnapshotManifest,
        device: torch.device,
    ) -> PreparedVmmSwap:
        """Reader: fetch and validate new version FDs + lease WITHOUT touching
        the live mapping or closing the current lease (safe before Vote 1)."""
        if self._backend is None or self._pinned_layout is None:
            raise RuntimeError("vmm_fd transport has no active pinned reservation")
        sock = request_fn()
        lease_fd: Optional[int] = None
        alloc_fds: List[int] = []
        try:
            meta = recv_msg(sock)
            sizes = meta["allocation_sizes"]
            validate_vmm_layout(meta["entries"], sizes)
            self._validate_entries_bytes(meta["entries"])
            host = meta.get("bytes")
            _check_payload(
                manifest,
                meta["entries"],
                host,
                {name: e["storage_nbytes"] for name, e in meta["entries"].items()},
            )
            incoming_layout = PinnedVmmLayout.from_wire(
                meta["entries"], sizes, alloc_roles=meta.get("allocation_roles")
            )
            if incoming_layout.pack_digest != self._pinned_layout.pack_digest:
                raise RuntimeError(
                    "vmm_fd hot-swap refused: incoming VMM packing layout does "
                    "not match the pinned reservation geometry"
                )
            if set(host.keys()) != self._host_storage_names:
                raise RuntimeError(
                    "vmm_fd hot-swap refused: host storage set changed across versions"
                )
            for name, raw in host.items():
                target_t = self._local_storages.get(name)
                if target_t is None or target_t.numel() != len(raw):
                    raise RuntimeError(
                        f"vmm_fd hot-swap refused: host storage {name!r} size changed"
                    )
            alloc_indices = meta.get("alloc_indices")
            if alloc_indices is None:
                target_indices = list(range(len(sizes)))
            else:
                if (
                    not isinstance(alloc_indices, list)
                    or not all(isinstance(i, int) and not isinstance(i, bool) for i in alloc_indices)
                    or len(set(alloc_indices)) != len(alloc_indices)
                    or any(not (0 <= i < len(sizes)) for i in alloc_indices)
                ):
                    raise RuntimeError(f"invalid alloc_indices in hot-swap payload: {alloc_indices!r}")
                target_indices = list(alloc_indices)
            raw_alloc_ids = meta.get("alloc_ids")
            incoming_alloc_ids = (
                tuple(int(i) for i in raw_alloc_ids)
                if isinstance(raw_alloc_ids, list) and len(raw_alloc_ids) == len(sizes)
                else None
            )
            incoming_instance_id = meta.get("daemon_instance_id")
            if len(target_indices) < len(sizes):
                # Delta fetch is only sound if every skipped allocation belongs
                # to the SAME daemon instance and exact same physical alloc_id.
                skipped = [i for i in range(len(sizes)) if i not in set(target_indices)]
                if (
                    incoming_alloc_ids is None
                    or self._alloc_ids is None
                    or incoming_instance_id is None
                    or incoming_instance_id != self._daemon_instance_id
                    or any(
                        incoming_alloc_ids[i] != self._alloc_ids[i] for i in skipped
                    )
                ):
                    raise RuntimeError(
                        "vmm_fd delta hot-swap refused: skipped allocation(s) do not "
                        "share the same daemon instance and physical pool alloc_id"
                    )
            has_lease_fd = bool(meta.get("has_lease_fd", False))
            if not has_lease_fd:
                raise RuntimeError(
                    "vmm_fd hot-swap refused: daemon did not grant a pipe lease fd "
                    "(version not registered in VmmAllocationPool)"
                )
            raw_fds = recv_fds(sock, len(target_indices) + 1)
            lease_fd, alloc_fds = raw_fds[0], raw_fds[1:]
            target_sizes = [int(sizes[i]) for i in target_indices]
            return PreparedVmmSwap(
                manifest=manifest,
                entries=meta["entries"],
                alloc_sizes=target_sizes,
                alloc_indices=target_indices,
                alloc_fds=alloc_fds,
                host_bytes=host,
                device=device,
                lease_fd=lease_fd,
                alloc_ids=incoming_alloc_ids,
                daemon_instance_id=incoming_instance_id,
            )
        except BaseException:
            for fd in alloc_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if lease_fd is not None:
                try:
                    os.close(lease_fd)
                except OSError:
                    pass
            raise
        finally:
            sock.close()

    def apply_hotswap(self, prepared: PreparedVmmSwap) -> None:
        """Reader: remap VMM pages at the exact same VA and copy private/host
        storages in place. Keeps the old lease alive until ``commit_hotswap``."""
        if self._backend is None:
            raise RuntimeError("vmm_fd transport is closed")
        fds, prepared.alloc_fds = prepared.alloc_fds, []
        try:
            self._backend.remap_imported(
                fds, prepared.alloc_sizes, alloc_indices=prepared.alloc_indices
            )
        finally:
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass

        # In-place update of private GPU storages (via newly mapped VMM VA) and
        # host storages, keeping their data_ptr() invariant for CUDA Graphs.
        digested = []
        with torch.inference_mode():
            for name, dst in self._local_storages.items():
                meta = prepared.manifest.storages[name]
                if name in self._host_storage_names:
                    src = torch.frombuffer(
                        bytearray(prepared.host_bytes[name]), dtype=torch.uint8
                    )
                    dst.copy_(src)
                else:
                    src = self._backend.import_tensor(prepared.entries[name])
                    dst.copy_(src)
                if meta.digest is not None:
                    digested.append((name, dst, meta.digest))

        if digested:
            from .load_diff_format import storage_digests

            algorithms = {want.partition(":")[0] for _, _, want in digested}
            if algorithms != {"blake3"}:
                raise RuntimeError(
                    f"storage digests of unknown kind: {sorted(algorithms)}"
                )
            found = storage_digests([t for _, t, _ in digested])
            wrong = [
                name
                for (name, _, want), got in zip(digested, found)
                if want != f"blake3:{got.hex()}"
            ]
            if wrong:
                raise RuntimeError(
                    f"hot-swap local storages failed digest check: {wrong[:5]}"
                )

        prepared.old_lease_fd = self._lease_fd
        self._lease_fd = prepared.lease_fd
        prepared.lease_fd = None
        if prepared.alloc_ids is not None:
            self._alloc_ids = prepared.alloc_ids
        if prepared.daemon_instance_id is not None:
            self._daemon_instance_id = prepared.daemon_instance_id
        prepared.applied = True

    def commit_hotswap(self, prepared: PreparedVmmSwap) -> None:
        """Reader: finalize swap after Vote 3 by closing the old lease fd."""
        prepared.close_old_lease()

    def close(self) -> None:
        if self._lease_fd is not None:
            fd, self._lease_fd = self._lease_fd, None
            try:
                os.close(fd)
            except OSError:
                pass
        backend, self._backend = self._backend, None
        self._entries, self._host = {}, {}
        self._local_storages.clear()
        self._host_storage_names.clear()
        self._pinned_layout = None
        if backend is not None:
            backend.close()

    @property
    def zero_copy(self) -> bool:
        return self._mapped
