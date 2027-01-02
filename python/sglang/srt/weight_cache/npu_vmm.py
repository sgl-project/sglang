# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU VMM weight-cache transport using AscendCL shareable handles."""

from __future__ import annotations

import ctypes
import logging
import socket
import time
from collections.abc import Mapping, MutableMapping, Sequence
from functools import lru_cache
from typing import Any

import torch

from .protocol import send_msg
from .transport import (
    VMM_FD_BACKEND,
    VMM_FD_MAX_ALLOC_BYTES,
    WeightCacheTransportBackend,
    _prefix_offsets,
)
from .vmm_layout import (
    VmmPackPlan,
    VmmSlot,
    _is_int,
    parse_dtype,
    plan_vmm_pack,
    validate_vmm_layout,
)

logger = logging.getLogger(__name__)

_ACL_MEM_HANDLE_TYPE_NONE = 0
_ACL_MEM_ALLOCATION_TYPE_PINNED = 0
_ACL_HBM_MEM_HUGE = 4
_ACL_MEM_LOCATION_TYPE_DEVICE = 1
_ACL_RT_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1
_ACL_RT_VMM_EXPORT_FLAG_DEFAULT = 0
_NPU_FORMAT_ND = 2


class _AclMemLocation(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("type", ctypes.c_int32),
    ]


class _AclPhysicalMemProp(ctypes.Structure):
    _fields_ = [
        ("handleType", ctypes.c_int32),
        ("allocationType", ctypes.c_int32),
        ("memAttr", ctypes.c_int32),
        ("location", _AclMemLocation),
        ("reserve", ctypes.c_uint64),
    ]


def _check_acl(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{op} failed with aclError {rc}")


@lru_cache(maxsize=1)
def _acl():
    lib = ctypes.CDLL("libascendcl.so")
    prototypes = {
        "aclrtMemGetAllocationGranularity": [
            ctypes.POINTER(_AclPhysicalMemProp),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_size_t),
        ],
        "aclrtMallocPhysical": [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.POINTER(_AclPhysicalMemProp),
            ctypes.c_uint64,
        ],
        "aclrtFreePhysical": [ctypes.c_void_p],
        "aclrtReserveMemAddress": [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ],
        "aclrtReleaseMemAddress": [ctypes.c_void_p],
        "aclrtMapMem": [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ],
        "aclrtUnmapMem": [ctypes.c_void_p],
        "aclrtMemExportToShareableHandle": [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
        ],
        "aclrtMemImportFromShareableHandle": [
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
        ],
        "aclrtMemSetPidToShareableHandle": [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
        ],
        "aclrtDeviceGetBareTgid": [ctypes.POINTER(ctypes.c_int32)],
    }
    for name, argtypes in prototypes.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int32
    return lib


def _current_npu_device() -> int:
    return int(torch.npu.current_device())


def _npu_device(device_id: int) -> torch.device:
    return torch.device("npu", device_id)


def _npu_view_from_storage(
    storage: torch.UntypedStorage,
    dtype: torch.dtype,
    shape,
    stride,
    storage_offset: int = 0,
    npu_format: int = _NPU_FORMAT_ND,
) -> torch.Tensor:
    """Build an NPU tensor view without invoking PyTorch's CUDA-style .set_()."""
    import torch_npu

    return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
        {
            "dtype": dtype,
            "size": tuple(shape),
            "stride": tuple(stride),
            "storage_offset": storage_offset,
            "npu_format": npu_format,
        },
        storage,
    )


def _npu_tensor_from_pointer(
    pointer: int,
    nbytes: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Wrap a raw NPU device pointer as a 1-D ND tensor without taking ownership."""
    import torch_npu

    storage = torch_npu._C._construct_storage_from_data_pointer(pointer, device, nbytes)
    return _npu_view_from_storage(storage, torch.uint8, (nbytes,), (1,))


def _record_npu_formats(
    state_tensors: Mapping[str, tuple[torch.Tensor, bool]], plan: VmmPackPlan
) -> None:
    """Record non-ND NPU storage formats (e.g. FRACTAL_NZ) on the wire.

    ``_NPU_FORMAT_ND`` is the default format omitted from wire metadata to keep
    entries compact. Weights already stored in private NPU formats have their
    format recorded here so clients restore the original format zero-copy
    without an ``NZ -> ND -> NZ`` conversion.
    """
    import torch_npu

    for name, (tensor, _) in state_tensors.items():
        fmt = int(torch_npu.get_npu_format(tensor))
        if fmt != _NPU_FORMAT_ND:
            plan.entries[name]["npu_format"] = fmt


def _pack_npu_slot(slot: VmmSlot, dst: torch.Tensor) -> None:
    """Copy ``slot``'s NPU or staged host sources into ``dst``, then clear them.

    A ``VmmSlot`` describes one packed weight/buffer storage slice inside a VMM
    allocation. ``dst`` is a 1-D ``torch.uint8`` raw-byte view covering that
    slot so storages of any dtype or private NPU format copy verbatim before
    clients reconstruct typed views in :meth:`NpuVmmTransportBackend.import_tensor`.
    """
    if (
        dst.dtype != torch.uint8
        or dst.storage_offset() != 0
        or dst.untyped_storage().nbytes() != slot.nbytes
    ):
        raise ValueError("dst must be a uint8 tensor covering exactly the slot")
    for source, rel in slot.sources:
        nbytes = source.nbytes()
        if nbytes == 0:
            continue
        if source.device.type == "npu":
            # Construct an ND byte alias so non-ND storages (e.g. FRACTAL_NZ)
            # are copied verbatim instead of tripping format checks.
            src = _npu_tensor_from_pointer(
                source.data_ptr(), nbytes, device=source.device
            )
        else:
            src = torch.empty(0, dtype=torch.uint8, device=source.device).set_(source)
        dst[rel : rel + nbytes].copy_(src)
    slot.sources.clear()


class NpuVmmDriver:
    """AscendCL VMM driver using uint64 shareable handles and PID whitelists."""

    def __init__(self):
        self.lib = _acl()

    def prop(self, device_id: int) -> _AclPhysicalMemProp:
        return _AclPhysicalMemProp(
            _ACL_MEM_HANDLE_TYPE_NONE,
            _ACL_MEM_ALLOCATION_TYPE_PINNED,
            _ACL_HBM_MEM_HUGE,
            _AclMemLocation(int(device_id), _ACL_MEM_LOCATION_TYPE_DEVICE),
            0,
        )

    def imported_prop(self, device_id: int) -> _AclPhysicalMemProp:
        # aclrtMemGetAllocationPropertiesFromHandle rejects imported handles
        # (207000); both processes use pinned device allocations on this NPU.
        return self.prop(device_id)

    def granularity(self, prop: _AclPhysicalMemProp) -> int:
        gran = ctypes.c_size_t(0)
        _check_acl(
            self.lib.aclrtMemGetAllocationGranularity(
                ctypes.byref(prop),
                _ACL_RT_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                ctypes.byref(gran),
            ),
            "aclrtMemGetAllocationGranularity",
        )
        return int(gran.value)

    def prepare_allocation(self, device, size: int, slots) -> None:
        free_bytes, _ = torch.npu.mem_get_info(device)
        if size <= free_bytes:
            return

        logger.info(
            "[weight_cache] staging %.2f GiB via host for NPU VMM packing",
            size / (1 << 30),
        )
        for slot in slots:
            host = torch.empty(slot.nbytes, dtype=torch.uint8, device="cpu")
            _pack_npu_slot(slot, host)
            slot.sources.append((host.untyped_storage(), 0))
        torch.npu.empty_cache()
        free_bytes, _ = torch.npu.mem_get_info(device)
        if size > free_bytes:
            raise RuntimeError(
                f"NPU vmm_fd needs {size} bytes to pack an allocation but only "
                f"{free_bytes} bytes are free after staging its source weights"
            )

    def create(self, size: int, prop: _AclPhysicalMemProp) -> ctypes.c_void_p:
        handle = ctypes.c_void_p()
        _check_acl(
            self.lib.aclrtMallocPhysical(
                ctypes.byref(handle), size, ctypes.byref(prop), 0
            ),
            f"aclrtMallocPhysical({size} bytes)",
        )
        return handle

    def export_shareable_handle(self, handle) -> int:
        shareable = ctypes.c_uint64(0)
        _check_acl(
            self.lib.aclrtMemExportToShareableHandle(
                handle,
                _ACL_MEM_HANDLE_TYPE_NONE,
                _ACL_RT_VMM_EXPORT_FLAG_DEFAULT,
                ctypes.byref(shareable),
            ),
            "aclrtMemExportToShareableHandle",
        )
        return int(shareable.value)

    def set_pid_whitelist(self, shareable_handle: int, client_tgid: int) -> None:
        """Authorize a local-host process bare TGID to import ``shareable_handle``.

        ``client_tgid`` comes from ``aclrtDeviceGetBareTgid``, which returns the
        driver-level TGID unique across containers on the same host.
        """
        pid_arr = (ctypes.c_int32 * 1)(int(client_tgid))
        _check_acl(
            self.lib.aclrtMemSetPidToShareableHandle(int(shareable_handle), pid_arr, 1),
            "aclrtMemSetPidToShareableHandle",
        )

    def import_shareable_handle(
        self, shareable_handle: int, device_id: int
    ) -> ctypes.c_void_p:
        handle = ctypes.c_void_p()
        _check_acl(
            self.lib.aclrtMemImportFromShareableHandle(
                int(shareable_handle), int(device_id), ctypes.byref(handle)
            ),
            "aclrtMemImportFromShareableHandle",
        )
        return handle

    def get_bare_tgid(self) -> int:
        tgid = ctypes.c_int32(0)
        _check_acl(
            self.lib.aclrtDeviceGetBareTgid(ctypes.byref(tgid)),
            "aclrtDeviceGetBareTgid",
        )
        return int(tgid.value)

    def release(self, handle) -> None:
        if err := self.lib.aclrtFreePhysical(handle):
            logger.warning("aclrtFreePhysical -> %d", err)

    def reserve(self, size: int, prop: _AclPhysicalMemProp) -> NpuReservation:
        return NpuReservation(self, size, prop)


class NpuReservation:
    """Reserved AscendCL VMM address range and its mapped physical handles."""

    def __init__(self, driver: NpuVmmDriver, size: int, prop):
        self.driver = driver
        self.prop = prop
        self.mapped: list[int] = []
        self.handles: list[ctypes.c_void_p] = []
        va = ctypes.c_void_p()
        _check_acl(
            driver.lib.aclrtReserveMemAddress(ctypes.byref(va), size, 0, None, 0),
            "aclrtReserveMemAddress",
        )
        self.base = va.value

    def map(self, offset: int, size: int) -> ctypes.c_void_p:
        handle = self.driver.create(size, self.prop)
        try:
            self.map_existing(offset, size, handle)
        except BaseException:
            self.driver.release(handle)
            raise
        return handle

    def map_existing(self, offset: int, size: int, handle) -> None:
        ptr = self.base + offset
        _check_acl(
            self.driver.lib.aclrtMapMem(ctypes.c_void_p(ptr), size, 0, handle, 0),
            "aclrtMapMem",
        )
        self.mapped.append(ptr)
        # Always retain so close() frees the physical handle after unmapping
        # (aclrtFreePhysical returns 507899 while a range is still mapped).
        self.handles.append(handle)

    def close(self) -> None:
        if self.base is None:
            return
        lib = self.driver.lib
        for ptr in reversed(self.mapped):
            if err := lib.aclrtUnmapMem(ctypes.c_void_p(ptr)):
                logger.warning("aclrtUnmapMem -> %d", err)
        for handle in self.handles:
            self.driver.release(handle)
        if err := lib.aclrtReleaseMemAddress(ctypes.c_void_p(self.base)):
            logger.warning("aclrtReleaseMemAddress -> %d", err)
        self.base = None
        self.mapped.clear()
        self.handles.clear()


def get_npu_bare_tgid() -> int:
    """Return the process TGID as recognized by the Ascend NPU driver."""
    return NpuVmmDriver().get_bare_tgid()


class NpuVmmTransportBackend(WeightCacheTransportBackend):
    """Share NPU weights as AscendCL VMM allocations keyed by uint64 handles."""

    name = VMM_FD_BACKEND

    def __init__(
        self,
        *,
        device: torch.device | None = None,
        prop: Any = None,
        granularity: int = 0,
        max_alloc_bytes: int = VMM_FD_MAX_ALLOC_BYTES,
    ):
        self._driver = NpuVmmDriver()
        self._device = device
        self._prop = prop
        self._granularity = granularity
        self._max_alloc_bytes = max_alloc_bytes
        self._reservation = None
        self._shareable_handles: list[int] = []
        self._alloc_sizes: list[int] = []
        self._alloc_offsets: list[int] = []
        self._storages: dict[tuple[int, int, int], torch.UntypedStorage] = {}
        self.exported_bytes = 0

    @property
    def num_allocations(self) -> int:
        return len(self._alloc_sizes)

    def _log_pack_plan(self, plan: VmmPackPlan, free_bytes: int) -> None:
        """Log the sizes ``plan`` will allocate and the free device memory."""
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

    @classmethod
    def for_export(cls, device_id: int):
        backend = cls(device=_npu_device(device_id))
        driver = backend._driver
        backend._prop = driver.prop(device_id)
        backend._granularity = driver.granularity(backend._prop)
        handle = driver.create(backend._granularity, backend._prop)
        try:
            driver.export_shareable_handle(handle)
        finally:
            driver.release(handle)
        return backend

    def prepare_export(
        self, state_tensors: MutableMapping[str, tuple[torch.Tensor, bool]]
    ) -> dict[str, dict[str, Any]]:
        if self._reservation is not None:
            raise RuntimeError("vmm_fd state was already exported")
        tic = time.perf_counter()
        plan = plan_vmm_pack(
            state_tensors,
            device=self._device,
            granularity=self._granularity,
            max_alloc_bytes=self._max_alloc_bytes,
        )
        if state_tensors:
            _record_npu_formats(state_tensors, plan)
        state_tensors.clear()
        if not plan.alloc_sizes:
            return plan.entries

        torch.npu.empty_cache()
        free_bytes, _ = torch.npu.mem_get_info(self._device)
        self._log_pack_plan(plan, free_bytes)

        offsets = _prefix_offsets(plan.alloc_sizes)
        self._reservation = self._driver.reserve(sum(plan.alloc_sizes), self._prop)
        slots_by_alloc = [[] for _ in plan.alloc_sizes]
        for slot in plan.slots:
            slots_by_alloc[slot.alloc_index].append(slot)
        for alloc_index, size in enumerate(plan.alloc_sizes):
            slots = slots_by_alloc[alloc_index]
            self._driver.prepare_allocation(self._device, size, slots)
            handle = self._reservation.map(offsets[alloc_index], size)
            self._shareable_handles.append(self._driver.export_shareable_handle(handle))
            alloc_base = self._reservation.base + offsets[alloc_index]
            for slot in slots:
                dst = _npu_tensor_from_pointer(
                    alloc_base + slot.offset,
                    slot.nbytes,
                    device=self._device,
                )
                _pack_npu_slot(slot, dst)
            torch.npu.synchronize(self._device)
            torch.npu.empty_cache()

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

    def send_fetch_state_response(
        self,
        conn: socket.socket,
        *,
        config: dict[str, Any],
        entries: dict[str, dict[str, Any]],
        pid: int,
        preloaded_weights_bytes: int = 0,
        client_tgid: int | None = None,
    ) -> None:
        if self._shareable_handles and client_tgid is None:
            raise RuntimeError(
                "[weight_cache] NPU vmm_fd requires client_tgid in fetch_state"
            )
        # Fetches arrive over an AF_UNIX socket, so the client is on this host
        # and its TGID uniquely identifies it.
        for shareable_handle in self._shareable_handles:
            self._driver.set_pid_whitelist(shareable_handle, int(client_tgid))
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
                "shareable_handles": list(self._shareable_handles),
            },
        )

    def recv_fetch_state_response(
        self, sock: socket.socket, result: dict[str, Any]
    ) -> dict[str, Any]:
        sizes = result.get("allocation_sizes")
        validate_vmm_layout(result["entries"], sizes)
        for name, entry in result["entries"].items():
            if "npu_format" in entry and (
                not _is_int(entry["npu_format"]) or entry["npu_format"] < 0
            ):
                raise ValueError(
                    f"vmm_fd entry {name!r} has invalid npu_format: "
                    f"{entry['npu_format']!r}"
                )
        shareable_handles = result.get("shareable_handles")
        if (
            not isinstance(shareable_handles, list)
            or len(shareable_handles) != len(sizes)
            or not all(_is_int(h) and h >= 0 for h in shareable_handles)
        ):
            raise ValueError(
                f"invalid vmm_fd shareable_handles: {shareable_handles!r} "
                f"for allocation_sizes {sizes!r}"
            )
        self._map_imported(shareable_handles, sizes)
        return result

    def _map_imported(
        self, shareable_handles: Sequence[int], sizes: Sequence[int]
    ) -> None:
        driver = self._driver
        tic = time.perf_counter()
        if self._reservation is not None:
            raise RuntimeError("vmm_fd backend already holds a mapping")
        device_id = _current_npu_device()
        self._device = _npu_device(device_id)
        if not sizes:
            return
        offsets = _prefix_offsets(sizes)
        handles = []
        mapped_count = 0
        try:
            for sh in shareable_handles:
                handles.append(driver.import_shareable_handle(sh, device_id))
            prop = driver.imported_prop(device_id)
            granularity = driver.granularity(prop)
            if any(size % granularity for size in sizes):
                raise RuntimeError(
                    f"vmm_fd allocation sizes {list(sizes)} are not multiples of "
                    f"the {granularity}-byte allocation granularity"
                )
            reservation = driver.reserve(sum(sizes), prop)
            try:
                for handle, offset, size in zip(handles, offsets, sizes):
                    reservation.map_existing(offset, size, handle)
                    mapped_count += 1
            except BaseException:
                reservation.close()
                raise
        except BaseException:
            # Unmapped handles are not yet tracked by reservation.handles.
            for handle in handles[mapped_count:]:
                driver.release(handle)
            raise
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

    def import_tensor(self, entry: dict[str, Any]) -> torch.Tensor:
        if self._reservation is None:
            raise RuntimeError("vmm_fd: no allocation is mapped")
        key = (entry["alloc_index"], entry["offset"], entry["storage_nbytes"])
        storage = self._storages.get(key)
        if storage is None:
            alloc_index, offset, nbytes = key
            pointer = self._reservation.base + self._alloc_offsets[alloc_index]
            storage = _npu_tensor_from_pointer(
                pointer + offset, nbytes, device=self._device
            ).untyped_storage()
            self._storages[key] = storage
        return _npu_view_from_storage(
            storage,
            parse_dtype(entry["dtype"]),
            entry["shape"],
            entry["stride"],
            entry["storage_offset"],
            entry.get("npu_format", _NPU_FORMAT_ND),
        )

    def close(self) -> None:
        self._shareable_handles.clear()
        self._storages.clear()
        reservation, self._reservation = self._reservation, None
        if reservation is not None:
            reservation.close()
