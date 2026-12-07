# SPDX-License-Identifier: Apache-2.0
"""Device-specific POSIX-fd VMM operations for the weight cache."""

_GRANULARITY_PROBE_BYTES = 1 << 40  # above any real allocation, so the
# driver reports its largest page size rather than one sized to a request.

import ctypes
import logging

import torch

from .vmm_layout import SLOT_ALIGNMENT, pack_slot

logger = logging.getLogger(__name__)


class CudaVmmDriver:
    # cuMemMap takes its own reference to the memory, so an importer can drop
    # its handle as soon as the mapping exists.
    mapping_holds_reference = True

    def __init__(self):
        from sglang.srt.utils import cuda_vmm_utils

        self.cuda = cuda_vmm_utils

    def prepare_allocation(self, device, size, slots):
        pass

    def handle_type(self):
        return self.cuda._get_cuda_driver().CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

    def prop(self, device_id):
        return self.cuda.make_device_allocation_prop(
            device_id, handle_types=int(self.handle_type())
        )

    def imported_prop(self, handle, device_id):
        return self.cuda.check_drv(
            self.cuda._get_cuda_driver().cuMemGetAllocationPropertiesFromHandle(handle),
            "cuMemGetAllocationPropertiesFromHandle",
        )

    def granularity(self, prop):
        return self.cuda.get_allocation_granularity(prop)

    def create(self, size, prop):
        return self.cuda.check_drv(
            self.cuda._get_cuda_driver().cuMemCreate(size, prop, 0), "cuMemCreate"
        )

    def export_fd(self, handle):
        return int(
            self.cuda.check_drv(
                self.cuda._get_cuda_driver().cuMemExportToShareableHandle(
                    handle, self.handle_type(), 0
                ),
                "cuMemExportToShareableHandle",
            )
        )

    def import_fd(self, fd, size=None, device_id=None):
        return self.cuda.check_drv(
            self.cuda._get_cuda_driver().cuMemImportFromShareableHandle(
                fd, self.handle_type()
            ),
            "cuMemImportFromShareableHandle",
        )

    def release(self, handle):
        self.cuda.check_drv(
            self.cuda._get_cuda_driver().cuMemRelease(handle), "cuMemRelease"
        )

    def reserve(self, size, prop, device_id, granularity, *, importing=False):
        return self.cuda.VmmReservation(size, prop, device_id, alignment=granularity)


class HipVmmDriver:
    # hipMemMap follows cuMemMap here.
    mapping_holds_reference = True

    def __init__(self):
        from sglang.srt.utils import hip_vmm_utils

        self.hip = hip_vmm_utils
        self.lib = hip_vmm_utils._hip()

    def prop(self, device_id):
        hip = self.hip
        prop = hip._HipMemAllocationProp()
        prop.type = hip._HIP_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = hip._HIP_MEM_HANDLE_TYPE_POSIX_FD
        prop.location = hip._HipMemLocation(
            hip._HIP_MEM_LOCATION_TYPE_DEVICE, device_id
        )
        return prop

    def imported_prop(self, handle, device_id):
        # Both processes use pinned device allocations on this rank's GPU.
        return self.prop(device_id)

    def granularity(self, prop):
        return self.hip.hip_allocation_granularity(prop)

    def prepare_allocation(self, device, size, slots):
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if size <= free_bytes:
            return

        # Bound the spill to the allocation being packed. A cached allocator
        # segment can stay live after a previous allocation copied its slots.
        logger.info(
            "[weight_cache] staging %.2f GiB via host for HIP VMM packing",
            size / (1 << 30),
        )
        for slot in slots:
            host = torch.empty(slot.nbytes, dtype=torch.uint8, device="cpu")
            pack_slot(slot, host)
            slot.sources.append((host.untyped_storage(), 0))
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if size > free_bytes:
            raise RuntimeError(
                f"HIP vmm_fd needs {size} bytes to pack an allocation but only "
                f"{free_bytes} bytes are free after staging its source weights"
            )

    def create(self, size, prop):
        handle = ctypes.c_void_p()
        self.hip._check(
            self.lib.hipMemCreate(ctypes.byref(handle), size, ctypes.byref(prop), 0),
            f"hipMemCreate({size} bytes)",
        )
        return handle

    def export_fd(self, handle):
        return self.hip.export_hip_posix_fd(handle)

    def import_fd(self, fd, size=None, device_id=None):
        return self.hip.import_hip_posix_fd(fd)

    def release(self, handle):
        if err := self.lib.hipMemRelease(handle):
            logger.warning("hipMemRelease -> %d", err)

    def reserve(self, size, prop, device_id, granularity, *, importing=False):
        return HipReservation(self, size, prop, granularity, importing)


class HipReservation:
    def __init__(self, driver, size, prop, granularity, importing):
        self.driver = driver
        self.size = size
        self.prop = prop
        self.mapped = []
        self.handles = []
        self.access = driver.hip._HipMemAccessDesc()
        self.access.location = prop.location
        # hipMemAccessFlagsProtRead for engine views, ProtReadWrite for packing.
        self.access.flags = (
            driver.hip._HIP_MEM_ACCESS_FLAGS_PROT_READ
            if importing
            else driver.hip._HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE
        )
        va = ctypes.c_void_p()
        driver.hip._check(
            driver.lib.hipMemAddressReserve(
                ctypes.byref(va), size, granularity, None, 0
            ),
            "hipMemAddressReserve",
        )
        self.base = va.value

    def map(self, offset, size, *, retain_handle):
        handle = self.driver.create(size, self.prop)
        try:
            self.map_existing(offset, size, handle)
        except BaseException:
            self.driver.release(handle)
            raise
        if retain_handle:
            self.handles.append(handle)
            return handle
        self.driver.release(handle)
        return None

    def map_existing(self, offset, size, handle):
        ptr = self.base + offset
        drv = self.driver
        drv.hip._check(drv.lib.hipMemMap(ptr, size, 0, handle, 0), "hipMemMap")
        self.mapped.append((ptr, size))
        drv.hip._check(
            drv.lib.hipMemSetAccess(ptr, size, ctypes.byref(self.access), 1),
            "hipMemSetAccess",
        )

    def close(self):
        if self.base is None:
            return
        lib = self.driver.lib
        for ptr, size in reversed(self.mapped):
            if err := lib.hipMemUnmap(ptr, size):
                logger.warning("hipMemUnmap -> %d", err)
        for handle in self.handles:
            self.driver.release(handle)
        if err := lib.hipMemAddressFree(self.base, self.size):
            logger.warning("hipMemAddressFree -> %d", err)
        self.base = None
        self.mapped.clear()
        self.handles.clear()


class XpuVmmDriver:
    """Level Zero physical memory shared as dma-buf file descriptors.

    Intel XPU has no CUDA-style allocation property struct, so ``prop`` here is
    just the device index that ``xpu_vmm_utils`` takes; the rest of the protocol
    maps one-to-one onto Level Zero. Unlike CUDA and HIP, the import side needs
    the allocation size, because ``zePhysicalMemCreate`` with an import fd takes
    it as an argument rather than recovering it from the handle.
    """

    # zeVirtualMemMap does not take a reference: the physical handle is what
    # keeps the dma-buf alive, so an importer must hold it for as long as the
    # mapping lives. That is what lets the engine outlive the daemon.
    mapping_holds_reference = False

    def __init__(self):
        from sglang.srt.utils import xpu_vmm_utils

        self.xpu = xpu_vmm_utils
        if reason := xpu_vmm_utils.vmm_unsupported_reason():
            raise RuntimeError(f"Level Zero VMM weight sharing unavailable: {reason}")
        self.check_device_indices()

    def check_device_indices(self) -> None:
        """Refuse a mismatch between the torch and Level Zero device lists.

        Allocations are addressed by the torch device index, and
        ``xpu_vmm_utils`` indexes the driver's own list. ZE_AFFINITY_MASK can
        shorten one without the other, which would silently put the weights on
        another card.
        """
        torch_count = torch.xpu.device_count()
        level_zero_count = self.xpu.device_count()
        if torch_count != level_zero_count:
            raise RuntimeError(
                f"[weight_cache] vmm_fd: torch sees {torch_count} XPU device(s) "
                f"and the Level Zero driver {level_zero_count}, so a torch "
                f"device index does not name the same card in both. Unset "
                f"ZE_AFFINITY_MASK, or set it so both lists match."
            )

    def prepare_allocation(self, device, size, slots):
        # No host staging: the daemon packs straight into the Level Zero
        # allocation, and there is no cached-segment spill to work around.
        pass

    def prop(self, device_id):
        return int(device_id)

    def imported_prop(self, handle, device_id):
        # Both sides allocate on this rank's device, so the device index that
        # the reservation needs is all the "property" there is.
        return int(device_id)

    def granularity(self, prop):
        granularity = self.xpu.query_page_size(
            _GRANULARITY_PROBE_BYTES, device_index=prop
        )
        if granularity % SLOT_ALIGNMENT:
            raise RuntimeError(
                f"[weight_cache] vmm_fd: the Level Zero page size {granularity} "
                f"is not a multiple of the {SLOT_ALIGNMENT}-byte slot "
                f"alignment, so a packed tensor could not keep the alignment "
                f"it was loaded with."
            )
        return granularity

    def create(self, size, prop):
        physical = self.xpu.PhysicalMemory.create(
            size, device_index=prop, exportable=True
        )
        if physical.size != size:
            # create() pads to its own page size. The padded bytes would be
            # allocated but unmapped, and the fd would carry a buffer larger
            # than the size the engine imports it with.
            physical.close()
            raise RuntimeError(
                f"[weight_cache] vmm_fd: Level Zero padded a {size}-byte "
                f"allocation to {physical.size} bytes, so the requested "
                f"alignment is below its page size {physical.page_size}."
            )
        return physical

    def export_fd(self, handle):
        return handle.export_dma_buf()

    def import_fd(self, fd, size=None, device_id=None):
        # The device matters here, unlike on CUDA and HIP: zePhysicalMemCreate
        # binds the imported allocation to a device, and the default would bind
        # every import to device 0 while the reservation that maps it belongs to
        # this rank's device. A kernel on any other device then faults
        # (UR_RESULT_ERROR_DEVICE_LOST) rather than returning wrong numbers.
        if size is None:
            raise ValueError("Level Zero import needs the allocation size")
        if device_id is None:
            raise ValueError("Level Zero import needs the importing device")
        return self.xpu.PhysicalMemory.from_dma_buf(
            fd, size, device_index=int(device_id)
        )

    def release(self, handle):
        # Closing only drops this process's reference; the driver keeps the
        # memory alive while any mapping of it survives, which is what lets the
        # engine outlive the daemon.
        try:
            handle.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Level Zero physical memory close -> %s", exc)

    def reserve(self, size, prop, device_id, granularity, *, importing=False):
        # `prop` is the device index on XPU, and unlike `device_id` it is never
        # None, so it is the authority for which card this reservation is on.
        return XpuReservation(self, size, int(prop), granularity, importing)


class XpuReservation:
    """One Level Zero virtual range holding every packed allocation."""

    def __init__(self, driver, size, device_index, granularity, importing):
        self.driver = driver
        self.size = size
        self.device_index = device_index
        self._access = (
            driver.xpu.ACCESS_READONLY if importing else driver.xpu.ACCESS_READWRITE
        )
        self._reservation = driver.xpu.VirtualReservation(
            size, device_index=device_index
        )
        if granularity % self._reservation.page_size:
            self._reservation.close()
            raise RuntimeError(
                f"[weight_cache] vmm_fd: the Level Zero page size for a "
                f"{size}-byte reservation is {self._reservation.page_size}, "
                f"which does not divide the {granularity}-byte allocation "
                f"alignment, so the allocations would not land on its pages."
            )
        self._physicals = []

    @property
    def base(self):
        return self._reservation.ptr

    def map(self, offset, size, *, retain_handle):
        physical = self.driver.create(size, self.device_index)
        try:
            self.map_existing(offset, size, physical)
        except self.driver.xpu.ZeVmmError as exc:
            self.driver.release(physical)
            # Only the packing side explains itself this way. Level Zero
            # commits device memory at map time rather than at
            # zePhysicalMemCreate, so create() succeeding said nothing about
            # capacity and the first sign of a too-small card is here.
            raise RuntimeError(
                f"[weight_cache] vmm_fd: could not map a {size}-byte allocation "
                f"at offset {offset} on XPU device {self.device_index} with "
                f"{self._free_bytes()} bytes free. Level Zero commits device "
                f"memory here, not at zePhysicalMemCreate, so the allocation "
                f"succeeding said nothing about capacity: {exc}"
            ) from exc
        except BaseException:
            self.driver.release(physical)
            raise
        if retain_handle:
            return physical
        # The mapping holds its own driver reference, so dropping ours here
        # does not unmap it.
        self.driver.release(physical)
        return None

    def map_existing(self, offset, size, handle):
        # The import side lets ZeVmmError through: transport.py unwinds the
        # whole reservation around this call, and the driver's own message
        # already names the failing Level Zero entry point.
        self._reservation.map(handle, offset=offset, size=size, access=self._access)
        self._physicals.append(handle)

    def _free_bytes(self):
        """Free device memory for the map-failure message, or "unknown".

        Only ever called while raising, so it must not raise itself and mask
        the real error -- a platform that cannot answer is not a failure here.
        """
        try:
            from sglang.srt.platforms import current_platform

            return current_platform.get_available_memory(self.device_index)[0]
        except Exception:  # noqa: BLE001
            return "an unknown number of"

    def close(self):
        if self._reservation is None:
            return
        try:
            self._reservation.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Level Zero reservation close -> %s", exc)
        for physical in self._physicals:
            self.driver.release(physical)
        self._reservation = None
        self._physicals.clear()
