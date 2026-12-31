# SPDX-License-Identifier: Apache-2.0
"""Device-specific POSIX-fd VMM operations for the weight cache."""

import ctypes
import logging

import torch

from .vmm_layout import pack_slot

logger = logging.getLogger(__name__)


class CudaVmmDriver:
    def __init__(self, *, read_only=False):
        from sglang.srt.utils import cuda_vmm_utils

        self.cuda = cuda_vmm_utils
        self.read_only = read_only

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

    def import_fd(self, fd):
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

    def reserve(
        self,
        size,
        prop,
        device_id,
        granularity,
        *,
        importing=False,
        requested_address=0,
    ):
        if requested_address and (
            requested_address % granularity or requested_address + size > (1 << 64)
        ):
            raise ValueError(
                f"vmm_fd requires a valid address range aligned to {granularity} bytes"
            )
        return self.cuda.VmmReservation(
            size,
            prop,
            device_id,
            alignment=granularity,
            requested_address=requested_address,
            read_only=importing and self.read_only,
        )


class HipVmmDriver:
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

    def import_fd(self, fd):
        return self.hip.import_hip_posix_fd(fd)

    def release(self, handle):
        if err := self.lib.hipMemRelease(handle):
            logger.warning("hipMemRelease -> %d", err)

    def reserve(
        self,
        size,
        prop,
        device_id,
        granularity,
        *,
        importing=False,
        requested_address=0,
    ):
        if requested_address:
            raise NotImplementedError("Requested vmm_fd addresses require CUDA")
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
