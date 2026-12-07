# SPDX-License-Identifier: Apache-2.0
# Host registration and chunked addresses adapted from vllm-ascend Engram.
"""ModelSlim INT8/E8M0 Engram shards mapped into an Ascend A2/A3 NPU."""

import ctypes
import weakref

import torch

from sglang.kernels.ops.embeddings.engram_gather_npu import engram_gather_host_int8

_ACL_HOST_REG_MAPPED = 0x2
_HOST_ALIGNMENT = 64 * 1024
# A 910B driver can reject a single registration above ~5.8 GiB. Keep
# registration boundaries aligned with both the weight and scale gather chunks.
_REGISTER_BYTES = 1 << 30


class _HostAllocation:
    def __init__(self, device):
        self.device = device
        self.registered = []
        self.lib = ctypes.CDLL("libascendcl.so")
        self.lib.aclrtMallocHost.argtypes = (
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
        )
        self.lib.aclrtFreeHost.argtypes = (ctypes.c_void_p,)
        self.lib.aclrtHostRegisterV2.argtypes = (
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
        )
        self.lib.aclrtHostGetDevicePointer.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32,
        )
        self.lib.aclrtHostUnregister.argtypes = (ctypes.c_void_p,)

    def allocate(self, nbytes):
        # CANN supplies page-locked memory even on hosts with older kernels.
        # Align the payload to 64 KiB for A3 device reads. Free the original pointer.
        pointer = ctypes.c_void_p()
        rc = self.lib.aclrtMallocHost(
            ctypes.byref(pointer), nbytes + _HOST_ALIGNMENT - 1
        )
        if rc or pointer.value is None:
            raise RuntimeError(f"aclrtMallocHost(Engram, {nbytes} bytes) failed: {rc}")
        try:
            address = (pointer.value + _HOST_ALIGNMENT - 1) & -_HOST_ALIGNMENT
            storage = (ctypes.c_uint8 * nbytes).from_address(address)
        except BaseException:
            self.lib.aclrtFreeHost(pointer)
            raise
        # CPU Parameter views can outlive the mapping owner. The last tensor
        # backed by this storage releases the allocation.
        release = weakref.finalize(storage, self._free, pointer)
        release.atexit = False
        return torch.frombuffer(storage, dtype=torch.uint8)

    def map_table(self, tensor, chunk_rows):
        chunk_bytes = chunk_rows * tensor.shape[1]  # Both table dtypes are one byte.
        bases = []
        for offset in range(0, tensor.nbytes, _REGISTER_BYTES):
            size = min(_REGISTER_BYTES, tensor.nbytes - offset)
            host = tensor.data_ptr() + offset
            rc = self.lib.aclrtHostRegisterV2(host, size, _ACL_HOST_REG_MAPPED)
            if rc:
                raise RuntimeError(
                    f"aclrtHostRegisterV2(Engram, {size} bytes) failed: {rc}"
                )
            self.registered.append(host)
            mapped = ctypes.c_void_p()
            rc = self.lib.aclrtHostGetDevicePointer(host, ctypes.byref(mapped), 0)
            if rc or mapped.value is None:
                raise RuntimeError(f"aclrtHostGetDevicePointer(Engram) failed: {rc}")
            bases.extend(mapped.value + i for i in range(0, size, chunk_bytes))
        return torch.tensor(bases, dtype=torch.int64, device=self.device)

    def unregister(self):
        if not self.registered:
            return
        failures = []
        with torch.npu.device(self.device):
            torch.npu.synchronize()
            for index in reversed(range(len(self.registered))):
                host = self.registered[index]
                rc = self.lib.aclrtHostUnregister(host)
                if rc:
                    failures.append(f"{host:#x} (rc={rc})")
                else:
                    del self.registered[index]
        if failures:
            raise RuntimeError(
                f"aclrtHostUnregister(Engram) failed: {', '.join(failures)}"
            )

    def _free(self, pointer):
        self.unregister()
        with torch.npu.device(self.device):
            rc = self.lib.aclrtFreeHost(pointer)
        if rc:
            raise RuntimeError(f"aclrtFreeHost(Engram) failed: {rc}")


class NpuHostInt8Engram(torch.nn.Module):
    """Registered CPU storage for a TP rank's weights and scales."""

    # Memory saver needs these buffers, but resetting a mapped address breaks lookup.
    _weight_checker_ignored_buffers = ("weight_bases", "scale_bases")

    def __init__(self, rows: int, width: int):
        super().__init__()
        if width < 32 or width & (width - 1) or width > _REGISTER_BYTES:
            raise ValueError(f"Unsupported NPU Engram row width: {width}")
        self.width = width
        self.rows = rows
        self.chunk_rows = max(1, (64 * 1024**2) // width)
        self._closed = False
        device = torch.device("npu", torch.npu.current_device())
        self._allocation = _HostAllocation(device)
        weight_bytes = rows * width
        scale_width = width // 32
        # Each table starts a fresh registration, including the scale table
        # when the last weight chunk ends partway through a host page.
        scale_offset = (weight_bytes + _HOST_ALIGNMENT - 1) & -_HOST_ALIGNMENT
        scale_bytes = rows * scale_width
        with torch.device("cpu"):
            backing = self._allocation.allocate(max(1, scale_offset + scale_bytes))
        self.weight = backing[:weight_bytes].view(torch.int8).view(rows, width)
        self.scale = backing[scale_offset : scale_offset + scale_bytes].view(
            rows, scale_width
        )
        try:
            # Memory saver restores named buffers in place. Mapped addresses are
            # local to this process and must stay out of checkpoints.
            self.register_buffer(
                "weight_bases",
                self._allocation.map_table(self.weight, self.chunk_rows),
                persistent=False,
            )
            self.register_buffer(
                "scale_bases",
                self._allocation.map_table(self.scale, self.chunk_rows),
                persistent=False,
            )
        except BaseException as init_error:
            try:
                self.close()
            except Exception as cleanup_error:
                init_error.add_note(f"Engram rollback failed: {cleanup_error}")
            raise

    def lookup(self, indices: torch.Tensor, row_start: int) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("The NPU Engram host mapping is closed")
        return engram_gather_host_int8(
            self.weight_bases,
            self.scale_bases,
            indices,
            row_start,
            self.rows,
            self.width,
            self.chunk_rows,
        )

    def close(self):
        """Release registrations after the model's graphs have been retired."""
        self._closed = True
        self._allocation.unregister()
