"""Expose pinned Ascend host memory to an NPU embedding lookup."""

import ctypes
import mmap
import os
import weakref

import torch


def _mapped_size(template: torch.Tensor) -> int:
    nbytes = template.numel() * template.element_size()
    return (nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def create_shared_host_weight(template: torch.Tensor, group):
    """Map the same host pages in the workers of a single-node attention DP group."""
    length = _mapped_size(template)
    source = group.rank_in_group == 0
    fd = os.memfd_create("longcat-over-embedding", os.MFD_CLOEXEC) if source else None
    try:
        handle = None
        if source:
            os.ftruncate(fd, length)
            handle = os.getpid(), fd
        pid, shared_fd = group.broadcast_object(handle)
        if not source:
            fd = os.open(f"/proc/{pid}/fd/{shared_fd}", os.O_RDWR | os.O_CLOEXEC)
        backing = mmap.mmap(fd, length, flags=mmap.MAP_SHARED)
        # Every worker must open the memfd before the source closes its descriptor.
        group.barrier()
    finally:
        if fd is not None:
            os.close(fd)
    host_weight = torch.frombuffer(
        backing, dtype=template.dtype, count=template.numel()
    )
    return host_weight.view(template.shape), backing


def allocate_host_mapped_weight(
    template: torch.Tensor, device: torch.device, backing=None
):
    """Return a CPU view, NPU view and storage that owns the host registration."""
    mapped_size = _mapped_size(template)
    if backing is None:
        backing = mmap.mmap(
            -1, mapped_size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )
    host_ptr = ctypes.addressof(ctypes.c_char.from_buffer(backing))
    device_ptr = ctypes.c_void_p()
    runtime = ctypes.CDLL("libascendcl.so")
    runtime.aclrtHostRegister.argtypes = (
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    )
    runtime.aclrtHostUnregister.argtypes = (ctypes.c_void_p,)
    acl_host_register_mapped = 0
    status = runtime.aclrtHostRegister(
        host_ptr, mapped_size, acl_host_register_mapped, ctypes.byref(device_ptr)
    )
    if status != 0:
        raise RuntimeError(
            f"aclrtHostRegister failed for {mapped_size} bytes: {status}"
        )

    try:
        storage = torch._C._construct_storage_from_data_pointer(
            device_ptr.value, device, mapped_size
        )
        npu_view = torch.empty(0, dtype=template.dtype, device=device)
        npu_view.set_(storage, 0, template.shape, template.stride())
        cpu_view = torch.frombuffer(
            backing, dtype=template.dtype, count=template.numel()
        )
        cpu_view = cpu_view.view(template.shape)
    except BaseException:
        runtime.aclrtHostUnregister(host_ptr)
        raise

    def unregister(_keep_backing_alive):
        runtime.aclrtHostUnregister(host_ptr)

    release = weakref.finalize(storage, unregister, backing)
    # ACL may already be torn down when Python runs exit callbacks.
    release.atexit = False
    return cpu_view, npu_view, storage
