# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA's runtime through ``cuda.bindings`` (``cuda_rt``), without torch: the calling thread's current device
(``bind_device``) and a device's identity (``gpu_identity``), which a prefill stage and a device host daemon
(atrium/hostd/device.py) compare across their different CUDA_VISIBLE_DEVICES."""

from typing import Optional, Tuple

__all__ = ["bind_device", "cuda_rt", "gpu_identity"]


def cuda_rt():
    from cuda.bindings import runtime as rt

    return rt


def bind_device(device: Optional[int]) -> None:
    """Make ``device``, the CUDA ordinal the rank chose, current on the calling thread, before its first CUDA call.
    The current device is per thread: a thread that never sets one runs its CUDA calls on device 0 and makes a context
    of this process there. cudaSetDevice binds the device's primary context to the thread, which PyTorch's runtime
    then uses too. None (no GPU), or no CUDA runtime in the process (CPU tests): nothing to bind."""
    if device is None:
        return
    try:
        rt = cuda_rt()
    except ImportError:
        return
    (err,) = rt.cudaSetDevice(int(device))
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaSetDevice({device}): {err}")


def gpu_identity(device: int, rt=None) -> Tuple[str, str]:
    """(UUID "GPU-xxxxxxxx-xxxx-...", PCI bus id "0000:1b:00.0") of CUDA ordinal ``device`` of this process, read
    without making a context on it."""
    rt = rt or cuda_rt()
    err, prop = rt.cudaGetDeviceProperties(int(device))
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaGetDeviceProperties({device}): {err}")
    h = bytes(prop.uuid.bytes).hex()
    uuid = f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"
    err, bus = rt.cudaDeviceGetPCIBusId(32, int(device))
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaDeviceGetPCIBusId({device}): {err}")
    bus = bus.split(b"\0", 1)[0].decode() if isinstance(bus, (bytes, bytearray)) else str(bus)
    return uuid, bus.lower()
