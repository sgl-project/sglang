from __future__ import annotations

from typing import Optional

from sglang.kernels.arch.base import DeviceArch

_DEVICE_ARCH: Optional[DeviceArch] = None


def current_arch() -> DeviceArch:
    """Arch of the local GPU: `CudaArch` / `HipArch` / `MusaDeviceArch`, else a plain `DeviceArch`.

    Use `.cuda` / `.hip` / `.musa` to narrow; each is None off that platform. Call it at
    call time, not import time: it detects the platform, which initializes the GPU runtime.
    """
    global _DEVICE_ARCH
    if _DEVICE_ARCH is None:
        from sglang.kernels.spec import PlatformInfo

        platform = PlatformInfo.detect()
        if platform.is_cuda:
            from sglang.kernels.arch._cuda import CudaArch

            _DEVICE_ARCH = CudaArch()
        elif platform.is_hip:
            from sglang.kernels.arch._hip import HipArch

            _DEVICE_ARCH = HipArch()
        elif platform.is_musa:
            from sglang.kernels.arch._musa import MusaDeviceArch

            _DEVICE_ARCH = MusaDeviceArch()
        else:
            _DEVICE_ARCH = DeviceArch()
    return _DEVICE_ARCH


__all__ = ["current_arch"]
