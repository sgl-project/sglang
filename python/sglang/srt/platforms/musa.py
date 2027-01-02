"""MUSA identity and capabilities for the SRT platform layer.

MUSA is CUDA-alike (the torchada shim maps ``torch.cuda`` onto MUSA), so
device operations inherit from ``CudaDeviceMixin``; identity, the torch
distributed backend and the capability declaration differ.
"""

from typing import Optional

import torch

from sglang.srt.platforms.cuda import CudaDeviceMixin
from sglang.srt.platforms.device_mixin import DeviceCapability, PlatformEnum
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform


class MusaDeviceMixin(CudaDeviceMixin):
    _enum: PlatformEnum = PlatformEnum.MUSA
    device_name: str = "musa"
    device_type: str = "musa"

    def get_torch_distributed_backend_str(self) -> str:
        return "mccl"

    def get_device_capability(self, device_id: int = 0) -> Optional[DeviceCapability]:
        try:
            musa = getattr(torch, "musa", None)
            if musa is not None and musa.is_available():
                major, minor = musa.get_device_capability(device_id)
            else:
                major, minor = torch.cuda.get_device_capability(device_id)
        except RuntimeError:
            return None
        if (major, minor) <= (0, 0):
            return None
        return DeviceCapability(major, minor)

    def supports_fp8(self, device_id: int = 0) -> bool:
        from torchada import arch as musa_arch

        cap = self.get_device_capability(device_id=device_id)
        return cap is not None and musa_arch.MusaArch(*cap).fp8

    def supports_fp4(self, device_id: int = 0) -> bool:
        from torchada import arch as musa_arch

        cap = self.get_device_capability(device_id=device_id)
        return cap is not None and musa_arch.MusaArch(*cap).fp4


class MusaSRTPlatform(MusaDeviceMixin, SRTPlatform):
    """Default in-tree MUSA SRT platform."""

    capabilities = PlatformCapabilities(
        supports_triton=True,
        graph_capture=True,
        supports_pynccl=True,
        supported_speculative_algorithms=frozenset(
            {"EAGLE", "EAGLE3", "STANDALONE", "FROZEN_KV_MTP"}
        ),
    )
