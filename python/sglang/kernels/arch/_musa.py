from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.arch.base import DeviceArch

if TYPE_CHECKING:
    from torchada.arch import MusaArch


class MusaDeviceArch(DeviceArch):
    @property
    def musa(self) -> MusaDeviceArch:
        return self

    @cached_property
    def props(self):
        return torch.musa.get_device_properties()

    @cached_property
    def major(self) -> int:
        return self.props.major

    @cached_property
    def minor(self) -> int:
        return self.props.minor

    @property
    def capability(self) -> Tuple[int, int]:
        return self.major, self.minor

    @cached_property
    def target(self) -> MusaArch:
        from torchada import arch as musa_arch

        return musa_arch.MusaArch(self.major, self.minor)

    @property
    def arch_name(self) -> str:
        """The mcc ``--offload-arch`` token, e.g. ``"mp_31"``, ``"mp_32"``."""
        return self.target.name

    @property
    def mp_version(self) -> int:
        """``major * 10 + minor``, e.g. 31, 32."""
        return self.major * 10 + self.minor

    @property
    def supports_fp8(self) -> bool:
        return self.target.fp8

    @property
    def supports_fp4(self) -> bool:
        return self.target.fp4

    def is_mp(self, major: int, minor: Optional[int] = None) -> bool:
        return self.major == major and (minor is None or self.minor == minor)

    def is_mp_at_least(self, major: int, minor: int = 0) -> bool:
        return self.capability >= (major, minor)
