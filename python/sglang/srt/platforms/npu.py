"""NPU device operations for the SRT platform layer."""

import ctypes
from functools import lru_cache
from typing import Optional

import torch

from sglang.srt.platforms.device_mixin import (
    DeviceCapability,
    DeviceMixin,
    PlatformEnum,
)
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform


# TODO: Remove this temporary helper with NPUDeviceMixin.get_device_uuid's
# physical-ID workaround once AscendCL/CANN fixes aclrtDeviceGetUuid returning
# duplicate UUIDs across cards on Ascend950DT (A5).
@lru_cache(maxsize=1)
def _load_ascend_runtime_phy_id_fn():
    try:
        lib = ctypes.CDLL("libruntime.so")
        fn = lib.rtGetDevicePhyIdByIndex
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    fn.restype = ctypes.c_int32
    return fn


# TODO: Remove this temporary helper with NPUDeviceMixin.get_device_uuid's
# physical-ID workaround once AscendCL/CANN fixes aclrtDeviceGetUuid returning
# duplicate UUIDs across cards on Ascend950DT (A5).
def _get_npu_phy_id(device_id: int) -> Optional[int]:
    fn = _load_ascend_runtime_phy_id_fn()
    if fn is None:
        return None
    phy_id = ctypes.c_uint32(0)
    if fn(ctypes.c_uint32(device_id), ctypes.byref(phy_id)) == 0:
        return int(phy_id.value)
    return None


class NPUDeviceMixin(DeviceMixin):
    """NPU implementation of the shared device operations."""

    _enum: PlatformEnum = PlatformEnum.NPU
    device_name: str = "npu"
    device_type: str = "npu"

    def get_device_total_memory(self, device_id: int = 0) -> int:
        return int(torch.npu.get_device_properties(device_id).total_memory)

    def get_current_memory_usage(
        self, device: Optional["torch.device"] = None
    ) -> float:
        return float(torch.npu.max_memory_allocated(device))

    def get_device(self, local_rank: int) -> "torch.device":
        return torch.device("npu", local_rank)

    def set_device(self, device: "torch.device") -> None:
        torch.npu.set_device(device)

    def get_device_name(self, device_id: int = 0) -> str:
        return str(torch.npu.get_device_name(device_id))

    def get_device_uuid(self, device_id: int = 0) -> str:
        uuid = str(torch.npu.get_device_properties(device_id).uuid)
        # TODO: Remove this physical-ID suffix workaround once AscendCL/CANN
        # fixes aclrtDeviceGetUuid returning duplicate UUIDs across cards on
        # Ascend950DT (A5).
        phy_id = _get_npu_phy_id(int(device_id))
        if phy_id is not None:
            return f"{uuid}-phy{phy_id}"
        return uuid

    def get_device_capability(self, device_id: int = 0) -> DeviceCapability:
        # The return value of torch_npu.npu.get_device_capability() is configured
        # via the environment variable TORCH_NPU_DEVICE_CAPABILITY, which is only
        # used for compatibility with native PyTorch and does not represent the
        # actual capabilities of the NPU hardware
        return DeviceCapability(0, 0)

    def empty_cache(self) -> None:
        torch.npu.empty_cache()

    def synchronize(self) -> None:
        torch.npu.synchronize()

    def get_available_memory(self, device_id: int = 0) -> tuple[int, int]:
        return torch.npu.mem_get_info(device_id)

    def is_pin_memory_available(self, device=None) -> bool:
        if device is not None and str(device) == "cpu":
            return False
        return True

    @classmethod
    def seed_everything(cls, seed: int | None = None) -> None:
        if seed is not None:
            super().seed_everything(seed)
            if hasattr(torch, "npu"):
                torch.npu.manual_seed_all(seed)


class NPUSRTPlatform(NPUDeviceMixin, SRTPlatform):
    """Default in-tree NPU SRT platform."""

    capabilities = PlatformCapabilities(
        supports_triton=True,
        graph_capture=True,
        supports_decode_context_parallel=True,
        supported_speculative_algorithms=frozenset(
            {
                "EAGLE",
                "EAGLE3",
                "STANDALONE",
                "FROZEN_KV_MTP",
                "NGRAM",
                "DFLASH",
                "DSPARK",
            }
        ),
    )

    def get_default_attention_backend(self) -> str:
        return "ascend"

    def get_dsv4_model_ops(self):
        from sglang.srt.hardware_backend.npu.dsv4 import model_ops

        return model_ops

    def get_dwdp_manager_cls(self) -> type:
        from sglang.srt.hardware_backend.npu.dwdp.manager import NpuDwdpManager

        return NpuDwdpManager

    def get_dispatch_key_name(self) -> str:
        return "npu"

    def on_destroy_model_parallel(self) -> None:
        from sglang.srt.hardware_backend.npu.moe.mega_moe import (
            destroy_mega_moe_buffers,
        )

        destroy_mega_moe_buffers()
