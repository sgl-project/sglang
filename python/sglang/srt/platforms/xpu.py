"""XPU device operations for the SRT platform layer."""

import logging
from typing import Optional

import torch

from sglang.srt.platforms.device_mixin import (
    DeviceCapability,
    DeviceMixin,
    PlatformEnum,
    record_allocator_history,
)
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform

logger = logging.getLogger(__name__)


def query_xpu_memory_info(device_id: int) -> tuple[int, int]:
    """Return ``(free_bytes, total_bytes)`` for an XPU device.

    Uses ``torch.xpu.mem_get_info`` so allocations from other processes are
    reflected, falls back to Level Zero core properties when Sysman is
    unavailable (e.g. WSL2 GPU-PV), and clamps ``free_bytes`` against
    ``total_memory - memory_allocated`` to guard against ``torch 2.14.0+xpu``
    builds that report ``free == total`` with live allocations.
    """
    total_memory = int(torch.xpu.get_device_properties(device_id).total_memory)
    used_memory = int(torch.xpu.memory_allocated(device_id))
    process_free = max(0, total_memory - used_memory)
    try:
        device_free, device_total = torch.xpu.mem_get_info(device_id)
    except (RuntimeError, AttributeError):
        logger.warning(
            "torch.xpu.mem_get_info() failed; falling back to "
            "get_device_properties().total_memory - memory_allocated()."
        )
        return process_free, total_memory

    return min(int(device_free), process_free), int(device_total)


class XpuDeviceMixin(DeviceMixin):
    """XPU implementation of the shared device operations."""

    _enum: PlatformEnum = PlatformEnum.XPU
    device_name: str = "xpu"
    device_type: str = "xpu"

    def memory_history(self, *, max_entries: int | None = None):
        return record_allocator_history(torch.xpu.memory, max_entries)

    def get_device_total_memory(self, device_id: int = 0) -> int:
        return int(torch.xpu.get_device_properties(device_id).total_memory)

    def get_current_memory_usage(
        self, device: Optional["torch.device"] = None
    ) -> float:
        return float(torch.xpu.max_memory_allocated(device))

    def get_device(self, device_id: int = 0) -> "torch.device":
        return torch.device("xpu", device_id)

    def set_device(self, device: "torch.device") -> None:
        torch.xpu.set_device(device)

    def get_device_name(self, device_id: int = 0) -> str:
        return str(torch.xpu.get_device_name(device_id))

    def get_device_uuid(self, device_id: int = 0) -> str:
        return str(torch.xpu.get_device_properties(device_id).uuid)

    def get_device_capability(self, device_id: int = 0) -> DeviceCapability:
        # TODO: torch.xpu.get_device_capability
        device = torch.xpu.current_device()
        major, minor = torch.ops.sgl_kernel.query_device.default(device)
        return DeviceCapability(major, minor)

    def empty_cache(self) -> None:
        torch.xpu.empty_cache()

    def synchronize(self) -> None:
        torch.xpu.synchronize()

    def get_available_memory(self, device_id: int = 0) -> tuple[int, int]:
        """Return the available and total device memory in Bytes."""

        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            return 0, 0

        num_gpus = torch.xpu.device_count()
        if device_id < 0 or device_id >= num_gpus:
            raise ValueError(f"Invalid XPU device_id={device_id}. num_gpus={num_gpus}")

        current = torch.xpu.current_device()
        if current != device_id:
            logger.warning(
                "current device is not %s, but %s; this may cause useless memory allocation for torch XPU context.",
                device_id,
                current,
            )

        return query_xpu_memory_info(device_id)

    def is_pin_memory_available(self, device=None) -> bool:
        if device is not None and str(device) == "cpu":
            return False
        return True

    @classmethod
    def seed_everything(cls, seed: int | None = None) -> None:
        if seed is not None:
            super().seed_everything(seed)
            torch.xpu.manual_seed_all(seed)


class XpuSRTPlatform(XpuDeviceMixin, SRTPlatform):
    """Default in-tree XPU SRT platform."""

    capabilities = PlatformCapabilities(
        supports_triton=True,
        graph_capture=True,
        supports_decode_context_parallel=True,
        piecewise_graph=True,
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

    def get_torch_profiler_activity_str(self) -> str:
        return "XPU"

    def get_torch_profiler_activity(self):
        return torch.profiler.ProfilerActivity.XPU

    def get_graph_capture_profile_config(self):
        from sglang.srt.model_executor.runner_backend.capture_profile import (
            GraphCaptureProfileConfig,
        )

        return GraphCaptureProfileConfig(
            supports_per_shape=False,
            export_trace=False,
            snapshot="xpu_graph_runner_memory_usage.pickle",
            device_time_key="self_xpu_time_total",
            cpu_time_key="self_cpu_time_total",
            row_limit=None,
        )
