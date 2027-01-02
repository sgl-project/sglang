"""CUDA device operations for the SRT platform layer."""

import logging
import os
from contextlib import contextmanager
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


class CudaDeviceMixin(DeviceMixin):
    """CUDA implementation of the shared device operations."""

    _enum: PlatformEnum = PlatformEnum.CUDA
    device_name: str = "cuda"
    device_type: str = "cuda"

    def get_torch_profiler_activity_str(self) -> str:
        return "CUDA"

    def get_torch_profiler_activity(self):
        return torch.profiler.ProfilerActivity.CUDA

    def memory_history(self, *, max_entries: int | None = None):
        return record_allocator_history(torch.cuda.memory, max_entries)

    def get_device_total_memory(self, device_id: int = 0) -> int:
        return int(torch.cuda.get_device_properties(device_id).total_memory)

    def get_current_memory_usage(
        self, device: Optional["torch.device"] = None
    ) -> float:
        return float(torch.cuda.max_memory_allocated(device))

    def get_device(self, device_id: int = 0) -> "torch.device":
        return torch.device("cuda", device_id)

    def set_device(self, device: "torch.device") -> None:
        torch.cuda.set_device(device)

    def get_device_name(self, device_id: int = 0) -> str:
        return str(torch.cuda.get_device_name(device_id))

    def get_device_uuid(self, device_id: int = 0) -> str:
        return str(torch.cuda.get_device_properties(device_id).uuid)

    def get_device_capability(self, device_id: int = 0) -> DeviceCapability:
        major, minor = torch.cuda.get_device_capability(device_id)
        return DeviceCapability(major, minor)

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()

    def synchronize(self) -> None:
        torch.cuda.synchronize()

    def get_available_memory(self, device_id: int = 0) -> tuple[int, int]:
        return torch.cuda.mem_get_info(device_id)

    def is_pin_memory_available(self, device=None) -> bool:
        if device is not None and str(device) == "cpu":
            return False
        return True

    @contextmanager
    def reindex_device_id(self, device_id: int):
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            logger.warning(
                "`CUDA_DEVICE_ORDER` is not set to `PCI_BUS_ID`. Please set "
                "`CUDA_DEVICE_ORDER=PCI_BUS_ID` to avoid unexpected behavior."
            )

        original_cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        if original_cuda_visible_devices:
            cuda_visible_devices = original_cuda_visible_devices.split(",")
        else:
            cuda_visible_devices = []

        str_gpu_id = (
            cuda_visible_devices[device_id] if cuda_visible_devices else str(device_id)
        )
        os.environ["CUDA_VISIBLE_DEVICES"] = str_gpu_id

        logger.debug(f"Set CUDA_VISIBLE_DEVICES to {str_gpu_id}")

        yield 0

        if original_cuda_visible_devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = original_cuda_visible_devices
        else:
            del os.environ["CUDA_VISIBLE_DEVICES"]

    def get_torch_distributed_backend_str(self) -> str:
        return "nccl"

    @classmethod
    def seed_everything(cls, seed: int | None = None) -> None:
        if seed is not None:
            super().seed_everything(seed)
            torch.cuda.manual_seed_all(seed)


class _CudaRuntimeProfiler:
    def __init__(self, first_rank_in_node: bool):
        self.first_rank_in_node = first_rank_in_node

    def resume(self):
        if self.first_rank_in_node:
            torch.cuda.cudart().cudaProfilerStart()

    def pause(self):
        if self.first_rank_in_node:
            torch.cuda.cudart().cudaProfilerStop()


class CudaSRTPlatform(CudaDeviceMixin, SRTPlatform):
    """Default in-tree CUDA SRT platform."""

    capabilities = PlatformCapabilities(
        supports_triton=True,
        graph_capture=True,
        supports_decode_context_parallel=True,
        piecewise_graph=True,
        hicache_device_kernels=True,
        supports_pynccl=True,
        supports_flashinfer=True,
        supported_speculative_algorithms=frozenset(
            {
                "EAGLE",
                "EAGLE3",
                "STANDALONE",
                "FROZEN_KV_MTP",
                "NGRAM",
                "DFLASH",
                "DSPARK",
                "DFLY",
                "UNO",
                "CLOVER",
            }
        ),
    )

    def get_graph_capture_profile_config(self):
        from sglang.srt.model_executor.runner_backend.capture_profile import (
            GraphCaptureProfileConfig,
        )

        return GraphCaptureProfileConfig(
            snapshot="cuda_graph_runner_memory_usage.pickle",
            device_time_key="cuda_time_total",
        )

    def get_vendor_profiler(self, activity: str, context):
        if activity == "CUDA_PROFILER":
            from sglang.srt.observability.profiling_session import NativeProfile

            profiler = _CudaRuntimeProfiler(context.first_rank_in_node)
            return NativeProfile(profiler.resume, profiler.pause, context.cpu_group)
        return super().get_vendor_profiler(activity, context)
