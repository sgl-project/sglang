"""Cambricon MLU device operations for the SRT platform layer."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.platforms.device_mixin import (
    DeviceCapability,
    DeviceMixin,
    PlatformEnum,
    record_allocator_history,
)
from sglang.srt.platforms.interface import KVPoolKind, PlatformCapabilities, SRTPlatform
from sglang.srt.runtime_context import attention_backends


class MluDeviceMixin(DeviceMixin):
    """MLU implementation of the shared device operations."""

    _enum: PlatformEnum = PlatformEnum.MLU
    device_name: str = "mlu"
    device_type: str = "mlu"

    def memory_history(self, *, max_entries: int | None = None):
        return record_allocator_history(torch.mlu.memory, max_entries)

    def get_device_total_memory(self, device_id: int = 0) -> int:
        return int(torch.mlu.get_device_properties(device_id).total_memory)

    def get_current_memory_usage(self, device: Optional[torch.device] = None) -> float:
        return float(torch.mlu.max_memory_allocated(device))

    def get_device(self, local_rank: int = 0) -> torch.device:
        return torch.device("mlu", local_rank)

    def set_device(self, device: torch.device) -> None:
        torch.mlu.set_device(device)

    def get_device_name(self, device_id: int = 0) -> str:
        return str(torch.mlu.get_device_name(device_id))

    def get_device_uuid(self, device_id: int = 0) -> str:
        props = torch.mlu.get_device_properties(device_id)
        return str(props.uuid)

    def get_device_capability(self, device_id: int = 0) -> Optional[DeviceCapability]:
        return None

    def empty_cache(self) -> None:
        torch.mlu.empty_cache()

    def synchronize(self) -> None:
        torch.mlu.synchronize()

    def get_available_memory(self, device_id: int = 0) -> tuple[int, int]:
        return torch.mlu.mem_get_info(device_id)

    def is_pin_memory_available(self, device=None) -> bool:
        if device is not None and str(device) == "cpu":
            return False
        return True

    @classmethod
    def seed_everything(cls, seed: int | None = None) -> None:
        if seed is not None:
            super().seed_everything(seed)
            torch.mlu.manual_seed_all(seed)


class MluSRTPlatform(MluDeviceMixin, SRTPlatform):
    """In-tree Cambricon MLU SRT platform."""

    capabilities = PlatformCapabilities(
        supports_triton=True,
        graph_capture=True,
        piecewise_graph=False,
        hicache_device_kernels=False,
        supports_pynccl=False,
        supported_speculative_algorithms=frozenset({"EAGLE", "EAGLE3", "STANDALONE"}),
    )

    def get_dispatch_key_name(self) -> str:
        return "mlu"

    def get_default_attention_backend(self) -> str:
        return "mlu"

    def post_load_model(self, model: torch.nn.Module) -> None:
        # MoE needs current_platform, which is unavailable during discovery.
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend

        if get_moe_a2a_backend().is_mlu():
            from sglang.srt.layers.moe.token_dispatcher.base import prebuild_dispatchers
            from sglang.srt.layers.moe.token_dispatcher.mlu import MLUEPDispatcher

            # FFN boundaries bind their plans when the layer stack closes.
            MLUEPDispatcher.bind_token_sharding(model)
            prebuild_dispatchers(model)

    def on_destroy_model_parallel(self) -> None:
        # Defer MoE dependencies until platform discovery is complete.
        from sglang.srt.layers.moe.token_dispatcher.mlu import MLUEPBuffer

        MLUEPBuffer.destroy()

    def get_kv_pool_cls(self, *, kind: KVPoolKind) -> Optional[type]:
        if kind == "mha":
            prefill_backend, _ = attention_backends()
            if prefill_backend != "mlu":
                return None
            from sglang.srt.hardware_backend.mlu.memory_pool import (
                MLUMHATokenToKVPool,
            )

            return MLUMHATokenToKVPool
        if kind == "dsa":
            from sglang.srt.hardware_backend.mlu.memory_pool import MLUDSATokenToKVPool

            return MLUDSATokenToKVPool
        if kind == "mla":
            from sglang.srt.hardware_backend.mlu.memory_pool import (
                MLUMLATokenToKVPool,
            )

            return MLUMLATokenToKVPool
        return None

    def get_torch_profiler_activity_str(self) -> str:
        return "MLU"

    def get_torch_profiler_activity(self):
        return torch.profiler.ProfilerActivity.MLU

    def get_graph_capture_profile_config(self):
        from sglang.srt.model_executor.runner_backend.capture_profile import (
            GraphCaptureProfileConfig,
        )

        return GraphCaptureProfileConfig(
            qualify_runner_name=True,
            snapshot="memory-{runner_name}-TP-{tp_rank}.pickle",
            snapshot_in_trace_dir=True,
            device_time_key="mlu_time_total",
        )
