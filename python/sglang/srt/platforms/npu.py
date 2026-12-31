"""NPU device operations for the SRT platform layer."""

from typing import Optional

import torch

from sglang.srt.platforms.device_mixin import (
    DeviceCapability,
    DeviceMixin,
    PlatformEnum,
)
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform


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
        return str(torch.npu.get_device_properties(device_id).uuid)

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

    def get_torch_profiler_activity_str(self) -> str:
        return "NPU"

    def get_torch_profiler_activity(self):
        from sglang.srt.hardware_backend.npu import get_torch_npu

        return get_torch_npu().profiler.ProfilerActivity.NPU

    def create_torch_profiler(
        self, *, activities, output_dir: str, graph_capture: bool, **options
    ):
        from pathlib import Path

        from sglang.srt.hardware_backend.npu import get_torch_npu
        from sglang.srt.observability.profile_analysis_npu import NPUTraceHandler

        profiler = get_torch_npu().profiler
        activities = [
            profiler.ProfilerActivity.CPU if activity.name == "CPU" else activity
            for activity in activities
        ]
        if graph_capture:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            options.update(
                profile_memory=True,
                on_trace_ready=profiler.tensorboard_trace_handler(
                    output_dir, async_mode=True
                ),
                experimental_config=profiler._ExperimentalConfig(
                    export_type=[profiler.ExportType.Text],
                    profiler_level=profiler.ProfilerLevel.Level1,
                ),
            )
        else:
            options.update(
                on_trace_ready=NPUTraceHandler.get_on_trace_ready(output_dir),
                experimental_config=profiler._ExperimentalConfig(
                    export_type=profiler.ExportType.Text,
                    profiler_level=profiler.ProfilerLevel.Level1,
                    msprof_tx=False,
                    aic_metrics=profiler.AiCMetrics.PipeUtilization,
                    l2_cache=False,
                    op_attr=False,
                    data_simplification=False,
                    record_op_args=False,
                    gc_detect_threshold=None,
                ),
            )
        return profiler.profile(activities=activities, **options)

    def stop_torch_profiler(self, profiler, *, graph_capture: bool, export: bool):
        if graph_capture:
            profiler.stop()
        else:
            from sglang.srt.observability.profile_analysis_npu import NPUTraceHandler

            NPUTraceHandler.stop_capture(profiler, export_trace=export)

    def export_torch_profiler_trace(self, profiler, path: str):
        # Native trace-ready handlers export to the requested output directory.
        pass

    def get_graph_capture_profile_config(self):
        from sglang.srt.model_executor.runner_backend.capture_profile import (
            GraphCaptureProfileConfig,
        )

        return GraphCaptureProfileConfig(supports_per_shape=False, export_trace=False)
