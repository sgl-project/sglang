"""ROCm device operations for the SRT platform layer.

PyTorch exposes ROCm through the same ``torch.cuda.*`` API surface as CUDA
(HIP is a binary shim, and ``torch.device("rocm")`` does not exist). So
``RocmDeviceMixin`` inherits all device ops from ``CudaDeviceMixin`` and
only overrides identity (``_enum``, ``device_name``).
"""

from sglang.srt.platforms.cuda import CudaDeviceMixin
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform


class RocmDeviceMixin(CudaDeviceMixin):
    """ROCm device ops — identical surface to CUDA via torch.cuda's HIP shim."""

    _enum: PlatformEnum = PlatformEnum.ROCM
    device_name: str = "rocm"
    # device_type stays "cuda" — torch.device("cuda") is the only valid
    # device-type string for HIP devices in PyTorch.


class RocmSRTPlatform(RocmDeviceMixin, SRTPlatform):
    """Default in-tree ROCm SRT platform."""

    def get_megakernel_target(self):
        return self.device_name

    capabilities = PlatformCapabilities(
        supports_megakernel=True,
        supports_triton=True,
        graph_capture=True,
        supports_decode_context_parallel=True,
        piecewise_graph=True,
        hicache_device_kernels=True,
        supports_pynccl=True,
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

    def get_graph_capture_profile_config(self):
        from sglang.srt.model_executor.runner_backend.capture_profile import (
            GraphCaptureProfileConfig,
        )

        # Kineto and allocator history use the CUDA conventions on ROCm.
        return GraphCaptureProfileConfig(
            snapshot="cuda_graph_runner_memory_usage.pickle",
            device_time_key="cuda_time_total",
        )

    def get_vendor_profiler(self, activity: str, context):
        if activity == "RPD":
            return _RpdProfiler(context)
        if activity in ("ROCPROF", "CUDA_PROFILER"):
            from sglang.srt.observability.profiling_session import NativeProfile
            from sglang.srt.observability.roctx_profiler import (
                roctx_profiler_pause,
                roctx_profiler_resume,
                validate_native_profiler_activities,
            )
            from sglang.srt.runtime_context import get_parallel

            def validate():
                if get_parallel().pp_size > 1:
                    raise ValueError(
                        "ROCTx profiling requires pipeline parallel size 1"
                    )
                if error := validate_native_profiler_activities(
                    ("ROCPROF",), context.cpu_group
                ):
                    raise ValueError(error)

            return NativeProfile(
                roctx_profiler_resume, roctx_profiler_pause, context.cpu_group, validate
            )
        return super().get_vendor_profiler(activity, context)


class _RpdProfiler:
    replaces_torch_profiler = True

    def __init__(self, context):
        self.context = context

    def start(self):
        import sqlite3
        import time
        from pathlib import Path

        import torch
        from rocpd.schema import RocpdSchema
        from rpdTracerControl import rpdTracerControl

        output_dir = Path(self.context.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        rpdTracerControl.skipCreate()
        self.trace_path = output_dir / (
            f"rpd-{time.time()}-TP-{self.context.tp_rank}.trace.json.gz"
        )
        if self.context.tp_rank == 0:
            Path("trace.rpd").unlink(missing_ok=True)
            connection = sqlite3.connect("trace.rpd")
            try:
                RocpdSchema().writeSchema(connection)
                connection.commit()
            finally:
                connection.close()
        torch.distributed.barrier(self.context.cpu_group)

        self.profiler = rpdTracerControl()
        self.profiler.setPythonTrace(True)
        self.profiler.start()
        try:
            self.profiler.rangePush("", "rpd profile range", "")
        except BaseException:
            self.profiler.stop()
            raise

    def stop(self, *, export: bool):
        import torch

        try:
            self.profiler.rangePop()
        finally:
            self.profiler.stop()
            self.profiler.flush()
        if export:
            torch.distributed.barrier(self.context.cpu_group)
            if self.context.tp_rank == 0:
                from sglang.srt.utils.rpd_utils import rpd_to_chrome_trace

                rpd_to_chrome_trace("trace.rpd", str(self.trace_path))
