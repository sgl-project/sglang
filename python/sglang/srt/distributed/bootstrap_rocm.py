"""ROCm allocator settings: gfx950 runtime memory reserve, serve-time expandable segments."""

import logging
import os

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)

# The environment variables torch reads its allocator config from.
_TORCH_ALLOC_CONF_ENVS = (
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
)


def reserve_runtime_memory(*, device: str, gpu_id: int) -> None:
    # HSA allocates a new hardware queue's scratch outside torch and aborts the process
    # (HSA_STATUS_ERROR_OUT_OF_RESOURCES) when none is free, so cap torch's share.
    reserve_gb = envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.get()
    if not (device == "cuda" and reserve_gb > 0 and is_gfx95_supported()):
        return
    total = torch.cuda.get_device_properties(gpu_id).total_memory
    torch.cuda.set_per_process_memory_fraction(
        1.0 - reserve_gb * (1 << 30) / total, gpu_id
    )


def _get_set_allocator_settings():
    if hasattr(torch._C, "_accelerator_setAllocatorSettings"):
        return torch._C._accelerator_setAllocatorSettings
    cuda_mem = getattr(torch.cuda, "memory", None)
    if cuda_mem is not None and hasattr(cuda_mem, "_set_allocator_settings"):
        return cuda_mem._set_allocator_settings
    return None


def enable_serving_expandable_segments() -> None:
    # Memory allocated during engine init keeps ordinary segments; a graph captured after
    # serving starts (PD role switch, recapture_cuda_graph) gets expandable segments for new pool memory.
    if not envs.SGLANG_ENABLE_ROCM_SERVING_EXPANDABLE_SEGMENTS.get():
        return
    if any(
        "expandable_segments" in os.environ.get(name, "")
        for name in _TORCH_ALLOC_CONF_ENVS
    ):
        return
    setter = _get_set_allocator_settings()
    if setter is None:
        logger.warning(
            "PyTorch allocator settings API is unavailable; keeping ordinary segments."
        )
        return
    existing = next(
        (
            os.environ[name].strip(",")
            for name in _TORCH_ALLOC_CONF_ENVS
            if os.environ.get(name, "").strip(",")
        ),
        "",
    )
    settings = (
        f"{existing},expandable_segments:True"
        if existing
        else "expandable_segments:True"
    )
    setter(settings)
    getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    if getter is not None and "expandable_segments:True" not in getter():
        logger.warning(
            "PyTorch allocator left expandable_segments disabled; keeping ordinary segments."
        )
        return
    logger.info("Serve-time torch allocations now use expandable segments.")
