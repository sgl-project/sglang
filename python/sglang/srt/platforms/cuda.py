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
)
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform

logger = logging.getLogger(__name__)


def _has_exact_nvml_device_mapping() -> bool:
    """Return True when CUDA and NVML device ordinals are guaranteed to agree.

    With ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` both CUDA and NVML use PCI bus order.
    With UUID-based ``CUDA_VISIBLE_DEVICES`` (``GPU-...`` / ``MIG-...``),
    ``torch.cuda._get_nvml_device_index`` maps directly by UUID.
    """
    if os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        return True
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return visible.startswith(("GPU-", "MIG-"))


def _query_nvml_device(device_id: int, query_fn, label: str):
    # Read CUDA device properties via NVML while torch.cuda stays uninitialized;
    # returns None when NVML cannot answer unambiguously so callers fall back to torch.cuda.
    try:
        import pynvml
    except ImportError:
        logger.debug("%s: pynvml is not installed, using torch.cuda", label)
        return None
    try:
        idx = torch.cuda._get_nvml_device_index(device_id)
    except Exception:
        logger.debug(
            "%s: torch.cuda._get_nvml_device_index(%s) failed, using torch.cuda",
            label,
            device_id,
            exc_info=True,
        )
        return None
    try:
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            result = query_fn(pynvml, handle)
            if not _has_exact_nvml_device_mapping():
                count = pynvml.nvmlDeviceGetCount()
                if count > 1:
                    # Without UUID mapping or PCI_BUS_ID order, CUDA (FASTEST_FIRST)
                    # and NVML ordinals can differ on mixed-GPU hosts. Only trust the
                    # NVML result when all visible host GPUs agree; otherwise fall back.
                    for other_idx in range(count):
                        if other_idx == idx:
                            continue
                        other_handle = pynvml.nvmlDeviceGetHandleByIndex(other_idx)
                        if query_fn(pynvml, other_handle) != result:
                            logger.debug(
                                "%s: heterogeneous GPUs without UUID/PCI_BUS_ID mapping, using torch.cuda",
                                label,
                            )
                            return None
            return result
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        logger.debug("%s: NVML query failed, using torch.cuda", label, exc_info=True)
        return None


def get_cuda_device_capability_via_nvml(
    device_id: int = 0,
) -> Optional[tuple[int, int]]:
    return _query_nvml_device(
        device_id,
        lambda pynvml, handle: tuple(
            int(x) for x in pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        ),
        "get_device_capability",
    )


def get_cuda_device_name_via_nvml(device_id: int = 0) -> Optional[str]:
    raw = _query_nvml_device(
        device_id,
        lambda pynvml, handle: pynvml.nvmlDeviceGetName(handle),
        "get_device_name",
    )
    if raw is None:
        return None
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)


class CudaDeviceMixin(DeviceMixin):
    """CUDA implementation of the shared device operations."""

    _enum: PlatformEnum = PlatformEnum.CUDA
    device_name: str = "cuda"
    device_type: str = "cuda"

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
        if not torch.cuda.is_initialized():
            name = get_cuda_device_name_via_nvml(device_id)
            if name is not None:
                return name
        return str(torch.cuda.get_device_name(device_id))

    def get_device_uuid(self, device_id: int = 0) -> str:
        return str(torch.cuda.get_device_properties(device_id).uuid)

    def get_device_capability(self, device_id: int = 0) -> DeviceCapability:
        if not torch.cuda.is_initialized():
            cap = get_cuda_device_capability_via_nvml(device_id)
            if cap is not None:
                return DeviceCapability(cap[0], cap[1])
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
