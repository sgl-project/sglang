"""SAIL device operations for the SRT platform layer.

T-HEAD SAIL exposes a CUDA-compatible API through its torch backend, so
``SailDeviceMixin`` inherits all device ops from ``CudaDeviceMixin`` and
only overrides identity (``_enum``, ``device_name``).
"""

from functools import lru_cache

import torch

from sglang.srt.platforms.cuda import CudaDeviceMixin, get_cuda_device_name_via_nvml
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform

_ZW_TAG = "ZW"


@lru_cache(maxsize=1)
def is_sail_available() -> bool:
    """Return True when the local device is a T-HEAD SAIL (device name holds "ZW")."""
    # Avoid initializing GPU 0 in every importing process (HIP and CUDA alike).
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    if not torch.cuda.is_initialized():
        name = get_cuda_device_name_via_nvml(0)
        if name is not None:
            return _ZW_TAG in name
    return _ZW_TAG in torch.cuda.get_device_name()


class SailDeviceMixin(CudaDeviceMixin):
    """SAIL device ops — identical surface to CUDA via T-HEAD's torch backend."""

    _enum: PlatformEnum = PlatformEnum.SAIL
    device_name: str = "sail"
    # device_type stays "cuda" — torch.device("cuda") is the only valid
    # device-type string for SAIL devices in PyTorch.


class SailSRTPlatform(SailDeviceMixin, SRTPlatform):
    """Default in-tree T-HEAD SAIL SRT platform."""

    capabilities = PlatformCapabilities(
        supports_triton=True,
        graph_capture=True,
        piecewise_graph=True,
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
            }
        ),
    )

    def get_default_kda_prefill_backend(self):
        from sglang.srt.environ import envs

        return "flashkda" if envs.SGLANG_SAIL_PLA.get() else None

    def supports_linear_attn_extra_buffer(self, backend, hf_config):
        from sglang.srt.configs.model_config import uses_kda_attention

        return super().supports_linear_attn_extra_buffer(backend, hf_config) or (
            backend == "flashkda" and uses_kda_attention(hf_config)
        )
