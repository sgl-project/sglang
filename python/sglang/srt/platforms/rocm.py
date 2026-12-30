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

    def get_megakernel_binding(self, server_args):
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.kernel_plugins.model_forward import ModelForwardBinding

        if resolving_view(server_args).model_forward_backend is None:
            return super().get_megakernel_binding(server_args)
        return ModelForwardBinding()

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
