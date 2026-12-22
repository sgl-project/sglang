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
    )

    def get_default_attention_backend(self) -> str:
        return "ascend"

    def get_dsv4_model_ops(self):
        from sglang.srt.hardware_backend.npu.dsv4 import model_ops

        return model_ops

    def get_dispatch_key_name(self) -> str:
        return "npu"

    def post_load_model(self, model: torch.nn.Module) -> None:
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_arch35_post_load_model,
        )

        npu_arch35_post_load_model(model, is_draft=False)

    def post_load_draft_model(self, model: torch.nn.Module) -> None:
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_arch35_post_load_model,
        )

        npu_arch35_post_load_model(model, is_draft=True)

    def post_attach_draft_lm_head(
        self, lm_head: Optional[torch.nn.Module], *, force: bool = False
    ) -> None:
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_arch35_prewarm_draft_lm_head,
        )

        npu_arch35_prewarm_draft_lm_head(lm_head, force=force)

    def maybe_project_mxfp8_lm_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: torch.nn.Module,
        *,
        is_draft: bool = True,
        force: bool = False,
    ) -> Optional[torch.Tensor]:
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_arch35_maybe_project_mxfp8_lm_head,
        )

        return npu_arch35_maybe_project_mxfp8_lm_head(
            hidden_states, lm_head, is_draft=is_draft, force=force
        )

    def maybe_project_mxfp8_draft_linear(
        self,
        x: torch.Tensor,
        weight_holder: Optional[torch.nn.Module] = None,
        *,
        weight: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_arch35_maybe_project_mxfp8_draft_linear,
        )

        return npu_arch35_maybe_project_mxfp8_draft_linear(
            x, weight_holder, weight=weight
        )

    def prefer_native_dtype_verify_logits(self) -> bool:
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        return is_npu_arch35()

    def on_destroy_model_parallel(self) -> None:
        from sglang.srt.hardware_backend.npu.moe.mega_moe import (
            destroy_mega_moe_buffers,
        )

        destroy_mega_moe_buffers()
