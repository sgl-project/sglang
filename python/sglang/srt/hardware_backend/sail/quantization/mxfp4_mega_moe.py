"""SAIL MXFP4 MegaMoE uses the checkpoint layout until vendor packing."""

import torch

from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
    mega_moe_precision,
    process_mega_moe_weights,
)
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod


class SailMxfp4MegaMoEMethod(Mxfp4MoEMethod):
    def __init__(self, prefix: str):
        super().__init__(prefix)
        self._mega_moe_mma_type = mega_moe_precision()

    @staticmethod
    def _sail_w4a16_modes() -> tuple[bool, bool]:
        # MegaMoE owns W4A16 packing. The regular VALU/MMA layouts cannot be reused.
        return False, False

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            with_bias=with_bias,
            **extra_weight_attrs,
        )
        # Kimi sizes the symmetric workspace before post-load repacking.
        layer._mega_moe_mma_type = self._mega_moe_mma_type

    def create_moe_runner(self, layer, moe_runner_config):
        from sglang.srt.hardware_backend.sail.moe.step5 import SailStep5Experts

        if isinstance(layer, SailStep5Experts):
            # Direct dispatch owns the activation. The ordinary DeepGEMM
            # runner cannot represent Step5's post-SiLU clamp.
            self.moe_runner_config = moe_runner_config
            self.runner = None
            return
        super().create_moe_runner(layer, moe_runner_config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        process_mega_moe_weights(
            layer, mma_type=self._mega_moe_mma_type, with_bias=self.with_bias
        )
