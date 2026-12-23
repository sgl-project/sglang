# SPDX-License-Identifier: Apache-2.0

from typing import Any, Optional

import torch

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config, MoeWNA16Method
from sglang.srt.layers.quantization.quark.schemes import QuarkMoEScheme

__all__ = ["QuarkW4A16Int4MoE"]


class QuarkW4A16Int4MoE(QuarkMoEScheme):
    """Quark weight-only int4 (per-group symmetric, activations fp16/bf16) for FusedMoE.

    Routed-expert tensors keep the GPTQ-style ``qweight`` / ``qzeros`` /
    ``scales`` layout, so the layer runs through the existing WNA16 Triton
    kernel (and its tuned per-shape configs).
    """

    SUPPORTED_GROUP_SIZES = (32, 64, 128)

    def __init__(
        self, weight_config: dict[str, Any], input_config: Optional[dict[str, Any]]
    ):
        self.group_size = weight_config.get("group_size")
        if self.group_size not in self.SUPPORTED_GROUP_SIZES:
            raise ValueError(
                f"Quark INT4 W4A16 MoE has unsupported group_size {self.group_size}"
            )
        self._method = MoeWNA16Method(
            MoeWNA16Config.from_config(
                {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": self.group_size,
                    "sym": True,
                    "lm_head": False,
                }
            )
        )

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs):
        return self._method.create_weights(layer, *args, **kwargs)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self._method.create_moe_runner(layer, moe_runner_config)
        self.runner = self._method.runner

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._method.process_weights_after_loading(layer)

    def apply_weights(self, layer: torch.nn.Module, dispatch_output):
        return self._method.apply(layer, dispatch_output)
