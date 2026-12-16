"""SAIL SM80 INT8 MegaMoE method with shared checkpoint parameter creation."""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.sail.moe.mega_moe_sm80 import (
    process_weights_after_loading,
    restore_weights_before_loading,
)
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8MoEMethod


class SailInt8MegaMoEMethod(W8A8Int8MoEMethod):
    use_sail_mega_moe = True

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        restore_weights_before_loading(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        process_weights_after_loading(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = None

    def apply(self, layer, dispatch_output):
        raise RuntimeError("Prepared INT8 MegaMoE weights require the MegaMoE path")
