"""Ascend eager paged experts. Runner contract adapted from sgl-project/sglang#51878."""

from dataclasses import replace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.paged_experts.runners import (
    CombiningContract,
    register_runner_contract,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled


class AscendRunnerContract(CombiningContract):
    # Finalize routing combines the true router weights into the per-token output.
    drops_outside = False

    def runner_config(self, moe_runner_config, num_slots: int):
        return replace(
            self.combining_config(moe_runner_config, num_slots), num_experts=num_slots
        )

    def check_layer(self, layer, expert_format) -> None:
        from sglang.srt.layers.moe.paged_experts.formats import UnquantizedFormat

        if not isinstance(expert_format, UnquantizedFormat) or any(
            getattr(layer, name).dtype != torch.bfloat16
            for name in ("w13_weight", "w2_weight")
        ):
            raise RuntimeError(
                "Paged experts on Ascend requires unquantized BF16 weights"
            )
        if any(
            getattr(layer, name, None) is not None
            for name in ("w13_weight_bias", "w2_weight_bias")
        ):
            raise RuntimeError("Paged experts on Ascend requires bias-free experts")

    def validate(self, config) -> None:
        super().validate(config)
        if not cuda_graph_fully_disabled():
            raise RuntimeError(
                "Paged experts on Ascend requires eager execution. Run with "
                "--disable-decode-cuda-graph --disable-prefill-cuda-graph"
            )
        if not envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get():
            raise RuntimeError(
                "Paged experts on Ascend requires ND weights. Set "
                "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1"
            )


class AscendComputeSlots:
    """Give grouped GEMM only the active weight rows. Bind views after post-load."""

    def __init__(self, runner, layer, active_slots):
        from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo

        self.runner = runner
        self.weights = AscendQuantInfo(
            w13_weight=layer.w13_weight[:active_slots],
            w2_weight=layer.w2_weight[:active_slots],
        )

    def apply(self, layer, dispatch_output):
        # The runner still owns its original config.layer and its dispatch/activation kernels.
        return self.runner.run(dispatch_output, self.weights)


register_runner_contract(MoeRunnerBackend.ASCEND.value, AscendRunnerContract())
