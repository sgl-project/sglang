"""Paged experts on Ascend: the runner contract of the existing Ascend MoE runner.

The Ascend runner applies router weights and combines top-k outputs in finalize
routing. Each wave returns a partial ``[tokens, hidden]`` output. Summing the waves
matches the unpaged runner's output, and callers handle any separate routed scaling.
The runner uses ``num_experts = K`` so the routing tables match the slot ids.

NPU backend initialization imports this module to register the format and runner contract.
"""

from __future__ import annotations

from dataclasses import replace

from sglang.srt.environ import envs
from sglang.srt.layers.moe.paged_experts.formats import (
    ExpertFormat,
    register_expert_format,
)
from sglang.srt.layers.moe.paged_experts.runners import (
    CombiningContract,
    register_runner_contract,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled


class NpuMoEFormat(ExpertFormat):
    """Layer methods and per-projection schemes that run through the Ascend MoE runner."""

    label = "Ascend NPU MoE"

    @staticmethod
    def scheme_for(layer):
        scheme = getattr(layer, "scheme", None)
        if scheme is not None:
            return scheme
        return (getattr(layer, "w13_scheme", None), getattr(layer, "w2_scheme", None))

    @classmethod
    def supports(cls, base_method, scheme) -> bool:
        from sglang.srt.utils import is_npu

        if not is_npu():
            return False

        from sglang.srt.layers.quantization.modelslim.modelslim import (
            ModelSlimFusedMoEMethod,
        )
        from sglang.srt.layers.quantization.modelslim.schemes import ModelSlimMoEScheme

        schemes = scheme if isinstance(scheme, tuple) else (scheme,)
        return (
            isinstance(base_method, ModelSlimFusedMoEMethod)
            and bool(schemes)
            and all(isinstance(s, ModelSlimMoEScheme) for s in schemes)
        )


class AscendRunnerContract(CombiningContract):
    drops_outside = False

    def runner_config(self, moe_runner_config, num_slots: int):
        config = self.combining_config(moe_runner_config, num_slots)
        return replace(config, num_experts=num_slots)

    def validate(self, config) -> None:
        super().validate(config)

        if not cuda_graph_fully_disabled():
            raise RuntimeError(
                "Paged experts on Ascend requires eager execution. Run with "
                "--disable-decode-cuda-graph --disable-prefill-cuda-graph"
            )
        if not envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get():
            raise RuntimeError(
                "Paged experts on Ascend: set SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1 so "
                "the expert weights stay ND: the host store must equal the GPU rows "
                "verbatim, which the NZ format cast breaks"
            )


register_expert_format(NpuMoEFormat)
register_runner_contract(MoeRunnerBackend.ASCEND.value, AscendRunnerContract())
