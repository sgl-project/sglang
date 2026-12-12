"""Paged experts on Ascend: the runner contract of the existing Ascend MoE runner.

The Ascend runner applies router weights and combines top-k outputs in finalize
routing. Each wave returns a partial ``[tokens, hidden]`` output. Summing the waves
matches the unpaged runner's output, and callers handle any separate routed scaling.
The runner uses ``num_experts = K`` so the routing tables match the slot ids.

Registered with paged experts when this module is imported (from the Ascend runner's
module), so the shared paged-experts code carries no Ascend imports.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.paged_experts.formats import UnquantizedFormat
from sglang.srt.layers.moe.paged_experts.runners import (
    CombiningContract,
    register_runner_contract,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
    cuda_graph_fully_disabled,
)


class AscendRunnerContract(CombiningContract):
    drops_outside = False

    def runner_config(self, moe_runner_config, num_slots: int):
        config = self.combining_config(moe_runner_config, num_slots)
        return replace(config, num_experts=num_slots)

    def make_device_executor(self, **kwargs):
        from sglang.srt.hardware_backend.npu.moe.paged_experts_graph import (
            AscendDeviceExecutor,
        )

        return AscendDeviceExecutor(contract=self, **kwargs)

    def check_layer(self, layer, expert_format):
        if not cuda_graph_fully_disabled() and (
            not isinstance(expert_format, UnquantizedFormat)
            or layer.w13_weight.dtype != torch.bfloat16
            or layer.w2_weight.dtype != torch.bfloat16
        ):
            raise RuntimeError(
                "Paged experts on Ascend: decode graphs require unquantized BF16 weights"
            )

    def validate(self, config) -> None:
        super().validate(config)

        if not cuda_graph_fully_disabled() and config.moe.moe_a2a_backend != "none":
            raise RuntimeError(
                "Paged experts on Ascend: decode graphs require standard dispatch (--moe-a2a-backend none)"
            )
        if not cuda_graph_fully_disabled() and not (
            check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
            and check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)
            and config.moe.paged_experts_num_resident not in (None, "auto")
        ):
            raise RuntimeError(
                "Paged experts on Ascend: graphs require full decode, disabled prefill "
                "graphs and explicit --paged-experts-num-resident. For eager use "
                "--disable-decode-cuda-graph --disable-prefill-cuda-graph"
            )
        if not envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get():
            raise RuntimeError(
                "Paged experts on Ascend: set SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1 so "
                "the expert weights stay ND: the host store must equal the GPU rows "
                "verbatim, which the NZ format cast breaks"
            )


register_runner_contract(MoeRunnerBackend.ASCEND.value, AscendRunnerContract())
