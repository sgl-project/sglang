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

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe.expert_store import (
    ExpertPool,
    NpuPostLoad,
)
from sglang.srt.layers.moe.paged_experts.runners import (
    CombiningContract,
    register_runner_contract,
)
from sglang.srt.layers.moe.paged_experts.store import rows_like
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.model_executor.cuda_graph_config import Backend


class AscendRunnerContract(CombiningContract):
    """Contract for ``MoeRunnerBackend.ASCEND``."""

    drops_outside = False
    repacks = True
    supported_decode_graph_backends = (Backend.DISABLED, Backend.FULL)

    def runner_config(self, moe_runner_config, num_slots: int):
        config = self.combining_config(moe_runner_config, num_slots)
        return replace(config, num_experts=num_slots)

    def validate(self, config) -> None:
        super().validate(config)
        if not envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get():
            raise RuntimeError(
                "Paged experts on Ascend: set SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1 so "
                "the expert weights stay ND: the host store must equal the GPU rows "
                "verbatim, which the NZ format cast breaks"
            )

    def check_layer(self, layer, expert_format) -> None:
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUMXFP8MoEMethod,
            NPUW4A4MXFP4MoEMethod,
            NPUW4A8MXFP4MoEMethod,
        )

        mx_kernels = (NPUMXFP8MoEMethod, NPUW4A4MXFP4MoEMethod, NPUW4A8MXFP4MoEMethod)
        is_mx = isinstance(getattr(layer, "w13_kernel", None), mx_kernels) or isinstance(
            getattr(layer, "w2_kernel", None), mx_kernels
        )
        # MX kernels consume transposed weight and scale views. Fixed slots keep
        # those views and eager page-in uses a strided copy for the scales.
        # Resizing recreates tables from shape alone; graph gather copies flat rows.
        qm = layer.quant_method
        if is_mx and (qm.auto_size or qm.graphs):
            raise RuntimeError(
                "Paged experts: Ascend MXFP weights and scales require an explicit "
                "--paged-experts-num-resident and disabled prefill and decode graphs "
                "to preserve their transposed layouts"
            )
        # Register this layer's layout before the first post-load sizes the shared pool.
        ExpertPool.for_layer(rows_like(layer, qm.checkpoint_params), qm.num_experts)

    def make_post_load(self, layer, base_method, loads, unpaged):
        return NpuPostLoad(
            layer,
            base_method,
            loads,
            self.repacks,
            unpaged,
            pool=ExpertPool.instance(),
        )


register_runner_contract(MoeRunnerBackend.ASCEND.value, AscendRunnerContract())
