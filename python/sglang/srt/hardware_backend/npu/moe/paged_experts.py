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
from sglang.srt.hardware_backend.npu.moe.expert_pool import ExpertPool, layout_key
from sglang.srt.hardware_backend.npu.moe.expert_store import NpuPostLoad
from sglang.srt.layers.moe.paged_experts.formats import (
    ExpertFormat,
    UnquantizedFormat,
    register_expert_formats,
)
from sglang.srt.layers.moe.paged_experts.runners import (
    CombiningContract,
    register_runner_contract,
)
from sglang.srt.layers.moe.paged_experts.store import rows_like
from sglang.srt.layers.moe.utils import MoeRunnerBackend


class NpuMoEFormat(ExpertFormat):
    """Layer methods and per-projection schemes that run through the Ascend MoE runner."""

    label = "Ascend ModelSlim MoE"

    @staticmethod
    def scheme_for(layer):
        return (getattr(layer, "w13_scheme", None), getattr(layer, "w2_scheme", None))

    @classmethod
    def supports(cls, base_method, scheme) -> bool:
        from sglang.srt.layers.quantization.modelslim.modelslim import (
            ModelSlimFusedMoEMethod,
        )
        from sglang.srt.layers.quantization.modelslim.schemes import ModelSlimMoEScheme

        return isinstance(base_method, ModelSlimFusedMoEMethod) and all(
            isinstance(s, ModelSlimMoEScheme) for s in scheme
        )


class AscendRunnerContract(CombiningContract):
    """Contract for ``MoeRunnerBackend.ASCEND``."""

    drops_outside = False
    repacks = True

    def device_executor_cls(self) -> type | None:
        if envs.SGLANG_ENABLE_NPU_PAGED_EXPERTS_OVERLAP.get():
            from sglang.srt.hardware_backend.npu.moe.paged_overlap import (
                AscendOverlapExecutor,
            )

            return AscendOverlapExecutor
        return None

    def runner_config(self, moe_runner_config, num_slots: int):
        config = self.combining_config(moe_runner_config, num_slots)
        return replace(config, num_experts=num_slots)

    def validate(self, config) -> None:
        super().validate(config)
        if config.moe.paged_experts_enable_disk:
            raise RuntimeError(
                "Paged experts on Ascend does not support --paged-experts-enable-disk."
            )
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
        is_mx = isinstance(
            getattr(layer, "w13_kernel", None), mx_kernels
        ) or isinstance(getattr(layer, "w2_kernel", None), mx_kernels)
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
        rows = rows_like(layer, qm.checkpoint_params)
        key = layout_key(qm.num_experts, rows, expert_format.scheme_types(layer))
        ExpertPool.instance().register(key)

    def make_post_load(self, layer, base_method, loads, unpaged):
        return NpuPostLoad(
            layer,
            base_method,
            loads,
            self.repacks,
            unpaged,
            pool=ExpertPool.instance(),
            layout_key=layout_key(
                loads.num_experts,
                loads.rows_like,
                layer.quant_method.format.scheme_types(layer),
            ),
        )


register_expert_formats("npu", (UnquantizedFormat, NpuMoEFormat))
register_runner_contract(MoeRunnerBackend.ASCEND.value, AscendRunnerContract())
