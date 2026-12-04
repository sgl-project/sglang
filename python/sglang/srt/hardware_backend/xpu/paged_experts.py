"""Paged Experts contract for the native XPU FP8 MoE kernel."""

from dataclasses import replace

import torch

from sglang.srt.layers.moe.paged_experts.formats import Fp8BlockFormat, Fp8OnlineFormat
from sglang.srt.layers.moe.paged_experts.runners import (
    RunnerContract,
    _compact_calls,
    _run_compacted,
    _unquantized_inputs,
    register_runner_contract,
    runner_config,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled


class XpuFp8Contract(RunnerContract):
    # The Xe2 FP8 grouped GEMM requires an aligned expert table.
    slot_alignment = 8

    def runner_config(self, moe_runner_config, num_slots: int):
        # Routes have been remapped to the slot table, so the native kernel
        # sees a local table of K experts without expert parallelism.
        return replace(
            runner_config(moe_runner_config, num_slots), num_experts=num_slots
        )

    def check_layer(self, layer, expert_format) -> None:
        from sgl_kernel.utils import is_xe2_arch

        if not is_xe2_arch() or layer.moe_runner_config.params_dtype != torch.bfloat16:
            raise RuntimeError(
                "Paged experts: the native XPU FP8 runner requires Xe2 and BF16 inputs"
            )
        if isinstance(expert_format, Fp8OnlineFormat):
            return
        base_method = layer.quant_method.base_method
        if isinstance(expert_format, Fp8BlockFormat) and tuple(
            base_method.weight_block_size
        ) == (128, 128):
            return
        raise RuntimeError(
            "Paged experts: the native XPU runner supports online FP8 and "
            "FP8 checkpoints with 128x128 block scales"
        )

    def validate(self, config) -> None:
        if not cuda_graph_fully_disabled():
            raise RuntimeError(
                "Paged experts: the native XPU FP8 runner requires eager prefill and decode"
            )
        if config.moe.paged_experts_enable_disk:
            raise RuntimeError(
                "Paged experts: the native XPU FP8 runner pages from pinned host memory"
            )

    def compacts(self, base_method, layer, dispatch_output) -> bool:
        return _unquantized_inputs(dispatch_output)

    def run_wave(
        self, base_method, layer, dispatch_output, slots, merged, num_entries=None
    ):
        if not self.compacts(base_method, layer, dispatch_output):
            raise RuntimeError(
                "Paged experts: the native XPU FP8 runner needs BF16 inputs"
            )
        for entries in _compact_calls(slots, num_entries):
            merged = _run_compacted(
                base_method, layer, dispatch_output, slots, entries, merged
            )
        return merged

    def _sum_top_k(self, entries, out, routed_scaling_factor: float) -> None:
        out.copy_(entries.sum(dim=1, dtype=torch.float32).mul_(routed_scaling_factor))


XPU_FP8_CONTRACT = XpuFp8Contract()
register_runner_contract(MoeRunnerBackend.INTEL_XPU.value, XPU_FP8_CONTRACT)
