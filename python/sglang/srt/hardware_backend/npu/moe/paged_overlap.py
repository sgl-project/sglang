"""Single-wave Ascend BF16 page-in beside resident expert computation."""

from __future__ import annotations

import torch

from sglang.kernels.ops.moe.paged_experts_npu_gather import (
    paged_experts_copy_table,
    paged_experts_restore,
    paged_experts_split,
    supports_overlap_row,
)
from sglang.srt.hardware_backend.npu.moe.expert_store import MemFabricPageIn
from sglang.srt.hardware_backend.npu.moe.routing import (
    npu_moe_finalize_routing,
    npu_moe_init_routing,
)
from sglang.srt.layers.moe.moe_runner.ascend import AscendRunnerInput
from sglang.srt.layers.moe.paged_experts.executor import DeviceExecutor
from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod


class AscendOverlapExecutor(DeviceExecutor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.compute = None
        if (
            isinstance(self.base_method, UnquantizedFusedMoEMethod)
            and isinstance(self.store.backend, MemFabricPageIn)
            and self.store.backend.fused
            and set(self.store.host) == {"w13_weight", "w2_weight"}
            and all(
                t.dtype == torch.bfloat16 and supports_overlap_row(t[0])
                for t in self.store.host.values()
            )
        ):
            self.compute = torch.npu.Stream(device=self.residency.slot_expert.device)
            self._alternate_compute = torch.npu.Stream(device=self.compute.device)
            self.w13_index = tuple(self.store.host).index("w13_weight")

    def _project(self, layer, routed, w2_transfer=None):
        inputs = AscendRunnerInput(
            hidden_states=routed.hidden_states,
            hidden_states_scale=None,
            expert_tokens=routed.expert_tokens,
            group_list_type=1,
            w2_transfer=w2_transfer,
        )
        return self.base_method.runner.runner_core.run(inputs, layer, {}).hidden_states

    def run(self, layer, dispatch_output):
        x = dispatch_output.hidden_states
        topk = dispatch_output.topk_output
        ids = topk.topk_ids
        r = self.residency
        if (
            self.compute is None
            or not 0 < ids.numel() < r.slot_expert.numel()
            or x.dtype != torch.bfloat16
            or self.precopy_next is not None
            or r.precopy_join is not None
            or dispatch_output.hidden_states_pre_quant is not None
        ):
            return super().run(layer, dispatch_output)

        backend = self.store.backend
        routes = ids.int().contiguous()
        slots = torch.empty_like(routes)
        weights = torch.empty_like(routes, dtype=torch.float32)
        before = r.slot_expert.clone()
        backend.decide(
            r.decide_args(
                routes.flatten(),
                topk.topk_weights.flatten().float().contiguous(),
                slots.view(-1),
                weights.view(-1),
            )
        )

        # The stream pool can return the parent graph stream for a later layer.
        current = torch.npu.current_stream()
        compute = self.compute if self.compute != current else self._alternate_compute
        compute.wait_stream(current)
        desc = backend.descriptors
        # Small grids limit contention with resident GMM on 910B2.
        paged_experts_copy_table(desc, grid=4, table=self.w13_index)
        ready = current.record_event()
        paged_experts_copy_table(desc, grid=2, table=1 - self.w13_index)
        try:
            with torch.npu.stream(compute):
                k = r.slot_expert.numel()
                hot_slots, cold_slots, resident = paged_experts_split(
                    routes, slots, before, r.slot_lastuse, r.step
                )
                hot = npu_moe_init_routing(x, hot_slots, k, active_num=slots.numel())
                hits = self._project(layer, hot)
                cold = npu_moe_init_routing(x, cold_slots, k, active_num=slots.numel())
                rank = torch.arange(slots.numel(), device=x.device, dtype=torch.int32)
                scores = weights.to(topk.topk_weights.dtype).to(x.dtype)
                # Only gate/up needs to be ready here. The runner joins down before W2.
                compute.wait_event(ready)
                misses = self._project(layer, cold, w2_transfer=current)
                rows = paged_experts_restore(
                    hits, misses, hot.expanded_row_idx, cold.expanded_row_idx, resident
                )
                out = npu_moe_finalize_routing(
                    rows, rank, topk_weights=scores, topk_ids=slots
                )
        finally:
            current.wait_stream(compute)
        out.record_stream(current)
        return StandardCombineInput(
            hidden_states=self.contract.finish(
                merged=out,
                hidden_states=x,
                routed_scaling_factor=self.routed_scaling_factor,
                topk_output=topk,
            )
        )
