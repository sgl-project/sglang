"""Runs a paged forward step: page in, the wave's GEMMs, merge and finish per the runner
contract.

``EagerExecutor`` decides residency on the host and serves any step, in as many waves as it
needs. ``DeviceExecutor`` decides and pages on the GPU without a host sync, so CUDA graphs can
capture it; it serves the steps whose routed entries fit the K slots (one wave), which covers
decode up to ``K // top_k`` requests. Both finish through the same contract.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.layers.moe.paged_experts import runners
from sglang.srt.layers.moe.paged_experts.precopy import join, maybe_log
from sglang.srt.layers.moe.paged_experts.residency import (
    DeviceResidency,
    LRUPolicy,
    plan_waves,
)
from sglang.srt.layers.moe.paged_experts.runners import RunnerContract, run_on_slots
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.utils.device import (
    is_device_stream_capturing,
    is_pin_memory_available,
)


class EagerExecutor:
    def __init__(
        self,
        *,
        base_method,
        store: HostExpertStore,
        policy: LRUPolicy,
        contract: RunnerContract,
        num_experts: int,
        routed_scaling_factor: float,
        device_residency: Optional[DeviceResidency] = None,
    ):
        self.base_method = base_method
        self.store = store
        self.policy = policy
        self.contract = contract
        self.num_experts = num_experts
        self.routed_scaling_factor = routed_scaling_factor
        # Shared with a DeviceExecutor, whose steps (and graph replays) move it on the GPU.
        self.device_residency = device_residency
        # Fused host copy: the MoE kernel reads the device residency's count.
        self.fused_host_copy = False
        # Optional backend-neutral prefetch hook (e.g., Ascend eager prefetch).
        self.prefetch_backend = None

    def run(self, layer, dispatch_output):
        r = self.device_residency
        if r is not None:
            join(r)  # a pre-copy into this layer finishes before it reads the residency
            maybe_log()  # pre-copy counters, also from breakable-graph breaks (prefill)
        if r is not None and is_device_stream_capturing(
            dispatch_output.topk_output.topk_ids.device
        ):
            raise RuntimeError(
                "Paged experts: a captured decode batch routes more entries than the K "
                "resident slots; capture batch sizes must stay at or below K // top_k"
            )
        if self.fused_host_copy:
            # This step pages before its GEMMs: the MoE kernel has nothing to read from the host.
            r.count.zero_()
        out = self._run(layer, dispatch_output)
        if r is not None:
            r.store_from(self.policy)
        return out

    def _run(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        # Routed entries per expert (padding at index E), read with the device residency
        # state in one sync.
        topk_ids = topk_ids.masked_fill(
            (topk_ids < 0) | (topk_ids >= self.num_experts), self.num_experts
        )
        ids = topk_ids.flatten().long()
        counts = torch.zeros(self.num_experts + 1, dtype=torch.int32, device=ids.device)
        counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        r = self.device_residency
        prefetch = self.prefetch_backend
        prefetch_candidates = None
        if prefetch is not None and r is None:
            routed, prefetch_candidates = prefetch.prepare_step(
                layer, dispatch_output.hidden_states, counts, self.num_experts
            )
        else:
            routed = counts.tolist() if r is None else r.load_into(self.policy, counts)
        distinct = [e for e in range(self.num_experts) if routed[e]]
        with self.store.host_planned():
            waves = plan_waves(
                policy=self.policy,
                distinct=distinct,
                in_host_rows=self.store.in_host_rows(),
            )
            merged = self._run_waves(
                layer,
                dispatch_output,
                waves,
                routed,
                topk_ids,
                prefetch_candidates=prefetch_candidates,
            )
        if prefetch is not None:
            prefetch.finish_step(layer)
        return StandardCombineInput(
            hidden_states=self.contract.finish(
                merged=merged,
                hidden_states=dispatch_output.hidden_states,
                routed_scaling_factor=self.routed_scaling_factor,
                topk_output=topk_output,
            )
        )

    def _run_waves(
        self,
        layer,
        dispatch_output,
        waves,
        routed,
        topk_ids,
        prefetch_candidates=None,
    ):
        """The step's merged entries, or for a runner that combines, its output: one wave's
        as the runner returns it, several waves' added in FP32."""
        merged = None
        prefetch = self.prefetch_backend
        phys_waves = (
            prefetch.promote_waves(layer, waves) if prefetch is not None else None
        )
        # Every wave's slot map in one upload that does not wait for the GPU. Index E stays
        # -1 for all padding entries.
        to_slot = torch.full((len(waves), self.num_experts + 1), -1, dtype=torch.int32)
        for w, wave in enumerate(waves):
            wave_slots = phys_waves[w] if phys_waves is not None else wave.slots
            to_slot[w, wave.experts] = torch.tensor(wave_slots, dtype=torch.int32)
        if is_pin_memory_available(topk_ids.device):
            to_slot = to_slot.pin_memory()
        to_slot = to_slot.to(topk_ids.device, non_blocking=True)
        for w, wave in enumerate(waves):
            if prefetch is not None:
                prefetch.page_in_wave(layer, wave, self.store)
                if w == len(waves) - 1:
                    prefetch.launch_next(
                        layer, dispatch_output.hidden_states, prefetch_candidates
                    )
            else:
                self.store.page_in(layer=layer, loads=wave.loads)
            slots = to_slot[w][topk_ids]
            if len(waves) == 1 and not self._bounded(layer, dispatch_output, slots):
                # Only padding is outside the wave.
                merged = run_on_slots(self.base_method, layer, dispatch_output, slots)
                if prefetch is not None:
                    prefetch.after_wave_compute(layer, wave)
                break
            out = self.contract.run_wave(
                base_method=self.base_method,
                layer=layer,
                dispatch_output=dispatch_output,
                slots=slots,
                merged=None if self.contract.combines else merged,
                num_entries=sum(routed[e] for e in wave.experts),
            )
            if prefetch is not None:
                prefetch.after_wave_compute(layer, wave)
            if not self.contract.combines or merged is None:
                merged = out
            else:
                if merged.dtype != torch.float32:
                    merged = merged.float()
                merged.add_(out)
        if merged is None:  # no routed entry in any wave: only padding
            merged = run_on_slots(self.base_method, layer, dispatch_output, slots)
        return merged

    def _bounded(self, layer, dispatch_output, slots) -> bool:
        """Whether a one-wave step larger than one compacted call goes through the contract's
        waves, which bound each runner call's rows (``runners.COMPACT_ROWS``)."""
        return slots.numel() > runners.COMPACT_ROWS and self.contract.compacts(
            self.base_method, layer, dispatch_output
        )


class DeviceExecutor:
    """One wave, decided and paged on the GPU: a step with at most K routed entries needs at
    most K distinct experts, so they all fit the slots at once."""

    def __init__(
        self,
        *,
        base_method,
        store: HostExpertStore,
        residency: DeviceResidency,
        contract: RunnerContract,
        routed_scaling_factor: float,
    ):
        self.base_method = base_method
        self.store = store
        self.residency = residency
        self.contract = contract
        self.routed_scaling_factor = routed_scaling_factor
        # The next MoE layer's pre-copy, launched after this layer's gather; set by
        # ``precopy.install``.
        self.precopy_next = None
        # Fused host copy: the MoE kernel pages the experts in as it computes.
        self.fused_host_copy = False

    def run(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        r = self.residency
        join(r)  # a pre-copy into this layer finishes before its decide
        topk_output = dispatch_output.topk_output
        topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
        run_ids = torch.empty(topk_ids.shape, dtype=torch.int32, device=topk_ids.device)
        run_w = torch.empty(topk_ids.shape, dtype=torch.float32, device=topk_ids.device)
        self.store.decide_and_gather(
            r,
            topk_ids.flatten().to(torch.int32).contiguous(),
            topk_weights.flatten().to(torch.float32).contiguous(),
            run_ids.view(-1),
            run_w.view(-1),
            host_ids=self.fused_host_copy,
        )
        if not self.fused_host_copy and not is_device_stream_capturing(topk_ids.device):
            # Not a graph replay: page in what the gather left on disk before the GEMM.
            self.store.resolve_pending()
        pre = self.precopy_next
        if (
            pre is not None
            and dispatch_output.hidden_states.shape[0] > 0
            and not is_in_breakable_cuda_graph()
        ):
            pre.launch(dispatch_output.hidden_states)
        # Every routed expert is now resident, or will be when the MoE kernel has run; padding
        # got slot 0 and weight 0.
        wave_output = dispatch_output._replace(
            topk_output=topk_output._replace(
                topk_ids=run_ids, topk_weights=run_w.to(topk_weights.dtype)
            )
        )
        partial = self.base_method.apply(
            layer=layer, dispatch_output=wave_output
        ).hidden_states
        return StandardCombineInput(
            hidden_states=self.contract.finish(
                merged=partial,
                hidden_states=dispatch_output.hidden_states,
                routed_scaling_factor=self.routed_scaling_factor,
                topk_output=topk_output,
            )
        )
