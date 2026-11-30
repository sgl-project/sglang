"""Runs a paged forward step: page in, the wave's GEMMs, merge and finish per the runner
contract.

``EagerExecutor`` decides residency on the host and serves any step, in as many waves as it
needs. ``DeviceExecutor`` decides and pages on the GPU without a host sync, so CUDA graphs can
capture it; it serves the steps whose routed entries fit the K slots (one wave), which covers
decode up to ``K // top_k`` requests. Both finish through the same contract.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Callable, Optional

import torch

from sglang.srt.layers.moe.paged_experts import runners
from sglang.srt.layers.moe.paged_experts.precopy import join, maybe_log
from sglang.srt.layers.moe.paged_experts.residency import (
    DeviceResidency,
    LRUPolicy,
    Wave,
    plan_waves,
)
from sglang.srt.layers.moe.paged_experts.runners import RunnerContract, run_on_slots
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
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
        prefill_bytes: Optional[Callable[[int, int], int]] = None,
    ):
        self.base_method = base_method
        self.store = store
        self.policy = policy
        self.contract = contract
        self.num_experts = num_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.prefill_bytes = prefill_bytes
        # Shared with a DeviceExecutor, whose steps (and graph replays) move it on the GPU.
        self.device_residency = device_residency

    def run(self, layer, dispatch_output):
        r = self.device_residency
        if r is not None:
            join(r)  # a pre-copy into this layer finishes before it reads the residency
            maybe_log()  # pre-copy counters, also from breakable-graph breaks (prefill)
        if r is not None and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Paged experts: a captured decode batch routes more entries than the K "
                "resident slots; capture batch sizes must stay at or below K // top_k"
            )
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
        ids = topk_ids.flatten().long()
        ids = ids.masked_fill(ids < 0, self.num_experts)
        counts = torch.zeros(self.num_experts + 1, dtype=torch.int32, device=ids.device)
        counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        r = self.device_residency
        routed = counts.tolist() if r is None else r.load_into(self.policy, counts)
        distinct = [e for e in range(self.num_experts) if routed[e]]
        with self.store.host_planned():
            waves = plan_waves(
                policy=self.policy,
                distinct=distinct,
                in_host_rows=self.store.in_host_rows(),
            )
            merged = self._run_waves(layer, dispatch_output, waves, routed, topk_ids)
        return StandardCombineInput(
            hidden_states=self.contract.finish(
                merged=merged,
                hidden_states=dispatch_output.hidden_states,
                routed_scaling_factor=self.routed_scaling_factor,
            )
        )

    def _run_waves(self, layer, dispatch_output, waves, routed, topk_ids):
        """The step's merged entries, or for a runner that combines, its output: one wave's
        as the runner returns it, several waves' added in FP32."""
        merged = None
        staging = None
        scratch_layer = None
        if (
            len(waves) > 1
            and topk_ids.is_cuda
            and type(self.store) is HostExpertStore
            and has_forward_context()
        ):
            staging = get_forward_context().paged_expert_staging
            if staging is not None and not torch.cuda.is_current_stream_capturing():
                workspace = (
                    self.prefill_bytes(
                        dispatch_output.hidden_states.size(0), topk_ids.size(-1)
                    )
                    if self.prefill_bytes is not None
                    else 0
                )
                scratch_layer = staging.prepare(
                    layer, self.store.host, self.policy.num_slots, workspace
                )

        if scratch_layer is not None:
            waves = list(waves)
            # Residents are ordered first, so only wave zero can have cache hits.
            # Number scratch experts densely so the runner's padding slot 0 is valid,
            # including when the last wave only fills part of the scratch bank.
            for i in range(1, len(waves), 2):
                experts = waves[i].experts
                slots = list(range(len(experts)))
                waves[i] = Wave(experts, slots, list(zip(experts, slots)))
        bank_layers = (layer, scratch_layer)

        # Every wave's slot map in one upload that does not wait for the GPU. Index E (and -1,
        # which wraps to it) stays -1: padded routing entries are masked.
        to_slot = torch.full((len(waves), self.num_experts + 1), -1, dtype=torch.int32)
        for w, wave in enumerate(waves):
            to_slot[w, wave.experts] = torch.tensor(wave.slots, dtype=torch.int32)
        if topk_ids.is_cuda:
            to_slot = to_slot.pin_memory()
        to_slot = to_slot.to(topk_ids.device, non_blocking=True)

        for w, wave in enumerate(waves):
            if scratch_layer is None or w == 0:
                self.store.page_in(layer=layer, loads=wave.loads)
            slots = to_slot[w][topk_ids]
            if len(waves) == 1 and not self._bounded(layer, dispatch_output, slots):
                # Only padding is outside the wave.
                merged = run_on_slots(self.base_method, layer, dispatch_output, slots)
                break
            bank = w % 2 if scratch_layer is not None else 0
            access = (
                staging.consume(bank, staged=w > 0)
                if scratch_layer is not None
                else nullcontext()
            )
            with access:
                # consume has already queued this wave's wait on ready.
                # Now stage may record ready again for the opposite bank.
                if scratch_layer is not None and w + 1 < len(waves):
                    next_bank = 1 - bank
                    staging.stage(
                        self.store,
                        bank_layers[next_bank],
                        waves[w + 1].loads,
                        next_bank,
                    )
                out = self.contract.run_wave(
                    base_method=self.base_method,
                    layer=bank_layers[bank],
                    dispatch_output=dispatch_output,
                    slots=slots,
                    merged=None if self.contract.combines else merged,
                    num_entries=sum(routed[e] for e in wave.experts),
                )
            if not self.contract.combines or merged is None:
                merged = out
            else:
                if merged.dtype != torch.float32:
                    merged = merged.float()
                merged.add_(out)
        if scratch_layer is not None:
            self.policy.retain_waves(waves[::2])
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

    def run(self, layer, dispatch_output):
        from sglang.kernels.ops.moe.paged_experts import paged_experts_decide
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        r = self.residency
        join(r)  # a pre-copy into this layer finishes before its decide
        topk_output = dispatch_output.topk_output
        topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
        run_ids = torch.empty(topk_ids.shape, dtype=torch.int32, device=topk_ids.device)
        run_w = torch.empty(topk_ids.shape, dtype=torch.float32, device=topk_ids.device)
        paged_experts_decide(
            topk_ids.flatten().to(torch.int32),
            topk_weights.flatten().to(torch.float32),
            r.step,
            r.slot_expert,
            r.expert_slot,
            r.slot_lastuse,
            r.src,
            r.dst,
            r.count,
            run_ids.view(-1),
            run_w.view(-1),
        )
        self.store.gather(src=r.src, dst=r.dst, count=r.count)
        if not torch.cuda.is_current_stream_capturing():
            # Not a graph replay: page in what the gather left on disk before the GEMM.
            self.store.resolve_pending()
        pre = self.precopy_next
        if (
            pre is not None
            and dispatch_output.hidden_states.shape[0] > 0
            and not is_in_breakable_cuda_graph()
        ):
            pre.launch(dispatch_output.hidden_states)
        # Every routed expert is now resident; padding got slot 0 and weight 0.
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
            )
        )
