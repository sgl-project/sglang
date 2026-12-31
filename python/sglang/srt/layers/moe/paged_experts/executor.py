"""Runs a paged forward step: page in, the wave's GEMMs, merge and finish per the runner
contract.

``EagerExecutor`` decides residency on the host and serves any step, in as many waves as it
needs. ``DeviceExecutor`` decides and pages on the GPU without a host sync, so CUDA graphs can
capture it; it serves the steps whose routed entries fit the K slots (one wave), which covers
decode up to ``K // top_k`` requests. Both finish through the same contract.
"""

from __future__ import annotations

import time
from typing import Optional

import torch

from sglang.srt.layers.moe.paged_experts import runners, telemetry
from sglang.srt.layers.moe.paged_experts.precopy import join, maybe_log
from sglang.srt.layers.moe.paged_experts.prior import (
    dump_prior_path,
    get_prior_recorder,
)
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
        layer_id: Optional[int] = None,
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
        self.layer_id = layer_id
        # Host-side telemetry counters (no extra sync unless timing is opted in).
        self.stat_steps = 0
        self.stat_routed = 0
        self.stat_hits = 0
        self.stat_misses = 0
        self.stat_transfer_ms = 0.0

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
        telemetry.maybe_write_stats_file()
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
        routed = counts.tolist() if r is None else r.load_into(self.policy, counts)
        if dump_prior_path() and self.layer_id is not None:
            get_prior_recorder().record(self.layer_id, routed, self.num_experts)
        distinct = [e for e in range(self.num_experts) if routed[e]]
        pre_resident = set(self.policy.resident.keys())
        step_routed = sum(routed[e] for e in distinct)
        step_hits = sum(routed[e] for e in distinct if e in pre_resident)
        with self.store.host_planned():
            waves = plan_waves(
                policy=self.policy,
                distinct=distinct,
                in_host_rows=self.store.in_host_rows(),
            )
            step_misses = sum(len(w.loads) for w in waves)
            self.stat_steps += 1
            self.stat_routed += step_routed
            self.stat_hits += step_hits
            self.stat_misses += step_misses
            merged = self._run_waves(layer, dispatch_output, waves, routed, topk_ids)
        return StandardCombineInput(
            hidden_states=self.contract.finish(
                merged=merged,
                hidden_states=dispatch_output.hidden_states,
                routed_scaling_factor=self.routed_scaling_factor,
                topk_output=topk_output,
            )
        )

    def _run_waves(self, layer, dispatch_output, waves, routed, topk_ids):
        """The step's merged entries, or for a runner that combines, its output: one wave's
        as the runner returns it, several waves' added in FP32."""
        merged = None
        # Every wave's slot map in one upload that does not wait for the GPU. Index E stays
        # -1 for all padding entries.
        to_slot = torch.full((len(waves), self.num_experts + 1), -1, dtype=torch.int32)
        for w, wave in enumerate(waves):
            to_slot[w, wave.experts] = torch.tensor(wave.slots, dtype=torch.int32)
        if is_pin_memory_available(topk_ids.device):
            to_slot = to_slot.pin_memory()
        to_slot = to_slot.to(topk_ids.device, non_blocking=True)
        do_timing = telemetry.timing_enabled()
        dev_mod = torch.get_device_module(topk_ids.device) if do_timing else None
        for w, wave in enumerate(waves):
            if do_timing and wave.loads:
                dev_mod.current_stream().synchronize()
                t0 = time.perf_counter()
                self.store.page_in(layer=layer, loads=wave.loads)
                dev_mod.current_stream().synchronize()
                self.stat_transfer_ms += (time.perf_counter() - t0) * 1000.0
            else:
                self.store.page_in(layer=layer, loads=wave.loads)
            slots = to_slot[w][topk_ids]
            if len(waves) == 1 and not self._bounded(layer, dispatch_output, slots):
                # Only padding is outside the wave.
                merged = run_on_slots(self.base_method, layer, dispatch_output, slots)
                break
            out = self.contract.run_wave(
                base_method=self.base_method,
                layer=layer,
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
        # The next MoE layer's pre-copy (1-hop, and optional 2-hop), launched after this layer's
        # gather; set by ``precopy.install``.
        self.precopy_next = None
        self.precopy_next_2hop = None
        # Fused host copy: the MoE kernel pages the experts in as it computes.
        self.fused_host_copy = False
        self.stat_transfer_ms = 0.0

    def run(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        r = self.residency
        join(r)  # a pre-copy into this layer finishes before its decide
        topk_output = dispatch_output.topk_output
        topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
        run_ids = torch.empty(topk_ids.shape, dtype=torch.int32, device=topk_ids.device)
        run_w = torch.empty(topk_ids.shape, dtype=torch.float32, device=topk_ids.device)
        capturing = is_device_stream_capturing(topk_ids.device)
        do_timing = telemetry.timing_enabled() and not capturing
        if do_timing:
            dev_mod = torch.get_device_module(topk_ids.device)
            dev_mod.current_stream().synchronize()
            t0 = time.perf_counter()
        self.store.decide_and_gather(
            r,
            topk_ids.flatten().to(torch.int32).contiguous(),
            topk_weights.flatten().to(torch.float32).contiguous(),
            run_ids.view(-1),
            run_w.view(-1),
            host_ids=self.fused_host_copy,
        )
        if do_timing:
            dev_mod.current_stream().synchronize()
            self.stat_transfer_ms += (time.perf_counter() - t0) * 1000.0
        if not self.fused_host_copy and not capturing:
            # Not a graph replay: page in what the gather left on disk before the GEMM.
            self.store.resolve_pending()
        if (
            dispatch_output.hidden_states.shape[0] > 0
            and not is_in_breakable_cuda_graph()
        ):
            pre = self.precopy_next
            if pre is not None:
                pre.launch(dispatch_output.hidden_states)
            pre2 = self.precopy_next_2hop
            if pre2 is not None:
                pre2.launch(dispatch_output.hidden_states)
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
