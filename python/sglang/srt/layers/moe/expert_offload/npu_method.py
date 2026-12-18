"""Ascend NPU FusedMoE method with paged (offloaded) experts.

Expert weights stay in pinned host memory. Each layer owns a fixed device table of
``K + S`` expert slots (``K`` resident + ``S`` staging), so its device footprint never
exceeds the configured budget. A step routes the current layer's experts through the
cache, waits on the transfer events of the slots it reads (on the compute stream, without
a host sync), runs the grouped matmuls over the slot table, and prefetches the next
layer's predicted experts into the next layer's staging slots on dedicated streams.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.hardware_backend.npu.moe.routing import (
    npu_moe_finalize_routing,
    npu_moe_init_routing,
)
from sglang.srt.layers.moe.expert_offload.budget import BudgetRequest
from sglang.srt.layers.moe.expert_offload.cache import PagedExpertCache
from sglang.srt.layers.moe.expert_offload.manager import (
    ExpertOffloadConfig,
    get_offload_manager,
)
from sglang.srt.layers.moe.expert_offload.predictor import (
    PredictContext,
    start_prediction,
)
from sglang.srt.layers.moe.expert_offload.transfer import TransferEngine
from sglang.srt.layers.moe.token_dispatcher.standard import (
    CombineInput,
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import TopKOutputChecker
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_exec, process_model_config


def _requested_num_resident() -> Optional[int]:
    """--paged-experts-num-resident: a positive count, or None for auto."""
    requested = get_exec().moe.paged_experts_num_resident
    return None if requested == "auto" else requested


def _current_npu_device() -> torch.device:
    return torch.device("npu", torch.npu.current_device())


def _pin(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_pinned():
        return tensor
    pinned = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    pinned.copy_(tensor)
    return pinned


class NpuExpertOffloadMoEMethod(FusedMoEMethodBase):
    """Unquantized BF16/FP16 MoE whose expert weights are paged from pinned host memory."""

    # Expert weights stay on the host; staging them to the device for post-load
    # processing would move the whole layer's experts into HBM and copy them back.
    post_load_device_staging = False

    def __init__(self, base_method=None):
        self.base_method = base_method
        self.runner = None
        self.num_experts = 0
        self.layer_id = -1
        self.num_resident = 0
        self.num_staging = 0
        self.num_slots = 0
        self.page_bytes = 0
        self.host_tables: dict[str, torch.Tensor] = {}
        self.device_tables: dict[str, torch.Tensor] = {}
        self.cache: Optional[PagedExpertCache] = None
        self.engine: Optional[TransferEngine] = None
        self.device: Optional[torch.device] = None
        self.step = 0
        self._registered = False
        # (expert, slot) pages of a fresh cache that are not on the device yet.
        self._initial_loads: tuple[tuple[int, int], ...] = ()

    # ------------------------------------------------------------------ setup
    def create_weights(
        self,
        layer,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ) -> None:
        if with_bias:
            raise NotImplementedError("NPU expert offload does not support expert bias")
        self.num_experts = num_experts
        self.layer_id = int(layer.layer_id)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size_per_partition
        self.params_dtype = params_dtype
        w13 = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size,
                dtype=params_dtype,
                device="cpu",
                pin_memory=True,
            ),
            requires_grad=False,
        )
        w2 = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=params_dtype,
                device="cpu",
                pin_memory=True,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13)
        layer.register_parameter("w2_weight", w2)
        set_weight_attrs(w13, extra_weight_attrs)
        set_weight_attrs(w2, extra_weight_attrs)
        # Keep references to the pinned host storage itself: a loader may stage the
        # parameter's .data elsewhere before process_weights_after_loading runs.
        self.host_tables = {"w13": w13.data, "w2": w2.data}

    def create_moe_runner(self, layer, moe_runner_config) -> None:
        self.runner = None

    def process_weights_after_loading(self, layer) -> None:
        if self.engine is not None:
            self.shutdown()
        manager = get_offload_manager()
        config = manager.config()
        host = {"w13": layer.w13_weight.data, "w2": layer.w2_weight.data}
        if all(tensor.device.type == "cpu" for tensor in host.values()):
            self.host_tables = {
                name: _pin(tensor) for name, tensor in host.items()
            }
        page_bytes = sum(
            table[0].numel() * table.element_size()
            for table in self.host_tables.values()
        )
        self.page_bytes = page_bytes
        top_k = int(layer.top_k)
        num_resident, num_staging, budget_bytes = self._size(
            config=config,
            manager=manager,
            top_k=top_k,
        )
        self.num_resident = num_resident
        self.num_staging = num_staging
        self.num_slots = num_resident + num_staging
        self.device = _current_npu_device()
        self.device_tables = {
            name: torch.zeros(
                (self.num_slots,) + tuple(table.shape[1:]),
                dtype=table.dtype,
                device=self.device,
            )
            for name, table in self.host_tables.items()
        }
        self.cache = PagedExpertCache(
            num_experts=self.num_experts,
            num_resident=num_resident,
            num_staging=num_staging,
            page_bytes=page_bytes,
            budget_bytes=budget_bytes,
        )
        self.engine = TransferEngine(
            host_tables=self.host_tables,
            device_tables=self.device_tables,
            wait_sample=config.wait_sample,
        )
        # Sharded loaders run this hook before the checkpoint fills the host store, so
        # the pages of the experts the cache starts with are copied at the first step.
        self._initial_loads = tuple(self.cache.resident.items())
        manager.register_layer(self.layer_id, self)
        self._registered = True

    def _size(
        self, *, config: ExpertOffloadConfig, manager, top_k: int
    ) -> tuple[int, int, Optional[int]]:
        requested = _requested_num_resident()
        num_experts = self.num_experts
        staging = config.num_staging
        if staging is None:
            staging = max(2, top_k)
        if requested is not None:
            resident = requested
            staging = min(staging, max(1, num_experts - min(resident, num_experts)))
            return min(resident, num_experts), staging, None
        if config.device_budget_gb is not None:
            num_layers = int(process_model_config().hf_config.num_hidden_layers)
            total_bytes = int(config.device_budget_gb * (1 << 30))
            request = BudgetRequest(
                device=int(torch.npu.current_device()),
                num_layers=num_layers,
                page_bytes=self.page_bytes,
                num_staging=staging,
                total_budget_bytes=total_bytes,
                min_resident=1,
            )
            # The policy returns resident slots; staging pages are already deducted from
            # the device budget inside BudgetRequest sizing.
            resident_slots = manager.allocate_budget(request)[0]
            resident = min(num_experts, resident_slots)
            if resident < 1:
                raise ValueError(
                    f"device budget {config.device_budget_gb} GiB leaves no resident slots "
                    f"for {num_layers} layers with {staging} staging slots of "
                    f"{self.page_bytes} bytes"
                )
            staging = min(staging, max(1, num_experts - resident))
            budget_bytes = (resident + staging) * self.page_bytes
            return resident, staging, budget_bytes
        resident = min(max(top_k, 1), num_experts)
        staging = min(staging, max(1, num_experts - resident))
        return resident, staging, None

    # ------------------------------------------------------------------ forward
    def apply(
        self, layer, dispatch_output: StandardDispatchOutput
    ) -> CombineInput:
        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        if not TopKOutputChecker.format_is_standard(topk_output):
            raise NotImplementedError(
                "NPU expert offload requires a standard top-k output, got "
                f"{type(topk_output).__name__}"
            )
        topk_weights = topk_output.topk_weights.to(x.dtype)
        topk_ids = topk_output.topk_ids.to(torch.int32)
        topk_weights, topk_ids = _drop_invalid_routes(topk_weights, topk_ids)
        if x.shape[0] == 0:
            return StandardCombineInput(hidden_states=torch.empty_like(x))
        self._load_initial_residents()
        manager = get_offload_manager()
        ctx = PredictContext(
            layer_id=self.layer_id,
            hidden_states=x,
            topk_ids=topk_ids,
            top_k=int(topk_ids.shape[-1]),
            step=self.step,
        )
        # Enqueue the next-layer gate projection before the host sync that reads this
        # layer's routed experts, so it overlaps both that sync and this layer's compute.
        prediction = start_prediction(manager.predictor(), ctx)
        experts = sorted(int(e) for e in torch.unique(topk_ids).tolist())
        if experts[0] < 0 or experts[-1] >= self.num_experts:
            raise ValueError(
                f"expert ids out of range [0, {self.num_experts}): {experts}"
            )

        waves = self.cache.plan_step(experts=experts, step=self.step)
        multi_wave = len(waves) > 1
        out = None
        for wave in waves:
            partial = self._run_wave(
                wave=wave,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                multi_wave=multi_wave,
            )
            out = partial if out is None else out + partial
            self.cache.finish_wave(wave)
        self.step += 1
        self._prefetch_overlap(prediction=prediction)
        return StandardCombineInput(hidden_states=out)

    def _load_initial_residents(self) -> None:
        if not self._initial_loads:
            return
        loads, self._initial_loads = self._initial_loads, ()
        self.engine.h2d_async(loads)

    def _run_wave(self, *, wave, x, topk_weights, topk_ids, multi_wave):
        if wave.loads:
            self.engine.h2d_async(wave.loads)
        if wave.promotions:
            self.engine.d2d_async(wave.promotions)
        slot_ids, weights = self._wave_routing(
            wave=wave,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            masked=multi_wave,
        )
        routed = npu_moe_init_routing(
            x,
            slot_ids,
            self.num_slots,
            quant_mode=-1,
            active_num=slot_ids.numel(),
        )
        # Enqueued after routing: routing runs while the slot transfers finish.
        self.engine.wait_compute(wave.slots)
        g1 = _grouped_matmul(
            routed.hidden_states, self.device_tables["w13"], routed.expert_tokens
        )
        act = torch.ops.npu.npu_swiglu(g1)
        g2 = _grouped_matmul(act, self.device_tables["w2"], routed.expert_tokens)
        self.engine.mark_compute_done(wave.slots)
        return npu_moe_finalize_routing(
            g2,
            routed.expanded_row_idx,
            topk_weights=weights,
            topk_ids=slot_ids,
        )

    def _wave_routing(self, *, wave, topk_weights, topk_ids, masked):
        # Build expert -> slot for this wave; experts outside the wave are masked to slot 0
        # with a zero weight so their contribution is exactly zero.
        slots_cpu = [0] * self.num_experts
        for expert, slot in zip(wave.experts, wave.slots):
            slots_cpu[expert] = slot
        slot_of = torch.tensor(slots_cpu, dtype=torch.int32, device=self.device)
        slot_ids = slot_of[topk_ids]
        if not masked:
            return slot_ids, topk_weights
        in_wave = torch.zeros(self.num_experts, dtype=torch.bool, device=self.device)
        in_wave[
            torch.tensor(wave.experts, dtype=torch.long, device=self.device)
        ] = True
        weights = topk_weights * in_wave[topk_ids].to(topk_weights.dtype)
        return slot_ids, weights

    def _prefetch_overlap(self, *, prediction) -> None:
        pred = prediction.result()
        if pred is None or not pred.experts:
            return
        target = get_offload_manager().layer_offload(pred.layer_id)
        if target is None:
            return
        target.prefetch(pred.experts)

    def prefetch(self, experts) -> None:
        config = get_offload_manager().config()
        max_pages = (
            config.max_prefetch
            if config.max_prefetch is not None
            else self.num_staging
        )
        plan = self.cache.plan_prefetch(
            experts=experts, max_pages=min(max_pages, self.num_staging)
        )
        if plan.loads:
            self.engine.h2d_async(plan.loads)

    # ------------------------------------------------------------------ reporting
    def metrics(self) -> dict:
        snapshot = {}
        if self.cache is not None:
            snapshot.update(self.cache.metrics())
        if self.engine is not None:
            snapshot.update(self.engine.metrics())
        snapshot["layer_id"] = self.layer_id
        snapshot["num_slots"] = self.num_slots
        snapshot["hidden_size"] = self.hidden_size
        snapshot["intermediate_size"] = self.intermediate_size
        return snapshot

    def shutdown(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None
        self.device_tables = {}
        self.cache = None
        self._initial_loads = ()
        if self._registered:
            self._registered = False


def _drop_invalid_routes(weights, ids):
    # Unconditional selects avoid a device-to-host sync on the common valid path.
    dropped = ids < 0
    weights = torch.where(dropped, torch.zeros_like(weights), weights)
    ids = torch.where(dropped, torch.zeros_like(ids), ids)
    return weights, ids


def _grouped_matmul(x, table, expert_tokens):
    return torch.ops.npu.npu_grouped_matmul(
        x=[x],
        weight=[table.transpose(1, 2)],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=expert_tokens.to(torch.int64),
        output_dtype=x.dtype,
    )[0]


def make_for_layer(layer, base_method=None) -> NpuExpertOffloadMoEMethod:
    return NpuExpertOffloadMoEMethod(base_method=base_method)
