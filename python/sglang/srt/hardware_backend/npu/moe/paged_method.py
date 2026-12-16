"""TP1 eager BF16 SwiGLU experts, backed by permanently resident CPU pages."""

from contextlib import nullcontext
from threading import RLock

import torch
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe.paged_plan import (
    fixed_layer_budget,
    group_routes,
    grouped_positions,
    resident_count,
)
from sglang.srt.hardware_backend.npu.moe.paged_transfer import (
    RouteHistory,
    Transfers,
    next_gate_candidates,
)
from sglang.srt.hardware_backend.npu.moe.routing import npu_moe_finalize_routing
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.paged_experts.residency import LRUPolicy, plan_waves
from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.runtime_context import (
    get_exec,
    get_model,
    get_parallel,
    get_spec,
    process_model_config,
)


class AscendPagedMethod(FusedMoEMethodBase, torch.nn.Module):
    def __init__(self, base, requested, budget_policy=fixed_layer_budget):
        torch.nn.Module.__init__(self)
        self.base = base
        self.requested = requested
        self.budget_policy = budget_policy
        self.lock = RLock()
        self.epoch = 0
        self.staged = None
        self.staged_pages = {}
        self.stage_release = None
        self.next_gate = None
        self.predictor = None
        self.transfers = None
        self.prefetch_margin = 0.0
        self.table_views = None
        self.host_views = None
        self.tables_t = None
        self.tables_t_resident = None

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        with_bias=False,
        **extra,
    ):
        cfg = layer.moe_runner_config
        if (
            params_dtype != torch.bfloat16
            or with_bias
            or not cfg.is_gated
            or cfg.activation != "silu"
            or cfg.apply_router_weight_on_input
            or cfg.no_combine
            or cfg.swiglu_limit
            or cfg.gemm1_alpha
            or cfg.gemm1_clamp_limit
            or cfg.routed_scaling_factor not in (None, 1.0)
        ):
            raise ValueError(
                "Ascend paged experts require unquantized BF16, bias-free standard SwiGLU"
            )
        self.num_experts = num_experts
        self.top_k = cfg.top_k
        self.page_bytes = (
            3 * hidden_size * intermediate_size_per_partition * params_dtype.itemsize
        )
        self.staging_count = envs.SGLANG_NPU_PAGED_EXPERTS_STAGING_SLOTS.get()
        if not 1 <= self.staging_count <= 8:
            raise ValueError("Paged expert staging must reserve one to eight slots")
        if self.staging_count != 1 and envs.SGLANG_NPU_PAGED_EXPERTS_PROMOTE_COPY.get():
            raise ValueError("D2D promotion requires one staging slot")
        hf_cfg = process_model_config().hf_config
        layers = getattr(hf_cfg, "num_hidden_layers", None)
        if layers is None:
            layers = hf_cfg.text_config.num_hidden_layers
        budget = self.budget_policy(
            torch.npu.current_device(),
            envs.SGLANG_NPU_PAGED_EXPERTS_MB.get() * 2**20,
            layers,
        )
        self.slots = resident_count(
            self.requested, num_experts, self.top_k, self.page_bytes, budget, self.staging_count
        )
        host_budget = get_exec().moe.paged_experts_host_memory_gb
        if (
            host_budget is not None
            and self.page_bytes * num_experts * layers > host_budget * 2**30
        ):
            raise ValueError(
                "Ascend paged experts require RAM for all expert pages; increase host budget"
            )
        # The dispatcher keeps its logical expert count E.
        self.base.create_weights(
            layer,
            self.slots + self.staging_count,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra,
        )
        self.tables = (layer.w13_weight, layer.w2_weight)
        self.host = tuple(
            torch.empty(
                (num_experts, *t.shape[1:]),
                dtype=t.dtype,
                device="cpu",
                pin_memory=True,
            )
            for t in self.tables
        )
        self.shards = set()
        for name, table, host in zip(
            ("w13_weight", "w2_weight"), self.tables, self.host
        ):
            table.weight_loader = self._loader(layer, name, host)
        layer.weight_load_method = self.base
        layer._derived_weight_cache_error = (
            "Restart the paged expert server to load new weights"
        )
        self.policy = LRUPolicy(self.slots)
        self.slot_map = list(range(self.slots))
        self.stage_slots = list(range(self.slots, self.slots + self.staging_count))
        self.last_use = [None] * (self.slots + self.staging_count)
        self.history = RouteHistory(self.num_experts)

    def _loader(self, layer, name, host):
        def load(param, loaded_weight, weight_name, shard_id, expert_id=None):
            if self.shards is None:
                raise RuntimeError(
                    "Reloading live paged expert weights requires a server restart"
                )
            if expert_id is None or not 0 <= expert_id < self.num_experts:
                raise ValueError("Ascend paging requires a per-expert checkpoint")
            if (shard_id == "w2") != (name == "w2_weight"):
                raise ValueError(f"Unexpected shard {shard_id} for {name}")
            row = torch.nn.Parameter(
                host[expert_id : expert_id + 1], requires_grad=False
            )
            row.__dict__.update(param.__dict__)
            layer._weight_loader_impl(
                row, loaded_weight, weight_name, shard_id=shard_id, expert_id=0
            )
            self.shards.add((expert_id, shard_id))

        return load

    def create_moe_runner(self, layer, moe_runner_config):
        # Direct grouped matmuls consume standard top-k and produce StandardCombineInput.
        pass

    def process_weights_after_loading(self, layer):
        if get_model().load_format == "dummy":
            for host in self.host:
                host.zero_()
        elif len(self.shards) != self.num_experts * 3:
            raise ValueError(
                f"Incomplete paged expert weights for layer {layer.layer_id}"
            )
        for table, host in zip(self.tables, self.host):
            table[: self.slots].copy_(host[: self.slots])
        width = self.slots + self.staging_count + self.top_k
        self.route_host = torch.empty(
            width, dtype=torch.int64, device="cpu", pin_memory=True
        )
        self.route_view = self.route_host.numpy()
        self.route_view_i32 = self.route_view.view("int32")
        self.route_device = torch.empty_like(self.route_host, device=self.tables[0].device)
        self.route_user = None
        total_slots = self.slots + self.staging_count
        self.table_views = tuple(
            tuple(table[s] for s in range(total_slots)) for table in self.tables
        )
        self.host_views = tuple(
            tuple(host[e] for e in range(self.num_experts)) for host in self.host
        )
        self.tables_t = tuple(table.transpose(1, 2) for table in self.tables)
        self.tables_t_resident = tuple(
            table[: self.slots].transpose(1, 2) for table in self.tables
        )
        self.shards = None

    def copy_host(self, expert, slot):
        self.copy_host_pages(((expert, slot),))

    def copy_host_pages(self, loads):
        if self.table_views is not None and self.host_views is not None:
            dst = [tv[slot] for _, slot in loads for tv in self.table_views]
            src = [hv[expert] for expert, _ in loads for hv in self.host_views]
            torch._foreach_copy_(dst, src, non_blocking=True)
            return
        torch._foreach_copy_(
            [table[slot] for _, slot in loads for table in self.tables],
            [host[expert] for expert, _ in loads for host in self.host],
            non_blocking=True,
        )

    def apply(self, layer, dispatch_output):
        from sgl_kernel_npu.operators import activation

        x = dispatch_output.hidden_states
        topk = dispatch_output.topk_output
        if not x.shape[0]:
            return StandardCombineInput(hidden_states=x)
        ids = topk.topk_ids
        # While real routing finishes, the previous layer's worker can still publish
        # its page. Closing the epoch before this D2H would throw away timely copies.
        lookahead = None
        predict = self.next_gate is not None and x.size(0) <= 4
        if predict and self.predictor == "inline":
            weight, target = self.next_gate
            candidates = next_gate_candidates(
                x, weight, target.top_k, margin=self.prefetch_margin, multi_row=True
            )
            if candidates.dtype != ids.dtype:
                candidates = candidates.to(ids.dtype)
            flat_ids = torch.cat((ids.flatten(), candidates)).tolist()
            routes, lookahead = flat_ids[: ids.numel()], flat_ids[ids.numel() :]
        else:
            routes = ids.flatten().tolist()
        groups = group_routes(routes, self.num_experts)
        guard = self.lock if self.transfers._lock_required else nullcontext()
        with guard:
            self.epoch += 1
            if self.predictor == "history":
                first_routes = tuple(e for e in routes[: self.top_k] if e >= 0)
                self.history.observe(first_routes)
            if predict:
                weight, target = self.next_gate
                if lookahead is not None:
                    prefetch = self.transfers.predict_from_candidates, (lookahead, target)
                elif self.predictor == "history":
                    prefetch = self.transfers.predict_from_routes, (first_routes, target)
                else:
                    prefetch = self.transfers.predict_next, (x, weight, target)
            else:
                prefetch = None
            waves = plan_waves(self.policy, sorted(groups))
            values = None
            combined = None
            current = torch.npu.current_stream(x.device)
            single_token = x.size(0) == 1 and len(waves) == 1
            for wave in waves:
                if not wave.experts:
                    continue
                promote = self.transfers.rotate_slots
                staged = self.transfers.promote(self, wave) if promote else None
                positions, counts = grouped_positions(
                    wave,
                    groups,
                    self.slots + (self.staging_count if promote else 0),
                    self.slot_map if promote else None,
                )
                use_finalize = single_token and len(positions) == self.top_k
                if single_token:
                    pos, sizes = self._single_route_arguments(
                        positions, counts, current, inverse=use_finalize
                    )
                    rows = x.expand(len(positions), -1).contiguous()
                else:
                    pos = torch.tensor(positions, device=x.device, dtype=torch.long)
                    sizes = torch.tensor(counts, device=x.device, dtype=torch.int64)
                    rows = x.index_select(0, pos // ids.size(1))
                self.transfers.demand_wave(self, wave, current, staged)
                # Keep current-layer demand transfers ahead of speculation.
                if prefetch is not None:
                    fn, args = prefetch
                    if fn == self.transfers.predict_next:
                        fn(*args, after_event=self.transfers.last_demand_event)
                    else:
                        fn(*args)
                    prefetch = None
                gate_up = self._gmm(rows, self.tables[0], sizes, table_index=0)
                activated = activation.swiglu(gate_up)
                result = self._gmm(activated, self.tables[1], sizes, table_index=1)
                if use_finalize:
                    combined = npu_moe_finalize_routing(
                        result.float(), pos, topk.topk_weights.float()
                    ).to(x.dtype)
                else:
                    if values is None:
                        values = x.new_zeros((ids.numel(), x.size(1)))
                    values.index_copy_(0, pos, result)
                used = torch.npu.Event()
                used.record(current)
                if single_token:
                    self.route_user = (current, used)
                for slot in wave.slots:
                    self.last_use[self.slot_map[slot] if promote else slot] = used
            if self.staged is not None:
                self.transfers.add(useless_prefetches=1)
                self.staged = None
            if self.staged_pages:
                self.transfers.add(useless_prefetches=len(self.staged_pages))
                self.staged_pages.clear()
            if combined is None:
                if values is None:
                    values = x.new_zeros((ids.numel(), x.size(1)))
                ordered = values.view(x.size(0), ids.size(1), x.size(1))
                combined = (ordered.float() * topk.topk_weights.float().unsqueeze(-1)).sum(1)
        return StandardCombineInput(hidden_states=combined.to(x.dtype))

    def _single_route_arguments(self, positions, counts, current, *, inverse=False):
        if self.route_user is not None:
            stream, finished = self.route_user
            # The real routing IDs were read on this stream before writing the next row.
            if stream != current:
                finished.synchronize()
        n = len(positions)
        width = n + len(counts)
        if inverse:
            for row, original in enumerate(positions):
                self.route_view_i32[original] = row
            pos = self.route_device[:n].view(torch.int32)[:n]
        else:
            self.route_view[:n] = positions
            pos = self.route_device[:n]
        self.route_view[n:width] = counts
        self.route_device[:width].copy_(self.route_host[:width], non_blocking=True)
        return pos, self.route_device[n:width]

    def _gmm(self, rows, table, sizes, *, table_index=None):
        n = sizes.numel()
        if table_index is not None and self.tables_t is not None:
            if n == self.slots + self.staging_count:
                weight = self.tables_t[table_index]
            elif n == self.slots:
                weight = self.tables_t_resident[table_index]
            else:
                weight = table[:n].transpose(1, 2)
        else:
            weight = table[:n].transpose(1, 2)
        return torch.ops.npu.npu_grouped_matmul(
            x=[rows],
            weight=[weight],
            group_list=sizes,
            group_list_type=1,
            group_type=0,
            split_item=2,
            output_dtype=rows.dtype,
        )[0]


def make_for_layer(layer, base_method):
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

    moe = get_exec().moe
    requested = moe.paged_experts_num_resident
    parallel = get_parallel()
    if not isinstance(requested, int) or requested < 1:
        raise ValueError(
            "Pass an explicit positive --paged-experts-num-resident on Ascend"
        )
    if (
        type(base_method) is not UnquantizedFusedMoEMethod
        or any(
            getattr(parallel, k) != 1
            for k in ("tp_size", "ep_size", "pp_size", "dp_size")
        )
        or not get_moe_a2a_backend().is_none()
        or not cuda_graph_fully_disabled()
        or get_exec().offload.cpu_offload_gb
        or get_exec().features.enable_memory_saver
        or moe.enable_eplb
        or moe.ep_num_redundant_experts
        or moe.paged_experts_enable_disk
        or layer.num_fused_shared_experts
        or get_spec().speculative_algorithm
        or get_model().load_format not in ("auto", "safetensors", "dummy")
    ):
        raise ValueError(
            "Ascend paged experts require eager TP/EP/PP/DP=1, BF16 safetensors, "
            "standard dispatch and RAM-only experts without EPLB or speculative decoding"
        )
    return AscendPagedMethod(base_method, requested)


def install(model):
    layers = [m for m in model.modules() if isinstance(m, AscendPagedMethod)]
    if not layers:
        raise ValueError("No Ascend paged expert layers found")
    cap = envs.SGLANG_NPU_PAGED_EXPERTS_MB.get() * 2**20
    if cap and sum((m.slots + m.staging_count) * m.page_bytes for m in layers) > cap:
        raise ValueError("Total expert slots exceed the per-device HBM budget")
    prefetch = envs.SGLANG_NPU_PAGED_EXPERTS_PREFETCH.get()
    predictor = envs.SGLANG_NPU_PAGED_EXPERTS_PREDICTOR.get()
    if predictor not in ("inline", "gate", "history"):
        raise ValueError(f"Unknown paged expert predictor {predictor!r}")
    predict = next_gate_candidates if prefetch and predictor == "gate" else None
    transfers = Transfers(
        layers[0].tables[0].device,
        layers,
        predict,
        rotate_slots=not envs.SGLANG_NPU_PAGED_EXPERTS_PROMOTE_COPY.get(),
    )
    transfers.wait_sample = envs.SGLANG_NPU_PAGED_EXPERTS_WAIT_SAMPLE.get()
    if transfers.wait_sample < 1:
        raise ValueError("Paged-expert wait sampling period must be positive")
    prefetch_max = envs.SGLANG_NPU_PAGED_EXPERTS_PREFETCH_MAX.get()
    if prefetch_max < 1:
        raise ValueError("Paged-expert prefetch limit must be positive")
    prefetch_margin = envs.SGLANG_NPU_PAGED_EXPERTS_PREFETCH_MARGIN.get()
    if prefetch_margin < 0.0:
        raise ValueError("Paged-expert prefetch margin must be non-negative")
    transfers.prefetch_max = prefetch_max
    for method in layers:
        method.transfers = transfers
        method.predictor = predictor if prefetch else None
        method.prefetch_margin = prefetch_margin
    if prefetch:
        blocks = [
            m
            for m in model.modules()
            if isinstance(
                getattr(getattr(m, "experts", None), "quant_method", None),
                AscendPagedMethod,
            )
        ]
        pairs = 0
        for before, after in zip(blocks, blocks[1:]):
            gate = getattr(after, "gate", None)
            tk = getattr(getattr(after, "topk", None), "topk_config", None)
            target = after.experts.quant_method
            if (
                after.experts.layer_id == before.experts.layer_id + 1
                and tk is not None
                and tk.scoring_func == "softmax"
                and not tk.use_grouped_topk
                and tk.custom_routing_function is None
                and getattr(tk, "correction_bias", None) is None
                and getattr(gate, "weight", None) is not None
                and gate.weight.shape[0] == target.num_experts
            ):
                before.experts.quant_method.next_gate = (gate.weight, target)
                pairs += 1
        if not pairs:
            raise ValueError(
                "No consecutive paged layers with compatible softmax gates"
            )
    return transfers
