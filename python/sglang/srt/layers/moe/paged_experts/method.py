"""The fused-MoE method that wires paged experts into a ``FusedMoE`` layer."""

from __future__ import annotations

import functools
import logging
from types import SimpleNamespace
from typing import Optional

import torch

from sglang.srt.configs.load_config import LoadFormat
from sglang.srt.layers.moe.paged_experts import expert_cache, precopy, telemetry
from sglang.srt.layers.moe.paged_experts.disk_tier import (
    TieredExpertStore,
    fill_file,
    host_rows,
    tier_cache,
)
from sglang.srt.layers.moe.paged_experts.executor import DeviceExecutor, EagerExecutor
from sglang.srt.layers.moe.paged_experts.expert_cache import ExpertCache, fill_store
from sglang.srt.layers.moe.paged_experts.formats import (
    ExpertFormat,
    expert_params,
    format_for,
    supported_formats,
)
from sglang.srt.layers.moe.paged_experts.prior import load_prior_experts
from sglang.srt.layers.moe.paged_experts.residency import (
    DeviceResidency,
    FrequencyProtectedLRUPolicy,
    LRUPolicy,
    use_frequency_protection,
)
from sglang.srt.layers.moe.paged_experts.runners import (
    contract_for,
    runner_config,
    runner_of,
)
from sglang.srt.layers.moe.paged_experts.store import ExpertLoads, accelerator_type
from sglang.srt.layers.moe.topk import TopKOutputChecker
from sglang.srt.layers.parameter import BasevLLMParameter
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
    cuda_graph_fully_disabled,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_lora,
    get_model,
    get_parallel,
    get_spec,
    process_model_config,
)
from sglang.srt.utils.log_utils import print_info_once

logger = logging.getLogger(__name__)


class PagedExpertsMoEMethod(FusedMoEMethodBase, torch.nn.Module):
    """Wraps a fused-MoE method so it runs over a K-slot GPU table paged from host memory.

    An ``nn.Module`` like the methods it wraps, so it can replace one as a layer's child."""

    def __init__(
        self,
        base_method,
        expert_format: ExpertFormat,
        num_experts: int,
        num_resident: int,
        graphs: bool = False,
        auto_size: bool = False,
    ):
        torch.nn.Module.__init__(self)
        self.base_method = base_method
        self.format = expert_format
        self.num_experts = num_experts
        self.num_resident = num_resident
        self.host_rows = (
            num_experts  # experts in pinned host rows: fewer on the disk tier
        )
        # --paged-experts-num-resident auto: built with K = top_k; the model runner sizes K once
        # the KV cache is allocated (sizing.ExpertSlotSizing).
        self.auto_size = auto_size
        self._slot_pool = None  # holds the K = top_k tables until sizing frees them
        self.checkpoint_params = ()  # found once the base method has created them
        self.contract = None  # follows from the runner the base method builds
        self.loads = None  # the checkpoint's loads, until the post-load step
        self.store = None  # built by the post-load step
        self.executor = None  # built once the store holds the paged layout
        # Some steps may run inside a CUDA graph: decide one-wave steps on the device, so
        # the graph can capture them.
        self.graphs = graphs
        self.device_executor = None
        self.routed_scaling_factor = 1.0

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra,
    ):
        # The GPU table has K rows. The loader below sends all E experts to the host store,
        # so the native expert-id remap never sees ids >= K.
        self._set_num_slots(layer, self.num_resident)
        # What a step's working memory follows from (``RunnerContract.prefill_bytes``).
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size_per_partition
        self.params_dtype = params_dtype
        self.native_loader = extra.get("weight_loader")
        self.base_method.create_weights(
            layer=layer,
            num_experts=self.num_resident,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra,
        )
        # The loader follows the base method's weight layout, as it would without paging.
        layer.weight_load_method = self.base_method
        layer._derived_weight_cache_error = (
            "Online weight updates are not supported with --enable-paged-experts: "
            "experts already on the GPU would keep the old weights."
        )
        for name in self.format.freed:
            setattr(layer, name, None)
        self.checkpoint_params = expert_params(layer, self.num_resident)
        for name in self.checkpoint_params:
            param = getattr(layer, name)
            if not param.data.is_contiguous():
                # The gather copies whole rows; XPU pads some weights' row stride (an L3
                # aliasing fix), which auto K's slot slab drops as well.
                param.data = param.data.contiguous()
            loader = self._make_host_loader(layer=layer, name=name)
            if isinstance(param, BasevLLMParameter):
                param._weight_loader = loader  # behind a read-only property
            else:
                param.weight_loader = loader

    def _make_host_loader(self, layer, name):
        def load_row(param, loaded_weight, weight_name, shard_id, dest) -> None:
            # Reuse the native per-expert loader (sharding, w1/w3 placement, scale layout)
            # on a one-row tensor, so host rows have exactly the native GPU layout. The row
            # carries the parameter's loader tags (e.g. ``quant_method``).
            row = torch.nn.Parameter(dest, requires_grad=False)
            row.__dict__.update(param.__dict__)
            layer._weight_loader_impl(
                param=row,
                loaded_weight=loaded_weight,
                weight_name=weight_name,
                shard_id=shard_id,
                expert_id=0,
            )

        def weight_loader(param, loaded_weight, weight_name, shard_id, *rest, **kwargs):
            loads = self.loads
            expert_id = kwargs.get("expert_id", rest[0] if rest else None)
            if expert_id is None:
                # A stacked checkpoint tensor (e.g. gpt-oss) holds every expert at once: the
                # call goes as made to the layer's native loader, on a table of every expert.
                stacked = torch.nn.Parameter(self._table(name), requires_grad=False)
                stacked.__dict__.update(param.__dict__)
                self.native_loader(
                    stacked, loaded_weight, weight_name, shard_id, *rest, **kwargs
                )
                return
            write = functools.partial(
                load_row, param, loaded_weight, weight_name, shard_id
            )
            if _can_defer(loaded_weight) and loads.defer(
                int(expert_id), name, write, loaded_weight
            ):
                return
            write(self._table(name)[expert_id : expert_id + 1])

        return weight_loader

    def _table(self, name):
        if self.tiered:
            _cannot_tier(
                "a load cannot wait as a view of the mapped checkpoint (a stacked tensor, a "
                "tensor torch allocated or a streamed buffer)"
            )
        return self.loads.table[name]

    def create_moe_runner(self, layer, moe_runner_config):
        self.moe_runner_config = moe_runner_config  # rebuilt with the final K
        # The base method picks the runner backend while building it, and the contract
        # follows from the backend: built with the shared config, and once more only if the
        # contract needs its own (e.g. a combining runner that rejects ``no_combine``).
        self.contract = None
        self._create_runner(layer)
        self.contract = contract_for(self.runner, self.base_method)
        self.contract.check_layer(layer, self.format)
        self.contract.validate(get_exec())
        if not self.auto_size:  # auto K rounds the K it sizes
            served = self.contract.round_slots(
                self.num_resident, self.num_experts, _router_top_k(layer)
            )
            if served != self.num_resident:
                raise RuntimeError(
                    f"Paged experts: this MoE runner serves K={served}, not "
                    f"K={self.num_resident}, of the layer's {self.num_experts} experts; "
                    f"pass --paged-experts-num-resident {served} or leave it to auto"
                )
        if (
            self.contract.runner_config(moe_runner_config, self.num_resident)
            is not None
        ):
            self._create_runner(layer)
        self.routed_scaling_factor = moe_runner_config.routed_scaling_factor or 1.0
        # Loads wait as views of the mapped checkpoint: the post-load step replays them K
        # experts at a time.
        self.loads = ExpertLoads(
            layer,
            self.checkpoint_params,
            self.num_experts,
            self.num_resident,
            wait=_loads_mapped_files(),
        )
        self.host_rows = _host_rows(
            self.loads.rows_like,
            self.num_experts,
            self.num_resident,
            getattr(layer, "layer_id", None),
        )
        if self.tiered and accelerator_type() != "cuda":
            raise RuntimeError(
                "Paged experts: the disk tier registers its host rows with CUDA, not "
                f"available on {accelerator_type()}; raise --paged-experts-host-memory-gb "
                "so that every expert fits in host memory"
            )
        if self.tiered and not self.loads.waiting:
            _cannot_tier("the checkpoint is not loaded as mapped safetensors files")

    @property
    def tiered(self) -> bool:
        """Whether the layer is on the disk tier."""
        return self.host_rows < self.num_experts

    @property
    def max_resident(self) -> int:
        """At most this many slots: every expert untiered, ``disk_tier.max_slots`` on the
        disk tier."""
        if self.tiered:
            from sglang.srt.layers.moe.paged_experts import disk_tier

            return disk_tier.max_slots(self.host_rows)
        return self.host_rows

    def _expert_cache(self, layer) -> Optional[ExpertCache]:
        """The layer's expert cache entry, once its checkpoint files are loaded: for a layer
        of more than K experts, with --paged-experts-enable-disk."""
        if self.num_experts <= self.num_resident:
            return None
        rows = self.loads.rows_like
        if not get_exec().moe.paged_experts_enable_disk:
            expert_cache.hint_disk(layer, rows, self.num_experts, self.contract.repacks)
            return None
        return ExpertCache.for_layer(
            layer,
            self.format,
            self.runner,
            self.base_method,
            rows,
            self.num_experts,
            self.contract.repacks,
        )

    def process_weights_after_loading(self, layer):
        step = self.contract.make_post_load(
            layer, self.base_method, self.loads, self.format.unpaged
        )
        cache = self._expert_cache(layer)
        if self.tiered:
            # Every expert in the cache file, R of them in host rows.
            cache = tier_cache(
                cache, self.loads.rows_like, self.num_experts, self.host_rows
            )
            views = fill_file(step, cache, _router_top_k(layer))
            step.finish(SimpleNamespace(host=views))
            self.store = TieredExpertStore(
                step.rows_like, self.num_experts, self.host_rows, cache
            )
        else:
            width = _router_top_k(layer)
            self.store = fill_store(step, cache, width)
            step.finish(self.store)
            self.contract.prepare_store(layer, self.store)
        self.loads.drop()  # the checkpoint views the loads held
        self.loads = None
        if not self.auto_size:
            self._build(layer)
            return
        # Sizing frees the K = top_k tables. In a pool of their own, that gives their memory
        # back; between the weights, it would leave holes the slots cannot use. The executors
        # are built once, for the final K (``materialize``).
        device = getattr(layer, next(iter(self.store.host))).device
        slab, self._slot_pool = pooled_empty(
            _slot_table_bytes(self, self.num_resident), device
        )
        self._place(layer, self.num_resident, slab, 0)

    def release_slots(self, layer) -> None:
        """Free the slot tables; the host store holds every expert."""
        for name in self.store.host:
            param = getattr(layer, name)
            param.data = param.data.new_empty((0, *param.shape[1:]))
        self._slot_pool = None

    def materialize(self, layer, num_resident: int, slab, offset: int) -> int:
        """Lay the slot tables for ``num_resident`` experts out in ``slab`` from ``offset``
        and rebuild what depends on K; return the offset after them."""
        offset = self._place(layer, num_resident, slab, offset)
        self.num_resident = num_resident
        self._set_num_slots(layer, num_resident)
        self.contract.resize(layer, num_resident)
        self._create_runner(layer)
        self._build(layer)
        return offset

    def _set_num_slots(self, layer, num_slots: int) -> None:
        layer.num_local_experts = num_slots
        layer._num_local_routed = layer._num_global_routed = num_slots

    def _create_runner(self, layer) -> None:
        """The base runner for the current K, configured by the contract once it is known."""
        config = None
        if self.contract is not None:
            config = self.contract.runner_config(
                self.moe_runner_config, self.num_resident
            )
        if config is None:
            config = runner_config(self.moe_runner_config, self.num_resident)
        self.base_method.create_moe_runner(layer=layer, moe_runner_config=config)
        self.runner = runner_of(self.base_method, layer)

    def _initial_experts(self, layer, num_resident: int):
        return load_prior_experts(
            getattr(layer, "layer_id", None), self.num_experts, num_resident
        )

    def _seed_gpu_slots(self, layer, experts) -> None:
        """Copy ``experts`` from host store into GPU slots 0..K-1 (used for prior seeding)."""
        if self.tiered:
            return
        idx = torch.tensor(list(experts), dtype=torch.long)
        for name, host in self.store.host.items():
            if not host.numel():
                continue
            param = getattr(layer, name)
            param.data.copy_(host.index_select(0, idx), non_blocking=False)

    def _place(self, layer, num_resident: int, slab, offset: int) -> int:
        """Point the slot tables at ``slab`` from ``offset`` and fill them with the initial
        experts (prior-seeded when configured, else ``0..K-1``) from the host store."""
        initial = self._initial_experts(layer, num_resident)
        idx = torch.tensor(initial, dtype=torch.long) if initial is not None else None
        for name, host in self.store.host.items():
            param = getattr(layer, name)
            nbytes = num_resident * _row_bytes(host)
            table = slab[offset : offset + nbytes].view(host.dtype)
            param.data = table.as_strided(
                (num_resident, *host.shape[1:]), host.stride()
            )
            if not self.tiered:
                if idx is not None and host.numel():
                    param.data.copy_(host.index_select(0, idx))
                else:
                    param.data.copy_(host[:num_resident])
            offset += -(-nbytes // _ALIGN) * _ALIGN
        if self.tiered:  # the host rows hold other experts: read 0..K-1 from the file
            self.store.fill_slots(layer, num_resident)
        return offset

    def _build(self, layer):
        """The executors and the device residency, for the final K."""
        initial = self._initial_experts(layer, self.num_resident)
        prior_seeded = initial is not None and not self.tiered
        if prior_seeded and not self.auto_size:
            self._seed_gpu_slots(layer, initial)
        use_freq = use_frequency_protection()
        if use_freq:
            self.policy = FrequencyProtectedLRUPolicy(
                self.num_resident,
                initial_experts=initial if prior_seeded else None,
                prior_seeded=prior_seeded,
            )
        else:
            self.policy = LRUPolicy(
                self.num_resident,
                initial_experts=initial if prior_seeded else None,
            )
        residency = DeviceResidency(
            num_experts=self.num_experts,
            num_slots=self.num_resident,
            device=getattr(layer, next(iter(self.store.host))).device,
            initial_experts=initial if prior_seeded else None,
            use_freq=use_freq,
            prior_seeded=prior_seeded,
        )
        try:
            self._fuse_host_copy(layer=layer, residency=residency)
            fused_host_copy = True
        except _FusedHostCopyUnsupported as unsupported:
            fused_host_copy = False
            print_info_once(
                f"Paged experts: fused host copy is not supported for {unsupported}, "
                "falling back to the separate copy kernel"
            )
        # Steps are decided on the device with CUDA graphs, and without CUDA graphs only when
        # the MoE kernels copy the missing experts themselves.
        if not (self.graphs or fused_host_copy):
            residency = None
        self.store.bind(layer, device_planned=residency is not None)
        if residency is not None:
            self.device_executor = DeviceExecutor(
                base_method=self.format.runner_method(self.base_method),
                store=self.store,
                residency=residency,
                contract=self.contract,
                routed_scaling_factor=self.routed_scaling_factor,
            )
            self.device_executor.fused_host_copy = fused_host_copy
        self.executor = EagerExecutor(
            base_method=self.format.runner_method(self.base_method),
            store=self.store,
            policy=self.policy,
            contract=self.contract,
            num_experts=self.num_experts,
            routed_scaling_factor=self.routed_scaling_factor,
            device_residency=residency,
            layer_id=getattr(layer, "layer_id", None),
        )
        self.executor.fused_host_copy = fused_host_copy
        telemetry.register_layer(self)

    def _fuse_host_copy(self, layer, residency) -> None:
        """Put the extra arguments of the layer's MoE kernel launches on its runner config, so that
        the kernels page experts in themselves in this layer's device-planned steps."""
        from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
            MOE_ALIGN_MAX_BUCKETS,
        )
        from sglang.srt.layers.moe.paged_experts.runners import MARLIN, TRITON
        from sglang.srt.utils import is_cuda

        # The decide kernel and the MoE align kernel for more than 1024 ids are CUDA only.
        if not is_cuda():
            raise _FusedHostCopyUnsupported("devices other than CUDA")
        if self.tiered:
            raise _FusedHostCopyUnsupported(
                "the disk tier (--paged-experts-enable-disk)"
            )
        if self.contract not in (TRITON, MARLIN):
            raise _FusedHostCopyUnsupported("MoE runners other than triton and Marlin")
        # The MoE align kernel needs a bucket per slot id, per host id (K + expert) and a sentinel.
        if self.num_resident + self.num_experts + 1 > MOE_ALIGN_MAX_BUCKETS:
            raise _FusedHostCopyUnsupported(
                f"{self.num_experts} experts with {self.num_resident} slots (the MoE align "
                f"kernel sorts at most {MOE_ALIGN_MAX_BUCKETS} ids)"
            )
        if get_exec().graph.enable_torch_compile:
            raise _FusedHostCopyUnsupported("--enable-torch-compile")
        if self.contract is TRITON:
            w13, w2 = self._fuse_host_copy_triton(layer=layer, residency=residency)
        else:
            w13, w2 = self._fuse_host_copy_marlin(layer=layer, residency=residency)
        # Information of host expert locations and expert slots is stored as a Python attribute,
        # which may be incompatible with torch.compile.
        paged_expert_info = torch.empty(0, device=residency.expert_slot.device)
        paged_expert_info.info = (w13, w2)
        self.runner.config.paged_expert_info = paged_expert_info
        runner = "triton" if self.contract is TRITON else "Marlin"
        print_info_once(
            f"Paged experts: fused host copy on the {runner} MoE runner - decode steps copy "
            "their missing experts inside the MoE kernels"
        )

    def _fuse_host_copy_triton(self, layer, residency) -> tuple:
        """For w13 and for w2, the launch arguments of ``invoke_fused_moe_kernel``."""
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            tuned_moe_configs_use_tma,
        )

        weights = ("w13_weight", "w2_weight")
        supported = (torch.bfloat16, torch.float16)
        biases = _expert_biases(self.store.host)
        for name, host in self.store.host.items():
            gpu = getattr(layer, name).data
            if host[0].numel() == 0 or name in biases:
                continue
            if name not in weights or gpu.dim() != 3 or gpu.dtype not in supported:
                raise _FusedHostCopyUnsupported(
                    f"{name} ({gpu.dtype}, {gpu.dim()} dimensions) on the triton MoE runner"
                )
        _reject_expert_biases(biases)
        # The MoE kernel reads a host expert through pointers,
        # which are not supported when using TMA.
        if tuned_moe_configs_use_tma(layer.w2_weight.data):
            raise _FusedHostCopyUnsupported("tuned triton MoE configs that use TMA")
        return tuple(
            dict(
                host_table=self.store.host[name],
                expert_slot=residency.expert_slot,
                missing_expert_count=residency.count,
            )
            for name in weights
        )

    def _fuse_host_copy_marlin(self, layer, residency) -> tuple:
        """For w13 and for w2, the launch arguments of ``moe_wna16_marlin_gemm``."""
        from sglang.kernels.ops.moe.paged_experts import (
            paged_experts_host_device_pointer,
        )

        host = self.store.host
        weights = ("w13_weight", "w2_weight")
        tables = {w: (f"{w}_scale", f"{w}_scale_2") for w in weights}
        known = {n for w, (s, g) in tables.items() for n in (w, s, g)}
        # The dtype of the block scales tells the two supported formats apart.
        scale_dtypes = {torch.float8_e4m3fn: "NVFP4", torch.float8_e8m0fnu: "MXFP4"}
        biases = _expert_biases(host)
        if (
            not set(host) - set(biases) <= known
            or not all(w in host and tables[w][0] in host for w in weights)
            or host[tables[weights[0]][0]].dtype not in scale_dtypes
        ):
            supported = " and ".join(
                f"{fmt} experts (scales of {dtype})"
                for dtype, fmt in scale_dtypes.items()
            )
            paged = ", ".join(f"{name} ({host[name].dtype})" for name in sorted(host))
            raise _FusedHostCopyUnsupported(
                f"experts other than {supported} on the Marlin MoE runner (this layer pages "
                f"{paged})"
            )
        _reject_expert_biases(biases)

        def address(name: str, gpu: torch.Tensor) -> int:
            # The kernel reaches a host table as an offset from the slot table, in 16-byte units.
            pointer = paged_experts_host_device_pointer(host[name])
            if (pointer - gpu.data_ptr()) % 16 or not gpu.is_contiguous():
                raise _FusedHostCopyUnsupported(
                    f"{name}, whose host and slot tables are not contiguous and a multiple of "
                    "16 bytes apart"
                )
            return pointer

        return tuple(
            dict(
                host_weight_address=address(
                    name=weight, gpu=getattr(layer, weight).data
                ),
                host_scales_address=address(
                    name=scales, gpu=getattr(layer, scales).data
                ),
                host_global_scale_address=(
                    paged_experts_host_device_pointer(host[global_scale])
                    if global_scale in host
                    else 0
                ),
                expert_slot=residency.expert_slot,
                missing_expert_count=residency.count,
            )
            for weight, (scales, global_scale) in tables.items()
        )

    def apply(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        # Decided from shapes alone, so a captured graph always takes the same path.
        topk_output = dispatch_output.topk_output
        if (
            self.device_executor is not None
            and self.device_executor.precopy_next is not None
        ):
            precopy.maybe_log()  # the pre-copy counters, from eager steps
        if (
            self.device_executor is not None
            and topk_output.topk_ids.numel() <= self.num_resident
            # A breakable graph cannot replay for a disk read: those steps run as a break.
            and not (self.tiered and is_in_breakable_cuda_graph())
        ):
            return self.device_executor.run(
                layer=layer, dispatch_output=dispatch_output
            )
        if is_in_breakable_cuda_graph():
            # The host-planned waves run as an eager break between graph segments.
            assert (
                TopKOutputChecker.format_is_standard(topk_output)
                and dispatch_output.hidden_states_scale is None
                and dispatch_output.hidden_states_pre_quant is None
            ), (
                "Paged experts: breakable CUDA graphs need standard, unquantized MoE inputs"
            )
            out = torch.empty_like(dispatch_output.hidden_states)
            self._run_eager_into(
                layer,
                dispatch_output.hidden_states,
                topk_output.topk_weights,
                topk_output.topk_ids,
                topk_output.router_logits,
                out,
            )
            return StandardCombineInput(hidden_states=out)
        return self.executor.run(layer=layer, dispatch_output=dispatch_output)

    def _run_eager_into_impl(
        self, layer, hidden_states, topk_weights, topk_ids, router_logits, out
    ) -> None:
        # Flat tensors in, output buffer filled in place: a break replays with the tensors it
        # was captured with, rebuilt into the dispatch output here.
        from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        dispatch_output = StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                router_logits=router_logits,
            ),
        )
        out.copy_(
            self.executor.run(
                layer=layer, dispatch_output=dispatch_output
            ).hidden_states
        )

    _run_eager_into = eager_on_graph(True)(_run_eager_into_impl)


def _expert_biases(host) -> list:
    """The names of the per-expert bias tensors among the paged tensors ``host``."""
    return sorted(n for n, t in host.items() if n.endswith("_bias") and t[0].numel())


class _FusedHostCopyUnsupported(Exception):
    """Why a layer's MoE kernels cannot read its missing experts from host memory."""


def _reject_expert_biases(biases) -> None:
    if biases:
        raise _FusedHostCopyUnsupported(f"expert biases ({', '.join(biases)})")


# The slot tables of all layers share one allocation under auto; each starts at this alignment.
_ALIGN = 256


def _row_bytes(host: torch.Tensor) -> int:
    """One expert's row of a host-store tensor."""
    return host[0].numel() * host.element_size()


def _slot_table_bytes(method, num_resident: int) -> int:
    """A layer's slot tables for ``num_resident`` experts, each padded to ``_ALIGN``."""
    return sum(
        -(-num_resident * _row_bytes(h) // _ALIGN) * _ALIGN
        for h in method.store.host.values()
    )


def pooled_empty(nbytes: int, device: torch.device):
    """``(uint8 tensor, pool)``: on a device whose module provides ``MemPool`` (CUDA, XPU, NPU),
    the tensor lives in a memory pool of its own, whose segments go back to the driver once
    both are dropped (``None`` pool elsewhere)."""
    if device.type != "cpu":
        dev_mod = torch.get_device_module(device)
        if hasattr(dev_mod, "MemPool") and hasattr(dev_mod, "use_mem_pool"):
            pool = dev_mod.MemPool()
            with dev_mod.use_mem_pool(pool):
                return torch.empty(nbytes, dtype=torch.uint8, device=device), pool
    return torch.empty(nbytes, dtype=torch.uint8, device=device), None


def make_for_layer(layer, base_method) -> PagedExpertsMoEMethod:
    expert_format = format_for(layer, base_method)
    check_paged_experts_compat(layer=layer, expert_format=expert_format)
    num_experts = layer.num_local_experts
    requested = _requested_num_resident()  # None: auto
    num_resident = min(
        requested if requested is not None else _router_top_k(layer), num_experts
    )
    if requested is not None and check_cuda_graph_backend(Phase.DECODE, Backend.FULL):
        # NEXTN target verify and draft extend capture a full chain per request.
        # The decision to use the device executor is based on routed entries,
        # even when multiple entries would ultimately select the same expert.
        spec = get_spec()
        width = spec.speculative_num_draft_tokens if spec.speculative_algorithm else 1
        entries = _router_top_k(layer) * width
        if num_resident < entries:
            raise RuntimeError(
                f"Paged experts: a full decode graph needs at least {entries} expert "
                f"slots for one request, but this layer has {num_resident}. Reduce "
                "the draft width or disable decode CUDA graphs."
            )
        _cap_decode_capture_batch_sizes(num_resident // entries)
    return PagedExpertsMoEMethod(
        base_method=base_method,
        expert_format=expert_format,
        num_experts=num_experts,
        num_resident=num_resident,
        graphs=not cuda_graph_fully_disabled(),
        auto_size=requested is None,
    )


def _requested_num_resident() -> Optional[int]:
    """--paged-experts-num-resident: a count, or None for auto (also the string 'auto', which
    a Python caller may pass: the CLI parser does not run on it)."""
    requested = get_exec().moe.paged_experts_num_resident
    return None if requested == "auto" else requested


def _cap_decode_capture_batch_sizes(max_bs: int) -> None:
    """With full decode graphs, which cannot break out for host-planned waves, capture only
    batch sizes whose routed entries fit the K slots (``max_bs``, at least 1), the steps the
    device executor serves; larger batches run without a graph. The cap itself is captured,
    so batches up to it pad to a graph. It only ever lowers the sizes: the smallest cap of
    any layer wins."""
    if not check_cuda_graph_backend(Phase.DECODE, Backend.FULL):
        return
    decode = get_exec().graph.cuda_graph_config.decode
    if not decode.bs:
        return
    cap = min(max(1, max_bs), max(decode.bs))
    capture_bs = sorted({bs for bs in decode.bs if bs <= cap} | {cap})
    if capture_bs != list(decode.bs):
        logger.info(
            "Paged experts: decode CUDA graphs captured at batch sizes %s (bounded by resident slots)",
            capture_bs,
        )
    decode.bs = capture_bs
    decode.max_bs = cap


def check_paged_experts_compat(layer, expert_format) -> None:
    """Raise if the server or layer configuration is outside what paged experts supports;
    ``expert_format`` is None when no format handles the layer's quantization method."""

    from sglang.srt.configs.model_config import is_qwen4_exp

    problems = []
    num_resident = _requested_num_resident()
    parallel = get_parallel()
    for name in ("tp_size", "ep_size", "pp_size", "dp_size"):
        if getattr(parallel, name) > 1:
            problems.append(f"--{name.replace('_', '-')} must be 1 (single GPU only)")
    if get_exec().moe.enable_eplb:
        problems.append("--enable-eplb is not supported")
    spec = get_spec()
    if spec.speculative_algorithm:
        # NEXTN is normalized to EAGLE before either model is constructed.
        if not (
            is_qwen4_exp(process_model_config().hf_config)
            and spec.speculative_algorithm == "EAGLE"
            and spec.speculative_eagle_topk == 1
            and not spec.speculative_adaptive
            and not spec.enable_multi_layer_eagle
            and (spec.speculative_num_draft_tokens or 0) > 0
            and num_resident is not None
        ):
            problems.append(
                "speculative decoding requires built-in Qwen4 NEXTN with top-k 1, "
                "one draft layer, a fixed draft width and an explicit resident expert count"
            )
        model = get_model()
        # An explicit draft path can resolve to "main" while the target keeps None.
        draft_revision = spec.speculative_draft_model_revision or "main"
        if spec.speculative_draft_model_path != model.model_path or draft_revision != (
            model.revision or "main"
        ):
            problems.append(
                "speculative decoding requires the same checkpoint path and revision "
                "for the target and draft"
            )
    # Host-planned waves run as eager breaks in a breakable prefill graph; a full graph only
    # captures steps that fit one wave, which decode can be limited to and prefill cannot.
    if not (
        check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE)
        or check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)
    ):
        problems.append(
            "prefill CUDA graphs must use the breakable backend or be disabled"
        )
    if not (
        check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
        or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
    ):
        problems.append("decode CUDA graphs must use the full backend or be disabled")
    load_format = _load_format()
    if load_format not in _LOAD_FORMATS:
        problems.append(
            f"--load-format {load_format} is not supported: {_refusal(load_format)}"
        )
    top_k = _router_top_k(layer)
    if num_resident is not None and num_resident < top_k:
        problems.append(
            f"--paged-experts-num-resident must be at least the router's top-k ({top_k})"
        )
    if num_resident is None:
        # These bind the slot tables before auto sizes them, or allocate them elsewhere.
        for flag, enabled in (
            ("--enable-memory-saver", get_exec().features.enable_memory_saver),
            ("--enable-lora", get_lora().enable_lora),
            ("--enable-megakernel", get_exec().kernel.enable_megakernel),
        ):
            if enabled:
                problems.append(
                    f"{flag} needs an explicit --paged-experts-num-resident, not auto"
                )
    if expert_format is None:
        problems.append(
            f"{type(layer.quant_method).__name__} experts are not supported; supported are "
            + ", ".join(fmt.label for fmt in supported_formats())
        )
    if get_exec().moe.enable_fused_moe_sum_all_reduce:
        problems.append(
            "--enable-fused-moe-sum-all-reduce is not supported: paged experts sums the "
            "top-k outputs itself"
        )
    if layer.num_fused_shared_experts:
        problems.append(
            "fused shared experts are not supported (--disable-shared-experts-fusion)"
        )
    if problems:
        raise RuntimeError("Paged experts: " + "; ".join(problems))


def _router_top_k(layer) -> int:
    # Models that route through a separate TopK module (e.g. OLMoE) leave FusedMoE's unset.
    if layer.top_k is not None:
        return layer.top_k
    return process_model_config().hf_text_config.num_experts_per_tok


# Load formats whose loader fills the weights once, through model.load_weights (the host
# loader below), and then runs the post-load step: DefaultModelLoader's formats and the RunAI
# streamer's. The others bypass load_weights (dummy, sharded_state, presharded,
# remote_instance, ipc_cache; layered on the meta device; remote restores a key-value store's
# tensors), skip the post-load step (bitsandbytes), write the weights again (flash_rl), or are
# not known to fill them this way (jax, rdma, local_cached, private, expert_pack). GGUF's
# loader would, but its experts are GGUF-quantized, which no expert format pages.
_LOAD_FORMATS = tuple(
    f.value
    for f in (
        LoadFormat.AUTO,
        LoadFormat.SAFETENSORS,
        LoadFormat.PT,
        LoadFormat.NPCACHE,
        LoadFormat.MISTRAL,
        LoadFormat.FASTSAFETENSORS,
        LoadFormat.INSTANTTENSOR,
        LoadFormat.RUNAI_STREAMER,
    )
)
# Of those, the ones whose expert tensors are views of the mapped safetensors files (with
# mmap): their loads can wait without holding memory. Other loaders' tensors may be copies,
# GPU tensors or buffers reused for the next tensor (the RunAI streamer's).
_MAPPED_LOAD_FORMATS = tuple(
    f.value for f in (LoadFormat.AUTO, LoadFormat.SAFETENSORS, LoadFormat.MISTRAL)
)


def _refusal(load_format: str) -> str:
    """Why Paged Experts refuses ``load_format``."""
    if load_format == LoadFormat.DUMMY.value:
        return "Paged Experts needs the real weights"
    if load_format == LoadFormat.GGUF.value:
        return "Paged Experts does not support GGUF-quantized experts"
    return (
        "it loads the weights without Paged Experts' loader and post-load step "
        f"(supported: {', '.join(_LOAD_FORMATS)})"
    )


def _load_format() -> str:
    load_format = get_model().load_format
    return getattr(load_format, "value", load_format)


def _host_rows(rows_like, num_experts: int, num_resident: int, layer_id) -> int:
    """Experts the layer keeps in pinned host rows. Without --paged-experts-enable-disk and
    --paged-experts-host-memory-gb every expert, as without the disk tier: no budget is
    measured."""
    moe = get_exec().moe
    if not (
        moe.paged_experts_enable_disk or moe.paged_experts_host_memory_gb is not None
    ):
        return num_experts
    # NEXTN keeps a host backing copy even when every expert fits in GPU slots.
    if num_experts <= num_resident and not get_spec().speculative_algorithm:
        return num_experts
    return host_rows(
        rows_like,
        num_experts,
        num_resident,
        enabled=moe.paged_experts_enable_disk,
        layer_id=layer_id,
    )


def _cannot_tier(why: str):
    raise RuntimeError(
        "Paged experts: the disk tier builds each layer's file from a safetensors checkpoint "
        f"with a tensor per expert, read through mmap, but {why}; use --load-format auto, "
        "safetensors or mistral without --weight-loader-disable-mmap (a checkpoint that stacks "
        "all experts in one tensor, e.g. gpt-oss, cannot use the tier), or raise "
        "--paged-experts-host-memory-gb so that every expert fits"
    )


def _loads_mapped_files() -> bool:
    """Whether the checkpoint loads as views of mapped safetensors files, which a waiting
    load can keep without holding memory."""
    return (
        _load_format() in _MAPPED_LOAD_FORMATS
        and not get_model().weight_loader_disable_mmap
    )


def _can_defer(tensor) -> bool:
    """A view of a mapped file, as the safetensors loaders give: on the CPU, on a storage
    torch did not allocate (a copy, e.g. of a ``.bin`` checkpoint's tensor, would hold its
    memory while it waits)."""
    return tensor.device.type == "cpu" and not tensor.untyped_storage().resizable()
