"""DWDP for Kimi-K3 dense weights (KDA, MLA, shared experts, latent projections; ``--kda-dwdp-size N``).

Each group rank keeps 1/N of every sharded layer's weights; before a layer runs, its full
weights are gathered into a rotating slot via copy-engine peer pulls on a shared
multi-stream CE pool in standalone mode, or via Expert DWDP's FIFO stream and SM fabric
gather kernel in attached Full DWDP mode (``--dwdp-size > 1``).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.communication.kda_dwdp.layout import (
    UnitLayout,
    shard_group_layout,
)
from sglang.srt.layers.communication.kda_dwdp.prefetch import SlotPrefetcher
from sglang.srt.layers.communication.kda_dwdp.store import ShardStore
from sglang.srt.layers.linear import MergedColumnParallelLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# The running layer's slot and the next sharded layer's, gathered while it runs.
NUM_SLOTS = 2
# Shared copy-engine stream pool size across all families (keeps both CEs busy for the
# full duration of KDA/MLA + shared/latent transfers without adding HBM contention).
DEFAULT_NUM_COPY_STREAMS = 2

_ONLINE_UPDATE_ERROR = (
    "Online weight updates are not supported with --kda-dwdp-size: the sharded "
    "dense weights live in per-rank shards that are loaded once at startup and "
    "gathered into reused slots. Restart without --kda-dwdp-size to allow online "
    "updates."
)


class DwdpWeights:
    """One sharded weight family (e.g. KDA, MLA, shared experts, or latent projections)."""

    def __init__(
        self,
        name: str,
        layers: Sequence[int],
        *,
        num_model_layers: int,
        group,
        group_rank: int,
        group_size: int,
        device: torch.device,
        streams: Sequence[torch.cuda.Stream],
        dummy_load: bool,
        release_after_attn: bool = False,
        optional: bool = False,
    ):
        self.name = name
        self.layers = list(layers)
        if not self.layers or self.layers != sorted(set(self.layers)):
            raise ValueError(f"DWDP {name}: layers must be non-empty and ascending")
        self._unit_index = {l: u for u, l in enumerate(self.layers)}
        self._group, self._group_rank, self._group_size = group, group_rank, group_size
        self._device, self._dummy_load = device, dummy_load
        self._streams = streams
        self._release_after_attn = release_after_attn
        self.optional = optional
        self._store: Optional[ShardStore] = None
        self._prefetch: Optional[SlotPrefetcher] = None
        self._running: Optional[int] = None

        # Precompute which model layer triggers each unit's prefetch:
        # trigger unit `nxt` on the immediately preceding model layer `layers[nxt] - 1`
        # so non-contiguous families (e.g. KDA and MLA) stagger onto each other's layers
        # instead of colliding on the same attention window.
        self._trigger_unit: Dict[int, int] = {}
        self._wrap_after_attn = False
        n_units = len(self.layers)
        for nxt in range(1, n_units):
            self._trigger_unit[self.layers[nxt] - 1] = nxt
        last_layer = self.layers[-1]
        if last_layer < num_model_layers - 1:
            self._trigger_unit[last_layer + 1] = 0
        elif release_after_attn:
            # Release at end of attention on the final layer, then immediately prime unit 0.
            self._wrap_after_attn = True
        elif (n_units - 1) % NUM_SLOTS != 0:
            self._trigger_unit[last_layer] = 0

    @property
    def is_bound(self) -> bool:
        return self._store is not None

    def can_bind_replicated(self, *projs) -> bool:
        for proj in projs:
            if proj is None or not isinstance(
                proj.quant_method, UnquantizedLinearMethod
            ):
                return False
            if proj.weight.shape[0] % self._group_size != 0:
                return False
        return True

    def can_bind_pair(self, in_proj, out_proj) -> bool:
        for proj in (in_proj, out_proj):
            if proj is None or not isinstance(
                proj.quant_method, UnquantizedLinearMethod
            ):
                return False
        in_blocks = (
            len(in_proj.output_sizes)
            if isinstance(in_proj, MergedColumnParallelLinear)
            else 1
        )
        if in_proj.weight.shape[0] % (in_blocks * self._group_size) != 0:
            return False
        if (
            out_proj.weight.shape[0] % self._group_size != 0
            and out_proj.weight.shape[1] % self._group_size != 0
        ):
            return False
        return True

    def bind_pair(self, layer_idx: int, *, owner, in_proj, out_proj) -> None:
        for proj in (in_proj, out_proj):
            if not isinstance(proj.quant_method, UnquantizedLinearMethod):
                raise ValueError(
                    f"--kda-dwdp-size shards unquantized weights only: layer "
                    f"{layer_idx} {self.name} uses {type(proj.quant_method).__name__}"
                )
        u = self._unit_index[layer_idx]
        in_w, out_w = in_proj.weight, out_proj.weight
        is_merged = isinstance(in_proj, MergedColumnParallelLinear)
        in_blocks = len(in_proj.output_sizes) if is_merged else 1
        # Row-shard out_proj when rows divide group_size so every gather op is 1D
        # contiguous (zero cuMemcpy2DAsync, and compatible with 1D SM TMA gather).
        out_row_blocks = 1 if out_w.shape[0] % self._group_size == 0 else 0
        layout = UnitLayout(
            [(tuple(in_w.shape), in_blocks), (tuple(out_w.shape), out_row_blocks)],
            self._group_size,
        )
        if self._store is None:
            self._store = ShardStore(
                unit_layers=self.layers,
                slot_numel=layout.slot_numel,
                num_slots=NUM_SLOTS,
                dtype=in_w.dtype,
                device=self._device,
                dummy_load=self._dummy_load,
            )
        store = self._store
        store.add_unit(u, layout)
        for i, w in enumerate((in_w, out_w)):
            if w.dtype != store.dtype:
                raise ValueError(f"DWDP {self.name}: mixed weight dtypes")
            w.data = store.param_view(u, i)
        owner._derived_weight_cache_error = _ONLINE_UPDATE_ERROR

        # Keep this rank's 1/N of its TP slice: the head-aligned (attention-)TP rows of
        # each in-proj block and columns of the out-proj.
        in_rank, _ = get_group_rank_size(in_proj.tp_group)
        out_rank, _ = get_group_rank_size(out_proj.tp_group)
        out_cols = out_proj.input_size_per_partition

        if is_merged:
            block_rows = in_proj.output_partition_sizes
            block_start = [sum(block_rows[:b]) for b in range(len(block_rows))]

            def load_in_proj(param, loaded_weight, loaded_shard_id):
                b = int(loaded_shard_id)
                rows = block_rows[b]
                store.load(
                    u,
                    0,
                    loaded_weight[in_rank * rows : (in_rank + 1) * rows],
                    row_offset=block_start[b],
                )
        else:
            rows = in_proj.output_size_per_partition

            def load_in_proj(param, loaded_weight, *args, **kwargs):
                store.load(
                    u,
                    0,
                    loaded_weight[in_rank * rows : (in_rank + 1) * rows],
                )

        def load_out_proj(param, loaded_weight, *args, **kwargs):
            store.load(
                u, 1, loaded_weight[:, out_rank * out_cols : (out_rank + 1) * out_cols]
            )

        in_w.weight_loader = load_in_proj
        out_w.weight_loader = load_out_proj

    def bind_replicated_pair(self, layer_idx: int, *, owner, proj_a, proj_b) -> None:
        """Bind two ReplicatedLinear weights as 1D row-sharded (zero 2D strided copies)."""
        for proj in (proj_a, proj_b):
            if not isinstance(proj.quant_method, UnquantizedLinearMethod):
                raise ValueError(
                    f"--kda-dwdp-size shards unquantized weights only: layer "
                    f"{layer_idx} {self.name} uses {type(proj.quant_method).__name__}"
                )
        u = self._unit_index[layer_idx]
        wa, wb = proj_a.weight, proj_b.weight
        layout = UnitLayout(
            [(tuple(wa.shape), 1), (tuple(wb.shape), 1)],
            self._group_size,
        )
        if self._store is None:
            self._store = ShardStore(
                unit_layers=self.layers,
                slot_numel=layout.slot_numel,
                num_slots=NUM_SLOTS,
                dtype=wa.dtype,
                device=self._device,
                dummy_load=self._dummy_load,
            )
        store = self._store
        store.add_unit(u, layout)
        for i, w in enumerate((wa, wb)):
            if w.dtype != store.dtype:
                raise ValueError(f"DWDP {self.name}: mixed weight dtypes")
            w.data = store.param_view(u, i)
        owner._derived_weight_cache_error = _ONLINE_UPDATE_ERROR

        def load_a(param, loaded_weight, *args, **kwargs):
            store.load(u, 0, loaded_weight)

        def load_b(param, loaded_weight, *args, **kwargs):
            store.load(u, 1, loaded_weight)

        wa.weight_loader = load_a
        wb.weight_loader = load_b

    def build(self) -> None:
        if self._store is None:
            raise RuntimeError(f"DWDP {self.name}: no layer was bound")
        self._store.map_shards(self._group, self._group_rank)
        self._prefetch = SlotPrefetcher(
            self._store.copy_unit,
            num_slots=NUM_SLOTS,
            device=self._device,
            streams=self._streams,
        )
        shard_b, slot_b = self._store.nbytes()
        es = self._store.slots.element_size()
        replicated_b = es * sum(
            spec.shape[0] * spec.shape[1]
            for layout in self._store.layouts
            for spec in layout.specs
        )
        logger.info(
            "KDA DWDP %s: group rank %d of %d, %d layers: shard %.2f GB + %d slots "
            "%.2f GB per rank instead of %.2f GB replicated",
            self.name,
            self._group_rank,
            self._group_size,
            len(self.layers),
            shard_b / 1e9,
            NUM_SLOTS,
            slot_b / 1e9,
            replicated_b / 1e9,
        )

    def attach_to_expert_dwdp(
        self,
        stream: torch.cuda.Stream,
        gather_mode=None,
        gather_ctas: int = 32,
    ) -> bool:
        """Share Expert DWDP's single FIFO copy stream (and SM TMA gather when 1D)."""
        self._streams = (stream,)
        if self._prefetch is not None:
            self._prefetch.set_streams(self._streams)
        if self._store is not None and gather_mode is not None:
            return self._store.enable_sm_gather(gather_mode, gather_ctas)
        return False

    def finish_load(self) -> None:
        self._store.finish_load()

    def needs_layer_hook(self, layer_idx: int) -> bool:
        return layer_idx in self._unit_index or layer_idx in self._trigger_unit

    def on_layer_start(self, layer_idx: int) -> None:
        # Release any MLP-phase family whose previous layer's kernels are all enqueued.
        if self._running is not None:
            self._prefetch.release(self._running)
            self._running = None
        k = self._unit_index.get(layer_idx)
        if k is not None:
            self._prefetch.wait(k)
            self._running = k
        nxt = self._trigger_unit.get(layer_idx)
        if nxt is not None and (
            self._running is None or nxt % NUM_SLOTS != self._running % NUM_SLOTS
        ):
            self._prefetch.issue(nxt)

    def on_attn_end(self, layer_idx: int) -> None:
        # Attention-phase families (KDA, MLA) finish reading weights right after attention;
        # releasing their slot early avoids holding it through MoE and eliminates the
        # odd-layer-count wrap-around stall on the final layer.
        if (
            self._release_after_attn
            and self._running is not None
            and self.layers[self._running] == layer_idx
        ):
            self._prefetch.release(self._running)
            self._running = None
            if self._wrap_after_attn and layer_idx == self.layers[-1]:
                self._prefetch.issue(0)

    def clear_issued(self) -> None:
        self._prefetch.clear_issued()

    def wait_issued(self) -> None:
        self._prefetch.wait_issued()


class KdaDwdp:
    """The DWDP weight families of one Kimi-K3 model, and its per-layer hooks."""

    def __init__(
        self,
        *,
        group_size: int,
        kda_layers: Sequence[int],
        shared_expert_layers: Sequence[int],
        num_model_layers: int,
        mla_layers: Sequence[int] = (),
        latent_layers: Sequence[int] = (),
        dummy_load: bool,
    ):
        par = get_parallel()
        tp_group = par.tp_group
        group_members, my_group, group_rank = shard_group_layout(
            list(tp_group.ranks), par.attn_tp_size, group_size, tp_group.rank_in_group
        )
        # Every rank creates every subgroup, in the same order (torch.distributed contract).
        groups = [dist.new_group(m, backend="gloo") for m in group_members]
        device = torch.device("cuda", torch.cuda.current_device())
        # Shared multi-stream CE pool across all families so both copy engines stay busy
        # through the entire per-layer gather without adding extra HBM contention.
        self._streams = [
            torch.cuda.Stream(device=device) for _ in range(DEFAULT_NUM_COPY_STREAMS)
        ]
        self._attached_expert_dwdp = False
        common = dict(
            num_model_layers=num_model_layers,
            group=groups[my_group],
            group_rank=group_rank,
            group_size=group_size,
            device=device,
            streams=self._streams,
            dummy_load=dummy_load,
        )
        self.shared = (
            DwdpWeights("shared experts", shared_expert_layers, **common)
            if shared_expert_layers
            else None
        )
        self.latent = (
            DwdpWeights("latent projections", latent_layers, optional=True, **common)
            if latent_layers
            else None
        )
        self.kda = DwdpWeights("KDA", kda_layers, release_after_attn=True, **common)
        self.mla = (
            DwdpWeights(
                "MLA", mla_layers, release_after_attn=True, optional=True, **common
            )
            if mla_layers
            else None
        )
        self._families: List[DwdpWeights] = [
            w for w in (self.shared, self.latent, self.kda, self.mla) if w is not None
        ]

    def build(self) -> None:
        active: List[DwdpWeights] = []
        for w in self._families:
            if w.optional and not w.is_bound:
                continue
            w.build()
            active.append(w)
        self._families = active
        if self.latent is not None and not self.latent.is_bound:
            self.latent = None
        if self.mla is not None and not self.mla.is_bound:
            self.mla = None

    def attach_to_expert_dwdp(
        self,
        stream: torch.cuda.Stream,
        gather_mode=None,
        gather_ctas: int = 32,
    ) -> None:
        """Route all dense DWDP families onto Expert DWDP's FIFO stream in deadline order."""
        self._streams = [stream]
        tma_families = []
        for w in self._families:
            if w.attach_to_expert_dwdp(stream, gather_mode, gather_ctas):
                tma_families.append(w.name)
        logger.info(
            "KDA DWDP attached to Expert DWDP FIFO copy stream (SM %s on %s, ctas=%d)",
            gather_mode.name if gather_mode is not None else "CE",
            tma_families if tma_families else "none (CE fallback)",
            gather_ctas,
        )

    def finish_load(self) -> None:
        for w in self._families:
            w.finish_load()

    def needs_layer_hook(self, layer_idx: int) -> bool:
        return any(w.needs_layer_hook(layer_idx) for w in self._families)

    def _maybe_attach_expert_dwdp(self) -> None:
        if self._attached_expert_dwdp:
            return
        self._attached_expert_dwdp = True
        if get_parallel().dwdp_size <= 1:
            return
        from sglang.srt.layers.moe.dwdp import get_global_dwdp_manager

        dwdp_mgr = get_global_dwdp_manager()
        if dwdp_mgr is not None and dwdp_mgr.copy_stream is not None:
            self.attach_to_expert_dwdp(
                dwdp_mgr.copy_stream,
                dwdp_mgr.gather_mode,
                dwdp_mgr.gather_ctas,
            )

    # Eager breaks, so a gather may stay in flight across captured prefill graph segments.
    @eager_on_graph
    def on_layer_start(self, layer_idx: int) -> None:
        if not self._attached_expert_dwdp:
            self._maybe_attach_expert_dwdp()
        for w in self._families:
            if w.needs_layer_hook(layer_idx):
                w.on_layer_start(layer_idx)

    # Releases attention-phase slots early, and drains in-flight gathers before MoE
    # when the layer runs NVLink EP all-to-all (skipped on dense MLP / non-a2a layers).
    @eager_on_graph
    def on_attn_end(self, layer_idx: int, *, drain_issued: bool = True) -> None:
        for w in self._families:
            w.on_attn_end(layer_idx)
        if drain_issued:
            for w in self._families:
                w.wait_issued()
        else:
            for w in self._families:
                w.clear_issued()
