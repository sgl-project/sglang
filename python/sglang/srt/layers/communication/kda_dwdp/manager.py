"""DWDP for Kimi-K3 dense projections (``--kda-dwdp-size N``).

Each group rank keeps 1/N of every sharded layer's weights; a layer's full weights are
gathered into a rotating slot by copy-engine peer pulls before it runs.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.communication.kda_dwdp.layout import (
    UnitLayout,
    shard_group_layout,
)
from sglang.srt.layers.communication.kda_dwdp.prefetch import SlotPrefetcher
from sglang.srt.layers.communication.kda_dwdp.store import ShardStore
from sglang.srt.layers.linear import LinearBase, MergedColumnParallelLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# The running layer's slot and the next sharded layer's, gathered while it runs.
NUM_SLOTS = 2

_ONLINE_UPDATE_ERROR = (
    "Online weight updates are not supported with --kda-dwdp-size: the sharded "
    "dense projections live in per-rank shards that are loaded once at "
    "startup and gathered into reused slots. Restart without --kda-dwdp-size to "
    "allow online updates."
)


class DwdpWeights:
    """One DWDP weight family: per layer, a set of dense projections gathered into rotating slots."""

    def __init__(
        self,
        name: str,
        layers: Sequence[int],
        *,
        group,
        group_rank: int,
        group_size: int,
        device: torch.device,
        dummy_load: bool,
        release_after_attn: bool = False,
    ):
        self.name = name
        self.layers = list(layers)
        if not self.layers or self.layers != sorted(set(self.layers)):
            raise ValueError(f"DWDP {name}: layers must be non-empty and ascending")
        self._unit_index = {l: u for u, l in enumerate(self.layers)}
        self._group, self._group_rank, self._group_size = group, group_rank, group_size
        self._device, self._dummy_load = device, dummy_load
        self._release_after_attn = release_after_attn
        self._store: Optional[ShardStore] = None
        self._prefetch: Optional[SlotPrefetcher] = None
        self._running: Optional[int] = None

    @property
    def is_bound(self) -> bool:
        return self._store is not None

    def _check_unquantized(self, layer_idx: int, proj) -> None:
        if isinstance(proj, LinearBase) and not isinstance(
            proj.quant_method, UnquantizedLinearMethod
        ):
            raise ValueError(
                f"--kda-dwdp-size shards unquantized weights only: layer "
                f"{layer_idx} {self.name} uses {type(proj.quant_method).__name__}"
            )

    def can_bind_proj(
        self,
        proj,
        *,
        kind: str,
        dtype: Optional[torch.dtype] = None,
    ) -> bool:
        """Whether ``proj`` (``'col'``, ``'row'``, or ``'replicated'``) can be sharded."""
        if kind not in ("col", "row", "replicated"):
            raise ValueError(f"Unknown DWDP projection kind: {kind!r}")
        if proj is None:
            return False
        if isinstance(proj, LinearBase) and not isinstance(
            proj.quant_method, UnquantizedLinearMethod
        ):
            return False
        w = proj.weight
        if not isinstance(w, torch.Tensor) or w.ndim != 2:
            return False
        if dtype is not None and w.dtype != dtype:
            return False
        if kind == "col":
            if isinstance(proj, MergedColumnParallelLinear):
                if not proj.output_sizes or len(set(proj.output_sizes)) != 1:
                    return False
                blocks = len(proj.output_sizes)
            else:
                blocks = 1
            return w.shape[0] % (blocks * self._group_size) == 0
        if kind == "row":
            return (
                w.shape[0] % self._group_size == 0 or w.shape[1] % self._group_size == 0
            )
        return w.shape[0] % self._group_size == 0

    def bind_pair(self, layer_idx: int, *, owner, in_proj, out_proj) -> None:
        self.bind_projs(
            layer_idx,
            owner=owner,
            col_projs=(in_proj,),
            row_projs=(out_proj,),
        )

    def bind_projs(
        self,
        layer_idx: int,
        *,
        owner,
        col_projs: Sequence = (),
        row_projs: Sequence = (),
        replicated_projs: Sequence = (),
    ) -> None:
        """Bind any mix of column-parallel, row-parallel, and replicated weights into one unit."""
        entries: List[Tuple[str, object, int]] = []
        for kind, projs in (
            ("col", col_projs),
            ("row", row_projs),
            ("replicated", replicated_projs),
        ):
            for proj in projs:
                self._check_unquantized(layer_idx, proj)
                if kind == "col":
                    if isinstance(proj, MergedColumnParallelLinear):
                        if not proj.output_sizes or len(set(proj.output_sizes)) != 1:
                            raise ValueError(
                                f"DWDP {self.name}: layer {layer_idx} merged projection "
                                f"has unequal output_sizes {proj.output_sizes}"
                            )
                        blocks = len(proj.output_sizes)
                    else:
                        blocks = 1
                elif kind == "row":
                    # Row-shard out_proj when rows divide group_size so every gather op
                    # is 1D contiguous (avoids strided cuMemcpy2DAsync).
                    blocks = 1 if proj.weight.shape[0] % self._group_size == 0 else 0
                else:
                    blocks = 1
                entries.append((kind, proj, blocks))
        if not entries:
            return

        u = self._unit_index[layer_idx]
        layout = UnitLayout(
            [(tuple(p.weight.shape), blocks) for _, p, blocks in entries],
            self._group_size,
        )
        first_w = entries[0][1].weight
        if self._store is None:
            self._store = ShardStore(
                unit_layers=self.layers,
                slot_numel=layout.slot_numel,
                num_slots=NUM_SLOTS,
                dtype=first_w.dtype,
                device=self._device,
                dummy_load=self._dummy_load,
            )
        store = self._store
        store.add_unit(u, layout)
        owner._derived_weight_cache_error = _ONLINE_UPDATE_ERROR

        for idx, (kind, proj, _blocks) in enumerate(entries):
            w = proj.weight
            if w.dtype != store.dtype:
                raise ValueError(f"DWDP {self.name}: mixed weight dtypes")
            w.data = store.param_view(u, idx)
            if kind == "col":
                in_rank, _ = get_group_rank_size(proj.tp_group)
                if isinstance(proj, MergedColumnParallelLinear):
                    block_rows = proj.output_partition_sizes
                    block_start = [sum(block_rows[:b]) for b in range(len(block_rows))]

                    def _make_merged(i=idx, r=in_rank, br=block_rows, bs=block_start):
                        def _load(param, loaded_weight, loaded_shard_id):
                            b = int(loaded_shard_id)
                            rows = br[b]
                            store.load(
                                u,
                                i,
                                loaded_weight[r * rows : (r + 1) * rows],
                                row_offset=bs[b],
                            )

                        return _load

                    w.weight_loader = _make_merged()
                else:
                    rows = proj.output_size_per_partition

                    def _make_col(i=idx, r=in_rank, rows=rows):
                        def _load(param, loaded_weight, *args, **kwargs):
                            store.load(u, i, loaded_weight[r * rows : (r + 1) * rows])

                        return _load

                    w.weight_loader = _make_col()
            elif kind == "row":
                out_rank, _ = get_group_rank_size(proj.tp_group)
                out_cols = proj.input_size_per_partition

                def _make_row(i=idx, r=out_rank, cols=out_cols):
                    def _load(param, loaded_weight, *args, **kwargs):
                        store.load(u, i, loaded_weight[:, r * cols : (r + 1) * cols])

                    return _load

                w.weight_loader = _make_row()
            else:

                def _make_rep(i=idx):
                    def _load(param, loaded_weight, *args, **kwargs):
                        store.load(u, i, loaded_weight)

                    return _load

                w.weight_loader = _make_rep()

    def build(self) -> None:
        if self._store is None:
            raise RuntimeError(f"DWDP {self.name}: no layer was bound")
        self._store.map_shards(self._group, self._group_rank)
        self._prefetch = SlotPrefetcher(
            self._store.copy_unit, num_slots=NUM_SLOTS, device=self._device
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

    def finish_load(self) -> None:
        self._store.finish_load()

    def needs_layer_hook(self, layer_idx: int) -> bool:
        return layer_idx in self._unit_index or layer_idx > self.layers[-1]

    def on_layer_start(self, layer_idx: int) -> None:
        # The previous sharded layer's kernels are all enqueued, so its slot is free.
        if self._running is not None:
            self._prefetch.release(self._running)
            self._running = None
        k = self._unit_index.get(layer_idx)
        if k is None:
            # Past the last sharded layer: start the next forward's first gather.
            self._prefetch.issue(0)
            return
        self._prefetch.wait(k)
        self._running = k
        nxt = (k + 1) % len(self.layers)
        # With an odd layer count the wrap to the first layer lands in this layer's slot.
        if nxt % NUM_SLOTS != k % NUM_SLOTS:
            self._prefetch.issue(nxt)

    def on_attn_end(self, layer_idx: int) -> None:
        # Attention-phase families finish reading weights right after attention;
        # releasing their slot early frees it before the MoE block runs.
        if (
            self._release_after_attn
            and self._running is not None
            and self.layers[self._running] == layer_idx
        ):
            self._prefetch.release(self._running)
            self._running = None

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
        common = dict(
            group=groups[my_group],
            group_rank=group_rank,
            group_size=group_size,
            device=torch.device("cuda", torch.cuda.current_device()),
            dummy_load=dummy_load,
        )
        self.shared = (
            DwdpWeights("shared experts", shared_expert_layers, **common)
            if shared_expert_layers
            else None
        )
        self.latent = (
            DwdpWeights("latent projections", latent_layers, **common)
            if latent_layers
            else None
        )
        self.kda = (
            DwdpWeights("KDA", kda_layers, release_after_attn=True, **common)
            if kda_layers
            else None
        )
        self.mla = (
            DwdpWeights("MLA", mla_layers, release_after_attn=True, **common)
            if mla_layers
            else None
        )
        self._families: List[DwdpWeights] = [
            w for w in (self.shared, self.latent, self.kda, self.mla) if w is not None
        ]

    def build(self) -> None:
        self._families = [w for w in self._families if w.is_bound]
        if torch.cuda.is_available() and any(
            w._device.type == "cuda" for w in self._families
        ):
            # Rebinding dense parameters frees their storage into PyTorch's
            # caching allocator; return those blocks to the CUDA driver before
            # map_shards() allocates VMM shards via cuMemCreate.
            torch.cuda.empty_cache()
        for w in self._families:
            w.build()

    def finish_load(self) -> None:
        for w in self._families:
            w.finish_load()

    def needs_layer_hook(self, layer_idx: int) -> bool:
        return any(w.needs_layer_hook(layer_idx) for w in self._families)

    # Eager breaks, so a gather may stay in flight across captured prefill graph segments.
    @eager_on_graph
    def on_layer_start(self, layer_idx: int) -> None:
        for w in self._families:
            if w.needs_layer_hook(layer_idx):
                w.on_layer_start(layer_idx)

    # Releases attention-phase slots and keeps gather NVLink traffic off the MoE all-to-all.
    @eager_on_graph
    def on_attn_end(self, layer_idx: int) -> None:
        for w in self._families:
            if w.needs_layer_hook(layer_idx):
                w.on_attn_end(layer_idx)
        for w in self._families:
            w.wait_issued()

    @eager_on_graph
    def wait_issued(self) -> None:
        for w in self._families:
            w.wait_issued()
