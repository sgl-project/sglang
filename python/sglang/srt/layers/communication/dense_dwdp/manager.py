"""Dense DWDP for dense attention, MLP, and shared-expert projections (``--dense-dwdp-size N``).

Each group rank keeps 1/N of every sharded layer's weights (unquantized BF16/FP16 or
block-quantized FP8 with replicated per-block scales); a layer's full weights are
gathered into a rotating slot by copy-engine peer pulls before it runs.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.communication.dense_dwdp.layout import (
    UnitLayout,
    shard_group_layout,
    tp_replica_group_layout,
)
from sglang.srt.layers.communication.dense_dwdp.prefetch import SlotPrefetcher
from sglang.srt.layers.communication.dense_dwdp.store import ShardStore
from sglang.srt.layers.linear import LinearBase, MergedColumnParallelLinear
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# The running layer's slot and the next sharded layer's, gathered while it runs.
NUM_SLOTS = 2
_PURE_TP_WAIT_MIN_TOKENS = 8193
_SUPPORTED_BLOCK_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)


def _block_fp8_block_size(proj) -> Optional[Tuple[int, int]]:
    """Return ``(block_n, block_k)`` if ``proj`` uses DWDP-compatible block-FP8, else ``None``.

    Block-FP8 stores ``weight`` in plain checkpoint layout ``[N, K]`` (``float8_e4m3fn``)
    and ``weight_scale_inv`` as ``[ceil(N / block_n), ceil(K / block_k)]`` (~0.024% of
    weight bytes for ``[128, 128]``). Keeping ``weight_scale_inv`` replicated per layer
    and sharding only ``weight`` preserves a single-dtype ``ShardStore`` while saving
    ~99.97% of dense weight HBM.

    Rejects layouts that require post-load weight mutation or transposes over shared
    rotating slots (non-block FP8, MXFP8, Marlin, NPU block FP8, ROCm FNUZ conversion,
    or in-place DeepGEMM UE8M0 weight requantization).
    """
    if not isinstance(proj, LinearBase):
        return None
    qm = getattr(proj, "quant_method", None)
    if not isinstance(qm, Fp8LinearMethod):
        return None
    if (
        not getattr(qm, "block_quant", False)
        or not getattr(qm, "is_checkpoint_fp8_serialized", False)
        or getattr(qm, "use_mxfp8", False)
        or getattr(qm, "convert_mxfp8_to_block", False)
        or getattr(qm, "use_marlin", False)
        or getattr(qm, "use_npu_block_fp8", False)
    ):
        return None
    block_size = getattr(qm, "weight_block_size", None)
    if (
        not isinstance(block_size, (list, tuple))
        or len(block_size) != 2
        or block_size[0] <= 0
        or block_size[1] <= 0
    ):
        return None
    w = getattr(proj, "weight", None)
    scale = getattr(proj, "weight_scale_inv", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.ndim != 2
        or w.dtype not in _SUPPORTED_BLOCK_FP8_DTYPES
        or not isinstance(scale, torch.Tensor)
    ):
        return None
    # Skip if post-load processing would mutate the FP8 weight tensor in place
    # (e.g. ROCm FNUZ normalization or SM100 DeepGEMM UE8M0 requantization of
    # non-UE8M0 float32 scales).
    from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz

    if is_fp8_fnuz():
        return None
    if not getattr(scale, "format_ue8m0", False):
        from sglang.srt.model_loader.utils import should_deepgemm_weight_requant_ue8m0

        if should_deepgemm_weight_requant_ue8m0(
            weight_block_size=list(block_size),
            output_dtype=getattr(proj, "orig_dtype", None),
            weight_shape=w.shape,
            grouped_moe=False,
        ):
            return None
    return (int(block_size[0]), int(block_size[1]))


def _is_supported_quant_method(proj) -> bool:
    if not isinstance(proj, LinearBase):
        return True
    if isinstance(proj.quant_method, UnquantizedLinearMethod):
        return True
    return _block_fp8_block_size(proj) is not None


_ONLINE_UPDATE_ERROR = (
    "Online weight updates are not supported with dense DWDP: the sharded "
    "dense projections live in per-rank shards that are loaded once at "
    "startup and gathered into reused slots. Restart without --dense-dwdp-size or "
    "--shared-experts-dwdp-size to allow online updates."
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
        self._candidates: Dict[
            int, Tuple[object, List[Tuple[str, str, object]], Optional[Callable]]
        ] = {}
        self._store: Optional[ShardStore] = None
        self._prefetch: Optional[SlotPrefetcher] = None
        self._running: Optional[int] = None
        self._tp_views: list = []

    @property
    def is_bound(self) -> bool:
        return self._store is not None

    def _proj_blocks(
        self,
        proj,
        kind: str,
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[int]:
        """Return ``row_blocks`` (``>= 1`` for 1D row-sharded, ``0`` for 2D
        column-sharded), or ``None`` if ``proj`` cannot be DWDP-sharded."""
        if kind not in ("col", "row", "replicated"):
            raise ValueError(f"Unknown DWDP projection kind: {kind!r}")
        if proj is None:
            return None
        block_size: Optional[Tuple[int, int]] = None
        if isinstance(proj, LinearBase) and not isinstance(
            proj.quant_method, UnquantizedLinearMethod
        ):
            block_size = _block_fp8_block_size(proj)
            if block_size is None:
                return None
        w = proj.weight
        if not isinstance(w, torch.Tensor) or w.ndim != 2:
            return None
        if dtype is not None and w.dtype != dtype:
            return None
        block_n, block_k = block_size if block_size is not None else (1, 1)
        if kind == "col":
            if isinstance(proj, MergedColumnParallelLinear):
                if not proj.output_sizes or len(set(proj.output_sizes)) != 1:
                    return None
                blocks = len(proj.output_sizes)
            else:
                blocks = 1
            divisor = blocks * self._group_size * block_n
            return blocks if w.shape[0] % divisor == 0 else None
        if kind == "row":
            # Row-shard out_proj when rows divide group_size (and block_n for FP8)
            # so every gather op is 1D contiguous (avoids strided cuMemcpy2DAsync).
            if w.shape[0] % (self._group_size * block_n) == 0:
                return 1
            return 0 if w.shape[1] % (self._group_size * block_k) == 0 else None
        return 1 if w.shape[0] % (self._group_size * block_n) == 0 else None

    def register(
        self,
        layer_idx: int,
        *,
        owner,
        projs: Sequence[Tuple[str, str, object]],
        on_bind: Optional[Callable[[Sequence[str]], None]] = None,
    ) -> None:
        """Register candidate ``(label, kind, proj)`` entries for all-or-nothing commit in ``build()``."""
        if layer_idx not in self._unit_index:
            raise ValueError(f"DWDP {self.name}: unexpected layer {layer_idx}")
        self._candidates[layer_idx] = (owner, list(projs), on_bind)

    def commit_registered(self) -> None:
        """Bind every registered projection slot eligible across all layers of this family."""
        if not self._candidates:
            return
        if len(self._candidates) != len(self.layers):
            missing = [l for l in self.layers if l not in self._candidates]
            logger.info(
                "Dense DWDP %s: skipping family (layers %s not registered)",
                self.name,
                missing[:4],
            )
            return
        first_projs = self._candidates[self.layers[0]][1]
        slot_schema = [(label, kind) for label, kind, _ in first_projs]
        if any(
            [(label, kind) for label, kind, _ in self._candidates[li][1]] != slot_schema
            for li in self.layers[1:]
        ):
            logger.info(
                "Dense DWDP %s: skipping family (projection layout differs across layers)",
                self.name,
            )
            return

        family_dtype: Optional[torch.dtype] = None
        committed_indices: List[int] = []
        skipped: List[str] = []
        for idx, (label, kind) in enumerate(slot_schema):
            first_proj = first_projs[idx][2]
            if self._proj_blocks(first_proj, kind, dtype=family_dtype) is None:
                skipped.append(label)
                continue
            cand_dtype = (
                first_proj.weight.dtype if family_dtype is None else family_dtype
            )
            if all(
                self._proj_blocks(
                    self._candidates[li][1][idx][2], kind, dtype=cand_dtype
                )
                is not None
                for li in self.layers
            ):
                family_dtype = cand_dtype
                committed_indices.append(idx)
            else:
                skipped.append(label)

        if skipped:
            logger.info(
                "Dense DWDP %s: skipping %s (quantized, incompatible shape, or mixed dtype)",
                self.name,
                ", ".join(skipped),
            )
        if not committed_indices:
            return
        committed_labels = tuple(slot_schema[idx][0] for idx in committed_indices)
        for li in self.layers:
            owner, projs, on_bind = self._candidates[li]
            entries = [
                (
                    projs[idx][1],
                    projs[idx][2],
                    self._proj_blocks(projs[idx][2], projs[idx][1], dtype=family_dtype),
                )
                for idx in committed_indices
            ]
            self._bind_entries(li, owner=owner, entries=entries)
            if on_bind is not None:
                on_bind(committed_labels)

    def bind_pair(
        self,
        layer_idx: int,
        *,
        owner,
        in_proj,
        out_proj,
        tp_in_proj=None,
        tp_out_proj=None,
    ) -> None:
        entries: List[Tuple[str, object, int]] = []
        for kind, proj in (("col", in_proj), ("row", out_proj)):
            if not _is_supported_quant_method(proj):
                raise ValueError(
                    f"Dense DWDP supports unquantized or block-FP8 weights only: layer "
                    f"{layer_idx} {self.name} uses {type(proj.quant_method).__name__}"
                )
            blocks = self._proj_blocks(proj, kind)
            if blocks is not None and kind == "row" and tp_in_proj is not None:
                block_k = (
                    _block_fp8_block_size(proj)[1]
                    if _block_fp8_block_size(proj) is not None
                    else 1
                )
                blocks = (
                    0
                    if proj.weight.shape[1] % (self._group_size * block_k) == 0
                    else None
                )
            if blocks is None:
                raise ValueError(
                    f"DWDP {self.name}: layer {layer_idx} {kind} projection "
                    f"cannot be sharded across {self._group_size} ranks"
                )
            entries.append((kind, proj, blocks))
        self._bind_entries(layer_idx, owner=owner, entries=entries)
        if tp_in_proj is not None:
            if tp_in_proj.tp_group is None or get_group_rank_size(
                tp_in_proj.tp_group
            ) != (self._group_rank, self._group_size):
                raise ValueError(
                    f"DWDP {self.name}: TP views need the DWDP group to be the TP group"
                )
            self._tp_views.append(
                (self._unit_index[layer_idx], tp_in_proj, tp_out_proj)
            )

    def _bind_entries(
        self,
        layer_idx: int,
        *,
        owner,
        entries: Sequence[Tuple[str, object, int]],
    ) -> None:
        """Bind validated ``(kind, proj, row_blocks)`` entries into one layer unit."""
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
            if _block_fp8_block_size(proj) is not None:
                # Prevent post-load quantization hooks from mutating the shared
                # rotating slot or materializing a stale BF16 weight cache.
                proj._dwdp_managed_weight = True
                proj.keep_plain_weight_layout = True
                scale = getattr(proj, "weight_scale_inv", None)
                if isinstance(scale, torch.Tensor) and scale.is_meta:
                    raise ValueError(
                        f"DWDP {self.name}: layer {layer_idx} block-FP8 weight_scale_inv "
                        "must be materialized on the target device (not meta)"
                    )
            if w.is_meta:
                slot_w = torch.nn.Parameter(
                    store.param_view(u, idx), requires_grad=False
                )
                slot_w.__dict__.update(w.__dict__)
                proj.weight = slot_w
                w = slot_w
            else:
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
        for u, tp_in, tp_out in self._tp_views:
            for proj, view in zip((tp_in, tp_out), self._store.tp_views(u)):
                w = proj.weight
                if tuple(w.shape) != tuple(view.shape) or w.dtype != view.dtype:
                    raise ValueError(
                        f"DWDP {self.name}: layer {self.layers[u]} TP weight "
                        f"{tuple(w.shape)} {w.dtype} vs shard view {tuple(view.shape)}"
                    )
                shard_w = torch.nn.Parameter(view, requires_grad=False)
                shard_w.__dict__.update(w.__dict__)
                proj.weight = shard_w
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
            "Dense DWDP %s: group rank %d of %d, %d layers: shard %.2f GB + %d slots "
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

    def drop_issued(self) -> None:
        self._prefetch.drop_issued()


class DenseDwdp:
    """The DWDP weight families of a model, and its per-layer hooks."""

    def __init__(
        self,
        *,
        group_size: int,
        kda_layers: Sequence[int] = (),
        shared_expert_layers: Sequence[int] = (),
        mla_layers: Sequence[int] = (),
        latent_layers: Sequence[int] = (),
        dummy_load: bool,
        tp_only: bool = False,
    ):
        par = get_parallel()
        tp_group = par.tp_group
        self.tp_only = tp_only
        self.tp_split = tp_only and group_size == tp_group.world_size
        if tp_only:
            if kda_layers or mla_layers or latent_layers or not shared_expert_layers:
                raise ValueError(
                    "Pure-TP DWDP shards the replicated shared experts only"
                )
            group_members, my_group, group_rank = tp_replica_group_layout(
                list(tp_group.ranks), group_size, tp_group.rank_in_group
            )
        else:
            group_members, my_group, group_rank = shard_group_layout(
                list(tp_group.ranks),
                par.attn_tp_size,
                group_size,
                tp_group.rank_in_group,
            )
        self._wait_min_tokens = _PURE_TP_WAIT_MIN_TOKENS if tp_only else 0
        # Every rank creates every subgroup, in the same order (torch.distributed contract).
        groups = [dist.new_group(m, backend="gloo") for m in group_members]
        self._family_kwargs = dict(
            group=groups[my_group],
            group_rank=group_rank,
            group_size=group_size,
            device=torch.device("cuda", torch.cuda.current_device()),
            dummy_load=dummy_load,
        )
        self._built = False
        self._families: List[DwdpWeights] = []
        self._families_by_name: Dict[str, DwdpWeights] = {}

        self.shared = (
            self.register_family("shared experts", shared_expert_layers)
            if shared_expert_layers
            else None
        )
        self.latent = (
            self.register_family("latent projections", latent_layers)
            if latent_layers
            else None
        )
        self.kda = (
            self.register_family("KDA", kda_layers, release_after_attn=True)
            if kda_layers
            else None
        )
        self.mla = (
            self.register_family("MLA", mla_layers, release_after_attn=True)
            if mla_layers
            else None
        )

    @staticmethod
    def saves_memory(num_layers: int, group_size: int) -> bool:
        """Whether sharding ``num_layers`` across ``group_size`` ranks saves HBM over replication.

        Sharding stores ``num_layers / group_size`` in shards plus ``NUM_SLOTS`` gather slots,
        which strictly beats ``num_layers`` replicated iff ``num_layers * (group_size - 1) > NUM_SLOTS * group_size``.
        """
        return (
            num_layers > 0
            and group_size > 1
            and (num_layers * (group_size - 1) > NUM_SLOTS * group_size)
        )

    @property
    def families(self) -> Mapping[str, DwdpWeights]:
        """Read-only view of registered DWDP weight families keyed by name."""
        return dict(self._families_by_name)

    def register_family(
        self,
        name: str,
        layers: Sequence[int],
        *,
        release_after_attn: bool = False,
    ) -> DwdpWeights:
        """Create and register a named ``DwdpWeights`` family before ``build()``."""
        if self._built:
            raise RuntimeError(
                f"Dense DWDP: cannot register family {name!r} after build()"
            )
        if name in self._families_by_name:
            raise ValueError(f"Dense DWDP: duplicate family {name!r}")
        if self.tp_only and name != "shared experts":
            raise ValueError("Pure-TP DWDP supports only the 'shared experts' family")
        family = DwdpWeights(
            name,
            layers,
            release_after_attn=release_after_attn,
            **self._family_kwargs,
        )
        self._families.append(family)
        self._families_by_name[name] = family
        return family

    def get_family(self, name: str) -> Optional[DwdpWeights]:
        return self._families_by_name.get(name)

    def build(self) -> None:
        self._built = True
        for w in self._families:
            w.commit_registered()
        self._families = [w for w in self._families if w.is_bound]
        self._families_by_name = {w.name: w for w in self._families}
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

    def waits_for_issued(self, num_tokens: int) -> bool:
        return num_tokens >= self._wait_min_tokens

    # Eager breaks, so a gather may stay in flight across captured prefill graph segments.
    @eager_on_graph
    def on_layer_start(self, layer_idx: int) -> None:
        for w in self._families:
            if w.needs_layer_hook(layer_idx):
                if self.tp_only:
                    w.drop_issued()
                w.on_layer_start(layer_idx)

    # Releases attention-phase slots and, when wait_issued applies, keeps gather
    # NVLink traffic off the MoE all-to-all.
    @eager_on_graph
    def on_attn_end(self, layer_idx: int, num_tokens: Optional[int] = None) -> None:
        for w in self._families:
            if w.needs_layer_hook(layer_idx):
                w.on_attn_end(layer_idx)
        if num_tokens is None or self.waits_for_issued(num_tokens):
            for w in self._families:
                w.wait_issued()

    @eager_on_graph
    def wait_issued(self) -> None:
        for w in self._families:
            w.wait_issued()
