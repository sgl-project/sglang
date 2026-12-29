"""Dense DWDP for dense attention, MLP, and shared-expert projections (``--dense-dwdp-size N``).

Each group rank keeps 1/N of every sharded layer's weights (unquantized BF16/FP16 or
block-quantized FP8 with replicated per-block scales); a layer's full weights are
gathered into a rotating slot by copy-engine peer pulls before it runs.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.communication.dense_dwdp.layout import (
    UnitLayout,
    shard_group_layout,
    tp_replica_group_layout,
)
from sglang.srt.layers.communication.dense_dwdp.prefetch import SlotPrefetcher
from sglang.srt.layers.communication.dense_dwdp.store import (
    _ONLINE_UPDATE_ERROR,
    _WEIGHT_EXPORT_ERROR,
    ShardStore,
)
from sglang.srt.layers.linear import LinearBase, MergedColumnParallelLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)

_is_npu = is_npu()

# The running layer's slot and the next sharded layer's, gathered while it runs.
NUM_SLOTS = 2
_PURE_TP_WAIT_MIN_TOKENS = 8193


def _block_fp8_block_size(proj) -> Optional[Tuple[int, int]]:
    """Return ``(block_n, block_k)`` if ``proj``'s quantization method opts into
    DWDP block-FP8 sharding, else ``None``."""
    if not isinstance(proj, LinearBase):
        return None
    qm = getattr(proj, "quant_method", None)
    check = getattr(qm, "dense_dwdp_block_size", None)
    return check(proj) if check is not None else None


def _rebind_parameter(
    module: torch.nn.Module,
    attr: str,
    new_data: torch.Tensor,
) -> torch.nn.Parameter:
    """Rebind ``module.<attr>`` to ``new_data``, preserving Parameter subclasses and metadata."""
    old = getattr(module, attr)
    if old.is_meta == new_data.is_meta:
        old.data = new_data
        return old
    # PyTorch forbids set_data() across meta <-> real device; preserve the exact
    # Parameter subclass (e.g. ModelWeightParameter / BlockQuantScaleParameter).
    new_param = torch.nn.Parameter.__new__(type(old), new_data, requires_grad=False)
    new_param.__dict__.update(old.__dict__)
    setattr(module, attr, new_param)
    return new_param


def _override_weight_loader(param: torch.nn.Parameter, loader: Callable) -> None:
    """Override ``weight_loader`` on both ``BasevLLMParameter`` subclasses and plain Parameters."""
    if isinstance(getattr(type(param), "weight_loader", None), property):
        param._weight_loader = loader
    else:
        param.weight_loader = loader


def _materialize_deferred_scales(
    module: torch.nn.Module,
    device: torch.device,
) -> None:
    """Materialize per-layer block-FP8 ``weight_scale_inv`` on ``device``.

    Deferral is restricted to unquantized and block-FP8 linear methods whose
    only parameters are uninitialized ``weight`` and ``weight_scale_inv``. Any
    other meta parameter or buffer raises instead of substituting ``torch.empty``
    over constructor defaults.
    """
    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is None or not param.is_meta or name == "weight":
                continue
            if name != "weight_scale_inv":
                raise RuntimeError(
                    f"Dense DWDP cannot materialize deferred parameter {name!r} on "
                    f"{type(sub).__name__}: restrict deferral to supported linear methods"
                )
            if param.dtype == torch.uint8:
                data = torch.zeros(param.shape, dtype=param.dtype, device=device)
            elif param.dtype.is_floating_point:
                data = torch.full(
                    param.shape,
                    torch.finfo(param.dtype).min,
                    dtype=param.dtype,
                    device=device,
                )
            else:
                raise RuntimeError(
                    f"Dense DWDP: unexpected weight_scale_inv dtype {param.dtype}"
                )
            _rebind_parameter(sub, name, data)
        for name, buf in list(sub._buffers.items()):
            if buf is not None and buf.is_meta:
                raise RuntimeError(
                    f"Dense DWDP cannot materialize deferred buffer {name!r} on "
                    f"{type(sub).__name__}: restrict deferral to supported linear methods"
                )


def _materialize_deferred_weight(proj, device: torch.device) -> None:
    """Materialize a deferred ``weight`` tensor on ``device`` when a projection is skipped."""
    if isinstance(proj, torch.nn.Module):
        for sub in proj.modules():
            for name, param in list(sub._parameters.items()):
                if param is None or not param.is_meta:
                    continue
                if name != "weight":
                    raise RuntimeError(
                        f"Dense DWDP cannot materialize deferred parameter {name!r} on "
                        f"{type(sub).__name__}: restrict deferral to supported linear methods"
                    )
                _rebind_parameter(
                    sub,
                    name,
                    torch.empty(param.shape, dtype=param.dtype, device=device),
                )
            for name, buf in list(sub._buffers.items()):
                if buf is not None and buf.is_meta:
                    raise RuntimeError(
                        f"Dense DWDP cannot materialize deferred buffer {name!r} on "
                        f"{type(sub).__name__}: restrict deferral to supported linear methods"
                    )
    elif (
        isinstance(getattr(proj, "weight", None), torch.nn.Parameter)
        and proj.weight.is_meta
    ):
        w = proj.weight
        _rebind_parameter(
            proj, "weight", torch.empty(w.shape, dtype=w.dtype, device=device)
        )


def _mark_online_update_unsupported(module) -> None:
    """Declare that online weight updates and weight export are unsupported."""
    if module is not None:
        module._derived_weight_cache_error = _ONLINE_UPDATE_ERROR
        module._direct_weight_update_error = _ONLINE_UPDATE_ERROR
        module._weight_export_error = _WEIGHT_EXPORT_ERROR


def _is_supported_quant_method(proj) -> bool:
    if not isinstance(proj, LinearBase):
        return True
    if isinstance(proj.quant_method, UnquantizedLinearMethod):
        return True
    return _block_fp8_block_size(proj) is not None


class _PendingUnit(NamedTuple):
    owner: object
    # (label, kind, proj, blocks_override): bind_pair pre-computes blocks_override;
    # register leaves it None so commit_registered() resolves eligibility across layers.
    projs: List[Tuple[str, str, object, Optional[int]]]
    on_bind: Optional[Callable[[Sequence[str]], None]] = None
    tp_pair: Optional[Tuple[object, object]] = None
    strict: bool = False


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
        self._pending: Dict[int, _PendingUnit] = {}
        self._store: Optional[ShardStore] = None
        self._prefetch: Optional[SlotPrefetcher] = None
        self._running: Optional[int] = None
        self._tp_views: list = []

    @property
    def is_bound(self) -> bool:
        return self._store is not None

    def has_layer(self, layer_idx: int) -> bool:
        return layer_idx in self._unit_index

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
        self._pending[layer_idx] = _PendingUnit(
            owner=owner,
            projs=[(label, kind, proj, None) for label, kind, proj in projs],
            on_bind=on_bind,
            strict=False,
        )

    def _materialize_skipped(
        self, skipped_indices: Optional[Sequence[int]] = None
    ) -> None:
        """Materialize deferred ``weight`` tensors for any skipped projections."""
        for unit in self._pending.values():
            indices = (
                range(len(unit.projs)) if skipped_indices is None else skipped_indices
            )
            for idx in indices:
                _materialize_deferred_weight(unit.projs[idx][2], self._device)

    def commit_registered(self) -> None:
        """Atomically plan, validate, and bind all pending layers (from ``register()`` or ``bind_pair()``)."""
        if not self._pending:
            return
        strict = any(unit.strict for unit in self._pending.values())
        if len(self._pending) != len(self.layers):
            missing = [l for l in self.layers if l not in self._pending]
            if strict:
                raise RuntimeError(
                    f"DWDP {self.name}: layers {missing} were never bound"
                )
            logger.info(
                "Dense DWDP %s: skipping family (layers %s not registered)",
                self.name,
                missing[:4],
            )
            self._materialize_skipped()
            self._pending.clear()
            return

        first_projs = self._pending[self.layers[0]].projs
        slot_schema = [(label, kind) for label, kind, _, _ in first_projs]
        if not strict and any(
            [(label, kind) for label, kind, _, _ in self._pending[li].projs]
            != slot_schema
            for li in self.layers[1:]
        ):
            logger.info(
                "Dense DWDP %s: skipping family (projection layout differs across layers)",
                self.name,
            )
            self._materialize_skipped()
            self._pending.clear()
            return

        family_dtype: Optional[torch.dtype] = None
        committed_indices: List[int] = []
        skipped_indices: List[int] = []
        skipped_labels: List[str] = []
        if strict:
            committed_indices = list(range(len(first_projs)))
            for li in self.layers:
                for _label, _kind, proj, _blocks in self._pending[li].projs:
                    w_dtype = proj.weight.dtype
                    if family_dtype is None:
                        family_dtype = w_dtype
                    elif w_dtype != family_dtype:
                        raise ValueError(f"DWDP {self.name}: mixed weight dtypes")
        else:
            for idx, (label, kind) in enumerate(slot_schema):
                first_proj = first_projs[idx][2]
                if self._proj_blocks(first_proj, kind, dtype=family_dtype) is None:
                    skipped_labels.append(label)
                    skipped_indices.append(idx)
                    continue
                cand_dtype = (
                    first_proj.weight.dtype if family_dtype is None else family_dtype
                )
                if all(
                    self._proj_blocks(
                        self._pending[li].projs[idx][2], kind, dtype=cand_dtype
                    )
                    is not None
                    for li in self.layers
                ):
                    family_dtype = cand_dtype
                    committed_indices.append(idx)
                else:
                    skipped_labels.append(label)
                    skipped_indices.append(idx)

            if skipped_indices:
                self._materialize_skipped(skipped_indices)
            if skipped_labels:
                logger.info(
                    "Dense DWDP %s: skipping %s (quantized, incompatible shape, or mixed dtype)",
                    self.name,
                    ", ".join(skipped_labels),
                )
            if not committed_indices:
                self._pending.clear()
                return

        committed_labels = tuple(slot_schema[idx][0] for idx in committed_indices)

        # Validate every layer's layout and non-meta FP8 scales across the entire
        # family before allocating ShardStore or mutating any layer parameter.
        planned: List[
            Tuple[int, _PendingUnit, List[Tuple[str, object, int]], UnitLayout]
        ] = []
        for li in self.layers:
            unit = self._pending[li]
            entries: List[Tuple[str, object, int]] = []
            for idx in committed_indices:
                _label, kind, proj, blocks_override = unit.projs[idx]
                blocks = (
                    blocks_override
                    if blocks_override is not None
                    else self._proj_blocks(proj, kind, dtype=family_dtype)
                )
                if _block_fp8_block_size(proj) is not None:
                    scale = getattr(proj, "weight_scale_inv", None)
                    if isinstance(scale, torch.Tensor) and scale.is_meta:
                        raise ValueError(
                            f"DWDP {self.name}: layer {li} block-FP8 weight_scale_inv "
                            "must be materialized on the target device (not meta)"
                        )
                entries.append((kind, proj, blocks))
            layout = UnitLayout(
                [(tuple(p.weight.shape), blocks) for _, p, blocks in entries],
                self._group_size,
            )
            planned.append((li, unit, entries, layout))

        planned_layouts = [layout for _, _, _, layout in planned]
        max_slot_numel = max(layout.slot_numel for layout in planned_layouts)
        is_heterogeneous = len({layout.slot_numel for layout in planned_layouts}) > 1
        if is_heterogeneous and not DenseDwdp.layouts_save_memory(planned_layouts):
            has_tp_views = any(unit.tp_pair is not None for _, unit, _, _ in planned)
            if has_tp_views:
                raise ValueError(
                    f"DWDP {self.name}: heterogeneous pair layouts do not save memory "
                    f"with TP views (max slot {max_slot_numel} elements)"
                )
            total_shard = sum(layout.shard_numel for layout in planned_layouts)
            total_replicated = sum(
                spec.shape[0] * spec.shape[1]
                for layout in planned_layouts
                for spec in layout.specs
            )
            logger.info(
                "Dense DWDP %s: skipping heterogeneous family (shard %d + %d slots x %d "
                "does not save memory over %d replicated elements)",
                self.name,
                total_shard,
                NUM_SLOTS,
                max_slot_numel,
                total_replicated,
            )
            self._materialize_skipped()
            self._pending.clear()
            return

        for li, unit, entries, layout in planned:
            self._bind_entries(
                li,
                owner=unit.owner,
                entries=entries,
                layout=layout,
                slot_numel=max_slot_numel,
            )
            if unit.on_bind is not None:
                unit.on_bind(committed_labels)
            if unit.tp_pair is not None:
                tp_in_proj, tp_out_proj = unit.tp_pair
                self._tp_views.append((self._unit_index[li], tp_in_proj, tp_out_proj))
        self._pending.clear()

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
        if layer_idx not in self._unit_index:
            raise ValueError(f"DWDP {self.name}: unexpected layer {layer_idx}")
        if layer_idx in self._pending or (
            self._store is not None
            and self._store.layouts[self._unit_index[layer_idx]] is not None
        ):
            raise RuntimeError(f"DWDP {self.name}: layer {layer_idx} bound twice")
        projs: List[Tuple[str, str, object, Optional[int]]] = []
        for label, kind, proj in (
            ("in_proj", "col", in_proj),
            ("out_proj", "row", out_proj),
        ):
            if not _is_supported_quant_method(proj):
                raise ValueError(
                    f"Dense DWDP supports unquantized or block-FP8 weights only: layer "
                    f"{layer_idx} {self.name} uses {type(proj.quant_method).__name__}"
                )
            blocks = self._proj_blocks(proj, kind)
            if blocks is not None and kind == "row" and tp_in_proj is not None:
                block_size = _block_fp8_block_size(proj)
                block_k = block_size[1] if block_size is not None else 1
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
            projs.append((label, kind, proj, blocks))
        tp_pair = None
        if tp_in_proj is not None:
            if tp_in_proj.tp_group is None or get_group_rank_size(
                tp_in_proj.tp_group
            ) != (self._group_rank, self._group_size):
                raise ValueError(
                    f"DWDP {self.name}: TP views need the DWDP group to be the TP group"
                )
            tp_pair = (tp_in_proj, tp_out_proj)
        # Release staged GPU weight storage immediately (e.g. 69 Kimi-K3 KDA
        # pairs) until build() binds slots or materializes a skipped family.
        for _label, _kind, proj, _blocks in projs:
            w = proj.weight
            if not w.is_meta:
                _rebind_parameter(
                    proj,
                    "weight",
                    torch.empty(w.shape, dtype=w.dtype, device="meta"),
                )
        if tp_pair is not None:
            for tp_proj in tp_pair:
                w = tp_proj.weight
                if not w.is_meta:
                    _rebind_parameter(
                        tp_proj,
                        "weight",
                        torch.empty(w.shape, dtype=w.dtype, device="meta"),
                    )
        self._pending[layer_idx] = _PendingUnit(
            owner=owner,
            projs=projs,
            tp_pair=tp_pair,
            strict=True,
        )

    def _bind_entries(
        self,
        layer_idx: int,
        *,
        owner,
        entries: Sequence[Tuple[str, object, int]],
        layout: UnitLayout,
        slot_numel: int,
    ) -> None:
        """Bind validated ``(kind, proj, row_blocks)`` entries into one layer unit."""
        if not entries:
            return

        u = self._unit_index[layer_idx]
        first_w = entries[0][1].weight
        if self._store is None:
            store_type = ShardStore
            if _is_npu:
                from sglang.srt.hardware_backend.npu.kda_vmm import NpuVmmShardStore

                store_type = NpuVmmShardStore
            self._store = store_type(
                unit_layers=self.layers,
                slot_numel=slot_numel,
                num_slots=NUM_SLOTS,
                dtype=first_w.dtype,
                device=self._device,
                dummy_load=self._dummy_load,
            )
        store = self._store
        store.add_unit(u, layout)
        _mark_online_update_unsupported(owner)

        for idx, (kind, proj, _blocks) in enumerate(entries):
            w = proj.weight
            if w.dtype != store.dtype:
                raise ValueError(f"DWDP {self.name}: mixed weight dtypes")
            _mark_online_update_unsupported(proj)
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
            w = _rebind_parameter(proj, "weight", store.param_view(u, idx))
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

                    _override_weight_loader(w, _make_merged())
                else:
                    rows = proj.output_size_per_partition

                    def _make_col(i=idx, r=in_rank, rows=rows):
                        def _load(param, loaded_weight, *args, **kwargs):
                            store.load(u, i, loaded_weight[r * rows : (r + 1) * rows])

                        return _load

                    _override_weight_loader(w, _make_col())
            elif kind == "row":
                out_rank, _ = get_group_rank_size(proj.tp_group)
                out_cols = proj.input_size_per_partition

                def _make_row(i=idx, r=out_rank, cols=out_cols):
                    def _load(param, loaded_weight, *args, **kwargs):
                        store.load(u, i, loaded_weight[:, r * cols : (r + 1) * cols])

                    return _load

                _override_weight_loader(w, _make_row())
            else:

                def _make_rep(i=idx):
                    def _load(param, loaded_weight, *args, **kwargs):
                        store.load(u, i, loaded_weight)

                    return _load

                _override_weight_loader(w, _make_rep())

    def build(self) -> None:
        if self._pending:
            self.commit_registered()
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
                _mark_online_update_unsupported(proj)
                _rebind_parameter(proj, "weight", view)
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

    def release_running(self) -> None:
        if self._running is not None:
            self._prefetch.release(self._running)
            self._running = None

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
        self._load_complete = False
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

    @staticmethod
    def layouts_save_memory(layouts: Sequence[UnitLayout]) -> bool:
        """Whether sharding ``layouts`` saves HBM when rotating slots hold the largest layer."""
        if not layouts:
            return False
        total_replicated = sum(
            spec.shape[0] * spec.shape[1] for layout in layouts for spec in layout.specs
        )
        total_shard = sum(layout.shard_numel for layout in layouts)
        max_slot = max(layout.slot_numel for layout in layouts)
        return (total_shard + NUM_SLOTS * max_slot) < total_replicated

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

    @property
    def is_bound(self) -> bool:
        return bool(self._families)

    @property
    def load_complete(self) -> bool:
        return self._load_complete

    def check_can_load(self) -> None:
        """Reject post-startup reloads before any model parameter is mutated."""
        if self._load_complete and self._families:
            raise RuntimeError(_ONLINE_UPDATE_ERROR)

    @staticmethod
    def can_defer(
        quant_config,
        prefixes: Sequence[str],
        *,
        has_bias: bool = False,
    ) -> bool:
        """Whether linear layers under ``prefixes`` may safely construct on ``meta``."""
        if has_bias:
            return False
        if quant_config is None:
            return True
        check = getattr(quant_config, "supports_dense_dwdp_defer", None)
        if check is None:
            return False
        return all(check(prefix) for prefix in prefixes)

    @contextlib.contextmanager
    def defer_weights(self, enabled: bool = True):
        """Construct DWDP-candidate modules on ``meta`` so full weights are not allocated before ``build()``."""
        if enabled:
            with torch.device("meta"):
                yield
        else:
            yield

    def materialize_non_weights(self, *modules: Optional[torch.nn.Module]) -> None:
        """Materialize per-layer block-FP8 scales of deferred modules onto target device."""
        device = self._family_kwargs["device"]
        for mod in modules:
            if mod is not None:
                _materialize_deferred_scales(mod, device)

    def build(self) -> None:
        self._built = True
        for w in self._families:
            w.commit_registered()
        self._families = [w for w in self._families if w.is_bound]
        self._families_by_name = {w.name: w for w in self._families}
        if _is_npu and self._families:
            # CANN VMM cannot reuse blocks cached by the torch_npu allocator.
            torch.npu.empty_cache()
        elif torch.cuda.is_available() and any(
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
        self._load_complete = True

    def needs_layer_hook(self, layer_idx: int) -> bool:
        return any(w.needs_layer_hook(layer_idx) for w in self._families)

    def waits_for_issued(self, num_tokens: int) -> bool:
        return num_tokens >= self._wait_min_tokens

    # Eager breaks, so a gather may stay in flight across captured prefill graph segments.
    @eager_on_graph
    def on_layer_start(self, layer_idx: int, *, skip_attn: bool = False) -> None:
        for w in self._families:
            if skip_attn and w._release_after_attn:
                w.release_running()
                w.drop_issued()
                continue
            if w.needs_layer_hook(layer_idx):
                if self.tp_only:
                    w.drop_issued()
                w.on_layer_start(layer_idx)

    # Releases attention-phase slots and, when wait_issued applies, keeps gather
    # NVLink traffic off the MoE all-to-all.
    @eager_on_graph
    def on_attn_end(
        self,
        layer_idx: int,
        num_tokens: Optional[int] = None,
        *,
        skip_attn: bool = False,
    ) -> None:
        for w in self._families:
            if skip_attn and w._release_after_attn:
                continue
            if w.needs_layer_hook(layer_idx):
                w.on_attn_end(layer_idx)
        if num_tokens is None or self.waits_for_issued(num_tokens):
            for w in self._families:
                if skip_attn and w._release_after_attn:
                    continue
                w.wait_issued()

    @eager_on_graph
    def wait_issued(self) -> None:
        for w in self._families:
            w.wait_issued()
