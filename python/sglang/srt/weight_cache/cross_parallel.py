# SPDX-License-Identifier: Apache-2.0
"""Phase 3 prototype: Cross-parallelism weight reuse and switching (Tier 0 / Tier 1 / Tier 3).

Implements the audited three-tier specification:
- **Tier 0 (`EffectiveShardKey` & `tier0_content_digest`)**: decouples pure-replica
  ``dp_size`` from snapshot identity while preserving all 6 actual effective
  submodule shard coordinates (``embed``, ``lm_head``, ``attn_q``, ``attn_kv``,
  ``dense_mlp``, ``moe_expert``) — never conflating CP-only with attn_DP.
- **Tier 1 (`CompositeManifest` & `plan_composite_assembly` / `assemble_composite_model`)**:
  global-namespace component decomposition (``embed``, ``lm_head``, per-layer
  ``layer_backbone`` including layernorms & router, and self-contained per-expert
  ``moe_expert`` slices for BF16 / 128x128 Block-FP8 / MXFP4; static per-tensor
  FP8 reduced-scale layers stay bound to their EP group so cross-EP never loses
  precision). Enables:
    * PP=1 <-> PP=2/4 arbitrary resharding (~100% Tier 1 reuse, 0 disk reads)
    * Cross-EP and P<->D switching (e.g. TP=4/EP=4 -> TP=8/EP=8 with moe_tp=1):
      reuses ~90% MoE routed expert weights zero-recompute via Tier 1, handing
      only the ~10% mismatched Attention/Embed/LM-head submodules to Tier 3.
- **Tier 3 (`plan_safetensors_selective_load` & `selective_safetensors_weight_iterator`)**:
  reads ``model.safetensors.index.json`` BEFORE opening any shard file, computes
  the minimal shard files + exact tensor keys (including tied sources and quant
  scale sidecars) for ONLY the missed submodules, and streams only those tensors
  (with optional host-RAM slice cache for repeated role switches).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import msgspec
import torch
from torch import nn

from .eplb_hotswap import _detect_reduced_per_tensor_fp8_moe_scales
from .load_diff_format import dtype_name, parse_dtype
from .schema import LoadSpec

# ---------------------------------------------------------------------------
# Tier 0: Content shard key decoupled from pure-replica dp_size
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class EffectiveShardKey:
    """Actual effective sharding coordinates of the 6 weight submodule classes.

    Separates pure-replica ``dp_size`` (which changes no weights on any rank)
    from true sharding widths while preserving the ``attn_dp_size`` vs
    ``attn_cp_size`` distinction required by VocabParallelEmbedding on
    DeepSeek / Qwen3.5.
    """

    embed_shard: Tuple[int, int]  # (world_size, rank)
    lm_head_shard: Tuple[int, int]  # (world_size, rank)
    attn_q_shard: Tuple[int, int]  # (world_size, rank)
    attn_kv_shard: Tuple[int, int]  # (world_size, rank)
    dense_mlp_shard: Tuple[int, int]  # (world_size, rank)
    moe_expert_shard: Tuple[int, int, int, int]  # (ep_size, ep_rank, moe_tp_size, moe_tp_rank)
    pp_size: int
    pp_rank: int
    pp_layer_partition: Optional[str]
    attn_dp_size: int
    attn_cp_size: int
    dcp_replicate_q_proj: bool = False
    enable_dense_mlp_attn_tp: bool = False

    def without_ranks(self) -> Dict[str, Any]:
        """Rank-free layout representation for group-level consensus / digest."""
        return {
            "embed_world": self.embed_shard[0],
            "lm_head_world": self.lm_head_shard[0],
            "attn_q_world": self.attn_q_shard[0],
            "attn_kv_world": self.attn_kv_shard[0],
            "dense_mlp_world": self.dense_mlp_shard[0],
            "moe_ep_size": self.moe_expert_shard[0],
            "moe_tp_size": self.moe_expert_shard[2],
            "pp_size": self.pp_size,
            "pp_layer_partition": self.pp_layer_partition,
            "attn_dp_size": self.attn_dp_size,
            "attn_cp_size": self.attn_cp_size,
            "dcp_replicate_q_proj": self.dcp_replicate_q_proj,
            "enable_dense_mlp_attn_tp": self.enable_dense_mlp_attn_tp,
        }

    def with_ranks(self) -> Dict[str, Any]:
        d = self.without_ranks()
        d.update(
            {
                "embed_rank": self.embed_shard[1],
                "lm_head_rank": self.lm_head_shard[1],
                "attn_q_rank": self.attn_q_shard[1],
                "attn_kv_rank": self.attn_kv_shard[1],
                "dense_mlp_rank": self.dense_mlp_shard[1],
                "moe_ep_rank": self.moe_expert_shard[1],
                "moe_tp_rank": self.moe_expert_shard[3],
                "pp_rank": self.pp_rank,
            }
        )
        return d


def compute_effective_shard_key(
    spec: LoadSpec,
    *,
    enable_dense_mlp_attn_tp: bool = False,
    dcp_replicate_q_proj: bool = False,
) -> EffectiveShardKey:
    """Compute the 6 effective submodule shard coordinates from ``spec``.

    Pure-replica ``spec.dp_size`` (when ``attn_dp_size == 1`` and
    ``moe_dp_size == 1`` and ``not enable_dp_lm_head``) does NOT appear in the
    returned key, so ``DP=1 <-> DP=2/4/8`` produce identical Tier 0 keys.
    """
    tp = int(spec.tp_size)
    tp_r = int(spec.tp_rank)
    attn_dp = max(1, int(spec.attn_dp_size))
    attn_cp = max(1, int(spec.attn_cp_size))
    ep = max(1, int(spec.ep_size))
    moe_dp = max(1, int(spec.moe_dp_size))

    if tp % (attn_dp * attn_cp) != 0:
        raise ValueError(
            f"tp_size={tp} not divisible by attn_dp_size*attn_cp_size={attn_dp * attn_cp}"
        )
    attn_tp = tp // (attn_dp * attn_cp)
    attn_tp_r = tp_r % attn_tp

    if tp % (ep * moe_dp) != 0:
        raise ValueError(
            f"tp_size={tp} not divisible by ep_size*moe_dp_size={ep * moe_dp}"
        )
    moe_tp = tp // (ep * moe_dp)
    moe_tp_r = tp_r % moe_tp

    # DeepSeek / Qwen3.5 VocabParallelEmbedding uses attn_tp under attn_dp > 1,
    # whereas under CP-only (attn_dp == 1, attn_cp > 1) it stays full tp_size.
    if attn_dp > 1:
        embed_shard = (attn_tp, attn_tp_r)
    else:
        embed_shard = (tp, tp_r)

    if spec.enable_dp_lm_head:
        lm_head_shard = (attn_tp, attn_tp_r)
    else:
        lm_head_shard = (tp, tp_r)

    attn_kv_shard = (attn_tp, attn_tp_r)
    attn_q_shard = (1, 0) if dcp_replicate_q_proj else (attn_tp, attn_tp_r)

    if spec.moe_dense_tp_size is not None:
        dense_tp = int(spec.moe_dense_tp_size)
        dense_mlp_shard = (dense_tp, tp_r % dense_tp)
    elif enable_dense_mlp_attn_tp:
        dense_mlp_shard = (attn_tp, attn_tp_r)
    else:
        dense_mlp_shard = (tp, tp_r)

    moe_expert_shard = (ep, int(spec.moe_ep_rank), moe_tp, moe_tp_r)
    return EffectiveShardKey(
        embed_shard=embed_shard,
        lm_head_shard=lm_head_shard,
        attn_q_shard=attn_q_shard,
        attn_kv_shard=attn_kv_shard,
        dense_mlp_shard=dense_mlp_shard,
        moe_expert_shard=moe_expert_shard,
        pp_size=int(spec.pp_size),
        pp_rank=int(spec.pp_rank),
        pp_layer_partition=spec.pp_layer_partition,
        attn_dp_size=attn_dp,
        attn_cp_size=attn_cp,
        dcp_replicate_q_proj=bool(dcp_replicate_q_proj),
        enable_dense_mlp_attn_tp=bool(enable_dense_mlp_attn_tp),
    )


_TIER0_EXCLUDED_FIELDS = frozenset(
    {
        # Pure-replica deployment count does not alter any rank's weights.
        "dp_size",
        # Replaced by exact 6-group EffectiveShardKey coordinates.
        "tp_size",
        "pp_size",
        "ep_size",
        "moe_dp_size",
        "attn_dp_size",
        "attn_cp_size",
        "moe_cp_size",
        "moe_dense_tp_size",
        "enable_dp_lm_head",
        "pp_layer_partition",
        "tp_rank",
        "pp_rank",
        "moe_dp_rank",
        "moe_ep_rank",
    }
)


def tier0_content_digest(
    spec: LoadSpec,
    *,
    include_rank: bool = True,
    enable_dense_mlp_attn_tp: bool = False,
    dcp_replicate_q_proj: bool = False,
) -> str:
    """Compute the Tier 0 content-sharding digest for ``spec``.

    Identical for pure-replica DP scaling (``DP=1 <-> DP=2/4/8``) while still
    separating every layout difference that actually changes tensor bytes.
    """
    raw = msgspec.to_builtins(spec)
    for field_name in _TIER0_EXCLUDED_FIELDS:
        raw.pop(field_name, None)
    eff = compute_effective_shard_key(
        spec,
        enable_dense_mlp_attn_tp=enable_dense_mlp_attn_tp,
        dcp_replicate_q_proj=dcp_replicate_q_proj,
    )
    raw["_effective_shard"] = eff.with_ranks() if include_rank else eff.without_ranks()
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def is_tier0_compatible(
    src_spec: LoadSpec,
    dst_spec: LoadSpec,
    *,
    enable_dense_mlp_attn_tp: bool = False,
    dcp_replicate_q_proj: bool = False,
) -> bool:
    """True when ``src_spec`` and ``dst_spec`` can share a snapshot 100% zero-copy on Tier 0."""
    return tier0_content_digest(
        src_spec,
        include_rank=True,
        enable_dense_mlp_attn_tp=enable_dense_mlp_attn_tp,
        dcp_replicate_q_proj=dcp_replicate_q_proj,
    ) == tier0_content_digest(
        dst_spec,
        include_rank=True,
        enable_dense_mlp_attn_tp=enable_dense_mlp_attn_tp,
        dcp_replicate_q_proj=dcp_replicate_q_proj,
    )


# ---------------------------------------------------------------------------
# Tier 1: Global-namespace CompositeManifest (PP resharding + 90% MoE P<->D reuse)
# ---------------------------------------------------------------------------

_LAYER_PATH_RE = re.compile(r"^(?:model\.)?layers\.(\d+)\.(.+)$")


class TensorSliceDesc(msgspec.Struct, frozen=True, kw_only=True):
    """Address of one tensor (or single logical expert row) inside a source storage."""

    param_path: str
    storage_name: str
    byte_offset: int
    nbytes: int
    dtype: str
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]
    # For per-expert slices: row index inside the packed [E_local, ...] tensor.
    expert_row_index: Optional[int] = None


class ComponentRecord(msgspec.Struct, frozen=True, kw_only=True):
    """One globally addressed reusable weight component inside a CompositeManifest."""

    # kind: "embed" | "lm_head" | "layer_backbone" | "moe_expert" | "moe_layer_bound"
    kind: str
    # Global layer index (None for embed / lm_head).
    global_layer_id: Optional[int] = None
    # Global logical expert ID (only set when kind == "moe_expert").
    logical_expert_id: Optional[int] = None
    # Exact shard signature required to reuse this component verbatim.
    shard_sig: str
    # Module path prefixes covered by this component (for Tier 3 diffing).
    module_prefixes: Tuple[str, ...]
    tensors: Tuple[TensorSliceDesc, ...]
    total_nbytes: int
    # Non-None when this component's storage is tied to another parameter path.
    tied_to: Optional[str] = None

    @property
    def key(self) -> Tuple[str, Optional[int], Optional[int], str]:
        return (self.kind, self.global_layer_id, self.logical_expert_id, self.shard_sig)


class CompositeManifest(msgspec.Struct, frozen=True, kw_only=True):
    """Tier 1 component-level manifest enabling cross-PP and cross-EP/P<->D reuse."""

    source_id: str  # identifies source daemon rank / store snapshot
    checkpoint_id: str
    model_arch: str
    dtype: str
    quant_method: str
    quant_config_hash: str
    device_capability: str
    # Whether routed experts on this checkpoint/quantization are per-expert self-contained
    # (True for BF16, 128x128 Block-FP8, MXFP4; False for static per-tensor FP8 reduced scales).
    experts_self_contained: bool
    components: Tuple[ComponentRecord, ...]


def _backbone_shard_sig(eff: EffectiveShardKey) -> str:
    return json.dumps(
        {
            "q": eff.attn_q_shard,
            "kv": eff.attn_kv_shard,
            "mlp": eff.dense_mlp_shard,
        },
        sort_keys=True,
    )


def _moe_tp_shard_sig(eff: EffectiveShardKey) -> str:
    _, _, moe_tp_size, moe_tp_rank = eff.moe_expert_shard
    return json.dumps({"moe_tp": [moe_tp_size, moe_tp_rank]}, sort_keys=True)


def _moe_bound_shard_sig(eff: EffectiveShardKey) -> str:
    return json.dumps({"moe_bound": list(eff.moe_expert_shard)}, sort_keys=True)


def _embed_shard_sig(eff: EffectiveShardKey) -> str:
    return json.dumps({"embed": list(eff.embed_shard)}, sort_keys=True)


def _lm_head_shard_sig(eff: EffectiveShardKey) -> str:
    return json.dumps({"lm_head": list(eff.lm_head_shard)}, sort_keys=True)


def _match_storage_span(
    tensor: torch.Tensor, spans: List[Tuple[str, int, int, str]]
) -> Optional[Tuple[str, int]]:
    st = tensor.untyped_storage()
    if st.nbytes() == 0:
        return None
    dev = str(st.device)
    ptr = st.data_ptr() + tensor.storage_offset() * tensor.element_size()
    for s_dev, s_start, s_end, s_name in spans:
        if s_dev == dev and s_start <= ptr < s_end:
            return s_name, ptr - s_start
    return None


def export_composite_manifest(
    *,
    source_id: str,
    model: nn.Module,
    storages: Mapping[str, torch.Tensor],
    spec: LoadSpec,
    layer_id_offset: int = 0,
    expert_rows: Optional[Sequence[Sequence[int]]] = None,
    enable_dense_mlp_attn_tp: bool = False,
    dcp_replicate_q_proj: bool = False,
) -> CompositeManifest:
    """Decompose ``model``'s exported ``storages`` into a Tier 1 ``CompositeManifest``.

    - Every parameter/buffer in ``model`` is assigned to an explicit global
      component (100% coverage: embed, lm_head/final-norm, per-layer backbone
      including layernorms & MoE router, and routed experts).
    - Routed experts (via ``model.routed_experts_weights_of_layer``, unwrapping
      ``LazyValue``) are emitted as per-logical-expert ``moe_expert`` records
      when self-contained (BF16 / Block-FP8 / MXFP4), or as EP-bound
      ``moe_layer_bound`` records when static per-tensor FP8 reduced scales
      are detected.
    - Detects tied ``lm_head`` <-> ``embed_tokens`` storage sharing explicitly.
    """
    eff = compute_effective_shard_key(
        spec,
        enable_dense_mlp_attn_tp=enable_dense_mlp_attn_tp,
        dcp_replicate_q_proj=dcp_replicate_q_proj,
    )
    has_reduced_fp8 = _detect_reduced_per_tensor_fp8_moe_scales(model)
    experts_self_contained = not has_reduced_fp8

    spans: List[Tuple[str, int, int, str]] = []
    for name, st_t in storages.items():
        st = st_t.untyped_storage()
        if st.nbytes() == 0:
            continue
        start = st.data_ptr()
        spans.append((str(st.device), start, start + st.nbytes(), name))

    # Discover routed expert tensors by data_ptr/object id so they are routed
    # into moe_expert / moe_layer_bound instead of layer_backbone.
    raw_routed = getattr(model, "routed_experts_weights_of_layer", None)
    if raw_routed is not None and not isinstance(raw_routed, Mapping):
        if hasattr(raw_routed, "value"):
            raw_routed = raw_routed.value
    routed_tensor_layer: Dict[int, int] = {}
    if isinstance(raw_routed, Mapping):
        for lid, tlist in raw_routed.items():
            for t in tlist:
                if isinstance(t, torch.Tensor):
                    routed_tensor_layer[id(t)] = int(lid) + int(layer_id_offset)

    # Collect all named parameters and buffers (including tied duplicates via remove_duplicate=False)
    embed_tensors: List[TensorSliceDesc] = []
    lm_head_tensors: List[TensorSliceDesc] = []
    backbone_by_layer: Dict[int, List[TensorSliceDesc]] = {}
    routed_by_layer: Dict[int, List[Tuple[str, torch.Tensor, str, int]]] = {}

    embed_storage_ptrs: Dict[int, str] = {}
    lm_head_tied_to: Optional[str] = None

    named_all: List[Tuple[str, torch.Tensor]] = list(
        model.named_parameters(remove_duplicate=False)
    ) + list(model.named_buffers(remove_duplicate=False))

    for path, tensor in named_all:
        matched = _match_storage_span(tensor, spans)
        if matched is None:
            continue
        st_name, byte_off = matched
        nbytes = tensor.numel() * tensor.element_size()
        desc = TensorSliceDesc(
            param_path=path,
            storage_name=st_name,
            byte_offset=byte_off,
            nbytes=nbytes,
            dtype=dtype_name(tensor.dtype),
            shape=tuple(int(v) for v in tensor.shape),
            stride=tuple(int(v) for v in tensor.stride()),
        )

        if id(tensor) in routed_tensor_layer:
            glid = routed_tensor_layer[id(tensor)]
            routed_by_layer.setdefault(glid, []).append((path, tensor, st_name, byte_off))
            continue

        m_layer = _LAYER_PATH_RE.match(path)
        if m_layer:
            glid = int(m_layer.group(1)) + int(layer_id_offset)
            backbone_by_layer.setdefault(glid, []).append(desc)
        elif "embed_tokens" in path or path.startswith("embed"):
            embed_tensors.append(desc)
            embed_storage_ptrs[tensor.untyped_storage().data_ptr()] = path
        else:
            # lm_head, final norm (model.norm), or any other top-level tail weight
            if "lm_head" in path:
                ptr = tensor.untyped_storage().data_ptr()
                if ptr in embed_storage_ptrs:
                    lm_head_tied_to = embed_storage_ptrs[ptr]
            lm_head_tensors.append(desc)

    components: List[ComponentRecord] = []

    if embed_tensors:
        components.append(
            ComponentRecord(
                kind="embed",
                global_layer_id=None,
                logical_expert_id=None,
                shard_sig=_embed_shard_sig(eff),
                module_prefixes=("model.embed_tokens", "embed_tokens"),
                tensors=tuple(embed_tensors),
                total_nbytes=sum(t.nbytes for t in embed_tensors),
            )
        )

    if lm_head_tensors:
        components.append(
            ComponentRecord(
                kind="lm_head",
                global_layer_id=None,
                logical_expert_id=None,
                shard_sig=_lm_head_shard_sig(eff),
                module_prefixes=("lm_head", "model.norm"),
                tensors=tuple(lm_head_tensors),
                total_nbytes=sum(t.nbytes for t in lm_head_tensors),
                tied_to=lm_head_tied_to,
            )
        )

    bb_sig = _backbone_shard_sig(eff)
    for glid, tlist in sorted(backbone_by_layer.items()):
        components.append(
            ComponentRecord(
                kind="layer_backbone",
                global_layer_id=glid,
                logical_expert_id=None,
                shard_sig=bb_sig,
                module_prefixes=(f"model.layers.{glid}.", f"layers.{glid}."),
                tensors=tuple(tlist),
                total_nbytes=sum(t.nbytes for t in tlist),
            )
        )

    ep_size, ep_rank, _, _ = eff.moe_expert_shard
    moe_tp_sig = _moe_tp_shard_sig(eff)
    moe_bound_sig = _moe_bound_shard_sig(eff)

    for glid, rlist in sorted(routed_by_layer.items()):
        if not experts_self_contained:
            descs = tuple(
                TensorSliceDesc(
                    param_path=path,
                    storage_name=st_name,
                    byte_offset=byte_off,
                    nbytes=t.numel() * t.element_size(),
                    dtype=dtype_name(t.dtype),
                    shape=tuple(int(v) for v in t.shape),
                    stride=tuple(int(v) for v in t.stride()),
                )
                for path, t, st_name, byte_off in rlist
            )
            components.append(
                ComponentRecord(
                    kind="moe_layer_bound",
                    global_layer_id=glid,
                    logical_expert_id=None,
                    shard_sig=moe_bound_sig,
                    module_prefixes=tuple(sorted({p for p, _, _, _ in rlist})),
                    tensors=descs,
                    total_nbytes=sum(d.nbytes for d in descs),
                )
            )
            continue

        # Emit one self-contained ComponentRecord per logical expert resident on this rank!
        num_local = int(rlist[0][1].shape[0])
        if expert_rows is not None and glid < len(expert_rows):
            row = expert_rows[glid]
            start = ep_rank * num_local
            local_logical_ids = [int(row[start + s]) for s in range(num_local)]
        else:
            local_logical_ids = [ep_rank * num_local + s for s in range(num_local)]

        seen_logical: Set[int] = set()
        for local_slot, logical_id in enumerate(local_logical_ids):
            if logical_id in seen_logical:
                # Redundant duplicate on the same rank: first physical copy suffices
                continue
            seen_logical.add(logical_id)
            per_expert_descs: List[TensorSliceDesc] = []
            for path, t, st_name, byte_off in rlist:
                row_stride_bytes = int(t.stride(0)) * t.element_size()
                row_shape = tuple(int(v) for v in t.shape[1:])
                row_stride = tuple(int(v) for v in t.stride()[1:])
                row_nbytes = int(t[local_slot].numel()) * t.element_size()
                per_expert_descs.append(
                    TensorSliceDesc(
                        param_path=path,
                        storage_name=st_name,
                        byte_offset=byte_off + local_slot * row_stride_bytes,
                        nbytes=row_nbytes,
                        dtype=dtype_name(t.dtype),
                        shape=row_shape,
                        stride=row_stride,
                        expert_row_index=local_slot,
                    )
                )
            components.append(
                ComponentRecord(
                    kind="moe_expert",
                    global_layer_id=glid,
                    logical_expert_id=logical_id,
                    shard_sig=moe_tp_sig,
                    module_prefixes=tuple(sorted({p for p, _, _, _ in rlist})),
                    tensors=tuple(per_expert_descs),
                    total_nbytes=sum(d.nbytes for d in per_expert_descs),
                )
            )

    return CompositeManifest(
        source_id=source_id,
        checkpoint_id=spec.checkpoint_id,
        model_arch=spec.model_arch,
        dtype=spec.dtype,
        quant_method=spec.quant_method,
        quant_config_hash=spec.quant_config_hash,
        device_capability=spec.device_capability,
        experts_self_contained=experts_self_contained,
        components=tuple(components),
    )


@dataclasses.dataclass(frozen=True)
class ComponentHit:
    """Matched Tier 1 component from a source CompositeManifest."""

    target_kind: str
    global_layer_id: Optional[int]
    logical_expert_id: Optional[int]
    target_local_slot: Optional[int]  # for moe_expert placement into [E_local, ...]
    source_id: str
    record: ComponentRecord


@dataclasses.dataclass(frozen=True)
class ComponentMiss:
    """Unmatched component to be loaded via Tier 3 selective safetensors loader."""

    target_kind: str
    global_layer_id: Optional[int]
    logical_expert_id: Optional[int]
    param_paths: Tuple[str, ...]
    nbytes: int


@dataclasses.dataclass(frozen=True)
class CompositeAssemblyPlan:
    """Result of Tier 1 matching across one or more source CompositeManifests."""

    hits: Tuple[ComponentHit, ...]
    misses: Tuple[ComponentMiss, ...]
    hit_bytes: int
    miss_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.hit_bytes + self.miss_bytes

    @property
    def reuse_ratio(self) -> float:
        return (self.hit_bytes / self.total_bytes) if self.total_bytes > 0 else 1.0

    @property
    def missed_param_paths(self) -> Tuple[str, ...]:
        out: List[str] = []
        for m in self.misses:
            out.extend(m.param_paths)
        return tuple(sorted(set(out)))


def plan_composite_assembly(
    *,
    target_spec: LoadSpec,
    target_model: nn.Module,
    available_manifests: Sequence[CompositeManifest],
    target_layer_id_offset: int = 0,
    target_expert_rows: Optional[Sequence[Sequence[int]]] = None,
    enable_dense_mlp_attn_tp: bool = False,
    dcp_replicate_q_proj: bool = False,
) -> CompositeAssemblyPlan:
    """Plan Tier 1 reuse for ``target_model`` under ``target_spec`` using
    ``available_manifests`` from any compatible checkpoint/quantization.

    Supports:
    - PP=1 <-> PP=2/4 arbitrary layer-range resharding (~100% hit)
    - Cross-EP / P<->D switching (e.g. TP=4/EP=4 -> TP=8/EP=8 with moe_tp=1):
      hits 100% of self-contained routed experts (~90% bytes) and isolates
      only the mismatched attention/embed/lm_head parameters into ``misses``.
    """
    eff = compute_effective_shard_key(
        target_spec,
        enable_dense_mlp_attn_tp=enable_dense_mlp_attn_tp,
        dcp_replicate_q_proj=dcp_replicate_q_proj,
    )
    target_reduced_fp8 = _detect_reduced_per_tensor_fp8_moe_scales(target_model)

    # Index compatible source components by (kind, global_layer_id, logical_expert_id, shard_sig)
    source_index: Dict[
        Tuple[str, Optional[int], Optional[int], str], Tuple[str, ComponentRecord]
    ] = {}
    for man in available_manifests:
        if (
            man.checkpoint_id != target_spec.checkpoint_id
            or man.model_arch != target_spec.model_arch
            or man.dtype != target_spec.dtype
            or man.quant_method != target_spec.quant_method
            or man.quant_config_hash != target_spec.quant_config_hash
            or man.device_capability != target_spec.device_capability
        ):
            continue
        for comp in man.components:
            source_index.setdefault(comp.key, (man.source_id, comp))

    # Classify target model parameters/buffers into required components
    raw_routed = getattr(target_model, "routed_experts_weights_of_layer", None)
    if raw_routed is not None and not isinstance(raw_routed, Mapping):
        if hasattr(raw_routed, "value"):
            raw_routed = raw_routed.value
    routed_ids: Dict[int, int] = {}
    if isinstance(raw_routed, Mapping):
        for lid, tlist in raw_routed.items():
            for t in tlist:
                if isinstance(t, torch.Tensor):
                    routed_ids[id(t)] = int(lid) + int(target_layer_id_offset)

    embed_paths: List[Tuple[str, int]] = []
    lm_head_paths: List[Tuple[str, int]] = []
    backbone_paths: Dict[int, List[Tuple[str, int]]] = {}
    routed_paths: Dict[int, List[Tuple[str, torch.Tensor]]] = {}

    named_all: List[Tuple[str, torch.Tensor]] = list(
        target_model.named_parameters(remove_duplicate=False)
    ) + list(target_model.named_buffers(remove_duplicate=False))

    for path, t in named_all:
        nbytes = t.numel() * t.element_size()
        if nbytes == 0:
            continue
        if id(t) in routed_ids:
            glid = routed_ids[id(t)]
            routed_paths.setdefault(glid, []).append((path, t))
            continue
        m_layer = _LAYER_PATH_RE.match(path)
        if m_layer:
            glid = int(m_layer.group(1)) + int(target_layer_id_offset)
            backbone_paths.setdefault(glid, []).append((path, nbytes))
        elif "embed_tokens" in path or path.startswith("embed"):
            embed_paths.append((path, nbytes))
        else:
            lm_head_paths.append((path, nbytes))

    hits: List[ComponentHit] = []
    misses: List[ComponentMiss] = []
    hit_bytes = 0
    miss_bytes = 0

    def _match_whole(
        kind: str, glid: Optional[int], sig: str, items: List[Tuple[str, int]]
    ) -> None:
        nonlocal hit_bytes, miss_bytes
        if not items:
            return
        total = sum(nb for _, nb in items)
        found = source_index.get((kind, glid, None, sig))
        if found is not None:
            src_id, rec = found
            hits.append(
                ComponentHit(
                    target_kind=kind,
                    global_layer_id=glid,
                    logical_expert_id=None,
                    target_local_slot=None,
                    source_id=src_id,
                    record=rec,
                )
            )
            hit_bytes += total
        else:
            misses.append(
                ComponentMiss(
                    target_kind=kind,
                    global_layer_id=glid,
                    logical_expert_id=None,
                    param_paths=tuple(p for p, _ in items),
                    nbytes=total,
                )
            )
            miss_bytes += total

    _match_whole("embed", None, _embed_shard_sig(eff), embed_paths)
    _match_whole("lm_head", None, _lm_head_shard_sig(eff), lm_head_paths)
    bb_sig = _backbone_shard_sig(eff)
    for glid, items in sorted(backbone_paths.items()):
        _match_whole("layer_backbone", glid, bb_sig, items)

    # Match routed MoE experts
    _, ep_rank, _, _ = eff.moe_expert_shard
    moe_tp_sig = _moe_tp_shard_sig(eff)
    moe_bound_sig = _moe_bound_shard_sig(eff)

    for glid, rlist in sorted(routed_paths.items()):
        if target_reduced_fp8:
            items = [(p, t.numel() * t.element_size()) for p, t in rlist]
            _match_whole("moe_layer_bound", glid, moe_bound_sig, items)
            continue

        num_local = int(rlist[0][1].shape[0])
        if target_expert_rows is not None and glid < len(target_expert_rows):
            row = target_expert_rows[glid]
            start = ep_rank * num_local
            wanted_logical = [int(row[start + s]) for s in range(num_local)]
        else:
            wanted_logical = [ep_rank * num_local + s for s in range(num_local)]

        per_slot_bytes = sum(int(t[0].numel()) * t.element_size() for _, t in rlist)
        all_paths = tuple(p for p, _ in rlist)
        for local_slot, lid in enumerate(wanted_logical):
            found = source_index.get(("moe_expert", glid, lid, moe_tp_sig))
            if found is not None:
                src_id, rec = found
                hits.append(
                    ComponentHit(
                        target_kind="moe_expert",
                        global_layer_id=glid,
                        logical_expert_id=lid,
                        target_local_slot=local_slot,
                        source_id=src_id,
                        record=rec,
                    )
                )
                hit_bytes += per_slot_bytes
            else:
                misses.append(
                    ComponentMiss(
                        target_kind="moe_expert",
                        global_layer_id=glid,
                        logical_expert_id=lid,
                        param_paths=all_paths,
                        nbytes=per_slot_bytes,
                    )
                )
                miss_bytes += per_slot_bytes

    return CompositeAssemblyPlan(
        hits=tuple(hits),
        misses=tuple(misses),
        hit_bytes=hit_bytes,
        miss_bytes=miss_bytes,
    )


def _tensor_view_from_u8(
    storage_u8: torch.Tensor, desc: TensorSliceDesc
) -> torch.Tensor:
    dtype = parse_dtype(desc.dtype)
    itemsize = dtype.itemsize
    if desc.byte_offset % itemsize != 0:
        raise ValueError(
            f"tensor {desc.param_path!r} byte_offset={desc.byte_offset} not aligned to {itemsize}"
        )
    return torch.empty(0, dtype=dtype, device=storage_u8.device).set_(
        storage_u8.untyped_storage(),
        desc.byte_offset // itemsize,
        list(desc.shape),
        list(desc.stride),
    )


def assemble_composite_model(
    *,
    target_model: nn.Module,
    plan: CompositeAssemblyPlan,
    read_storage_fn: Callable[[str, str], torch.Tensor],
    tier3_load_fn: Optional[Callable[[Tuple[str, ...]], None]] = None,
    layer_id_offset: int = 0,
) -> Dict[str, Any]:
    """Assemble ``target_model`` in place from Tier 1 ``plan.hits`` + Tier 3 ``plan.misses``.

    - Copies every hit component's tensors (mapping global layer IDs back to
      ``target_model``'s local layer index ``glid - layer_id_offset`` for PP!).
    - For ``moe_expert`` hits, writes each logical expert's slice directly into
      ``target_param[hit.target_local_slot]`` so the target's packed expert
      tensor stays contiguous for Triton/FlashInfer kernels.
    - Invokes ``tier3_load_fn(plan.missed_param_paths)`` for ONLY the missed
      submodules (e.g. ~10% Attention/Embed/LM-Head on P<->D switch).
    """
    params_and_bufs: Dict[str, torch.Tensor] = {}
    for p, t in target_model.named_parameters(remove_duplicate=False):
        params_and_bufs[p] = t
    for p, t in target_model.named_buffers(remove_duplicate=False):
        params_and_bufs[p] = t

    def _resolve_target_path(src_path: str, glid: Optional[int]) -> str:
        # Always remap layer paths via global_layer_id - layer_id_offset first
        # so PP=2 Stage 1's local "layers.0.*" maps to global "layers.2.*" on PP=1!
        if glid is not None:
            local_lid = glid - int(layer_id_offset)
            m = _LAYER_PATH_RE.match(src_path)
            if m:
                suffix = m.group(2)
                for prefix in ("model.layers.", "layers."):
                    cand = f"{prefix}{local_lid}.{suffix}"
                    if cand in params_and_bufs:
                        return cand
        if src_path in params_and_bufs:
            return src_path
        raise KeyError(
            f"cannot map source param {src_path!r} (glid={glid}, offset={layer_id_offset}) "
            "to target_model"
        )

    copied_hits = 0
    with torch.no_grad():
        for hit in plan.hits:
            for tdesc in hit.record.tensors:
                st_u8 = read_storage_fn(hit.source_id, tdesc.storage_name)
                src_view = _tensor_view_from_u8(st_u8, tdesc)
                target_path = _resolve_target_path(tdesc.param_path, hit.global_layer_id)
                dst_t = params_and_bufs[target_path]
                if hit.target_kind == "moe_expert":
                    assert hit.target_local_slot is not None
                    dst_t[hit.target_local_slot].copy_(src_view.to(dst_t.device))
                else:
                    dst_t.copy_(src_view.to(dst_t.device))
            copied_hits += 1

    if plan.misses:
        if tier3_load_fn is None:
            raise RuntimeError(
                f"CompositeAssemblyPlan has {len(plan.misses)} missed components "
                f"({plan.miss_bytes} bytes) but no tier3_load_fn was supplied"
            )
        tier3_load_fn(plan.missed_param_paths)

    return {
        "hit_components": copied_hits,
        "miss_components": len(plan.misses),
        "hit_bytes": plan.hit_bytes,
        "miss_bytes": plan.miss_bytes,
        "reuse_ratio": plan.reuse_ratio,
    }


# ---------------------------------------------------------------------------
# Tier 3: Index-level selective safetensors loader (reads only ~10% missed keys)
# ---------------------------------------------------------------------------

_AUX_SCALE_SUFFIXES = (
    ".weight_scale_inv",
    ".weight_scale",
    ".input_scale",
    ".scale_inv",
    ".scales",
    ".qzeros",
    ".g_idx",
)


@dataclasses.dataclass(frozen=True)
class SelectiveSafetensorsPlan:
    """Minimal safetensors shards + keys needed for Tier 3 missed submodules."""

    checkpoint_dir: str
    selected_keys: Tuple[str, ...]
    shard_to_keys: Dict[str, Tuple[str, ...]]
    total_index_keys: int
    total_index_shards: int

    @property
    def skipped_shard_count(self) -> int:
        return self.total_index_shards - len(self.shard_to_keys)


def _key_matches_requested(
    ckpt_key: str,
    requested_exact: Set[str],
    requested_prefixes: Tuple[str, ...],
) -> bool:
    if ckpt_key in requested_exact:
        return True
    for pref in requested_prefixes:
        if ckpt_key.startswith(pref):
            return True
    # Also include quantization scale sidecars for any requested weight key
    for sfx in _AUX_SCALE_SUFFIXES:
        if ckpt_key.endswith(sfx):
            stem = ckpt_key[: -len(sfx)]
            if f"{stem}.weight" in requested_exact or stem in requested_exact:
                return True
    return False


def plan_safetensors_selective_load(
    checkpoint_dir: str,
    *,
    requested_keys: Sequence[str] = (),
    requested_prefixes: Sequence[str] = (),
    tied_key_map: Optional[Mapping[str, str]] = None,
) -> SelectiveSafetensorsPlan:
    """Read ``model.safetensors.index.json`` (or inspect single-file header)
    BEFORE opening/prefetching any shard weights, returning ONLY the minimal
    shard files and keys required for the Tier 3 missed submodules."""
    req_exact: Set[str] = set(requested_keys)
    # Pull in tied source keys (e.g. lm_head.weight -> model.embed_tokens.weight)
    if tied_key_map:
        for dst_k, src_k in tied_key_map.items():
            if dst_k in req_exact:
                req_exact.add(src_k)
    req_prefs = tuple(requested_prefixes)

    index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map: Dict[str, str] = json.load(f).get("weight_map", {})
    else:
        single = os.path.join(checkpoint_dir, "model.safetensors")
        if not os.path.isfile(single):
            raise FileNotFoundError(
                f"neither model.safetensors.index.json nor model.safetensors found in {checkpoint_dir!r}"
            )
        from safetensors import safe_open

        with safe_open(single, framework="pt", device="cpu") as sf:
            weight_map = {k: "model.safetensors" for k in sf.keys()}

    all_shards = set(weight_map.values())
    shard_buckets: Dict[str, List[str]] = {}
    selected: List[str] = []
    for ckpt_key, shard_name in sorted(weight_map.items()):
        if _key_matches_requested(ckpt_key, req_exact, req_prefs):
            selected.append(ckpt_key)
            shard_buckets.setdefault(shard_name, []).append(ckpt_key)

    return SelectiveSafetensorsPlan(
        checkpoint_dir=checkpoint_dir,
        selected_keys=tuple(selected),
        shard_to_keys={s: tuple(ks) for s, ks in sorted(shard_buckets.items())},
        total_index_keys=len(weight_map),
        total_index_shards=len(all_shards),
    )


class HostSafetensorsSliceCache:
    """Optional host-RAM cache of Tier 3 slices for sub-second repeated P<->D switches."""

    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, str], torch.Tensor] = {}

    def get(self, checkpoint_dir: str, key: str) -> Optional[torch.Tensor]:
        return self._cache.get((checkpoint_dir, key))

    def put(self, checkpoint_dir: str, key: str, tensor: torch.Tensor) -> None:
        self._cache[(checkpoint_dir, key)] = tensor.detach().cpu().contiguous()

    def __len__(self) -> int:
        return len(self._cache)


def selective_safetensors_weight_iterator(
    plan: SelectiveSafetensorsPlan,
    *,
    host_cache: Optional[HostSafetensorsSliceCache] = None,
    on_shard_open: Optional[Callable[[str], None]] = None,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yield ONLY ``(key, tensor)`` entries in ``plan.shard_to_keys``.

    Never opens any shard file whose keys were 100% satisfied by Tier 1!
    """
    from safetensors import safe_open

    for shard_name, keys in plan.shard_to_keys.items():
        uncached: List[str] = []
        for k in keys:
            if host_cache is not None:
                hit = host_cache.get(plan.checkpoint_dir, k)
                if hit is not None:
                    yield k, hit
                    continue
            uncached.append(k)
        if not uncached:
            continue
        shard_path = os.path.join(plan.checkpoint_dir, shard_name)
        if on_shard_open is not None:
            on_shard_open(shard_name)
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for k in uncached:
                t = sf.get_tensor(k)
                if host_cache is not None:
                    host_cache.put(plan.checkpoint_dir, k, t)
                yield k, t
