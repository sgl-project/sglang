# SPDX-License-Identifier: Apache-2.0
"""Phase 3 prototype: Cross-parallelism weight reuse and switching (Tier 0 / Tier 1 / Tier 3).

Implements the audited three-tier specification (with R1 audit fixes):
- **Tier 0 (`EffectiveShardKey` & `tier0_content_digest`)**: decouples pure-replica
  ``dp_size`` from snapshot identity while preserving all 6 actual effective
  submodule shard coordinates (``embed``, ``lm_head``, ``attn_q``, ``attn_kv``,
  ``dense_mlp``, ``moe_expert``) plus ``dcp_size`` and model-specific embedding
  replication overrides (Qwen3.5 replicated embedding vs DeepSeek attn_DP/CP).
- **Tier 1 (`CompositeManifest` & `plan_composite_assembly` / `assemble_composite_model`)**:
  global-namespace component decomposition matching routed experts by storage
  span + view slice (supporting DeepSeek ``x.data[:n]`` and Qwen3-MoE ``x.data``
  while preserving fused shared expert tails), verifying exact per-tensor
  ``(global_path, shape, dtype)`` coverage (never silently dropping ``model.norm``
  on PP merges), binding ``weight_files`` / ``snapshot_version`` / backend packing
  digests, and binding static per-tensor FP8 reduced scales together with ordered
  local expert placement into ``moe_layer_bound``.
- **Tier 3 (`plan_safetensors_selective_load` & `selective_safetensors_weight_iterator`)**:
  reads ``model.safetensors.index.json`` BEFORE opening any shard file, expands
  fused runtime projections (e.g. ``qkv_proj`` -> ``q/k/v_proj``) and tied keys
  even under prefix queries, matches prefixes strictly on dot segment boundaries
  (``model.layers.1`` never matches ``model.layers.10``), pulls ModelOpt FP4
  ``.weight_scale_2`` & FP8 scale sidecars, verifies non-empty resolution, and
  keys ``HostSafetensorsSliceCache`` by ``(checkpoint_dir, weight_files_digest, key)``.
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
    """Actual effective sharding coordinates of the 6 weight submodule classes."""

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
    dcp_size: int = 1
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
            "dcp_size": self.dcp_size,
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
    dcp_size: int = 1,
    embed_tp_size_override: Optional[int] = None,
) -> EffectiveShardKey:
    """Compute the 6 effective submodule shard coordinates from ``spec``.

    Pure-replica ``spec.dp_size`` (when ``attn_dp_size == 1`` and
    ``moe_dp_size == 1`` and ``not enable_dp_lm_head``) does NOT appear in the
    returned key, so ``DP=1 <-> DP=2/4/8`` produce identical Tier 0 keys.
    Model-specific overrides (e.g. ``embed_tp_size_override=1`` for Qwen3.5
    replicated embeddings under attn_DP, or ``dcp_size > 1``) are preserved.
    """
    tp = int(spec.tp_size)
    tp_r = int(spec.tp_rank)
    attn_dp = max(1, int(spec.attn_dp_size))
    attn_cp = max(1, int(spec.attn_cp_size))
    ep = max(1, int(spec.ep_size))
    moe_dp = max(1, int(spec.moe_dp_size))
    dcp = max(1, int(dcp_size))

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

    if embed_tp_size_override is not None:
        ew = max(1, int(embed_tp_size_override))
        embed_shard = (ew, tp_r % ew)
    elif attn_dp > 1:
        embed_shard = (attn_tp, attn_tp_r)
    else:
        embed_shard = (tp, tp_r)

    if spec.enable_dp_lm_head:
        lm_head_shard = (attn_tp, attn_tp_r)
    else:
        lm_head_shard = (tp, tp_r)

    # Under DCP > 1, K/V heads replicate across each contiguous block of dcp ranks
    # (linear.py:103: kv_rank = attn_tp_rank // dcp, e.g. TP=4, DCP=2, rank=1 -> 0).
    kv_tp = max(1, attn_tp // dcp) if dcp > 1 and attn_tp % dcp == 0 else attn_tp
    attn_kv_shard = (kv_tp, attn_tp_r // dcp if dcp > 1 and attn_tp % dcp == 0 else attn_tp_r)
    attn_q_shard = (attn_tp, attn_tp_r)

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
        dcp_size=dcp,
        dcp_replicate_q_proj=bool(dcp_replicate_q_proj),
        enable_dense_mlp_attn_tp=bool(enable_dense_mlp_attn_tp),
    )


_TIER0_EXCLUDED_FIELDS = frozenset(
    {
        "dp_size",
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
    dcp_size: int = 1,
    embed_tp_size_override: Optional[int] = None,
) -> str:
    """Compute the Tier 0 content-sharding digest for ``spec``."""
    raw = msgspec.to_builtins(spec)
    for field_name in _TIER0_EXCLUDED_FIELDS:
        raw.pop(field_name, None)
    eff = compute_effective_shard_key(
        spec,
        enable_dense_mlp_attn_tp=enable_dense_mlp_attn_tp,
        dcp_replicate_q_proj=dcp_replicate_q_proj,
        dcp_size=dcp_size,
        embed_tp_size_override=embed_tp_size_override,
    )
    raw["_effective_shard"] = eff.with_ranks() if include_rank else eff.without_ranks()
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def is_tier0_pure_replica_dp_eligible(spec: LoadSpec) -> bool:
    """True when ``spec`` is eligible for online Tier 0 pure-replica DP aliasing.

    Explicitly requires ``attn_dp_size == 1``, ``moe_dp_size == 1``,
    ``not enable_dp_lm_head``, AND ``dcp_size == 1`` (when runtime parallel
    context is published) so distinct DCP layouts can never collide on Tier 0.
    """
    if (
        spec.attn_dp_size != 1
        or spec.moe_dp_size != 1
        or spec.enable_dp_lm_head
    ):
        return False
    try:
        from sglang.srt.runtime_context import get_parallel

        dcp_size = int(getattr(get_parallel(), "dcp_size", 1))
    except (ValueError, RuntimeError):
        dcp_size = 1
    return dcp_size == 1


def is_tier0_compatible(
    src_spec: LoadSpec,
    dst_spec: LoadSpec,
    *,
    enable_dense_mlp_attn_tp: bool = False,
    dcp_replicate_q_proj: bool = False,
    dcp_size: int = 1,
    embed_tp_size_override: Optional[int] = None,
) -> bool:
    """True when ``src_spec`` and ``dst_spec`` can share a snapshot 100% zero-copy on Tier 0."""
    return tier0_content_digest(
        src_spec,
        include_rank=True,
        enable_dense_mlp_attn_tp=enable_dense_mlp_attn_tp,
        dcp_replicate_q_proj=dcp_replicate_q_proj,
        dcp_size=dcp_size,
        embed_tp_size_override=embed_tp_size_override,
    ) == tier0_content_digest(
        dst_spec,
        include_rank=True,
        enable_dense_mlp_attn_tp=enable_dense_mlp_attn_tp,
        dcp_replicate_q_proj=dcp_replicate_q_proj,
        dcp_size=dcp_size,
        embed_tp_size_override=embed_tp_size_override,
    )


# ---------------------------------------------------------------------------
# Tier 1: Global-namespace CompositeManifest (PP resharding + 90% MoE P<->D reuse)
# ---------------------------------------------------------------------------

_LAYER_PATH_RE = re.compile(r"^(model\.layers|layers)\.(\d+)\.(.+)$")


def _canonical_global_path(path: str, layer_id_offset: int) -> Tuple[str, Optional[int]]:
    """Map a local parameter path to its canonical global path and global layer ID."""
    m = _LAYER_PATH_RE.match(path)
    if not m:
        return path, None
    prefix, lid_str, suffix = m.group(1), m.group(2), m.group(3)
    glid = int(lid_str) + int(layer_id_offset)
    return f"{prefix}.{glid}.{suffix}", glid


class TensorSliceDesc(msgspec.Struct, frozen=True, kw_only=True):
    """Address of one tensor (or single logical expert row) inside a source storage."""

    global_path: str
    storage_name: str
    byte_offset: int
    nbytes: int
    dtype: str
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]
    expert_row_index: Optional[int] = None


class ComponentRecord(msgspec.Struct, frozen=True, kw_only=True):
    """One globally addressed reusable weight component inside a CompositeManifest."""

    # kind: "embed" | "lm_head" | "layer_backbone" | "moe_expert" | "moe_layer_bound"
    kind: str
    global_layer_id: Optional[int] = None
    logical_expert_id: Optional[int] = None
    shard_sig: str
    module_prefixes: Tuple[str, ...]
    tensors: Tuple[TensorSliceDesc, ...]
    total_nbytes: int
    tied_to: Optional[str] = None

    @property
    def key(self) -> Tuple[str, Optional[int], Optional[int], str]:
        return (self.kind, self.global_layer_id, self.logical_expert_id, self.shard_sig)

    def tensor_signature_map(self) -> Dict[str, Tuple[Tuple[int, ...], str]]:
        return {t.global_path: (t.shape, t.dtype) for t in self.tensors}


class CompositeManifest(msgspec.Struct, frozen=True, kw_only=True):
    """Tier 1 component-level manifest bound to exact checkpoint version & packing."""

    source_id: str
    snapshot_version: str
    checkpoint_id: str
    weight_files: str
    model_arch: str
    dtype: str
    quant_method: str
    quant_config_hash: str
    device_capability: str
    # Backend/packing signature preventing reuse across incompatible weight packings
    packing_sig: str
    experts_self_contained: bool
    components: Tuple[ComponentRecord, ...]


def _spec_packing_sig(spec: LoadSpec, packing_digest: str = "") -> str:
    return json.dumps(
        {
            "dtype": spec.dtype,
            "moe_a2a": spec.moe_a2a_backend,
            "moe_runner": spec.moe_runner_backend,
            "fp4": spec.fp4_gemm_runner_backend,
            "fp8": spec.fp8_gemm_runner_backend,
            "bf16": spec.bf16_gemm_backend,
            "swap_ab": spec.flashinfer_cutedsl_swap_ab,
            "fp32_lm_head": spec.enable_fp32_lm_head,
            "lora": spec.enable_lora,
            "packing_digest": packing_digest,
        },
        sort_keys=True,
    )


_UNSET_TIED = object()


def _backbone_shard_sig(
    eff: EffectiveShardKey, *, full_tp: Optional[Tuple[int, int]] = None
) -> str:
    payload: Dict[str, Any] = {
        "q": eff.attn_q_shard,
        "kv": eff.attn_kv_shard,
        "mlp": eff.dense_mlp_shard,
        "dcp": eff.dcp_size,
        "dcp_rep_q": eff.dcp_replicate_q_proj,
    }
    if full_tp is not None:
        payload["full_tp"] = list(full_tp)
    return json.dumps(payload, sort_keys=True)


def _moe_tp_shard_sig(eff: EffectiveShardKey) -> str:
    _, _, moe_tp_size, moe_tp_rank = eff.moe_expert_shard
    return json.dumps({"moe_tp": [moe_tp_size, moe_tp_rank]}, sort_keys=True)


def _moe_bound_shard_sig(
    eff: EffectiveShardKey, ordered_local_logical_ids: Sequence[int]
) -> str:
    """Bind non-self-contained FP8 layers to BOTH their EP/TP coordinates AND
    the exact ordered logical expert IDs resident on this rank."""
    return json.dumps(
        {
            "moe_bound": list(eff.moe_expert_shard),
            "local_logical_ids": [int(v) for v in ordered_local_logical_ids],
        },
        sort_keys=True,
    )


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


def _discover_routed_views_by_storage(
    model: nn.Module, layer_id_offset: int
) -> Dict[int, List[Tuple[int, int, int, torch.Tensor]]]:
    """Index routed expert views by ``storage.data_ptr()`` (NOT Python ``id(t)``!)
    so DeepSeek's ``x.data[:n]`` slices and Qwen3-MoE's ``x.data`` views match
    their underlying registered ``nn.Parameter`` cleanly while keeping any
    fused-shared-expert tail outside ``[0:n]`` excluded from routed rows."""
    raw_routed = getattr(model, "routed_experts_weights_of_layer", None)
    if raw_routed is not None and not isinstance(raw_routed, Mapping):
        if hasattr(raw_routed, "value"):
            raw_routed = raw_routed.value
    by_storage_ptr: Dict[int, List[Tuple[int, int, int, torch.Tensor]]] = {}
    if isinstance(raw_routed, Mapping):
        for lid, tlist in raw_routed.items():
            glid = int(lid) + int(layer_id_offset)
            for t in tlist:
                if not isinstance(t, torch.Tensor) or t.dim() < 1:
                    continue
                st = t.untyped_storage()
                if st.nbytes() == 0:
                    continue
                t_start = st.data_ptr() + t.storage_offset() * t.element_size()
                by_storage_ptr.setdefault(st.data_ptr(), []).append(
                    (glid, t_start, t.shape[0], t)
                )
    return by_storage_ptr


def _iter_persistent_params_and_buffers(
    model: nn.Module,
) -> List[Tuple[str, torch.Tensor]]:
    """Return all named parameters plus ONLY persistent buffers (excluding
    construction-derived non-persistent buffers such as rotary ``cos_sin_cache``
    that do not exist in disk checkpoints)."""
    out: List[Tuple[str, torch.Tensor]] = list(
        model.named_parameters(remove_duplicate=False)
    )
    for mod_prefix, mod in model.named_modules():
        non_persistent = getattr(mod, "_non_persistent_buffers_set", ())
        for bname, buf in mod._buffers.items():
            if buf is None or bname in non_persistent:
                continue
            full = f"{mod_prefix}.{bname}" if mod_prefix else bname
            out.append((full, buf))
    return out


def _is_reduced_fp8_input_scale_path(path: str, tensor: torch.Tensor) -> bool:
    leaf = path.rsplit(".", 1)[-1]
    return leaf in ("w13_input_scale", "w2_input_scale") and tensor.numel() == 1


def export_composite_manifest(
    *,
    source_id: str,
    model: nn.Module,
    storages: Mapping[str, torch.Tensor],
    spec: LoadSpec,
    snapshot_version: str = "v0",
    packing_digest: str = "",
    layer_id_offset: int = 0,
    expert_rows: Optional[Sequence[Sequence[int]]] = None,
    enable_dense_mlp_attn_tp: bool = False,
    dcp_replicate_q_proj: bool = False,
    dcp_size: int = 1,
    embed_tp_size_override: Optional[int] = None,
) -> CompositeManifest:
    """Decompose ``model``'s exported ``storages`` into a Tier 1 ``CompositeManifest``.

    Matches routed expert views by underlying storage pointer + byte offset so
    real DeepSeek ``x.data[:n]`` slices and Qwen3-MoE ``x.data`` views are
    classified as routed experts (not backbone!).
    """
    eff = compute_effective_shard_key(
        spec,
        enable_dense_mlp_attn_tp=enable_dense_mlp_attn_tp,
        dcp_replicate_q_proj=dcp_replicate_q_proj,
        dcp_size=dcp_size,
        embed_tp_size_override=embed_tp_size_override,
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

    routed_by_ptr = _discover_routed_views_by_storage(model, layer_id_offset)

    embed_tensors: List[TensorSliceDesc] = []
    lm_head_tensors: List[TensorSliceDesc] = []
    backbone_by_layer: Dict[int, List[TensorSliceDesc]] = {}
    routed_by_layer: Dict[int, List[Tuple[str, torch.Tensor, str, int]]] = {}
    bound_scales_by_layer: Dict[int, List[TensorSliceDesc]] = {}

    embed_storage_ptrs: Dict[int, str] = {}
    lm_head_tied_to: Optional[str] = None

    named_all = _iter_persistent_params_and_buffers(model)

    for local_path, tensor in named_all:
        matched = _match_storage_span(tensor, spans)
        if matched is None:
            continue
        st_name, byte_off = matched
        gpath, glid = _canonical_global_path(local_path, layer_id_offset)

        # Match against routed_experts_weights_of_layer by storage pointer + byte start
        t_st = tensor.untyped_storage()
        t_start = t_st.data_ptr() + tensor.storage_offset() * tensor.element_size()
        routed_hit = None
        for r_glid, r_start, _, r_view in routed_by_ptr.get(t_st.data_ptr(), ()):
            if r_start == t_start and r_view.dtype == tensor.dtype:
                routed_hit = (r_glid, r_view)
                break
        if routed_hit is not None:
            r_glid, r_view = routed_hit
            # Use r_view (e.g. DeepSeek x.data[:n_routed]) so fused shared-expert
            # tail rows are never exported as routed experts!
            routed_by_layer.setdefault(r_glid, []).append(
                (gpath, r_view, st_name, byte_off)
            )
            # If tensor had extra fused-shared-expert tail rows beyond r_view.shape[0],
            # export that tail slice cleanly into layer_backbone!
            if tensor.dim() >= 1 and tensor.shape[0] > r_view.shape[0]:
                tail = tensor[r_view.shape[0] :]
                tail_off = byte_off + r_view.shape[0] * int(tensor.stride(0)) * tensor.element_size()
                backbone_by_layer.setdefault(r_glid, []).append(
                    TensorSliceDesc(
                        global_path=f"{gpath}#shared_tail",
                        storage_name=st_name,
                        byte_offset=tail_off,
                        nbytes=tail.numel() * tail.element_size(),
                        dtype=dtype_name(tail.dtype),
                        shape=tuple(int(v) for v in tail.shape),
                        stride=tuple(int(v) for v in tail.stride()),
                    )
                )
            continue

        desc = TensorSliceDesc(
            global_path=gpath,
            storage_name=st_name,
            byte_offset=byte_off,
            nbytes=tensor.numel() * tensor.element_size(),
            dtype=dtype_name(tensor.dtype),
            shape=tuple(int(v) for v in tensor.shape),
            stride=tuple(int(v) for v in tensor.stride()),
        )

        # Keep reduced static per-tensor FP8 input scales bound to moe_layer_bound
        if glid is not None and has_reduced_fp8 and _is_reduced_fp8_input_scale_path(local_path, tensor):
            bound_scales_by_layer.setdefault(glid, []).append(desc)
            continue

        if glid is not None:
            backbone_by_layer.setdefault(glid, []).append(desc)
        elif "embed_tokens" in gpath or gpath.startswith("embed"):
            embed_tensors.append(desc)
            embed_storage_ptrs[t_st.data_ptr()] = gpath
        else:
            if "lm_head" in gpath:
                if t_st.data_ptr() in embed_storage_ptrs:
                    lm_head_tied_to = embed_storage_ptrs[t_st.data_ptr()]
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
        model_cfg_src = getattr(model, "config", None)
        if lm_head_tied_to is None and (
            getattr(model_cfg_src, "tie_word_embeddings", False) is True
        ):
            lm_head_tied_to = "embed"
        components.append(
            ComponentRecord(
                kind="lm_head",
                global_layer_id=None,
                logical_expert_id=None,
                shard_sig=_lm_head_shard_sig(eff),
                module_prefixes=("lm_head", "model.norm", "norm"),
                tensors=tuple(lm_head_tensors),
                total_nbytes=sum(t.nbytes for t in lm_head_tensors),
                tied_to=lm_head_tied_to,
            )
        )

    bb_full_tp = (
        (spec.tp_size, spec.tp_rank)
        if spec.moe_dense_tp_size is not None and not enable_dense_mlp_attn_tp
        else None
    )
    bb_sig = _backbone_shard_sig(eff, full_tp=bb_full_tp)
    for glid, tlist in sorted(backbone_by_layer.items()):
        components.append(
            ComponentRecord(
                kind="layer_backbone",
                global_layer_id=glid,
                logical_expert_id=None,
                shard_sig=bb_sig,
                module_prefixes=(f"model.layers.{glid}", f"layers.{glid}"),
                tensors=tuple(tlist),
                total_nbytes=sum(t.nbytes for t in tlist),
            )
        )

    _, ep_rank, _, _ = eff.moe_expert_shard
    moe_tp_sig = _moe_tp_shard_sig(eff)

    for glid, rlist in sorted(routed_by_layer.items()):
        num_local = int(rlist[0][1].shape[0])
        if expert_rows is not None and glid < len(expert_rows):
            row = expert_rows[glid]
            start = ep_rank * num_local
            local_logical_ids = [int(row[start + s]) for s in range(num_local)]
        else:
            local_logical_ids = [ep_rank * num_local + s for s in range(num_local)]

        if not experts_self_contained:
            descs = [
                TensorSliceDesc(
                    global_path=gpath,
                    storage_name=st_name,
                    byte_offset=byte_off,
                    nbytes=t.numel() * t.element_size(),
                    dtype=dtype_name(t.dtype),
                    shape=tuple(int(v) for v in t.shape),
                    stride=tuple(int(v) for v in t.stride()),
                )
                for gpath, t, st_name, byte_off in rlist
            ]
            descs.extend(bound_scales_by_layer.get(glid, ()))
            components.append(
                ComponentRecord(
                    kind="moe_layer_bound",
                    global_layer_id=glid,
                    logical_expert_id=None,
                    shard_sig=_moe_bound_shard_sig(eff, local_logical_ids),
                    module_prefixes=tuple(sorted({d.global_path for d in descs})),
                    tensors=tuple(descs),
                    total_nbytes=sum(d.nbytes for d in descs),
                )
            )
            continue

        seen_logical: Set[int] = set()
        for local_slot, logical_id in enumerate(local_logical_ids):
            if logical_id in seen_logical:
                continue
            seen_logical.add(logical_id)
            per_expert_descs: List[TensorSliceDesc] = []
            for gpath, t, st_name, byte_off in rlist:
                row_stride_bytes = int(t.stride(0)) * t.element_size()
                row_shape = tuple(int(v) for v in t.shape[1:])
                row_stride = tuple(int(v) for v in t.stride()[1:])
                row_nbytes = int(t[local_slot].numel()) * t.element_size()
                per_expert_descs.append(
                    TensorSliceDesc(
                        global_path=gpath,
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
        snapshot_version=snapshot_version,
        checkpoint_id=spec.checkpoint_id,
        weight_files=spec.weight_files,
        model_arch=spec.model_arch,
        dtype=spec.dtype,
        quant_method=spec.quant_method,
        quant_config_hash=spec.quant_config_hash,
        device_capability=spec.device_capability,
        packing_sig=_spec_packing_sig(spec, packing_digest),
        experts_self_contained=experts_self_contained,
        components=tuple(components),
    )


@dataclasses.dataclass(frozen=True)
class ComponentHit:
    """Matched Tier 1 component from a source CompositeManifest."""

    target_kind: str
    global_layer_id: Optional[int]
    logical_expert_id: Optional[int]
    target_local_slot: Optional[int]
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
    target_snapshot_version: Optional[str] = None,
    target_packing_digest: str = "",
    target_layer_id_offset: int = 0,
    target_expert_rows: Optional[Sequence[Sequence[int]]] = None,
    enable_dense_mlp_attn_tp: bool = False,
    dcp_replicate_q_proj: bool = False,
    dcp_size: int = 1,
    embed_tp_size_override: Optional[int] = None,
) -> CompositeAssemblyPlan:
    """Plan Tier 1 reuse for ``target_model`` under ``target_spec``.

    Verifies exact ``(weight_files, packing_sig, snapshot_version)`` compatibility
    and per-tensor ``(global_path, shape, dtype)`` coverage so a partial stage
    record (e.g. PP stage 0 with ``lm_head`` but no ``model.norm``) can NEVER
    falsely satisfy a target requiring both!
    """
    eff = compute_effective_shard_key(
        target_spec,
        enable_dense_mlp_attn_tp=enable_dense_mlp_attn_tp,
        dcp_replicate_q_proj=dcp_replicate_q_proj,
        dcp_size=dcp_size,
        embed_tp_size_override=embed_tp_size_override,
    )
    want_packing_sig = _spec_packing_sig(target_spec, target_packing_digest)
    target_reduced_fp8 = _detect_reduced_per_tensor_fp8_moe_scales(target_model)

    # Collect ALL candidate records per component key (not just the first!) so
    # coverage check can pick the source that covers 100% of required paths.
    # Also refuse mixing components from distinct snapshot_versions when
    # target_snapshot_version is omitted.
    source_candidates: Dict[
        Tuple[str, Optional[int], Optional[int], str], List[Tuple[str, ComponentRecord]]
    ] = {}
    matched_versions: Set[str] = set()
    for man in available_manifests:
        if (
            man.checkpoint_id != target_spec.checkpoint_id
            or man.weight_files != target_spec.weight_files
            or man.model_arch != target_spec.model_arch
            or man.dtype != target_spec.dtype
            or man.quant_method != target_spec.quant_method
            or man.quant_config_hash != target_spec.quant_config_hash
            or man.device_capability != target_spec.device_capability
            or man.packing_sig != want_packing_sig
        ):
            continue
        if (
            target_snapshot_version is not None
            and man.snapshot_version != target_snapshot_version
        ):
            continue
        matched_versions.add(man.snapshot_version)
        for comp in man.components:
            source_candidates.setdefault(comp.key, []).append((man.source_id, comp))
    if target_snapshot_version is None and len(matched_versions) > 1:
        raise ValueError(
            f"available_manifests contains multiple snapshot versions {sorted(matched_versions)}; "
            "specify target_snapshot_version explicitly to prevent mixing weight versions"
        )

    routed_by_ptr = _discover_routed_views_by_storage(target_model, target_layer_id_offset)

    # Track exact required (global_path, shape, dtype, nbytes) per component
    embed_reqs: List[Tuple[str, Tuple[int, ...], str, int]] = []
    lm_head_reqs: List[Tuple[str, Tuple[int, ...], str, int]] = []
    backbone_reqs: Dict[int, List[Tuple[str, Tuple[int, ...], str, int]]] = {}
    routed_reqs: Dict[int, List[Tuple[str, torch.Tensor]]] = {}
    bound_scale_reqs: Dict[int, List[Tuple[str, Tuple[int, ...], str, int]]] = {}

    named_all = _iter_persistent_params_and_buffers(target_model)

    embed_ptrs: set[int] = set()
    target_lm_head_tied: Optional[str] = None
    for local_path, t in named_all:
        nbytes = t.numel() * t.element_size()
        if nbytes == 0:
            continue
        gpath, glid = _canonical_global_path(local_path, target_layer_id_offset)
        t_st = t.untyped_storage()
        t_start = t_st.data_ptr() + t.storage_offset() * t.element_size()
        routed_hit = None
        for r_glid, r_start, _, r_view in routed_by_ptr.get(t_st.data_ptr(), ()):
            if r_start == t_start and r_view.dtype == t.dtype:
                routed_hit = (r_glid, r_view)
                break
        if routed_hit is not None:
            r_glid, r_view = routed_hit
            routed_reqs.setdefault(r_glid, []).append((gpath, r_view))
            if t.dim() >= 1 and t.shape[0] > r_view.shape[0]:
                tail = t[r_view.shape[0] :]
                backbone_reqs.setdefault(r_glid, []).append(
                    (
                        f"{gpath}#shared_tail",
                        tuple(int(v) for v in tail.shape),
                        dtype_name(tail.dtype),
                        tail.numel() * tail.element_size(),
                    )
                )
            continue

        req = (gpath, tuple(int(v) for v in t.shape), dtype_name(t.dtype), nbytes)
        if glid is not None and target_reduced_fp8 and _is_reduced_fp8_input_scale_path(local_path, t):
            bound_scale_reqs.setdefault(glid, []).append(req)
            continue
        if glid is not None:
            backbone_reqs.setdefault(glid, []).append(req)
        elif "embed_tokens" in gpath or gpath.startswith("embed"):
            embed_reqs.append(req)
            embed_ptrs.add(t_st.data_ptr())
        else:
            lm_head_reqs.append(req)
            if "lm_head" in gpath and t_st.data_ptr() in embed_ptrs:
                target_lm_head_tied = "embed"

    hits: List[ComponentHit] = []
    misses: List[ComponentMiss] = []
    hit_bytes = 0
    miss_bytes = 0

    def _find_exact_covering_candidate(
        key: Tuple[str, Optional[int], Optional[int], str],
        required: List[Tuple[str, Tuple[int, ...], str, int]],
        *,
        require_tied_to: Any = _UNSET_TIED,
    ) -> Optional[Tuple[str, ComponentRecord]]:
        want_map = {gp: (sh, dt) for gp, sh, dt, _ in required}
        for src_id, rec in source_candidates.get(key, ()):
            if require_tied_to is not _UNSET_TIED and bool(rec.tied_to) != bool(
                require_tied_to
            ):
                continue
            have = rec.tensor_signature_map()
            if all(have.get(gp) == sig for gp, sig in want_map.items()):
                return src_id, rec
        return None

    def _match_whole(
        kind: str,
        glid: Optional[int],
        sig: str,
        required: List[Tuple[str, Tuple[int, ...], str, int]],
        *,
        require_tied_to: Any = _UNSET_TIED,
    ) -> None:
        nonlocal hit_bytes, miss_bytes
        if not required:
            return
        total = sum(nb for _, _, _, nb in required)
        found = _find_exact_covering_candidate(
            (kind, glid, None, sig), required, require_tied_to=require_tied_to
        )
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
                    param_paths=tuple(gp for gp, _, _, _ in required),
                    nbytes=total,
                )
            )
            miss_bytes += total

    # Distinguish tied vs untied lm_head: when the target model exposes
    # config.tie_word_embeddings OR holds both embed_tokens and lm_head on the
    # same rank, require exact tied_to equality so a tied-head daemon never
    # populates an untied target lm_head (while PP1 of a tied model still hits).
    model_cfg = getattr(target_model, "config", None)
    cfg_tied = getattr(model_cfg, "tie_word_embeddings", None)
    if target_lm_head_tied is None and cfg_tied is True:
        target_lm_head_tied = "embed"
    lm_head_require_tied = (
        target_lm_head_tied
        if (embed_ptrs or cfg_tied is not None)
        else _UNSET_TIED
    )

    _match_whole("embed", None, _embed_shard_sig(eff), embed_reqs)
    _match_whole(
        "lm_head",
        None,
        _lm_head_shard_sig(eff),
        lm_head_reqs,
        require_tied_to=lm_head_require_tied,
    )
    bb_full_tp = (
        (target_spec.tp_size, target_spec.tp_rank)
        if target_spec.moe_dense_tp_size is not None and not enable_dense_mlp_attn_tp
        else None
    )
    bb_sig = _backbone_shard_sig(eff, full_tp=bb_full_tp)
    for glid, reqs in sorted(backbone_reqs.items()):
        _match_whole("layer_backbone", glid, bb_sig, reqs)

    _, ep_rank, _, _ = eff.moe_expert_shard
    moe_tp_sig = _moe_tp_shard_sig(eff)

    for glid, rlist in sorted(routed_reqs.items()):
        num_local = int(rlist[0][1].shape[0])
        if target_expert_rows is not None and glid < len(target_expert_rows):
            row = target_expert_rows[glid]
            start = ep_rank * num_local
            wanted_logical = [int(row[start + s]) for s in range(num_local)]
        else:
            wanted_logical = [ep_rank * num_local + s for s in range(num_local)]

        if target_reduced_fp8:
            reqs = [
                (gp, tuple(int(v) for v in t.shape), dtype_name(t.dtype), t.numel() * t.element_size())
                for gp, t in rlist
            ]
            reqs.extend(bound_scale_reqs.get(glid, ()))
            _match_whole(
                "moe_layer_bound",
                glid,
                _moe_bound_shard_sig(eff, wanted_logical),
                reqs,
            )
            continue

        per_slot_reqs = [
            (
                gp,
                tuple(int(v) for v in t.shape[1:]),
                dtype_name(t.dtype),
                int(t[0].numel()) * t.element_size(),
            )
            for gp, t in rlist
        ]
        per_slot_bytes = sum(nb for _, _, _, nb in per_slot_reqs)
        all_paths = tuple(gp for gp, _ in rlist)
        for local_slot, lid in enumerate(wanted_logical):
            found = _find_exact_covering_candidate(
                ("moe_expert", glid, lid, moe_tp_sig), per_slot_reqs
            )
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
            f"tensor {desc.global_path!r} byte_offset={desc.byte_offset} not aligned to {itemsize}"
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
    tier3_misses_fn: Optional[Callable[[Tuple[ComponentMiss, ...]], None]] = None,
    post_load_fn: Optional[Callable[[nn.Module], None]] = None,
    run_post_load: bool = True,
    layer_id_offset: int = 0,
) -> Dict[str, Any]:
    """Assemble ``target_model`` in place from Tier 1 ``plan.hits`` + Tier 3 ``plan.misses``.

    After copying Tier 1 hits and filling Tier 3 misses, runs ``post_load_fn``
    (or ``target_model.post_load_weights()`` when ``run_post_load=True``) so
    derived non-parameter attributes such as DeepSeek MLA ``w_kc``/``w_vc`` are
    materialized before inference.
    """
    params_by_global: Dict[str, torch.Tensor] = {}
    routed_views_by_global: Dict[str, torch.Tensor] = {}
    routed_by_ptr = _discover_routed_views_by_storage(target_model, layer_id_offset)

    named_all = _iter_persistent_params_and_buffers(target_model)

    for local_path, t in named_all:
        gpath, _ = _canonical_global_path(local_path, layer_id_offset)
        params_by_global[gpath] = t
        t_st = t.untyped_storage()
        t_start = t_st.data_ptr() + t.storage_offset() * t.element_size()
        for _, r_start, _, r_view in routed_by_ptr.get(t_st.data_ptr(), ()):
            if r_start == t_start and r_view.dtype == t.dtype:
                routed_views_by_global[gpath] = r_view
                if t.dim() >= 1 and t.shape[0] > r_view.shape[0]:
                    params_by_global[f"{gpath}#shared_tail"] = t[r_view.shape[0] :]
                break

    copied_hits = 0
    written_embed_ptrs: set[int] = set()
    with torch.no_grad():
        for hit in plan.hits:
            for tdesc in hit.record.tensors:
                if tdesc.global_path not in params_by_global:
                    # Source record may hold extra tensors (e.g. PP=1 lm_head+norm when target only has lm_head)
                    continue
                if hit.target_kind == "moe_expert":
                    assert hit.target_local_slot is not None
                    st_u8 = read_storage_fn(hit.source_id, tdesc.storage_name)
                    src_view = _tensor_view_from_u8(st_u8, tdesc)
                    dst_routed = routed_views_by_global[tdesc.global_path]
                    dst_routed[hit.target_local_slot].copy_(src_view.to(dst_routed.device))
                else:
                    dst_t = params_by_global[tdesc.global_path]
                    dst_ptr = dst_t.untyped_storage().data_ptr()
                    # When embed_tokens and lm_head share storage on a tied
                    # target (e.g. PP2->PP1), never overwrite the embedding
                    # already written by the 'embed' hit with PP last stage's head!
                    if (
                        hit.target_kind == "lm_head"
                        and "lm_head" in tdesc.global_path
                        and dst_ptr in written_embed_ptrs
                    ):
                        continue
                    st_u8 = read_storage_fn(hit.source_id, tdesc.storage_name)
                    src_view = _tensor_view_from_u8(st_u8, tdesc)
                    dst_t.copy_(src_view.to(dst_t.device))
                    if hit.target_kind == "embed":
                        written_embed_ptrs.add(dst_ptr)
            copied_hits += 1

    if plan.misses:
        if tier3_misses_fn is not None:
            tier3_misses_fn(plan.misses)
        elif tier3_load_fn is not None:
            tier3_load_fn(plan.missed_param_paths)
        else:
            raise RuntimeError(
                f"CompositeAssemblyPlan has {len(plan.misses)} missed components "
                f"({plan.miss_bytes} bytes) but no tier3_load_fn/tier3_misses_fn was supplied"
            )

    post_load_ran = False
    if post_load_fn is not None:
        post_load_fn(target_model)
        post_load_ran = True
    elif run_post_load and callable(getattr(target_model, "post_load_weights", None)):
        target_model.post_load_weights()
        post_load_ran = True

    return {
        "hit_components": copied_hits,
        "miss_components": len(plan.misses),
        "hit_bytes": plan.hit_bytes,
        "miss_bytes": plan.miss_bytes,
        "reuse_ratio": plan.reuse_ratio,
        "post_load_ran": post_load_ran,
    }


# ---------------------------------------------------------------------------
# Tier 3: Index-level selective safetensors loader (reads only ~10% missed keys)
# ---------------------------------------------------------------------------

_AUX_SCALE_SUFFIXES = (
    ".weight_scale_inv",
    ".weight_scale_2",
    ".weight_scale",
    ".input_scale_2",
    ".input_scale",
    ".scale_inv",
    ".scales",
    ".k_scale",
    ".v_scale",
    ".qzeros",
    ".g_idx",
)

# Common runtime fused module names -> original checkpoint projection names
DEFAULT_PACKED_MODULES_MAPPING: Dict[str, Tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "fused_qkv_a_proj_with_mqa": ("q_a_proj", "kv_a_proj_with_mqa"),
}


@dataclasses.dataclass(frozen=True)
class SelectiveSafetensorsPlan:
    """Minimal safetensors shards + keys needed for Tier 3 missed submodules."""

    checkpoint_dir: str
    weight_files_digest: str
    selected_keys: Tuple[str, ...]
    shard_to_keys: Dict[str, Tuple[str, ...]]
    total_index_keys: int
    total_index_shards: int

    @property
    def skipped_shard_count(self) -> int:
        return self.total_index_shards - len(self.shard_to_keys)


def _segment_prefix_matches(key: str, prefix: str) -> bool:
    """Match on dot-segment boundaries so ``model.layers.1`` NEVER matches ``model.layers.10``."""
    clean = prefix.rstrip(".")
    return key == clean or key.startswith(clean + ".")


def _expand_packed_key(
    key: str, packed_mapping: Mapping[str, Sequence[str]]
) -> List[str]:
    out = [key]
    for packed_name, parts in packed_mapping.items():
        token = f".{packed_name}."
        if token in key:
            for part in parts:
                out.append(key.replace(token, f".{part}."))
        elif key.endswith(f".{packed_name}"):
            stem = key[: -len(packed_name)]
            for part in parts:
                out.append(f"{stem}{part}")
    return out


def _key_matches_requested(
    ckpt_key: str,
    requested_exact: Set[str],
    requested_prefixes: Tuple[str, ...],
) -> bool:
    if ckpt_key in requested_exact:
        return True
    for pref in requested_prefixes:
        if _segment_prefix_matches(ckpt_key, pref):
            return True
    for sfx in _AUX_SCALE_SUFFIXES:
        if ckpt_key.endswith(sfx):
            stem = ckpt_key[: -len(sfx)]
            if f"{stem}.weight" in requested_exact or stem in requested_exact:
                return True
            for pref in requested_prefixes:
                if _segment_prefix_matches(stem, pref):
                    return True
    return False


def expand_component_misses_to_ckpt_keys(
    misses: Sequence[ComponentMiss],
    *,
    packed_modules_mapping: Optional[Mapping[str, Sequence[str]]] = None,
    expert_key_templates: Sequence[str] = (
        "model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight",
        "model.layers.{layer}.mlp.experts.{expert}.up_proj.weight",
        "model.layers.{layer}.mlp.experts.{expert}.down_proj.weight",
    ),
) -> Tuple[Tuple[str, ...], List[Tuple[str, Tuple[Tuple[str, ...], ...]]]]:
    """Expand ``ComponentMiss`` records (preserving ``logical_expert_id``!) into
    checkpoint keys AND disjunctive-conjunctive requirement sets: each item is
    ``(label, alternatives)`` where satisfaction requires at least one alternative
    tuple to have **ALL** of its keys present in the index (e.g. either the packed
    ``qkv_proj.weight`` OR all three of ``q_proj``, ``k_proj``, ``v_proj``)."""
    packing = (
        DEFAULT_PACKED_MODULES_MAPPING
        if packed_modules_mapping is None
        else packed_modules_mapping
    )
    all_keys: List[str] = []
    groups: List[Tuple[str, Tuple[Tuple[str, ...], ...]]] = []
    for miss in misses:
        if (
            miss.target_kind == "moe_expert"
            and miss.global_layer_id is not None
            and miss.logical_expert_id is not None
        ):
            ekeys = tuple(
                tmpl.format(layer=miss.global_layer_id, expert=miss.logical_expert_id)
                for tmpl in expert_key_templates
            )
            all_keys.extend(ekeys)
            # ALL 3 projections (gate, up, down) of the missing expert are required!
            groups.append(
                (
                    f"moe_expert[L{miss.global_layer_id}:E{miss.logical_expert_id}]",
                    (ekeys,),
                )
            )
        else:
            for p in miss.param_paths:
                expanded = _expand_packed_key(p, packing)
                all_keys.extend(expanded)
                # Either the original key p itself exists, OR ALL unpacked sub-parts exist!
                alts: List[Tuple[str, ...]] = [(p,)]
                if len(expanded) > 1:
                    alts.append(tuple(expanded[1:]))
                groups.append((p, tuple(alts)))
    return tuple(sorted(set(all_keys))), groups


def plan_safetensors_selective_load(
    checkpoint_dir: str,
    *,
    requested_keys: Sequence[str] = (),
    requested_prefixes: Sequence[str] = (),
    component_misses: Optional[Sequence[ComponentMiss]] = None,
    tied_key_map: Optional[Mapping[str, str]] = None,
    packed_modules_mapping: Optional[Mapping[str, Sequence[str]]] = None,
    strict: bool = True,
) -> SelectiveSafetensorsPlan:
    """Read ``model.safetensors.index.json`` (or inspect single-file header)
    BEFORE opening/prefetching any shard weights, expanding fused runtime names,
    ``ComponentMiss`` logical expert IDs, tied sources, and scale sidecars.

    When ``strict=True``, verifies EVERY individual requested key/prefix/miss
    has EITHER its exact/tied key OR **ALL** required unpacked sub-projections
    present in the checkpoint index.
    """
    packing = (
        DEFAULT_PACKED_MODULES_MAPPING
        if packed_modules_mapping is None
        else packed_modules_mapping
    )
    req_exact: Set[str] = set()
    # Each entry: (label, tuple_of_conjunctive_alternatives)
    required_groups: List[Tuple[str, Tuple[Tuple[str, ...], ...]]] = []

    if component_misses:
        miss_keys, miss_groups = expand_component_misses_to_ckpt_keys(
            component_misses, packed_modules_mapping=packing
        )
        req_exact.update(miss_keys)
        required_groups.extend(miss_groups)

    for k in requested_keys:
        exp = _expand_packed_key(k, packing)
        req_exact.update(exp)
        alts: List[Tuple[str, ...]] = [(k,)]
        if len(exp) > 1:
            alts.append(tuple(exp[1:]))
        required_groups.append((k, tuple(alts)))
    req_prefs_list: List[str] = []
    for p in requested_prefixes:
        req_prefs_list.extend(_expand_packed_key(p, packing))
    req_prefs = tuple(sorted(set(req_prefs_list)))

    # Pull in tied source keys for BOTH exact AND prefix requests (e.g. "lm_head.")
    if tied_key_map:
        for dst_k, src_k in tied_key_map.items():
            if dst_k in req_exact or any(
                _segment_prefix_matches(dst_k, p) for p in req_prefs
            ):
                req_exact.add(src_k)
        updated_groups: List[Tuple[str, Tuple[Tuple[str, ...], ...]]] = []
        for label, alts in required_groups:
            extra_alts = list(alts)
            for alt in alts:
                if len(alt) == 1 and alt[0] in tied_key_map:
                    extra_alts.append((tied_key_map[alt[0]],))
            updated_groups.append((label, tuple(extra_alts)))
        required_groups = updated_groups

    index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "rb") as fb:
            raw_index = fb.read()
        weight_map: Dict[str, str] = json.loads(raw_index.decode("utf-8")).get(
            "weight_map", {}
        )
        # Include shard file stat (size + mtime_ns) in digest so overwriting a
        # shard with the same index JSON invalidates HostSafetensorsSliceCache!
        h = hashlib.sha256(raw_index)
        for sname in sorted(set(weight_map.values())):
            spath = os.path.join(checkpoint_dir, sname)
            if os.path.isfile(spath):
                st_s = os.stat(spath)
                h.update(f"|{sname}:{st_s.st_size}:{st_s.st_mtime_ns}".encode())
        weight_files_digest = h.hexdigest()
    else:
        single = os.path.join(checkpoint_dir, "model.safetensors")
        if not os.path.isfile(single):
            raise FileNotFoundError(
                f"neither model.safetensors.index.json nor model.safetensors found in {checkpoint_dir!r}"
            )
        from safetensors import safe_open

        st_stat = os.stat(single)
        weight_files_digest = hashlib.sha256(
            f"{st_stat.st_size}:{st_stat.st_mtime_ns}".encode()
        ).hexdigest()
        with safe_open(single, framework="pt", device="cpu") as sf:
            weight_map = {k: "model.safetensors" for k in sf.keys()}

    all_shards = set(weight_map.values())
    shard_buckets: Dict[str, List[str]] = {}
    selected: List[str] = []
    for ckpt_key, shard_name in sorted(weight_map.items()):
        if _key_matches_requested(ckpt_key, req_exact, req_prefs):
            selected.append(ckpt_key)
            shard_buckets.setdefault(shard_name, []).append(ckpt_key)

    selected_set = set(selected)
    if strict:
        unresolved: List[str] = []
        for label, alts in required_groups:
            if not any(all(k in selected_set for k in alt) for alt in alts):
                unresolved.append(label)
        for pref in requested_prefixes:
            pref_cands = _expand_packed_key(pref, packing)
            tied_srcs = [
                src_k
                for dst_k, src_k in (tied_key_map or {}).items()
                if any(_segment_prefix_matches(dst_k, pc) for pc in pref_cands)
            ]
            if not any(
                any(_segment_prefix_matches(sk, pc) for pc in pref_cands)
                for sk in selected_set
            ) and not any(ts in selected_set for ts in tied_srcs):
                unresolved.append(pref)
        if unresolved:
            raise ValueError(
                f"Tier 3 selective safetensors plan has unresolved target items in "
                f"{checkpoint_dir!r}: {unresolved[:5]}"
            )

    return SelectiveSafetensorsPlan(
        checkpoint_dir=checkpoint_dir,
        weight_files_digest=weight_files_digest,
        selected_keys=tuple(selected),
        shard_to_keys={s: tuple(ks) for s, ks in sorted(shard_buckets.items())},
        total_index_keys=len(weight_map),
        total_index_shards=len(all_shards),
    )


class HostSafetensorsSliceCache:
    """Host-RAM cache keyed by ``(checkpoint_dir, weight_files_digest, key)`` so
    in-place checkpoint updates never return stale tensors."""

    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, str, str], torch.Tensor] = {}

    def get(
        self, checkpoint_dir: str, weight_files_digest: str, key: str
    ) -> Optional[torch.Tensor]:
        return self._cache.get((checkpoint_dir, weight_files_digest, key))

    def put(
        self,
        checkpoint_dir: str,
        weight_files_digest: str,
        key: str,
        tensor: torch.Tensor,
    ) -> None:
        self._cache[(checkpoint_dir, weight_files_digest, key)] = (
            tensor.detach().cpu().contiguous()
        )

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
                hit = host_cache.get(plan.checkpoint_dir, plan.weight_files_digest, k)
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
                    host_cache.put(plan.checkpoint_dir, plan.weight_files_digest, k, t)
                yield k, t
