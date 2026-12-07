"""Kimi-K3.1 gfx950 DSA decode / verify prologue fusion (after vLLM #67847), behind
SGLANG_ENABLE_ROCM_K3_DSA_FUSED_PROLOGUE (default off).

Parts (SGLANG_ROCM_K3_DSA_FUSED_PROLOGUE_PARTS, default all):

- ``gemm``: one BF16 GEMM over ``[fused_qkv_a | wk | weights_proj | g_proj]`` (N = 3808
  at TP8) in place of three (qkv_a, the merged [wk | weights_proj] and the output gate).
  The four module weights become row views of the merged buffer, so the stock path reads
  the same values. The index key / head gate and the output gate are handed to the
  indexer and the gated o_proj of the same layer forward.
- ``index``: the index key LayerNorm, the index-K store (FP8 or MXFP4 pages) and the
  query quant + head-gate weights in one launch (``index_qk_prep_fp8/fp4``).
- ``kv``: the fp8_ds_mla KV store (tile quant + DCP-owner scatter) in one launch. The
  pool takes it for Kimi-K3.1's fp8_ds_mla rows only (power-of-two tile scales,
  ``kv_scale_ue8m0``), prefill writes included, writing the bytes the stock write does.

Every part declines (stock path) outside the shapes it mirrors; the decision depends
only on module setup and the forward mode, which all ranks share.
"""

from __future__ import annotations

import functools
import logging
from types import SimpleNamespace
from typing import Optional, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported, print_info_once

logger = logging.getLogger(__name__)

_is_gfx95 = is_gfx95_supported()
PARTS = ("gemm", "index", "kv")


@functools.lru_cache(maxsize=1)
def enabled_parts() -> frozenset:
    """The prologue parts this process runs (empty when the switch is off or not gfx950)."""
    if not (_is_gfx95 and envs.SGLANG_ENABLE_ROCM_K3_DSA_FUSED_PROLOGUE.get()):
        return frozenset()
    raw = envs.SGLANG_ROCM_K3_DSA_FUSED_PROLOGUE_PARTS.get() or ""
    parts = frozenset(p.strip() for p in raw.split(",") if p.strip())
    unknown = parts - set(PARTS)
    if unknown or not parts:
        raise ValueError(
            f"SGLANG_ROCM_K3_DSA_FUSED_PROLOGUE_PARTS={raw!r}: "
            + (f"unknown {sorted(unknown)}; " if unknown else "no part given; ")
            + f"choose one or more of {PARTS}, or unset "
            "SGLANG_ENABLE_ROCM_K3_DSA_FUSED_PROLOGUE to run none"
        )
    return parts


def part_enabled(part: str) -> bool:
    return part in enabled_parts()


# ---- gemm: the merged projection front


def _bf16_weight(module) -> Optional[torch.Tensor]:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if not isinstance(module.quant_method, UnquantizedLinearMethod):
        return None
    weight = module.weight
    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        return None
    return weight


class DsaFront(msgspec.Struct, frozen=True):
    """The merged prologue GEMM of one DSA layer and its output split."""

    weight: torch.Tensor
    # (qkv_a, index key, index head gate, output gate) widths
    split: Tuple[int, ...]


def merge_front_weights(attn) -> Optional[DsaFront]:
    """Post-load, before graph capture: ``attn``'s merged front, or None when the layer
    cannot take it. Re-points the four module weights to row views of the buffer.

    Declines when LoRA is enabled: adapters wrap these modules after this runs, and the
    merged GEMM would bypass their deltas (as the fused prologue declines a LoRA-wrapped
    weights_proj)."""
    from sglang.srt.layers.utils.common import bind_or_assign
    from sglang.srt.runtime_context import get_lora

    if not part_enabled("gemm") or get_lora().enable_lora or get_lora().lora_paths:
        return None
    indexer = attn.indexer
    prologue = None if indexer is None else indexer.rocm_nope_prologue
    if prologue is None or not attn.use_output_gate:
        return None
    mods = [
        attn.fused_qkv_a_proj_with_mqa,
        indexer.wk,
        indexer.weights_proj,
        attn.g_proj,
    ]
    # the merged GEMM has no bias: a module with one keeps the stock GEMMs
    if any(m.bias is not None for m in mods):
        return None
    weights = [_bf16_weight(m) for m in mods]
    if any(w is None for w in weights) or len({w.shape[1] for w in weights}) != 1:
        return None
    sizes = tuple(w.shape[0] for w in weights)
    if sizes[1] != indexer.head_dim or sizes[2] != indexer.n_heads:
        return None
    previous = attn.dsa_front.weight if attn.dsa_front is not None else None
    merged = bind_or_assign(
        previous, torch.cat([w.data for w in weights], dim=0).contiguous()
    )
    off = 0
    for mod, n in zip(mods, sizes):
        mod.weight.data = merged[off : off + n]
        off += n
    # the stock [wk | weights_proj] GEMM keeps its own (now aliased) rows
    if prologue.k_gate_weight is not None:
        prologue.k_gate_weight = merged[sizes[0] : sizes[0] + sizes[1] + sizes[2]]
    print_info_once(
        f"DSA fused prologue: merged [qkv_a | wk | weights_proj | g_proj] GEMM, "
        f"N={merged.shape[0]} K={merged.shape[1]}"
    )
    return DsaFront(merged, sizes)


def front_applies(attn, hidden_states, forward_batch) -> bool:
    """Whether this forward takes the merged front: only where the indexer then runs
    RocmNoPEPrologue (RocmNoPEPrologue.applies: decode / target verify, outside
    piecewise / breakable graphs, no CP; LoRA declined at merge), so the key and gate
    are not computed twice."""
    from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
        _is_in_piecewise_or_breakable_cuda_graph,
    )
    from sglang.srt.layers.cp.utils import is_cp_active

    mode = forward_batch.forward_mode
    return (
        attn.dsa_front is not None
        and isinstance(hidden_states, torch.Tensor)
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.ndim == 2
        and (mode.is_decode_or_idle() or mode.is_target_verify())
        and attn.__dict__.get("_mono_pre") is None
        and not is_cp_active(forward_batch)
        and not _is_in_piecewise_or_breakable_cuda_graph()
    )


def run_front(attn, hidden_states: torch.Tensor) -> torch.Tensor:
    """The merged GEMM: returns the qkv_a latent and hands the index key / gate to the
    indexer prologue and the output gate to the gated o_proj (consumed this forward)."""
    front = attn.dsa_front
    # qkv_a's own unquantized route (AITER tgemm / hipBLASLt), as the stock GEMMs take
    out = attn.fused_qkv_a_proj_with_mqa.quant_method.apply(
        SimpleNamespace(weight=front.weight), hidden_states
    )
    qkv, key, head_gate, out_gate = out.split(front.split, dim=-1)
    attn.indexer.rocm_nope_prologue.front_key_gate = (key, head_gate)
    attn.front_output_gate = out_gate
    return qkv


def clear_front(attn) -> None:
    """Drop what run_front handed over and nobody consumed (a skipped indexer)."""
    attn.front_output_gate = None
    if attn.indexer is not None and attn.indexer.rocm_nope_prologue is not None:
        attn.indexer.rocm_nope_prologue.front_key_gate = None


# ---- index: LayerNorm + index-K store + query quant + head gate


def _key_norm_params(indexer):
    from sglang.srt.layers.layernorm import LayerNorm

    kn = indexer.k_norm
    if not (
        isinstance(kn, LayerNorm)
        and kn.elementwise_affine
        and kn.use_bias
        and kn.weight.dtype == torch.float32
        and kn.bias.dtype == torch.float32
    ):
        return None
    return kn.weight, kn.bias, kn.variance_epsilon


class IndexLayer(msgspec.Struct, frozen=True):
    """What index_qk_prep needs of one indexer layer, fixed after load."""

    norm_weight: torch.Tensor
    norm_bias: torch.Tensor
    eps: float
    n_heads: int
    softmax_scale: float
    fp4: bool
    scale_fmt: Optional[str]
    preshuffle: bool


def index_layer(indexer) -> Optional[IndexLayer]:
    """The static half of index_qk_prep's decision, computed once per layer (the
    RocmNoPEPrologue keeps it); None declines for good."""
    from sglang.srt.layers.attention.dsa import dsa_indexer as stock

    norm = _key_norm_params(indexer)
    fp4 = indexer.fp4_index_k
    if (
        norm is None
        or not stock._use_aiter
        or indexer.head_dim != 128
        or (not fp4 and indexer.block_size != 128)
    ):
        return None
    weight, bias, eps = norm
    return IndexLayer(
        norm_weight=weight,
        norm_bias=bias,
        eps=eps,
        n_heads=indexer.n_heads,
        softmax_scale=indexer.softmax_scale,
        fp4=fp4,
        scale_fmt=indexer.scale_fmt,
        preshuffle=stock._use_aiter_preshuffle,
    )


def index_qk_prep(layer: IndexLayer, forward_batch, layer_id: int, query, gate, key):
    """(query, weights) as RocmNoPEPrologue.forward returns them, with the key stored;
    None declines (nothing was written)."""
    from sglang.kernels.ops.attention.dsa import dsa_prologue_hip as kernels

    plan = index_qk_prep_plan(layer, forward_batch, layer_id, query, gate, key)
    if plan is None:
        return None
    if layer.fp4:
        return kernels.index_qk_prep_fp4(**plan)
    return kernels.index_qk_prep_fp8(**plan)


def index_qk_prep_plan(
    layer: IndexLayer, forward_batch, layer_id: int, query, gate, key
) -> Optional[dict]:
    """kwargs of index_qk_prep_fp4 / index_qk_prep_fp8 once the stock store's pool hook
    has run; None declines before it."""
    from sglang.srt.layers.attention.dsa import dsa_indexer as stock
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    mode = forward_batch.forward_mode
    # decode / target verify only (prefill and context parallelism keep the stock path)
    if not (mode.is_decode_or_idle() or mode.is_target_verify()) or is_cp_active(
        forward_batch
    ):
        return None
    if (
        forward_batch.out_cache_loc.shape[0] != key.shape[0]
        or key.dtype != torch.bfloat16
        or key.ndim != 2
        or key.stride(-1) != 1
        or query.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or gate.stride(-1) != 1
    ):
        return None
    pool = get_token_to_kv_pool()
    if isinstance(pool, LayerSplitDSATokenToKVPool):
        return None
    # the FP4 key store addresses 64-slot pages; the FP8 store 16-slot tiles
    page = pool.index_page_size
    if (page != 64) if layer.fp4 else (page % 16):
        return None
    # the stock store's own pool hook check (not every DSA pool has one; layer-split
    # pools, the only ones owning a subset of layers, declined above)
    if hasattr(pool, "invalidate_index_buffer_for_layer"):
        pool.invalidate_index_buffer_for_layer(layer_id)
    dcp_size, dcp_rank = stock._index_k_dcp()
    common = dict(
        query=query.view(-1, layer.n_heads, 128),
        gate=gate,
        softmax_scale=layer.softmax_scale,
        key=key,
        norm_weight=layer.norm_weight,
        norm_bias=layer.norm_bias,
        eps=layer.eps,
        loc=forward_batch.out_cache_loc.contiguous(),
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
    )
    if layer.fp4:
        payload, scale = pool.get_index_k_fp4_buffers(layer_id)
        return dict(payload=payload, scale=scale, **common)
    return dict(
        scale_fmt=layer.scale_fmt,
        index_k_cache=pool.get_index_k_with_scale_buffer(layer_id=layer_id),
        page_size=pool.index_page_size,
        preshuffle=layer.preshuffle,
        **common,
    )


# ---- kv: fp8_ds_mla quant + scatter


def fp8_ds_mla_store(pool, dst_buffer, loc, cache_k_nope, cache_k_rope) -> bool:
    """The pool's dsa_kv_cache_store_fp8 write in one launch; False declines. The pool
    calls it only with the kv part on (MLATokenToKVPool._fused_dsa_kv_store)."""
    from sglang.kernels.ops.attention.dsa import dsa_prologue_hip as kernels

    plan = fp8_ds_mla_store_plan(pool, dst_buffer, loc, cache_k_nope, cache_k_rope)
    if plan is None:
        return False
    kernels.fp8_ds_mla_store(
        plan["kv_buffer"],
        plan["loc"],
        plan["k_nope"],
        plan["k_rope"],
        scale_ue8m0=plan["scale_ue8m0"],
        dcp_size=plan["dcp_size"],
        dcp_rank=plan["dcp_rank"],
    )
    return True


def fp8_ds_mla_store_plan(
    pool, dst_buffer, loc, cache_k_nope, cache_k_rope
) -> Optional[dict]:
    """The arguments of the one-launch fp8_ds_mla write of this pool write (kv_buffer,
    loc, k_nope, k_rope, scale_ue8m0, dcp_size, dcp_rank); None declines."""
    from sglang.kernels.ops.kvcache.paged_rows import paged_layout
    from sglang.srt.runtime_context import get_parallel

    nope_dim = cache_k_nope.shape[-1]
    rope_dim = 0 if cache_k_rope is None else cache_k_rope.shape[-1]
    if (
        cache_k_nope.dtype != torch.bfloat16
        or cache_k_nope.stride(-1) != 1
        or nope_dim % 128
        or rope_dim not in (0, 64)
        or (
            rope_dim
            and (cache_k_rope.dtype != torch.bfloat16 or cache_k_rope.stride(-1) != 1)
        )
        or (cache_k_nope.ndim == 3 and cache_k_nope.shape[1] != 1)
        or paged_layout(dst_buffer) is not None
        or dst_buffer.stride(-1) != 1
        or loc.numel() != cache_k_nope.shape[0]
    ):
        return None
    # the pool's own owner rule and reserved slot (0), as its stock scatter takes them
    dcp_size = pool._write_loc_dcp_span
    dcp_rank = get_parallel().attn_dcp_rank if dcp_size > 1 else 0
    return dict(
        kv_buffer=dst_buffer,
        loc=loc.contiguous(),
        k_nope=cache_k_nope,
        k_rope=cache_k_rope,
        scale_ue8m0=pool.kv_scale_ue8m0,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
    )
