"""FP8 prefill on SM120 through FlashInfer's ``cute-dsl-prims`` backend.

Opt-in with ``SGLANG_FLASHINFER_SM120_FP8_PREFILL``. A routed extend batch
stores its new K/V into the FP8 KV cache as usual, gathers every request's
whole sequence (cached prefix + new tokens) from the cache into packed ragged
K/V, and runs one causal FP8 attention per layer. The kernel's causal mask is
bottom-right aligned, so the prefix needs no separate pass or LSE merge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence

import torch

if TYPE_CHECKING:
    from flashinfer import BatchPrefillWithRaggedKVCacheWrapper

    from sglang.srt.layers.radix_attention import RadixAttention

# Head dims compiled by cute-dsl-prims (flashinfer-ai/flashinfer#4714).
_SUPPORTED_HEAD_DIMS = (32, 64, 128, 256)
# Query rows per CTA in the cute-dsl-prims ragged kernel, which has no K/V split.
_Q_TILE_ROWS = 128
# Cost model behind prims_beats_fa2, fitted on an RTX PRO 5000 (110 SMs) over
# Qwen3.6 head shapes at TP1/2/4: prims runs its padded tile work at about
# 2.5x the rate FA2 runs the useful work, once its CTAs fill half the SMs.
_PRIMS_OVER_FA2_RATE = 2.5
_FULL_RATE_SM_FRACTION = 0.5


@dataclass(frozen=True)
class Sm120Fp8PrefillPlan:
    wrapper: BatchPrefillWithRaggedKVCacheWrapper
    # [sum(seq_lens)] int32 KV-pool token ids, each request's prefix then its
    # new tokens; the planned kv_indptr splits it per request.
    kv_indices: torch.Tensor
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int


def sm120_fp8_prefill_unsupported_reason(
    *,
    device_capability: tuple[int, int],
    kv_cache_dtype: torch.dtype,
    head_dim: int,
    v_head_dim: int,
    num_qo_heads: int,
    num_kv_heads: int,
    has_extra_wrappers: bool,
    uses_window_kv_pool: bool,
    uses_dequant_workspace: bool,
    is_dllm: bool,
    deterministic: bool,
) -> Optional[str]:
    """Why the backend cannot route prefill to cute-dsl-prims, or None if it can."""
    if device_capability != (12, 0):
        return f"needs compute capability 12.0, got {device_capability}"
    if kv_cache_dtype != torch.float8_e4m3fn or uses_dequant_workspace:
        return "needs an fp8_e4m3 KV cache"
    if head_dim != v_head_dim or head_dim not in _SUPPORTED_HEAD_DIMS:
        return f"head dims {head_dim}/{v_head_dim} are not supported"
    if num_qo_heads % num_kv_heads != 0:
        return f"{num_qo_heads} Q heads do not group over {num_kv_heads} KV heads"
    if has_extra_wrappers or uses_window_kv_pool:
        return "sliding-window and cross attention are not supported"
    if is_dllm:
        return "dLLM block attention is not supported"
    if deterministic:
        return "deterministic inference keeps the FA2 split schedule"
    return None


def layer_fits_sm120_fp8_prefill(
    layer: RadixAttention, plan: Sm120Fp8PrefillPlan
) -> bool:
    """Whether ``layer`` matches the compiled kernel; other layers use FA2."""
    return (
        layer.tp_q_head_num == plan.num_qo_heads
        and layer.tp_k_head_num == plan.num_kv_heads
        and layer.head_dim == plan.head_dim
        and layer.v_head_dim == plan.head_dim
        and layer.sliding_window_size < 0
        and not layer.logit_cap
    )


def prims_beats_fa2(
    *,
    extend_seq_lens_cpu: Sequence[int],
    seq_lens_cpu: Sequence[int],
    num_qo_heads: int,
    num_sms: int,
) -> bool:
    """Whether cute-dsl-prims is expected to run this extend batch faster than FA2.

    Each request's new tokens take ceil(n / 128) query tiles per Q head, and
    every tile walks the request's whole K/V. FA2 splits the K/V and packs GQA
    heads instead, so prims loses when short extends over long prefixes leave
    most tile rows empty (decodes in a mixed batch, small prefix-cache misses)
    or when a few tiles leave SMs idle.
    """
    if isinstance(seq_lens_cpu, torch.Tensor):
        seq_lens_cpu = seq_lens_cpu.tolist()
    useful = padded = num_q_tiles = 0
    for q_len, kv_len in zip(extend_seq_lens_cpu, seq_lens_cpu):
        tiles = math.ceil(q_len / _Q_TILE_ROWS)
        num_q_tiles += tiles
        useful += q_len * kv_len
        padded += tiles * _Q_TILE_ROWS * kv_len
    occupancy = min(
        1.0, num_q_tiles * num_qo_heads / (_FULL_RATE_SM_FRACTION * num_sms)
    )
    return useful * occupancy * _PRIMS_OVER_FA2_RATE >= padded > 0


def plan_sm120_fp8_prefill(
    wrapper: BatchPrefillWithRaggedKVCacheWrapper,
    *,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    extend_seq_lens_cpu: Sequence[int],
    seq_lens_cpu: Sequence[int],
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    o_dtype: torch.dtype,
) -> Sm120Fp8PrefillPlan:
    """Plan causal FP8 attention of each request's new tokens over its whole sequence.

    ``qo_indptr``/``kv_indptr``/``kv_indices`` are the device metadata the
    paged FA2 plan of the same batch built over full sequence lengths.
    """
    qo_indptr_cpu = _indptr_cpu(extend_seq_lens_cpu)
    kv_indptr_cpu = _indptr_cpu(seq_lens_cpu)
    # sm_scale is folded into q_scale per layer at run time.
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        causal=True,
        sm_scale=1.0,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=o_dtype,
        qo_indptr_cpu=qo_indptr_cpu,
        kv_indptr_cpu=kv_indptr_cpu,
    )
    return Sm120Fp8PrefillPlan(
        wrapper=wrapper,
        kv_indices=kv_indices[: int(kv_indptr_cpu[-1])],
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )


def run_sm120_fp8_prefill(
    plan: Sm120Fp8PrefillPlan,
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    sm_scale: float,
    k_scale: Optional[float],
    v_scale: Optional[float],
) -> torch.Tensor:
    """Attention output ``[num_tokens, num_qo_heads, head_dim]`` in ``q.dtype``.

    ``k_cache``/``v_cache`` are the layer's token-major FP8 pools, which must
    already hold this batch's new K/V.
    """
    k = _gather_tokens(k_cache, plan.kv_indices)
    v = _gather_tokens(v_cache, plan.kv_indices)
    # Q is cast with scale 1, as trtllm_mha does for its FP8 attention.
    q_fp8 = q.view(-1, plan.num_qo_heads, plan.head_dim).to(torch.float8_e4m3fn)
    return plan.wrapper.run(
        q_fp8,
        k,
        v,
        q_scale=sm_scale,
        k_scale=1.0 if k_scale is None else k_scale,
        v_scale=1.0 if v_scale is None else v_scale,
    )


def _indptr_cpu(lens: Sequence[int]) -> torch.Tensor:
    lens = torch.as_tensor(lens, dtype=torch.int64, device="cpu")
    return torch.cat([lens.new_zeros(1), lens.cumsum(0)]).to(torch.int32)


def _gather_tokens(pool: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    # Gathered as bytes: same element size, no dependence on FP8 index_select.
    return pool.view(torch.uint8).index_select(0, token_ids).view(pool.dtype)
