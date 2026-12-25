from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_SUPPORTED_HEAD_DIMS = (64, 128, 256)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


@cache_once
def _jit_fused_qknorm_rope_store_module(
    head_dim: int, is_neox: bool, dtype: torch.dtype
) -> Module:
    args = make_cpp_args(head_dim, is_neox, is_arch_support_pdl(), dtype)
    return load_jit(
        "fused_qknorm_rope_store",
        *args,
        cuda_files=["elementwise/qknorm_rope_store.cuh"],
        cuda_wrappers=[
            ("run_fused", f"FusedQKNormRopeStoreKernel<{args}>::run_fused"),
            ("run_no_store", f"FusedQKNormRopeStoreKernel<{args}>::run_no_store"),
            (
                "run_fused_fp8_kv",
                f"FusedQKNormRopeStoreKernel<{args}>::run_fused_fp8_kv",
            ),
        ],
    )


def can_use_fused_qknorm_rope_store(
    head_dim: int,
    rotary_emb: torch.nn.Module,
    q_norm: torch.nn.Module,
    k_norm: torch.nn.Module,
    dtype: torch.dtype,
) -> bool:
    """Return True when QK RMSNorm + table RoPE (+ optional KV store) can run in one JIT kernel.

    Precompiles the JIT module at model init time so CUDA graph capture never compiles.
    """
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.rotary_embedding import RotaryEmbedding
    from sglang.srt.utils import is_cuda

    if not is_cuda():
        return False
    if head_dim not in _SUPPORTED_HEAD_DIMS or dtype not in _SUPPORTED_DTYPES:
        return False
    if not (
        isinstance(rotary_emb, RotaryEmbedding)
        and type(rotary_emb).forward is RotaryEmbedding.forward
        and type(rotary_emb).forward_cuda is RotaryEmbedding.forward_cuda
        and not rotary_emb._force_native
        and not rotary_emb.use_fallback_kernel
        and rotary_emb.head_size == head_dim
        and rotary_emb.rotary_dim == head_dim
        and rotary_emb.cos_sin_cache.dtype == torch.float32
    ):
        return False
    if not (
        type(q_norm) is RMSNorm
        and type(k_norm) is RMSNorm
        and q_norm.variance_epsilon == k_norm.variance_epsilon
    ):
        return False
    for norm in (q_norm, k_norm):
        if (
            not norm.has_weight
            or norm.cast_x_before_out_mul
            or norm.variance_size_override is not None
            or norm.weight.dtype != dtype
        ):
            return False
        fwd = norm._forward_method or norm._resolve_forward_method()
        if fwd != norm.forward_cuda:
            return False

    try:
        _jit_fused_qknorm_rope_store_module(head_dim, rotary_emb.is_neox_style, dtype)
        return True
    except Exception as e:
        logger.warning(f"Failed to load JIT fused_qknorm_rope_store kernel: {e}")
        return False


@register_custom_op(mutates_args=["q", "k"])
def apply_qknorm_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    eps: float,
    is_neox: bool,
    head_dim: int = 0,
) -> None:
    """Fused inplace per-head Q/K RMSNorm + table RoPE in a single CUDA kernel."""
    head_dim = head_dim or q.size(-1)
    module = _jit_fused_qknorm_rope_store_module(head_dim, is_neox, q.dtype)
    module.run_no_store(q, k, q_weight, k_weight, cos_sin_cache, positions, float(eps))


@register_custom_op(mutates_args=["q", "k", "k_cache", "v_cache"])
def apply_qknorm_rope_inplace_with_kvcache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    *,
    eps: float,
    is_neox: bool,
    head_dim: int = 0,
    write_k_in_place: bool = True,
) -> None:
    """Fused per-head Q/K RMSNorm + table RoPE + paged/slot KV-cache store in one CUDA kernel."""
    head_dim = head_dim or q.size(-1)
    v = v.view_as(k)
    if positions.dtype != out_loc.dtype:
        positions = positions.to(out_loc.dtype)
    module = _jit_fused_qknorm_rope_store_module(head_dim, is_neox, q.dtype)
    module.run_fused(
        q,
        k,
        v,
        q_weight,
        k_weight,
        k_cache,
        v_cache,
        cos_sin_cache,
        positions,
        out_loc,
        float(eps),
        bool(write_k_in_place),
    )


@register_custom_op(mutates_args=["q_out", "k_cache", "v_cache"])
def _apply_qknorm_rope_with_fp8_kvcache_q_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    eps: float,
    is_neox: bool,
    head_dim: int = 0,
    reserved_skip_index: int = 0,
) -> None:
    head_dim = head_dim or q.size(-1)
    v = v.view_as(k)
    if positions.dtype != out_loc.dtype:
        positions = positions.to(out_loc.dtype)
    module = _jit_fused_qknorm_rope_store_module(head_dim, is_neox, q.dtype)
    module.run_fused_fp8_kv(
        q,
        k,
        v,
        q_weight,
        k_weight,
        q_out,
        k_cache,
        v_cache,
        cos_sin_cache,
        positions,
        out_loc,
        k_scale,
        v_scale,
        float(eps),
        int(reserved_skip_index),
    )


@register_custom_op(mutates_args=["q", "k_cache", "v_cache"])
def _apply_qknorm_rope_with_fp8_kvcache_q_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    eps: float,
    is_neox: bool,
    head_dim: int = 0,
    reserved_skip_index: int = 0,
) -> None:
    head_dim = head_dim or q.size(-1)
    v = v.view_as(k)
    if positions.dtype != out_loc.dtype:
        positions = positions.to(out_loc.dtype)
    module = _jit_fused_qknorm_rope_store_module(head_dim, is_neox, q.dtype)
    module.run_fused_fp8_kv(
        q,
        k,
        v,
        q_weight,
        k_weight,
        None,
        k_cache,
        v_cache,
        cos_sin_cache,
        positions,
        out_loc,
        k_scale,
        v_scale,
        float(eps),
        int(reserved_skip_index),
    )


def apply_qknorm_rope_with_fp8_kvcache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    eps: float,
    is_neox: bool,
    head_dim: int = 0,
    quantize_q: bool = True,
    reserved_skip_index: int = 0,
) -> torch.Tensor:
    """Fused Q/K RMSNorm + table RoPE + optional FP8 Q cast + FP8 KV-cache scatter."""
    out_shape = (q.shape[0], q.shape[1] * q.shape[2])
    if quantize_q:
        q_out = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=q.device)
        _apply_qknorm_rope_with_fp8_kvcache_q_fp8(
            q,
            k,
            v,
            q_weight,
            k_weight,
            q_out,
            k_cache,
            v_cache,
            cos_sin_cache,
            positions,
            out_loc,
            k_scale,
            v_scale,
            eps=eps,
            is_neox=is_neox,
            head_dim=head_dim,
            reserved_skip_index=reserved_skip_index,
        )
        return q_out.view(out_shape)
    _apply_qknorm_rope_with_fp8_kvcache_q_inplace(
        q,
        k,
        v,
        q_weight,
        k_weight,
        k_cache,
        v_cache,
        cos_sin_cache,
        positions,
        out_loc,
        k_scale,
        v_scale,
        eps=eps,
        is_neox=is_neox,
        head_dim=head_dim,
        reserved_skip_index=reserved_skip_index,
    )
    return q.view(out_shape)
