# SPDX-License-Identifier: Apache-2.0
"""Blackwell (SM100 / SM103) fused ops for Cosmos3 diffusion transformers."""

from __future__ import annotations

import itertools
from functools import cache
from typing import Any

import torch
import triton
import triton.language as tl

from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.linear import (
    MergedColumnParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)

# Minimum token count M where SM100 2-CTA quack fused linear+SwiGLU beats
# cuBLAS BF16 GEMM + SiluAndMul on B200 (measured -4.2% to -12.0% across
# M in [512, 54560], while eliminating the [M, 2*N] BF16 preact buffer).
_SM100_QUACK_SWIGLU_MIN_M = 512
_SM100_QUACK_SWIGLU_TILE_M = 256
_SM100_QUACK_SWIGLU_TILE_N = 256


@cache
def _is_sm100_device_index(device_index: int) -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device_index)
    return major == 10 and minor in (0, 3)


def is_sm100_device(device: torch.device) -> bool:
    """Return True for Blackwell datacenter GPUs (SM100 / SM103)."""
    if device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _is_sm100_device_index(index)


@cache
def _get_quack_swiglu_runtime() -> tuple[Any, Any] | None:
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_gated
    except Exception:
        return None
    config = GemmConfig(
        tile_m=_SM100_QUACK_SWIGLU_TILE_M,
        tile_n=_SM100_QUACK_SWIGLU_TILE_N,
        cluster_m=2,
        cluster_n=1,
        pingpong=False,
        device_capacity=10,
    )
    return gemm_gated, config


def _is_unquantized_linear_method(quant_method: Any) -> bool:
    if type(quant_method) is UnquantizedLinearMethod:
        return True
    # Cosmos3GenDecoderLayer may install _Sm120LinearMethod(UnquantizedLinearMethod)
    # on unquantized projections; it delegates to UnquantizedLinearMethod on SM100.
    return (
        isinstance(quant_method, UnquantizedLinearMethod)
        and type(quant_method).__name__ == "_Sm120LinearMethod"
    )


def can_use_cosmos3_sm100_quack_swiglu(
    x: torch.Tensor,
    gate_up_proj: MergedColumnParallelLinear,
) -> bool:
    """Check whether SM100 2-CTA fused BF16 linear+SwiGLU is safe and profitable."""
    if (
        not request_allows_lossless()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return False
    if x.ndim < 2 or x.dtype != torch.bfloat16 or not is_sm100_device(x.device):
        return False
    if _get_quack_swiglu_runtime() is None:
        return False
    if not _is_unquantized_linear_method(gate_up_proj.quant_method):
        return False
    if getattr(gate_up_proj, "bias", None) is not None:
        return False
    if getattr(gate_up_proj, "gather_output", False):
        return False
    weight = gate_up_proj.weight
    if (
        weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or not weight.is_contiguous()
    ):
        return False
    in_features = x.shape[-1]
    out_features_2x, weight_in = weight.shape
    if weight_in != in_features or in_features % 64 != 0:
        return False
    if out_features_2x % 2 != 0:
        return False
    local_inter = out_features_2x // 2
    if local_inter == 0 or local_inter % _SM100_QUACK_SWIGLU_TILE_N != 0:
        return False
    m = x.numel() // in_features
    return m >= _SM100_QUACK_SWIGLU_MIN_M


def cosmos3_sm100_quack_swiglu(
    x: torch.Tensor,
    gate_up_proj: MergedColumnParallelLinear,
) -> torch.Tensor:
    """Run SM100 2-CTA fused BF16 ``SiluAndMul(x @ W_gate_up.T)`` with zero weight copy.

    Uses ``concat_layout=("B",)`` so standard ``[gate; up]`` row-major weights
    from ``MergedColumnParallelLinear`` are consumed directly without permuting
    weights or materializing the ``[M, 2 * intermediate_size]`` pre-activation
    tensor.
    """
    runtime = _get_quack_swiglu_runtime()
    assert runtime is not None
    gemm_gated, config = runtime

    weight = gate_up_proj.weight
    local_inter = weight.shape[0] // 2
    x_2d = x.reshape(-1, x.shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    _, postact = gemm_gated(
        x_2d,
        weight.t(),
        activation="swiglu",
        store_preact=False,
        tuned=False,
        config=config,
        concat_layout=("B",),
    )
    return postact.view(*x.shape[:-1], local_inter)


@triton.jit
def _cosmos3_ragged_qknorm_rope_pack_kernel(
    qkv_ptr,
    ku_ptr,
    vu_ptr,
    kc_ptr,
    vc_ptr,
    wq_ptr,
    wk_ptr,
    cos_sin_ptr,
    pos_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_qkv_tok,
    stride_qkv_h,
    stride_ku_b,
    stride_ku_s,
    stride_ku_h,
    stride_vu_b,
    stride_vu_s,
    stride_vu_h,
    stride_kc_b,
    stride_kc_s,
    stride_kc_h,
    stride_vc_b,
    stride_vc_s,
    stride_vc_h,
    stride_cs_row,
    stride_qo_tok,
    stride_qo_h,
    stride_ko_tok,
    stride_ko_h,
    stride_vo_tok,
    stride_vo_h,
    branch_batch,
    seq_gen,
    seq_u,
    seq_c,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
    BLOCK_HKV: tl.constexpr,
    ROUND_NORM_BEFORE_ROPE: tl.constexpr,
):
    pid = tl.program_id(0)
    total_gen = 2 * branch_batch * seq_gen
    d_offs = tl.arange(0, HALF_DIM)

    if pid < total_gen:
        b = pid // seq_gen
        s = pid - b * seq_gen
        pos = tl.load(pos_ptr + pid).to(tl.int64)
        cs_base = cos_sin_ptr + pos * stride_cs_row
        cos = tl.load(cs_base + d_offs).to(tl.float32)
        sin = tl.load(cs_base + HALF_DIM + d_offs).to(tl.float32)

        wq_lo = tl.load(wq_ptr + d_offs).to(tl.float32)
        wq_hi = tl.load(wq_ptr + HALF_DIM + d_offs).to(tl.float32)

        qkv_tok_base = qkv_ptr + pid * stride_qkv_tok
        qo_tok_base = q_out_ptr + pid * stride_qo_tok

        for h0 in tl.static_range(0, NUM_Q_HEADS, BLOCK_HQ):
            h_offs = h0 + tl.arange(0, BLOCK_HQ)
            h_mask = h_offs < NUM_Q_HEADS
            in_ptr = qkv_tok_base + h_offs[:, None] * stride_qkv_h
            q_lo_raw = tl.load(
                in_ptr + d_offs[None, :], mask=h_mask[:, None], other=0.0
            )
            q_hi_raw = tl.load(
                in_ptr + HALF_DIM + d_offs[None, :], mask=h_mask[:, None], other=0.0
            )
            q_lo = q_lo_raw.to(tl.float32)
            q_hi = q_hi_raw.to(tl.float32)
            sum_sq = tl.sum(q_lo * q_lo + q_hi * q_hi, axis=1)
            inv_rms = tl.rsqrt(sum_sq * (1.0 / HEAD_DIM) + eps)[:, None]
            q_lo = q_lo * inv_rms * wq_lo[None, :]
            q_hi = q_hi * inv_rms * wq_hi[None, :]
            if ROUND_NORM_BEFORE_ROPE:
                q_lo = q_lo.to(q_lo_raw.dtype).to(tl.float32)
                q_hi = q_hi.to(q_hi_raw.dtype).to(tl.float32)
            out_lo = (q_lo * cos[None, :] - q_hi * sin[None, :]).to(q_lo_raw.dtype)
            out_hi = (q_hi * cos[None, :] + q_lo * sin[None, :]).to(q_hi_raw.dtype)
            out_ptr = qo_tok_base + h_offs[:, None] * stride_qo_h
            tl.store(out_ptr + d_offs[None, :], out_lo, mask=h_mask[:, None])
            tl.store(out_ptr + HALF_DIM + d_offs[None, :], out_hi, mask=h_mask[:, None])

        if b < branch_batch:
            dst_kv_tok = b * (seq_u + seq_gen) + seq_u + s
        else:
            b2 = b - branch_batch
            dst_kv_tok = (
                branch_batch * (seq_u + seq_gen) + b2 * (seq_c + seq_gen) + seq_c + s
            )

        wk_lo = tl.load(wk_ptr + d_offs).to(tl.float32)
        wk_hi = tl.load(wk_ptr + HALF_DIM + d_offs).to(tl.float32)
        ko_tok_base = k_out_ptr + dst_kv_tok * stride_ko_tok
        vo_tok_base = v_out_ptr + dst_kv_tok * stride_vo_tok

        for h0 in tl.static_range(0, NUM_KV_HEADS, BLOCK_HKV):
            h_offs = h0 + tl.arange(0, BLOCK_HKV)
            h_mask = h_offs < NUM_KV_HEADS
            k_in_ptr = qkv_tok_base + (NUM_Q_HEADS + h_offs[:, None]) * stride_qkv_h
            k_lo_raw = tl.load(
                k_in_ptr + d_offs[None, :], mask=h_mask[:, None], other=0.0
            )
            k_hi_raw = tl.load(
                k_in_ptr + HALF_DIM + d_offs[None, :], mask=h_mask[:, None], other=0.0
            )
            k_lo = k_lo_raw.to(tl.float32)
            k_hi = k_hi_raw.to(tl.float32)
            sum_sq = tl.sum(k_lo * k_lo + k_hi * k_hi, axis=1)
            inv_rms = tl.rsqrt(sum_sq * (1.0 / HEAD_DIM) + eps)[:, None]
            k_lo = k_lo * inv_rms * wk_lo[None, :]
            k_hi = k_hi * inv_rms * wk_hi[None, :]
            if ROUND_NORM_BEFORE_ROPE:
                k_lo = k_lo.to(k_lo_raw.dtype).to(tl.float32)
                k_hi = k_hi.to(k_hi_raw.dtype).to(tl.float32)
            k_out_lo = (k_lo * cos[None, :] - k_hi * sin[None, :]).to(k_lo_raw.dtype)
            k_out_hi = (k_hi * cos[None, :] + k_lo * sin[None, :]).to(k_hi_raw.dtype)
            ko_ptr = ko_tok_base + h_offs[:, None] * stride_ko_h
            tl.store(ko_ptr + d_offs[None, :], k_out_lo, mask=h_mask[:, None])
            tl.store(
                ko_ptr + HALF_DIM + d_offs[None, :], k_out_hi, mask=h_mask[:, None]
            )

            v_in_ptr = (
                qkv_tok_base
                + (NUM_Q_HEADS + NUM_KV_HEADS + h_offs[:, None]) * stride_qkv_h
            )
            v_lo = tl.load(v_in_ptr + d_offs[None, :], mask=h_mask[:, None], other=0.0)
            v_hi = tl.load(
                v_in_ptr + HALF_DIM + d_offs[None, :], mask=h_mask[:, None], other=0.0
            )
            vo_ptr = vo_tok_base + h_offs[:, None] * stride_vo_h
            tl.store(vo_ptr + d_offs[None, :], v_lo, mask=h_mask[:, None])
            tl.store(vo_ptr + HALF_DIM + d_offs[None, :], v_hi, mask=h_mask[:, None])
    else:
        pfx_idx = pid - total_gen
        total_u = branch_batch * seq_u
        if pfx_idx < total_u:
            pb = pfx_idx // seq_u
            ps = pfx_idx - pb * seq_u
            pdst = pb * (seq_u + seq_gen) + ps
            pk_src = ku_ptr + pb * stride_ku_b + ps * stride_ku_s
            pv_src = vu_ptr + pb * stride_vu_b + ps * stride_vu_s
            ps_kh = stride_ku_h
            ps_vh = stride_vu_h
        else:
            rem = pfx_idx - total_u
            pb2 = rem // seq_c
            ps = rem - pb2 * seq_c
            pdst = branch_batch * (seq_u + seq_gen) + pb2 * (seq_c + seq_gen) + ps
            pk_src = kc_ptr + pb2 * stride_kc_b + ps * stride_kc_s
            pv_src = vc_ptr + pb2 * stride_vc_b + ps * stride_vc_s
            ps_kh = stride_kc_h
            ps_vh = stride_vc_h
        pko_base = k_out_ptr + pdst * stride_ko_tok
        pvo_base = v_out_ptr + pdst * stride_vo_tok
        for h0 in tl.static_range(0, NUM_KV_HEADS, BLOCK_HKV):
            h_offs = h0 + tl.arange(0, BLOCK_HKV)
            h_mask = h_offs < NUM_KV_HEADS
            pk_lo = tl.load(
                pk_src + h_offs[:, None] * ps_kh + d_offs[None, :],
                mask=h_mask[:, None],
                other=0.0,
            )
            pk_hi = tl.load(
                pk_src + h_offs[:, None] * ps_kh + HALF_DIM + d_offs[None, :],
                mask=h_mask[:, None],
                other=0.0,
            )
            tl.store(
                pko_base + h_offs[:, None] * stride_ko_h + d_offs[None, :],
                pk_lo,
                mask=h_mask[:, None],
            )
            tl.store(
                pko_base + h_offs[:, None] * stride_ko_h + HALF_DIM + d_offs[None, :],
                pk_hi,
                mask=h_mask[:, None],
            )
            pv_lo = tl.load(
                pv_src + h_offs[:, None] * ps_vh + d_offs[None, :],
                mask=h_mask[:, None],
                other=0.0,
            )
            pv_hi = tl.load(
                pv_src + h_offs[:, None] * ps_vh + HALF_DIM + d_offs[None, :],
                mask=h_mask[:, None],
                other=0.0,
            )
            tl.store(
                pvo_base + h_offs[:, None] * stride_vo_h + d_offs[None, :],
                pv_lo,
                mask=h_mask[:, None],
            )
            tl.store(
                pvo_base + h_offs[:, None] * stride_vo_h + HALF_DIM + d_offs[None, :],
                pv_hi,
                mask=h_mask[:, None],
            )


def can_use_cosmos3_sm100_ragged_qknorm_rope_pack(
    qkv: torch.Tensor,
    k_u: torch.Tensor,
    v_u: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    norm_q: RMSNorm,
    norm_k: RMSNorm,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    cos_sin_cache: torch.Tensor,
    rope_cache_positions: torch.Tensor,
) -> bool:
    """Check whether the single-launch ragged CFG QK-norm+RoPE+KV-pack kernel applies."""
    if (
        not request_allows_lossless()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return False
    if not is_sm100_device(qkv.device):
        return False
    if (
        qkv.ndim != 4
        or not qkv.is_contiguous()
        or qkv.dtype not in (torch.bfloat16, torch.float16)
    ):
        return False
    batch_size, seq_gen, total_heads, qkv_d = qkv.shape
    if (
        seq_gen <= 0
        or total_heads != num_q_heads + 2 * num_kv_heads
        or qkv_d != head_dim
        or head_dim <= 0
        or head_dim % 2 != 0
    ):
        return False
    half_dim = head_dim // 2
    if (half_dim & (half_dim - 1)) != 0:
        return False
    if k_u.ndim != 4 or v_u.ndim != 4 or k_c.ndim != 4 or v_c.ndim != 4:
        return False
    branch_batch, seq_u, h_ku, d_ku = k_u.shape
    bc, seq_c, h_kc, d_kc = k_c.shape
    if (
        branch_batch <= 0
        or bc != branch_batch
        or 2 * branch_batch != batch_size
        or seq_u <= 0
        or seq_c <= 0
        or v_u.shape != k_u.shape
        or v_c.shape != k_c.shape
        or h_ku != num_kv_heads
        or h_kc != num_kv_heads
        or d_ku != head_dim
        or d_kc != head_dim
    ):
        return False
    if not (
        k_u.device
        == v_u.device
        == k_c.device
        == v_c.device
        == norm_q.weight.device
        == norm_k.weight.device
        == cos_sin_cache.device
        == rope_cache_positions.device
        == qkv.device
    ):
        return False
    if not (
        qkv.dtype
        == k_u.dtype
        == v_u.dtype
        == k_c.dtype
        == v_c.dtype
        == norm_q.weight.dtype
        == norm_k.weight.dtype
    ):
        return False
    if (
        k_u.stride(-1) != 1
        or v_u.stride(-1) != 1
        or k_c.stride(-1) != 1
        or v_c.stride(-1) != 1
        or not norm_q.weight.is_contiguous()
        or not norm_k.weight.is_contiguous()
        or norm_q.variance_epsilon != norm_k.variance_epsilon
    ):
        return False
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != head_dim
        or cos_sin_cache.stride(1) != 1
        or not rope_cache_positions.is_contiguous()
        or rope_cache_positions.numel() != batch_size * seq_gen
    ):
        return False
    return True


def cosmos3_sm100_ragged_qknorm_rope_pack(
    qkv: torch.Tensor,
    k_u: torch.Tensor,
    v_u: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    norm_q: RMSNorm,
    norm_k: RMSNorm,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    cos_sin_cache: torch.Tensor,
    rope_cache_positions: torch.Tensor,
    *,
    round_norm_before_rope: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    tuple[int, ...],
    tuple[int, ...],
]:
    """Fuse QK-RMSNorm, NeoX RoPE, Q contiguity, and ragged CFG KV packing.

    Reads ``qkv`` once and writes contiguous ``[T_q, H_q, D]`` queries plus
    asymmetric varlen ``[T_kv, H_kv, D]`` keys and values directly in the
    segment layout expected by ``forward_varlen``.
    """
    batch_size, seq_gen = qkv.shape[:2]
    branch_batch = k_u.shape[0]
    seq_u = k_u.shape[1]
    seq_c = k_c.shape[1]
    total_q = batch_size * seq_gen
    total_kv = branch_batch * (seq_u + seq_c) + total_q

    qkv_flat = qkv.view(total_q, num_q_heads + 2 * num_kv_heads, head_dim)
    pos_flat = rope_cache_positions.view(total_q)

    q_var = torch.empty(
        (total_q, num_q_heads, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    k_var = torch.empty(
        (total_kv, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    v_var = torch.empty(
        (total_kv, num_kv_heads, head_dim), dtype=qkv.dtype, device=qkv.device
    )

    block_hq = 8 if num_q_heads >= 8 else triton.next_power_of_2(num_q_heads)
    block_hkv = 8 if num_kv_heads >= 8 else triton.next_power_of_2(num_kv_heads)
    num_warps = 1 if head_dim <= 128 else 2

    grid = (total_q + branch_batch * (seq_u + seq_c),)
    _cosmos3_ragged_qknorm_rope_pack_kernel[grid](
        qkv_flat,
        k_u,
        v_u,
        k_c,
        v_c,
        norm_q.weight,
        norm_k.weight,
        cos_sin_cache,
        pos_flat,
        q_var,
        k_var,
        v_var,
        qkv_flat.stride(0),
        qkv_flat.stride(1),
        k_u.stride(0),
        k_u.stride(1),
        k_u.stride(2),
        v_u.stride(0),
        v_u.stride(1),
        v_u.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        cos_sin_cache.stride(0),
        q_var.stride(0),
        q_var.stride(1),
        k_var.stride(0),
        k_var.stride(1),
        v_var.stride(0),
        v_var.stride(1),
        branch_batch,
        seq_gen,
        seq_u,
        seq_c,
        float(norm_q.variance_epsilon),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        BLOCK_HQ=block_hq,
        BLOCK_HKV=block_hkv,
        ROUND_NORM_BEFORE_ROPE=round_norm_before_rope,
        num_warps=num_warps,
    )

    if branch_batch == 1:
        cu_q_bounds = (0, seq_gen, 2 * seq_gen)
        cu_k_bounds = (0, seq_u + seq_gen, seq_u + seq_c + 2 * seq_gen)
    else:
        cu_q_bounds = tuple(i * seq_gen for i in range(batch_size + 1))
        k_lens = [seq_u + seq_gen] * branch_batch + [seq_c + seq_gen] * branch_batch
        cu_k_bounds = tuple(itertools.accumulate(k_lens, initial=0))
    return q_var, k_var, v_var, cu_q_bounds, cu_k_bounds
