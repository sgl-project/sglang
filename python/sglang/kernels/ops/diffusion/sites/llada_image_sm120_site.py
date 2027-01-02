# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM120 fused kernels, CuTe-DSL SwiGLU, and capturable cuDNN FMHA for LLaDA-Image DiT.

Strictly gated on NVIDIA Blackwell SM120 (cap == (12, 0)) and mounted under
QualityGatedFusion at the "lossless" tier so quality == "exact"
remains 100% SHA256 byte-identical to the eager reference path.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SM120 = (12, 0)
_FI_WORKSPACE_BYTES = 128 * 1024 * 1024
_SM120_SWIGLU_MIN_M = 1024
_SM120_SWIGLU_LARGE_M = 8192

_FI_WORKSPACE_CACHE: dict[int, torch.Tensor] = {}
_FI_SEQLEN_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}
_WARMED_SWIGLU: set[tuple[int, str]] = set()


def is_llada_image_sm120_supported() -> bool:
    return current_arch().is_sm(*_SM120)


def _sm120_site_reject_reason(_site: nn.Module) -> str | None:
    if not is_llada_image_sm120_supported():
        return "not Blackwell SM120"
    return None


LLADA_IMAGE_SM120 = QualityGatedFusion(
    name="LLaDA-Image SM120 CuTe-DSL SwiGLU + fused ResNorm/QKV-RoPE + cuDNN FMHA",
    marker_attr="_sgl_llada_image_sm120_site",
    enabled_attr="_sgl_llada_image_sm120_enabled",
    reject_reason=_sm120_site_reject_reason,
)


@cache_once
def llada_sm120_ops() -> Module:
    return load_jit(
        "llada_sm120_ops",
        cuda_files=["diffusion/llada_sm120_ops.cuh"],
        cuda_wrappers=[
            (
                "fused_qkv_qknorm_rope_v",
                "sglang::llada_sm120_ops::Ops::fused_qkv_qknorm_rope_v",
            ),
            ("rmsnorm_scale", "sglang::llada_sm120_ops::Ops::rmsnorm_scale"),
            ("rmsnorm_tanh_add", "sglang::llada_sm120_ops::Ops::rmsnorm_tanh_add"),
            (
                "rmsnorm_tanh_add_rmsnorm_scale",
                "sglang::llada_sm120_ops::Ops::rmsnorm_tanh_add_rmsnorm_scale",
            ),
        ],
    )


@functools.lru_cache(maxsize=1)
def _load_flashinfer_cudnn_prefill():
    try:
        from flashinfer.prefill import cudnn_batch_prefill_with_kv_cache

        return cudnn_batch_prefill_with_kv_cache
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _load_quack_swiglu():
    try:
        from quack.gemm_interface import GemmConfig, gemm_gated

        configs = {
            "swiglu_128": GemmConfig(
                tile_m=128,
                tile_n=128,
                cluster_m=1,
                cluster_n=1,
                pingpong=False,
                swap_ab=False,
            ),
            "swiglu_192": GemmConfig(
                tile_m=128,
                tile_n=192,
                cluster_m=1,
                cluster_n=1,
                pingpong=False,
                swap_ab=False,
            ),
        }
        return gemm_gated, configs
    except Exception:
        return None


def _is_plain_bf16_linear(linear: nn.Module, device: torch.device) -> bool:
    weight = getattr(linear, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.bfloat16
        or weight.device != device
        or weight.ndim != 2
        or not weight.is_contiguous()
    ):
        return False
    if getattr(linear, "bias", None) is not None:
        return False
    if getattr(linear, "quant_config", None) is not None:
        return False
    if getattr(linear, "tp_size", 1) != 1:
        return False
    if getattr(linear, "training", False):
        return False
    if getattr(linear, "base_layer", None) is not None:
        return False
    if hasattr(linear, "lora_A") or hasattr(linear, "lora_B"):
        return False
    if hasattr(linear, "active_adapters") and getattr(linear, "active_adapters"):
        return False
    if hasattr(linear, "merged") and bool(getattr(linear, "merged")):
        return False
    return True


def _norm_eps(norm: nn.Module) -> float:
    return float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-5)))


def can_use_llada_sm120_block_ops(x: torch.Tensor) -> bool:
    return (
        is_llada_image_sm120_supported()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[-1] % 8 == 0
    )


def llada_sm120_fused_qkv_qknorm_rope_v(
    qkv: torch.Tensor,
    norm_q: nn.Module | None,
    norm_k: nn.Module | None,
    freqs_cis: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = qkv.shape
    m = bsz * seq_len
    qkv_2d = qkv.contiguous().view(m, 3 * num_heads * head_dim)
    q_out = torch.empty((m, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    k_out = torch.empty((m, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    v_out = torch.empty((m, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    freqs_f2 = (
        torch.view_as_real(freqs_cis)
        .to(torch.float32)
        .reshape(m, head_dim // 2, 2)
        .contiguous()
    )
    has_qk_norm = norm_q is not None and norm_k is not None
    eps = _norm_eps(norm_q) if has_qk_norm else 1e-5
    w_q = norm_q.weight.contiguous() if has_qk_norm else q_out[:1]
    w_k = norm_k.weight.contiguous() if has_qk_norm else k_out[:1]
    llada_sm120_ops().fused_qkv_qknorm_rope_v(
        q_out, k_out, v_out, qkv_2d, w_q, w_k, freqs_f2, eps, has_qk_norm
    )
    return (
        q_out.view(bsz, seq_len, num_heads, head_dim),
        k_out.view(bsz, seq_len, num_heads, head_dim),
        v_out.view(bsz, seq_len, num_heads, head_dim),
    )


def llada_sm120_rmsnorm_scale(
    x: torch.Tensor, norm: nn.Module, scale: torch.Tensor
) -> torch.Tensor:
    bsz, seq_len, dim = x.shape
    m = bsz * seq_len
    x_2d = x.contiguous().view(m, dim)
    scale_c = scale.contiguous()
    scale_stride = 0 if scale_c.shape[1] == 1 else dim
    out = torch.empty_like(x_2d)
    llada_sm120_ops().rmsnorm_scale(
        out,
        x_2d,
        norm.weight.contiguous(),
        scale_c.view(-1),
        seq_len,
        scale_stride,
        _norm_eps(norm),
    )
    return out.view(bsz, seq_len, dim)


def llada_sm120_rmsnorm_tanh_add(
    in_x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    norm_post: nn.Module,
) -> torch.Tensor:
    bsz, seq_len, dim = in_x.shape
    m = bsz * seq_len
    x_2d = in_x.contiguous().view(m, dim)
    r_2d = residual.contiguous().view(m, dim)
    gate_c = gate.contiguous()
    gate_stride = 0 if gate_c.shape[1] == 1 else dim
    out = torch.empty_like(r_2d)
    llada_sm120_ops().rmsnorm_tanh_add(
        out,
        r_2d,
        x_2d,
        norm_post.weight.contiguous(),
        gate_c.view(-1),
        seq_len,
        gate_stride,
        _norm_eps(norm_post),
    )
    return out.view(bsz, seq_len, dim)


def llada_sm120_rmsnorm_tanh_add_rmsnorm_scale(
    in_x: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    norm_post: nn.Module,
    norm_pre: nn.Module,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len, dim = in_x.shape
    m = bsz * seq_len
    x_2d = in_x.contiguous().view(m, dim)
    r_2d = residual.contiguous().view(m, dim)
    gate_c = gate.contiguous()
    scale_c = scale.contiguous()
    gate_stride = 0 if gate_c.shape[1] == 1 else dim
    scale_stride = 0 if scale_c.shape[1] == 1 else dim
    res_out = torch.empty_like(r_2d)
    norm_out = torch.empty_like(r_2d)
    llada_sm120_ops().rmsnorm_tanh_add_rmsnorm_scale(
        res_out,
        norm_out,
        r_2d,
        x_2d,
        norm_post.weight.contiguous(),
        gate_c.view(-1),
        norm_pre.weight.contiguous(),
        scale_c.view(-1),
        seq_len,
        gate_stride,
        scale_stride,
        _norm_eps(norm_post),
    )
    return res_out.view(bsz, seq_len, dim), norm_out.view(bsz, seq_len, dim)


def can_use_llada_sm120_cudnn_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Any,
) -> bool:
    if (
        not is_llada_image_sm120_supported()
        or attention_mask is not None
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or _load_flashinfer_cudnn_prefill() is None
    ):
        return False
    return (
        query.is_cuda
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and query.ndim == 4
        and query.shape[0] == 1
        and query.shape == key.shape
        and query.shape == value.shape
        and query.shape[-1] == 128
    )


def llada_sm120_cudnn_attn(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    fi_fn = _load_flashinfer_cudnn_prefill()
    dev = query.device
    dev_idx = dev.index or 0
    ws = _FI_WORKSPACE_CACHE.get(dev_idx)
    if ws is None:
        ws = torch.empty(_FI_WORKSPACE_BYTES, device=dev, dtype=torch.uint8)
        _FI_WORKSPACE_CACHE[dev_idx] = ws

    bsz, seq_len, num_heads, head_dim = query.shape
    seq_key = (dev_idx, bsz, seq_len)
    seq_lens = _FI_SEQLEN_CACHE.get(seq_key)
    if seq_lens is None:
        seq_lens = torch.full((bsz,), seq_len, device=dev, dtype=torch.int32)
        _FI_SEQLEN_CACHE[seq_key] = seq_lens

    q_3d = query.contiguous().view(seq_len, num_heads, head_dim)
    k_3d = key.contiguous().view(seq_len, num_heads, head_dim)
    v_3d = value.contiguous().view(seq_len, num_heads, head_dim)
    out_3d = torch.empty_like(q_3d)
    scale = 1.0 / math.sqrt(float(head_dim))
    fi_fn(
        q_3d,
        k_3d,
        v_3d,
        scale,
        ws,
        max_token_per_sequence=seq_len,
        max_sequence_kv=seq_len,
        actual_seq_lens_q=seq_lens,
        actual_seq_lens_kv=seq_lens,
        causal=False,
        return_lse=False,
        out=out_3d,
        is_cuda_graph_compatible=True,
    )
    return out_3d.view(bsz, seq_len, num_heads, head_dim)


def _swiglu_config_tag(m: int) -> str:
    return "swiglu_192" if m >= _SM120_SWIGLU_LARGE_M else "swiglu_128"


def can_use_llada_sm120_swiglu(w13: nn.Module, x: torch.Tensor) -> bool:
    if (
        not is_llada_image_sm120_supported()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or _load_quack_swiglu() is None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
    ):
        return False
    m = x.numel() // max(x.shape[-1], 1)
    if m < _SM120_SWIGLU_MIN_M or x.shape[-1] % 16 != 0:
        return False
    tag = _swiglu_config_tag(m)
    if (
        torch.cuda.is_current_stream_capturing()
        and (x.device.index or 0, tag) not in _WARMED_SWIGLU
    ):
        return False
    if not _is_plain_bf16_linear(w13, x.device):
        return False
    return w13.weight.shape[0] % 32 == 0


def llada_sm120_linear_swiglu(w13: nn.Module, x: torch.Tensor) -> torch.Tensor:
    gemm_gated, configs = _load_quack_swiglu()
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    tag = _swiglu_config_tag(x2d.shape[0])
    _, postact = gemm_gated(
        x2d,
        w13.weight.t(),
        activation="swiglu",
        store_preact=False,
        concat_layout=("B",),
        tuned=False,
        config=configs[tag],
    )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_SWIGLU.add((x.device.index or 0, tag))
    return postact.view(*x.shape[:-1], w13.weight.shape[0] // 2)
