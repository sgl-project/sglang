# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 FA3 GQA attention and QuACK WGMMA fast paths for SenseNova-U1.5.

Accelerates BF16 SenseNova-U1.5-8B-MoT (42-layer Qwen3 MoT backbone) on NVIDIA
Hopper SM90 (H100/H200) with zero extra weight VRAM and zero CLI flags via:
1. ``try_sensenova_sm90_fa3_attention``: dispatches Hopper SM90 FlashAttention-3
   (``sgl_fa3.flash_attn_with_kvcache``, ``ver=3``) with native 32Q/8KV GQA
   (zero ``repeat_interleave`` KV expansion, zero BNSD transpose copies),
   supporting both ``BSND`` and ``BNSD`` layouts (``2.05x-2.20x`` over SDPA).
2. ``try_sensenova_sm90_quack_swiglu``: lazily interleaves ``gate_proj`` and
   ``up_proj`` weights in-place via ``set_()`` (zero extra steady-state VRAM;
   strided ``nn.Linear`` views remain 100% bit-exact for ``quality="exact"``)
   and dispatches Hopper SM90 persistent WGMMA CuTe-DSL ``quack.gemm_gated``
   (fused ``Linear + SwiGLU``, ``1.10x-1.16x`` over separate projections).
3. ``try_sensenova_sm90_packed_qkv``: lazily packs ``q/k/v_proj_mot_gen`` rows
   into one contiguous buffer via ``set_()`` (zero extra steady-state VRAM) and
   dispatches SM90 ``quack`` WGMMA (``M <= 1536``, ``1.29x``) or packed cuBLAS
   (``M > 1536``, ``1.14x``).

Gated cleanly under ``quality="lossless"`` / ``"high"`` via a request-scoped
``ContextVar`` set by ``SenseNovaU1GenerationStage`` so ``quality="exact"``
remains 100% SHA256 bit-exact even after ``lossless`` requests on the same
live server.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.common.platform import platform_key
from sglang.srt.utils.custom_op import register_custom_op

_SENSENOVA_SM90_LOSSLESS: ContextVar[bool] = ContextVar(
    "sensenova_sm90_lossless_active", default=False
)

# Track (device_index, kind) keys whose CuTe-DSL kernel has already compiled
# eagerly so JIT compilation never fires during active CUDA graph capture.
_WARMED_KEYS: set[tuple[int, str]] = set()


def _is_sm90_cuda() -> bool:
    if (
        platform_key() != "cuda"
        or torch.version.hip is not None
        or not torch.cuda.is_available()
    ):
        return False
    return torch.cuda.get_device_capability() == (9, 0)


def is_sensenova_sm90_lossless_active() -> bool:
    return bool(_SENSENOVA_SM90_LOSSLESS.get()) and _is_sm90_cuda()


@contextmanager
def sensenova_sm90_lossless_scope(quality: str) -> Iterator[None]:
    """Enable SenseNova SM90 fast paths for ``lossless`` / ``high`` requests."""
    from sglang.multimodal_gen.configs.sample.sampling_params import (
        normalize_quality,
        quality_allows,
    )

    enabled = _is_sm90_cuda() and quality_allows(normalize_quality(quality), "lossless")
    token = _SENSENOVA_SM90_LOSSLESS.set(enabled)
    try:
        yield
    finally:
        _SENSENOVA_SM90_LOSSLESS.reset(token)


@functools.lru_cache(maxsize=1)
def _load_sgl_fa3():
    try:
        import sgl_fa3

        fn = getattr(sgl_fa3, "flash_attn_with_kvcache", None)
        if fn is None:
            return None
        if hasattr(sgl_fa3, "is_fa3_supported") and not sgl_fa3.is_fa3_supported():
            return None
        return fn
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _load_quack_sm90():
    """Return ``(gemm_gated, gemm_fn, swiglu_small_cfg, swiglu_large_cfg, qkv_cfg)``."""
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_gated, gemm_tuned
    except Exception:
        return None
    swiglu_small_cfg = GemmConfig(
        tile_m=256,
        tile_n=192,
        pingpong=False,
        is_dynamic_persistent=False,
        cluster_m=2,
        cluster_n=1,
        swap_ab=False,
        max_swizzle_size=8,
        device_capacity=9,
    )
    swiglu_large_cfg = GemmConfig(
        tile_m=128,
        tile_n=192,
        pingpong=True,
        is_dynamic_persistent=True,
        cluster_m=2,
        cluster_n=1,
        swap_ab=False,
        max_swizzle_size=8,
        device_capacity=9,
    )
    qkv_cfg = GemmConfig(
        tile_m=128,
        tile_n=192,
        pingpong=True,
        is_dynamic_persistent=True,
        cluster_m=2,
        cluster_n=1,
        swap_ab=False,
        max_swizzle_size=8,
        device_capacity=9,
    )
    return gemm_gated, gemm_tuned.fn, swiglu_small_cfg, swiglu_large_cfg, qkv_cfg


def try_sensenova_sm90_fa3_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    attention_mask: torch.Tensor | None = None,
    input_layout: str = "BSND",
) -> torch.Tensor | None:
    """Run Hopper SM90 FA3 GQA attention when active and shape-compatible."""
    if (
        not is_sensenova_sm90_lossless_active()
        or dropout_p != 0.0
        or attention_mask is not None
        or not (q.is_cuda and k.is_cuda and v.is_cuda)
        or q.dtype not in (torch.bfloat16, torch.float16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.shape[-1] != 128
        or k.shape[-1] != 128
        or v.shape[-1] != 128
        or torch.compiler.is_compiling()
    ):
        return None

    fa3_kv = _load_sgl_fa3()
    if fa3_kv is None:
        return None

    if input_layout == "BNSD":
        q_in = q.transpose(1, 2)
        k_in = k.transpose(1, 2)
        v_in = v.transpose(1, 2)
    elif input_layout == "BSND":
        q_in, k_in, v_in = q, k, v
    else:
        return None

    if q_in.stride(-1) != 1:
        q_in = q_in.contiguous()
    if k_in.stride(-1) != 1:
        k_in = k_in.contiguous()
    if v_in.stride(-1) != 1:
        v_in = v_in.contiguous()

    h_q = q_in.shape[2]
    h_kv = k_in.shape[2]
    if h_kv <= 0 or h_q % h_kv != 0 or v_in.shape[2] != h_kv:
        return None

    out = fa3_kv(
        q_in,
        k_in,
        v_in,
        softmax_scale=softmax_scale,
        causal=causal,
        ver=3,
    )
    if isinstance(out, tuple):
        out = out[0]
    # Matches ``_flash_or_sdpa`` / ``_sdpa_attn_func`` contract: always returns
    # ``[B, S_q, H_q, D]`` regardless of whether inputs were ``BSND`` or ``BNSD``.
    return out


def _sensenova_sm90_quack_swiglu_fake(
    x: torch.Tensor, packed_weight: torch.Tensor, use_small_tile: bool
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], packed_weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_sensenova_sm90_quack_swiglu",
    mutates_args=[],
    fake_impl=_sensenova_sm90_quack_swiglu_fake,
)
def sensenova_sm90_quack_swiglu(
    x: torch.Tensor, packed_weight: torch.Tensor, use_small_tile: bool
) -> torch.Tensor:
    """BF16 ``silu(x @ W_gate.T) * (x @ W_up.T)`` via SM90 QuACK WGMMA."""
    loaded = _load_quack_sm90()
    assert loaded is not None, "quack SM90 unavailable"
    gemm_gated, _, swiglu_small_cfg, swiglu_large_cfg, _ = loaded
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n_out = packed_weight.shape[0] // 2
    x_2d = x.reshape(m, k)
    cfg = swiglu_small_cfg if use_small_tile else swiglu_large_cfg
    _, out = gemm_gated(
        x_2d,
        packed_weight.t(),
        activation="swiglu",
        store_preact=False,
        tuned=False,
        config=cfg,
    )
    _WARMED_KEYS.add(
        (x.device.index, "swiglu_small" if use_small_tile else "swiglu_large")
    )
    return out.view(*x.shape[:-1], n_out)


def _sensenova_sm90_quack_qkv_fake(
    x: torch.Tensor, packed_weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], packed_weight.shape[0]))


@register_custom_op(
    op_name="diffusion_sensenova_sm90_quack_qkv",
    mutates_args=[],
    fake_impl=_sensenova_sm90_quack_qkv_fake,
)
def sensenova_sm90_quack_qkv(
    x: torch.Tensor, packed_weight: torch.Tensor
) -> torch.Tensor:
    """BF16 packed QKV GEMM via SM90 QuACK 128x192 ping-pong WGMMA."""
    loaded = _load_quack_sm90()
    assert loaded is not None, "quack SM90 unavailable"
    _, gemm_fn, _, _, qkv_cfg = loaded
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = packed_weight.shape[0]
    x_2d = x.reshape(m, k)
    out = x.new_empty((m, n))
    gemm_fn(x_2d, packed_weight.t(), out, C=None, bias=None, config=qkv_cfg)
    _WARMED_KEYS.add((x.device.index, "qkv"))
    return out.view(*x.shape[:-1], n)


def _plain_bf16_linear_ok(proj: Any, device: torch.device) -> bool:
    return (
        type(proj) is nn.Linear
        and proj.bias is None
        and proj._compiled_call_impl is None
        and "forward" not in vars(proj)
        and not proj._forward_hooks
        and not proj._forward_pre_hooks
        and proj.weight.is_cuda
        and proj.weight.device == device
        and proj.weight.dtype == torch.bfloat16
    )


def _get_or_pack_interleaved_gate_up(mlp: nn.Module) -> torch.Tensor | None:
    gate_w = mlp.gate_proj.weight
    up_w = mlp.up_proj.weight
    packed = getattr(mlp, "_sm90_interleaved_gate_up", None)
    if (
        packed is not None
        and packed.device == gate_w.device
        and packed.dtype == gate_w.dtype
        and packed.untyped_storage().data_ptr() == gate_w.untyped_storage().data_ptr()
        and packed.untyped_storage().data_ptr() == up_w.untyped_storage().data_ptr()
    ):
        return packed
    if torch.cuda.is_current_stream_capturing():
        return None
    with torch.no_grad():
        packed = (
            torch.stack([gate_w.data, up_w.data], dim=1)
            .reshape(gate_w.shape[0] * 2, gate_w.shape[1])
            .contiguous()
        )
        gate_w.set_(packed[0::2])
        up_w.set_(packed[1::2])
    mlp._sm90_interleaved_gate_up = packed
    return packed


def try_sensenova_sm90_quack_swiglu(
    mlp: nn.Module, x: torch.Tensor
) -> torch.Tensor | None:
    """Compute ``silu(gate_proj(x)) * up_proj(x)`` via SM90 QuACK WGMMA."""
    if (
        not is_sensenova_sm90_lossless_active()
        or _load_quack_sm90() is None
        or mlp.training
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.compiler.is_compiling()
        or getattr(mlp.config, "hidden_act", None) != "silu"
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim < 2
        or not x.is_contiguous()
        or not _plain_bf16_linear_ok(mlp.gate_proj, x.device)
        or not _plain_bf16_linear_ok(mlp.up_proj, x.device)
    ):
        return None

    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n_out = mlp.gate_proj.out_features
    if (
        m < 512
        or k < 1024
        or k % 64 != 0
        or n_out < 2048
        or n_out % 128 != 0
        or mlp.up_proj.out_features != n_out
        or mlp.gate_proj.in_features != k
        or mlp.up_proj.in_features != k
    ):
        return None

    use_small_tile = m <= 1536
    warm_key = (x.device.index, "swiglu_small" if use_small_tile else "swiglu_large")
    if torch.cuda.is_current_stream_capturing() and warm_key not in _WARMED_KEYS:
        return None

    packed = _get_or_pack_interleaved_gate_up(mlp)
    if packed is None:
        return None
    return sensenova_sm90_quack_swiglu(x, packed, use_small_tile)


def _get_or_pack_qkv_mot_gen(attn: nn.Module) -> tuple[torch.Tensor, int, int] | None:
    q_w = attn.q_proj_mot_gen.weight
    k_w = attn.k_proj_mot_gen.weight
    v_w = attn.v_proj_mot_gen.weight
    q_dim = q_w.shape[0]
    kv_dim = k_w.shape[0]
    packed = getattr(attn, "_sm90_packed_qkv_mot_gen", None)
    if (
        packed is not None
        and packed.device == q_w.device
        and packed.dtype == q_w.dtype
        and packed.untyped_storage().data_ptr() == q_w.untyped_storage().data_ptr()
        and packed.untyped_storage().data_ptr() == k_w.untyped_storage().data_ptr()
        and packed.untyped_storage().data_ptr() == v_w.untyped_storage().data_ptr()
    ):
        return packed, q_dim, kv_dim
    if torch.cuda.is_current_stream_capturing():
        return None
    with torch.no_grad():
        packed = torch.cat([q_w.data, k_w.data, v_w.data], dim=0).contiguous()
        q_w.set_(packed[:q_dim])
        k_w.set_(packed[q_dim : q_dim + kv_dim])
        v_w.set_(packed[q_dim + kv_dim :])
    attn._sm90_packed_qkv_mot_gen = packed
    return packed, q_dim, kv_dim


def try_sensenova_sm90_packed_qkv(
    attn: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Project ``(q, k, v)`` via zero-extra-VRAM packed QKV GEMM on SM90."""
    if (
        not is_sensenova_sm90_lossless_active()
        or attn.training
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.compiler.is_compiling()
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim < 2
        or not x.is_contiguous()
        or not _plain_bf16_linear_ok(attn.q_proj_mot_gen, x.device)
        or not _plain_bf16_linear_ok(attn.k_proj_mot_gen, x.device)
        or not _plain_bf16_linear_ok(attn.v_proj_mot_gen, x.device)
    ):
        return None

    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    q_dim = attn.q_proj_mot_gen.out_features
    kv_dim = attn.k_proj_mot_gen.out_features
    total_n = q_dim + 2 * kv_dim
    if (
        m < 512
        or attn.v_proj_mot_gen.out_features != kv_dim
        or attn.q_proj_mot_gen.in_features != k
        or attn.k_proj_mot_gen.in_features != k
        or attn.v_proj_mot_gen.in_features != k
    ):
        return None

    packed_info = _get_or_pack_qkv_mot_gen(attn)
    if packed_info is None:
        return None
    packed, q_dim, kv_dim = packed_info

    use_quack = (
        m <= 1536
        and _load_quack_sm90() is not None
        and k % 64 == 0
        and total_n % 192 == 0
        and (
            not torch.cuda.is_current_stream_capturing()
            or (x.device.index, "qkv") in _WARMED_KEYS
        )
    )
    if use_quack:
        qkv = sensenova_sm90_quack_qkv(x, packed)
    else:
        qkv = F.linear(x, packed)
    return qkv.split((q_dim, kv_dim, kv_dim), dim=-1)


__all__ = [
    "is_sensenova_sm90_lossless_active",
    "sensenova_sm90_lossless_scope",
    "sensenova_sm90_quack_qkv",
    "sensenova_sm90_quack_swiglu",
    "try_sensenova_sm90_fa3_attention",
    "try_sensenova_sm90_packed_qkv",
    "try_sensenova_sm90_quack_swiglu",
]
