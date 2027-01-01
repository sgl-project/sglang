# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 CuTe-DSL Linear+SiTU and Large-Seq Paired FA3 for MOSS-Image.

Accelerates BF16 MOSS-Image-Base (42-layer DiT, dim=3072, ffn_dim=8192,
24 heads x 128 head_dim) on NVIDIA Hopper SM90 (H100/H200) with zero extra
steady-state weight VRAM and zero CLI flags via:
1. Custom Hopper SM90 CuTe-DSL ``situ_softcap`` WGMMA epilogue
   (``try_moss_sm90_quack_situ``): fuses ``ffn_up_gate`` (``3072 -> 16384``) +
   ``SiTU`` softcap ``(4*tanh(g/4)*sigmoid(g)) * (25*tanh(h/25))`` directly in
   FP32 WGMMA accumulator registers (``2.66x`` lower FP32 oracle RMS error than
   eager, eliminates ``[M, 16384]`` HBM intermediates, ``1.14x-1.15x`` faster).
   Weights are permuted in-place between ``[up; gate]`` and interleaved
   ``[gate_0, up_0, ...]`` only on ``lossless <-> exact`` transitions (0 MiB
   extra steady-state VRAM; ``quality="exact"`` restores exact original bytes).
2. Hopper SM90 single-launch ``sgl_fa3.flash_attn_varlen_func(ver=3)``
   (``try_moss_sm90_paired_fa3_attention``): fuses positive + unconditional CFG
   branches in ``_forward_paired_concat`` for large token sequences
   (``total >= 16384``) into one varlen FA3 kernel with zero ``torch.cat`` copy
   (100% ``torch.equal`` with 2x FA3 + cat).

All paths are strictly gated on Hopper SM90 (``cap == (9, 0)``) and
``request_allows_lossless()`` so ``quality="exact"`` stays 100% SHA256
bit-exact even after ``lossless`` requests on the same live server.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.common.platform import platform_key
from sglang.srt.utils.custom_op import register_custom_op

# Track (device_index, kind) keys whose CuTe-DSL kernel has already compiled
# eagerly so JIT compilation never fires during active CUDA graph capture.
_WARMED_KEYS: set[tuple[int, str]] = set()

# Tiny per-(device, n_pos, n_total) cache of 3-element int32 cu_seqlens buffers.
_CU_SEQLENS_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def _is_sm90_cuda(device: torch.device | None = None) -> bool:
    if (
        platform_key() != "cuda"
        or torch.version.hip is not None
        or not torch.cuda.is_available()
    ):
        return False
    return torch.cuda.get_device_capability(device) == (9, 0)


@functools.lru_cache(maxsize=1)
def _load_sgl_fa3_varlen():
    try:
        import sgl_fa3

        fn = getattr(sgl_fa3, "flash_attn_varlen_func", None)
        if fn is None:
            return None
        if hasattr(sgl_fa3, "is_fa3_supported") and not sgl_fa3.is_fa3_supported():
            return None
        return fn
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _load_quack_sm90_situ():
    """Register custom CuTe-DSL ``situ_softcap`` epilogue and return SM90 helpers."""
    try:
        import cutlass.cute as cute
        import quack.activation as qa
        import quack.gemm_interface as qi
        from cutlass import const_expr
        from cutlass.cutlass_dsl import dsl_user_op
        from quack.gemm_config import GemmConfig
    except Exception:
        return None

    if "situ_softcap" not in qa.gate_fn_map:

        @dsl_user_op
        def situ_softcap(
            x: qa.F32_or_F32x2, y: qa.F32_or_F32x2, *, loc=None, ip=None
        ) -> qa.F32_or_F32x2:
            # x = gate, y = hidden (up)
            # (4*tanh(x/4)*sigmoid(x)) * (25*tanh(y/25))
            # = (100*tanh(0.25*x)) * (sigmoid(x) * tanh(0.04*y))
            if const_expr(not isinstance(x, tuple)):
                return (
                    100.0
                    * qa.tanh(0.25 * x, loc=loc, ip=ip)
                    * qa.sigmoid(x, loc=loc, ip=ip)
                ) * qa.tanh(0.04 * y, loc=loc, ip=ip)
            g_s = cute.arch.mul_packed_f32x2((0.25, 0.25), x)
            u_s = cute.arch.mul_packed_f32x2((0.04, 0.04), y)
            t_g = qa.tanh(g_s, loc=loc, ip=ip)
            s_g = qa.sigmoid(x, loc=loc, ip=ip)
            t_u = qa.tanh(u_s, loc=loc, ip=ip)
            a = cute.arch.mul_packed_f32x2((100.0, 100.0), t_g)
            b = cute.arch.mul_packed_f32x2(s_g, t_u)
            return cute.arch.mul_packed_f32x2(a, b)

        qa.gate_fn_map["situ_softcap"] = situ_softcap

    if "situ_softcap" not in qi.gated_to_pytorch_fn_map:
        qi.gated_to_pytorch_fn_map["situ_softcap"] = lambda g, u: (
            4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)
        ) * (25.0 * torch.tanh(u / 25.0))

    cfg = GemmConfig(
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
    return qi.gemm_gated, cfg


def _plain_bf16_linear_ok(
    layer: Any, device: torch.device, expected_shape: tuple[int, int]
) -> bool:
    return (
        type(layer) is nn.Linear
        and layer.bias is None
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and layer._compiled_call_impl is None
        and "forward" not in vars(layer)
        and layer.weight.is_cuda
        and layer.weight.device == device
        and layer.weight.dtype is torch.bfloat16
        and layer.weight.is_contiguous()
        and tuple(layer.weight.shape) == expected_shape
    )


def _moss_sm90_lossless_allowed() -> bool:
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        request_allows_lossless,
    )

    return request_allows_lossless()


def _moss_sm90_quack_context_ok(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype is torch.bfloat16
        and x.is_contiguous()
        and _is_sm90_cuda(x.device)
        and _moss_sm90_lossless_allowed()
        and _load_quack_sm90_situ() is not None
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
        and not torch.compiler.is_compiling()
        and not nn.modules.module._global_forward_hooks
        and not nn.modules.module._global_forward_pre_hooks
    )


def sync_moss_sm90_situ_weights(
    layers: nn.ModuleList, device: torch.device, min_tokens: int
) -> None:
    """Keep ``ffn_up_gate`` interleaved for ``lossless``/``high`` and restored for ``exact``."""
    if device.type != "cuda" or not _is_sm90_cuda(device):
        return
    if torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling():
        return
    want_interleaved = (
        min_tokens >= 1024
        and _moss_sm90_lossless_allowed()
        and _load_quack_sm90_situ() is not None
        and not torch.is_grad_enabled()
        and not nn.modules.module._global_forward_hooks
        and not nn.modules.module._global_forward_pre_hooks
    )
    for block in layers:
        proj = getattr(block, "proj", None)
        if proj is None or "ffn_up_gate" not in proj:
            continue
        layer = proj["ffn_up_gate"]
        cur = bool(getattr(block, "_sm90_situ_interleaved", False))
        if cur == want_interleaved:
            continue
        if not _plain_bf16_linear_ok(layer, device, (16384, 3072)):
            continue
        w = layer.weight
        with torch.no_grad():
            if want_interleaved:
                # [up (0:8192); gate (8192:16384)] -> [gate_0, up_0, gate_1, up_1, ...]
                interleaved = (
                    torch.stack([w.data[8192:], w.data[:8192]], dim=1)
                    .reshape(16384, 3072)
                    .contiguous()
                )
                w.data.copy_(interleaved)
                block._sm90_situ_interleaved = True
            else:
                # Restore exact original [up; gate] layout bit-for-bit.
                restored = torch.cat([w.data[1::2], w.data[0::2]], dim=0).contiguous()
                w.data.copy_(restored)
                block._sm90_situ_interleaved = False


def _moss_sm90_quack_situ_fake(
    x: torch.Tensor, interleaved_weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], interleaved_weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_moss_sm90_quack_situ",
    mutates_args=[],
    fake_impl=_moss_sm90_quack_situ_fake,
)
def moss_sm90_quack_situ(
    x: torch.Tensor, interleaved_weight: torch.Tensor
) -> torch.Tensor:
    loaded = _load_quack_sm90_situ()
    assert loaded is not None, "quack SM90 unavailable"
    gemm_gated, cfg = loaded
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n_out = interleaved_weight.shape[0] // 2
    _, out = gemm_gated(
        x.reshape(m, k),
        interleaved_weight.t(),
        activation="situ_softcap",
        store_preact=False,
        tuned=False,
        config=cfg,
    )
    _WARMED_KEYS.add((x.device.index, "situ"))
    return out.view(*x.shape[:-1], n_out)


def try_moss_sm90_quack_situ(block: nn.Module, y: torch.Tensor) -> torch.Tensor | None:
    """Compute ``SiTU(ffn_up_gate(y))`` via SM90 CuTe-DSL persistent WGMMA."""
    if (
        not getattr(block, "_sm90_situ_interleaved", False)
        or block.training
        or not _moss_sm90_quack_context_ok(y)
        or y.shape[-1] != 3072
        or y.numel() == 0
    ):
        return None
    layer = block.proj["ffn_up_gate"]
    if not _plain_bf16_linear_ok(layer, y.device, (16384, 3072)):
        return None
    if (
        torch.cuda.is_current_stream_capturing()
        and (y.device.index, "situ") not in _WARMED_KEYS
    ):
        return None
    return moss_sm90_quack_situ(y, layer.weight)


def try_moss_sm90_paired_fa3_attention(
    attention: Any,
    q4_pair: torch.Tensor,
    k4_pair: torch.Tensor,
    v_pair: torch.Tensor,
    n_pos: int,
    heads: int,
) -> torch.Tensor | None:
    """Fuse paired pos/neg CFG attention into one SM90 ``sgl_fa3`` varlen call for large sequences."""
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context_or_none,
    )

    if (
        not (q4_pair.is_cuda and k4_pair.is_cuda and v_pair.is_cuda)
        or not _is_sm90_cuda(q4_pair.device)
        or not _moss_sm90_lossless_allowed()
        or torch.compiler.is_compiling()
        or q4_pair.ndim != 4
        or q4_pair.shape[0] != 1
        or q4_pair.shape[1] < 16384
        or q4_pair.shape[-1] != 128
        or q4_pair.dtype not in (torch.bfloat16, torch.float16)
    ):
        return None
    attn_impl = getattr(attention, "attn_impl", None)
    if attn_impl is None or type(attn_impl).__name__ != "FlashAttentionImpl":
        return None
    if getattr(attn_impl, "causal", False):
        return None
    ctx = get_forward_context_or_none()
    attn_metadata = getattr(ctx, "attn_metadata", None) if ctx is not None else None
    if getattr(attn_metadata, "skip_softmax_params", None) is not None:
        return None
    fa3_varlen = _load_sgl_fa3_varlen()
    if fa3_varlen is None:
        return None

    total = q4_pair.shape[1]
    n_neg = total - n_pos
    if n_pos <= 0 or n_neg <= 0:
        return None

    v4 = v_pair.unflatten(-1, (heads, -1))
    q_in = q4_pair.to(v4.dtype)[0]
    k_in = k4_pair.to(v4.dtype)[0]
    v_in = v4[0]
    if q_in.stride(-1) != 1:
        q_in = q_in.contiguous()
    if k_in.stride(-1) != 1:
        k_in = k_in.contiguous()
    if v_in.stride(-1) != 1:
        v_in = v_in.contiguous()

    cu_key = (q4_pair.device.index, n_pos, total)
    cu = _CU_SEQLENS_CACHE.get(cu_key)
    if cu is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        cu = torch.tensor([0, n_pos, total], device=q4_pair.device, dtype=torch.int32)
        if len(_CU_SEQLENS_CACHE) >= 64:
            _CU_SEQLENS_CACHE.clear()
        _CU_SEQLENS_CACHE[cu_key] = cu

    max_s = n_pos if n_pos >= n_neg else n_neg
    scale = getattr(attn_impl, "softmax_scale", None)
    out = fa3_varlen(
        q_in,
        k_in,
        v_in,
        cu,
        cu,
        max_s,
        max_s,
        softmax_scale=scale,
        causal=False,
        ver=3,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out.unsqueeze(0).flatten(2)


__all__ = [
    "sync_moss_sm90_situ_weights",
    "try_moss_sm90_paired_fa3_attention",
    "try_moss_sm90_quack_situ",
]
