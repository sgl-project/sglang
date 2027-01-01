# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 FA3 leftpad BCG and QuACK WGMMA fast paths for Qwen-Image 2.1.

Accelerates BF16 Qwen-Image 2.1 (32-layer DiT, hidden_size=4096, ffn=12288) on
NVIDIA Hopper SM90 (H100/H200) with zero extra steady-state weight VRAM and
zero CLI flags via:
1. ``attach_qwen21_sm90_leftpad`` + ``try_qwen21_sm90_fa3_leftpad``: syncs the
   host ``prefix_pad`` scalar once before the 32 transformer blocks via a single
   4-byte eager break and dispatches ``sgl_fa3.flash_attn_with_kvcache(...,
   cache_leftpad=..., ver=3)`` directly inside the CUDA graph. Collapses
   33 BCG segments down to 2 (1 monolithic 32-layer CUDA graph) while staying
   100% ``torch.equal`` bit-exact with eager FA3 and keeping ``prefix_pad`` on
   CPU.
2. ``try_qwen21_sm90_quack_mlp``: lazily interleaves ``gate_layer`` and ``proj``
   weights in-place via ``set_()`` (zero extra steady-state VRAM; strided
   ``F.linear`` views stay 100% bit-exact for ``quality="exact"``), dispatches
   Hopper SM90 persistent WGMMA CuTe-DSL ``quack.gemm_gated`` SwiGLU
   (``4096 -> 12288``), and dispatches bit-exact SM90 ``quack`` WGMMA for
   ``img_mlp.out`` (``12288 -> 4096``) at large token counts (``M > 8192``).
3. ``try_qwen21_sm90_quack_qkv``: dispatches bit-exact Hopper SM90 ``quack``
   WGMMA for packed QKV (``4096 -> 12288``) directly into the pre-allocated
   ``buffer[0, prefix:]`` slice.

QuACK WGMMA paths are gated cleanly under ``request_allows_lossless()`` so
``quality="exact"`` stays 100% SHA256 bit-exact even after ``lossless``
requests on the same live server.
"""

from __future__ import annotations

import functools
from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.common.platform import platform_key
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.utils.custom_op import register_custom_op

# Track (device_index, kind) keys whose CuTe-DSL kernel has already compiled
# eagerly so JIT compilation never fires during active CUDA graph capture.
_WARMED_KEYS: set[tuple[int, str]] = set()


def _is_sm90_cuda(device: torch.device | None = None) -> bool:
    if (
        platform_key() != "cuda"
        or torch.version.hip is not None
        or not torch.cuda.is_available()
    ):
        return False
    return torch.cuda.get_device_capability(device) == (9, 0)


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
    """Return ``(gemm_gated, gemm_fn, cfgs)`` for Hopper SM90."""
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_gated, gemm_tuned
    except Exception:
        return None

    cfgs = {
        "swiglu_small": GemmConfig(
            tile_m=256,
            tile_n=192,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=2,
            cluster_n=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "swiglu_main": GemmConfig(
            tile_m=256,
            tile_n=192,
            pingpong=False,
            is_dynamic_persistent=True,
            cluster_m=1,
            cluster_n=2,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "qkv_med": GemmConfig(
            tile_m=256,
            tile_n=192,
            pingpong=False,
            is_dynamic_persistent=False,
            cluster_m=2,
            cluster_n=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "qkv_large": GemmConfig(
            tile_m=128,
            tile_n=192,
            pingpong=True,
            is_dynamic_persistent=True,
            cluster_m=2,
            cluster_n=1,
            swap_ab=False,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "down_large": GemmConfig(
            tile_m=128,
            tile_n=192,
            pingpong=True,
            is_dynamic_persistent=True,
            cluster_m=1,
            cluster_n=2,
            swap_ab=True,
            max_swizzle_size=8,
            device_capacity=9,
        ),
    }
    return gemm_gated, gemm_tuned.fn, cfgs


def _is_fa3_target_attn(target_attn: Any) -> bool:
    attn_impl = getattr(target_attn, "attn_impl", None)
    if attn_impl is None or type(attn_impl).__name__ != "FlashAttentionImpl":
        return False
    if getattr(attn_impl, "causal", False):
        return False
    return True


@eager_on_graph(
    output_factory=lambda prefix_pad, device: torch.empty(
        (1,), dtype=torch.int32, device=device
    ),
    pass_output=True,
)
def _sync_qwen21_sm90_leftpad(
    prefix_pad: Any, device: torch.device, out: torch.Tensor | None = None
) -> torch.Tensor:
    val = int(prefix_pad.get())
    if out is not None:
        out.fill_(val)
        return out
    return torch.tensor([val], dtype=torch.int32, device=device)


def attach_qwen21_sm90_leftpad(
    prefix_pad: Any, device: torch.device, target_attn: Any
) -> None:
    """Attach a 1-element CUDA int32 leftpad tensor for SM90 FA3 inside BCG."""
    from sglang.multimodal_gen.runtime.distributed import get_sp_world_size
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context_or_none,
    )

    if (
        prefix_pad is None
        or not device.type == "cuda"
        or not _is_sm90_cuda(device)
        or _load_sgl_fa3() is None
        or get_sp_world_size() != 1
        or torch.compiler.is_compiling()
        or not _is_fa3_target_attn(target_attn)
    ):
        return
    ctx = get_forward_context_or_none()
    attn_metadata = getattr(ctx, "attn_metadata", None) if ctx is not None else None
    if getattr(attn_metadata, "skip_softmax_params", None) is not None:
        return
    prefix_pad.cuda_leftpad = _sync_qwen21_sm90_leftpad(prefix_pad, device)


def try_qwen21_sm90_fa3_leftpad(
    target_attn: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    prefix_pad: Any,
) -> torch.Tensor | None:
    """Run SM90 FA3 directly inside the CUDA graph using ``cache_leftpad``."""
    cuda_leftpad = getattr(prefix_pad, "cuda_leftpad", None)
    if (
        cuda_leftpad is None
        or not (q.is_cuda and k.is_cuda and v.is_cuda)
        or not _is_sm90_cuda(q.device)
        or q.dtype not in (torch.bfloat16, torch.float16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.shape[0] != 1
        or k.shape[0] != 1
        or v.shape[0] != 1
        or q.shape[-1] != 128
        or k.shape[-1] != 128
        or v.shape[-1] != 128
        or q.stride(-1) != 1
        or k.stride(-1) != 1
        or v.stride(-1) != 1
        or torch.compiler.is_compiling()
        or not _is_fa3_target_attn(target_attn)
    ):
        return None
    fa3_kv = _load_sgl_fa3()
    if fa3_kv is None:
        return None
    softmax_scale = getattr(target_attn.attn_impl, "softmax_scale", None)
    out = fa3_kv(
        q,
        k,
        v,
        cache_leftpad=cuda_leftpad,
        softmax_scale=softmax_scale,
        causal=False,
        ver=3,
    )
    return out[0] if isinstance(out, tuple) else out


def _qwen21_sm90_quack_swiglu_fake(
    x: torch.Tensor, packed_weight: torch.Tensor, cfg_key: str
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], packed_weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_qwen21_sm90_quack_swiglu",
    mutates_args=[],
    fake_impl=_qwen21_sm90_quack_swiglu_fake,
)
def qwen21_sm90_quack_swiglu(
    x: torch.Tensor, packed_weight: torch.Tensor, cfg_key: str
) -> torch.Tensor:
    loaded = _load_quack_sm90()
    assert loaded is not None, "quack SM90 unavailable"
    gemm_gated, _, cfgs = loaded
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n_out = packed_weight.shape[0] // 2
    _, out = gemm_gated(
        x.reshape(m, k),
        packed_weight.t(),
        activation="swiglu",
        store_preact=False,
        tuned=False,
        config=cfgs[cfg_key],
    )
    _WARMED_KEYS.add((x.device.index, cfg_key))
    return out.view(*x.shape[:-1], n_out)


def _qwen21_sm90_quack_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, cfg_key: str
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_qwen21_sm90_quack_linear",
    mutates_args=[],
    fake_impl=_qwen21_sm90_quack_linear_fake,
)
def qwen21_sm90_quack_linear(
    x: torch.Tensor, weight: torch.Tensor, cfg_key: str
) -> torch.Tensor:
    loaded = _load_quack_sm90()
    assert loaded is not None, "quack SM90 unavailable"
    _, gemm_fn, cfgs = loaded
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    n = weight.shape[0]
    out = x.new_empty((m, n))
    gemm_fn(x.reshape(m, k), weight.t(), out, C=None, bias=None, config=cfgs[cfg_key])
    _WARMED_KEYS.add((x.device.index, cfg_key))
    return out.view(*x.shape[:-1], n)


def _qwen21_sm90_quack_linear_into_fake(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, cfg_key: str
) -> None:
    return None


@register_custom_op(
    op_name="diffusion_qwen21_sm90_quack_linear_into",
    mutates_args=["out"],
    fake_impl=_qwen21_sm90_quack_linear_into_fake,
)
def qwen21_sm90_quack_linear_into(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, cfg_key: str
) -> None:
    loaded = _load_quack_sm90()
    assert loaded is not None, "quack SM90 unavailable"
    _, gemm_fn, cfgs = loaded
    m = x.numel() // x.shape[-1]
    k = x.shape[-1]
    gemm_fn(
        x.reshape(m, k),
        weight.t(),
        out.view(m, weight.shape[0]),
        C=None,
        bias=None,
        config=cfgs[cfg_key],
    )
    _WARMED_KEYS.add((x.device.index, cfg_key))


def _plain_col_bf16_ok(layer: Any, device: torch.device) -> bool:
    from sglang.multimodal_gen.runtime.layers.linear import (
        ColumnParallelLinear,
        UnquantizedLinearMethod,
    )

    return (
        type(layer) is ColumnParallelLinear
        and isinstance(layer.quant_method, UnquantizedLinearMethod)
        and layer.bias is None
        and not layer.gather_output
        and layer.tp_size == 1
        and not layer._forward_pre_hooks
        and not layer._forward_hooks
        and layer.weight.is_cuda
        and layer.weight.device == device
        and layer.weight.dtype is torch.bfloat16
        and layer.weight.dim() == 2
        and layer.weight.stride(-1) == 1
    )


def _plain_row_bf16_ok(layer: Any, device: torch.device) -> bool:
    from sglang.multimodal_gen.runtime.layers.linear import (
        RowParallelLinear,
        UnquantizedLinearMethod,
    )

    return (
        type(layer) is RowParallelLinear
        and isinstance(layer.quant_method, UnquantizedLinearMethod)
        and layer.bias is None
        and layer.tp_size == 1
        and not layer._forward_pre_hooks
        and not layer._forward_hooks
        and layer.weight.is_cuda
        and layer.weight.device == device
        and layer.weight.dtype is torch.bfloat16
        and layer.weight.dim() == 2
        and layer.weight.is_contiguous()
    )


def _get_or_pack_interleaved_gate_up(mlp: nn.Module) -> torch.Tensor | None:
    gate_w = mlp.gate_layer.weight
    up_w = mlp.proj.weight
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


def try_qwen21_sm90_quack_mlp(
    mlp: nn.Module, x: torch.Tensor, *, project_out: bool = True
) -> torch.Tensor | None:
    """Compute Qwen-Image 2.1 SwiGLU MLP via Hopper SM90 QuACK WGMMA."""
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        request_allows_lossless,
    )

    if (
        not x.is_cuda
        or x.dtype is not torch.bfloat16
        or not x.is_contiguous()
        or x.shape[-1] != 4096
        or not _is_sm90_cuda(x.device)
        or not request_allows_lossless()
        or _load_quack_sm90() is None
        or mlp.training
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.compiler.is_compiling()
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
    ):
        return None

    m = x.numel() // 4096
    if m < 512:
        return None

    if not (
        _plain_col_bf16_ok(mlp.gate_layer, x.device)
        and _plain_col_bf16_ok(mlp.proj, x.device)
        and mlp.gate_layer.weight.shape == (12288, 4096)
        and mlp.proj.weight.shape == (12288, 4096)
    ):
        return None

    cfg_key = "swiglu_small" if m <= 2048 else "swiglu_main"
    if (
        torch.cuda.is_current_stream_capturing()
        and (x.device.index, cfg_key) not in _WARMED_KEYS
    ):
        return None

    packed = _get_or_pack_interleaved_gate_up(mlp)
    if packed is None:
        return None

    hidden = qwen21_sm90_quack_swiglu(x, packed, cfg_key)
    if not project_out:
        return hidden

    if (
        m > 8192
        and _plain_row_bf16_ok(mlp.out, x.device)
        and mlp.out.weight.shape == (4096, 12288)
        and (
            not torch.cuda.is_current_stream_capturing()
            or (x.device.index, "down_large") in _WARMED_KEYS
        )
    ):
        return qwen21_sm90_quack_linear(hidden, mlp.out.weight, "down_large")
    return mlp.out(hidden)[0]


def try_qwen21_sm90_quack_qkv(
    x: torch.Tensor, packed_weight: torch.Tensor, out: torch.Tensor
) -> bool:
    """Compute packed QKV projection (4096 -> 12288) into ``out`` via SM90 QuACK."""
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        request_allows_lossless,
    )

    if (
        not x.is_cuda
        or x.dtype is not torch.bfloat16
        or not x.is_contiguous()
        or not out.is_contiguous()
        or packed_weight.shape != (12288, 4096)
        or x.shape[-1] != 4096
        or not _is_sm90_cuda(x.device)
        or not request_allows_lossless()
        or _load_quack_sm90() is None
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.compiler.is_compiling()
    ):
        return False

    m = x.numel() // 4096
    if m < 512:
        return False

    cfg_key = "qkv_med" if m <= 8192 else "qkv_large"

    if (
        torch.cuda.is_current_stream_capturing()
        and (x.device.index, cfg_key) not in _WARMED_KEYS
    ):
        return False

    qwen21_sm90_quack_linear_into(x, packed_weight, out, cfg_key)
    return True


__all__ = [
    "attach_qwen21_sm90_leftpad",
    "try_qwen21_sm90_fa3_leftpad",
    "try_qwen21_sm90_quack_mlp",
    "try_qwen21_sm90_quack_qkv",
]
