"""gfx950 dense MXFP8 routes for converted 32x32 block FP8 and native 1x32.

32x32 supports dot_scaled, lane-ordered scaled MFMA, and AITER GEMM. In-tree
FlyDSL prefill is 32x32-only and requires plain weights.
Native 1x32 uses dot_scaled or AITER GEMM with plain or (16, 16)-preshuffled weights.
"""

from __future__ import annotations

import functools
import logging
from typing import Optional

import torch

from sglang.kernels.ops.gemm.mxfp8_amd_gfx95 import (
    bf16_dequant_blockscaled_linear,
    dot_scaled_mxfp8_blockscaled_linear,
)
from sglang.kernels.ops.gemm.mxfp8_native_amd_gfx95 import (
    native_route_supports,
    prepare_mxfp8_native_weight,
    ue8m0_weight_scale,
)
from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
    Fp8GridActivation,
    Mxfp8Activation,
    dequant_block_fp8_weight_to_bf16,
    dequant_mxfp8_to_bf16,
    mxfp8_operand,
)
from sglang.srt.layers.utils import copy_or_rebind_param

logger = logging.getLogger(__name__)
_MXFP8_AITER_1X32_LOGGED: set[tuple[int, int, str]] = set()

# Fewer rows (decode, short prefill chunks) stay on aiter: otherwise run in-tree FlyDSL
# kernel.
_FLYDSL_MXFP8_MIN_M = 2048


def _log_mxfp8_aiter_1x32_route_once(n: int, k: int, route: str) -> None:
    key = (n, k, route)
    if key not in _MXFP8_AITER_1X32_LOGGED:
        _MXFP8_AITER_1X32_LOGGED.add(key)
        logger.info("mxfp8_aiter_1x32_auto: shape=(%d, %d) route=%s", n, k, route)


def process_dense_weights(method, layer: torch.nn.Module, scale_u8) -> None:
    """The gfx950 branch of Fp8LinearMethod.process_weights_after_loading."""
    backend = method.mxfp8_dense_backend
    if backend.is_gfx95_dot_scaled():
        # dot_scaled reads canonical [N, K // 32] e8m0 bytes; block scales stay for direct readers
        if scale_u8 is not None:
            copy_or_rebind_param(layer, "weight_scale_inv_mx", scale_u8.contiguous())
        return
    if backend.is_gfx95_mxfp8_aiter_1x32():
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
            aiter_mxfp8_1x32_shape_tuned,
            aiter_preshuffle_supported,
        )

        n, k = layer.weight.shape
        keep_plain = getattr(layer, "keep_plain_weight_layout", False)
        is_float16 = getattr(layer, "orig_dtype", None) == torch.float16
        if keep_plain or is_float16:
            layer.mxfp8_aiter_use_dot_scaled = True
            layer.mxfp8_aiter_preshuffled = False
            layer.aiter_bpreshuffled = False
            return
        use_preshuffle = aiter_preshuffle_supported(n, k, "1x32")
        if backend.is_gfx95_mxfp8_aiter_1x32_auto():
            use_preshuffle = use_preshuffle and aiter_mxfp8_1x32_shape_tuned(n, k)
            layer.mxfp8_aiter_use_dot_scaled = not use_preshuffle
            if layer.mxfp8_aiter_use_dot_scaled:
                layer.mxfp8_aiter_preshuffled = False
                layer.aiter_bpreshuffled = False
                _log_mxfp8_aiter_1x32_route_once(n, k, "dot_scaled")
                return
        else:
            layer.mxfp8_aiter_use_dot_scaled = False
        if use_preshuffle and not getattr(layer.weight, "is_shuffled", False):
            from aiter.ops.shuffle import shuffle_weight

            # The [N, K/32] scales stay row-major.
            copy_or_rebind_param(
                layer, "weight", shuffle_weight(layer.weight.data, (16, 16))
            )
            layer.weight.is_shuffled = True
        layer.mxfp8_aiter_preshuffled = use_preshuffle
        layer.aiter_bpreshuffled = use_preshuffle
        if backend.is_gfx95_mxfp8_aiter_1x32_auto():
            _log_mxfp8_aiter_1x32_route_once(n, k, "aiter_preshuffled")
        return
    if backend.is_gfx95_mxfp8_aiter():
        # the weight stays [N, K]; aiter reads the block scales compact, one row per 32 output rows
        copy_or_rebind_param(
            layer,
            "weight_scale_mx_e8m0",
            ue8m0_weight_scale(layer.weight_scale_inv.data),
        )
        # This route leaves [N, K] where the native one rebinds to
        # [N/16, K/128, 2048], and the shape does not say which ran.
        layer.mxfp8_aiter_ready = True
        _prepare_flydsl_mxfp8(layer)
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
            aiter_preshuffle_supported,
        )

        n, k = layer.weight.shape
        layer.mxfp8_aiter_preshuffled = aiter_preshuffle_supported(n, k, "32x32")
        if layer.mxfp8_aiter_preshuffled:
            # same bytes in aiter's (16, 16) tile order; the scales stay compact row-major
            copy_or_rebind_param(
                layer, "weight", shuffle_weight(layer.weight.data, (16, 16))
            )
            # mxfp8_flydsl_gfx95 reads the plain [N, K] weight
            layer.weight_scale_mx_flydsl = None
        return
    assert backend.is_gfx95_mxfp8_native()
    n, k = layer.weight.shape
    layer.mxfp8_native_ready = False
    if native_route_supports(n, k):
        # same bytes in scaled-MFMA lane order
        shuffled, scale_ue8m0 = prepare_mxfp8_native_weight(
            layer.weight.data,
            layer.weight_scale_inv.data,
            method.weight_block_size,
        )
        copy_or_rebind_param(layer, "weight", shuffled.view(torch.float8_e4m3fn))
        copy_or_rebind_param(layer, "weight_scale_mx_e8m0", scale_ue8m0)
        layer.mxfp8_native_ready = True
    else:
        # a shape the native kernels do not tile keeps the bf16-dequant route
        copy_or_rebind_param(
            layer,
            "weight_bf16",
            dequant_block_fp8_weight_to_bf16(
                layer.weight.data,
                layer.weight_scale_inv.data,
                method.weight_block_size,
            ),
        )


def apply_dense(
    method, layer: torch.nn.Module, x, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    """Fp8LinearMethod.apply on a gfx950 route. x is a bf16 tensor, an (fp8, scale)
    tuple from a fused quant kernel, or one of the wrappers the fused producers emit."""
    backend = method.mxfp8_dense_backend
    if backend.is_gfx95_mxfp8_aiter_1x32():
        input_scale = None
        if isinstance(x, Mxfp8Activation):
            x, input_scale = x.q, x.scale
        elif isinstance(x, Fp8GridActivation):
            x = x.x
        elif isinstance(x, tuple):
            x, input_scale = x
        if layer.mxfp8_aiter_use_dot_scaled:
            return dot_scaled_mxfp8_blockscaled_linear(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale_inv,
                input_scale=input_scale,
                bias=bias,
                output_dtype=getattr(layer, "orig_dtype", None),
            )
        return method.w8a8_mxfp8_linear(
            input=x,
            weight=layer.weight,
            weight_scale_ue8m0=layer.weight_scale_inv,
            input_scale=input_scale,
            bias=bias,
            weight_preshuffled=layer.mxfp8_aiter_preshuffled,
        )
    mxfp8_ready = layer.block_fp8_mxfp8_ready
    native_route = mxfp8_ready and backend.is_gfx95_mxfp8_native()
    aiter_route = mxfp8_ready and backend.is_gfx95_mxfp8_aiter()
    # Unwrap the producer's operand: the native and aiter routes take fp8 + scales directly,
    # the native one also the fp8-grid bf16; the other routes quantize the plain tensor
    # themselves (per-32 rounding is idempotent, so the wrapper's rounding is exact for them).
    input_scale, on_fp8_grid = None, False
    if isinstance(x, Mxfp8Activation):
        if native_route or aiter_route:
            x, input_scale = x.q, x.scale
        else:
            x = dequant_mxfp8_to_bf16(x.q, x.scale)
    elif isinstance(x, Fp8GridActivation):
        x, on_fp8_grid = x.x, native_route
    elif isinstance(x, tuple):
        x, input_scale = x
    if native_route:
        return _apply_native(method, layer, x, bias, input_scale, on_fp8_grid)
    if aiter_route:
        if (
            layer.weight_scale_mx_flydsl is not None
            and x.numel() // x.shape[-1] >= _FLYDSL_MXFP8_MIN_M
        ):
            return _apply_flydsl_mxfp8(layer, x, bias, input_scale)
        return method.w8a8_mxfp8_linear(
            input=x,
            weight=layer.weight,
            weight_scale_ue8m0=layer.weight_scale_mx_e8m0,
            input_scale=input_scale,
            bias=bias,
            weight_preshuffled=getattr(layer, "mxfp8_aiter_preshuffled", False),
        )
    if mxfp8_ready and input_scale is None:
        return method.w8a8_mxfp8_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale_inv_mx,
            input_scale=None,
            bias=bias,
        )
    # a shape the gfx950 kernels do not tile, or a pre-quantized tuple off the native route
    return method.w8a8_block_fp8_linear(
        input=x,
        weight=layer.weight,
        block_size=method.weight_block_size,
        weight_scale=layer.weight_scale_inv,
        input_scale=input_scale,
        bias=bias,
    )


@functools.cache
def _flydsl_mxfp8_module():
    """The mxfp8_flydsl_gfx95 module, or None when FlyDSL is missing."""
    try:
        from sglang.kernels.ops.gemm import mxfp8_flydsl_gfx95
    except ImportError as e:
        logger.info("FlyDSL unavailable, MXFP8 prefill GEMMs stay on aiter: %s", e)
        return None
    return mxfp8_flydsl_gfx95


def _prepare_flydsl_mxfp8(layer: torch.nn.Module) -> None:
    """
    Weight scales in mxfp8_flydsl_gfx95's layout when the kernel takes this weight;
    weight_scale_mx_flydsl stays None otherwise.
    """
    n, k = layer.weight.shape
    if (
        k % 128
        or n % 8
        or not layer.weight.is_contiguous()
        or _flydsl_mxfp8_module() is None
    ):
        layer.weight_scale_mx_flydsl = None
        return
    # one row of block scales per output row
    rows = layer.weight_scale_mx_e8m0.repeat_interleave(32, dim=0)[:n]
    copy_or_rebind_param(
        layer, "weight_scale_mx_flydsl", _flydsl_mxfp8_module().mxfp8_scale_layout(rows)
    )


def _apply_flydsl_mxfp8(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: Optional[torch.Tensor],
    input_scale: Optional[torch.Tensor],
) -> torch.Tensor:
    """The aiter route's GEMM on mxfp8_flydsl_gfx95."""
    xq, xs = mxfp8_operand(x, input_scale)
    flydsl = _flydsl_mxfp8_module()
    out = flydsl.mxfp8_gemm(
        xq, flydsl.mxfp8_scale_layout(xs), layer.weight, layer.weight_scale_mx_flydsl
    )
    if bias is not None:
        out = out + bias
    return out.view(*x.shape[:-1], out.shape[-1])


def _apply_native(
    method,
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: Optional[torch.Tensor],
    input_scale: Optional[torch.Tensor] = None,
    input_on_fp8_grid: bool = False,
) -> torch.Tensor:
    """The native route (mxfp8_native_amd_gfx95); a layer whose shape the native
    kernels do not tile keeps the bf16-dequant route."""
    if layer.mxfp8_native_ready:
        # an fp8-grid bf16 input re-encodes exactly, so it needs no flag here
        return method.w8a8_mxfp8_linear(
            input=x,
            weight_shuffled=layer.weight.view(torch.uint8),
            weight_scale_ue8m0=layer.weight_scale_mx_e8m0,
            input_scale=input_scale,
            bias=bias,
        )
    if input_scale is not None:
        x = dequant_mxfp8_to_bf16(x, input_scale)
        input_on_fp8_grid = True
    return bf16_dequant_blockscaled_linear(
        x, layer.weight_bf16, bias=bias, input_on_fp8_grid=input_on_fp8_grid
    )
