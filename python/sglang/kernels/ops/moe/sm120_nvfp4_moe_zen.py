# SPDX-License-Identifier: Apache-2.0
"""Unified SM120 NVFP4 SwiGLU MoE kernel (W4A16 decode + fused NVFP4 1L/2L prefill)."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

_E = 256
_TOP_K = 8
_H = 2048
_I = 512
_MAX_DECODE_T = 16


def is_sm120_nvfp4_moe_zen_available(device: Optional[torch.device] = None) -> bool:
    """Return True when running on an NVIDIA Blackwell RTX (SM120/SM121) GPU."""
    if not torch.cuda.is_available():
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major == 12 and minor in (0, 1)


@cache_once
def _zen_moe_module():
    args = make_cpp_args(_E, _TOP_K, _H, _I)
    mod = load_jit(
        "sm120_nvfp4_moe_zen",
        *args,
        cuda_files=["moe/sm120_nvfp4_moe_zen.cuh"],
        cuda_wrappers=[
            ("init", f"sglang::Sm120Nvfp4MoeZen<{args}>::init"),
            ("run_decode", f"sglang::Sm120Nvfp4MoeZen<{args}>::run_decode"),
            (
                "run_prefill_1l_bm64",
                f"sglang::Sm120Nvfp4MoeZen<{args}>::run_prefill_1l_bm64",
            ),
            (
                "run_prefill_1l_bm128",
                f"sglang::Sm120Nvfp4MoeZen<{args}>::run_prefill_1l_bm128",
            ),
            (
                "run_prefill_2l_bm64",
                f"sglang::Sm120Nvfp4MoeZen<{args}>::run_prefill_2l_bm64",
            ),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )
    # Configure dynamic shared memory once outside CUDA graph capture.
    mod.init()
    return mod


def _align256(n: int) -> int:
    return (n + 255) & ~255


def nvfp4_moe_zen(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    quant_scales: list[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    mode: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run unified SM120 ZenMoE (W4A16 decode for T<=16, NVFP4 1L/2L prefill for T>16)."""
    T = x.shape[0]
    device = x.device
    mod = _zen_moe_module()

    if out is None:
        out = torch.empty((T, _H), dtype=torch.bfloat16, device=device)

    ids_i32 = (
        topk_ids
        if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )
    weights_f32 = (
        topk_weights
        if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )

    gs1 = quant_scales[0].view(-1)
    w13_sf = quant_scales[1].view(torch.uint8).view(-1)
    g1_alpha = quant_scales[2].view(-1)
    gs2 = quant_scales[3].view(-1)
    w2_sf = quant_scales[4].view(torch.uint8).view(-1)
    g2_alpha = quant_scales[5].view(-1)
    w13_u8 = w13.view(torch.uint8)
    w2_u8 = w2.view(torch.uint8)

    TR = T * _TOP_K
    if T <= _MAX_DECODE_T:
        max_active = min(_E, TR)
        ws_i32 = torch.empty(
            1 + 2 * max_active + 2 * max_active * _MAX_DECODE_T,
            dtype=torch.int32,
            device=device,
        )
        ws_f32 = torch.empty(
            max_active * _MAX_DECODE_T, dtype=torch.float32, device=device
        )
        ws_bf16 = torch.empty(TR * (_I + _H), dtype=torch.bfloat16, device=device)
        mod.run_decode(
            x,
            w13_u8,
            w13_sf,
            g1_alpha,
            gs1,
            w2_u8,
            w2_sf,
            g2_alpha,
            gs2,
            ids_i32,
            weights_f32,
            ws_i32,
            ws_f32,
            ws_bf16,
            out,
        )
        return out

    two_limb = mode == 2
    bm = 128 if (not two_limb and T > 3072) else 64
    max_m_tiles = _E + (TR + bm - 1) // bm
    limbs = 2 if two_limb else 1
    u8_bytes = limbs * (
        _align256(T * (_H // 2))
        + _align256(T * (_H // 16))
        + _align256(TR * (_I // 2))
        + _align256(TR * (_I // 16))
    )
    ws_u8 = torch.empty(u8_bytes, dtype=torch.uint8, device=device)
    ws_i32 = torch.empty(
        34 * _E + TR + max_m_tiles + 1, dtype=torch.int32, device=device
    )
    ws_f32 = torch.empty(TR + T, dtype=torch.float32, device=device)

    if two_limb:
        fn = mod.run_prefill_2l_bm64
    elif bm == 128:
        fn = mod.run_prefill_1l_bm128
    else:
        fn = mod.run_prefill_1l_bm64

    fn(
        x,
        w13_u8,
        w13_sf,
        g1_alpha,
        gs1,
        w2_u8,
        w2_sf,
        g2_alpha,
        gs2,
        ids_i32,
        weights_f32,
        ws_u8,
        ws_i32,
        ws_f32,
        out,
    )
    return out


def try_zen_nvfp4_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    quant_scales: Optional[list[torch.Tensor]],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    mode: int,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Dispatch ZenMoE-SM120 when shape, dtype, alignment, and scales match."""
    if (
        mode in (1, 2)
        and quant_scales is not None
        and len(quant_scales) == 6
        and x.ndim == 2
        and x.shape[0] >= 1
        and x.shape[1] == _H
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and x.dtype == output_dtype == torch.bfloat16
        and w13.shape == (_E, 2 * _I, _H // 2)
        and w13.is_contiguous()
        and w2.shape == (_E, _H, _I // 2)
        and w2.is_contiguous()
        and topk_ids.shape == (x.shape[0], _TOP_K)
        and topk_weights.shape == (x.shape[0], _TOP_K)
        and quant_scales[0].numel() == 1
        and quant_scales[2].numel() == _E
        and quant_scales[3].numel() == 1
        and quant_scales[5].numel() == _E
        and all(s.is_contiguous() for s in quant_scales)
        and (
            out is None
            or (
                out.shape == x.shape
                and out.dtype == output_dtype
                and out.is_contiguous()
                and out.device == x.device
                and out.data_ptr() % 16 == 0
            )
        )
    ):
        return nvfp4_moe_zen(
            x,
            w13,
            w2,
            quant_scales,
            topk_ids,
            topk_weights,
            mode=mode,
            out=out,
        )
    return None
