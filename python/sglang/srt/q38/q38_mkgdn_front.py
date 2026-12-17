# SPDX-License-Identifier: Apache-2.0
"""FN TP4/TP1 BF16 projection and T4 verify convolution for B1/B2/B3.

Only target verify B1/B2/B3, T4, no tree and no accept-offset. Caller retains the
native path otherwise. This module owns no weights or state copies.
"""
from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass.cute import experimental as cute_ext
from cutlass.cute.runtime import from_dlpack
from .q38_mkgdn_front_core import MkGdnFront

_CACHE = {}


def _view(t, align=2):
    return from_dlpack(t.detach(), assumed_align=align)


def _split_k(rows, channels, width):
    """In-kernel split-K factor. TP4 (channels 2560, 65 M tiles); TP1 (channels 10240) only with
    SGLANG_Q38_GDN_FRONT_SPLITK_TP1=1: its 258 M tiles are 1.22 tiles per SM on VR200's 212 SMs, so the SMs
    with two tiles stream twice the bytes (LLMK1)."""
    split = int(os.environ.get("SGLANG_Q38_GDN_FRONT_SPLITK", "1") or 1)
    tp1 = channels == 10240 and os.environ.get("SGLANG_Q38_GDN_FRONT_SPLITK_TP1", "0") == "1"
    if split <= 1 or (channels != 2560 and not tp1) or rows < int(
            os.environ.get("SGLANG_Q38_GDN_FRONT_SPLITK_MIN_ROWS", "16")):
        return 1
    if split not in (2, 4) or (width // 128) % split:
        raise ValueError(f"SGLANG_Q38_GDN_FRONT_SPLITK={split}: K tiles {width // 128} need split 2 or 4")
    return split


def run(x, packed_weight, conv_weight, conv_bias, conv_state, state_indices,
        window, intermediate_indices, pad_slot=-1):
    """Return packed BF16[M,Npacked] and convolved BF16[M,Nqkv].

    State/window are mutated exactly at their supplied strides. Padded sequence
    (-1 by default) leaves conv output/state/windows undefined/unmodified, as
    the native conv; z/b/a projection still executes. All packed output
    columns currently contain the raw BF16 projection, including q/k/v.
    PDL consumers must issue their existing grid-dependency wait.
    """
    rows, width = x.shape
    channels = conv_weight.shape[0]
    # G4 (SGLANG_Q38_MK_GDN_ROWS32): TP4 M20-M32, 5..8 requests in one 32-token tile.
    g4 = (rows in (20, 24, 28, 32) and channels == 2560
          and os.environ.get("SGLANG_Q38_MK_GDN_ROWS32", "0") == "1")
    if ((rows not in (4, 8, 12) and not (
            rows == 16 and channels == 2560
            and os.environ.get("SGLANG_Q38C_MK_GDN_WIDE", "0") == "1") and not g4)
            or width != 2560 or channels not in (2560, 10240)):
        raise ValueError('MK_GDN front requires M4/M8/M12; TP4 M16 needs MK_GDN_WIDE, M20-M32 MK_GDN_ROWS32')
    hv = channels // 128 * 3 // 5
    packed_width = channels + hv * 128 + 2 * hv
    if packed_weight.shape != (packed_width, 2560):
        raise ValueError('incorrect packed projection shape')
    if x.dtype != torch.bfloat16 or packed_weight.dtype != torch.bfloat16:
        raise ValueError('native BF16 projection is required')
    if conv_weight.shape != (channels, 4) or conv_state.shape[1] != channels:
        raise ValueError('native width-four convolution required')
    if conv_state.shape[2] < 3 or window.shape[1:4] != (4, channels, 3):
        raise ValueError('native three-history/four-step window required')
    packed = torch.empty((rows, packed_width), device=x.device, dtype=x.dtype)
    conv_out = torch.empty((rows, channels), device=x.device, dtype=x.dtype)
    # GEMM kernel-M = output channel; kernel-N = token. No repack/copy.
    a = packed_weight.unsqueeze(-1)
    b = x.unsqueeze(-1)
    c = packed.t().unsqueeze(-1)
    bias = conv_weight[:, 0] if conv_bias is None else conv_bias
    tensors = (a, b, c, c, conv_weight, bias, conv_state,
               state_indices, window, intermediate_indices, conv_out)
    stages = (int(os.environ.get("Q38_GDNPROJ_FRONT_STAGES", "6"))
              if rows == 4 and channels == 2560 else 6)
    split_k = _split_k(rows, channels, width)
    if split_k > 1:
        # Split 4 at 4 stages keeps two CTAs per SM (260 CTAs in one wave).
        stages = int(os.environ.get("SGLANG_Q38_GDN_FRONT_SPLITK_STAGES",
                                    "6" if split_k == 2 else "4"))
    cta_n = 8 if rows == 4 else 32 if g4 else 16
    if g4:
        # A 64x32 stage is 24 KB: 8 stages leave room for sE (4 KB) and a split-4 mailbox (24 KB) in 227 KB.
        stages = min(stages, 8)
    # GDN1 CP (read per call, in the compile key; same bits): conv inputs loaded before the PDL wait.
    conv_pre = os.environ.get("SGLANG_Q38_GDN_FRONT_CONV_PRE", "0") == "1"
    key = (stages, split_k, conv_pre, x.device.index, conv_bias is not None, int(pad_slot),
           tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in tensors))
    args = tuple(_view(t, 16 if i in (0, 1, 2, 3) else 2)
                 for i, t in enumerate(tensors))
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    compiled = _CACHE.get(key)
    if compiled is None:
        import logging
        logging.getLogger(__name__).info("STACK8_FRONT_COMPILE stages=%d rows=%d channels=%d conv_pre=%d arch=%s", stages, rows, channels, int(conv_pre), torch.cuda.get_device_capability(x.device))
        op = MkGdnFront(
            cta_m=64, cta_n=cta_n, cta_k=128, num_ab_stage=stages,
            use_2cta=False, use_pdl=True, has_bias=False,
            out_dtype=cutlass.BFloat16, split_k=split_k)
        op.qkv_channels = channels
        op.verify_rows = rows
        op.conv_has_bias = conv_bias is not None
        op.pad_slot = int(pad_slot)
        op.conv_preload = conv_pre
        compiled = cute_ext.compile(op, *args, stream)
        _CACHE[key] = compiled
        if split_k > 1:
            m_tiles = -(-packed_width // 64)
            print(f"Q38_GDN_FRONT_SPLITK_ENGAGED rows={rows} split_k={split_k} ctas={m_tiles * split_k} "
                  f"(m_tiles={m_tiles} x split={split_k}, cluster 1x{split_k}x1) stages={stages} "
                  f"k_tiles_per_cta={width // 128 // split_k} kernel={op!r} "
                  f"capturing={int(torch.cuda.is_current_stream_capturing())}", flush=True)
        if g4:
            print(f"G4_MKGDN_ENGAGED site=front rows={rows} cta_n={cta_n} stages={stages} split_k={split_k} "
                  f"ctas={-(-packed_width // 64) * split_k} kernel={op!r}", flush=True)
    compiled(*args, stream)
    return packed, conv_out
