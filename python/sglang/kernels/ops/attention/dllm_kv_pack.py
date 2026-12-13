# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Pack a CSR prefix and current K/V into capture-stable dense storage."""

import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.paged_rows import (
    kernel_page_size,
    page_and_row_stride,
    paged_row_offset,
)


@triton.jit
def _pack_kv(
    K,
    V,
    KB,
    VB,
    QO,
    KI,
    IDS,
    KD,
    VD,
    CU,
    H: tl.constexpr,
    D: tl.constexpr,
    KS: tl.constexpr,
    KH: tl.constexpr,
    VS: tl.constexpr,
    VH: tl.constexpr,
    KBS: tl.constexpr,
    KBH: tl.constexpr,
    VBS: tl.constexpr,
    VBH: tl.constexpr,
    KBP: tl.constexpr,
    VBP: tl.constexpr,
    TILE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    qs = tl.load(QO + row).to(tl.int64)
    qe = tl.load(QO + row + 1).to(tl.int64)
    ps = tl.load(KI + row).to(tl.int64)
    pe = tl.load(KI + row + 1).to(tl.int64)
    prefix = pe - ps
    length = prefix + qe - qs
    start = ps + qs
    offsets = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
    token, head, channel = offsets // (H * D), offsets // D % H, offsets % D
    slot = tl.load(IDS + ps + token, token < prefix, other=0).to(tl.int64)
    k_row = paged_row_offset(slot, KBP, KBS, PAGE_SIZE)
    v_row = paged_row_offset(slot, VBP, VBS, PAGE_SIZE)
    kp = tl.load(KB + k_row + head * KBH + channel, token < prefix, other=0)
    vp = tl.load(VB + v_row + head * VBH + channel, token < prefix, other=0)
    current = qs + token - prefix
    kc = tl.load(
        K + current * KS + head * KH + channel,
        (token >= prefix) & (token < length),
        other=0,
    )
    vc = tl.load(
        V + current * VS + head * VH + channel,
        (token >= prefix) & (token < length),
        other=0,
    )
    tl.store(
        KD + start * H * D + offsets, tl.where(token < prefix, kp, kc), token < length
    )
    tl.store(
        VD + start * H * D + offsets, tl.where(token < prefix, vp, vc), token < length
    )
    if tl.program_id(1) == 0:
        tl.store(CU + row, start)
        if row == tl.num_programs(0) - 1:
            tl.store(CU + row + 1, pe + qe)


def pack_prefix_current(k, v, kb, vb, qo, ki, ids, kd, vd, cu, max_length):
    """``kb`` / ``vb``: the cache, ``[slots, heads, dim]`` or
    ``[pages, page_size, heads, dim]``."""
    h, d = k.shape[1:]
    page_size = kernel_page_size(kb, vb)
    kb_page_stride, kb_row_stride = page_and_row_stride(kb, page_size)
    vb_page_stride, vb_row_stride = page_and_row_stride(vb, page_size)
    _pack_kv[(qo.numel() - 1, triton.cdiv(max_length * h * d, 1024))](
        k,
        v,
        kb,
        vb,
        qo,
        ki,
        ids,
        kd,
        vd,
        cu,
        h,
        d,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        kb_row_stride,
        kb.stride(-2),
        vb_row_stride,
        vb.stride(-2),
        kb_page_stride,
        vb_page_stride,
        TILE=1024,
        PAGE_SIZE=page_size,
    )
