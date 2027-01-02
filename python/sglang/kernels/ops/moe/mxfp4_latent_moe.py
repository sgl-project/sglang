"""Packed MXFP4 latent MoE for gfx1151 (non-gated soft-clamped relu2 experts).

Weights are the checkpoint's packed e2m1 nibbles with UE8M0 block-32 scales.
The reference path dequantizes on the fly inside Triton kernels so the
90B-parameter expert tensors stay packed in memory.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as _extra_libdevice


@triton.jit
def _decode_e2m1(nib):
    """Decode fp4 e2m1 nibbles (0..15) to float32 via bit construction."""
    nib = nib.to(tl.int32)
    sign = (nib >> 3) & 1
    mag = nib & 7
    # mag >= 2 are normals: exponent field = 126 + (mag >> 1), mantissa bit = mag & 1.
    normal = ((((mag >> 1) + 126) << 23) | ((mag & 1) << 22)).to(
        tl.float32, bitcast=True
    )
    val = tl.where(mag >= 2, normal, tl.where(mag == 1, 0.5, 0.0))
    return tl.where(sign != 0, -val, val)


@triton.jit
def _decode_ue8m0(scale_b):
    """UE8M0 scale byte -> float32 (exponent field is the byte itself)."""
    return (scale_b.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _decode_e2m1_scaled_bf16(nib, s_b):
    """e2m1 nibble * 2^(s_b - 127) -> bf16 built directly from exponent bits.

    bf16 is 1/8/7; the e2m1 normal exponent is 126 + (mag >> 1) and the mantissa
    bit lands at bit 6, so folding a UE8M0 scale is just an integer add on the
    exponent field (no float multiply or f32->bf16 cast).
    """
    mag = nib & 7
    exp = (s_b.to(tl.int32) - 1 + (mag >> 1)) << 7
    mant = tl.where(mag >= 2, mag & 1, 0) << 6
    bits = exp | mant
    bits = bits ^ ((nib & 8).to(tl.int32) << 12)
    bits = tl.where(mag == 0, 0, bits)
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _mxfp4_up_relu2_kernel(
    X,
    W,
    S,
    Ids,
    Out,
    stride_x_tok,
    stride_w_e,
    stride_w_row,
    stride_s_e,
    stride_s_row,
    stride_out_slot,
    TOPK: tl.constexpr,
    HIDDEN: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CLAMP: tl.constexpr,
):
    slot = tl.program_id(0)
    token = slot // TOPK
    kth = slot % TOPK
    expert = tl.load(Ids + token * TOPK + kth)
    valid = expert >= 0
    e = tl.maximum(expert, 0).to(tl.int64)

    rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    byte_cols = tl.arange(0, BLOCK_K // 2)
    G: tl.constexpr = BLOCK_K // 32
    gcols = tl.arange(0, G)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k0 in tl.range(0, HIDDEN, BLOCK_K):
        ke = k0 + 2 * byte_cols
        ko = ke + 1
        xe = tl.load(X + token * stride_x_tok + ke).to(tl.float32)
        xo = tl.load(X + token * stride_x_tok + ko).to(tl.float32)
        packed = tl.load(
            W
            + e * stride_w_e
            + rows[:, None] * stride_w_row
            + (k0 // 2 + byte_cols)[None, :]
        )
        scale = _decode_ue8m0(
            tl.load(
                S
                + e * stride_s_e
                + rows[:, None] * stride_s_row
                + (k0 // 32 + gcols)[None, :]
            )
        )
        we = _decode_e2m1(packed & 0xF)
        wo = _decode_e2m1(packed >> 4)
        prod = we * xe[None, :] + wo * xo[None, :]
        prod = tl.reshape(prod, (BLOCK_N, G, 16))
        acc += tl.sum(tl.sum(prod, axis=2) * scale, axis=1)

    clamped = CLAMP * _extra_libdevice.tanh(acc * (1.0 / CLAMP))
    relu = tl.maximum(clamped, 0.0)
    out = tl.where(valid, relu * relu, 0.0).to(Out.dtype.element_ty)
    tl.store(Out + slot.to(tl.int64) * stride_out_slot + rows, out)


@triton.jit
def _mxfp4_down_slot_kernel(
    H,
    W2,
    S2,
    Ids,
    Wts,
    Part,
    stride_h_slot,
    stride_w_e,
    stride_w_row,
    stride_s_e,
    stride_s_row,
    stride_part_slot,
    TOPK: tl.constexpr,
    HIDDEN: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    slot = tl.program_id(0)
    expert = tl.load(Ids + slot)
    rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    byte_cols = tl.arange(0, BLOCK_K // 2)
    G: tl.constexpr = BLOCK_K // 32
    gcols = tl.arange(0, G)
    e = tl.maximum(expert, 0).to(tl.int64)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k0 in tl.range(0, INTER, BLOCK_K):
        ke = k0 + 2 * byte_cols
        ko = ke + 1
        he = tl.load(H + slot * stride_h_slot + ke).to(tl.float32)
        ho = tl.load(H + slot * stride_h_slot + ko).to(tl.float32)
        packed = tl.load(
            W2
            + e * stride_w_e
            + rows[:, None] * stride_w_row
            + (k0 // 2 + byte_cols)[None, :]
        )
        scale = _decode_ue8m0(
            tl.load(
                S2
                + e * stride_s_e
                + rows[:, None] * stride_s_row
                + (k0 // 32 + gcols)[None, :]
            )
        )
        we = _decode_e2m1(packed & 0xF)
        wo = _decode_e2m1(packed >> 4)
        prod = we * he[None, :] + wo * ho[None, :]
        prod = tl.reshape(prod, (BLOCK_N, G, 16))
        acc += tl.sum(tl.sum(prod, axis=2) * scale, axis=1)

    weight = tl.load(Wts + slot) * (expert >= 0).to(tl.float32)
    tl.store(
        Part + slot.to(tl.int64) * stride_part_slot + rows,
        acc * weight,
        cache_modifier=".wb",
    )


@triton.jit
def _mxfp4_combine_kernel(
    Part,
    Out,
    stride_part_slot,
    stride_out_tok,
    TOPK: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for kth in tl.static_range(TOPK):
        slot = token * TOPK + kth
        acc += tl.load(Part + slot.to(tl.int64) * stride_part_slot + cols)
    tl.store(Out + token * stride_out_tok + cols, acc.to(Out.dtype.element_ty))


@triton.jit
def _mxfp4_up_grouped_kernel(
    X,
    W,
    S,
    Order,
    RowPtr,
    Out,
    stride_x_tok,
    stride_w_e,
    stride_w_row,
    stride_s_e,
    stride_s_row,
    stride_out_pos,
    TOPK: tl.constexpr,
    HIDDEN: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CLAMP: tl.constexpr,
):
    """Grouped up+relu2: one program per (expert, INTER tile); the expert's
    weight tile is decoded once per K-block and reused across BLOCK_M slots."""
    expert = tl.program_id(1)
    start = tl.load(RowPtr + expert)
    end = tl.load(RowPtr + expert + 1)
    if start >= end:
        return
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    byte_cols = tl.arange(0, BLOCK_K // 2)
    G: tl.constexpr = BLOCK_K // 32
    gcols = tl.arange(0, G)
    mrows = tl.arange(0, BLOCK_M)
    e = expert.to(tl.int64)

    for m0 in tl.range(start, end, BLOCK_M):
        pos = m0 + mrows
        pmask = pos < end
        slot = tl.load(Order + pos, mask=pmask, other=0)
        tok = slot // TOPK
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in tl.range(0, HIDDEN, BLOCK_K):
            packed = tl.load(
                W
                + e * stride_w_e
                + rows[:, None] * stride_w_row
                + (k0 // 2 + byte_cols)[None, :]
            )
            sb = tl.load(
                S
                + e * stride_s_e
                + rows[:, None] * stride_s_row
                + (k0 // 32 + gcols)[None, :]
            )
            s_b = tl.reshape(
                tl.broadcast_to(sb[:, :, None], (BLOCK_N, G, 16)),
                (BLOCK_N, BLOCK_K // 2),
            )
            we = _decode_e2m1_scaled_bf16(packed & 0xF, s_b)
            wo = _decode_e2m1_scaled_bf16(packed >> 4, s_b)
            ke = k0 + 2 * byte_cols
            xe = tl.load(
                X + tok[:, None] * stride_x_tok + ke[None, :],
                mask=pmask[:, None],
                other=0.0,
            )
            xo = tl.load(
                X + tok[:, None] * stride_x_tok + ke[None, :] + 1,
                mask=pmask[:, None],
                other=0.0,
            )
            acc = tl.dot(xe, tl.trans(we), acc)
            acc = tl.dot(xo, tl.trans(wo), acc)
        clamped = CLAMP * _extra_libdevice.tanh(acc * (1.0 / CLAMP))
        relu = tl.maximum(clamped, 0.0)
        out = (relu * relu).to(Out.dtype.element_ty)
        tl.store(
            Out + pos[:, None].to(tl.int64) * stride_out_pos + rows[None, :],
            out,
            mask=pmask[:, None],
        )


@triton.jit
def _mxfp4_down_grouped_kernel(
    H,
    W2,
    S2,
    Order,
    RowPtr,
    Wts,
    Part,
    stride_h_pos,
    stride_w_e,
    stride_w_row,
    stride_s_e,
    stride_s_row,
    stride_part_slot,
    TOPK: tl.constexpr,
    HIDDEN: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Grouped down: one program per (expert, HIDDEN tile), scatter-weighted
    back to the original slot row consumed by ``_mxfp4_combine_kernel``."""
    expert = tl.program_id(1)
    start = tl.load(RowPtr + expert)
    end = tl.load(RowPtr + expert + 1)
    if start >= end:
        return
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    byte_cols = tl.arange(0, BLOCK_K // 2)
    G: tl.constexpr = BLOCK_K // 32
    gcols = tl.arange(0, G)
    mrows = tl.arange(0, BLOCK_M)
    e = expert.to(tl.int64)

    for m0 in tl.range(start, end, BLOCK_M):
        pos = m0 + mrows
        pmask = pos < end
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in tl.range(0, INTER, BLOCK_K):
            packed = tl.load(
                W2
                + e * stride_w_e
                + rows[:, None] * stride_w_row
                + (k0 // 2 + byte_cols)[None, :]
            )
            sb = tl.load(
                S2
                + e * stride_s_e
                + rows[:, None] * stride_s_row
                + (k0 // 32 + gcols)[None, :]
            )
            s_b = tl.reshape(
                tl.broadcast_to(sb[:, :, None], (BLOCK_N, G, 16)),
                (BLOCK_N, BLOCK_K // 2),
            )
            we = _decode_e2m1_scaled_bf16(packed & 0xF, s_b)
            wo = _decode_e2m1_scaled_bf16(packed >> 4, s_b)
            ke = k0 + 2 * byte_cols
            he = tl.load(
                H + pos[:, None] * stride_h_pos + ke[None, :],
                mask=pmask[:, None],
                other=0.0,
            )
            ho = tl.load(
                H + pos[:, None] * stride_h_pos + ke[None, :] + 1,
                mask=pmask[:, None],
                other=0.0,
            )
            acc = tl.dot(he, tl.trans(we), acc)
            acc = tl.dot(ho, tl.trans(wo), acc)
        slot = tl.load(Order + pos, mask=pmask, other=0)
        weight = tl.load(Wts + pos, mask=pmask, other=0.0)
        tl.store(
            Part + slot[:, None].to(tl.int64) * stride_part_slot + rows[None, :],
            acc * weight[:, None],
            mask=pmask[:, None],
            cache_modifier=".wb",
        )


def _group_slots(topk_ids: torch.Tensor, topk_weights: torch.Tensor, experts: int):
    """Sort slots by expert id; invalid ids (-1) go to a trailing sentinel."""
    flat_ids = topk_ids.reshape(-1).to(torch.int32)
    weight = topk_weights.reshape(-1).float()
    key = torch.where(flat_ids >= 0, flat_ids, torch.full_like(flat_ids, experts))
    order = torch.argsort(key, stable=True).to(torch.int32)
    counts = torch.bincount(key, minlength=experts + 1)
    row_ptr = torch.empty(experts + 1, dtype=torch.int32, device=topk_ids.device)
    row_ptr[0] = 0
    row_ptr[1:] = counts[:experts].cumsum(0).to(torch.int32)
    sorted_w = weight[order].contiguous()
    return order.contiguous(), row_ptr, sorted_w


def mxfp4_latent_moe(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    clamp_limit: float = 16.0,
) -> torch.Tensor:
    """Non-gated MXFP4 experts: ``relu(clamp * tanh(x @ W1 / clamp))^2`` then
    weighted ``@ W2``. ``w1`` is ``[E, I, H/2]`` and ``w2`` is ``[E, H, I/2]``
    packed uint8; ``s1``/``s2`` carry UE8M0 block-32 scales.

    Decode (tokens <= 16) launches one program per token-expert slot; prefill
    groups the slots by expert so each expert's weights are read once.
    """
    tokens, hidden = x.shape
    experts, inter, w1_cols = w1.shape
    if w1_cols * 2 != hidden or w2.shape[0] != experts or w2.shape[1] != hidden:
        raise ValueError(
            f"Unexpected MXFP4 expert shapes w1={tuple(w1.shape)} w2={tuple(w2.shape)} "
            f"x={tuple(x.shape)}"
        )
    if tokens > 16:
        grouped = True
        block_n_up, block_k_up, num_warps_up = (64, 128, 4)
        block_n_down, block_k_down, num_warps_down = (64, 128, 4)
        block_m = 16
    else:
        grouped = False
        block_n_up, block_k_up, num_warps_up = (32, 128, 4)
        block_n_down, block_k_down, num_warps_down = (32, 512, 8)
        block_m = 1
    if (
        hidden % block_k_up
        or inter % block_k_down
        or inter % block_n_up
        or hidden % block_n_down
        or hidden % 256
    ):
        raise ValueError("Block sizes must divide expert dimensions.")
    topk = topk_ids.shape[1]
    x = x.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.float().contiguous()

    slots = tokens * topk
    workspace = torch.empty((slots, inter), dtype=torch.bfloat16, device=x.device)
    partial = torch.empty((slots, hidden), dtype=torch.float32, device=x.device)
    out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if grouped:
        order, row_ptr, sorted_w = _group_slots(topk_ids, topk_weights, experts)
        _mxfp4_up_grouped_kernel[(triton.cdiv(inter, block_n_up), experts)](
            x,
            w1,
            s1,
            order,
            row_ptr,
            workspace,
            x.stride(0),
            w1.stride(0),
            w1.stride(1),
            s1.stride(0),
            s1.stride(1),
            workspace.stride(0),
            TOPK=topk,
            HIDDEN=hidden,
            INTER=inter,
            BLOCK_M=block_m,
            BLOCK_N=block_n_up,
            BLOCK_K=block_k_up,
            CLAMP=float(clamp_limit),
            num_warps=num_warps_up,
        )
        _mxfp4_down_grouped_kernel[(triton.cdiv(hidden, block_n_down), experts)](
            workspace,
            w2,
            s2,
            order,
            row_ptr,
            sorted_w,
            partial,
            workspace.stride(0),
            w2.stride(0),
            w2.stride(1),
            s2.stride(0),
            s2.stride(1),
            partial.stride(0),
            TOPK=topk,
            HIDDEN=hidden,
            INTER=inter,
            BLOCK_M=block_m,
            BLOCK_N=block_n_down,
            BLOCK_K=block_k_down,
            num_warps=num_warps_down,
        )
        _mxfp4_combine_kernel[(tokens, triton.cdiv(hidden, 256))](
            partial,
            out,
            partial.stride(0),
            out.stride(0),
            TOPK=topk,
            HIDDEN=hidden,
            BLOCK=256,
            num_warps=2,
        )
        return out
    _mxfp4_up_relu2_kernel[(slots, triton.cdiv(inter, block_n_up))](
        x,
        w1,
        s1,
        topk_ids,
        workspace,
        x.stride(0),
        w1.stride(0),
        w1.stride(1),
        s1.stride(0),
        s1.stride(1),
        workspace.stride(0),
        TOPK=topk,
        HIDDEN=hidden,
        INTER=inter,
        BLOCK_N=block_n_up,
        BLOCK_K=block_k_up,
        CLAMP=float(clamp_limit),
        num_warps=num_warps_up,
    )
    _mxfp4_down_slot_kernel[(slots, triton.cdiv(hidden, block_n_down))](
        workspace,
        w2,
        s2,
        topk_ids,
        topk_weights,
        partial,
        workspace.stride(0),
        w2.stride(0),
        w2.stride(1),
        s2.stride(0),
        s2.stride(1),
        partial.stride(0),
        TOPK=topk,
        HIDDEN=hidden,
        INTER=inter,
        BLOCK_N=block_n_down,
        BLOCK_K=block_k_down,
        num_warps=num_warps_down,
    )
    _mxfp4_combine_kernel[(tokens, triton.cdiv(hidden, 256))](
        partial,
        out,
        partial.stride(0),
        out.stride(0),
        TOPK=topk,
        HIDDEN=hidden,
        BLOCK=256,
        num_warps=2,
    )
    return out
