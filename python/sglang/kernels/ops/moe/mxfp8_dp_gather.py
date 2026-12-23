"""Gather both MXFP8 expert operands and materialized routing on saturated DP prefill rows."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8

H, K = 6144, 8
GROUPS = H // 32
META = H // 8 + 2 * GROUPS + 8 * K


@lru_cache(maxsize=8)
def _shared_quant_lut(device):
    """Map routed byte and shared-code parity to the unique shared byte.

    The shared group absmax floor corresponds to an E8M0 scale code of 85.
    Rounding the routed cell center to the shared scale gives one of at most
    two adjacent codes. Its side of that center identifies the other code.
    """
    code = torch.arange(256, dtype=torch.int32, device="cpu")[None, :]
    magnitude = (code & 127).to(torch.uint8).view(torch.float8_e4m3fn).float()
    routed_exp = torch.arange(256, dtype=torch.int32, device="cpu")[:, None]
    gap = torch.clamp(routed_exp - 85, max=0)
    center = torch.ldexp(magnitude.expand(256, 256), gap.expand(256, 256))
    rounded = center.to(torch.float8_e4m3fn)
    coarse = rounded.view(torch.uint8).int()
    adjacent = coarse + torch.where(center > rounded.float(), 1, -1)
    parity = torch.arange(2, dtype=torch.int32, device="cpu")
    selected = torch.where(
        (coarse[:, :, None] & 1) == parity, coarse[:, :, None], adjacent[:, :, None]
    )
    return (selected | (code[:, :, None] & 128)).to(torch.uint8).to(device=device)


@triton.jit
def _pack(
    r,
    s,
    rs,
    ds,
    scores,
    ids,
    out,
    groups: tl.constexpr,
    meta: tl.constexpr,
    k: tl.constexpr,
    dstride: tl.constexpr,
    B: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    cols = tile * B + tl.arange(0, B)
    h: tl.constexpr = groups * 32
    valid = cols < h
    rq = tl.load(r + row * h + cols, valid, 0)
    sq = tl.load(s + row * h + cols, valid, 0)
    parities = ((rq ^ sq) & 1).to(tl.uint32)
    shifts = tl.arange(0, 8)[None, :]
    v = tl.sum(tl.reshape(parities, (B // 8, 8)) << shifts, axis=1)
    p = tile * (B // 8) + tl.arange(0, B // 8)
    tl.store(out + row * meta + p, v, p < h // 8)
    g = tile * (B // 32) + tl.arange(0, B // 32)
    a = tl.load(rs + row * groups + g, g < groups, 0)
    d = tl.load(
        ds.to(tl.pointer_type(tl.uint8)) + row * 4 + (g // 4) * dstride * 4 + (g % 4),
        g < groups,
        0,
    )
    # FlashInfer clamps NaNs before converting to E4M3. Reserve both NaN
    # wire bytes to retain the shared path's NaN including its sign.
    has_nan = (sq & 127) == 127
    if tl.sum(has_nan.to(tl.int32), 0):
        tl.store(r + row * h + cols, sq, valid & has_nan)
    if tl.sum((a == 254).to(tl.int32), 0):
        infgroup = tl.reshape(tl.broadcast_to((a == 254)[:, None], (B // 32, 32)), (B,))
        rtag = tl.where(rq == 126, 2, rq >> 7)
        low = sq & 3
        packed = (rtag << 3) | ((sq >> 7) << 2) | low
        tl.store(r + row * h + cols, packed, valid & infgroup)
    tl.store(out + row * meta + h // 8 + g, a, g < groups)
    tl.store(out + row * meta + h // 8 + groups + g, d, g < groups)
    if tile == 0:
        pos = tl.arange(0, k)
        score = tl.load(scores + row * k + pos)
        expert = tl.load(ids + row * k + pos)
        ep = (out + row * meta + h // 8 + 2 * groups).to(tl.pointer_type(tl.int32))
        tl.store(ep + pos, score.to(tl.int32, bitcast=True))
        tl.store(ep + k + pos, expert)


@triton.jit
def _unpack(
    r,
    side,
    lut,
    s,
    rs,
    ds,
    scores,
    ids,
    groups: tl.constexpr,
    meta: tl.constexpr,
    k: tl.constexpr,
    dstride: tl.constexpr,
    B: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    c = tile * B + tl.arange(0, B)
    h: tl.constexpr = groups * 32
    rq = tl.load(r + row * h + c, c < h, 0)
    g = tile * (B // 32) + tl.arange(0, B // 32)
    a = tl.load(side + row * meta + h // 8 + g, g < groups, 0)
    d = tl.load(side + row * meta + h // 8 + groups + g, g < groups, 0)
    tl.store(rs + row * groups + g, a, g < groups)
    tl.store(
        ds.to(tl.pointer_type(tl.uint8)) + row * 4 + (g // 4) * dstride * 4 + (g % 4),
        d,
        g < groups,
    )
    # Regular finite blocks share both FP8 data and corresponding UE8M0 scale.
    # Keep the LUT and bit-plane off the common memory path.
    sq = rq
    if tl.sum((a != d).to(tl.int32), 0):
        f = tl.load(side + row * meta + c // 8, c < h, 0)
        parity = ((f >> (c % 8)) ^ rq) & 1
        scale2 = tl.broadcast_to(a[:, None], (B // 32, 32))
        li = (
            tl.reshape(scale2, (B,)).to(tl.int32) * 256 + rq.to(tl.int32)
        ) * 2 + parity
        sq = tl.load(lut + li, c < h, 0)
    # Reserved NaN bytes outside infinite-scale groups restore the routed
    # upper saturation value and the shared NaN. On ordinary blocks neither
    # this path nor the infinite-scale path writes back into gathered route.
    encoded_nan = (rq & 127) == 127
    if tl.sum(encoded_nan.to(tl.int32), 0):
        sq = tl.where(encoded_nan, rq, sq)
        tl.store(r + row * h + c, 126, (c < h) & encoded_nan)
    if tl.sum((a == 254).to(tl.int32), 0):
        infgroup = tl.reshape(tl.broadcast_to((a == 254)[:, None], (B // 32, 32)), (B,))
        rtag = rq >> 3
        recovered_r = tl.where(rtag == 2, 126, rtag << 7)
        low = rq & 3
        recovered_s = tl.where(low == 0, 0, 124 + low) | ((rq & 4) << 5)
        sq = tl.where(infgroup, recovered_s, sq)
        tl.store(r + row * h + c, recovered_r, (c < h) & infgroup)
    tl.store(s + row * h + c, sq, c < h)
    if tile == 0:
        pos = tl.arange(0, k)
        ep = (side + row * meta + h // 8 + 2 * groups).to(tl.pointer_type(tl.int32))
        tl.store(scores + row * k + pos, tl.load(ep + pos).to(tl.float32, bitcast=True))
        tl.store(ids + row * k + pos, tl.load(ep + k + pos))


def quant(x):
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    r, rs = flashinfer_mxfp8_quantize(x, False)
    s, ds = sglang_per_token_group_quant_fp8(
        x, 32, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True
    )
    return (
        r.view(torch.uint8),
        s.view(torch.uint8),
        rs.view(torch.uint8).reshape(x.size(0), GROUPS),
        ds,
    )


def local_side(row, device):
    return torch.empty((row, META), dtype=torch.uint8, device=device)


def outputs(m, device):
    s = torch.empty((m, H), dtype=torch.uint8, device=device)
    rs = torch.empty((m, GROUPS), dtype=torch.uint8, device=device)
    ds = torch.empty((GROUPS // 4, m), dtype=torch.int32, device=device).T
    scores = torch.empty((m, K), dtype=torch.float32, device=device)
    ids = torch.empty((m, K), dtype=torch.int32, device=device)
    return s, rs, ds, scores, ids


def pack(q, gate, side, B=1024):
    r, s, rs, ds = q
    scores, ids = gate
    _pack[(r.size(0), triton.cdiv(H, B))](
        r, s, rs, ds, scores, ids, side, GROUPS, META, K, ds.stride(1), B
    )


def unpack(r, side, lut, results, B=1024):
    s, rs, ds, scores, ids = results
    _unpack[(r.size(0), triton.cdiv(H, B))](
        r, side, lut, s, rs, ds, scores, ids, GROUPS, META, K, ds.stride(1), B
    )


def gather_mxfp8_inputs(x, topk, group, sizes):
    local = quant(x)
    side = local_side(x.size(0), x.device)
    pack(local, (topk.topk_weights, topk.topk_ids), side)
    global_rows = sum(sizes)
    route = torch.empty((global_rows, H), dtype=torch.uint8, device=x.device)
    global_side = local_side(global_rows, x.device)
    group.all_gatherv(local[0], sizes=sizes, output=route)
    group.all_gatherv(side, sizes=sizes, output=global_side)
    shared, route_scale, shared_scale, scores, ids = results = outputs(
        global_rows, x.device
    )
    unpack(route, global_side, _shared_quant_lut(x.device), results)
    return (
        route.view(torch.float8_e4m3fn),
        route_scale,
        shared.view(torch.float8_e4m3fn),
        shared_scale,
        scores,
        ids,
    )
