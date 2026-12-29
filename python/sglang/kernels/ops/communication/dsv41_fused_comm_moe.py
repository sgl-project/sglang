"""DeepSeek-V4.1-Flash routed experts on EP4 x SM90 with the expert-parallel gather and combine fused into the expert kernels (decode).

Kernels: ``csrc/deepseek_v4/fused_comm_moe/decode_sm90.cuh`` (``load_jit``; see ``THIRD_PARTY_NOTICES`` there).

Coverage: sm_90a; an EP group of 4 ranks on one node (NVLink peer access through symmetric memory), 96 local experts per rank, hidden
5120, intermediate 2304, top-6 with distinct expert ids per row (-1 = no expert), MXFP4 weights with E8M0 scales per 32, E4M3
activations with one fp32 scale per row, SwiGLU clamped at 10. One call: at most 2048 rows in all; ``run_split`` runs larger calls as
several. Results are bitwise repeatable (fixed k order, no split along K).

Per call (all 4 ranks call with the same global row counts):
  gather   the first kernel quantises this rank's rows to E4M3 and pushes them, with the fp32 amax, into the symmetric gathered buffer
           of every rank hosting one of the row's experts, then a per-row flag (epoch).
  experts  the GEMMs; the down epilogue writes each (row, k) result (bf16) straight into the OWNER rank's symmetric staging slot over
           NVLink, in 128-byte lines, by the kernel's helper warps.
  combine  the owner tells every rank it is done, waits for all 4 and sums the valid k of each row in fixed k order in fp32.
The routing (global top-6 ids and weights of ALL rows) must be known on every rank before the call. Flags hold a device-side call
counter compared as a wrapping difference, so CUDA graph replays and interleaved layers on the one workspace need no host state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

H, I, E, TOPK, W = 5120, 2304, 96, 6, 4
MAXM = 2048  # rows per call (sum over the ranks)

# Symmetric buffer layouts, shared with the kernels.
XA_OFF = MAXM * H  # gathered E4M3 rows, then fp32 amax per row
XG_BYTES = XA_OFF + MAXM * 4
STG_ELEMS = MAXM * TOPK * H  # bf16 staging[local row][k]
# int32 flags: row flags, done flags, epochs (local only).
F_DONE, F_EP, F_INTS = MAXM, MAXM + 8, MAXM + 64


def fits(sizes: Sequence[int]) -> bool:
    """Whether one call of these per-rank row counts fits the kernels and the workspace."""
    return len(sizes) == W and min(sizes) >= 0 and sum(sizes) <= MAXM


@cache_once
def _decode_module() -> Module:
    return load_jit(
        "dsv41_fused_comm_moe_decode_sm90",
        cuda_files=["deepseek_v4/fused_comm_moe/decode_sm90.cuh"],
        cuda_wrappers=[("run", "dsv41_fused_comm_moe_decode_sm90")],
        cuda_arch_policy="specific",
    )


def exponent_window_misses(w: torch.Tensor, s: torch.Tensor) -> int:
    """Blocks with a non-zero code that the layout would re-round, in MXFP4 codes w [n, R, K/2] (u8) with E8M0 exponents
    s [n, R, K/32] (u8): each expert matrix keeps the 12 exponent levels up to its largest exponent of a block with a non-zero
    code. Expected 0 for the target layers of the V4.1-Flash checkpoints (largest spread: 0910 9, 1214 11)."""
    n, R, KB = s.shape
    misses = torch.zeros((), dtype=torch.int64, device=w.device)
    for e in range(0, n, 8):  # 8 experts at a time: the temporaries stay near 100 MB
        we, se = w[e : e + 8], s[e : e + 8].int()
        nz = (we & 0x77).view(se.shape[0], R, KB, 16).amax(-1) > 0
        top = torch.where(nz, se, -1).flatten(1).amax(1)
        misses += (nz & (se < (top - 11)[:, None, None])).sum()
    return int(misses)


def build() -> None:
    """Compile and load the kernels, so that no call compiles."""
    _decode_module()


# --------------------------------------------------------------------------- weights

_FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _decode_rewrite_lut(device) -> torch.Tensor:
    """[12 + delta range, 8] magnitude codes of FP4 value * 2^-delta, nearest, ties away from zero."""
    v = torch.tensor(_FP4, dtype=torch.float64)
    mid = (v[1:] + v[:-1]) / 2
    t = v[None] * torch.exp2(-torch.arange(256, dtype=torch.float64))[:, None]
    return torch.bucketize(t, mid, right=True).to(torch.uint8).to(device)


def _decode_relayout(w: torch.Tensor, s: torch.Tensor, rows: torch.Tensor):
    """w [n, R, K/2] MXFP4 (low nibble first), s [n, R, K/32] ue8m0, rows [tiles, 2, 4, 8, 2] = checkpoint row of tile t,
    warpgroup, warp, row pair, member (MMA rows r, r + 8) -> blocks [n, tiles, K/128, 8448] u8, residual factor [n]."""
    n, K, T = w.shape[0], w.shape[2] * 2, rows.shape[0]
    KB = K // 128
    si = s.int()
    # The range ends at the largest exponent of a block with a non-zero code: a block of zeros
    # holds no value, and its exponent above the others would push them out of the range (an all-zero matrix keeps its own).
    nz = (w & 0x77).view(n, w.shape[1], K // 32, 16).amax(-1) > 0
    smax = torch.where(nz, si, -1).flatten(1).amax(1)
    smax = torch.where(smax < 0, si.flatten(1).amax(1), smax)
    lo = torch.maximum(
        si.flatten(1).amin(1), smax - 11
    )  # 12 exponent levels fit E4M3; lower blocks are re-rounded
    c = torch.maximum(si, lo[:, None, None])
    delta, off = (
        (c - si),
        (c - lo[:, None, None] + 1).clamp(max=12),
    )  # off in 1..12 (only zero blocks clamp); FP4 x 2^(off - 6)
    resid = torch.exp2((lo - 1 - 127 + 6).float())
    flat = rows.flatten()
    codes = torch.stack((w & 15, w >> 4), -1).flatten(-2)[:, flat]  # [n, R, K]
    mag, sign = (codes & 7).long(), (codes >> 3).int()
    mag = _decode_rewrite_lut(w.device)[
        delta[:, flat].repeat_interleave(32, -1).long(), mag
    ].int()
    sh_m = (
        (torch.arange(2)[:, None] * 16 + torch.arange(4) * 4).int().to(w.device)
    )  # [half, e]
    sh_s = (7 - torch.arange(2)[:, None] * 4 + torch.arange(4) * 8).int().to(w.device)
    v = lambda t: t.view(
        n, T, 2, 4, 8, 2, KB, 4, 4, 2, 4
    )  # t w wl pr i | kb q j half e: operand column 32 j + 16 half + 4 q + e
    word = ((v(mag) << sh_m) | (v(sign) << sh_s)).sum(
        (-2, -1), dtype=torch.int64
    )  # t w wl pr i kb q j
    word = word.permute(0, 1, 6, 2, 3, 4, 7, 8, 5)  # n t kb w wl pr q j i
    word = (
        torch.where(word >= 1 << 31, word - (1 << 32), word).int().reshape(n, T, KB, -1)
    )
    o = (
        off[:, flat]
        .view(n, T, 2, 4, 8, 2, KB, 4)
        .permute(0, 1, 6, 2, 3, 4, 7, 5)
        .reshape(n, T, KB, 256, 2)
    )  # one byte per thread
    o = (o[..., 0] | (o[..., 1] << 4)).to(torch.uint8).contiguous().view(torch.int32)
    return torch.cat((word, o), -1).contiguous().view(torch.uint8), resid


def prepare_decode_weights(w13, w13_scale, w2, w2_scale) -> dict:
    """The decode kernels' layout of one layer from the FP4 codes (u8, w13 = [gate; up]) and E8M0 scales (u8) of the local experts:
    blocks of 2 x 64 weight rows, gate and up rows of a channel in one row pair; 0.97x the checkpoint bytes."""
    dev = w13.device
    if (w13.shape[0], w13.shape[1], w2.shape[1]) != (E, 2 * I, H):
        raise ValueError(
            f"decode layout is built for {E} experts x {2 * I} x {H}, got {tuple(w13.shape)} / {tuple(w2.shape)}"
        )
    t, w, wl, pr, i = torch.meshgrid(
        *(torch.arange(k) for k in (2 * I // 128, 2, 4, 8, 2)), indexing="ij"
    )
    c = (
        64 * t + 32 * w + 8 * wl + pr
    )  # operand column of the down GEMM = 128 b + 16 c + 4 q + e, model channel 128 b + 32 q + 4 c + e
    up = (
        c // 128 * 128 + c // 4 % 4 * 32 + c % 128 // 16 * 4 + c % 4 + I * i
    )  # member 0 = gate row, 1 = up row of that channel
    t, w, wl, pr, i = torch.meshgrid(
        *(torch.arange(k) for k in (H // 128, 2, 4, 8, 2)), indexing="ij"
    )
    down = 128 * t + 64 * w + 16 * wl + 2 * pr + i
    st = {}
    for name, codes, scales, rows, K in (
        ("w13", w13, w13_scale, up.to(dev), H),
        ("w2", w2, w2_scale, down.to(dev), I),
    ):
        torch.cuda.empty_cache()  # else buf lands in a larger cached block and pins the rest of it (163 MiB per layer)
        buf = torch.empty(
            (E, rows.shape[0], K // 128, 8448), dtype=torch.uint8, device=dev
        )
        res = torch.empty((E,), dtype=torch.float32, device=dev)
        for e in range(0, E, 4):
            buf[e : e + 4], res[e : e + 4] = _decode_relayout(
                codes[e : e + 4], scales[e : e + 4], rows
            )
        st[name], st["r" + name[1:]] = buf, res
    torch.cuda.empty_cache()
    return st


# --------------------------------------------------------------------------- calls


def _common_ptrs(ws):
    xg, fl = ws.xg, ws.fl
    return (xg, [p + XA_OFF for p in xg], fl, ws.stg, [p + 4 * F_DONE for p in fl])


def _run_decode(ws, st, x, ids, tw, sizes, out):
    mod, r = _decode_module(), ws.rank
    M = sum(sizes)
    xg, xa, rf, stg, dn = _common_ptrs(ws)
    fl = ws.fl[r]
    ptrs = (
        xg
        + xa
        + rf
        + stg
        + dn
        + [fl + 4 * F_EP, fl + 4 * F_DONE, x.data_ptr(), out.data_ptr()]
    )
    if M not in ws.work_d:
        empty = torch.empty((0,), dtype=torch.uint8, device=x.device)
        ws.work_d[M] = mod.run(
            st["w13"],
            st["w2"],
            st["r13"],
            st["r2"],
            ids,
            tw,
            empty,
            ptrs,
            sizes,
            r,
            ws.sms,
        )
    work = torch.empty((ws.work_d[M],), dtype=torch.uint8, device=x.device)
    mod.run(
        st["w13"],
        st["w2"],
        st["r13"],
        st["r2"],
        ids,
        tw,
        work,
        ptrs,
        sizes,
        r,
        ws.sms,
    )


def run(
    ws,
    st: dict,
    x: torch.Tensor,
    ids: torch.Tensor,
    tw: torch.Tensor,
    sizes: Sequence[int],
) -> torch.Tensor:
    """One fused call. ``ws``: the srt workspace (rank, sms, symmetric addresses xg / stg / fl, work_d); ``st``: the layer's
    weights in the kernels' layout; x: this rank's ``sizes[rank]`` rows (bf16); ids / tw: the routing of all ``sum(sizes)`` rows, rank 0's
    rows first (int32 global expert ids, fp32 weights). Returns this rank's rows of the routed sum over all ranks."""
    sizes = [int(v) for v in sizes]
    r = ws.rank
    if (
        not fits(sizes)
        or x.shape != (sizes[r], H)
        or ids.shape != (sum(sizes), TOPK)
        or tw.shape != ids.shape
        or (x.dtype, ids.dtype, tw.dtype)
        != (torch.bfloat16, torch.int32, torch.float32)
        or not (x.is_contiguous() and ids.is_contiguous() and tw.is_contiguous())
    ):
        raise ValueError(
            f"fused-comm MoE call does not fit: sizes {sizes}, x {tuple(x.shape)} {x.dtype}, ids {tuple(ids.shape)} "
            f"{ids.dtype}, weights {tuple(tw.shape)} {tw.dtype} (bf16 x, int32 ids, fp32 weights, contiguous)"
        )
    out = torch.empty((sizes[r], H), dtype=torch.bfloat16, device=x.device)
    if sum(sizes) == 0:
        return out
    _run_decode(ws, st, x, ids, tw, sizes, out)
    return out


def split_rows(sizes: Sequence[int]) -> int:
    """Rows per rank of each part of a call that does not fit (``run_split``): the most for which every part holds at most MAXM
    rows in all, so a solo rank's rows fill each part alone."""
    lo, hi = 1, MAXM
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if sum(min(mid, s) for s in sizes) <= MAXM else (lo, mid - 1)
    return lo


def run_split(
    ws,
    st: dict,
    x: torch.Tensor,
    ids: torch.Tensor,
    tw: torch.Tensor,
    sizes: Sequence[int],
    rows: int = 0,
) -> torch.Tensor:
    """``run`` on calls of at most ``rows`` rows per rank (default ``split_rows``; rank q's rows j*rows.. of each part, in order). Every
    rank splits the same way from the global sizes. A call that fits runs as one call."""
    sizes = [int(v) for v in sizes]
    if fits(sizes) and (rows == 0 or max(sizes, default=0) <= rows):
        return run(ws, st, x, ids, tw, sizes)
    rows = rows or split_rows(sizes)
    if not 0 < rows <= split_rows(sizes):
        raise ValueError(
            f"fused-comm MoE: no split of {rows} rows per rank (sizes {sizes})"
        )
    r = ws.rank
    if x.shape != (sizes[r], H) or ids.shape != (sum(sizes), TOPK):
        raise ValueError(
            f"fused-comm MoE call does not fit: sizes {sizes}, x {tuple(x.shape)}, ids {tuple(ids.shape)}"
        )
    starts = [sum(sizes[:q]) for q in range(W)]
    outs = []
    for j in range(0, max(sizes), rows):
        part = [max(0, min(rows, s - j)) for s in sizes]
        pick = lambda t: torch.cat([t[a + j : a + j + n] for a, n in zip(starts, part)])
        outs.append(
            run(ws, st, x[j : j + part[r]].contiguous(), pick(ids), pick(tw), part)
        )
    return torch.cat(outs) if len(outs) > 1 else outs[0]
