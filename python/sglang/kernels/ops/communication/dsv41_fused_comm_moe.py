"""DeepSeek-V4.1-Flash routed experts on EP4 x SM90 with the expert-parallel gather and combine fused into the expert kernels.

Kernels: ``csrc/deepseek_v4/fused_comm_moe/decode_sm90.cuh`` (``load_jit``) and ``prefill_sm90.cuh`` (NVRTC, four tile forms; parts
derived from Humming, see ``THIRD_PARTY_NOTICES`` there).

Coverage: sm_90a; an EP group of 4 ranks on one node (NVLink peer access through symmetric memory), 96 local experts per rank, hidden
5120, intermediate 2304, top-6 with distinct expert ids per row (-1 = no expert), MXFP4 weights with E8M0 scales per 32, E4M3
activations with one fp32 scale per row, SwiGLU clamped at 10. One call: decode at most 2048 rows in all, prefill at most
``Layout.rows_rank`` rows per rank (2048 to 8192, sized by the workspace) and 8192 in all; ``run_split`` runs larger calls as several.
Results are bitwise repeatable (fixed k order, no split along K).

Per call (all 4 ranks call with the same global row counts):
  gather   the first kernel quantises this rank's rows to E4M3 and pushes them, with the fp32 amax, into the symmetric gathered buffer
           of every rank hosting one of the row's experts, then a per-row flag (epoch). Prefill: this overlaps the expert compute (rows
           with short experts go first; a tile starts when its rows are in place).
  experts  the GEMMs; the down epilogue writes each (row, k) result (bf16) straight into the OWNER rank's symmetric staging slot over
           NVLink (decode: in 128-byte lines, by the kernel's helper warps).
  combine  the owner tells every rank it is done, waits for all 4 and sums the valid k of each row in fixed k order in fp32.
Decode calls take the routing (global top-6 ids and weights) of ALL rows on every rank. Prefill calls take that of this rank's rows:
the first kernel sends the ids to every rank, and only a row's own rank needs its weights. Flags hold a device-side 64-bit call
counter, so CUDA graph replays and interleaved layers on the one workspace need no host state.
"""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

H, I, E, TOPK, W = 5120, 2304, 96, 6, 4
ROWS_ALL = (
    8192  # prefill: rows per call (sum over the ranks); the prefill kernels' MOE_MAXM
)
ROWS_RANK_MIN, ROWS_RANK_MAX = (
    2048,
    8192,
)  # prefill: bounds of the rows per rank of one call
MAXM_D = 2048  # decode: rows per call (sum over the ranks)
_SRC = (
    Path(__file__).resolve().parents[2]
    / "jit"
    / "csrc"
    / "deepseek_v4"
    / "fused_comm_moe"
)
_CACHE: dict = {}
_LOCK = threading.Lock()
_LAUNCH_LOCK = threading.Lock()


class Layout(NamedTuple):
    """Symmetric buffer layout of one workspace, shared with the kernels (they take every offset from here)."""

    prefill: bool
    rows_rank: int  # rows per rank of one call (decode: MAXM_D)

    @property
    def rows_all(self) -> int:  # rows per call, all ranks
        return ROWS_ALL if self.prefill else MAXM_D

    @property
    def xa_off(self) -> int:  # gathered E4M3 rows, then fp32 amax per row
        return self.rows_all * H

    @property
    def xg_bytes(self) -> int:
        return self.xa_off + self.rows_all * 4

    @property
    def stg_elems(self) -> int:  # bf16 staging[local row][k]
        return self.rows_rank * TOPK * H

    # int64 flags: row flags, done flags, call counters (local only); prefill: then a routing word per row and their flags.
    @property
    def f_done(self) -> int:
        return self.rows_all

    @property
    def f_ep(self) -> int:
        return self.rows_all + 8

    @property
    def f_route(self) -> int:
        return self.rows_all + 64

    @property
    def f_ints(self) -> int:
        return self.f_route + (self.rows_all + 64 if self.prefill else 0)


DECODE_LAYOUT = Layout(False, MAXM_D)


def prefill_layout(rows_per_rank: int) -> Layout:
    """The prefill layout for steps of at most ``rows_per_rank`` new rows per rank (0: no bound), kept in
    [ROWS_RANK_MIN, ROWS_RANK_MAX]; staging costs 60 KiB per row and rank. A step with more rows runs as several calls."""
    rows = ROWS_RANK_MAX if rows_per_rank <= 0 else rows_per_rank
    return Layout(True, min(max(rows, ROWS_RANK_MIN), ROWS_RANK_MAX))


def fits(layout: Layout, sizes: Sequence[int]) -> bool:
    """Whether one call of these per-rank row counts fits the kernels and the workspace."""
    if len(sizes) != W or min(sizes) < 0:
        return False
    if layout.prefill:
        return max(sizes) <= layout.rows_rank and sum(sizes) <= ROWS_ALL
    return sum(sizes) <= MAXM_D


# --------------------------------------------------------------------------- decode kernels


@cache_once
def _decode_module() -> Module:
    return load_jit(
        "dsv41_fused_comm_moe_decode_sm90",
        cuda_files=["deepseek_v4/fused_comm_moe/decode_sm90.cuh"],
        cuda_wrappers=[("run", "dsv41_fused_comm_moe_decode_sm90")],
        cuda_arch_policy="specific",
    )


# --------------------------------------------------------------------------- prefill kernels, NVRTC

# Tile forms (token rows, weight rows of a CTA), see the header of prefill_sm90.cuh.
SHORT, SINGLE, CLUSTER, FULL = (32, 256), (32, 512), (128, 256), (256, 128)
SHORT_M, BIG_M, SMALL_SHARE, CLAMP = 32, 640, 0.55, 10.0
# Gathered rows above which full 256-row tiles get their own launch (moe_route decides the same from M). Each rank computes the local
# slots of ALL gathered rows (the push only skips rows without a local expert), so the per-expert row counts are those of one rank.
FULL_M = 4096
FT = 256
WBLK_WORDS = (
    512 * 64 + 512 * 2
) // 4  # one stored (512 rows x 128 K) block: FP4 codes + 4-bit exponent offsets
SMEM = 227 * 1024
KERNELS_P = ("moe_route", "moe_comm", "moe_stream", "moe_sum")
ROUTE_CTAS = 9  # moe_route above 1024 rows: one for the tables, the others number the slots (<= RFL)
SUM_CTAS = 2  # moe_sum: persistent CTAs per SM
COMM_CTAS = 24  # moe_comm: persistent CTAs (one SM each)
GRP, HEADS, LAG = 4, 8, 16  # order of the full list, see moe_route
VT = H // 16


def _compile_p(form):
    from cuda.bindings import nvrtc

    defs = {"EXPERTS": E, "TOPK": TOPK, "HIDDEN": H, "INTER": I, "CLAMP": f"{CLAMP}f", "TILE": form[0], "ROWS": form[1], "FULL_M": FULL_M,
            "MAXM": ROWS_ALL, "GRP": GRP, "HEADS": HEADS, "LAG": LAG}  # fmt: skip
    opts = [
        "--gpu-architecture=sm_90a",
        "-std=c++17",
        "-default-device",
        "--diag-suppress=177",
    ] + [f"-DMOE_{k}={v}" for k, v in defs.items()]
    src = (_SRC / "prefill_sm90.cuh").read_bytes()
    err, prog = nvrtc.nvrtcCreateProgram(src, b"prefill_sm90.cuh", 0, None, None)
    if err != 0:
        raise RuntimeError(f"nvrtcCreateProgram: {err!r}")
    try:
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), [o.encode() for o in opts])
        if err != 0:
            _, n = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"{err!r}\n{log.decode(errors='replace')}")
        _, n = nvrtc.nvrtcGetCUBINSize(prog)
        code = bytearray(n)
        (err,) = nvrtc.nvrtcGetCUBIN(prog, code)
        if err != 0:
            raise RuntimeError(f"nvrtcGetCUBIN: {err!r}")
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    return bytes(code)


def _check(err, what):
    if err != 0:
        raise RuntimeError(f"{what}: {err!r}")


def _functions_p(dev, form):
    key = ("p", dev, form)
    if key in _CACHE:
        return _CACHE[key][1]
    from cuda.bindings import driver as cu

    # cuModuleLoadData loads into the current context: the primary context of `dev`, made current here.
    with torch.cuda.device(dev), _LOCK:
        torch.cuda.current_stream()
        if key not in _CACHE:
            ck = ("cubin", form)
            if ck not in _CACHE:
                _CACHE[ck] = _compile_p(form)
            err, mod = cu.cuModuleLoadData(_CACHE[ck])
            _check(err, "cuModuleLoadData")
            fs = []
            for k in KERNELS_P:
                err, f = cu.cuModuleGetFunction(mod, k.encode())
                _check(err, "cuModuleGetFunction")
                fs.append(f)
            (err,) = cu.cuFuncSetAttribute(
                fs[2],
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                SMEM,
            )
            _check(err, "cuFuncSetAttribute")
            _CACHE[key] = (mod, fs)
    return _CACHE[key][1]


class _Ptr(int):
    """A device address in the argument list of a launch; plain ints are passed as 32-bit values."""


# (function, grid, block, smem, cluster, pdl) -> (launch config, argument types): building them costs more than the launch.
_CFG = {}


def _launch(stream, f, grid, block, args, pdl, smem=0, cluster=1):
    from cuda.bindings import driver as cu

    key = (id(f), grid, block, smem, cluster, pdl)
    c = _CFG.get(key)
    if c is None:
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = smem
        attrs = []
        if pdl:
            at = cu.CUlaunchAttribute()
            at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            at.value.programmaticStreamSerializationAllowed = 1
            attrs.append(at)
        if cluster > 1:
            at = cu.CUlaunchAttribute()
            at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = (
                cluster,
                1,
                1,
            )
            attrs.append(at)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        # Every call site passes the same kinds of arguments.
        c = _CFG[key] = (
            cfg,
            tuple([ctypes.c_int if type(a) is int else ctypes.c_void_p for a in args]),
        )
    cfg, types = c
    with _LAUNCH_LOCK:  # the cached config is shared: set the stream and launch at once
        cfg.hStream = stream
        (err,) = cu.cuLaunchKernelEx(cfg, f, (tuple(args), types), 0)
    _check(err, "cuLaunchKernelEx")


def _padded_rows(M, big):
    s = M * TOPK
    return s + (63 if big else 31) * min(s, E)


def exponent_window_misses(w: torch.Tensor, s: torch.Tensor) -> int:
    """Blocks with a non-zero code that both layouts would re-round, in MXFP4 codes w [n, R, K/2] (u8) with E8M0 exponents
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


def build(device: torch.device, prefill: bool) -> None:
    """Compile and load the kernels of one mode, so that no call compiles."""
    if prefill:
        for form in (SHORT, SINGLE, CLUSTER, FULL):
            _functions_p(device.index, form)
    else:
        _decode_module()


# --------------------------------------------------------------------------- weights


def _decode_relayout(w: torch.Tensor, s: torch.Tensor, rows: torch.Tensor):
    """w [n, R, K/2] MXFP4 (low nibble first), s [n, R, K/32] ue8m0, rows [tiles, 2, 4, 8, 2] = checkpoint row of tile t,
    warpgroup, warp, row pair, member (MMA rows r, r + 8) -> blocks [n, tiles, K/128, 8448] u8, residual factor [n]. The matrices
    have no ``exponent_window_misses``."""
    n, K, T = w.shape[0], w.shape[2] * 2, rows.shape[0]
    KB = K // 128
    si = s.int()
    # The range ends at the largest exponent of a block with a non-zero code, as in the prefill layout: a block of zeros
    # holds no value, and its exponent above the others would push them out of the range (an all-zero matrix keeps its own).
    nz = (w & 0x77).view(n, w.shape[1], K // 32, 16).amax(-1) > 0
    smax = torch.where(nz, si, -1).flatten(1).amax(1)
    smax = torch.where(smax < 0, si.flatten(1).amax(1), smax)
    lo = torch.maximum(si.flatten(1).amin(1), smax - 11)  # 12 exponent levels fit E4M3
    off = (si - lo[:, None, None] + 1).clamp(
        1, 12
    )  # only zero blocks clamp; FP4 x 2^(off - 6)
    resid = torch.exp2((lo - 1 - 127 + 6).float())
    flat = rows.flatten()
    codes = torch.stack((w & 15, w >> 4), -1).flatten(-2)[:, flat]  # [n, R, K]
    mag, sign = (codes & 7).int(), (codes >> 3).int()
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


def _prefill_relayout(w, s, rows, K):
    """One expert: codes [R, K/2] u8 + exponents [R, K/32] u8 -> blocks [R/512, K/128, WBLK] as int32, and log2 of the residual scale. The matrix has
    no ``exponent_window_misses``."""
    w, s = w[rows], s[rows].int()
    R = w.shape[0]
    c = torch.stack((w & 15, w >> 4), -1).view(R, K // 32, 32)
    nz = (c & 7).amax(-1) > 0
    emin = torch.where(nz, s, 0).amax() - 11
    off = (s - emin + 1).clamp(
        1, 12
    )  # blocks without a non-zero code may sit above the range: their codes are 0
    mag = c & 7
    neg = torch.where(mag > 0, c >> 3, 0)
    T, KC = R // 512, K // 128
    # K inside a 128 chunk: logical k = j*32 + (v*2 + pp)*8 + half*4 + code, so that lane j of a warp only holds scale group j
    f = lambda t: t.view(
        T, 8, 4, 2, 8, KC, 4, 2, 2, 2, 4
    ).long()  # tile, m-chunk, warp, h, g, kc, j, v, pp, half, code
    b = torch.arange(4, device=w.device)
    word = 0
    m, n = f(mag), f(neg)
    for half in (0, 1):
        word = (
            word
            | (m.select(9, half) << (4 * (4 * half + b))).sum(-1)
            | (n.select(9, half) << (4 * (2 * b + half) + 3)).sum(-1)
        )
    # tile, mc, warp, h, g, kc, j, v, pp -> tile, kc, mc, v, warp, g, j, pp, h
    word = word.permute(0, 5, 1, 7, 2, 4, 6, 8, 3).reshape(T, KC, -1)
    # offsets: one u32 per math thread [wg, warp, g, j] = 8 nibbles [local m-chunk, h]
    o = off.view(T, 2, 4, 4, 2, 8, KC, 4).long()  # tile, wg, mc, warp, h, g, kc, j
    sh = 4 * torch.arange(8, device=w.device).view(4, 2)  # [mc, h]
    o = (o.permute(0, 6, 1, 3, 5, 7, 2, 4) << sh).sum((-1, -2)).reshape(T, KC, -1)
    out = torch.cat((word, o), -1)
    out = torch.where(out >= 1 << 31, out - (1 << 32), out).int()
    return out, (emin - 122).float()


def prefill_weight_rows(device):
    """Row orders of the prefill layout: 8 up rows, then the 8 gate rows of the same channels (a thread holds both); down rows:
    stored row g*128 + q*64 + w*16 + r holds output channel g*128 + w*32 + q*16 + r, so that a math warp holds 32 contiguous channels
    of an output row with two 64-row blocks per warpgroup, 16 with one (16-byte stores in the epilogue)."""
    gate = torch.arange(I, device=device).view(I // 8, 8)
    rows13 = torch.stack((gate + I, gate), 1).flatten()
    R = torch.arange(H, device=device)
    rows2 = R // 128 * 128 + R % 64 // 16 * 32 + R % 128 // 64 * 16 + R % 16
    return rows13, rows2


def prepare_prefill_weights(w13, w13_scale, w2, w2_scale, ep_rank: int) -> dict:
    """The prefill kernels' layout of one layer (w13 = [gate; up]; one expert's temporaries at a time)."""
    dev = w13.device
    if (w13.shape[0], w2.shape[1], w13.shape[1] // 2) != (E, H, I):
        raise ValueError(
            f"prefill layout is built for {E} experts x {2 * I} x {H}, got {tuple(w13.shape)} / {tuple(w2.shape)}"
        )
    rows13, rows2 = prefill_weight_rows(dev)
    torch.cuda.empty_cache()  # keep the weight buffers out of larger cached blocks
    b13 = torch.empty(
        (E, 2 * I // 512, H // 128, WBLK_WORDS), dtype=torch.int32, device=dev
    )
    b2 = torch.empty((E, H // 512, I // 128, WBLK_WORDS), dtype=torch.int32, device=dev)
    res = torch.empty((E, 2), dtype=torch.float32, device=dev)
    for e in range(E):
        b13[e], r13 = _prefill_relayout(w13[e], w13_scale[e], rows13, H)
        b2[e], r2 = _prefill_relayout(w2[e], w2_scale[e], rows2, I)
        res[e, 0], res[e, 1] = torch.exp2(r13), torch.exp2(r2)
    return {"w13": b13, "w2": b2, "res": res, "lo": int(ep_rank) * E}


# --------------------------------------------------------------------------- calls


def _common_ptrs(ws):
    xg, fl, lay = ws.xg, ws.fl, ws.layout
    return (
        xg,
        [p + lay.xa_off for p in xg],
        fl,
        ws.stg,
        [p + 8 * lay.f_done for p in fl],
    )


def _run_decode(ws, st, x, ids, tw, sizes, out):
    mod, r, M, lay = _decode_module(), ws.rank, sum(sizes), ws.layout
    xg, xa, rf, stg, dn = _common_ptrs(ws)
    ptrs = (
        xg + xa + rf + stg + dn + [ws.fl[r] + 8 * lay.f_ep, ws.fl[r] + 8 * lay.f_done]
    )
    call = lambda work: mod.run(
        st["w13"], st["w2"], st["r13"], st["r2"], x, ids, tw, out, work, ptrs, sizes, r, ws.sms
    )  # fmt: skip
    empty = lambda n: torch.empty((n,), dtype=torch.uint8, device=x.device)
    if M not in ws.work_d:
        ws.work_d[M] = call(empty(0))
    call(empty(ws.work_d[M]))


def _run_prefill(ws, st, x, ids, tw, sizes, out):
    # These kernels take raw addresses: nothing else checks the tensors.
    n = sizes[ws.rank]
    for t, shape, dtype in (
        (x, (n, H), torch.bfloat16),
        (ids, (n, TOPK), torch.int32),
        (tw, (n, TOPK), torch.float32),
    ):
        if t.shape != shape or t.dtype != dtype or not t.is_contiguous():
            raise ValueError(
                f"fused-comm MoE: expected contiguous {shape} {dtype}, got {tuple(t.shape)} {t.dtype}"
            )
    r, dev = ws.rank, x.device
    M, mr, a0 = sum(sizes), sizes[r], sum(sizes[:r])
    big = M > BIG_M
    P, S = _padded_rows(M, big), M * TOPK
    parts = (E + S // 256) * 2 if big else E + S // 32
    parts_f = S // FT + E
    nrdy = (P + 15) // 16  # tile parts start at multiples of 16 rows
    route, comm, stream, ssum = _functions_p(
        dev.index, CLUSTER if big else SINGLE if M > SHORT_M else SHORT
    )
    sz = {"ctl": 128 + 8 * parts, "ent": 32 * parts, "ctl_s": 128 + 8 * E, "ent_s": 32 * E, "ctl_f": 128 + 8 * parts_f, "ent_f": 32 * parts_f,
          "slot": 4 * S, "rowp": 4 * M, "rdy": 4 * nrdy,
          "sx": 4 * P, "amax": 4 * P, "qs": 4 * P, "ymap": 4 * P, "xq": H * P, "act": 2 * I * P, "qact": I * P}  # fmt: skip
    off, n = {}, 0
    for k, v in sz.items():
        off[k] = n
        n += (v + 1023) // 1024 * 1024
    wsb = torch.empty(n, dtype=torch.uint8, device=dev)
    base, hs = wsb.data_ptr(), torch._C._cuda_getCurrentRawStream(dev.index)
    a = {k: _Ptr(base + o) for k, o in off.items()}
    ctas = ws.sms
    xg, xa, rf, stg, dn = (list(map(_Ptr, v)) for v in _common_ptrs(ws))
    fl = ws.fl[r]
    ep, done = _Ptr(fl + 8 * ws.layout.f_ep), _Ptr(fl + 8 * ws.layout.f_done)
    pa = [sum(sizes[:q]) for q in (1, 2, 3)]
    tail = (
        a["ymap"],
        *stg,
        ep,
        a["rdy"],
        xg[r],
        xa[r],
        rf[r],
        a["rowp"],
        a["slot"],
        a["ctl"],
        M,
        *pa,
    )
    data = (
        _Ptr(st["w13"].data_ptr()),
        _Ptr(st["w2"].data_ptr()),
        a["xq"],
        a["sx"],
        a["amax"],
        a["act"],
        a["qact"],
        a["qs"],
        _Ptr(0),
    )
    large, small, full = (
        (a["ctl"], a["ent"]),
        (a["ctl_s"], a["ent_s"]),
        (a["ctl_f"], a["ent_f"]),
    )
    fin = [_Ptr(base + 12 + 4 * i) for i in range(4)]  # ctl->finished
    xp, idp = _Ptr(x.data_ptr()), _Ptr(ids.data_ptr())
    rt = [_Ptr(p + 8 * ws.layout.f_route) for p in ws.fl]
    # reads ids of the op before: no early start
    _launch(hs, route, ROUTE_CTAS if M > 1024 else 1, 1024, (idp, *rt, r, M, st["lo"], _Ptr(st["res"].data_ptr()), *large, *small, *full, a["slot"], ep,
                                                             a["rowp"], a["rdy"], nrdy, *pa), False)  # fmt: skip
    nc = min(
        COMM_CTAS, max(1, (mr + 11) // 12)
    )  # few rows: at least 4 for each of the 3 lanes of a CTA
    _launch(
        hs,
        comm,
        nc,
        3 * VT,
        (xp, ep, *xg, *xa, *rf, mr, a0, r, a["rowp"], a["ctl"], *pa, M),
        True,
    )
    if big:
        # 32-row items on a part of the SMs, full 256-row tiles (above FULL_M), the other tiles on clusters, the rest of the
        # 32-row items on all SMs; each launch ends after the one before.
        nn, pairs = int(ctas * SMALL_SHARE), ctas // 2 * 2
        stream_s, stream_f = (
            _functions_p(dev.index, SINGLE)[2],
            _functions_p(dev.index, FULL)[2],
        )
        _launch(
            hs,
            stream_s,
            nn,
            384,
            (*data, *small, fin[0], _Ptr(0), 0, *tail),
            True,
            SMEM,
        )
        prev, waits = fin[0], nn
        if M > FULL_M:
            _launch(
                hs,
                stream_f,
                pairs,
                384,
                (*data, *full, fin[1], prev, waits, *tail),
                True,
                SMEM,
                2,
            )
            prev, waits = fin[1], pairs
        _launch(
            hs,
            stream,
            pairs,
            384,
            (*data, *large, fin[2], prev, waits, *tail),
            True,
            SMEM,
            2,
        )
        _launch(
            hs,
            stream_s,
            ctas,
            384,
            (*data, *small, fin[3], fin[2], pairs, *tail),
            True,
            SMEM,
        )
    else:
        _launch(
            hs,
            stream,
            ctas,
            384,
            (*data, *large, fin[0], _Ptr(0), 0, *tail),
            True,
            SMEM,
        )
    c_done = _Ptr(base + 36)  # ctl->c_done
    _launch(hs, ssum, max(1, min(mr, SUM_CTAS * ctas)), VT, (stg[r], idp, _Ptr(tw.data_ptr()), _Ptr(out.data_ptr()), ep, done, *dn, mr, r,
                                                             c_done, nc), True)  # fmt: skip


def run(
    ws,
    st: dict,
    x: torch.Tensor,
    ids: torch.Tensor,
    tw: torch.Tensor,
    sizes: Sequence[int],
) -> torch.Tensor:
    """One fused call. ``ws``: the srt workspace (rank, layout, sms, symmetric addresses xg / stg / fl, work_d); ``st``: the layer's
    weights in this mode's layout; x: this rank's ``sizes[rank]`` rows (bf16); ids / tw: the routing (int32 global expert ids, fp32
    weights) of all ``sum(sizes)`` rows, rank 0's rows first (decode), or of this rank's rows (prefill). Returns this rank's rows
    of the routed sum over all ranks."""
    r, M = ws.rank, sum(sizes)
    out = torch.empty((sizes[r], H), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out
    if ws.layout.prefill:
        _run_prefill(ws, st, x, ids, tw, sizes, out)
    else:
        _run_decode(ws, st, x, ids, tw, sizes, out)
    return out


def split_rows(layout: Layout, sizes: Sequence[int]) -> int:
    """Rows per rank of each part of a call that does not fit (``run_split``): the most for which every part fits, so a solo
    rank's rows fill each part alone."""
    cap, total = (layout.rows_rank, ROWS_ALL) if layout.prefill else (MAXM_D, MAXM_D)
    lo, hi = 1, cap
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (
            (mid, hi) if sum(min(mid, s) for s in sizes) <= total else (lo, mid - 1)
        )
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
    if fits(ws.layout, sizes) and (rows == 0 or max(sizes, default=0) <= rows):
        return run(ws, st, x, ids, tw, sizes)
    most = split_rows(ws.layout, sizes)
    rows = rows or most
    if not 0 < rows <= most:
        raise ValueError(
            f"fused-comm MoE: no split of {rows} rows per rank (sizes {sizes})"
        )
    r, prefill = ws.rank, ws.layout.prefill
    starts = [sum(sizes[:q]) for q in range(W)]
    outs = []
    for j in range(0, max(sizes), rows):
        part = [max(0, min(rows, s - j)) for s in sizes]
        own = lambda t: t[j : j + part[r]].contiguous()
        every = lambda t: torch.cat(
            [t[a + j : a + j + n] for a, n in zip(starts, part)]
        )
        pick = own if prefill else every
        outs.append(run(ws, st, own(x), pick(ids), pick(tw), part))
    return torch.cat(outs) if len(outs) > 1 else outs[0]
