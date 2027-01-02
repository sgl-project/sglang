# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM vllm/models/minimax_m3/nvidia/ops/qkv_index_fused_epilogue.py
"""The MiniMax-M3 QKV + index projection of 1-128 decode rows with the head
norms, RoPE, FP8 queries and the NVFP4 cache writes as its epilogue.

One SM100 MXFP8 GEMM (tcgen05, accumulator in tensor memory) over the fused
projection weight ``[Q | K | V | index-Q | index-K]``. A 128 x 128 output tile
is one head of every row, so the grid is one CTA per head and a thread of the
epilogue owns one row of one head: it never writes the projection itself.

Unlike the kernel it is adapted from, the epilogue reproduces SGLang's
unfused chain bit for bit. It first rounds the accumulator to BF16 (what the
plain GEMM stores), then applies the arithmetic of
``fused_gemma_qknorm_rope.cuh`` and ``nvfp4_store_kv_index.cuh`` operation for
operation: the sum of squares in the order a warp reduces it there (lane l
holds elements l, l + 32, l + 64, l + 96), the contractions those kernels
compile to written out with explicit rounding (ptxas would otherwise fuse a
multiply into the next add), the NVFP4 scale without a floor. The caches are
SGLang's: main ``[page, kv head, row, .]`` payload and scale buffers for K and
for V, index ``[page, row, .]``.

Warps: 4 epilogue, one MMA, one TMA. ``small_m`` (up to
64 rows) keeps only 64 rows of the activation per pipeline stage, which buys
two more weight stages, and puts the first weight stages in flight before the
PDL wait.
"""

from __future__ import annotations

import functools

import cutlass
import torch
from cutlass import (
    BFloat16,
    Boolean,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    cute,
)
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.attention.cute_utils import _tcgen05, simple_tma_copy

HEAD_DIM = 128
MAX_ROWS = 128  # one M tile
SMALL_M_ROWS = 64
PAGE_SIZE = 128
_PAYLOAD = HEAD_DIM // 2  # bytes of one head row
_SCALE = HEAD_DIM // 16
# epilogue outputs are read by other kernels: stores bypass L1
_NO_L1_ALLOC = dict(level1_eviction_priority="evict_no_allocate")


# ---------------------------------------------------------------------------
# PTX with explicit rounding: the epilogue's bits must not depend on what
# ptxas decides to fuse.
# ---------------------------------------------------------------------------


def _f32_asm(text: str, *operands, loc=None, ip=None) -> Float32:
    values = [Float32(o).ir_value(loc=loc, ip=ip) for o in operands]
    out = llvm.inline_asm(
        T.f32(),
        values,
        text,
        "=f" + ",f" * len(values),
        has_side_effects=False,
        is_align_stack=False,
    )
    return Float32(out)


@dsl_user_op
def _mul(a, b, *, loc=None, ip=None) -> Float32:
    return _f32_asm("mul.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _add(a, b, *, loc=None, ip=None) -> Float32:
    return _f32_asm("add.rn.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _fma(a, b, c, *, loc=None, ip=None) -> Float32:
    return _f32_asm("fma.rn.f32 $0, $1, $2, $3;", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def _neg(a, *, loc=None, ip=None) -> Float32:
    return _f32_asm("neg.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def _rsqrt(a, *, loc=None, ip=None) -> Float32:
    return _f32_asm("rsqrt.approx.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def _rcp(a, *, loc=None, ip=None) -> Float32:
    return _f32_asm("rcp.approx.ftz.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def _e4m3(x, *, loc=None, ip=None):
    """``x`` as E4M3 (round to nearest, saturating): (the byte, its value)."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(x).ir_value(loc=loc, ip=ip)],
        "{\n\t"
        ".reg .b16 p, h0, h1;\n\t"
        ".reg .b32 h;\n\t"
        ".reg .f32 z;\n\t"
        "mov.f32 z, 0f00000000;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 p, z, $2;\n\t"
        "cvt.rn.f16x2.e4m3x2 h, p;\n\t"
        "mov.b32 {h0, h1}, h;\n\t"
        "cvt.f32.f16 $1, h0;\n\t"
        "cvt.u32.u16 $0, p;\n\t"
        "and.b32 $0, $0, 255;\n\t"
        "}\n",
        "=r,=f,f",
        has_side_effects=False,
        is_align_stack=False,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _mask_f32(x, keep, *, loc=None, ip=None) -> Float32:
    """``x`` when ``keep`` (0 or 1) is 1, else +0."""
    out = llvm.inline_asm(
        T.f32(),
        [Float32(x).ir_value(loc=loc, ip=ip), Int32(keep).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 m, b; neg.s32 m, $2; mov.b32 b, $1; and.b32 b, b, m; mov.b32 $0, b; }",
        "=f,f,r",
        has_side_effects=False,
        is_align_stack=False,
    )
    return Float32(out)


# ---------------------------------------------------------------------------
# tcgen05 / mbarrier pieces the shared cute_utils does not have
# ---------------------------------------------------------------------------


def _mxfp8_idesc(mma_m: int, mma_n: int):
    return Uint32((mma_n >> 3 << 17) | (1 << 23) | (mma_m >> 7 << 27))


@dsl_user_op
def _mma_mxfp8(
    d_tmem,
    a_desc,
    b_desc,
    idesc,
    sfa_tmem,
    sfb_tmem,
    enable_input_d,
    *,
    loc=None,
    ip=None,
):
    with cute.arch.elect_one():
        nvvm.tcgen05_mma_block_scale(
            nvvm.Tcgen05MMAKind.MXF8F6F4,
            _tcgen05.NVVM_CTA_GROUP_MAP[1],
            _tcgen05._make_tmem_llvm_ptr(d_tmem, loc=loc, ip=ip),
            Uint64(a_desc).ir_value(loc=loc, ip=ip),
            Uint64(b_desc).ir_value(loc=loc, ip=ip),
            Int32(idesc).ir_value(loc=loc, ip=ip),
            Boolean(enable_input_d).ir_value(loc=loc, ip=ip),
            _tcgen05._make_tmem_llvm_ptr(sfa_tmem, loc=loc, ip=ip),
            _tcgen05._make_tmem_llvm_ptr(sfb_tmem, loc=loc, ip=ip),
            block_scale=nvvm.Tcgen05MMABlockScale.DEFAULT,
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def _cp_scales(tmem, sdesc, *, loc=None, ip=None) -> None:
    """One 128-row x 4-group scale atom from shared memory to tensor memory."""
    with cute.arch.elect_one():
        nvvm.tcgen05_cp(
            nvvm.Tcgen05CpShape.SHAPE_32x128b,
            _tcgen05._make_tmem_llvm_ptr(tmem, loc=loc, ip=ip),
            Uint64(sdesc).ir_value(loc=loc, ip=ip),
            group=_tcgen05.NVVM_CTA_GROUP_MAP[1],
            multicast=nvvm.Tcgen05CpMulticast.WARPX4,
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def _commit(mbar, *, loc=None, ip=None) -> None:
    with cute.arch.elect_one():
        nvvm.tcgen05_commit(
            mbar.to_llvm_ptr(loc=loc, ip=ip),
            group=_tcgen05.NVVM_CTA_GROUP_MAP[1],
            loc=loc,
            ip=ip,
        )


@dsl_user_op
def _mbar_txn(mbar, value, kind, *, loc=None, ip=None) -> None:
    nvvm.mbarrier_txn(
        mbar.to_llvm_ptr(loc=loc, ip=ip),
        Int32(value).ir_value(loc=loc, ip=ip),
        kind=kind,
        space=nvvm.MBarrierSpaceKind.CTA,
        order=nvvm.MemOrderKind.RELAXED,
        loc=loc,
        ip=ip,
    )


def _arrive(mbar) -> None:
    _mbar_txn(mbar, 1, nvvm.MBarrierTxnKind.ARRIVE)


def _arrive_expect_tx(mbar, nbytes) -> None:
    _mbar_txn(mbar, nbytes, nvvm.MBarrierTxnKind.ARRIVE_EXPECT_TX)


# ---------------------------------------------------------------------------
# Epilogue. A thread of the drain owns one row of the head; it parks the row
# as BF16 in shared memory, and then each warp works through rows the way
# ``fused_gemma_qknorm_rope.cuh`` and ``nvfp4_store_kv_index.cuh`` do: one warp
# per (row, head), lane l holding elements l, l + 32, l + 64 and l + 96. That
# is their arithmetic itself, so the same bits, and a loop of a few dozen
# instructions on registers. (Finishing the row inside its drain thread is a
# thousand unrolled instructions per thread, which run cold every launch in a
# server process and cost three times what they do in a benchmark loop.)
# ---------------------------------------------------------------------------


@dsl_user_op
def _pack(a, b, *, loc=None, ip=None) -> Uint32:
    """Two f32 rounded to BF16, the first in the low half."""
    out = llvm.inline_asm(
        T.i32(),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi; cvt.rn.bf16.f32 lo, $1; cvt.rn.bf16.f32 hi, $2; "
        "mov.b32 $0, {lo, hi}; }",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
    )
    return Uint32(out)


@dsl_user_op
def _bf16_f32(bits, *, loc=None, ip=None) -> Float32:
    """The f32 value of BF16 bits held in the low half of a word."""
    out = llvm.inline_asm(
        T.f32(),
        [Uint32(bits).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
    )
    return Float32(out)


@dsl_user_op
def _round_bf16(x, *, loc=None, ip=None) -> Float32:
    text = "{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.f32.bf16 $0, t; }"
    return _f32_asm(text, x, loc=loc, ip=ip)


@dsl_user_op
def _fmax(a, b, *, loc=None, ip=None) -> Float32:
    return _f32_asm("max.f32 $0, $1, $2;", a, b, loc=loc, ip=ip)


@dsl_user_op
def _fabs(a, *, loc=None, ip=None) -> Float32:
    return _f32_asm("abs.f32 $0, $1;", a, loc=loc, ip=ip)


@dsl_user_op
def _e2m1x2(lo, hi, *, loc=None, ip=None) -> Int32:
    """One payload byte from two scaled values, ``lo`` in the low nibble."""
    out = llvm.inline_asm(
        T.i32(),
        [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
        "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; mov.b32 $0, {b, b, b, b}; }",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
    )
    return Int32(out)


def _load4(R, r, lane):
    """The lane's four elements of row (or weight) ``r``: lane + 32 k."""
    return tuple(_bf16_f32(R[lane + 32 * k, r].to(Uint32)) for k in range(4))


def _norm_rope4(i, w, cos, sin, eps):
    """The norm kernel's arithmetic for one lane, operation for operation: the
    BF16-rounded outputs. ``w``: the lane's four norm weights."""
    # nvcc's contraction of i0*i0 + i1*i1 + i2*i2 + i3*i3, then its xor butterfly
    ss = _fma(i[3], i[3], _fma(i[2], i[2], _fma(i[0], i[0], _mul(i[1], i[1]))))
    for mask in (16, 8, 4, 2, 1):
        ss = _add(ss, cute.arch.shuffle_sync_bfly(ss, offset=mask))
    inv_rms = _rsqrt(_fma(ss, Float32(1.0 / HEAD_DIM), eps))
    n = [_mul(_mul(i[k], inv_rms), _add(Float32(1.0), w[k])) for k in range(4)]
    o0 = _fma(n[0], cos, _neg(_mul(n[1], sin)))
    o1 = _fma(n[1], cos, _mul(n[0], sin))
    return tuple(_round_bf16(x) for x in (o0, o1, n[2], n[3]))


def _put_fp8(o, OUT, r, lane):
    """The lane's four elements as E4M3 bytes 0-127 of row ``r``'s output."""
    for k in range(4):
        OUT[lane + 32 * k, r] = _e4m3(o[k])[0].to(Uint8)


@cute.jit
def _put_nvfp4(v0, v1, v2, v3, lane, global_scale, OUT, r):
    """The store kernel's quantizer for one lane: a 16-element block is one
    half-warp of one of the lane's four values, so its maximum is a 16-lane
    shuffle reduction and each even lane packs its value with its neighbour's.
    Payload bytes 0-63 and scale bytes 64-71 of row ``r``'s output."""
    half = lane >> 4
    pos = lane & 15
    rcp_gs = _rcp(global_scale)
    rcp_6 = _rcp(Float32(6.0))
    for j, v in enumerate((v0, v1, v2, v3)):
        amax = _fabs(v)
        for m in (1, 2, 4, 8):
            amax = _fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=m))
        byte, sf = _e4m3(_mul(rcp_gs, _mul(amax, rcp_6)))
        # a block whose scale underflows to zero stores zeros
        osc = _mask_f32(_rcp(_mul(sf, global_scale)), cutlass.min(byte & 127, 1))
        scaled = _mul(v, osc)
        code = _e2m1x2(scaled, cute.arch.shuffle_sync_bfly(scaled, offset=1))
        block = half + 2 * j
        if pos % 2 == 0:
            OUT[block * 8 + pos // 2, r] = code.to(Uint8)
        if pos == 0:
            OUT[_PAYLOAD + block, r] = byte.to(Uint8)


# ---------------------------------------------------------------------------
# The f32 epilogue: a drain thread finishes its own row from the f32
# accumulator, without the BF16 round trip of the projection. Not the bytes of
# the unfused chain (the inputs of the norm and of the quantizers are more
# precise), same output formats. Kept short on purpose: this code runs once per
# thread and cold.
# ---------------------------------------------------------------------------


@dsl_user_op
def _amax(acc, x, *, loc=None, ip=None) -> Float32:
    text = "{ .reg .f32 a; abs.f32 a, $2; max.f32 $0, $1, a; }"
    return _f32_asm(text, acc, x, loc=loc, ip=ip)


@dsl_user_op
def _e2m1x8(vals: cute.Tensor, offset: int, *, loc=None, ip=None) -> Uint32:
    """Eight scaled values as four payload bytes; the first of each pair is the
    low nibble."""
    out = llvm.inline_asm(
        T.i32(),
        [vals[offset + i].ir_value(loc=loc, ip=ip) for i in range(8)],
        "{\n\t"
        ".reg .b8 x0, x1, x2, x3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 x0, $2, $1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 x1, $4, $3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 x2, $6, $5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 x3, $8, $7;\n\t"
        "mov.b32 $0, {x0, x1, x2, x3};\n\t"
        "}\n",
        "=r,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
    )
    return Uint32(out)


def _norm_rope_f32(v, W1, cs, eps):
    """Gemma RMSNorm and NeoX RoPE (elements 0-63) of the f32 head row ``v`` in
    place. ``W1``: the head type's 1 + weight as f32 in shared memory; ``cs``:
    the row's cos x 32 | sin x 32."""
    ss = [Float32(0.0)] * 4
    for i in range(HEAD_DIM):
        ss[i % 4] = ss[i % 4] + v[i] * v[i]
    t = ((ss[0] + ss[1]) + (ss[2] + ss[3])) * Float32(1.0 / HEAD_DIM) + eps
    inv_rms = _rsqrt(t)
    for i in range(HEAD_DIM):
        v[i] = v[i] * inv_rms * W1[i]
    for i in range(32):
        x, y = v[i], v[i + 32]
        v[i] = x * cs[i] - y * cs[i + 32]
        v[i + 32] = y * cs[i] + x * cs[i + 32]


@cute.jit
def _emit_e4m3(v, dst, live):
    """The f32 head row as E4M3, 64 bytes at a time."""
    halves = cute.make_tensor(v.iterator, cute.make_layout((64, 2)))
    for h in cutlass.range_constexpr(2):
        q = halves[None, h].load().to(cutlass.Float8E4M3FN).bitcast(Uint32)
        if live:
            cute.arch.store(
                cute.recast_ptr(dst + 64 * h, dtype=Uint32), q, **_NO_L1_ALLOC
            )


def _nvfp4_row(v, global_scale):
    """``nvfp4_store_kv_index``'s quantizer on the f32 head row ``v``, scaled
    in place: the 16 payload words and 8 block scales."""
    words = cute.make_rmem_tensor(16, Uint32)
    scales = cute.make_rmem_tensor(8, Uint8)
    rcp_gs = _rcp(global_scale)
    rcp_6 = _rcp(Float32(6.0))
    for b in range(8):
        amax = Float32(0.0)
        for i in range(16 * b, 16 * b + 16):
            amax = _amax(amax, v[i])
        byte, sf = _e4m3(_mul(rcp_gs, _mul(amax, rcp_6)))
        scales[b] = byte.to(Uint8)
        # a block whose scale underflows to zero stores zeros
        osc = _mask_f32(_rcp(_mul(sf, global_scale)), cutlass.min(byte & 127, 1))
        for i in range(16 * b, 16 * b + 16):
            v[i] = v[i] * osc
        words[2 * b] = _e2m1x8(v, 16 * b)
        words[2 * b + 1] = _e2m1x8(v, 16 * b + 8)
    return words, scales


@cute.jit
def _emit_nvfp4(v, global_scale, payload, scale, live):
    words, scales = _nvfp4_row(v, global_scale)
    halves = cute.make_tensor(words.iterator, cute.make_layout((8, 2)))
    if live:
        dst = cute.recast_ptr(payload, dtype=Uint32)
        cute.arch.store(dst, halves[None, 0].load(), **_NO_L1_ALLOC)
        cute.arch.store(dst + 8, halves[None, 1].load(), **_NO_L1_ALLOC)
        cute.arch.store(scale, scales.load(), **_NO_L1_ALLOC)


def _tma_prefetch(atom, gmem, smem):
    """TMA prefetch (into L2) of the global box a :func:`simple_tma_copy` of
    ``gmem`` into ``smem`` would load; nothing lands in shared memory."""
    _, g_part = cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(smem, 0),
        cute.group_modes(gmem, 0),
    )
    cute.prefetch(atom, g_part)


class QkvFusedEpilogueKernel:
    """``nq`` / ``nkv`` / ``niq`` query, KV and index-query heads on this rank
    (one index-K head). ``f32``: the epilogue works on the f32 accumulator
    (see the module docstring). ``raw``: also write the BF16 projection (tests)."""

    def __init__(
        self,
        nq: int,
        nkv: int,
        niq: int,
        small_m: bool = False,
        use_pdl: bool = True,
        raw: bool = False,
        f32: bool = False,
        prefetch: int = 0,
    ) -> None:
        self.nq, self.nkv, self.niq = nq, nkv, niq
        self.f32 = f32
        # K blocks ahead of the load loop whose weight (and weight scale) boxes
        # get a TMA prefetch, so they are in L2 when their stage frees; 0 = none.
        self.prefetch = prefetch
        self.k_start = nq
        self.v_start = nq + nkv
        self.iq_start = nq + 2 * nkv
        self.ik_start = nq + 2 * nkv + niq
        self.heads = self.ik_start + 1
        self.small_m = small_m
        self.use_pdl = use_pdl
        self.raw = raw
        self.num_warps = 6
        BM, BN, BK = 128, HEAD_DIM, 128
        self.cta_tile = (BM, BN, BK)
        # activation rows one pipeline stage holds (and its TMA box)
        self.a_rows = SMALL_M_ROWS if small_m else BM
        # per stage: A + B + their scale atoms
        self.stage_size = (self.a_rows + BN) * BK + (BM + BN) * (BK // 32)
        smem_bytes = cutlass.memory.SmemAllocator.capacity_in_bytes()
        if small_m:
            # less the spare A stage, the norm weights, barriers and alignment
            smem_bytes -= (BM - self.a_rows) * BK + 2048 + (2048 if f32 else 0)
        self.num_stages = smem_bytes // self.stage_size

    @cute.jit
    def _tma_ab(self, A: cute.Tensor, rows: int, BK: int) -> cpasync.TmaInfo:
        op = cpasync.CopyBulkTensorTileG2SOp(cta_group=tcgen05.CtaGroup.ONE)
        layout = cute.make_layout(
            (rows, BK, self.num_stages), stride=(BK, 1, rows * BK)
        )
        layout = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, layout)
        return cpasync.make_tiled_tma_atom(op, A, layout, (rows, BK))

    @cute.jit
    def _tma_sf(self, SF: cute.Tensor, R: Int32, Ksf: Int32) -> cpasync.TmaInfo:
        # 128x4-swizzled scales of an [R, Ksf] grid: one 512-byte atom per 128
        # rows and 4 K groups, taken as 64 Int64.
        op = cpasync.CopyBulkTensorTileG2SOp(cta_group=tcgen05.CtaGroup.ONE)
        g_layout = cute.make_layout((Ksf * 128, cute.ceil_div(R, 128)))
        sf_i64 = cute.recast_tensor(cute.make_tensor(SF.iterator, g_layout), Int64)
        s_layout = cute.make_layout((64, 1, self.num_stages))
        return cpasync.make_tiled_tma_atom(op, sf_i64, s_layout, (64, 1))

    @cute.jit
    def __call__(
        self,
        A: cute.Tensor,
        B: cute.Tensor,
        SFA: cute.Tensor,
        SFB: cute.Tensor,
        WQ: cute.Tensor,
        WK: cute.Tensor,
        WIQ: cute.Tensor,
        WIK: cute.Tensor,
        COS_SIN: cute.Tensor,
        POS: cute.Tensor,
        SLOT: cute.Tensor,
        QFP8: cute.Tensor,
        IQFP8: cute.Tensor,
        KP: cute.Tensor,
        KS: cute.Tensor,
        VP: cute.Tensor,
        VS: cute.Tensor,
        IKP: cute.Tensor,
        IKS: cute.Tensor,
        RAW: cute.Tensor,
        GS: cute.Tensor,
        eps: Float32,
        stream,
    ) -> None:
        M, K = A.shape
        N, _ = B.shape
        BM, BN, BK = self.cta_tile
        self.kernel(
            self._tma_ab(A, self.a_rows, BK),
            self._tma_ab(B, BN, BK),
            self._tma_sf(SFA, M, K // 32),
            self._tma_sf(SFB, N, K // 32),
            WQ,
            WK,
            WIQ,
            WIK,
            COS_SIN,
            POS,
            SLOT,
            QFP8,
            IQFP8,
            KP,
            KS,
            VP,
            VS,
            IKP,
            IKS,
            RAW,
            GS,
            eps,
        ).launch(
            grid=(self.heads, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            cluster=(1, 1, 1),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        A_tma: cpasync.TmaInfo,
        B_tma: cpasync.TmaInfo,
        SFA_tma: cpasync.TmaInfo,
        SFB_tma: cpasync.TmaInfo,
        WQ: cute.Tensor,
        WK: cute.Tensor,
        WIQ: cute.Tensor,
        WIK: cute.Tensor,
        COS_SIN: cute.Tensor,
        POS: cute.Tensor,
        SLOT: cute.Tensor,
        QFP8: cute.Tensor,
        IQFP8: cute.Tensor,
        KP: cute.Tensor,
        KS: cute.Tensor,
        VP: cute.Tensor,
        VS: cute.Tensor,
        IKP: cute.Tensor,
        IKS: cute.Tensor,
        RAW: cute.Tensor,
        GS: cute.Tensor,
        eps: Float32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        head, _, _ = cute.arch.block_idx()  # this CTA's N tile
        warp_id = cute.arch.make_warp_uniform(tid // 32)

        BM, BN, BK = self.cta_tile
        num_stages = self.num_stages
        MMA_WARP, TMA_WARP = 4, 5
        BAR_EPI, BAR_TMEM_ALLOC = 1, 2
        # tensor memory (512 columns): the accumulator, then the scale atoms
        sfa_tmem, sfb_tmem = 496, 500

        smem = cutlass.memory.SmemAllocator()
        sA = smem.allocate_tensor(
            Uint8,
            A_tma.smem_layout.outer,
            byte_alignment=128,
            swizzle=A_tma.smem_layout.inner,
        )
        if cutlass.const_expr(self.small_m):
            # The MMA reads BM rows: the rest are the next stage's, or this
            # spare stage after the last one. Those output rows are >= M and
            # never stored.
            smem.allocate_array(Uint8, (BM - self.a_rows) * BK)
        sB = smem.allocate_tensor(
            Uint8,
            B_tma.smem_layout.outer,
            byte_alignment=128,
            swizzle=B_tma.smem_layout.inner,
        )
        sSFA = smem.allocate_tensor(Int64, SFA_tma.smem_layout, byte_alignment=128)
        sSFB = smem.allocate_tensor(Int64, SFB_tma.smem_layout, byte_alignment=128)
        # the four norm weights as 8-element tiles
        sW = smem.allocate_tensor(
            BFloat16, cute.make_layout((8, 16, 4)), byte_alignment=16
        )
        # f32 epilogue: 1 + weight as f32 (a tensor in either mode: the DSL
        # does not carry None through its runtime branches)
        sW1 = sW
        if cutlass.const_expr(self.f32):
            sW1 = smem.allocate_tensor(
                Float32, cute.make_layout((HEAD_DIM, 4)), byte_alignment=16
            )
        tma_full = smem.allocate_array(Int64, num_stages)
        tma_empty = smem.allocate_array(Int64, num_stages)
        tmem_full = smem.allocate_array(Int64, 1)
        taddr = smem.allocate(Int32, 4)

        M, K = A_tma.tma_tensor.shape
        num_k = cute.ceil_div(K, BK)

        if warp_id == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(num_stages):
                    cute.arch.mbarrier_init(tma_full + i, 1)
                    cute.arch.mbarrier_init(tma_empty + i, 1)
                cute.arch.mbarrier_init(tmem_full, 1)
                cute.arch.mbarrier_init_fence()
        elif warp_id == 1:
            cpasync.prefetch_descriptor(A_tma.atom)
            cpasync.prefetch_descriptor(B_tma.atom)
            cpasync.prefetch_descriptor(SFA_tma.atom)
            cpasync.prefetch_descriptor(SFB_tma.atom)
        elif warp_id < 4:
            # norm weights (model constants, so before the PDL wait): 4 x 256 B,
            # one 16 B cp.async per thread of warps 2-3
            t = tid - 64
            cp_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(), BFloat16, num_bits_per_copy=128
            )
            for i, Wt in enumerate((WQ, WK, WIQ, WIK)):
                if t // 16 == i:
                    cute.copy(
                        cp_atom,
                        cute.zipped_divide(Wt, (8,))[None, t % 16],
                        sW[None, t % 16, i],
                    )
                    if cutlass.const_expr(self.f32):
                        for e in cutlass.range_constexpr(8):
                            at = 8 * (t % 16) + e
                            sW1[at, i] = Wt[at].to(Float32) + Float32(1.0)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if cutlass.const_expr(self.prefetch > 0 and not self.small_m):
            # Above the small-M rows every warp waits (PDL) before the first
            # load: prefetch the first weight boxes while it waits.
            if warp_id == TMA_WARP:
                pB = cute.zipped_divide(B_tma.tma_tensor, (BN, BK))
                pSFB = cute.zipped_divide(SFB_tma.tma_tensor, (64, 1))
                for pf_k in cutlass.range(
                    0, cutlass.min(self.prefetch, num_k), unroll=1
                ):
                    _tma_prefetch(B_tma.atom, pB[None, (head, pf_k)], sB[None, None, 0])
                    _tma_prefetch(
                        SFB_tma.atom, pSFB[None, (pf_k, head)], sSFB[None, None, 0]
                    )

        if cutlass.const_expr(self.use_pdl):
            if cutlass.const_expr(self.small_m):
                # the TMA warp waits once the weights are in flight
                if warp_id != TMA_WARP:
                    cute.arch.griddepcontrol_wait()
            else:
                cute.arch.griddepcontrol_wait()

        if warp_id == TMA_WARP:
            gA = cute.zipped_divide(A_tma.tma_tensor, (self.a_rows, BK))
            gB = cute.zipped_divide(B_tma.tma_tensor, (BN, BK))
            gSFA = cute.zipped_divide(SFA_tma.tma_tensor, (64, 1))
            gSFB = cute.zipped_divide(SFB_tma.tma_tensor, (64, 1))
            num_prefetch = 0
            if cutlass.const_expr(self.small_m):
                # The weight does not depend on the previous kernel: its first
                # stages go out now, the activation after the PDL wait.
                num_prefetch = cutlass.min(num_stages, num_k)
                for iter_k in cutlass.range(num_prefetch, unroll=1):
                    mbar = tma_full + iter_k
                    with cute.arch.elect_one():
                        _arrive_expect_tx(mbar, self.stage_size)
                    simple_tma_copy(
                        B_tma.atom,
                        gB[None, (head, iter_k)],
                        sB[None, None, iter_k],
                        mbar,
                    )
                    simple_tma_copy(
                        SFB_tma.atom,
                        gSFB[None, (iter_k, head)],
                        sSFB[None, None, iter_k],
                        mbar,
                    )
                if cutlass.const_expr(self.prefetch > 0):
                    # the weight is a model constant: before the PDL wait too
                    for pf_k in cutlass.range(
                        num_prefetch,
                        cutlass.min(num_prefetch + self.prefetch, num_k),
                        unroll=1,
                    ):
                        _tma_prefetch(
                            B_tma.atom, gB[None, (head, pf_k)], sB[None, None, 0]
                        )
                        _tma_prefetch(
                            SFB_tma.atom, gSFB[None, (pf_k, head)], sSFB[None, None, 0]
                        )
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()

            stage = 0
            empty_parity = 1
            for iter_k in cutlass.range(num_k, unroll=1):
                mbar = tma_full + stage
                fresh = iter_k >= num_prefetch
                if fresh:
                    cute.arch.mbarrier_wait(tma_empty + stage, empty_parity)
                    with cute.arch.elect_one():
                        _arrive_expect_tx(mbar, self.stage_size)
                simple_tma_copy(
                    A_tma.atom, gA[None, (0, iter_k)], sA[None, None, stage], mbar
                )
                simple_tma_copy(
                    SFA_tma.atom, gSFA[None, (iter_k, 0)], sSFA[None, None, stage], mbar
                )
                if fresh:
                    simple_tma_copy(
                        B_tma.atom,
                        gB[None, (head, iter_k)],
                        sB[None, None, stage],
                        mbar,
                    )
                    simple_tma_copy(
                        SFB_tma.atom,
                        gSFB[None, (iter_k, head)],
                        sSFB[None, None, stage],
                        mbar,
                    )
                if cutlass.const_expr(self.prefetch > 0):
                    # rolling prefetch of the block this many loads ahead
                    ahead = iter_k + self.prefetch
                    if ahead < num_k:
                        _tma_prefetch(
                            B_tma.atom, gB[None, (head, ahead)], sB[None, None, 0]
                        )
                        _tma_prefetch(
                            SFB_tma.atom, gSFB[None, (ahead, head)], sSFB[None, None, 0]
                        )
                stage = (stage + 1) % num_stages
                if stage == 0:
                    empty_parity ^= 1

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

        elif warp_id == MMA_WARP:
            # tensor memory is allocated by epilogue warp 0
            cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=2 * 32)
            sdesc = _tcgen05.make_sdesc_128B_swizzle(0)
            # scale atoms in shared memory: no swizzle, SBO = 8 * 16 bytes
            sdesc_sf = Uint64((8 << 32) | (1 << 46))
            idesc = _mxfp8_idesc(BM, BN)
            stage = 0
            full_parity = 0
            for iter_k in cutlass.range(num_k, unroll=1):
                a_desc = sdesc | (sA[None, None, stage].iterator.toint() >> 4)
                b_desc = sdesc | (sB[None, None, stage].iterator.toint() >> 4)
                sfa_desc = sdesc_sf | (sSFA[None, None, stage].iterator.toint() >> 4)
                sfb_desc = sdesc_sf | (sSFB[None, None, stage].iterator.toint() >> 4)

                cute.arch.mbarrier_wait(tma_full + stage, full_parity)
                _tcgen05.fence_after_thread_sync()
                _cp_scales(sfa_tmem, sfa_desc)
                _cp_scales(sfb_tmem, sfb_desc)
                for k in cutlass.range_constexpr(BK // 32):
                    # this K block's scale byte inside the staged 4-column atoms
                    idesc_k = idesc + ((k << 4) | (k << 29))
                    accumulate = iter_k > 0 or k > 0
                    _mma_mxfp8(
                        0, a_desc, b_desc, idesc_k, sfa_tmem, sfb_tmem, accumulate
                    )
                    a_desc += 32 >> 4
                    b_desc += 32 >> 4
                _commit(tma_empty + stage)
                stage = (stage + 1) % num_stages
                if stage == 0:
                    full_parity ^= 1
            _commit(tmem_full)

        elif warp_id < 4:
            if warp_id == 0:
                _tcgen05.alloc(taddr, cta_group=1)
                cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=2 * 32)
            # While the GEMM runs, thread t fetches row t's cache slot and RoPE
            # entries: the row loop below must not chase them through global
            # memory one row after the other.
            own = cutlass.min(tid, M - 1)
            own_slot = SLOT[own].to(Int32)
            own_pos = POS[own].to(Int32)
            cs = cute.make_rmem_tensor(64, Float32)
            for i in cutlass.range_constexpr(64):
                cs[i] = COS_SIN[own_pos, i]
            if warp_id == 0:
                cute.arch.mbarrier_wait(tmem_full, 0)
            cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
            _tcgen05.fence_after_thread_sync()

            # Drain: thread t owns row t of this head and parks it, rounded to
            # BF16 (what the plain GEMM stores), in shared memory with the
            # row's metadata. The pipeline stages are idle once the accumulator
            # is complete: rows take 32 KB of the activation stages, the RoPE
            # entries the next 32 KB.
            acc = cute.make_rmem_tensor((32, 4), Float32)  # 4 x 32 columns
            acc.store(_tcgen05.ld(warp_id * 32, 0, "32x32b", HEAD_DIM))
            _tcgen05.wait_ld()
            _tcgen05.fence_before_thread_sync()
            if cutlass.const_expr(self.f32):
                # f32 epilogue: this thread finishes its row from the accumulator
                v = cute.make_tensor(acc.iterator, cute.make_layout(HEAD_DIM))
                live = tid < M
                page = own_slot // PAGE_SIZE
                row = own_slot % PAGE_SIZE
                global_scale = GS[0]
                if cutlass.const_expr(self.raw):
                    halves = cute.make_tensor(acc.iterator, cute.make_layout((64, 2)))
                    for h in cutlass.range_constexpr(2):
                        x = halves[None, h].load().to(BFloat16)
                        if live:
                            dst = RAW[own, None].iterator + (HEAD_DIM * head + 64 * h)
                            cute.arch.store(dst, x, **_NO_L1_ALLOC)
                if head < self.k_start:
                    _norm_rope_f32(v, sW1[None, 0], cs, eps)
                    _emit_e4m3(v, QFP8[own, None].iterator + HEAD_DIM * head, live)
                elif head < self.v_start:
                    _norm_rope_f32(v, sW1[None, 1], cs, eps)
                    at = (head - self.k_start) * PAGE_SIZE + row
                    _emit_nvfp4(
                        v, global_scale,
                        KP[page, None].iterator + at * _PAYLOAD,
                        KS[page, None].iterator + at * _SCALE,
                        live,
                    )  # fmt: skip
                elif head < self.iq_start:
                    at = (head - self.v_start) * PAGE_SIZE + row
                    _emit_nvfp4(
                        v, global_scale,
                        VP[page, None].iterator + at * _PAYLOAD,
                        VS[page, None].iterator + at * _SCALE,
                        live,
                    )  # fmt: skip
                elif head < self.ik_start:
                    _norm_rope_f32(v, sW1[None, 2], cs, eps)
                    dst = IQFP8[own, None].iterator + HEAD_DIM * (head - self.iq_start)
                    _emit_e4m3(v, dst, live)
                else:
                    _norm_rope_f32(v, sW1[None, 3], cs, eps)
                    _emit_nvfp4(
                        v, global_scale,
                        IKP[page, None].iterator + row * _PAYLOAD,
                        IKS[page, None].iterator + row * _SCALE,
                        live,
                    )  # fmt: skip
            else:
                v = cute.make_tensor(acc.iterator, cute.make_layout(HEAD_DIM))
                rows32 = cute.make_tensor(
                    cute.recast_ptr(sA.iterator, dtype=Uint32),
                    cute.make_layout((HEAD_DIM // 2, BM)),
                )
                for j in cutlass.range_constexpr(HEAD_DIM // 2):
                    rows32[j, tid] = _pack(v[2 * j], v[2 * j + 1])
                CS = cute.make_tensor(
                    cute.recast_ptr(sA.iterator, dtype=Float32) + BM * HEAD_DIM // 2,
                    cute.make_layout((64, BM)),
                )
                for i in cutlass.range_constexpr(64):
                    CS[i, tid] = cs[i]
                if cutlass.const_expr(self.raw):
                    halves = cute.make_tensor(acc.iterator, cute.make_layout((64, 2)))
                    for h in cutlass.range_constexpr(2):
                        x = halves[None, h].load().to(BFloat16)
                        if tid < M:
                            dst = RAW[tid, None].iterator + (HEAD_DIM * head + 64 * h)
                            cute.arch.store(dst, x, **_NO_L1_ALLOC)
                cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)

                # Rows: warp w takes rows w, w + 4, ... below M.
                R = cute.make_tensor(
                    cute.recast_ptr(sA.iterator, dtype=Uint16),
                    cute.make_layout((HEAD_DIM, BM)),
                )
                W16 = cute.recast_tensor(
                    cute.make_tensor(sW.iterator, cute.make_layout((HEAD_DIM, 4))),
                    Uint16,
                )
                # a row's output overwrites the row: a warp has read it by then
                OUT = cute.make_tensor(
                    cute.recast_ptr(sA.iterator, dtype=Uint8),
                    cute.make_layout((2 * HEAD_DIM, BM)),
                )
                lane = tid % 32
                global_scale = GS[0]
                num_rows = (M - warp_id + 3) // 4

                if head < self.k_start or (
                    head >= self.iq_start and head < self.ik_start
                ):
                    # Q and index-Q: norm, RoPE, E4M3
                    wt = 0
                    if head >= self.iq_start:
                        wt = 2
                    w0, w1, w2, w3 = _load4(W16, wt, lane)
                    for it in cutlass.range(num_rows, unroll=1):
                        r = warp_id + 4 * it
                        o0, o1, o2, o3 = _norm_rope4(
                            _load4(R, r, lane),
                            (w0, w1, w2, w3),
                            CS[lane, r],
                            CS[lane + 32, r],
                            eps,
                        )
                        _put_fp8((o0, o1, o2, o3), OUT, r, lane)
                elif head < self.v_start or head >= self.ik_start:
                    # K and index-K: norm, RoPE, NVFP4 into the head's cache row
                    wt = 1
                    if head >= self.ik_start:
                        wt = 3
                    w0, w1, w2, w3 = _load4(W16, wt, lane)
                    for it in cutlass.range(num_rows, unroll=1):
                        r = warp_id + 4 * it
                        o0, o1, o2, o3 = _norm_rope4(
                            _load4(R, r, lane),
                            (w0, w1, w2, w3),
                            CS[lane, r],
                            CS[lane + 32, r],
                            eps,
                        )
                        _put_nvfp4(o0, o1, o2, o3, lane, global_scale, OUT, r)
                else:
                    # V: NVFP4 of the projection as it is
                    for it in cutlass.range(num_rows, unroll=1):
                        r = warp_id + 4 * it
                        x0, x1, x2, x3 = _load4(R, r, lane)
                        _put_nvfp4(x0, x1, x2, x3, lane, global_scale, OUT, r)

                # Thread t writes row t's finished output with whole-line stores.
                cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
                OUT32 = cute.make_tensor(
                    cute.recast_ptr(sA.iterator, dtype=Uint32),
                    cute.make_layout((16, 4, BM)),
                )
                OUT_SF = cute.make_tensor(
                    cute.recast_ptr(sA.iterator, dtype=Uint8) + _PAYLOAD,
                    cute.make_layout((_SCALE, BM), stride=(1, 2 * HEAD_DIM)),
                )
                page = own_slot // PAGE_SIZE
                row = own_slot % PAGE_SIZE
                if tid < M:
                    if head < self.k_start or (
                        head >= self.iq_start and head < self.ik_start
                    ):
                        dst = QFP8[tid, None].iterator + HEAD_DIM * head
                        if head >= self.iq_start:
                            dst = IQFP8[tid, None].iterator + HEAD_DIM * (
                                head - self.iq_start
                            )
                        dst32 = cute.recast_ptr(dst, dtype=Uint32)
                        cute.arch.store(
                            dst32, OUT32[None, 0, tid].load(), **_NO_L1_ALLOC
                        )
                        cute.arch.store(
                            dst32 + 16, OUT32[None, 1, tid].load(), **_NO_L1_ALLOC
                        )
                    else:
                        payload = IKP[page, None].iterator + row * _PAYLOAD
                        scale = IKS[page, None].iterator + row * _SCALE
                        if head < self.v_start:
                            at = (head - self.k_start) * PAGE_SIZE + row
                            payload = KP[page, None].iterator + at * _PAYLOAD
                            scale = KS[page, None].iterator + at * _SCALE
                        elif head < self.iq_start:
                            at = (head - self.v_start) * PAGE_SIZE + row
                            payload = VP[page, None].iterator + at * _PAYLOAD
                            scale = VS[page, None].iterator + at * _SCALE
                        cute.arch.store(
                            cute.recast_ptr(payload, dtype=Uint32),
                            OUT32[None, 0, tid].load(),
                            **_NO_L1_ALLOC,
                        )
                        cute.arch.store(scale, OUT_SF[None, tid].load(), **_NO_L1_ALLOC)

            cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
            if warp_id == 0:
                _tcgen05.dealloc(cta_group=1)


def _fake(dtype, shape, stride, align=16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride, assumed_align=align)


@functools.cache
def _compiled(
    nq: int,
    nkv: int,
    niq: int,
    small_m: bool,
    use_pdl: bool,
    raw: bool,
    f32: bool,
    prefetch: int = 0,
):
    kernel = QkvFusedEpilogueKernel(nq, nkv, niq, small_m, use_pdl, raw, f32, prefetch)
    M, N, K, P = (cute.sym_int() for _ in range(4))
    row = lambda: cute.sym_int64(divisibility=16)  # noqa: E731
    page = lambda: cute.sym_int64(divisibility=32)  # noqa: E731
    sf = lambda: _fake(Uint8, (cute.sym_int(divisibility=512),), (1,))  # noqa: E731
    weight = lambda: _fake(BFloat16, (HEAD_DIM,), (1,))  # noqa: E731

    def cache(heads, width):
        return _fake(
            Uint8, (cute.sym_int(), heads * PAGE_SIZE * width), (page(), 1), 32
        )

    args = (
        _fake(Uint8, (M, K), (row(), 1)),
        _fake(Uint8, (N, K), (row(), 1)),
        sf(),
        sf(),
        weight(),
        weight(),
        weight(),
        weight(),
        _fake(Float32, (P, 64), (64, 1)),
        _fake(Int64, (M,), (1,)),
        _fake(Int64, (M,), (1,)),
        _fake(Uint8, (M, nq * HEAD_DIM), (nq * HEAD_DIM, 1), 32),
        _fake(Uint8, (M, niq * HEAD_DIM), (niq * HEAD_DIM, 1), 32),
        cache(nkv, _PAYLOAD),
        cache(nkv, _SCALE),
        cache(nkv, _PAYLOAD),
        cache(nkv, _SCALE),
        cache(1, _PAYLOAD),
        cache(1, _SCALE),
        _fake(BFloat16, (M, kernel.heads * HEAD_DIM), (kernel.heads * HEAD_DIM, 1), 32),
        _fake(Float32, (1,), (1,), 4),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    return cute.compile(kernel, *args, options="--enable-tvm-ffi")


def precompile(
    nq: int,
    nkv: int,
    niq: int,
    f32: bool = False,
    use_pdl: bool = True,
    prefetch: int = 0,
) -> None:
    """Build both tile configurations; raises when they cannot be."""
    for small_m in (False, True):
        _compiled(nq, nkv, niq, small_m, use_pdl, False, f32, prefetch)


def _pages(buf: torch.Tensor, nbytes: int) -> torch.Tensor:
    """A raw cache buffer as [pages, bytes of one page], keeping the page stride."""
    return buf.as_strided((buf.shape[0], nbytes), (buf.stride(0), 1))


def cache_layout_ok(main_bufs, index_bufs, nkv: int) -> bool:
    """Whether the pool's raw buffers have the layout the epilogue addresses:
    main ``[page, nkv, 128, 64 | 8]`` and index ``[page, 128, 64 | 8]``, dense
    inside a page, 32-byte aligned."""
    widths = (_PAYLOAD, _SCALE)
    for i, buf in enumerate(main_bufs):
        w = widths[i % 2]
        if tuple(buf.shape[1:]) != (nkv, PAGE_SIZE, w):
            return False
        if tuple(buf.stride()[1:]) != (PAGE_SIZE * w, w, 1):
            return False
    for buf, w in zip(index_bufs, widths):
        if tuple(buf.shape[1:]) != (PAGE_SIZE, w) or tuple(buf.stride()[1:]) != (w, 1):
            return False
    return all(
        b.dtype == torch.uint8 and b.data_ptr() % 32 == 0 and b.stride(0) % 32 == 0
        for b in (*main_bufs, *index_bufs)
    )


def minimax_qkv_fused_epilogue(
    x: torch.Tensor,
    x_scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    norm_weights,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    *,
    nq: int,
    nkv: int,
    niq: int,
    fp8_q: torch.Tensor,
    fp8_idx_q: torch.Tensor,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    v_payload: torch.Tensor,
    v_scale: torch.Tensor,
    idx_k_payload: torch.Tensor,
    idx_k_scale: torch.Tensor,
    indices: torch.Tensor,
    global_scale: torch.Tensor,
    use_pdl: bool = True,
    raw_out: torch.Tensor | None = None,
    f32: bool = False,
    prefetch: int = 0,
) -> None:
    """Project 1-128 MXFP8 rows ``x`` (E4M3 ``[M, K]`` with 128x4-swizzled
    UE8M0 ``x_scales``) through the fused ``[Q | K | V | index-Q | index-K]``
    MXFP8 ``weight`` (``[N, K]``, swizzled ``weight_scales``) and finish every
    head in the epilogue: ``fp8_q`` ``[M, nq, 128]`` and ``fp8_idx_q``
    ``[M, niq, 128]`` E4M3, and K, V and index-K as NVFP4 in the pool's raw
    buffers at the physical slots ``indices`` (int64), with the pool's
    ``global_scale`` (a device f32 scalar). ``norm_weights`` are
    the Q, K, index-Q and index-K BF16 norm weights, ``positions`` int64,
    ``cos_sin_cache`` the f32 ``[position, 64]`` RoPE table.

    The outputs are the bytes of the plain GEMM followed by
    ``minimax_qknorm_rope_grouped_fp8`` and ``nvfp4_store_kv_index``. With
    ``f32`` the epilogue norms and quantizes the f32 accumulator instead of the
    BF16-rounded projection: the same formats, values that differ from the
    unfused chain's by that rounding.
    ``raw_out`` (tests): also the BF16 projection ``[M, N]``.

    Waits (PDL) for the previous launch before it reads ``x`` and releases the
    next one once its loads are issued; ``positions`` and ``indices`` must be
    complete before the previous launch started.
    """
    M, K = x.shape
    heads = nq + 2 * nkv + niq + 1
    assert 0 < M <= MAX_ROWS and K % 128 == 0, (M, K)
    assert weight.shape == (heads * HEAD_DIM, K) and weight.is_contiguous()
    assert positions.dtype == indices.dtype == torch.int64
    assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.shape[1] == 64
    raw = raw_out is not None
    kernel = _compiled(nq, nkv, niq, M <= SMALL_M_ROWS, use_pdl, raw, f32, prefetch)
    u8 = torch.uint8
    kernel(
        x.view(u8),
        weight.view(u8),
        x_scales.view(u8).reshape(-1),
        weight_scales.view(u8).reshape(-1),
        *norm_weights,
        cos_sin_cache,
        positions,
        indices,
        fp8_q.view(u8).reshape(M, nq * HEAD_DIM),
        fp8_idx_q.view(u8).reshape(M, niq * HEAD_DIM),
        _pages(k_payload, nkv * PAGE_SIZE * _PAYLOAD),
        _pages(k_scale, nkv * PAGE_SIZE * _SCALE),
        _pages(v_payload, nkv * PAGE_SIZE * _PAYLOAD),
        _pages(v_scale, nkv * PAGE_SIZE * _SCALE),
        _pages(idx_k_payload, PAGE_SIZE * _PAYLOAD),
        _pages(idx_k_scale, PAGE_SIZE * _SCALE),
        raw_out if raw else x.new_empty((M, heads * HEAD_DIM), dtype=torch.bfloat16),
        global_scale,
        eps,
    )
