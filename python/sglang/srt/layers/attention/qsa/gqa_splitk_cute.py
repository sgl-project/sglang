# L57 vendored from TRT-LLM (L38/trtsrc qsa_sparse_gqa_splitk_cute__decode.py) for the DEP8 microbench; OpWrapper/Cell and TRT imports removed.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QSA sparse GQA for decode rows over a bf16 or e4m3 paged pool: CuTe DSL split-K + merge.

The split-K pipeline and merge of the family's `qsa_paged_sparse_gqa_nvfp4_decode`, reading K
and V as bf16 or exactly widened e4m3 -> f16 instead of NVFP4.

One CTA (eight warps) serves one (row, KV head, split): it reads q before its PDL wait,
resolves the split's selected tokens to pool rows, streams 64-token K/V tiles through a
cp.async ring, and runs S = q K^T and O += P V on `mma.sync.m16n8k16` with an online
softmax in the log2 domain. The head dimension is permuted identically in q and K (lane
quad c of k-step pair m holds dims 32m + 8c .. 32m + 8c + 7). e4m3 V rows are widened into
an f16 tile over their own ring slot once every raw read of the slot is done, so three
slots fit two CTAs an SM. With one split the CTA stores (and gates) the output; otherwise
the merge kernel combines fp32 partials by their log2-sum-exp and applies the gate.
"""

from __future__ import annotations

import math
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from cutlass.cute.runtime import make_ptr


def get_env_enable_pdl():
    return True

TILE = 64
WARPS = 8
THREADS = WARPS * 32
HEAD_DIM = 256
#: Bytes of a raw K row in shared memory, padded so a fragment read is bank-conflict free.
K_LD = {2: 576, 1: 288}
#: Bytes of a raw e4m3 V row (unpadded: the widening pass rotates its reads instead).
V8_LD = 256
#: Bytes of a V row of the MMA tile (256 + 8 elements: conflict-free ldmatrix).
SV_LD = 528
#: Bytes of a P row (64 + 8 elements).
SP_LD = 144
#: Tiles in flight at most (cp.async ring).
STAGES = 3
LOG2E = 1.4426950408889634
#: Output elements a merge CTA covers per head.
CHUNK = 128
MAX_SPLITS = 64


def _ir(x, cls, loc, ip):
    return cls(x).ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, cons, loc, ip, side=False):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _unpack(res, n, ty, loc, ip):
    return [
        ty(llvm.extractvalue(T.i32() if ty is cutlass.Int32 else T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(n)
    ]


@dsl_user_op
def _cp16z(saddr, gaddr, nbytes, *, loc=None, ip=None):
    """cp.async of 16 bytes, zero-filled past `nbytes` (0 or 16): no branch for a dead token."""
    _asm(
        T.i32(),
        [
            _ir(saddr, cutlass.Int32, loc, ip),
            _ir(gaddr, cutlass.Int64, loc, ip),
            _ir(nbytes, cutlass.Int32, loc, ip),
        ],
        "{ cp.async.cg.shared.global [$1], [$2], 16, $3; mov.u32 $0, 0; }",
        "=r,r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts4(saddr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip)]
        + [_ir(v, cutlass.Int32, loc, ip) for v in (a, b, c, d)],
        "{ st.shared.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,r,r,r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts1(saddr, a, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip), _ir(a, cutlass.Int32, loc, ip)],
        "{ st.shared.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _lds1(saddr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            T.i32(),
            [_ir(saddr, cutlass.Int32, loc, ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _lds4(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg4(gaddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_ir(gaddr, cutlass.Int64, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldsm4(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldsm4t(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _mma(a, b, c, *, loc=None, ip=None):
    """D = A B + C on m16n8k16 (f16 A/B, f32 C/D); a: 4 regs, b: 2 regs, c: 4 f32."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_ir(v, cutlass.Int32, loc, ip) for v in a]
        + [_ir(v, cutlass.Int32, loc, ip) for v in b]
        + [_ir(v, cutlass.Float32, loc, ip) for v in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
    )
    return _unpack(res, 4, cutlass.Float32, loc, ip)


@dsl_user_op
def _ex2(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [_ir(x, cutlass.Float32, loc, ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf2_to_f2(w, *, loc=None, ip=None):
    """bf16x2 -> f16x2 (through f32, round to nearest)."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [_ir(w, cutlass.Int32, loc, ip)],
            "{ .reg .b16 lo, hi; .reg .f32 fl, fh; mov.b32 {lo, hi}, $1; "
            "cvt.f32.bf16 fl, lo; cvt.f32.bf16 fh, hi; cvt.rn.f16x2.f32 $0, fh, fl; }",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _f2_pack(lo, hi, *, loc=None, ip=None):
    """Two f32 -> f16x2 (lo in the low half)."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [_ir(lo, cutlass.Float32, loc, ip), _ir(hi, cutlass.Float32, loc, ip)],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf2_pack(lo, hi, *, loc=None, ip=None):
    """Two f32 -> bf16x2 (lo in the low half)."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [_ir(lo, cutlass.Float32, loc, ip), _ir(hi, cutlass.Float32, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _stg1(gaddr, a, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [_ir(gaddr, cutlass.Int64, loc, ip), _ir(a, cutlass.Int32, loc, ip)],
        "{ st.global.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg2f(gaddr, a, b, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [
            _ir(gaddr, cutlass.Int64, loc, ip),
            _ir(a, cutlass.Float32, loc, ip),
            _ir(b, cutlass.Float32, loc, ip),
        ],
        "{ st.global.v2.f32 [$1], {$2, $3}; mov.u32 $0, 0; }",
        "=r,l,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _ldg1(gaddr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            T.i32(),
            [_ir(gaddr, cutlass.Int64, loc, ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _bf2_lo(w, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [_ir(w, cutlass.Int32, loc, ip)],
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; cvt.f32.bf16 $0, lo; }",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf2_hi(w, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [_ir(w, cutlass.Int32, loc, ip)],
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; cvt.f32.bf16 $0, hi; }",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _f32_bits(x, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(T.i32(), [_ir(x, cutlass.Float32, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc, ip)
    )


@dsl_user_op
def _bits_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(T.f32(), [_ir(x, cutlass.Int32, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip)
    )


@dsl_user_op
def _round_bf16(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [_ir(x, cutlass.Float32, loc, ip)],
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }",
            "=f,f",
            loc,
            ip,
        )
    )


def _sigmoid(x):
    """1 / (1 + exp(-x)) as the bf16 merge computes it."""
    return 1.0 / (1.0 + cute.math.exp(-cutlass.Float32(x)))


@dsl_user_op
def _e4m3x4(word, *, loc=None, ip=None):
    """Four e4m3 bytes -> two f16x2 (exact), the lower byte of each pair in the low half."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_ir(word, cutlass.Int32, loc, ip)],
        "{ .reg .b16 l, h; mov.b32 {l, h}, $2; "
        "cvt.rn.f16x2.e4m3x2 $0, l; cvt.rn.f16x2.e4m3x2 $1, h; }",
        "=r,=r,r",
        loc,
        ip,
    )
    return _unpack(res, 2, cutlass.Int32, loc, ip)


@dsl_user_op
def _lds2(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ld.shared.v2.b32 {$0, $1}, [$2];",
        "=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 2, cutlass.Int32, loc, ip)


@dsl_user_op
def _mma_bf16(a, b, c, *, loc=None, ip=None):
    """D = A B + C on m16n8k16 (bf16 A/B, f32 C/D); a: 4 regs, b: 2 regs, c: 4 f32."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_ir(v, cutlass.Int32, loc, ip) for v in a]
        + [_ir(v, cutlass.Int32, loc, ip) for v in b]
        + [_ir(v, cutlass.Float32, loc, ip) for v in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
    )
    return _unpack(res, 4, cutlass.Float32, loc, ip)


class _SplitKernel:
    def __init__(
        self,
        *,
        elem,
        group,
        kv_heads,
        width,
        tpb,
        splits,
        tps,
        scale,
        num_pages,
        bt_width,
        num_requests,
        kv_strides,
        q_strides,
        gated,
        pdl,
    ):
        assert elem in (1, 2) and group <= 16 and tpb & (tpb - 1) == 0
        self.elem = elem  # bytes an element of the pool: 2 (bf16) or 1 (e4m3)
        self.group, self.kvh, self.width, self.tpb = group, kv_heads, width, tpb
        self.splits, self.tps = splits, tps
        self.n_tiles = -(-width // TILE)
        self.scale = scale * LOG2E
        self.num_pages, self.bt_width, self.num_requests = num_pages, bt_width, num_requests
        self.kvs, self.qs = kv_strides, q_strides
        # Two CTAs an SM (at most 128 registers a thread).
        self.gated, self.pdl, self.min_blocks = gated, pdl, 2
        self.heads = group * kv_heads
        self.k_ld = K_LD[elem]
        self.stages = max(1, min(STAGES, tps))
        # shared memory (bytes): token table | ring of tile slots | P | cross-warp exchange.
        # A slot holds the tile's K and V rows: bf16 V straight in its MMA tile; e4m3 V raw,
        # widened into an MMA tile over the whole slot once its raw K and V have been read.
        self.o_tok = 0
        self.tok_bytes = -(-tps * TILE * 4 // 128) * 128
        self.raw_k = TILE * self.k_ld
        self.raw_v = TILE * (V8_LD if elem == 1 else SV_LD)
        self.raw_buf = self.raw_k + self.raw_v
        if elem == 1:
            self.raw_buf = max(self.raw_buf, TILE * SV_LD)
        self.o_raw = self.o_tok + self.tok_bytes
        self.o_sp = self.o_raw + self.stages * self.raw_buf
        self.o_red = self.o_sp + 16 * SP_LD
        self.smem = self.o_red + 2 * WARPS * 16 * 4 + 128

    @cute.jit
    def __call__(
        self,
        sel_t: cute.Tensor,
        q_ptr: cute.Pointer,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        bt_ptr: cute.Pointer,
        req_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        lse_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        rows: cutlass.Int32,
        sel_stride: cutlass.Int32,
        gate_stride: cutlass.Int32,
        gate_hs: cutlass.Int32,
        stream,
    ):
        sel = cute.make_tensor(
            sel_t.iterator, cute.make_layout((rows, self.width), stride=(sel_stride, 1))
        )
        bt = cute.make_tensor(
            bt_ptr, cute.make_layout((self.num_requests, self.bt_width), stride=(self.bt_width, 1))
        )
        req = cute.make_tensor(req_ptr, cute.make_layout((rows,), stride=(1,)))
        self.kernel(
            sel,
            q_ptr.toint(),
            k_ptr.toint(),
            v_ptr.toint(),
            bt,
            req,
            out_ptr.toint(),
            lse_ptr.toint(),
            gate_ptr.toint(),
            rows,
            gate_stride,
            gate_hs,
        ).launch(
            grid=[rows * self.kvh * self.splits, 1, 1],
            block=[THREADS, 1, 1],
            smem=self.smem,
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.jit
    def _issue(self, j, buf, tidx, kvh, s_tok, s_raw, k_base, v_base):
        """cp.async of tile `j`'s K and V rows into ring slot `buf`, committed as one group.

        The four threads of a token read 64 contiguous bytes an instruction; a token that does
        not resolve gets zeros (src-size 0). A bf16 V row lands in its MMA tile swizzled:
        16-byte chunk 8 q + k at 8 q + (k ^ 2 q), the map `ldmatrix.trans` reads through."""
        tpb: cutlass.Constexpr = self.tpb
        lt: cutlass.Constexpr = tpb.bit_length() - 1
        elem: cutlass.Constexpr = self.elem
        k_ld: cutlass.Constexpr = self.k_ld
        ks0, ks1, ks2 = self.kvs
        rk = s_raw + buf * self.raw_buf
        rv = rk + self.raw_k
        tt = tidx // 4
        q4 = tidx % 4
        ent = _lds1(s_tok + (j * TILE + tt) * 4)
        ok = ent >= 0
        e = cutlass.max(ent, 0)
        pg = cutlass.Int64(e >> lt)
        sl = e & (tpb - 1)
        n = cutlass.Int32(cutlass.select_(ok, cutlass.Int32(16), cutlass.Int32(0)))
        off = (pg * ks0 + cutlass.Int64(kvh * ks1 + sl * ks2)) * elem
        if const_expr(elem == 1):
            for i in cutlass.range_constexpr(4):
                b = 64 * i + 16 * q4
                _cp16z(rk + tt * k_ld + b, k_base + off + b, n)
                _cp16z(rv + tt * V8_LD + b, v_base + off + b, n)
        else:
            for i in cutlass.range_constexpr(8):
                b = 64 * i + 16 * q4
                # chunk 4 i + q4 of the row, at its swizzled place
                swz = 8 * (i // 2) + ((4 * (i % 2) + q4) ^ (2 * (i // 2)))
                _cp16z(rk + tt * k_ld + b, k_base + off + b, n)
                _cp16z(rv + tt * SV_LD + 16 * swz, v_base + off + b, n)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        mSel: cute.Tensor,
        q_base: cutlass.Int64,
        k_base: cutlass.Int64,
        v_base: cutlass.Int64,
        mBT: cute.Tensor,
        mReq: cute.Tensor,
        out_base: cutlass.Int64,
        lse_base: cutlass.Int64,
        gate_base: cutlass.Int64,
        rows: cutlass.Int32,
        gate_stride: cutlass.Int32,
        gate_hs: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        g = lane // 4
        c = lane % 4
        elem: cutlass.Constexpr = self.elem
        k_ld: cutlass.Constexpr = self.k_ld
        group: cutlass.Constexpr = self.group
        kvh_n: cutlass.Constexpr = self.kvh
        splits: cutlass.Constexpr = self.splits
        tps: cutlass.Constexpr = self.tps
        n_tiles_all: cutlass.Constexpr = self.n_tiles
        width: cutlass.Constexpr = self.width
        tpb: cutlass.Constexpr = self.tpb
        stages: cutlass.Constexpr = self.stages
        row = bidx // (kvh_n * splits)
        kvh = (bidx // splits) % kvh_n
        split = bidx % splits
        t0 = split * tps
        n_t = cutlass.min(tps, n_tiles_all - t0)

        smem = cutlass.utils.SmemAllocator()
        base_t = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((self.smem - 128,), stride=(1,)), byte_alignment=128
        )
        sbase = cutlass.Int32(base_t.iterator.toint())
        s_tok = sbase + self.o_tok
        s_raw = sbase + self.o_raw
        s_p = sbase + self.o_sp
        s_red = sbase + self.o_red

        if const_expr(self.pdl):
            # The merge waits before it reads anything this grid writes.
            cute.arch.griddepcontrol_launch_dependents()

        # ---- q of this KV head, before the wait: rows g and g + 8 of the m16 tile as
        # permuted A fragments. Thread (g, c) holds dims 32m + 8c .. 32m + 8c + 7 of heads
        # g and g + 8, m = 0..7; a head past the group holds zeros and stores nothing.
        qa = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(4, 1)), cutlass.Int32)
        qb = cute.make_rmem_tensor(cute.make_layout((8, 4), stride=(4, 1)), cutlass.Int32)
        qs0, qs1 = self.qs
        q_row = q_base + (cutlass.Int64(row) * qs0 + cutlass.Int64(kvh * group) * qs1) * 2
        for m in cutlass.range_constexpr(8):
            off = cutlass.Int64((32 * m + 8 * c) * 2)
            hac = cutlass.min(g, group - 1)
            w4 = _ldg4(q_row + cutlass.Int64(hac) * (qs1 * 2) + off)
            hb = g + 8
            hbc = cutlass.min(hb, group - 1)
            w4b = _ldg4(q_row + cutlass.Int64(hbc) * (qs1 * 2) + off)
            for e in cutlass.range_constexpr(4):
                wa = w4[e]
                wb = w4b[e]
                if const_expr(elem == 1):
                    wa = _bf2_to_f2(wa)
                    wb = _bf2_to_f2(wb)
                qa[m, e] = cutlass.Int32(cutlass.select_(g < group, wa, cutlass.Int32(0)))
                qb[m, e] = cutlass.Int32(cutlass.select_(hb < group, wb, cutlass.Int32(0)))
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        # ---- the token table of this split: page * tpb + slot, or -1 ---------------------
        rq = cutlass.Int64(mReq[row])
        req_ok = (rq >= 0) & (rq < self.num_requests)
        safe_req = cutlass.Int32(
            cutlass.min(cutlass.max(rq, cutlass.Int64(0)), cutlass.Int64(self.num_requests - 1))
        )
        for i in cutlass.range_constexpr(-(-(tps * TILE) // THREADS)):
            cl = tidx + i * THREADS
            col = t0 * TILE + cl
            colc = cutlass.min(col, width - 1)
            tok = mSel[row, colc]
            ok = req_ok & (col < width) & (tok >= 0)
            safe_tok = cutlass.max(tok, 0)
            lp = safe_tok // tpb
            ok = ok & (lp < self.bt_width)
            page = mBT[safe_req, cutlass.min(lp, self.bt_width - 1)]
            ok = ok & (page >= 0) & (page < self.num_pages)
            ent = cutlass.Int32(cutlass.select_(ok, page * tpb + safe_tok % tpb, cutlass.Int32(-1)))
            if cl < tps * TILE:
                _sts1(s_tok + cl * 4, ent)
        cute.arch.sync_threads()

        # Tiles 0 .. stages - 2 in flight (tile 0 alone when one tile is the whole split).
        for s in cutlass.range_constexpr(max(stages - 1, 1)):
            if s < n_t:
                self._issue(s, s, tidx, kvh, s_tok, s_raw, k_base, v_base)

        neg_inf = cutlass.Float32(-math.inf)
        st = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        st[0] = neg_inf  # running max, head g
        st[1] = neg_inf  # running max, head g + 8
        st[2] = cutlass.Float32(0.0)  # this thread's share of the running sum, head g
        st[3] = cutlass.Float32(0.0)  # ... head g + 8 (reduced over the CTA at the end)
        acc = cute.make_rmem_tensor(cute.make_layout((4, 4), stride=(4, 1)), cutlass.Float32)
        acc.fill(0.0)
        score_scale = cutlass.Float32(self.scale)

        # loop-invariant per-thread offsets
        vt = tidx // 4
        vq = tidx % 4
        v_dst = vt * SV_LD + 128 * vq
        ktok = warp * 8 + g
        k_src = ktok * k_ld + (8 * c if elem == 1 else 16 * c)
        ta = warp * 8 + 2 * c
        p_st_g = s_p + g * SP_LD + ta * 2
        p_st_h = p_st_g + 8 * SP_LD
        p_ld = s_p + ((lane % 8) + 8 * ((lane // 8) % 2)) * SP_LD + 16 * (lane // 16)
        v_ld_row = ((lane % 8) + 8 * ((lane // 8) % 2)) * SV_LD
        ci0 = 4 * warp + lane // 16
        ci1 = ci0 + 2
        v_ld0 = v_ld_row + 16 * ((ci0 & ~7) | ((ci0 & 7) ^ (2 * ((ci0 >> 3) & 3))))
        v_ld1 = v_ld_row + 16 * ((ci1 & ~7) | ((ci1 & 7) ^ (2 * ((ci1 >> 3) & 3))))
        red_g = s_red + g * WARPS * 4
        red_h = s_red + (g + 8) * WARPS * 4

        for j in cutlass.range(n_t):
            buf = j % stages
            if const_expr(stages > 2):
                if j + 1 < n_t:
                    cute.arch.cp_async_wait_group(stages - 2)
                else:
                    cute.arch.cp_async_wait_group(0)
            else:
                cute.arch.cp_async_wait_group(0)
            # [A] tile j landed; every warp is past tile j - 1, so its ring slot is free
            cute.arch.sync_threads()
            if const_expr(stages > 1):
                if j + stages - 1 < n_t:
                    self._issue(
                        j + stages - 1,
                        (j + stages - 1) % stages,
                        tidx,
                        kvh,
                        s_tok,
                        s_raw,
                        k_base,
                        v_base,
                    )
            rk = s_raw + buf * self.raw_buf
            rv = rk + self.raw_k
            # P V reads V from its MMA tile: where bf16 rows landed, or the e4m3 tile widened
            # over the slot.
            sv = rk if elem == 1 else rv

            # -- S = q K^T for this warp's eight tokens (two accumulator chains)
            zero = cutlass.Float32(0.0)
            sa = [zero, zero, zero, zero]
            sb = [zero, zero, zero, zero]
            kb = []
            for m in cutlass.range_constexpr(8):
                if const_expr(elem == 1):
                    w2 = _lds2(rk + k_src + 32 * m)
                    lo0, hi0 = _e4m3x4(w2[0])
                    lo1, hi1 = _e4m3x4(w2[1])
                    kb.append([lo0, hi0, lo1, hi1])
                else:
                    kb.append(_lds4(rk + k_src + 64 * m))
            for m in cutlass.range_constexpr(8):
                b = kb[m]
                a_lo = (qa[m, 0], qb[m, 0], qa[m, 1], qb[m, 1])
                a_hi = (qa[m, 2], qb[m, 2], qa[m, 3], qb[m, 3])
                if const_expr(m % 2 == 0):
                    sa = self._mma(a_lo, (b[0], b[1]), sa)
                    sa = self._mma(a_hi, (b[2], b[3]), sa)
                else:
                    sb = self._mma(a_lo, (b[0], b[1]), sb)
                    sb = self._mma(a_hi, (b[2], b[3]), sb)

            # mask + scale; tokens 8w + 2c, 8w + 2c + 1
            ea = _lds1(s_tok + (j * TILE + ta) * 4)
            eb = _lds1(s_tok + (j * TILE + ta + 1) * 4)
            s0 = cutlass.Float32(cutlass.select_(ea >= 0, (sa[0] + sb[0]) * score_scale, neg_inf))
            s1 = cutlass.Float32(cutlass.select_(eb >= 0, (sa[1] + sb[1]) * score_scale, neg_inf))
            s2 = cutlass.Float32(cutlass.select_(ea >= 0, (sa[2] + sb[2]) * score_scale, neg_inf))
            s3 = cutlass.Float32(cutlass.select_(eb >= 0, (sa[3] + sb[3]) * score_scale, neg_inf))
            mg = cute.arch.fmax(s0, s1)
            mh = cute.arch.fmax(s2, s3)
            mg = cute.arch.fmax(mg, cute.arch.shuffle_sync_bfly(mg, offset=1))
            mh = cute.arch.fmax(mh, cute.arch.shuffle_sync_bfly(mh, offset=1))
            mg = cute.arch.fmax(mg, cute.arch.shuffle_sync_bfly(mg, offset=2))
            mh = cute.arch.fmax(mh, cute.arch.shuffle_sync_bfly(mh, offset=2))
            if c == 0:
                _sts1(red_g + warp * 4, _f32_bits(mg))
                _sts1(red_h + warp * 4, _f32_bits(mh))
            cute.arch.sync_threads()  # [B] maxes; every warp is past its K reads
            vw = []
            if const_expr(elem == 1):
                # The raw e4m3 V rows into registers. Thread: token tidx // 4, dims 64q ..
                # 64q + 63 (q = tidx % 4), its four 16-byte reads rotated by q // 2 and by the
                # token's parity, so a quarter-warp's reads hit eight banks.
                for i in cutlass.range_constexpr(4):
                    ii = (i + vq // 2 + 2 * (vt % 2)) % 4
                    vw.append((ii, _lds4(rv + vt * V8_LD + 64 * vq + 16 * ii)))
            rg0 = _lds4(red_g)
            rg1 = _lds4(red_g + 16)
            rh0 = _lds4(red_h)
            rh1 = _lds4(red_h + 16)
            tmg = st[0]
            tmh = st[1]
            for e in cutlass.range_constexpr(4):
                tmg = cute.arch.fmax(tmg, cute.arch.fmax(_bits_f32(rg0[e]), _bits_f32(rg1[e])))
                tmh = cute.arch.fmax(tmh, cute.arch.fmax(_bits_f32(rh0[e]), _bits_f32(rh1[e])))
            safe_g = cutlass.Float32(cutlass.select_(tmg == neg_inf, cutlass.Float32(0.0), tmg))
            safe_h = cutlass.Float32(cutlass.select_(tmh == neg_inf, cutlass.Float32(0.0), tmh))
            corr_g = _ex2(st[0] - safe_g)
            corr_h = _ex2(st[1] - safe_h)
            p0 = _ex2(s0 - safe_g)
            p1 = _ex2(s1 - safe_g)
            p2 = _ex2(s2 - safe_h)
            p3 = _ex2(s3 - safe_h)
            if const_expr(elem == 1):
                _sts1(p_st_g, _f2_pack(p0, p1))
                _sts1(p_st_h, _f2_pack(p2, p3))
            else:
                _sts1(p_st_g, _bf2_pack(p0, p1))
                _sts1(p_st_h, _bf2_pack(p2, p3))
            st[0] = tmg
            st[1] = tmh
            st[2] = st[2] * corr_g + (p0 + p1)
            st[3] = st[3] * corr_h + (p2 + p3)
            cute.arch.sync_threads()  # [C] P; every raw read of this slot is done
            if const_expr(elem == 1):
                # -- the e4m3 V tile widened (exact) into the f16 MMA tile over the slot
                for ii, w in vw:
                    a0, a1 = _e4m3x4(w[0])
                    a2, a3 = _e4m3x4(w[1])
                    b0, b1 = _e4m3x4(w[2])
                    b2, b3 = _e4m3x4(w[3])
                    _sts4(rk + v_dst + 16 * ((2 * ii) ^ (2 * vq)), a0, a1, a2, a3)
                    _sts4(rk + v_dst + 16 * ((2 * ii + 1) ^ (2 * vq)), b0, b1, b2, b3)
                cute.arch.sync_threads()  # [D] the V tile

            # -- O += P V: this warp's dims 32w .. 32w + 31 (n-tiles of 8)
            if cute.arch.vote_any_sync((corr_g != 1.0) | (corr_h != 1.0)):
                for nt in cutlass.range_constexpr(4):
                    acc[nt, 0] = acc[nt, 0] * corr_g
                    acc[nt, 1] = acc[nt, 1] * corr_g
                    acc[nt, 2] = acc[nt, 2] * corr_h
                    acc[nt, 3] = acc[nt, 3] * corr_h
            for kk in cutlass.range_constexpr(4):
                a = _ldsm4(p_ld + 32 * kk)
                b0 = _ldsm4t(sv + v_ld0 + 16 * kk * SV_LD)
                b1 = _ldsm4t(sv + v_ld1 + 16 * kk * SV_LD)
                r0 = self._mma(a, (b0[0], b0[1]), (acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3]))
                r1 = self._mma(a, (b0[2], b0[3]), (acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3]))
                r2 = self._mma(a, (b1[0], b1[1]), (acc[2, 0], acc[2, 1], acc[2, 2], acc[2, 3]))
                r3 = self._mma(a, (b1[2], b1[3]), (acc[3, 0], acc[3, 1], acc[3, 2], acc[3, 3]))
                for e in cutlass.range_constexpr(4):
                    acc[0, e] = r0[e]
                    acc[1, e] = r1[e]
                    acc[2, e] = r2[e]
                    acc[3, e] = r3[e]

        # ---- the running sums over the quad and the warps -----------------------------------
        lsg = st[2]
        lsh = st[3]
        lsg = lsg + cute.arch.shuffle_sync_bfly(lsg, offset=1)
        lsh = lsh + cute.arch.shuffle_sync_bfly(lsh, offset=1)
        lsg = lsg + cute.arch.shuffle_sync_bfly(lsg, offset=2)
        lsh = lsh + cute.arch.shuffle_sync_bfly(lsh, offset=2)
        cute.arch.sync_threads()
        if c == 0:
            _sts1(red_g + warp * 4, _f32_bits(lsg))
            _sts1(red_h + warp * 4, _f32_bits(lsh))
        cute.arch.sync_threads()
        ug0 = _lds4(red_g)
        ug1 = _lds4(red_g + 16)
        uh0 = _lds4(red_h)
        uh1 = _lds4(red_h + 16)
        tsg = cutlass.Float32(0.0)
        tsh = cutlass.Float32(0.0)
        for e in cutlass.range_constexpr(4):
            tsg = tsg + _bits_f32(ug0[e])
            tsh = tsh + _bits_f32(uh0[e])
        for e in cutlass.range_constexpr(4):
            tsg = tsg + _bits_f32(ug1[e])
            tsh = tsh + _bits_f32(uh1[e])
        self._epilogue(
            acc,
            st,
            tsg,
            tsh,
            row,
            kvh,
            split,
            warp,
            g,
            c,
            rows,
            out_base,
            lse_base,
            gate_base,
            gate_stride,
            gate_hs,
        )

    def _mma(self, a, b, c):
        """The tile MMA in the pool's type: f16 over an e4m3 pool, bf16 over a bf16 one."""
        return _mma(a, b, c) if self.elem == 1 else _mma_bf16(a, b, c)

    @cute.jit
    def _epilogue(
        self,
        acc,
        st,
        lg,
        lh,
        row,
        kvh,
        split,
        warp,
        g,
        c,
        rows,
        out_base,
        lse_base,
        gate_base,
        gate_stride,
        gate_hs,
    ):
        """Heads g and g + 8's normalized outputs: the bf16 result (gated when the gate rides
        this launch) with one split, else the fp32 partial and its log2-sum-exp."""
        group: cutlass.Constexpr = self.group
        heads: cutlass.Constexpr = self.heads
        splits: cutlass.Constexpr = self.splits
        neg_inf = cutlass.Float32(-math.inf)
        ig = cutlass.Float32(0.0)
        ih = cutlass.Float32(0.0)
        if lg > 0.0:
            ig = 1.0 / lg
        if lh > 0.0:
            ih = 1.0 / lh
        hg = kvh * group + g
        hh = kvh * group + g + 8
        okg = g < group
        okh = (g + 8) < group
        for nt in cutlass.range_constexpr(4):
            d = 32 * warp + 8 * nt + 2 * c
            og0 = acc[nt, 0] * ig
            og1 = acc[nt, 1] * ig
            oh0 = acc[nt, 2] * ih
            oh1 = acc[nt, 3] * ih
            if const_expr(splits == 1):
                ag = out_base + (cutlass.Int64(row) * heads + hg) * (HEAD_DIM * 2) + d * 2
                ah = out_base + (cutlass.Int64(row) * heads + hh) * (HEAD_DIM * 2) + d * 2
                if okg:
                    if const_expr(self.gated):
                        gw = _ldg1(
                            gate_base + (cutlass.Int64(row) * gate_stride + hg * gate_hs + d) * 2
                        )
                        og0 = _round_bf16(og0) * _sigmoid(_bf2_lo(gw))
                        og1 = _round_bf16(og1) * _sigmoid(_bf2_hi(gw))
                    _stg1(ag, _bf2_pack(og0, og1))
                if okh:
                    if const_expr(self.gated):
                        gw2 = _ldg1(
                            gate_base + (cutlass.Int64(row) * gate_stride + hh * gate_hs + d) * 2
                        )
                        oh0 = _round_bf16(oh0) * _sigmoid(_bf2_lo(gw2))
                        oh1 = _round_bf16(oh1) * _sigmoid(_bf2_hi(gw2))
                    _stg1(ah, _bf2_pack(oh0, oh1))
            else:
                pg_ = (
                    out_base
                    + ((cutlass.Int64(split) * rows + row) * heads + hg) * (HEAD_DIM * 4)
                    + d * 4
                )
                ph_ = (
                    out_base
                    + ((cutlass.Int64(split) * rows + row) * heads + hh) * (HEAD_DIM * 4)
                    + d * 4
                )
                if okg:
                    _stg2f(pg_, og0, og1)
                if okh:
                    _stg2f(ph_, oh0, oh1)
        if const_expr(splits > 1):
            if warp == 0:
                if c == 0:
                    if okg:
                        lse_g = neg_inf
                        if lg > 0.0:
                            lse_g = st[0] + cute.math.log2(lg)
                        _stg1(
                            lse_base + ((cutlass.Int64(split) * rows + row) * heads + hg) * 4,
                            _f32_bits(lse_g),
                        )
                    if okh:
                        lse_h = neg_inf
                        if lh > 0.0:
                            lse_h = st[1] + cute.math.log2(lh)
                        _stg1(
                            lse_base + ((cutlass.Int64(split) * rows + row) * heads + hh) * 4,
                            _f32_bits(lse_h),
                        )


# ---------------------------------------------------------------------------------------
# merge kernel (splits > 1)
# ---------------------------------------------------------------------------------------


class _MergeKernel:
    def __init__(self, *, heads, splits, gated, pdl):
        assert HEAD_DIM % CHUNK == 0 and 1 < splits <= MAX_SPLITS
        self.heads, self.splits, self.gated, self.pdl = heads, splits, gated, pdl
        self.chunks = HEAD_DIM // CHUNK
        # at least four warps: the final pass needs a thread per element of the chunk
        self.warps = max(4, min(8, splits))
        self.spw = -(-splits // self.warps)

    @cute.jit
    def __call__(
        self,
        gate_t: cute.Tensor,
        part_ptr: cute.Pointer,
        lse_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        rows: cutlass.Int32,
        gate_stride: cutlass.Int32,
        gate_hs: cutlass.Int32,
        stream,
    ):
        lse = cute.make_tensor(
            lse_ptr,
            cute.make_layout(
                (self.splits, rows, self.heads), stride=(rows * self.heads, self.heads, 1)
            ),
        )
        out = cute.make_tensor(
            out_ptr,
            cute.make_layout(
                (rows, self.heads, HEAD_DIM), stride=(self.heads * HEAD_DIM, HEAD_DIM, 1)
            ),
        )
        self.kernel(
            gate_t.iterator.toint(), part_ptr.toint(), lse, out, rows, gate_stride, gate_hs
        ).launch(
            grid=[rows * self.heads * self.chunks, 1, 1],
            block=[self.warps * 32, 1, 1],
            smem=self.warps * CHUNK * 4 + 64,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        gate_base: cutlass.Int64,
        part_base: cutlass.Int64,
        mLse,
        mOut,
        rows: cutlass.Int32,
        gate_stride: cutlass.Int32,
        gate_hs: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_i = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        per_row: cutlass.Constexpr = self.heads * self.chunks
        spw: cutlass.Constexpr = self.spw
        row = bidx // per_row
        head = (bidx % per_row) // self.chunks
        c0 = (bidx % self.chunks) * CHUNK
        red = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32,
            cute.make_layout((self.warps, CHUNK), stride=(CHUNK, 1)),
            byte_alignment=16,
        )
        gval = cutlass.Float32(0.0)
        if const_expr(self.gated):
            if tidx < CHUNK:
                gw = _ldg1(
                    gate_base
                    + (cutlass.Int64(row) * gate_stride + head * gate_hs + c0 + (tidx & ~1)) * 2
                )
                gval = cutlass.Float32(cutlass.select_((tidx & 1) == 0, _bf2_lo(gw), _bf2_hi(gw)))
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        neg_inf = cutlass.Float32(-math.inf)
        l0 = neg_inf
        l1 = neg_inf
        if lane < self.splits:
            l0 = mLse[lane, row, head]
        if lane + 32 < self.splits:
            l1 = mLse[lane + 32, row, head]
        p = cute.make_rmem_tensor(cute.make_layout((spw, 4), stride=(4, 1)), cutlass.Float32)
        for jj in cutlass.range_constexpr(spw):
            sidx = cutlass.min(warp_i * spw + jj, self.splits - 1)
            w4 = _ldg4(
                part_base
                + ((cutlass.Int64(sidx) * rows + row) * self.heads + head) * (HEAD_DIM * 4)
                + (c0 + 4 * lane) * 4
            )
            for e in cutlass.range_constexpr(4):
                p[jj, e] = _bits_f32(w4[e])
        mx = cute.arch.warp_reduction_max(cute.arch.fmax(l0, l1))
        w0 = cutlass.Float32(0.0)
        w1 = cutlass.Float32(0.0)
        if mx > neg_inf:
            w0 = cute.math.exp2(l0 - mx)
            w1 = cute.math.exp2(l1 - mx)
        den = cute.arch.warp_reduction_sum(w0 + w1)
        acc = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        acc.fill(0.0)
        for jj in cutlass.range_constexpr(spw):
            sidx = warp_i * spw + jj
            wa = cute.arch.shuffle_sync(w0, sidx % 32)
            wb = cute.arch.shuffle_sync(w1, sidx % 32)
            w = cutlass.Float32(cutlass.select_(sidx < 32, wa, wb))
            w = cutlass.Float32(cutlass.select_(sidx < self.splits, w, cutlass.Float32(0.0)))
            for e in cutlass.range_constexpr(4):
                acc[e] = w * p[jj, e] + acc[e]
        for e in cutlass.range_constexpr(4):
            red[warp_i, 4 * lane + e] = acc[e]
        cute.arch.sync_threads()
        if tidx < CHUNK:
            tot = cutlass.Float32(0.0)
            for w_ in cutlass.range_constexpr(self.warps):
                tot = tot + red[w_, tidx]
            merged = cutlass.Float32(0.0)
            if den > 0.0:
                merged = tot / den
            if const_expr(self.gated):
                att = merged.to(cutlass.BFloat16).to(cutlass.Float32)
                merged = att * (1.0 / (1.0 + cute.math.exp(-gval)))
            mOut[row, head, c0 + tidx] = merged.to(cutlass.BFloat16)


# ---------------------------------------------------------------------------------------
# launch
# ---------------------------------------------------------------------------------------

_COMPILED: dict = {}
#: (geometry, gated, gate tensor rank) forms whose every reachable split plan is compiled.
_PLANNED: set = set()

#: Splits by (rows x KV heads), per pool element size, measured at the routed geometries
#: (`MAX_ROWS`): one tile a CTA while the grid is under about a wave, then fewer, longer splits;
#: one split past the last bound.
_SPLIT_TABLE = {
    2: ((8, 33), (16, 9)),
    1: ((4, 33), (8, 11), (32, 9), (64, 4), (256, 2)),
}
#: Past the table's last bound at one KV head over e4m3 (a tp2 / tep2 rank): two or three
#: shorter splits a row keep more latency-bound tile chains in flight than one split.
_WIDE_SPLITS_ONE_KV = {1: ((320, 2), (1024, 3))}
#: At one KV head over e4m3, from 65 pairs these replace the table's 2: split counts whose CTAs
#: (rows x splits, two an SM) fill whole waves.
_MID_SPLITS_ONE_KV = {1: ((96, 6), (160, 2), (256, 3))}

_POOL_ELEM = {torch.bfloat16: 2, torch.float8_e4m3fn: 1}


def plan_splits(rows: int, kv_heads: int, width: int, elem: int) -> tuple[int, int]:
    """(splits, tiles per split) for this many (row, KV head) pairs over a pool of `elem`-byte
    elements."""
    n_tiles = -(-width // TILE)
    pairs = rows * kv_heads
    want = 1
    table = _SPLIT_TABLE[elem]
    if kv_heads == 1:
        mid = _MID_SPLITS_ONE_KV.get(elem, ())
        lead = tuple(e for e in table if not mid or e[0] <= 64)
        rest = tuple(e for e in table if mid and e[0] > 256)
        table = lead + mid + rest + _WIDE_SPLITS_ONE_KV.get(elem, ())
    for bound, sp in table:
        if pairs <= bound:
            want = sp
            break
    want = max(1, min(n_tiles, want, MAX_SPLITS))
    tps = -(-n_tiles // want)
    return -(-n_tiles // tps), tps


def reachable_plans(max_rows: int, kv_heads: int, width: int, elem: int) -> list:
    """Every `(splits, tiles per split)` `plan_splits` returns for 1..max_rows rows."""
    return sorted({plan_splits(r, kv_heads, width, elem) for r in range(1, max_rows + 1)})


def _compile_split(geometry: tuple, splits: int, tps: int, gated: bool, kern_kw: dict, args):
    """The split pass of `geometry` at plan `(splits, tps)` (`gated`: the one-split pass stores
    the gated output), compiled once; `args()` builds the compile arguments."""
    key = geometry + (splits, tps, gated)
    fn = _COMPILED.get(key)
    if fn is None:
        kern = _SplitKernel(splits=splits, tps=tps, gated=gated, **kern_kw)
        fn = cute.compile(kern, *args(), options="--opt-level 2 --enable-tvm-ffi")
        _COMPILED[key] = fn
    return fn


def _compile_merge(heads: int, splits: int, gated: bool, pdl: bool, gdim: int, args):
    """The merge of `splits` partials, compiled once per gate tensor rank `gdim` (the trunk's
    `[rows, Hq * D]` gate, the draft layer's `[rows, Hq, D]` view, q when ungated); `args()`
    builds the compile arguments."""
    key = ("merge", heads, splits, gated, gdim, pdl)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = cute.compile(
            _MergeKernel(heads=heads, splits=splits, gated=gated, pdl=pdl),
            *args(),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


def _ptr(t: torch.Tensor, dtype, align=16):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def sparse_gqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    selected_tokens: torch.Tensor,
    request_indices: torch.Tensor,
    tokens_per_block: int,
    softmax_scale: float,
    output_gate: Optional[torch.Tensor] = None,
    max_rows: Optional[int] = None,
) -> torch.Tensor:
    """`QsaSparseGqaSplitkCute.__call__`: split pass, then the merge when there are splits."""
    rows, num_q_heads, head_dim = q.shape
    num_pages, num_kv_heads, tpb, dim = k_cache.shape
    elem = _POOL_ELEM[k_cache.dtype]
    assert head_dim == HEAD_DIM and dim == HEAD_DIM and tpb == tokens_per_block
    assert q.dtype == torch.bfloat16 and q.stride(2) == 1
    assert v_cache.dtype == k_cache.dtype and v_cache.shape == k_cache.shape
    assert k_cache.stride() == v_cache.stride() and k_cache.stride(3) == 1
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    assert block_table.stride(0) == block_table.shape[1], "row-contiguous block table"
    assert selected_tokens.dtype == torch.int32 and selected_tokens.stride(1) == 1
    assert request_indices.is_contiguous() and request_indices.dtype in (torch.int32, torch.int64)
    group = num_q_heads // num_kv_heads
    width = selected_tokens.shape[1]
    out = torch.empty((rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=q.device)
    if rows == 0:
        return out
    n_splits, tps = plan_splits(rows, num_kv_heads, width, elem)
    use_pdl = bool(get_env_enable_pdl())
    gated = output_gate is not None
    gate_hs = head_dim
    if gated:
        assert output_gate.dtype == torch.bfloat16 and output_gate.stride(-1) == 1
        if output_gate.dim() == 3:
            assert output_gate.shape == q.shape
            gate_hs = output_gate.stride(1)
        else:
            assert output_gate.shape == (rows, num_q_heads * head_dim)
    req64 = request_indices.dtype == torch.int64
    if n_splits > 1:
        part = torch.empty(
            (n_splits, rows, num_q_heads, head_dim), dtype=torch.float32, device=q.device
        )
        lse = torch.empty((n_splits, rows, num_q_heads), dtype=torch.float32, device=q.device)
        o_t, l_t = part, lse
    else:
        o_t, l_t = out, out
    gate_t = output_gate if gated else q
    gate_stride = output_gate.stride(0) if gated else 0
    # The compile key without the split plan (rows pick it) and the one-split gate.
    geometry = (
        elem,
        group,
        num_kv_heads,
        width,
        tpb,
        float(softmax_scale),
        num_pages,
        tuple(block_table.shape),
        tuple(k_cache.stride()[:3]),
        tuple(q.stride()[:2]),
        req64,
        use_pdl,
    )
    kern_kw = dict(
        elem=elem,
        group=group,
        kv_heads=num_kv_heads,
        width=width,
        tpb=tpb,
        scale=float(softmax_scale),
        num_pages=num_pages,
        bt_width=block_table.shape[1],
        num_requests=block_table.shape[0],
        kv_strides=tuple(k_cache.stride()[:3]),
        q_strides=tuple(q.stride()[:2]),
        pdl=use_pdl,
    )

    def split_args():
        return (
            from_dlpack(selected_tokens, assumed_align=4).mark_layout_dynamic(leading_dim=1),
            _ptr(q, cutlass.BFloat16),
            _ptr(k_cache, cutlass.Uint8),
            _ptr(v_cache, cutlass.Uint8),
            _ptr(block_table, cutlass.Int32, 4),
            _ptr(request_indices, cutlass.Int64 if req64 else cutlass.Int32, 8 if req64 else 4),
            _ptr(o_t, cutlass.Float32),
            _ptr(l_t, cutlass.Float32),
            _ptr(gate_t, cutlass.BFloat16),
            cutlass.Int32(rows),
            cutlass.Int32(selected_tokens.stride(0)),
            cutlass.Int32(gate_stride),
            cutlass.Int32(gate_hs),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        )

    def merge_args(gate, stride):
        # The partials' pointers only type the compile (a one-split call has none: `out`'s).
        return lambda: (
            from_dlpack(gate, assumed_align=16).mark_layout_dynamic(leading_dim=gate.dim() - 1),
            _ptr(o_t, cutlass.Float32),
            _ptr(l_t, cutlass.Float32, 4),
            _ptr(out, cutlass.BFloat16),
            cutlass.Int32(rows),
            cutlass.Int32(stride),
            cutlass.Int32(gate_hs),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        )

    # The plan depends on the call's row count: the first call of a geometry in a gate form
    # compiles the split pass and merge of every plan its rows can reach (`MAX_ROWS`), so no
    # serving step compiles one; a gated call also compiles the ungated flavours, which a mixed
    # step's generation rows (and a draft-extend step's) call at the geometry a decode step
    # calls gated. The engine's warmup runs each captured decode batch eagerly first. A caller
    # that routes a geometry here past the op's table names its own reach (`max_rows`).
    form = geometry + (gated, gate_t.dim())
    if form not in _PLANNED:
        _PLANNED.add(form)
        cap = max(rows, MAX_ROWS.get((num_q_heads, num_kv_heads, k_cache.dtype), 0), max_rows or 0)
        for splits, per in reachable_plans(cap, num_kv_heads, width, elem):
            _compile_split(geometry, splits, per, gated and splits == 1, kern_kw, split_args)
            if splits == 1:
                if gated:
                    _compile_split(geometry, splits, per, False, kern_kw, split_args)
                continue
            gm = merge_args(gate_t, gate_stride)
            _compile_merge(num_q_heads, splits, gated, use_pdl, gate_t.dim(), gm)
            if gated:
                _compile_merge(num_q_heads, splits, False, use_pdl, q.dim(), merge_args(q, 0))
    fn = _compile_split(geometry, n_splits, tps, gated and n_splits == 1, kern_kw, split_args)
    fn(
        selected_tokens,
        q.data_ptr(),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        block_table.data_ptr(),
        request_indices.data_ptr(),
        o_t.data_ptr(),
        l_t.data_ptr(),
        gate_t.data_ptr(),
        rows,
        selected_tokens.stride(0),
        gate_stride,
        gate_hs,
    )
    if n_splits == 1:
        return out
    mfn = _compile_merge(
        num_q_heads, n_splits, gated, use_pdl, gate_t.dim(), merge_args(gate_t, gate_stride)
    )
    mfn(gate_t, part.data_ptr(), lse.data_ptr(), out.data_ptr(), rows, gate_stride, gate_hs)
    return out


def serves(q: torch.Tensor, k_cache: torch.Tensor, selected_tokens: torch.Tensor) -> bool:
    """Whether the target sends this decode call (no prefill pair) here: a certified head
    geometry and pool dtype, at most `MAX_ROWS` rows of it."""
    if q.dim() != 3 or k_cache.dim() != 4 or q.dtype != torch.bfloat16:
        return False
    rows, num_q_heads, head_dim = q.shape
    cap = MAX_ROWS.get((num_q_heads, k_cache.shape[1], k_cache.dtype), 0)
    return (
        0 < rows <= cap
        and head_dim == HEAD_DIM
        and k_cache.shape[3] == HEAD_DIM
        and selected_tokens.shape[1] > TILE
    )


#: Rows the target sends here per (q heads, KV heads, pool dtype), up to the row counts measured
#: faster than the composition: a tp4 / tep4 rank over bf16, a dep4 rank and a tp2 / tep2 rank
#: under kv_fp8. Anything else keeps `qsa_paged_sparse_gqa` (24 / 2 over bf16 measured slower:
#: a bf16 tile slot holds 70 KB, one CTA an SM).
MAX_ROWS = {
    (6, 1, torch.bfloat16): 16,
    (24, 2, torch.float8_e4m3fn): 128,
    (12, 1, torch.float8_e4m3fn): 512,
}

#: QSA geometry: 32-token pages, 2048 + 4 - 1 selected tokens a row, a `max_seq_len` 262144 table.
_QSA = dict(tokens_per_block=32, compress_ratio=4, token_topk=2048, head_dim=256, pages=8196)
#: The engine's trunk: a slot holds every attention layer's K and V role pages (two more under
#: attention DP with the draft layer); the calls read layer 11's.
_TEP4 = dict(_QSA, q_heads=6, kv_heads=1, slots=4, slot_pages=24, layer=11, kv=torch.bfloat16)
_DEP4 = dict(
    _QSA, q_heads=24, kv_heads=2, slots=128, slot_pages=26, layer=11, kv=torch.float8_e4m3fn
)
_TEP2 = dict(
    _QSA, q_heads=12, kv_heads=1, slots=128, slot_pages=24, layer=11, kv=torch.float8_e4m3fn
)
#: The element offset the cells' pools straddle in the layer's K and V planes.
_OFFSET_EDGE = 2**31


