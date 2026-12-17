"""TEP-shard QSA sparse GQA for verify / decode rows over an E4M3 pool, read in place.

Split-K pass then merge (with the sigmoid output gate), replacing the k/v casts, the
fused_kv_prepare pack, trtllm-gen decode and fused_sigmoid_mul of a TP>1 target verify.

Split-K: one CTA (eight warps) a (row, KV head, split) walks the split's tiles of CAP = 64
selected tokens. Before its PDL wait it stages the KV head's query heads; after it, it resolves
each token from the row's block indices (block -> RATIO positions, then the uncompressed tail
up to the row's query position, as fused_kv_prepare EXPAND + CHAIN) through req_to_token to a
pool slot, double-buffers the raw E4M3 K/V rows by cp.async (zero-fill for an entry that does
not resolve), runs q K^T and P V on m16n8k16 bf16 MMAs with the E4M3 -> bf16 widen done in
registers (exact), an online softmax across the split's tiles, and stores each head's
normalized partial and log2-sum-exp. Rows 8..15 of the MMAs are zeros (at most 8 q heads a
KV head). The merge weighs the splits by their LSE and applies the gate to the bf16-rounded
value, as fused_sigmoid_mul does.

Semantics per row: an entry inside the row's count that does not resolve is attended as
K = V = 0 (score 0), as the packed rows are; entries past the count are masked.
The new K/V must already be in the pool (the caller writes them first).
"""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

#: Rows served: one to eight requests of an MTP-3 verify step (four rows each).
MAX_ROWS = 32
#: Merge: output elements a CTA covers; most splits it reads.
CHUNK = 128
MAX_SPLITS = 64
#: Selected tokens a tile.
CAP = 64
#: MMA rows; a group of query heads fills at most half of them.
M = 16
#: Most query heads a KV head: the MMA rows the A fragments hold (0..7).
MAX_GROUP = M // 2
#: bf16 elements of padding after each shared q and P row and the K scratch's rows (keeps the
#: MMA fragment reads free of bank conflicts).
PAD = 8
WARPS = 8
THREADS = WARPS * 32
HEAD_DIM = 256
#: Bytes a raw e4m3 K or V row takes in a slot: 256 + 16, so the lanes of one warp hit 32
#: distinct banks.
RAW_PITCH = HEAD_DIM + 16
#: Bytes of one raw slot: a tile's K rows then its V rows; two slots.
SLOT = 2 * CAP * RAW_PITCH
LOG2E = 1.4426950408889634
#: CTAs a launch aims at: two an SM on GB300 (152 SMs).
WAVE_CTAS = 304
#: Shared memory two CTAs an SM may each claim on sm_100 / sm_103 (228 KiB an SM, 1 KiB
#: reserved a CTA).
_SMEM_TWO_PER_SM = 233472 // 2 - 1024
#: Tiles a split may walk: the token table (256 bytes a tile) has to leave two CTAs an SM.
MAX_TPS = 16
#: Fewest splits a launch may have. The imported merge (`_MergeKernel` of the bf16 decode
#: entry) launches `min(8, splits)` warps and writes its 128 output elements a CTA from the
#: threads that exist: with 2 or 3 splits (64 or 96 threads) it would leave 64 or 32 of every
#: 128 elements unwritten. Four splits give it 128 threads.
MIN_SPLITS = 4



# inline PTX helpers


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


def _unpack_i32(res, n, loc, ip):
    return [cutlass.Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n)]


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
def _pf_l2(gaddr, *, loc=None, ip=None):
    """prefetch.global.L2 of the 128-byte line at gaddr (a hint: no ordering, no fault)."""
    llvm.inline_asm(None, [_ir(gaddr, cutlass.Int64, loc, ip)], "prefetch.global.L2 [$0];", "l",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _e4m3x4_bf16(word, *, loc=None, ip=None):
    """Four e4m3 bytes (one b32, byte 0 the lowest) -> two bf16x2 words: bytes 0, 1 and bytes
    2, 3, each with the lower byte in the low half. Exact: e4m3 -> f16 (`cvt.rn.f16x2.e4m3x2`,
    the widen `qsa_paged_sparse_gqa_fp8_verify` uses), f16 -> f32, f32 -> bf16 (four
    significant bits, exponents -9 .. 8: nothing to round); a NaN code stays a NaN."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_ir(word, cutlass.Int32, loc, ip)],
        "{ .reg .b16 p0, p1, a0, a1, a2, a3; .reg .b32 t0, t1; .reg .f32 f0, f1, f2, f3; "
        "mov.b32 {p0, p1}, $2; "
        "cvt.rn.f16x2.e4m3x2 t0, p0; cvt.rn.f16x2.e4m3x2 t1, p1; "
        "mov.b32 {a0, a1}, t0; mov.b32 {a2, a3}, t1; "
        "cvt.f32.f16 f0, a0; cvt.f32.f16 f1, a1; cvt.f32.f16 f2, a2; cvt.f32.f16 f3, a3; "
        "cvt.rn.bf16x2.f32 $0, f1, f0; cvt.rn.bf16x2.f32 $1, f3, f2; }",
        "=r,=r,r",
        loc,
        ip,
    )
    return _unpack_i32(res, 2, loc, ip)


@dsl_user_op
def _lds1(saddr, *, loc=None, ip=None):
    res = _asm(
        T.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ld.shared.b32 $0, [$1];",
        "=r,r",
        loc,
        ip,
        side=True,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _prmt(a, b, sel: int, *, loc=None, ip=None):
    res = _asm(
        T.i32(),
        [_ir(a, cutlass.Int32, loc, ip), _ir(b, cutlass.Int32, loc, ip)],
        f"prmt.b32 $0, $1, $2, {int(sel)};",
        "=r,r,r",
        loc,
        ip,
    )
    return cutlass.Int32(res)


@dsl_user_op
def _mma16816(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    """mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (what cute.gemm emits for
    MmaF16BF16Op(bf16, f32, (16, 8, 16)))."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_ir(x, cutlass.Int32, loc, ip) for x in (a0, a1, a2, a3, b0, b1)]
        + [_ir(x, cutlass.Float32, loc, ip) for x in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, "
        "{$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _lds16x2(saddr_lo, saddr_hi, *, loc=None, ip=None):
    """Two 16-bit shared loads packed into one b32: the low half from `saddr_lo`."""
    res = _asm(
        T.i32(),
        [_ir(saddr_lo, cutlass.Int32, loc, ip), _ir(saddr_hi, cutlass.Int32, loc, ip)],
        "{ .reg .b16 x0, x1; ld.shared.b16 x0, [$1]; ld.shared.b16 x1, [$2]; mov.b32 $0, {x0, x1}; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )
    return cutlass.Int32(res)



def _r128(n: int) -> int:
    return -(-n // 128) * 128


def smem_bytes(tps: int) -> int:
    """Shared memory of a split-K CTA walking `tps` tiles."""
    ld = HEAD_DIM + PAD
    b = _r128(M * ld * 2)  # the K scratch: masked scores, then the output staging
    b += _r128(M * ld * 2)  # q
    b += _r128(M * (CAP + PAD) * 2)  # P
    b += _r128(M * 4 * 4)  # per head: running max, running sum, this tile's rescale
    b += _r128(tps * CAP * 4)  # token table
    return b + 2 * _r128(SLOT) + 256  # two raw slots


class _SplitKKernel:
    def __init__(
        self,
        *,
        group,
        width,
        splits,
        tps,
        scale,
        ib,
        ratio,
        map_width,
        num_slots,
        k_strides,
        v_strides,
        pdl,
        tail=0,
        tok_in=False,
        q_post=False,
        map_pf=False,
    ):
        assert group <= MAX_GROUP and CAP == 2 * 32 and CAP % WARPS == 0
        assert (CAP // WARPS) % 2 == 0
        assert 1 <= tps <= MAX_TPS and splits * tps * CAP >= width
        assert (splits - 1) * tps * CAP < width, "every split owns a tile"
        assert MIN_SPLITS <= splits <= MAX_SPLITS, (
            f"{MIN_SPLITS} .. {MAX_SPLITS} splits (the merge writes its whole chunk only from "
            "four warps up)"
        )
        self.group, self.width, self.splits, self.tps = group, width, splits, tps
        self.ib, self.ratio, self.map_width, self.num_slots = ib, ratio, map_width, num_slots
        self.n_tiles = -(-width // CAP)
        self.scale = scale * LOG2E
        self.k_strides, self.v_strides = k_strides, v_strides
        self.ld = HEAD_DIM + PAD
        self.pdl = pdl
        # tail > 0: MTP draft decode lookup (mIdx = a DeferredMtpSparseIndices' [requests, width] token selection).
        self.tail = tail
        # tok_in: mIdx holds the expanded token selection [rows, ib * ratio + ratio - 1] (column ratio * b = block b's
        # first token or -1), read in place of the block ids block_indices_of would derive (QSA5 DEXT).
        self.tok_in = tok_in
        # q_post: q comes from the grid ahead (QSA5 DDXF: the rope launch that also stores the new K/V), so it is
        # read after the wait.
        self.q_post = q_post
        # map_pf (QSA5 MAPPF): before the PDL wait, the split's share of the row's req_to_token entries [0, length)
        # is prefetched to L2 (row ids and lengths are batch metadata, not the grid ahead's output; a stale value
        # only wastes the hint), so the token -> slot lookups after the wait hit L2.
        self.map_pf = map_pf
        assert self.smem_bytes() <= _SMEM_TWO_PER_SM, "two CTAs an SM"

    def smem_bytes(self) -> int:
        return smem_bytes(self.tps)

    @cute.jit
    def __call__(self, mQ, pK, pV, mMap, mIdx, mReq, mLen, mQpos, mLoc, mLreq, mCap, mLqpos, pPart, mLse,
                 stream: cuda_drv.CUstream):
        rows = cute.size(mLoc, mode=[0])
        kv_heads = cute.size(mQ, mode=[1]) // self.group
        g2s = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128)
        st = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
        )
        self.kernel(mQ, pK, pV, mMap, mIdx, mReq, mLen, mQpos, mLoc, mLreq, mCap, mLqpos, pPart, mLse, g2s,
                    st).launch(
            grid=[rows * kv_heads * self.splits, 1, 1],
            block=[THREADS, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            # Two CTAs an SM: at most 128 registers a thread.
            min_blocks_per_mp=2,
        )

    @cute.jit
    def _resolve_blocks(self, mMap, mIdx, mReq, mLen, mQpos, mLoc, sTok, tidx, row, t0):
        """The split's token table from the row's block indices (verify, draft extend)."""
        ib: cutlass.Constexpr = self.ib
        ratio: cutlass.Constexpr = self.ratio
        tps: cutlass.Constexpr = self.tps
        req = mReq[row]
        safe_req = cutlass.min(cutlass.max(req, 0), cute.size(mMap, mode=[0]) - 1)
        length = mLen[row]
        qpos = mQpos[row]
        active = mLoc[row] != 0
        n_blk = cutlass.min(length // ratio, ib) * ratio
        tail_start = (qpos + 1) // ratio * ratio
        tail_cnt = cutlass.max(cutlass.min(qpos + 1, length) - tail_start, 0)
        count = n_blk + tail_cnt
        for ti in cutlass.range_constexpr(-(-(tps * CAP) // THREADS)):
            cl = tidx + ti * THREADS
            col = t0 * CAP + cl
            if const_expr(self.tok_in):
                # block_indices_of's floor(t / ratio): t >= 0 divides exactly as truncation; any t < 0 only has to
                # stay negative (the entry then takes the tail branch).
                tb = mIdx[row, ratio * cutlass.min(col // ratio, ib - 1)]
                blk = cutlass.Int32(cutlass.select_(tb >= 0, tb // ratio, cutlass.Int32(-1)))
            else:
                blk = mIdx[row, cutlass.min(col // ratio, ib - 1)]
            toff = col - n_blk
            tail = tail_start + toff
            pos = cutlass.Int32(cutlass.select_(
                (col < n_blk) & (blk >= 0),
                blk * ratio + col % ratio,
                cutlass.Int32(cutlass.select_(
                    (col >= n_blk) & (toff < ratio - 1) & (tail < qpos + 1), tail, cutlass.Int32(-1)
                )),
            ))
            ok = active & (pos >= 0) & (pos < length) & (pos < self.map_width) & (col < count)
            slot = mMap[safe_req, cutlass.min(cutlass.max(pos, 0), self.map_width - 1)]
            ok = ok & (slot >= 0) & (slot < self.num_slots)
            ent = cutlass.Int32(cutlass.select_(
                ok, slot, cutlass.Int32(cutlass.select_(col < count, cutlass.Int32(-2), cutlass.Int32(-1)))
            ))
            if cl < tps * CAP:
                sTok[cl] = ent

    @cute.jit
    def _prefetch_map(self, mMap, mReq, mLen, tidx, row, split):
        splits: cutlass.Constexpr = self.splits
        per: cutlass.Constexpr = -(-(-(-self.map_width // 32)) // splits)  # 128-byte lines a split
        req = cutlass.min(cutlass.max(cutlass.Int32(mReq[row]), 0), cute.size(mMap, mode=[0]) - 1)
        length = cutlass.min(cutlass.Int32(mLen[row]), self.map_width)
        for pi in cutlass.range_constexpr(-(-per // THREADS)):
            li = tidx + pi * THREADS
            pos = (split * per + li) * 32
            if (li < per) & (pos < length):
                _pf_l2((mMap.iterator + cute.crd2idx((req, pos), mMap.layout)).toint())

    @cute.jit
    def _lookup_pos(self, mIdx, lreq, base, lq, c):
        """fused_kv's _mtp_lookup_positions: the borrowed selection, then the tail drafted since its capture."""
        head_w: cutlass.Constexpr = self.width - self.tail
        borrowed = mIdx[lreq, cutlass.min(c, head_w - 1)]
        t = base + c - head_w
        drafted = cutlass.Int32(cutlass.select_((c < self.width) & (t <= lq), t, cutlass.Int32(-1)))
        return cutlass.Int32(cutlass.select_(c < head_w, borrowed, drafted))

    @cute.jit
    def _resolve_lookup(self, mMap, mIdx, mReq, mLen, mLoc, mLreq, mCap, mLqpos, sTok, sStat, tidx, warp_i,
                        lane, row, t0):
        """The split's token table for an MTP draft decode row, with the stock packer's semantics
        (_qsa_fused_kv_prepare LOOKUP + trtllm decode): count = the row's valid entries over the whole
        selection; entry c < count is attended (as K = V = 0 if it does not resolve), c >= count is masked."""
        tps: cutlass.Constexpr = self.tps
        width: cutlass.Constexpr = self.width
        req = cutlass.Int32(mReq[row])
        safe_req = cutlass.min(cutlass.max(req, 0), cute.size(mMap, mode=[0]) - 1)
        length = mLen[row]
        active = mLoc[row] != 0
        lreq = cutlass.min(cutlass.max(cutlass.Int32(mLreq[row]), 0), cute.size(mIdx, mode=[0]) - 1)
        base = cutlass.Int32(mCap[lreq])
        lq = cutlass.Int32(mLqpos[row])
        cnt = cutlass.Float32(0.0)
        for ci in cutlass.range_constexpr(-(-width // THREADS)):
            c = tidx + ci * THREADS
            p = self._lookup_pos(mIdx, lreq, base, lq, c)
            cnt = cnt + cutlass.Float32(cutlass.select_(
                (c < width) & (p >= 0) & (p < length), cutlass.Float32(1.0), cutlass.Float32(0.0)))
        cnt = cute.arch.warp_reduction_sum(cnt)
        if lane == 0:
            sStat[warp_i, 3] = cnt  # column 3 is free until the end (the softmax uses 0..2)
        cute.arch.sync_threads()
        tot = cutlass.Float32(0.0)
        for wi in cutlass.range_constexpr(WARPS):
            tot = tot + sStat[wi, 3]
        count = cutlass.Int32(tot)
        for ti in cutlass.range_constexpr(-(-(tps * CAP) // THREADS)):
            cl = tidx + ti * THREADS
            col = t0 * CAP + cl
            pos = self._lookup_pos(mIdx, lreq, base, lq, col)
            ok = active & (pos >= 0) & (pos < length) & (pos < self.map_width) & (col < count)
            slot = mMap[safe_req, cutlass.min(cutlass.max(pos, 0), self.map_width - 1)]
            ok = ok & (slot >= 0) & (slot < self.num_slots)
            ent = cutlass.Int32(cutlass.select_(
                ok, slot, cutlass.Int32(cutlass.select_(col < count, cutlass.Int32(-2), cutlass.Int32(-1)))
            ))
            if cl < tps * CAP:
                sTok[cl] = ent

    @cute.jit
    def _issue(self, j, warp_i, lane, kvh, sTok, raw, k_base, v_base):
        """cp.async of tile `j`'s raw K and V rows into raw slot `j & 1`, one commit group: warp
        w the tokens 8w .. 8w + 7, a lane one 16-byte chunk (`lane % 16`) of four of them; a
        token that does not resolve gets zeros (source size 0, read from a mapped address)."""
        ks0, ks1 = self.k_strides
        vs0, vs1 = self.v_strides
        tpw: cutlass.Constexpr = CAP // WARPS
        ch = lane % 16
        for i in cutlass.range_constexpr(tpw // 2):
            t = warp_i * tpw + 2 * i + lane // 16
            ent = sTok[j * CAP + t]
            n = cutlass.Int32(cutlass.select_(ent >= 0, cutlass.Int32(16), cutlass.Int32(0)))
            e = cutlass.Int64(cutlass.max(ent, 0))
            ko = e * ks0 + cutlass.Int64(kvh * ks1 + 16 * ch)
            vo = e * vs0 + cutlass.Int64(kvh * vs1 + 16 * ch)
            slot = raw + (j & 1) * SLOT
            _cp16z(slot + t * RAW_PITCH + 16 * ch, k_base + ko, n)
            _cp16z(slot + CAP * RAW_PITCH + t * RAW_PITCH + 16 * ch, v_base + vo, n)
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def kernel(
        self,
        mQ,
        pK,
        pV,
        mMap,
        mIdx,
        mReq,
        mLen,
        mQpos,
        mLoc,
        mLreq,
        mCap,
        mLqpos,
        pPart,
        mLse,
        g2s: cute.CopyAtom,
        st: cute.CopyAtom,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_i = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        group: cutlass.Constexpr = self.group
        splits: cutlass.Constexpr = self.splits
        tps: cutlass.Constexpr = self.tps
        n_tiles: cutlass.Constexpr = self.n_tiles
        width: cutlass.Constexpr = self.width
        ib: cutlass.Constexpr = self.ib
        ratio: cutlass.Constexpr = self.ratio
        ld: cutlass.Constexpr = self.ld
        dim: cutlass.Constexpr = HEAD_DIM
        tpw: cutlass.Constexpr = CAP // WARPS
        heads = cute.size(mQ, mode=[1])
        kv_heads = heads // group
        rows = cute.size(mLoc, mode=[0])
        row = bidx // (kv_heads * splits)
        kvh = (bidx // splits) % kv_heads
        split = bidx % splits
        t0 = split * tps
        n_t = cutlass.min(tps, n_tiles - t0)

        smem = cutlass.utils.SmemAllocator()
        sK = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((M, dim), stride=(ld, 1)), byte_alignment=128
        )
        sQ = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((M, dim), stride=(ld, 1)), byte_alignment=128
        )
        sP = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((M, CAP), stride=(CAP + PAD, 1)), byte_alignment=128
        )
        sStat = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((M, 4), stride=(4, 1)), byte_alignment=128
        )
        sTok = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((tps * CAP,), stride=(1,)), byte_alignment=128
        )
        sRaw = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((2 * SLOT,), stride=(1,)), byte_alignment=128
        )
        # The masked scores ([M, CAP] fp32, 4352 bytes) live in the K scratch: the scores of a
        # tile are written after its MMAs (barrier [A]) and read by the softmax before the next
        # tile's scores.
        sS = cute.make_tensor(
            cute.recast_ptr(sK.iterator, dtype=cutlass.Float32),
            cute.make_layout((M, CAP), stride=(CAP + 4, 1)),
        )
        raw = cutlass.Int32(sRaw.iterator.toint())
        sp_addr = cutlass.Int32(sP.iterator.toint())
        sq_addr = cutlass.Int32(sQ.iterator.toint())

        if const_expr(self.map_pf):
            self._prefetch_map(mMap, mReq, mLen, tidx, row, split)
        if const_expr(self.pdl and self.q_post):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        # 1. Before the wait: the KV head's query heads (complete before the grid ahead of
        # this one released it) into shared memory, then the release.
        cpr: cutlass.Constexpr = dim // 8  # 16-byte pieces a row: one a lane
        q_vec = cute.logical_divide(mQ, (None, None, 8))
        sq_vec = cute.logical_divide(sQ, (None, 8))
        for qi in cutlass.range_constexpr(-(-(group * cpr) // THREADS)):
            qc = tidx + qi * THREADS
            qcc = cutlass.min(qc, group * cpr - 1)
            qh = qcc // cpr
            chq = qcc % cpr
            if qc < group * cpr:
                cute.copy(g2s, q_vec[row, kvh * group + qh, (None, chq)], sq_vec[qh, (None, chq)])
        cute.arch.cp_async_commit_group()
        for zi in cutlass.range_constexpr((M - group) * dim // THREADS):
            ze = tidx + zi * THREADS
            sQ[group + ze // dim, ze % dim] = cutlass.BFloat16(0.0)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if const_expr(self.pdl and not self.q_post):
            # The merge waits before reading the partials and reads nothing before its wait
            # that the grid ahead of this one writes.
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        # 2. The split's tokens, resolved once from the row's block indices (block -> `ratio`
        # positions, then the uncompressed tail up to the row's query position) through
        # req_to_token: a pool slot; -2 for an entry inside the row's count that does not resolve
        # (attended as K = V = 0, score 0, as the packed path attends it); -1 past the count.
        if const_expr(self.tail > 0):
            self._resolve_lookup(mMap, mIdx, mReq, mLen, mLoc, mLreq, mCap, mLqpos, sTok, sStat, tidx, warp_i,
                                 lane, row, t0)
        else:
            self._resolve_blocks(mMap, mIdx, mReq, mLen, mQpos, mLoc, sTok, tidx, row, t0)
        cute.arch.sync_threads()

        k_base = pK.toint()
        v_base = pV.toint()
        self._issue(0, warp_i, lane, kvh, sTok, raw, k_base, v_base)

        # The P V accumulator as four m16n8 C fragments (n-tile jn at [4 jn .. 4 jn + 3]): rows
        # h0 and h0 + 8 (the second always zero), the warp's 32 head dims.
        accd = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), cutlass.Float32)
        accd.fill(0.0)
        tq = lane % 4
        h0 = lane // 4  # an m16n8 C fragment's rows: h0 and h0 + 8
        neg_inf = cutlass.Float32(-math.inf)
        # A warp's head (warp_i): running max [0], running sum [1].
        run = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), cutlass.Float32)
        run[0] = neg_inf
        run[1] = cutlass.Float32(0.0)
        # q's A fragments for the whole split (rows 0..7; rows 8..15 are the zero registers):
        # k-block kb at [2 kb] (dims 16 kb + 2 tq, + 1) and [2 kb + 1] (+ 8), the m16n8k16 A
        # registers a0 and a2.
        qa = cute.make_rmem_tensor(
            cute.make_layout((2 * (HEAD_DIM // 16),), stride=(1,)), cutlass.Int32
        )
        sc = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        qb = sq_addr + (h0 * ld + 2 * tq) * 2
        for kb in cutlass.range_constexpr(HEAD_DIM // 16):
            qa[2 * kb] = _lds1(qb + 32 * kb)
            qa[2 * kb + 1] = _lds1(qb + 32 * kb + 16)
        zero = cutlass.Int32(0)

        for j in cutlass.range(n_t):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()  # [A] tile j's raw rows landed; tile j - 1's P V is done
            if j + 1 < n_t:
                self._issue(j + 1, warp_i, lane, kvh, sTok, raw, k_base, v_base)

            # 3. Scores: warp w's tokens 8 w .. 8 w + 7 (lane (h0, tq) holds B[k][n = h0] for
            # k = 2 tq, 2 tq + 1 (b0) and 2 tq + 8, + 9 (b1) of every k-block, read from the raw
            # row of token 8 w + h0 and widened), into the MMA in k order; masked into the scratch.
            sc.fill(0.0)
            kr = raw + (j & 1) * SLOT + (warp_i * tpw + h0) * RAW_PITCH + 2 * tq
            for kb in cutlass.range_constexpr(HEAD_DIM // 16):
                kw = _lds16x2(kr + 16 * kb, kr + 16 * kb + 8)
                bb = _e4m3x4_bf16(kw)
                d4 = _mma16816(
                    qa[2 * kb], zero, qa[2 * kb + 1], zero, bb[0], bb[1], sc[0], sc[1], sc[2], sc[3]
                )
                sc[0] = d4[0]
                sc[1] = d4[1]
                sc[2] = d4[2]
                sc[3] = d4[3]
            for cc in cutlass.range_constexpr(2):
                stk = warp_i * tpw + 2 * tq + cc
                tent = sTok[j * CAP + stk]
                sS[h0, stk] = cutlass.Float32(
                    cutlass.select_(tent != -1, sc[cc] * self.scale, neg_inf)
                )
            cute.arch.sync_threads()  # [C]
            # 4. The softmax: warp w the head w, a lane two tokens; padding heads get P = 0. With
            # one tile a split the running state starts at (-inf, 0), so the maximum, P and the
            # sum are the bf16 entry's.
            wh = warp_i
            sa = sS[wh, lane]
            sb = sS[wh, lane + 32]
            tmx = cute.arch.warp_reduction_max(cute.arch.fmax(sa, sb))
            nm = cute.arch.fmax(run[0], tmx)
            safe_mx = cutlass.Float32(cutlass.select_(nm == neg_inf, cutlass.Float32(0.0), nm))
            keep = wh < group
            pa = cutlass.Float32(
                cutlass.select_(keep, cute.math.exp2(sa - safe_mx), cutlass.Float32(0.0))
            )
            pb = cutlass.Float32(
                cutlass.select_(keep, cute.math.exp2(sb - safe_mx), cutlass.Float32(0.0))
            )
            tden = cute.arch.warp_reduction_sum(pa + pb)
            if const_expr(tps > 1):
                # exp2(-inf - x) = 0 on the first tile: the empty state drops out.
                corr = cute.math.exp2(run[0] - safe_mx)
                tden = run[1] * corr + tden
                if lane == 0:
                    sStat[wh, 2] = corr
            sP[wh, lane] = pa.to(cutlass.BFloat16)
            sP[wh, lane + 32] = pb.to(cutlass.BFloat16)
            if lane == 0:
                sStat[wh, 0] = nm
                sStat[wh, 1] = tden
            run[0] = nm
            run[1] = tden
            cute.arch.sync_threads()  # [D]

            # 5. P V: a warp 32 of the head dims (four 8-wide n-tiles), onto the rescaled sum;
            # V's B fragments from the raw V rows (rows 2 tq, + 1, + 8, + 9 of each k-block,
            # byte-permuted to one head dim each, widened).
            if const_expr(tps > 1):
                cr0 = sStat[h0, 2]
                for c4 in cutlass.range_constexpr(4):
                    accd[4 * c4] = accd[4 * c4] * cr0
                    accd[4 * c4 + 1] = accd[4 * c4 + 1] * cr0
            pbase = sp_addr + (h0 * (CAP + PAD) + 2 * tq) * 2
            vb = (
                raw + (j & 1) * SLOT + CAP * RAW_PITCH + (2 * tq) * RAW_PITCH + 32 * warp_i + 4 * h0
            )
            for kb in cutlass.range_constexpr(CAP // 16):
                p_lo = _lds1(pbase + 32 * kb)
                p_hi = _lds1(pbase + 32 * kb + 16)
                w0 = _lds1(vb + (16 * kb) * RAW_PITCH)
                w1 = _lds1(vb + (16 * kb + 1) * RAW_PITCH)
                w2 = _lds1(vb + (16 * kb + 8) * RAW_PITCH)
                w3 = _lds1(vb + (16 * kb + 9) * RAW_PITCH)
                for jn in cutlass.range_constexpr(4):
                    y01 = _prmt(w0, w1, jn | ((jn + 4) << 4))
                    y23 = _prmt(w2, w3, jn | ((jn + 4) << 4))
                    bb = _e4m3x4_bf16(_prmt(y01, y23, 0x5410))
                    d4 = _mma16816(
                        p_lo, zero, p_hi, zero, bb[0], bb[1],
                        accd[4 * jn], accd[4 * jn + 1], accd[4 * jn + 2], accd[4 * jn + 3],
                    )  # fmt: skip
                    accd[4 * jn] = d4[0]
                    accd[4 * jn + 1] = d4[1]
                    accd[4 * jn + 2] = d4[2]
                    accd[4 * jn + 3] = d4[3]

        # 6. Each head's partial times its reciprocal sum, staged over the K scratch (the scores
        # on it are dead since the last tile's softmax barrier) as [group, dim] fp32, then stored
        # in 16-byte pieces: the CTA's heads are contiguous in the partial tensor.
        sOut = cute.make_tensor(
            cute.recast_ptr(sK.iterator, dtype=cutlass.Float32),
            cute.make_layout((group, dim), stride=(dim, 1)),
        )
        d0 = sStat[h0, 1]
        r0 = cutlass.Float32(0.0)
        if d0 > 0.0:
            r0 = 1.0 / d0
        if h0 < group:
            for jn in cutlass.range_constexpr(4):
                for cc in cutlass.range_constexpr(2):
                    sOut[h0, 32 * warp_i + 4 * (2 * tq + cc) + jn] = accd[4 * jn + cc] * r0
        cute.arch.sync_threads()
        base = ((cutlass.Int64(split) * rows + row) * heads + kvh * group) * dim
        out_ptr = pPart.toint() + base * 4
        so_vec = cute.make_tensor(
            sOut.iterator, cute.make_layout((group * dim // 4, 4), stride=(4, 1))
        )
        reg = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        for oi in cutlass.range_constexpr(-(-(group * dim // 4) // THREADS)):
            oc = tidx + oi * THREADS
            if oc < group * dim // 4:
                cute.autovec_copy(so_vec[oc, None], reg)
                dst = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Float32,
                        out_ptr + cutlass.Int64(oc * 16),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((4,), stride=(1,)),
                )
                cute.copy(st, reg, dst)
        if tidx < group:
            fmx = sStat[tidx, 0]
            fden = sStat[tidx, 1]
            lse = neg_inf
            if fden > 0.0:
                lse = fmx + cute.math.log2(fden)
            mLse[split, row, kvh * group + tidx] = lse



class _MergeKernel:
    def __init__(self, *, heads, dim, splits, gated, pdl):
        assert dim % CHUNK == 0 and 1 < splits <= MAX_SPLITS
        self.heads, self.dim, self.splits, self.gated, self.pdl = heads, dim, splits, gated, pdl
        self.chunks = dim // CHUNK
        self.warps = min(8, splits)
        self.spw = -(-splits // self.warps)  # splits a warp, rounded up

    @cute.jit
    def __call__(self, mPart, mLse, mGate, mOut, stream: cuda_drv.CUstream):
        rows = cute.size(mOut, mode=[0])
        ld = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), cutlass.Float32, num_bits_per_copy=128)
        self.kernel(mPart, mLse, mGate, mOut, ld).launch(
            grid=[rows * self.heads * self.chunks, 1, 1],
            block=[self.warps * 32, 1, 1],
            smem=self.warps * CHUNK * 4 + 64,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, mPart, mLse, mGate, mOut, ld: cute.CopyAtom):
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
        # The gate, before the wait: see the module notes.
        g = cutlass.Float32(0.0)
        if const_expr(self.gated):
            if tidx < CHUNK:
                g = mGate[row, head * self.dim + c0 + tidx].to(cutlass.Float32)
        if const_expr(self.pdl):
            # The output projection after this reads only its weight before its own wait.
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        # 1. The split weights, in every warp: exp2(lse - max), and their sum.
        neg_inf = cutlass.Float32(-math.inf)
        l0 = neg_inf
        l1 = neg_inf
        if lane < self.splits:
            l0 = mLse[lane, row, head]
        if lane + 32 < self.splits:
            l1 = mLse[lane + 32, row, head]
        # 2. Warp w's splits w * spw .. w * spw + spw - 1, four adjacent elements a lane:
        # one 16-byte load a split, all in flight. A slot past the split count reads the
        # last split again and weighs it 0.
        part_vec = cute.logical_divide(mPart, (None, None, None, 4))
        p = cute.make_rmem_tensor(cute.make_layout((spw, 4), stride=(4, 1)), cutlass.Float32)
        for j in cutlass.range_constexpr(spw):
            sidx = cutlass.min(warp_i * spw + j, self.splits - 1)
            cute.copy(ld, part_vec[sidx, row, head, (None, (c0 + 4 * lane) // 4)], p[j, None])
        mx = cute.arch.warp_reduction_max(cute.arch.fmax(l0, l1))
        w0 = cutlass.Float32(0.0)
        w1 = cutlass.Float32(0.0)
        if mx > neg_inf:
            w0 = cute.math.exp2(l0 - mx)
            w1 = cute.math.exp2(l1 - mx)
        den = cute.arch.warp_reduction_sum(w0 + w1)
        acc = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), cutlass.Float32)
        acc.fill(0.0)
        for j in cutlass.range_constexpr(spw):
            sidx = warp_i * spw + j
            wa = cute.arch.shuffle_sync(w0, sidx % 32)
            wb = cute.arch.shuffle_sync(w1, sidx % 32)
            w = cutlass.Float32(cutlass.select_(sidx < 32, wa, wb))
            w = cutlass.Float32(cutlass.select_(sidx < self.splits, w, cutlass.Float32(0.0)))
            for e in cutlass.range_constexpr(4):
                acc[e] = w * p[j, e] + acc[e]
        for e in cutlass.range_constexpr(4):
            red[warp_i, 4 * lane + e] = acc[e]
        cute.arch.sync_threads()

        # 3. The warps' shares summed in warp order; the output gate on the rounded
        # attention value, as the composition applies it.
        if tidx < CHUNK:
            tot = cutlass.Float32(0.0)
            for w_ in cutlass.range_constexpr(self.warps):
                tot = tot + red[w_, tidx]
            merged = cutlass.Float32(0.0)
            if den > 0.0:
                merged = tot / den
            if const_expr(self.gated):
                att = merged.to(cutlass.BFloat16).to(cutlass.Float32)
                merged = att * (1.0 / (1.0 + cute.math.exp(-g)))
            mOut[row, head, c0 + tidx] = merged.to(mOut.element_type)



def _dl(t: torch.Tensor, align: int = 4):
    return from_dlpack(t, assumed_align=align)


def _ptr(t: torch.Tensor, dtype):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def plan(rows: int, kv_heads: int, width: int) -> tuple[int, int]:
    """`(splits, tiles a split)` of a launch: about `WAVE_CTAS` CTAs, at least `MIN_SPLITS`
    splits (the imported merge needs four warps to write its whole chunk), at most one a tile
    and at most `MAX_TPS` tiles a split. Needs at least `MIN_SPLITS` tiles (`supports`)."""
    n_tiles = -(-width // CAP)
    assert n_tiles >= MIN_SPLITS, (
        f"at least {MIN_SPLITS} tiles ({MIN_SPLITS * CAP - CAP + 1} tokens)"
    )
    want = WAVE_CTAS // max(1, rows * kv_heads)
    want = max(MIN_SPLITS, -(-n_tiles // MAX_TPS), min(n_tiles, MAX_SPLITS, want))
    tps = -(-n_tiles // want)
    # Rounding the tiles a split up can leave fewer splits than wanted (9 tiles at 4 wanted:
    # 3 tiles a split, 3 splits): shorten the splits until the floor holds.
    while tps > 1 and -(-n_tiles // tps) < MIN_SPLITS:
        tps -= 1
    n_splits = -(-n_tiles // tps)
    assert MIN_SPLITS <= n_splits <= MAX_SPLITS and tps <= MAX_TPS, (n_tiles, n_splits, tps)
    return n_splits, tps



@functools.lru_cache(maxsize=None)
def _compiled_splitk(rows, q_shape, q_stride, group, width, n_splits, tps, scale, ib, ratio,
                     map_shape, num_slots, k_strides, v_strides, pdl, lookup=None, tok_in=False, q_post=False,
                     map_pf=False):
    """lookup: None (block indices), or (tail, idx_shape, req_dtype, lreq_dtype, cap_len, lq_dtype) for an MTP
    draft decode lookup."""
    if map_pf:  # one line per compiled key
        import logging

        logging.getLogger(__name__).info("QSA split-K req_to_token prefetch (map_pf) in use: rows=%d splits=%d lookup=%s",
                                         rows, n_splits, lookup is not None)
    kern = _SplitKKernel(group=group, width=width, splits=n_splits, tps=tps, scale=scale, ib=ib,
                         ratio=ratio, map_width=map_shape[1], num_slots=num_slots,
                         k_strides=k_strides, v_strides=v_strides, pdl=pdl,
                         tail=0 if lookup is None else lookup[0], tok_in=tok_in, q_post=q_post, map_pf=map_pf)
    dev = "cuda"
    heads = q_shape[1]
    q = torch.empty_strided(q_shape, q_stride, dtype=torch.bfloat16, device=dev)
    kv = torch.empty(64, dtype=torch.uint8, device=dev)
    mp = torch.empty(map_shape, dtype=torch.int32, device=dev)
    i32 = torch.empty(rows, dtype=torch.int32, device=dev)
    loc = torch.empty(rows, dtype=torch.int64, device=dev)
    part = torch.empty(64, dtype=torch.float32, device=dev)
    lse = torch.empty(n_splits, rows, heads, dtype=torch.float32, device=dev)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    if lookup is None:
        idx = torch.empty(rows, ib * ratio + ratio - 1 if tok_in else ib, dtype=torch.int32, device=dev)
        req = lreq = cap = lq = i32
    else:
        _, idx_shape, req_dtype, lreq_dtype, cap_len, lq_dtype = lookup
        idx = torch.empty(idx_shape, dtype=torch.int32, device=dev)
        req = torch.empty(rows, dtype=req_dtype, device=dev)
        lreq = torch.empty(rows, dtype=lreq_dtype, device=dev)
        cap = torch.empty(cap_len, dtype=torch.int32, device=dev)
        lq = torch.empty(rows, dtype=lq_dtype, device=dev)
    return cute_ext.compile(kern, _dl(q, 16), _ptr(kv, cutlass.Uint8), _ptr(kv, cutlass.Uint8), _dl(mp),
                            _dl(idx), _dl(req), _dl(i32), _dl(i32), _dl(loc, 8), _dl(lreq), _dl(cap), _dl(lq),
                            _ptr(part, cutlass.Float32), _dl(lse), stream)


@functools.lru_cache(maxsize=None)
def _compiled_merge(rows, heads, dim, n_splits, gate_stride, dtype, pdl):
    kern = _MergeKernel(heads=heads, dim=dim, splits=n_splits, gated=gate_stride is not None, pdl=pdl)
    dev = "cuda"
    part = torch.empty(n_splits, rows, heads, dim, dtype=torch.float32, device=dev)
    lse = torch.empty(n_splits, rows, heads, dtype=torch.float32, device=dev)
    gate = torch.empty(rows, gate_stride or heads * dim, dtype=dtype, device=dev)[:, : heads * dim]
    out = torch.empty(rows, heads, dim, dtype=dtype, device=dev)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute_ext.compile(kern, _dl(part, 16), _dl(lse), _dl(gate, 2), _dl(out, 2), stream)


def supports(q, k_cache, rows, ratio, ib) -> bool:
    width = ib * ratio + ratio - 1
    n_tiles = -(-width // CAP)
    return (
        0 < rows <= MAX_ROWS
        and q.dtype == torch.bfloat16
        and q.shape[-1] == HEAD_DIM
        and k_cache.dtype == torch.float8_e4m3fn
        and k_cache.dim() == 3
        and k_cache.shape[2] == HEAD_DIM
        and k_cache.is_contiguous()
        and (q.shape[1] if q.dim() == 3 else q.shape[1] // HEAD_DIM) // k_cache.shape[1] <= MAX_GROUP
        and MIN_SPLITS <= n_tiles <= MAX_SPLITS * MAX_TPS
        and k_cache.shape[0] < 2**31
    )


def sparse_decode_e4m3(q, k_cache, v_cache, req_to_token, row_requests, block_indices,
                       sequence_lens, query_positions, loc, scale, ratio=4, gate=None, pdl=True, token_indices=False,
                       q_post=False, map_pf=False):
    """q [rows, QH, 256] bf16; k/v_cache [slots, H, 256] E4M3 (the new K/V already written);
    req_to_token [reqs, W] int32; row_requests, sequence_lens, query_positions [rows] int32;
    block_indices [rows, IB] int32; loc [rows] int64 (0 = padding row); gate [rows, QH, 256]
    or None. Returns [rows, QH * 256] in q's dtype. token_indices: block_indices is instead the expanded
    token selection [rows, IB * ratio + ratio - 1] int32 (contiguous), the blocks read in-kernel (bitwise the same).
    q_post: q comes from the grid ahead (it is read after the PDL wait)."""
    rows, ib = block_indices.shape
    tok_in = bool(token_indices)
    if tok_in:
        ib = (ib - ratio + 1) // ratio
        assert block_indices.shape[1] == ib * ratio + ratio - 1 and block_indices.is_contiguous()
    q3 = q.view(rows, -1, HEAD_DIM)
    heads = q3.shape[1]
    kv_heads = k_cache.shape[1]
    width = ib * ratio + ratio - 1
    n_splits, tps = plan(rows, kv_heads, width)
    dev = q.device
    out = torch.empty((rows, heads, HEAD_DIM), dtype=q.dtype, device=dev)
    part = torch.empty((n_splits, rows, heads, HEAD_DIM), dtype=torch.float32, device=dev)
    lse = torch.empty((n_splits, rows, heads), dtype=torch.float32, device=dev)
    fn = _compiled_splitk(rows, tuple(q3.shape), tuple(q3.stride()), heads // kv_heads, width, n_splits,
                          tps, float(scale), ib, ratio, tuple(req_to_token.shape), k_cache.shape[0],
                          tuple(k_cache.stride()[:2]), tuple(v_cache.stride()[:2]), bool(pdl), None, tok_in,
                          bool(q_post), bool(map_pf))
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(_dl(q3, 16), _ptr(k_cache, cutlass.Uint8), _ptr(v_cache, cutlass.Uint8), _dl(req_to_token),
       _dl(block_indices), _dl(row_requests), _dl(sequence_lens), _dl(query_positions), _dl(loc, 8),
       _dl(row_requests), _dl(sequence_lens), _dl(query_positions),
       _ptr(part, cutlass.Float32), _dl(lse), stream)
    gate2d = None if gate is None else gate.reshape(rows, heads * HEAD_DIM)
    mfn = _compiled_merge(rows, heads, HEAD_DIM, n_splits, None if gate2d is None else gate2d.stride(0),
                          q.dtype, bool(pdl))
    mfn(_dl(part, 16), _dl(lse), _dl(out.view(rows, heads * HEAD_DIM) if gate2d is None else gate2d, 2),
        _dl(out, 2), stream)
    return out.view(rows, heads * HEAD_DIM)


def supports_lookup(q, k_cache, look) -> bool:
    """An MTP draft decode lookup (DeferredMtpSparseIndices) this kernel can serve."""
    rows = look.requests.numel()
    width = look.indices.shape[1]
    n_tiles = -(-width // CAP)
    return (
        0 < rows <= MAX_ROWS
        and q.dtype == torch.bfloat16
        and k_cache.dtype == torch.float8_e4m3fn
        and k_cache.dim() == 3
        and k_cache.shape[2] == HEAD_DIM
        and k_cache.is_contiguous()
        and (q.shape[1] if q.dim() == 3 else q.shape[1] // HEAD_DIM) // k_cache.shape[1] <= MAX_GROUP
        and MIN_SPLITS <= n_tiles <= MAX_SPLITS * MAX_TPS
        and k_cache.shape[0] < 2**31
        and look.indices.dtype == torch.int32
        and look.indices.dim() == 2
        and look.indices.stride(1) == 1
        and look.captured_len.dtype == torch.int32
        and look.captured_len.dim() == 1
        and 0 < look.tail_width < width
        and look.positions.numel() == rows
        and not look.requests.is_floating_point()
        and not look.positions.is_floating_point()
    )


def sparse_decode_e4m3_lookup(q, k_cache, v_cache, req_to_token, row_requests, look, sequence_lens, loc, scale,
                              gate=None, pdl=True, q_post=False, map_pf=False):
    """sparse_decode_e4m3 for MTP draft decode rows over a DeferredMtpSparseIndices `look` (the draft extend's
    borrowed selection + the tail drafted since), as _qsa_fused_kv_prepare(LOOKUP) + trtllm decode attend it.
    row_requests / look.requests / look.positions [rows] int32 or int64; sequence_lens [rows] int32."""
    rows = look.requests.numel()
    idx = look.indices
    width = idx.shape[1]
    q3 = q.view(rows, -1, HEAD_DIM)
    heads = q3.shape[1]
    kv_heads = k_cache.shape[1]
    n_splits, tps = plan(rows, kv_heads, width)
    dev = q.device
    out = torch.empty((rows, heads, HEAD_DIM), dtype=q.dtype, device=dev)
    part = torch.empty((n_splits, rows, heads, HEAD_DIM), dtype=torch.float32, device=dev)
    lse = torch.empty((n_splits, rows, heads), dtype=torch.float32, device=dev)
    lookup = (look.tail_width, tuple(idx.shape), row_requests.dtype, look.requests.dtype, look.captured_len.shape[0],
              look.positions.dtype)
    fn = _compiled_splitk(rows, tuple(q3.shape), tuple(q3.stride()), heads // kv_heads, width, n_splits, tps,
                          float(scale), width, 1, tuple(req_to_token.shape), k_cache.shape[0],
                          tuple(k_cache.stride()[:2]), tuple(v_cache.stride()[:2]), bool(pdl), lookup, False,
                          bool(q_post), bool(map_pf))
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(_dl(q3, 16), _ptr(k_cache, cutlass.Uint8), _ptr(v_cache, cutlass.Uint8), _dl(req_to_token),
       _dl(idx), _dl(row_requests), _dl(sequence_lens), _dl(sequence_lens), _dl(loc, 8),
       _dl(look.requests), _dl(look.captured_len), _dl(look.positions),
       _ptr(part, cutlass.Float32), _dl(lse), stream)
    gate2d = None if gate is None else gate.reshape(rows, heads * HEAD_DIM)
    mfn = _compiled_merge(rows, heads, HEAD_DIM, n_splits, None if gate2d is None else gate2d.stride(0),
                          q.dtype, bool(pdl))
    mfn(_dl(part, 16), _dl(lse), _dl(out.view(rows, heads * HEAD_DIM) if gate2d is None else gate2d, 2),
        _dl(out, 2), stream)
    return out.view(rows, heads * HEAD_DIM)
