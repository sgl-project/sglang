# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QSA's decode block top-k and token expansion in one CuTe DSL launch, a cluster of CTAs a row.

Each CTA holds a slice of the row's window in registers; radix passes (12, 11, 8 bits, top down)
narrow to the threshold class, every CTA adding its histogram into every CTA's copy through
distributed shared memory so the cluster narrows in step.

`cowrite`: a CTA's selected blocks take consecutive positions of the row's block list, so the CTA
first writes them into a shared position -> block map and then stores its stretch of
`topk_indices` and of the token selection with all its threads, consecutive threads at
consecutive columns, instead of each key's thread storing its block and its `compress_ratio`
tokens at scattered columns. The same values at the same columns.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op

from sglang.kernels.ops.trtllm_cute.flashinfer_utils import get_env_enable_pdl
from sglang.kernels.ops.gemm.mid_rows.utils import make_ptr
from sglang.kernels.ops.gemm.mid_rows._op import Cell, OpWrapper
from sglang.kernels.ops.gemm.mid_rows.archs import SERVED_ARCHS

#: Consecutive scores a thread loads at once (one 16-byte load): a group.
KPT = 4
#: The radix passes: (first bit, bits). 31 magnitude bits, top down.
_PASSES = ((19, 12), (8, 11), (0, 8))
_HIST = 1 << 12
#: Most rows a launch serves (148 CTAs in clusters of 4); more take the family's one-CTA kernel.
MAX_ROWS = 37
#: Most rows a caller may ask `supports` to serve (`max_rows`): past `MAX_ROWS` a row takes a
#: cluster of two CTAs, one wave up to 74 rows on 148 SMs and several past it. A CTA then holds
#: half the window (below 2^16 keys at `MAX_WIDTH`, the width of its packed counts).
PAIR_MAX_ROWS = 256
#: Rows a row-mapped launch (`pairs`) ranks: its scratch (windows, ranks and the rows by rank)
#: sits in the first pass's histogram before the histogram is zeroed.
MAP_MAX_ROWS = 152
#: Threads that rank one row of the map, each over every `_MAP_PARTS`-th other row.
_MAP_PARTS = 6
#: Narrowest table this entry serves: narrower ones take the family's one-CTA kernel.
MIN_WIDTH = 4096 + KPT
#: Widest table (8192 + 128 pages): keeps a CTA's keys below 2^16, the width of its packed counts.
MAX_WIDTH = (8192 + 128) * 32 // 4
#: CTA size bounds (the scans give each thread at most `_HIST / _MIN_THREADS` bins).
_MAX_THREADS = 1024
_MIN_THREADS = 128


@dsl_user_op
def _red_add_cluster(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.cluster.shared::cluster.add.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_cluster(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared::cluster.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _dsmem(ptr, rank):
    """The cluster-shared address of `ptr`'s location in CTA `rank` of the cluster."""
    return cutlass.Int32(cute.arch.map_dsmem_ptr(ptr, rank).toint())


def cluster_size(rows: int) -> int:
    """CTAs a row: 8 up to 12 rows (16 clusters of 8 overflow GB300's GPCs in one wave), 4 up to
    `MAX_ROWS`, 2 past it (a caller's `max_rows`)."""
    if rows <= 12:
        return 8
    return 4 if rows <= MAX_ROWS else 2


def geometry(width: int, cluster: int) -> tuple[int, int]:
    """`(threads, groups)` of a CTA: its `ceil(width / 4 / cluster)` groups over the fewest groups
    a thread 1024 threads allow (a group slot costs more than a wider CTA)."""
    q4 = -(-(-(-width // KPT)) // cluster)
    groups = max(1, -(-q4 // _MAX_THREADS))
    threads = max(_MIN_THREADS, -(-(-(-q4 // groups)) // 32) * 32)
    assert threads <= _MAX_THREADS, (width, cluster, threads)
    return threads, groups


class _TopkExpandClusterKernel:
    def __init__(
        self,
        *,
        width,
        key_stride,
        block_topk,
        compress,
        token_topk,
        pdl,
        cluster,
        solo=0,
        pairs=0,
        cowrite=False,
        cls=0,
        lim=0,
    ):
        #: L38 class split: 0 = every row; 1 = only rows with n <= lim; 2 = only rows with n > lim (others return at once).
        self.cls, self.lim = int(cls), int(lim)
        self.width, self.key_stride, self.k, self.cr, self.token_topk, self.pdl = (
            width,
            key_stride,
            block_topk,
            compress,
            token_topk,
            pdl,
        )
        self.C = cluster
        self.threads, self.groups = geometry(width, cluster)
        self.warps = self.threads // 32
        self.final = token_topk + compress - 1
        #: Keys one CTA holds in registers: a row of at most this many blocks fits one CTA.
        self.cap = self.threads * self.groups * KPT
        #: Clusters of 2 only (`launch`): a row of at most `solo` blocks is selected by the
        #: cluster's first CTA alone (the other returns at once), and with `pairs` P the rows map
        #: onto P clusters (`_row_map`). Both 0: every row on its own cluster (the base launch).
        self.solo = min(int(solo), self.cap) if cluster == 2 else 0
        self.pairs = int(pairs) if cluster == 2 else 0
        assert 0 <= self.pairs <= MAP_MAX_ROWS, pairs
        #: The coalesced write (step 5): the position -> block map sits in the first pass's local
        #: histogram, free once the passes are done.
        self.cowrite = bool(cowrite)
        assert not self.cowrite or block_topk <= _HIST, block_topk

    def smem_bytes(self) -> int:
        words = _HIST + sum(1 << bits for _, bits in _PASSES) + 32 + 32 + 32 * self.groups + 16
        return words * 4 + 8 * 128

    @cute.jit
    def __call__(
        self,
        keys_t: cute.Tensor,
        end_ptr: cute.Pointer,
        pos_ptr: cute.Pointer,
        len_ptr: cute.Pointer,
        topk_ptr: cute.Pointer,
        sel_ptr: cute.Pointer,
        rows: cutlass.Int32,
        stream,
    ):
        # Keys arrive as a tensor (the TVM-FFI entry takes its stream from one); the layout is
        # rebuilt with the static width and row stride the 16-byte loads need.
        mKeys = cute.make_tensor(
            keys_t.iterator, cute.make_layout((rows, self.width), stride=(self.key_stride, 1))
        )
        per_row = cute.make_layout((rows,), stride=(1,))
        mEnd = cute.make_tensor(end_ptr, per_row)
        mPos = cute.make_tensor(pos_ptr, per_row)
        mLen = cute.make_tensor(len_ptr, per_row)
        mTopk = cute.make_tensor(topk_ptr, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        mSel = cute.make_tensor(
            sel_ptr, cute.make_layout((rows, self.final), stride=(self.final, 1))
        )
        ld_keys = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(), cutlass.Int32, num_bits_per_copy=32 * KPT
        )
        self.kernel(mKeys, mEnd, mPos, mLen, mTopk, mSel, ld_keys).launch(
            grid=[rows * self.C, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[self.C, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def _exclusive_scan(self, own, warp, lane, wsum):
        """`own`'s exclusive prefix over the CTA's threads in thread order (one barrier)."""
        incl = own
        for off in (1, 2, 4, 8, 16):
            up = cute.arch.shuffle_sync_up(incl, offset=off)
            if lane >= off:
                incl = incl + up
        if lane == 31:
            wsum[warp] = incl
        cute.arch.sync_threads()
        above = cutlass.Int32(0)
        if lane < warp:
            above = wsum[lane]
        return cute.arch.warp_reduction_sum(above) + incl - own

    @cute.jit
    def _narrow(
        self, hist, tidx, warp, lane, wsum, state, shift: cutlass.Constexpr, bits: cutlass.Constexpr
    ):
        """The cluster histogram of a pass read from the top bin down: the bin holding the
        `need`-th key of the class becomes the class. Every CTA reads the same counts."""
        nbins: cutlass.Constexpr = 1 << bits
        per: cutlass.Constexpr = -(-nbins // self.threads)
        prefix = state[0]
        mask = state[1]
        need = state[2]
        h = cute.make_rmem_tensor(cute.make_layout((per,), stride=(1,)), cutlass.Int32)
        own = cutlass.Int32(0)
        for j in cutlass.range_constexpr(per):
            b = nbins - 1 - (tidx * per + j)
            hv = cutlass.Int32(0)
            if b >= 0:
                hv = hist[b]
            h[j] = hv
            own = own + hv
        before = self._exclusive_scan(own, warp, lane, wsum)
        if before < need:
            if need <= before + own:
                run = before
                for j in cutlass.range_constexpr(per):
                    if run < need:
                        if need <= run + h[j]:
                            b = nbins - 1 - (tidx * per + j)
                            rem = need - run
                            state[0] = prefix | (b << shift)
                            state[1] = mask | ((nbins - 1) << shift)
                            state[2] = rem
                            state[3] = h[j]
                            state[4] = cutlass.Int32(
                                cutlass.select_((h[j] == rem) | (shift == 0), 1, 0)
                            )
                    run = run + h[j]
        cute.arch.sync_threads()

    @cute.jit
    def _pass(
        self,
        keys,
        tidx,
        warp,
        lane,
        local,
        merged,
        wsum,
        state,
        shift: cutlass.Constexpr,
        bits: cutlass.Constexpr,
        q4,
        alone: cutlass.Constexpr = False,
    ):
        """One radix pass unless narrowing is done: count this CTA's class keys, add the counts
        into every CTA's `merged`, cluster barrier, scan (`alone`: a CTA holding its whole row
        counts straight into `merged`). Slot j holds keys only while `j * threads < q4`."""
        nbins: cutlass.Constexpr = 1 << bits
        if state[4] == 0:
            prefix = state[0]
            mask = state[1]
            if const_expr(alone):
                hist = merged
            else:
                hist = local
            for j in cutlass.range_constexpr(self.groups):
                if j * self.threads < q4:
                    for c in cutlass.range_constexpr(KPT):
                        kv = keys[c, j]
                        if kv >= 0:
                            if (kv & mask) == prefix:
                                cute.arch.atomic_add(
                                    hist.iterator + ((kv >> shift) & (nbins - 1)),
                                    cutlass.Int32(1),
                                    scope="cta",
                                )
            cute.arch.sync_threads()
            if const_expr(not alone):
                for b in cutlass.range_constexpr(-(-nbins // self.threads)):
                    i = tidx + b * self.threads
                    if i < nbins:
                        v = local[i]
                        if v != 0:
                            local[i] = cutlass.Int32(0)
                            for r in cutlass.range_constexpr(self.C):
                                _red_add_cluster(_dsmem(merged.iterator + i, r), v)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
            self._narrow(merged, tidx, warp, lane, wsum, state, shift, bits)

    @cute.jit
    def _write_coalesced(
        self, keys, pre, smap, mTopk, mSel, tidx, row, g_lo, base, skip, run, prefix, mask, seqlen
    ):
        """Step 5 with `cowrite`: this CTA's selected blocks hold positions `base .. base + m - 1`
        (m = its keys above the class plus its class keys past `skip`). Each key's thread puts its
        block at its position in `smap` (the first pass's local histogram, free once the passes are
        done; no peer writes it), then all threads store `topk_indices[row, base .. base + m)` and
        the token selection's `[base * cr, (base + m) * cr)`, consecutive threads at consecutive
        columns: the values and columns of the scattered stores."""
        nt: cutlass.Constexpr = self.threads
        G: cutlass.Constexpr = self.groups
        cr: cutlass.Constexpr = self.cr
        for j in cutlass.range_constexpr(G):
            gl = g_lo + j * nt + tidx
            ab = pre[j] & 0xFFFF
            cb = (pre[j] >> 16) & 0xFFFF
            for c in cutlass.range_constexpr(KPT):
                kv = keys[c, j]
                if kv >= 0:
                    mk = kv & mask
                    sel = cutlass.Int32(0)
                    pos = cutlass.Int32(0)
                    if mk > prefix:
                        sel = cutlass.Int32(1)
                        pos = ab + cutlass.max(cb - skip, cutlass.Int32(0))
                        ab = ab + 1
                    if mk == prefix:
                        if cb >= skip:
                            sel = cutlass.Int32(1)
                            pos = ab + cb - skip
                        cb = cb + 1
                    if sel == 1:
                        smap[pos] = gl * KPT + c
        cute.arch.sync_threads()
        m = (run & 0xFFFF) + ((run >> 16) & 0xFFFF) - skip
        for i in cutlass.range(tidx, m, nt):
            mTopk[row, base + i] = smap[i]
        for i in cutlass.range(tidx, m * cr, nt):
            blk = i // cr
            tok = smap[blk] * cr + (i - blk * cr)
            val = cutlass.Int32(-1)
            if tok < seqlen:
                val = tok
            mSel[row, base * cr + i] = val

    @cute.kernel
    def kernel(self, mKeys, mEnd, mPos, mLen, mTopk, mSel, ld_keys: cute.CopyAtom):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        rank = cute.arch.block_idx_in_cluster()
        C: cutlass.Constexpr = self.C
        G: cutlass.Constexpr = self.groups
        smem = cutlass.utils.SmemAllocator()
        local = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((_HIST,), stride=(1,)), byte_alignment=128
        )
        merged0 = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 << _PASSES[0][1],), stride=(1,)), byte_alignment=128
        )
        merged1 = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 << _PASSES[1][1],), stride=(1,)), byte_alignment=128
        )
        merged2 = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((1 << _PASSES[2][1],), stride=(1,)), byte_alignment=128
        )
        ex = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=128
        )
        wsum = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((32,), stride=(1,)), byte_alignment=128
        )
        wtot = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((32 * G,), stride=(1,)), byte_alignment=128
        )
        state = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((16,), stride=(1,)), byte_alignment=128
        )

        args = (mKeys, mEnd, mPos, mLen, mTopk, mSel, ld_keys)
        bufs = (local, merged0, merged1, merged2, ex, wsum, wtot, state)
        row = bidx // C
        if const_expr(self.solo == 0 and self.pairs == 0):
            if const_expr(self.cls == 0):
                self._select_row(args, bufs, tidx, warp, lane, rank, row, False)
            else:
                n_row = mEnd[row]
                if const_expr(self.cls == 1):
                    if n_row <= self.lim:
                        self._select_row(args, bufs, tidx, warp, lane, rank, row, False)
                else:
                    if n_row > self.lim:
                        self._select_row(args, bufs, tidx, warp, lane, rank, row, False)
        else:
            # 0 = the row on this cluster, 1 = a row on this CTA alone, 2 = nothing to do
            role = cutlass.Int32(0)
            if const_expr(self.pairs > 0):
                row, role = self._row_map(mEnd, merged0, tidx, bidx, rank)
            if const_expr(self.solo > 0):
                if role == 0:
                    if mEnd[row] <= self.solo:
                        role = cutlass.Int32(
                            cutlass.select_(rank == 0, cutlass.Int32(1), cutlass.Int32(2))
                        )
            if role == 0:
                self._select_row(args, bufs, tidx, warp, lane, rank, row, False)
            if role == 1:
                self._select_row(args, bufs, tidx, warp, lane, rank, row, True)

    @cute.jit
    def _row_map(self, mEnd, scratch, tidx, bidx, rank):
        """`(row, role)` of this CTA in a launch of `pairs` = P clusters' worth of work. Every
        CTA ranks the launch's rows by window (ties by row) from their host-filled ends, read
        before the wait as the base kernel reads its own row's. With q = rows - P > 0, 2q <= rows
        and the 2q shortest windows within one CTA (`cap`), clusters below q take two of the
        shortest rows, one a CTA alone (role 1), clusters q..P-1 the remaining rows one a
        cluster (role 0) and the rest nothing (role 2): one wave of P clusters instead of rows.
        Otherwise every row keeps its own cluster. The scratch (the first pass's histogram:
        windows, ranks, rows by rank) is free again when this returns."""
        nt: cutlass.Constexpr = self.threads
        P: cutlass.Constexpr = self.pairs
        R: cutlass.Constexpr = 160
        nrows = cutlass.Int32(cute.arch.grid_dim()[0]) // 2
        for b in cutlass.range_constexpr(-(-MAP_MAX_ROWS // nt)):
            i = tidx + b * nt
            if i < nrows:
                scratch[i] = mEnd[i]
                scratch[R + i] = cutlass.Int32(0)
        cute.arch.sync_threads()
        for b in cutlass.range_constexpr(-(-(MAP_MAX_ROWS * _MAP_PARTS) // nt)):
            t = tidx + b * nt
            ri = t // _MAP_PARTS
            part = t - ri * _MAP_PARTS
            if ri < nrows:
                ni = scratch[ri]
                cnt = cutlass.Int32(0)
                for jj in cutlass.range_constexpr(-(-MAP_MAX_ROWS // _MAP_PARTS)):
                    j = part + jj * _MAP_PARTS
                    if j < nrows:
                        nj = scratch[j]
                        if nj < ni:
                            cnt = cnt + 1
                        if nj == ni:
                            if j < ri:
                                cnt = cnt + 1
                if cnt > 0:
                    cute.arch.atomic_add(scratch.iterator + R + ri, cnt, scope="cta")
        cute.arch.sync_threads()
        for b in cutlass.range_constexpr(-(-MAP_MAX_ROWS // nt)):
            i = tidx + b * nt
            if i < nrows:
                scratch[2 * R + scratch[R + i]] = i
        cute.arch.sync_threads()
        cl = bidx // 2
        q = nrows - P
        row = cl
        role = cutlass.Int32(0)
        if q > 0:
            if 2 * q <= nrows:
                if scratch[scratch[2 * R + 2 * q - 1]] <= self.cap:
                    if cl < q:
                        row = scratch[2 * R + 2 * cl + rank]
                        role = cutlass.Int32(1)
                    else:
                        if cl < P:
                            row = scratch[2 * R + 2 * q + (cl - q)]
                        else:
                            row = cutlass.Int32(0)
                            role = cutlass.Int32(2)
        cute.arch.sync_threads()
        return row, role

    @cute.jit
    def _select_row(self, args, bufs, tidx, warp, lane, rank, row, alone: cutlass.Constexpr):
        """Steps 0-6 for `row`: on the whole cluster, or (`alone`) on this CTA by itself over the
        row's whole window, without a cluster barrier or a store into another CTA."""
        mKeys, mEnd, mPos, mLen, mTopk, mSel, ld_keys = args
        local, merged0, merged1, merged2, ex, wsum, wtot, state = bufs
        C: cutlass.Constexpr = self.C
        nt: cutlass.Constexpr = self.threads
        nw: cutlass.Constexpr = self.warps
        G: cutlass.Constexpr = self.groups
        k: cutlass.Constexpr = self.k
        cr: cutlass.Constexpr = self.cr
        # 0. The histograms zeroed and the row's host-filled metadata read before the wait;
        # the arrive releases the zeroed counts before any peer adds into them.
        for b in cutlass.range_constexpr(-(-_HIST // nt)):
            if tidx + b * nt < _HIST:
                if const_expr(not alone):
                    local[tidx + b * nt] = cutlass.Int32(0)
                merged0[tidx + b * nt] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-(1 << _PASSES[1][1]) // nt)):
            if tidx + b * nt < (1 << _PASSES[1][1]):
                merged1[tidx + b * nt] = cutlass.Int32(0)
        for b in cutlass.range_constexpr(-(-(1 << _PASSES[2][1]) // nt)):
            if tidx + b * nt < (1 << _PASSES[2][1]):
                merged2[tidx + b * nt] = cutlass.Int32(0)
        n = mEnd[row]
        seqlen = mLen[row]
        visible = cutlass.Int32(mPos[row]) + 1
        if tidx == 0:
            state[0] = cutlass.Int32(0)  # the class's fixed bits
            state[1] = cutlass.Int32(0)  # their mask
            state[2] = cutlass.min(n, cutlass.Int32(k))  # still needed from the class
            state[3] = n  # keys in the class
            state[4] = cutlass.Int32(cutlass.select_(n <= k, 1, 0))  # narrowing done
        if const_expr(not alone):
            cute.arch.cluster_arrive()
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        # 1. This CTA's slice of the window: groups [g_lo, g_hi) of `KPT` consecutive keys,
        # group `g_lo + j * nt + tidx` in slot j of thread tidx; -1 past the window.
        n4 = (n + (KPT - 1)) // KPT
        if const_expr(alone):
            q4 = n4
            g_lo = cutlass.Int32(0)
        else:
            q4 = (n4 + (C - 1)) // C
            g_lo = rank * q4
        g_hi = cutlass.min(g_lo + q4, n4)
        gK = cute.logical_divide(mKeys, (None, KPT))
        keys = cute.make_rmem_tensor(cute.make_layout((KPT, G), stride=(1, KPT)), cutlass.Int32)
        keys.fill(-1)
        for j in cutlass.range_constexpr(G):
            gl = g_lo + j * nt + tidx
            if gl < g_hi:
                cute.copy(ld_keys, gK[row, (None, gl)], keys[None, j])
            for c in cutlass.range_constexpr(KPT):
                v = cutlass.max(keys[c, j], cutlass.Int32(0))
                if (gl >= g_hi) | (gl * KPT + c >= n):
                    v = cutlass.Int32(-1)
                keys[c, j] = v
        if const_expr(alone):
            cute.arch.sync_threads()
        else:
            cute.arch.cluster_wait()

        self._pass(
            keys,
            tidx,
            warp,
            lane,
            local,
            merged0,
            wsum,
            state,
            _PASSES[0][0],
            _PASSES[0][1],
            q4,
            alone,
        )
        self._pass(
            keys,
            tidx,
            warp,
            lane,
            local,
            merged1,
            wsum,
            state,
            _PASSES[1][0],
            _PASSES[1][1],
            q4,
            alone,
        )
        self._pass(
            keys,
            tidx,
            warp,
            lane,
            local,
            merged2,
            wsum,
            state,
            _PASSES[2][0],
            _PASSES[2][1],
            q4,
            alone,
        )
        prefix = state[0]
        mask = state[1]
        need = state[2]

        # 3. Block order within the CTA (slot j of every thread, then slot j + 1): each
        # (thread, slot)'s counts above and in the class, packed (above + class << 16), and their
        # exclusive prefix. Slots past `q4` hold no keys in any thread (uniform skip). Each half
        # is below 2^16 (a CTA's keys), but the class half can pass 2^15 in a cluster of 2 (up
        # to 33280 keys a CTA): the Int32 sums then wrap into the sign bit, so the class half is
        # read back with a mask, never with the arithmetic shift alone.
        pre = cute.make_rmem_tensor(cute.make_layout((G,), stride=(1,)), cutlass.Int32)
        pre.fill(0)
        for j in cutlass.range_constexpr(G):
            if j * nt < q4:
                a = cutlass.Int32(0)
                for c in cutlass.range_constexpr(KPT):
                    kv = keys[c, j]
                    if kv >= 0:
                        mk = kv & mask
                        if mk > prefix:
                            a = a + 1
                        if mk == prefix:
                            a = a + (1 << 16)
                incl = a
                for off in (1, 2, 4, 8, 16):
                    up = cute.arch.shuffle_sync_up(incl, offset=off)
                    if lane >= off:
                        incl = incl + up
                if lane == 31:
                    wtot[j * 32 + warp] = incl
                pre[j] = incl - a
        cute.arch.sync_threads()
        run = cutlass.Int32(0)
        for j in cutlass.range_constexpr(G):
            if j * nt < q4:
                v = cutlass.Int32(0)
                if lane < nw:
                    v = wtot[j * 32 + lane]
                above = cutlass.Int32(0)
                if lane < warp:
                    above = v
                pre[j] = pre[j] + run + cute.arch.warp_reduction_sum(above)
                run = run + cute.arch.warp_reduction_sum(v)

        # 4. Every CTA's totals into every CTA (lane r of warp 0 writes CTA r's slot `rank`).
        # The class's `need` are its highest blocks, so later CTAs fill first. `base`: selected
        # count of the CTAs before this one; `skip`: this CTA's lowest class keys left out.
        base = cutlass.Int32(0)
        skip = cutlass.Int32(0)
        if const_expr(alone):
            e_r = (run >> 16) & 0xFFFF
            skip = e_r - cutlass.max(cutlass.min(need, e_r), cutlass.Int32(0))
        else:
            if tidx < C:
                _st_cluster(_dsmem(ex.iterator + rank, tidx), run)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            later = cutlass.Int32(0)
            for rr in cutlass.range_constexpr(C):
                r = C - 1 - rr
                tot = ex[r]
                e_r = (tot >> 16) & 0xFFFF
                take = cutlass.max(cutlass.min(need - later, e_r), cutlass.Int32(0))
                later = later + e_r
                if r < rank:
                    base = base + (tot & 0xFFFF) + take
                if r == rank:
                    skip = e_r - take

        # 5. Each selected block at its position, with its tokens below the sequence length.
        if const_expr(self.cowrite):
            self._write_coalesced(
                keys,
                pre,
                local,
                mTopk,
                mSel,
                tidx,
                row,
                g_lo,
                base,
                skip,
                run,
                prefix,
                mask,
                seqlen,
            )
        else:
            for j in cutlass.range_constexpr(G):
                gl = g_lo + j * nt + tidx
                ab = pre[j] & 0xFFFF
                cb = (pre[j] >> 16) & 0xFFFF
                for c in cutlass.range_constexpr(KPT):
                    kv = keys[c, j]
                    if kv >= 0:
                        mk = kv & mask
                        sel = cutlass.Int32(0)
                        pos = cutlass.Int32(0)
                        if mk > prefix:
                            sel = cutlass.Int32(1)
                            pos = base + ab + cutlass.max(cb - skip, cutlass.Int32(0))
                            ab = ab + 1
                        if mk == prefix:
                            if cb >= skip:
                                sel = cutlass.Int32(1)
                                pos = base + ab + cb - skip
                            cb = cb + 1
                        if sel == 1:
                            col = gl * KPT + c
                            mTopk[row, pos] = col
                            for tt in cutlass.range_constexpr(cr):
                                tok = col * cr + tt
                                val = cutlass.Int32(-1)
                                if tok < seqlen:
                                    val = tok
                                mSel[row, pos * cr + tt] = val

        # 6. Over the cluster's threads (this CTA's alone): the block list's -1 padding, then the
        # causal tail and -1.
        Cw: cutlass.Constexpr = 1 if alone else C
        rw = cutlass.Int32(0) if const_expr(alone) else rank
        total = cutlass.min(n, cutlass.Int32(k))
        for b in cutlass.range_constexpr(-(-k // (Cw * nt))):
            slot = (b * Cw + rw) * nt + tidx
            if slot < k:
                if slot >= total:
                    mTopk[row, slot] = cutlass.Int32(-1)
        tail_start = (visible // cr) * cr
        tail_count = visible - tail_start
        body = cutlass.min(total * cr, cutlass.Int32(self.token_topk))
        for b in cutlass.range_constexpr(-(-self.final // (Cw * nt))):
            col = (b * Cw + rw) * nt + tidx
            if col < self.final:
                if col >= body:
                    off = col - body
                    val = cutlass.Int32(-1)
                    if off < cr - 1:
                        if off < tail_count:
                            if tail_start + off < seqlen:
                                val = tail_start + off
                    mSel[row, col] = val


#: Compiled launches; the row count is a runtime argument.
_COMPILED: dict = {}
_INDEX_TYPES = {torch.int32: cutlass.Int32, torch.int64: cutlass.Int64}


def launch(
    scores,
    row_ends,
    query_positions,
    sequence_lengths,
    topk_indices,
    compress_ratio,
    token_topk,
    out=None,
    solo_blocks=0,
    pairs=0,
    cowrite=False,
    cls=0,
    lim=0,
):
    """Writes `topk_indices`; returns the int32 token selection (`out` when given). In clusters
    of 2 (past `MAX_ROWS` rows) a row of at most `solo_blocks` blocks takes one CTA alone, and
    `pairs` P > 0 maps up to `MAP_MAX_ROWS` rows onto P clusters (`_row_map`); both change the
    work's placement only, never the selection. Ignored in clusters of 4 or 8. `cowrite`: the
    selected blocks and tokens are stored through a shared map, coalesced (the same values)."""
    rows, width = scores.shape
    block_topk = topk_indices.shape[1]
    sel = out
    if sel is None:
        sel = torch.empty(
            (rows, token_topk + compress_ratio - 1), dtype=torch.int32, device=scores.device
        )
    if rows == 0:
        return sel
    pdl = bool(get_env_enable_pdl())
    keys = scores.view(torch.int32)
    cluster = cluster_size(rows)
    if cluster != 2 or rows > MAP_MAX_ROWS:
        pairs = 0
    if cluster != 2:
        solo_blocks = 0
    key = (
        width,
        scores.stride(0),
        block_topk,
        compress_ratio,
        token_topk,
        query_positions.dtype,
        sequence_lengths.dtype,
        pdl,
        cluster,
        int(solo_blocks),
        int(pairs),
    ) + (("cowrite",) if cowrite else ()) + (("cls", int(cls), int(lim)) if cls else ())
    ptrs = (
        row_ends.data_ptr(),
        query_positions.data_ptr(),
        sequence_lengths.data_ptr(),
        topk_indices.data_ptr(),
        sel.data_ptr(),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        gm = cute.AddressSpace.gmem
        kernel = _TopkExpandClusterKernel(
            width=width,
            key_stride=scores.stride(0),
            block_topk=block_topk,
            compress=compress_ratio,
            token_topk=token_topk,
            pdl=pdl,
            cluster=cluster,
            solo=int(solo_blocks),
            pairs=int(pairs),
            cowrite=bool(cowrite),
            cls=int(cls),
            lim=int(lim),
        )
        fn = _COMPILED[key] = cute.compile(
            kernel,
            from_dlpack(keys, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.Int32, ptrs[0], gm, assumed_align=4),
            make_ptr(
                _INDEX_TYPES[query_positions.dtype],
                ptrs[1],
                gm,
                assumed_align=query_positions.element_size(),
            ),
            make_ptr(
                _INDEX_TYPES[sequence_lengths.dtype],
                ptrs[2],
                gm,
                assumed_align=sequence_lengths.element_size(),
            ),
            make_ptr(cutlass.Int32, ptrs[3], gm, assumed_align=4),
            make_ptr(cutlass.Int32, ptrs[4], gm, assumed_align=4),
            cutlass.Int32(rows),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    fn(keys, *ptrs, rows)
    return sel


def supports(scores, max_rows: int = MAX_ROWS) -> bool:
    """Whether this entry serves a decode call over this score table (see `is_valid`): up to
    `MAX_ROWS` rows, or up to `max_rows` (at most `PAIR_MAX_ROWS`) for a caller that asks."""
    if not 0 < int(max_rows) <= PAIR_MAX_ROWS:
        raise ValueError(f"max_rows={max_rows}: expected 1..{PAIR_MAX_ROWS}")
    rows, width = scores.shape
    return 0 < rows <= int(max_rows) and width % KPT == 0 and MIN_WIDTH <= width <= MAX_WIDTH


#: Score-table widths: 262144 tokens with / without MTP's extra pages, and 131072 tokens.
_TUNE_WIDTH = 65568
_TUNE_WIDTH_NO_MTP = 65536
_HALF_WIDTH = 32800
#: Decode windows of 0, 1, 2 and 9 blocks, k - 1, k, k + 1, the whole table, and between.
_EDGES_16 = (
    2,
    3,
    11,
    35,
    2047,
    2051,
    2055,
    16380,
    16388,
    99999,
    180224,
    262143,
    50000,
    150001,
    220000,
    7,
)


class QsaTopkExpandClusterDecode(OpWrapper):
    """`qsa_topk_select` (zero row starts), `qsa_canonical_selection` and
    `qsa_expand_block_indices` in one launch, for decode-sized calls over a wide score table.

    Per row: the `block_topk` largest of `scores[row, :row_ends[row]]` (ties to the higher
    block) into `topk_indices[row]` in block order, -1 padded, in place. Returns the token
    selection (int32 `[rows, token_topk + compress_ratio - 1]`, into `out` when given): selected
    groups' tokens below `sequence_lengths[row]`, then the causal tail, then -1.
    """

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ll_tep4 draft step: 1 row at ~96k tokens, 65568 wide, relu-sum, graph",
            spec=dict(rows=1, pos=(96003,), relu_sum=True, width=_TUNE_WIDTH, graph=True),
        ),
        Cell(
            why="37 rows (MAX_ROWS, 148 CTAs in clusters of 4): 9 requests x 4 verify rows "
            "spread to ~200k tokens and a draft row",
            spec=dict(
                rows=37,
                requests=tuple((1000 + 24000 * r, 4) for r in range(9)) + ((131072, 1),),
                relu_sum=True,
                width=_TUNE_WIDTH,
            ),
        ),
        Cell(
            why="4 rows of bf16-resolution log-normal scores: exact ties at the threshold, all "
            "three passes, the tie rule across a cluster's CTAs",
            spec=dict(rows=4, pos=(100000, 30000, 4095, 2047), lognormal=True, width=_TUNE_WIDTH),
        ),
        Cell(
            why="2 relu-sparse rows (~1.4% positive, negative zeros among the zeros): the zero "
            "class straddles the budget across CTAs",
            spec=dict(rows=2, pos=(262143, 120000), relu_sparse=True, width=_TUNE_WIDTH_NO_MTP),
        ),
        Cell(
            why="3 rows of equal scores (windows 25000, 513 and 512 blocks): the tie class is "
            "the window, the highest blocks taken",
            spec=dict(rows=3, pos=(100000, 2051, 2047), equal=True, width=_TUNE_WIDTH),
        ),
        Cell(
            why="20 rows (clusters of 4) at the edges of k and the table, relu-sum, 65536 wide",
            spec=dict(
                rows=20,
                pos=_EDGES_16 + (262140, 4, 2048, 131071),
                relu_sum=True,
                width=_TUNE_WIDTH_NO_MTP,
            ),
        ),
        Cell(
            why="a 131072-token engine's 32800-wide table: 4 verify rows up to its last position",
            spec=dict(
                rows=4, requests=((131068, 4),), relu_sum=True, width=_HALF_WIDTH, graph=True
            ),
        ),
        Cell(
            why="48 rows in clusters of 2 (a caller's max_rows): dep4 / dep8 verify, 12 requests "
            "x 4 rows spread to ~250k tokens, relu-sum, graph",
            spec=dict(
                rows=48,
                requests=tuple((2000 + 21000 * r, 4) for r in range(12)),
                relu_sum=True,
                width=_TUNE_WIDTH,
                graph=True,
                max_rows=PAIR_MAX_ROWS,
            ),
        ),
        Cell(
            why="208 rows in clusters of 2 over three waves (a caller's max_rows): dep4 verify "
            "at 52 a rank, 52 x 4 rows, with ties at the threshold (log-normal)",
            spec=dict(
                rows=208,
                requests=tuple((5000 + 4800 * r, 4) for r in range(52)),
                lognormal=True,
                width=_TUNE_WIDTH,
                max_rows=PAIR_MAX_ROWS,
            ),
        ),
        Cell(
            why="40 rows of equal scores at the table's deepest windows (65568..65529 blocks) in "
            "clusters of 2: a CTA's tie class holds up to 32784 keys, past the packed counts' "
            "2^15 (their sign bit)",
            spec=dict(
                rows=40,
                pos=tuple(262271 - 4 * r for r in range(40)),
                equal=True,
                width=_TUNE_WIDTH,
                max_rows=PAIR_MAX_ROWS,
            ),
        ),
        Cell(
            why="208 rows in clusters of 2, a row of up to 32768 blocks on one CTA alone "
            "(`solo_blocks`): dep4 verify at 52 a rank, windows 2k..62k blocks, relu-sum",
            spec=dict(
                rows=208,
                requests=tuple((8000 + 4800 * r, 4) for r in range(52)),
                relu_sum=True,
                width=_TUNE_WIDTH,
                max_rows=PAIR_MAX_ROWS,
                solo_blocks=32768,
            ),
        ),
        Cell(
            why="96 rows mapped onto 74 clusters (`pairs`): the 44 shortest rows one a CTA, the "
            "rest one a cluster or (up to 8192 blocks) one a CTA, relu-sum, graph",
            spec=dict(
                rows=96,
                requests=tuple(
                    ((3000 + 5000 * r) if r % 2 else (150000 + 4000 * r), 4) for r in range(24)
                ),
                relu_sum=True,
                width=_TUNE_WIDTH,
                graph=True,
                max_rows=PAIR_MAX_ROWS,
                solo_blocks=8192,
                pairs=74,
            ),
        ),
        Cell(
            why="96 rows whose 44 shortest windows exceed one CTA (the map does not apply): "
            "every row on its own cluster, log-normal ties",
            spec=dict(
                rows=96,
                requests=tuple((140000 + 1000 * r, 4) for r in range(24)),
                lognormal=True,
                width=_TUNE_WIDTH,
                max_rows=PAIR_MAX_ROWS,
                solo_blocks=8192,
                pairs=74,
            ),
        ),
        Cell(
            why="40 rows of equal scores at the one-CTA bound: windows 32766..32769 blocks "
            "alone and in pairs, the tie class the highest blocks either way",
            spec=dict(
                rows=40,
                pos=tuple(131063 + 4 * (r % 4) for r in range(40)),
                equal=True,
                width=_TUNE_WIDTH,
                max_rows=PAIR_MAX_ROWS,
                solo_blocks=32768,
            ),
        ),
        Cell(
            why="a 131072-token engine's 32800-wide table at 80 rows mapped onto 74 clusters "
            "(one CTA holds 16640 blocks), relu-sum",
            spec=dict(
                rows=80,
                requests=tuple((1000 + 6000 * r, 4) for r in range(20)),
                relu_sum=True,
                width=_HALF_WIDTH,
                max_rows=PAIR_MAX_ROWS,
                solo_blocks=8192,
                pairs=74,
            ),
        ),
    )

    note = """
    Source: this module's CuTe DSL kernel, `cute.compile`d (`--enable-tvm-ffi`) on first call
    per table width and row stride, k, compress ratio, token budget, index dtypes, PDL and
    cluster size.

    Preconditions: zero row starts; `scores` fp32 `[rows, W]`, unit column stride, 16-byte
    aligned rows, `W % 4 == 0`; `topk_indices` int32 `[rows, K]` contiguous; `row_ends` int32
    (each at most `W`), positions and lengths int32 or int64, each a contiguous `[rows]`; the
    call within `supports` (1..37 rows, or up to `max_rows` <= 256 when the caller asks: clusters
    of 2 past 37 rows; 4100 <= W <= 66560). Ties go to the higher block; a
    negative zero ranks as zero. Limits: rows x row stride below 2^31, positions read as Int32.

    Placement in clusters of 2 (`solo_blocks`, `pairs`; the selection is the same): a row of at
    most `solo_blocks` blocks (capped at what one CTA holds) is selected by its cluster's first
    CTA alone; `pairs` P maps up to `MAP_MAX_ROWS` rows onto P clusters, the 2 (rows - P)
    shortest one a CTA, where they fit one CTA. The map reads every row's end before the PDL
    wait, as the base launch reads its own row's: the ends must be host-filled (or written
    before the launch in front released its dependents).

    Not certified: NaN scores inside the window (they rank above every finite score).
    """

    def __call__(
        self,
        scores,
        row_ends,
        query_positions,
        sequence_lengths,
        topk_indices,
        compress_ratio,
        token_topk,
        out=None,
        solo_blocks=0,
        pairs=0,
        cowrite=False,
    ):
        return launch(
            scores,
            row_ends,
            query_positions,
            sequence_lengths,
            topk_indices,
            compress_ratio,
            token_topk,
            out=out,
            solo_blocks=solo_blocks,
            pairs=pairs,
            cowrite=cowrite,
        )

    def reference(
        self,
        scores,
        row_ends,
        query_positions,
        sequence_lengths,
        topk_indices,
        compress_ratio,
        token_topk,
        out=None,
        solo_blocks=0,
        pairs=0,
        cowrite=False,
    ):
        """`(topk_indices_after, selection)` via a stable descending sort per row; ignores `out`,
        the placement knobs (`solo_blocks`, `pairs`) and the write form (`cowrite`), which do not
        change the result."""
        rows, _ = scores.shape
        k = topk_indices.shape[1]
        device = scores.device
        blocks = torch.full((rows, k), -1, dtype=torch.int64, device=device)
        for r in range(rows):
            n = int(row_ends[r])
            s = scores[r, :n].float().clamp(min=0.0)
            # A stable sort of the reversed row puts the higher block first among equals.
            order = (n - 1) - torch.sort(torch.flip(s, [0]), descending=True, stable=True).indices[
                :k
            ]
            chosen = torch.sort(order).values
            blocks[r, : chosen.numel()] = chosen
        final = token_topk + compress_ratio - 1
        lengths = sequence_lengths.long()
        offsets = torch.arange(compress_ratio, device=device)
        expanded = (blocks[:, :, None] * compress_ratio + offsets).reshape(rows, token_topk)
        chosen = (blocks >= 0).repeat_interleave(compress_ratio, dim=1)
        keep = chosen & (expanded < lengths[:, None])
        sel = torch.full((rows, final), -1, dtype=torch.int64, device=device)
        sel[:, :token_topk] = torch.where(keep, expanded, -1)
        first_free = (blocks >= 0).sum(dim=1) * compress_ratio
        visible = query_positions.long() + 1
        tail_start = visible // compress_ratio * compress_ratio
        row = torch.arange(rows, device=device)
        for offset in range(compress_ratio - 1):
            column = first_free + offset
            token = tail_start + offset
            live = (offset < visible - tail_start) & (token < lengths) & (column < final)
            sel[row[live], column[live]] = token[live]
        return blocks.to(torch.int32), sel.to(torch.int32)

    def is_valid(
        self,
        scores,
        row_ends,
        query_positions,
        sequence_lengths,
        topk_indices,
        compress_ratio,
        token_topk,
        out=None,
        solo_blocks=0,
        pairs=0,
        cowrite=False,
    ):
        assert not cowrite or topk_indices.shape[1] <= _HIST, "cowrite: k <= 4096"
        assert int(solo_blocks) >= 0 and 0 <= int(pairs) <= MAP_MAX_ROWS, (
            "solo_blocks >= 0, pairs in 0..MAP_MAX_ROWS"
        )
        assert scores.dtype == torch.float32 and scores.stride(1) == 1, (
            "fp32 scores, unit column stride"
        )
        assert scores.shape[1] % KPT == 0 and scores.shape[1] <= MAX_WIDTH, "W % 4 == 0, W <= 66560"
        assert scores.stride(0) % KPT == 0 and scores.data_ptr() % 16 == 0, "16-byte aligned rows"
        assert topk_indices.dtype == torch.int32 and topk_indices.is_contiguous(), (
            "int32 topk_indices"
        )
        rows = scores.shape[0]
        assert row_ends.dtype == torch.int32 and row_ends.shape == (rows,), "int32 row_ends [rows]"
        for t in (query_positions, sequence_lengths):
            assert t.dtype in _INDEX_TYPES and t.shape == (rows,), "int32/int64 [rows]"
        assert all(t.is_contiguous() for t in (row_ends, query_positions, sequence_lengths)), (
            "contiguous row_ends, positions and lengths"
        )
        assert token_topk == topk_indices.shape[1] * compress_ratio, (
            "token_topk = k * compress_ratio"
        )
        assert out is None or (
            out.dtype == torch.int32
            and out.is_contiguous()
            and out.shape == (scores.shape[0], token_topk + compress_ratio - 1)
        ), "out: contiguous int32 [rows, token_topk + compress_ratio - 1]"


qsa_topk_expand_cluster = QsaTopkExpandClusterDecode()
