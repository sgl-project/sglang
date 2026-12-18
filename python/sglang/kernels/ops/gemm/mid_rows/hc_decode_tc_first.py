# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hyper-connection mixer first half at decode row counts (1..256 rows) as one
tcgen05 split-K GEMM: the first projection `normed @ [down; block_inject]^T`
with the SiLU and injection activations in its epilogue, so neither the fp32
logits nor a split-K reduce kernel nor `qwen4_exp_hc_lowrank_act` exists.

The hyper-connection is replicated on every rank, so its shapes are the checkpoint's at
every member (tp4, tep4, dep4); only the rows move.

Tier 6 (CuTe DSL). One CTA computes one
`[128 rows, BN columns]` partial over `K / KS` of the 10240-wide stream (grid z
is the 128-row M tile): a TMA warp streams the normed rows (rows past `T`
zero-filled by TMA, never read)
and the weight rows (only the `n_cols` real ones; the load-time zero padding
to 384 rows is never read), one MMA warp accumulates in tensor memory, four
epilogue warps move the fp32 partial into shared memory. The `KS` CTAs of one
column tile form a thread-block cluster; after a cluster barrier each CTA sums
a slice of the tile's `KS` partials out of its peers' shared memory (DSMEM) in
a fixed order (deterministic) and writes the activations.

Launched with programmatic dependent launch: the weight stages stream before
the grid-dependency wait (the producer, `qwen4_exp_hc_inject_norm`, releases
dependents at its start), and this kernel releases its own consumer
(`qwen4_exp_hc_up_gate_mean(_fp4)`) at once so that it prefetches its weight.

Two plans for an attention-DP rank's decode rows, both bitwise the 128-row tile's outputs
(the same K slices, accumulated and summed in the same order):
- `tm=64` (up to `TILE64_MAX_ROWS` rows, tile `_TILE64`): a 64-row M tile, half the normed
  bytes a CTA streams and half the partial it keeps;
- rows on N (`HcDecodeTcFirstRowsNKernel`, `hc_first_rowsn`; 65..96 rows): the operand
  roles swapped, the weight rows on a 64-row MMA M tile and the normed rows on the MMA N
  in 16-row steps, where tcgen05 has no M tile between 64 and 128 rows.

One plan of another K split (opt-in at the call site): `tm64x2=True` (65..128 rows,
`TILE64X2_ROWS`) runs two 64-row M tiles on an 8-way K split (`_TILE64X2`), the split the
default plan takes past 128 rows, so the logits are summed in another order than the
128-row tile's 16-way split at these rows.

The deferred-rstd form (`ss`, `Qwen4ExpHcDecodeTcFirstSs`): the operand is
`y = bf16(hc * (1 + w))`, the site's stream before its rstd, as the output projection's GEMM in
inject mode (`mid_rows_mm.mid_mm_inject`) writes it with the partial sums of squares `ss` of
`hc`. Every plan above has a K split that is a multiple of the stream count, so a CTA's K slice
lies in one stream: after the grid-dependency wait its epilogue threads form that stream's
`rstd = rsqrt(sum(ss) / H + eps)` of the tile's rows (`qwen4_exp_hc_inject_norm`'s
instructions), and the cluster reduce forms `L[t, n] = sum_s rstd[t, s] * (stream s's slice
partials in slice order)`: the same products with rstd factored out of each stream's sum. One
CTA a (row tile, stream) also writes rstd `[rows, C]` for the up projection.
"""

from __future__ import annotations

import os
import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
import torch.nn.functional as F
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from sglang.kernels.ops.trtllm_cute.flashinfer_utils import get_env_enable_pdl
from sglang.kernels.ops.gemm.mid_rows.custom_pipeline import PipelineTmaUmma, PipelineUmmaAsync
from sglang.kernels.ops.gemm.mid_rows.utils import make_ptr
from sglang.kernels.ops.gemm.mid_rows._op import Cell, OpWrapper
from sglang.kernels.ops.gemm.mid_rows.archs import SERVED_ARCHS

#: Largest row count this entry is certified for: two 128-row MMA tiles.
MAX_ROWS = 256

#: Programmatic dependent launch (sm_90+), off with TRTLLM_ENABLE_PDL=0. Without it
#: the grid-dependency wait and the dependents trigger are no-ops.
_PDL = get_env_enable_pdl()


def _asm(ret, args, text, constraints, loc, ip, side_effects=False):
    return llvm.inline_asm(
        ret,
        [a.ir_value(loc=loc, ip=ip) for a in args],
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mapa(addr, rank, *, loc=None, ip=None):
    """This CTA's shared-memory address `addr` in cluster CTA `rank`'s window."""
    return cutlass.Int32(
        _asm(
            T.i32(),
            [cutlass.Int32(addr), cutlass.Int32(rank)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ldg_v4f(addr, *, loc=None, ip=None):
    """16 bytes from global as four fp32, by a coherent load (read after the grid-dependency
    wait, so never `ld.global.nc`)."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Int64(addr)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
        side_effects=True,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _add_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _mul_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(a), cutlass.Float32(b)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _rstd(ss, eps, hidden_hex: str, *, loc=None, ip=None):
    """`rsqrt(ss / hidden + eps)` with `qwen4_exp_hc_inject_norm`'s instructions (`div.full`,
    `add`, `rsqrt.approx.ftz`); `hidden_hex` is the fp32 hidden size as a PTX hex literal."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Float32(ss), cutlass.Float32(eps)],
            "{ .reg .f32 t; div.full.f32 t, $1, " + hidden_hex + "; add.f32 t, t, $2; "
            "rsqrt.approx.ftz.f32 $0, t; }",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _stg_f32(addr, v, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int64(addr), cutlass.Float32(v)],
        "{ st.global.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,f",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _stamp(addr, *, loc=None, ip=None):
    """HCK: %globaltimer and %clock64 (u64 each) to [addr] (16-byte aligned)."""
    _asm(
        T.i32(),
        [cutlass.Int64(addr)],
        "{ .reg .u64 g, c; mov.u64 c, %clock64; mov.u64 g, %globaltimer; "
        "st.global.v2.u64 [$1], {g, c}; mov.u32 $0, 0; }",
        "=r,l",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _stamp_smid(addr, *, loc=None, ip=None):
    """HCK: %smid (u64) to [addr]."""
    _asm(
        T.i32(),
        [cutlass.Int64(addr)],
        "{ .reg .u32 s; .reg .u64 d; mov.u32 s, %smid; cvt.u64.u32 d, s; st.global.v2.u64 [$1], {d, d}; mov.u32 $0, 0; }",
        "=r,l",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _mbar_init_tx(addr, count, tx, *, loc=None, ip=None):
    """HCK push: init a CTA mbarrier (`count` arrivals), make it visible cluster-wide, and arrive on it
    expecting `tx` bytes (the phase completes when every byte has landed)."""
    _asm(
        T.i32(),
        [cutlass.Int32(addr), cutlass.Int32(count), cutlass.Int32(tx)],
        "{ mbarrier.init.shared::cta.b64 [$1], $2; fence.mbarrier_init.release.cluster; "
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$1], $3; mov.u32 $0, 0; }",
        "=r,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _mbar_wait0(addr, *, loc=None, ip=None):
    """HCK push: wait for phase 0 of a CTA mbarrier (acquire, cluster scope: peers' bulk writes)."""
    _asm(
        T.i32(),
        [cutlass.Int32(addr)],
        "{ .reg .pred p; HCK_W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], 0; "
        "@!p bra HCK_W; mov.u32 $0, 0; }",
        "=r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _fence_proxy_async_smem(*, loc=None, ip=None):
    """HCK push: this thread's generic-proxy shared-memory writes before the bulk copy (async proxy) reads them."""
    _asm(T.i32(), [], "{ fence.proxy.async.shared::cta; mov.u32 $0, 0; }", "=r", loc, ip, side_effects=True)


@dsl_user_op
def _bulk_s2c(dst, src, size, mbar, *, loc=None, ip=None):
    """HCK push: one bulk copy of `size` bytes from this CTA's shared memory to a cluster peer's
    (shared::cluster addresses `dst`, `mbar`), completing `size` bytes on the peer's mbarrier."""
    _asm(
        T.i32(),
        [cutlass.Int32(dst), cutlass.Int32(src), cutlass.Int32(size), cutlass.Int32(mbar)],
        "{ cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [$1], [$2], $3, [$4]; "
        "mov.u32 $0, 0; }",
        "=r,r,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _bulk_g2s(dst, src, size, mbar, *, loc=None, ip=None):
    """HC3 ss TMA: one bulk copy of `size` bytes from global `src` into this CTA's shared memory `dst`, completing
    `size` bytes on this CTA's mbarrier `mbar`."""
    _asm(
        T.i32(),
        [cutlass.Int32(dst), cutlass.Int64(src), cutlass.Int32(size), cutlass.Int32(mbar)],
        "{ cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$1], [$2], $3, [$4]; "
        "mov.u32 $0, 0; }",
        "=r,r,l,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _lds_f32(saddr, *, loc=None, ip=None):
    """HCK push: `ld.shared.f32` (volatile: stays behind the mbarrier wait)."""
    return cutlass.Float32(
        _asm(T.f32(), [cutlass.Int32(saddr)], "ld.volatile.shared.f32 $0, [$1];", "=f,r", loc, ip,
             side_effects=True)
    )


@dsl_user_op
def _sts_f32(saddr, v, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(saddr), cutlass.Float32(v)],
        "{ st.shared.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,f",
        loc,
        ip,
        side_effects=True,
    )


def _ss_config(ss, ks, hc, k):
    """`(units, hidden, eps, hidden hex)` of the deferred-rstd form's compile-time `ss`
    (`(units, hidden, eps)`: the producer's partial sums a (row, stream), the stream width, the
    norm's epsilon), checked against the plan; None without it."""
    if ss is None:
        return None
    units, hidden, eps = int(ss[0]), int(ss[1]), float(ss[2])
    assert ks % hc == 0 and units % 4 == 0 and k == hc * hidden, (ks, hc, ss, k)
    return units, hidden, eps, "0f%08X" % struct.unpack("<I", struct.pack("<f", float(hidden)))[0]


@dsl_user_op
def _ld_dsmem_f32_if(addr, pred, *, loc=None, ip=None):
    """`ld.shared::cluster.f32` where `pred` is not 0, else 0.0 with nothing read; volatile
    so it stays behind the cluster barrier."""
    return cutlass.Float32(
        _asm(
            T.f32(),
            [cutlass.Int32(addr), cutlass.Int32(pred)],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; "
            "@p ld.shared::cluster.f32 $0, [$1]; }",
            "=f,r,r",
            loc,
            ip,
            side_effects=True,
        )
    )


class HcDecodeTcFirstKernel:
    """`low[t, n] = silu(L[t, n] / C)` for `n < R` and, with `with_inject`,
    `inject[t, j] = 2 * sigmoid(L[t, R + j] / C)`, where `L = A @ B^T`,
    `A = normed [T, K]`, `B = weight rows [0, n_cols)` of `[>= n_cols, K]`.

    Compile-time: `bn` (MMA N, a multiple of 16), `ks` (K split = cluster
    size), `hc`, `rank`, `n_cols`, `k`, `with_inject`, `tm` (the M tile, 128 or 64
    rows). Runtime: the row count (one grid-z M tile per `tm` rows) and the pointers.
    """

    def __init__(self, bn, ks, hc, rank, n_cols, k, with_inject, epi_cols=16, tm=128, ss=None, inject_logit=False,
                 stamp=False, push=False, kmul=4, ss_lanes=1, ss_tma=False):
        # HC3 push ss: lanes per (row, stream) forming its rstd (1 = the pull form's order; L > 1: one batch of loads
        # per lane and a butterfly add, another fp32 order).
        self.ss_lanes = ss_lanes
        # HC3 ss TMA (L > 1 only): the TMA warp bulk-copies the CTA's ss rows into sP first thing after the grid-
        # dependency wait (ahead of the activation tiles); the lanes read shared memory. Same values, same bits.
        self.ss_tma = bool(ss_tma) and ss_lanes > 1
        # HCK3: MMA instructions (K = 16 each) per pipeline stage; 4 = the 64-wide k-tile, 8 = a 128-wide k-tile
        # (half the stages, the same MMAs in the same K order: bitwise the 64-wide form).
        self.kmul = kmul
        # HCK: per-phase %globaltimer / %clock64 stamps, 16 slots x 16 B a CTA at the `ss` pointer (plain form).
        self.stamp = bool(stamp)
        # HCK push (SGLANG_Q38_HC_TC_PUSH): the K-slice reduce as a push. Each CTA bulk-copies rows
        # [j*R, (j+1)*R) (R = tm / KS) of its fp32 partial into CTA j's receive buffer (slot = its K
        # rank); CTA j waits on one mbarrier for all KS slices and sums them from its own shared memory
        # in K-rank order, the order the pull form uses: outputs bitwise the pull form's. Replaces the
        # cluster barrier + remote loads + exit barrier with one early cluster sync and one late one.
        # HC3 (L49R): push with the deferred-rstd form: CTA j forms the rstd of its R rows x C streams from `ss`
        # while the MMAs run, and scales each stream's slice sum by it in the pull form's order (bitwise the pull
        # ss form at the same K split).
        self.push = bool(push)
        self.inject_logit = inject_logit  # L49: write the injection as its logit z
        assert tm in (64, 128)
        self.tm = tm
        # The deferred-rstd form (module docstring): `(units, hidden, eps)`, or None.
        self.ss = _ss_config(ss, ks, hc, k)
        assert self.ss is None or (with_inject and bn <= 128), "ss: with the injection"
        assert bn % epi_cols == 0 and bn % 16 == 0 and 16 <= bn <= 256
        assert k % (64 * ks) == 0, "K must split into 64-wide tiles per CTA"
        self.bn, self.ks, self.hc, self.rank, self.n_cols, self.k = bn, ks, hc, rank, n_cols, k
        self.with_inject = with_inject
        self.n_tiles = (n_cols + bn - 1) // bn
        self.acc_dtype = cutlass.Float32
        self.io_dtype = cutlass.BFloat16
        self.mma_tiler = (tm, bn, 1)
        self.epi_cols = epi_cols
        self.cta_group = tcgen05.CtaGroup.ONE
        # The MMA itself is single-CTA: no multicast; the launch cluster is along K only.
        self.cluster_shape_mn = (1, 1)
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.num_acc_stage = 1
        # Flat elements of one column tile each CTA reduces, at most, per epilogue thread.
        per_cta = (tm * bn + ks - 1) // ks
        self.red_iters = (per_cta + self.threads_per_cta - 1) // self.threads_per_cta

    def _setup(self, a_major, b_major):
        tiled_mma = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype, a_major, b_major, self.acc_dtype, self.cta_group, self.mma_tiler[:2]
        )
        inst_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (self.mma_tiler[0], self.mma_tiler[1], inst_k * self.kmul)
        self.cta_tile_shape_mnk = self.mma_tiler
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.epi_tile = (self.mma_tiler[0], self.epi_cols)
        a_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.io_dtype, 1)
        b_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.io_dtype, 1)
        ab_bytes = cute.size_in_bytes(self.io_dtype, a_one) + cute.size_in_bytes(
            self.io_dtype, b_one
        )
        smem_capacity = utils.get_smem_capacity_in_bytes()
        self.k_tiles = self.k // self.mma_tiler[2] // self.ks
        assert self.k_tiles * self.mma_tiler[2] * self.ks == self.k
        # The fp32 partial, one padded row per accumulator row (conflict-free row stores).
        self.p_stride = self.bn + 1
        p_bytes = self.tm * self.p_stride * 4 + (1024 if self.ss is not None else 0)
        if self.push:
            # 16-byte rows (bulk copies; conflict-free 16-byte row stores) and a receive buffer as large.
            assert self.tm % self.ks == 0
            self.p_stride = self.bn + 4
            p_bytes = 2 * self.tm * self.p_stride * 4 + 256 + (1024 if self.ss is not None else 0)
        self.num_ab_stage = max(2, min(self.k_tiles, (smem_capacity - 2048 - p_bytes) // ab_bytes))
        self.n_pre = min(self.num_ab_stage, self.k_tiles)
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
        self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(acc_fake, arch="sm_100")
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        m: cutlass.Int32,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        low_t: cute.Tensor,
        inj_ptr: cute.Pointer,
        ss_ptr: cute.Pointer,
        rstd_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        k, ks = self.k, self.ks
        a = cute.make_tensor(a_ptr, cute.make_layout((m, k, 1), stride=(k, 1, 0)))
        b = cute.make_tensor(b_ptr, cute.make_layout((self.n_cols, k, 1), stride=(k, 1, 0)))
        # `low` arrives as a tensor (the TVM-FFI entry takes its stream from a GPU tensor).
        low = cute.make_tensor(
            low_t.iterator, cute.make_layout((m, self.rank), stride=(self.rank, 1))
        )
        inj = cute.make_tensor(inj_ptr, cute.make_layout((m, self.hc), stride=(self.hc, 1)))
        k_major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = self._setup(k_major, k_major)

        a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        self.num_tma_load_bytes = cute.size_in_bytes(self.io_dtype, a_smem) + cute.size_in_bytes(
            self.io_dtype, b_smem
        )
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_a,
            tma_atom_b,
            tma_b,
            low,
            inj,
            m,
            ss_ptr.toint(),
            rstd_ptr.toint(),
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.epi_tile,
        ).launch(
            grid=[ks, self.n_tiles, (m + self.tm - 1) // self.tm],
            block=[self.threads_per_cta, 1, 1],
            cluster=[ks, 1, 1],
            stream=stream,
            use_pdl=_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        mLow: cute.Tensor,
        mInj: cute.Tensor,
        m: cutlass.Int32,
        ss_base: cutlass.Int64,
        rstd_base: cutlass.Int64,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # The consumer (the up projection, launched with programmatic dependent launch)
        # may start at once: it streams its own static weight, then waits for this grid.
        cute.arch.griddepcontrol_launch_dependents()
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        kr = bidx  # K slice == rank in the (KS, 1, 1) cluster
        nt = bidy  # column tile
        mt = bidz  # M tile of `tm` rows
        st = cutlass.Int64(0)
        if cutlass.const_expr(self.stamp):
            st = ss_base + cutlass.Int64((bidz * self.n_tiles + bidy) * self.ks + bidx) * 256
            if tidx == 32 * self.tma_warp_id:
                _stamp(st)
                _stamp_smid(st + 15 * 16)

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            recv_mbar: cutlass.Int64
            ss_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ab_producer, ab_consumer = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, len(self.epilogue_warp_id)
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        rmb = cutlass.Int32(0)
        if cutlass.const_expr(self.push):
            rmb = cutlass.Int32(storage.recv_mbar.ptr.toint())
            if tidx == 0:
                _mbar_init_tx(rmb, 1, self.tm * self.p_stride * 4)
            # Phase 1 of the cluster barrier: every peer's receive mbarrier is initialized.
            cute.arch.cluster_arrive_relaxed()
        ssmb = cutlass.Int32(0)
        ss_nv = cutlass.Int32(0)
        if cutlass.const_expr(self.ss_tma):
            # The CTA's rows [mt tm + kr R, +R) of `ss` (R C units fp32 each, contiguous), clamped to m.
            ssmb = cutlass.Int32(storage.ss_mbar.ptr.toint())
            ss_nv = cutlass.min(m - (mt * self.tm + kr * (self.tm // self.ks)), self.tm // self.ks)
            if ss_nv < 0:
                ss_nv = cutlass.Int32(0)
            if tidx == 0:
                _mbar_init_tx(ssmb, 1, ss_nv * (self.hc * self.ss[0] * 4))

        sA = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        sP = smem.allocate_tensor(
            element_type=self.acc_dtype,
            layout=cute.make_layout((self.tm, self.bn), stride=(self.p_stride, 1)),
            byte_alignment=128 if self.push else 16,
        )
        rcv = cutlass.Int32(0)
        if cutlass.const_expr(self.push):
            sRv = smem.allocate_tensor(
                element_type=self.acc_dtype,
                layout=cute.make_layout((self.tm * self.p_stride,)),
                byte_alignment=128,
            )
            rcv = cutlass.Int32(sRv.iterator.toint())
        r_base = cutlass.Int32(0)
        if cutlass.const_expr(self.ss is not None):
            # This CTA's stream's rstd, one fp32 an activation row of the tile.
            sR = smem.allocate_tensor(
                element_type=self.acc_dtype, layout=cute.make_layout((128,)), byte_alignment=16
            )
            r_base = cutlass.Int32(sR.iterator.toint())

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        k0 = kr * self.k_tiles

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        if warp_idx == self.tma_warp_id:
            if cutlass.const_expr(self.stamp):
                if tidx == 32 * self.tma_warp_id:
                    _stamp(st + 1 * 16)
            tAgA_slice = tAgA[(None, mt, None, 0)]
            tBgB_slice = tBgB[(None, nt, None, 0)]
            ab_producer.reset()
            # The weight does not depend on the previous kernel: the first stages' weight
            # tiles stream before the grid-dependency wait (programmatic dependent
            # launch), the normed rows -- the previous kernel's output -- after it.
            pre = []
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = ab_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_b,
                    tBgB_slice[(None, k0 + kk)],
                    tBsB[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
                pre.append(handle)
            if cutlass.const_expr(self.stamp):
                if tidx == 32 * self.tma_warp_id:
                    _stamp(st + 2 * 16)
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.ss_tma):
                assert (self.tm // self.ks) * self.hc * self.ss[0] * 4 <= self.tm * self.p_stride * 4
                if (tidx == 32 * self.tma_warp_id) & (ss_nv > 0):
                    _bulk_g2s(cutlass.Int32(sP.iterator.toint()),
                              ss_base + cutlass.Int64(mt * self.tm + kr * (self.tm // self.ks)) * (self.hc * self.ss[0] * 4),
                              ss_nv * (self.hc * self.ss[0] * 4), ssmb)
            if cutlass.const_expr(self.stamp):
                if tidx == 32 * self.tma_warp_id:
                    _stamp(st + 3 * 16)
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = pre[kk]
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k0 + kk)],
                    tAsA[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
            for k_tile in cutlass.range(self.n_pre, self.k_tiles, 1, unroll=1):
                handle = ab_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k0 + k_tile)],
                    tAsA[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
                cute.copy(
                    tma_atom_b,
                    tBgB_slice[(None, k0 + k_tile)],
                    tBsB[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
            if cutlass.const_expr(self.stamp):
                if tidx == 32 * self.tma_warp_id:
                    _stamp(st + 4 * 16)
            ab_producer.tail()

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
            ab_consumer.reset()
            peek = ab_consumer.try_wait()
            acc_pipeline.producer_acquire(acc_producer_state)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_tile in cutlass.range(0, self.k_tiles, 1, unroll=1):
                handle = ab_consumer.wait_and_advance(peek)
                if cutlass.const_expr(self.stamp):
                    if (k_tile == 0) & (tidx == 32 * self.mma_warp_id):
                        _stamp(st + 5 * 16)
                num_kblocks = cute.size(tCrA, mode=[2])
                for kb in cutlass.range(num_kblocks, unroll_full=True):
                    kcrd = (None, None, kb, handle.index)
                    cute.gemm(tiled_mma, tCtAcc, tCrA[kcrd], tCrB[kcrd], tCtAcc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                handle.release()
                peek = cutlass.Boolean(1)
                if handle.count + 1 < self.k_tiles:
                    peek = ab_consumer.try_wait()
            acc_pipeline.producer_commit(acc_producer_state)
            if cutlass.const_expr(self.stamp):
                if tidx == 32 * self.mma_warp_id:
                    _stamp(st + 6 * 16)
            acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            copy_atom_t2r = utils.sm100.get_tmem_load_op(
                self.cta_tile_shape_mnk,
                utils.LayoutEnum.ROW_MAJOR,
                self.acc_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            tTR_sP = thr_copy_t2r.partition_D(cute.flat_divide(sP, epi_tile))
            frag_shape = tTR_sP[(None, None, None, 0, 0)].shape
            tTR_rAcc = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
            tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
            tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
            if cutlass.const_expr(self.ss is not None and self.push):
                # HC3 push ss: this CTA reduces rows [kr R, (kr + 1) R) of the tile; thread p < R C forms
                # rstd[row kr R + p // C, stream p % C] in the pull form's order and keeps it in shared memory.
                cute.arch.griddepcontrol_wait()
                units, _, eps, hidden_hex = self.ss
                r_rows: cutlass.Constexpr = self.tm // self.ks
                rr = tidx // self.hc
                sidx = tidx - rr * self.hc
                arow = mt * self.tm + kr * r_rows + rr
                if cutlass.const_expr(self.ss_lanes == 1):
                    rv = cutlass.Float32(0.0)
                    if (arow < m) & (tidx < r_rows * self.hc):
                        sb = ss_base + (cutlass.Int64(arow) * self.hc + cutlass.Int64(sidx)) * (units * 4)
                        tot = cutlass.Float32(0.0)
                        for t4 in cutlass.range_constexpr(units // 4):
                            v4 = _ldg_v4f(sb + t4 * 16)
                            tot = _add_rn(tot, _add_rn(_add_rn(v4[0], v4[1]), _add_rn(v4[2], v4[3])))
                        rv = _rstd(tot, cutlass.Float32(eps), hidden_hex)
                        if nt == 0:
                            _stg_f32(rstd_base + (cutlass.Int64(arow) * self.hc + cutlass.Int64(sidx)) * 4, rv)
                    if tidx < r_rows * self.hc:
                        _sts_f32(r_base + tidx * 4, rv)
                else:
                    # L lanes a (row, stream): lane q sums units [q U/L, (q+1) U/L) in one batch of loads, then a
                    # butterfly add (all 128 epilogue lanes shuffle; rows past m and spare lanes carry 0).
                    s_nl: cutlass.Constexpr = self.ss_lanes
                    s_per: cutlass.Constexpr = units // 4 // self.ss_lanes
                    s_pair = tidx // s_nl
                    s_q = tidx - s_pair * s_nl
                    s_rr = s_pair // self.hc
                    s_sidx = s_pair - s_rr * self.hc
                    s_arow = mt * self.tm + kr * r_rows + s_rr
                    s_tot = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.ss_tma):
                        _mbar_wait0(ssmb)
                    if (s_arow < m) & (s_pair < r_rows * self.hc):
                        if cutlass.const_expr(self.ss_tma):
                            s_sa = (cutlass.Int32(sP.iterator.toint()) + s_pair * (units * 4) + s_q * (s_per * 16))
                            s_v4s = [_lds_v4f(s_sa + t4 * 16) for t4 in range(s_per)]
                        else:
                            s_sb = (ss_base + (cutlass.Int64(s_arow) * self.hc + cutlass.Int64(s_sidx)) * (units * 4)
                                    + cutlass.Int64(s_q) * (s_per * 16))
                            s_v4s = [_ldg_v4f(s_sb + t4 * 16) for t4 in range(s_per)]
                        for t4 in cutlass.range_constexpr(s_per):
                            s_tot = _add_rn(s_tot, _add_rn(_add_rn(s_v4s[t4][0], s_v4s[t4][1]),
                                                           _add_rn(s_v4s[t4][2], s_v4s[t4][3])))
                    for s_sh in cutlass.range_constexpr(s_nl.bit_length() - 1):
                        s_tot = _add_rn(s_tot, _shfl_bfly_f32(s_tot, 1 << s_sh))
                    s_rv = cutlass.Float32(0.0)
                    if (s_arow < m) & (s_pair < r_rows * self.hc):
                        s_rv = _rstd(s_tot, cutlass.Float32(eps), hidden_hex)
                        if (nt == 0) & (s_q == 0):
                            _stg_f32(rstd_base + (cutlass.Int64(s_arow) * self.hc + cutlass.Int64(s_sidx)) * 4, s_rv)
                    if (s_pair < r_rows * self.hc) & (s_q == 0):
                        _sts_f32(r_base + s_pair * 4, s_rv)
                    if cutlass.const_expr(self.ss_tma):
                        # Every lane's sP reads are done before any partial overwrites sP.
                        cute.arch.barrier(barrier_id=self.epilog_sync_bar_id,
                                          number_of_threads=32 * len(self.epilogue_warp_id))
            if cutlass.const_expr(self.ss is not None and not self.push):
                # Deferred rstd: this CTA's K slice lies in one stream; its epilogue threads
                # form that stream's rstd of the tile's rows from the producer's partial sums
                # of squares (read after the grid-dependency wait: the producer wrote them),
                # one row a thread, in a fixed order: ((v0 + v1) + (v2 + v3)) a 16-byte
                # vector, the vectors in unit order. The cluster reduce reads them.
                cute.arch.griddepcontrol_wait()
                units, _, eps, hidden_hex = self.ss
                q_ss: cutlass.Constexpr = self.ks // self.hc
                arow = mt * self.tm + tidx
                rv = cutlass.Float32(0.0)
                if (arow < m) & (tidx < self.tm):
                    sb = ss_base + (cutlass.Int64(arow) * self.hc + cutlass.Int64(kr // q_ss)) * (
                        units * 4
                    )
                    tot = cutlass.Float32(0.0)
                    for t4 in cutlass.range_constexpr(units // 4):
                        v4 = _ldg_v4f(sb + t4 * 16)
                        tot = _add_rn(tot, _add_rn(_add_rn(v4[0], v4[1]), _add_rn(v4[2], v4[3])))
                    rv = _rstd(tot, cutlass.Float32(eps), hidden_hex)
                    if (nt == 0) & (kr % q_ss == 0):
                        # One CTA a (row tile, stream) hands the rstd to the up projection.
                        _stg_f32(
                            rstd_base
                            + (cutlass.Int64(arow) * self.hc + cutlass.Int64(kr // q_ss)) * 4,
                            rv,
                        )
                if tidx < 128:
                    _sts_f32(r_base + tidx * 4, rv)
            acc_pipeline.consumer_wait(acc_consumer_state)
            if cutlass.const_expr(self.stamp):
                if tidx == 0:
                    _stamp(st + 7 * 16)
            for sub in cutlass.range_constexpr(self.bn // self.epi_cols):
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                cute.autovec_copy(tTR_rAcc, tTR_sP[(None, None, None, 0, sub)])
            if cutlass.const_expr(self.push):
                _fence_proxy_async_smem()
            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_consumer_state)
            acc_consumer_state.advance()

            cute.arch.barrier(
                barrier_id=self.epilog_sync_bar_id,
                number_of_threads=32 * len(self.epilogue_warp_id),
            )
            if cutlass.const_expr(self.stamp):
                if tidx == 0:
                    _stamp(st + 8 * 16)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        if cutlass.const_expr(self.push):
            self._push_reduce(tidx, kr, nt, mt, m, mLow, mInj, rmb, rcv, cutlass.Int32(sP.iterator.toint()), st, r_base)
        else:
            # Release / acquire at cluster scope, every thread of every CTA: after it, each
            # CTA reads all `KS` partials of its column tile out of its peers' shared memory.
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if cutlass.const_expr(self.stamp):
                if tidx == 0:
                    _stamp(st + 9 * 16)

            # This CTA's share of the tile's `rows * BN` outputs (`rows` of this M tile),
            # all 6 warps. Every load is issued before any sum (predicated on the thread's share,
            # indices clamped in bounds, so no branch separates them); the `KS` partials are summed
            # in slice order (deterministic).
            row0 = mt * self.tm
            total = cutlass.min(m - row0, self.tm) * self.bn
            per = (total + self.ks - 1) // self.ks
            base = kr * per
            nthr = self.threads_per_cta
            vals = cute.make_rmem_tensor((self.red_iters * self.ks,), self.acc_dtype)
            p_base = cutlass.Int32(sP.iterator.toint())
            peers = [_mapa(p_base, j) for j in range(self.ks)]
            if cutlass.const_expr(self.ss is not None):
                # Stream s's rstd sits in the shared memory of its first K slice.
                rs = cute.make_rmem_tensor((self.red_iters * self.hc,), self.acc_dtype)
                rpeers = [_mapa(r_base, s * (self.ks // self.hc)) for s in range(self.hc)]
            for it in cutlass.range_constexpr(self.red_iters):
                fs = cutlass.min(base + tidx + it * nthr, total - 1)
                row = fs // self.bn
                col = fs - row * self.bn
                off = (row * self.p_stride + col) * 4
                # Only the loads of a step this thread sums (the sum's own condition): every load is
                # consumed before the exit barrier, so none is in flight when the peers exit.
                live = cutlass.Int32(0)
                if tidx + it * nthr < per and base + tidx + it * nthr < total:
                    live = cutlass.Int32(1)
                for j in cutlass.range_constexpr(self.ks):
                    vals[it * self.ks + j] = _ld_dsmem_f32_if(peers[j] + off, live)
                if cutlass.const_expr(self.ss is not None):
                    for s in cutlass.range_constexpr(self.hc):
                        rs[it * self.hc + s] = _ld_dsmem_f32_if(rpeers[s] + row * 4, live)
            if cutlass.const_expr(self.stamp):
                if tidx == 0:
                    _stamp(st + 10 * 16)
            inv_hc = cutlass.Float32(1.0 / self.hc)
            for it in cutlass.range_constexpr(self.red_iters):
                local = tidx + it * nthr
                f = base + local
                if local < per and f < total:
                    row = f // self.bn
                    col = f - row * self.bn
                    n = nt * self.bn + col
                    acc = vals[it * self.ks]
                    if cutlass.const_expr(self.ss is None):
                        for j in cutlass.range_constexpr(1, self.ks):
                            acc = acc + vals[it * self.ks + j]
                    else:
                        # A stream's slices in slice order, times the stream's rstd, the streams
                        # in order (fp32, explicit rounding: no contraction).
                        qs: cutlass.Constexpr = self.ks // self.hc
                        for s in cutlass.range_constexpr(self.hc):
                            part = vals[it * self.ks + s * qs]
                            for j in cutlass.range_constexpr(1, qs):
                                part = _add_rn(part, vals[it * self.ks + s * qs + j])
                            term = _mul_rn(part, rs[it * self.hc + s])
                            if cutlass.const_expr(s == 0):
                                acc = term
                            else:
                                acc = _add_rn(acc, term)
                    z = acc * inv_hc
                    sg = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-z))
                    if n < self.rank:
                        mLow[(row0 + row, n)] = (z * sg).to(self.io_dtype)
                    if cutlass.const_expr(self.with_inject):
                        if n >= self.rank and n < self.rank + self.hc:
                            if cutlass.const_expr(self.inject_logit):
                                mInj[(row0 + row, n - self.rank)] = z.to(self.io_dtype)
                            else:
                                mInj[(row0 + row, n - self.rank)] = (cutlass.Float32(2.0) * sg).to(
                                    self.io_dtype
                                )

            # No CTA may exit (releasing its shared memory) while a peer still reads it. A relaxed
            # arrive suffices because a thread arrives only after summing every load it issued; a
            # load issued but never summed would still be in flight here, and a peer could exit under
            # it (CUDBG_EXCEPTION_CLUSTER_BLOCK_NOT_PRESENT).
            if cutlass.const_expr(self.stamp):
                if tidx == 0:
                    _stamp(st + 11 * 16)
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
            if cutlass.const_expr(self.stamp):
                if tidx == 0:
                    _stamp(st + 12 * 16)

    @cute.jit
    def _push_reduce(self, tidx, kr, nt, mt, m, mLow, mInj, rmb, rcv, pb, st, r_base):
        R: cutlass.Constexpr = self.tm // self.ks
        row_b: cutlass.Constexpr = self.p_stride * 4
        chunk: cutlass.Constexpr = R * self.p_stride * 4
        # Every thread: peers' receive mbarriers are initialized (phase 1 completes long before this).
        cute.arch.cluster_wait()
        if cutlass.const_expr(self.stamp):
            if tidx == 0:
                _stamp(st + 9 * 16)
        if tidx == 0:
            # The epilogue warps fenced their partial stores (async proxy) before their named barrier.
            for j in cutlass.range_constexpr(self.ks):
                _bulk_s2c(_mapa(rcv + kr * chunk, j), pb + j * chunk, chunk, _mapa(rmb, j))
        _mbar_wait0(rmb)
        # Phase 2 arrive: every slice this CTA receives has landed. The wait at exit then also covers the
        # bulk copies that read this CTA's partial (each lands in a peer that arrived after it).
        cute.arch.cluster_arrive_relaxed()
        if cutlass.const_expr(self.ss is not None):
            # The epilogue threads' rstd stores are visible to every thread of the CTA.
            cute.arch.barrier(barrier_id=3, number_of_threads=self.threads_per_cta)
        if cutlass.const_expr(self.stamp):
            if tidx == 0:
                _stamp(st + 10 * 16)
        row0 = mt * self.tm
        inv_hc = cutlass.Float32(1.0 / self.hc)
        per: cutlass.Constexpr = R * self.bn
        for it in cutlass.range_constexpr((per + self.threads_per_cta - 1) // self.threads_per_cta):
            f = tidx + it * self.threads_per_cta
            rr = f // self.bn
            col = f - rr * self.bn
            row = kr * R + rr
            if f < per and row0 + row < m:
                n = nt * self.bn + col
                off = rcv + rr * row_b + col * 4
                vals = [_lds_f32(off + j * chunk) for j in range(self.ks)]
                acc = vals[0]
                if cutlass.const_expr(self.ss is None):
                    for j in cutlass.range_constexpr(1, self.ks):
                        acc = acc + vals[j]
                else:
                    # The pull ss form's order: a stream's slices in slice order, times its rstd, streams in order.
                    qs: cutlass.Constexpr = self.ks // self.hc
                    for s in cutlass.range_constexpr(self.hc):
                        part = vals[s * qs]
                        for j in cutlass.range_constexpr(1, qs):
                            part = _add_rn(part, vals[s * qs + j])
                        term = _mul_rn(part, _lds_f32(r_base + (rr * self.hc + s) * 4))
                        if cutlass.const_expr(s == 0):
                            acc = term
                        else:
                            acc = _add_rn(acc, term)
                z = acc * inv_hc
                sg = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-z))
                if n < self.rank:
                    mLow[(row0 + row, n)] = (z * sg).to(self.io_dtype)
                if cutlass.const_expr(self.with_inject):
                    if n >= self.rank and n < self.rank + self.hc:
                        if cutlass.const_expr(self.inject_logit):
                            mInj[(row0 + row, n - self.rank)] = z.to(self.io_dtype)
                        else:
                            mInj[(row0 + row, n - self.rank)] = (cutlass.Float32(2.0) * sg).to(
                                self.io_dtype
                            )
        if cutlass.const_expr(self.stamp):
            if tidx == 0:
                _stamp(st + 11 * 16)
        cute.arch.cluster_wait()
        if cutlass.const_expr(self.stamp):
            if tidx == 0:
                _stamp(st + 12 * 16)

class HcDecodeTcFirstRowsNKernel:
    """`HcDecodeTcFirstKernel` with the operand roles swapped ("rows on N").
    The WEIGHT rows ride the MMA M tile (`tm` weight rows a CTA, one grid-z tile per `tm`
    of the `n_cols` real rows) and the normed ROWS ride the MMA N (`bn` >= the row count,
    a multiple of 16; TMA zero-fills the rows past `m`), so the tile follows the row count
    in 16-row steps where tcgen05 has no M between 64 and 128. The K slices, the order in
    which a slice's K tiles are accumulated and the order in which the `ks` partials are
    summed are the other kernel's: `low` / `inject` are bitwise its outputs (GB300 micro,
    12 checkpoint sites, 65..96 rows). The weight (static) streams before the
    grid-dependency wait, the normed rows after it, as there. Text below: the other
    kernel's, with `A` / `B` read as swapped.

    `low[t, n] = silu(L[t, n] / C)` for `n < R` and, with `with_inject`,
    `inject[t, j] = 2 * sigmoid(L[t, R + j] / C)`, where `L = A @ B^T`,
    `A = normed [T, K]`, `B = weight rows [0, n_cols)` of `[>= n_cols, K]`.

    Compile-time: `bn` (MMA N, a multiple of 16), `ks` (K split = cluster
    size), `hc`, `rank`, `n_cols`, `k`, `with_inject`, `tm` (the M tile, 128 or 64
    rows). Runtime: the row count (one grid-z M tile per `tm` rows) and the pointers.
    """

    def __init__(self, bn, ks, hc, rank, n_cols, k, with_inject, epi_cols=16, tm=128, ss=None, inject_logit=False):
        self.inject_logit = inject_logit  # L49: write the injection as its logit z
        assert tm in (64, 128)
        self.tm = tm
        # The deferred-rstd form (module docstring): `(units, hidden, eps)`, or None.
        self.ss = _ss_config(ss, ks, hc, k)
        assert self.ss is None or (with_inject and bn <= 128), "ss: with the injection"
        assert bn % epi_cols == 0 and bn % 16 == 0 and 16 <= bn <= 256
        assert k % (64 * ks) == 0, "K must split into 64-wide tiles per CTA"
        self.bn, self.ks, self.hc, self.rank, self.n_cols, self.k = bn, ks, hc, rank, n_cols, k
        self.with_inject = with_inject
        self.n_tiles = 1  # rows-on-N: one N tile holds every normed row (bn >= rows)
        self.m_tiles = (n_cols + tm - 1) // tm  # M tiles over the weight rows
        self.acc_dtype = cutlass.Float32
        self.io_dtype = cutlass.BFloat16
        self.mma_tiler = (tm, bn, 1)
        self.epi_cols = epi_cols
        self.cta_group = tcgen05.CtaGroup.ONE
        # The MMA itself is single-CTA: no multicast; the launch cluster is along K only.
        self.cluster_shape_mn = (1, 1)
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.num_acc_stage = 1
        # Flat elements of one column tile each CTA reduces, at most, per epilogue thread.
        per_cta = (tm * bn + ks - 1) // ks
        self.red_iters = (per_cta + self.threads_per_cta - 1) // self.threads_per_cta

    def _setup(self, a_major, b_major):
        tiled_mma = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype, a_major, b_major, self.acc_dtype, self.cta_group, self.mma_tiler[:2]
        )
        inst_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (self.mma_tiler[0], self.mma_tiler[1], inst_k * 4)
        self.cta_tile_shape_mnk = self.mma_tiler
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.epi_tile = (self.mma_tiler[0], self.epi_cols)
        a_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.io_dtype, 1)
        b_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.io_dtype, 1)
        ab_bytes = cute.size_in_bytes(self.io_dtype, a_one) + cute.size_in_bytes(
            self.io_dtype, b_one
        )
        smem_capacity = utils.get_smem_capacity_in_bytes()
        self.k_tiles = self.k // self.mma_tiler[2] // self.ks
        # The fp32 partial, one padded row per accumulator row (conflict-free row stores).
        self.p_stride = self.bn + 1
        p_bytes = self.tm * self.p_stride * 4 + (1024 if self.ss is not None else 0)
        self.num_ab_stage = max(2, min(self.k_tiles, (smem_capacity - 2048 - p_bytes) // ab_bytes))
        self.n_pre = min(self.num_ab_stage, self.k_tiles)
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
        self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(acc_fake, arch="sm_100")
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        m: cutlass.Int32,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        low_t: cute.Tensor,
        inj_ptr: cute.Pointer,
        ss_ptr: cute.Pointer,
        rstd_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        k, ks = self.k, self.ks
        # rows-on-N: A (the MMA M operand) is the WEIGHT, B (the N operand) the normed rows.
        a = cute.make_tensor(b_ptr, cute.make_layout((self.n_cols, k, 1), stride=(k, 1, 0)))
        b = cute.make_tensor(a_ptr, cute.make_layout((m, k, 1), stride=(k, 1, 0)))
        # `low` arrives as a tensor (the TVM-FFI entry takes its stream from a GPU tensor).
        low = cute.make_tensor(
            low_t.iterator, cute.make_layout((m, self.rank), stride=(self.rank, 1))
        )
        inj = cute.make_tensor(inj_ptr, cute.make_layout((m, self.hc), stride=(self.hc, 1)))
        k_major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = self._setup(k_major, k_major)

        a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        self.num_tma_load_bytes = cute.size_in_bytes(self.io_dtype, a_smem) + cute.size_in_bytes(
            self.io_dtype, b_smem
        )
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_a,
            tma_atom_b,
            tma_b,
            low,
            inj,
            m,
            ss_ptr.toint(),
            rstd_ptr.toint(),
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.epi_tile,
        ).launch(
            grid=[ks, 1, self.m_tiles],
            block=[self.threads_per_cta, 1, 1],
            cluster=[ks, 1, 1],
            stream=stream,
            use_pdl=_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        mLow: cute.Tensor,
        mInj: cute.Tensor,
        m: cutlass.Int32,
        ss_base: cutlass.Int64,
        rstd_base: cutlass.Int64,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # The consumer (the up projection, launched with programmatic dependent launch)
        # may start at once: it streams its own static weight, then waits for this grid.
        cute.arch.griddepcontrol_launch_dependents()
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        kr = bidx  # K slice == rank in the (KS, 1, 1) cluster
        nt = bidy  # column tile
        mt = bidz  # M tile of `tm` rows

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ab_producer, ab_consumer = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, len(self.epilogue_warp_id)
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sA = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        sP = smem.allocate_tensor(
            element_type=self.acc_dtype,
            layout=cute.make_layout((self.tm, self.bn), stride=(self.p_stride, 1)),
            byte_alignment=16,
        )
        r_base = cutlass.Int32(0)
        if cutlass.const_expr(self.ss is not None):
            # This CTA's stream's rstd, one fp32 an activation row of the tile.
            sR = smem.allocate_tensor(
                element_type=self.acc_dtype, layout=cute.make_layout((128,)), byte_alignment=16
            )
            r_base = cutlass.Int32(sR.iterator.toint())

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        k0 = kr * self.k_tiles

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        if warp_idx == self.tma_warp_id:
            tAgA_slice = tAgA[(None, mt, None, 0)]
            tBgB_slice = tBgB[(None, nt, None, 0)]
            ab_producer.reset()
            # The weight does not depend on the previous kernel: the first stages' weight
            # tiles stream before the grid-dependency wait (programmatic dependent
            # launch), the normed rows -- the previous kernel's output -- after it.
            pre = []
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = ab_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k0 + kk)],
                    tAsA[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
                pre.append(handle)
            cute.arch.griddepcontrol_wait()
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = pre[kk]
                cute.copy(
                    tma_atom_b,
                    tBgB_slice[(None, k0 + kk)],
                    tBsB[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
            for k_tile in cutlass.range(self.n_pre, self.k_tiles, 1, unroll=1):
                handle = ab_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_a,
                    tAgA_slice[(None, k0 + k_tile)],
                    tAsA[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
                cute.copy(
                    tma_atom_b,
                    tBgB_slice[(None, k0 + k_tile)],
                    tBsB[(None, handle.index)],
                    tma_bar_ptr=handle.barrier,
                )
            ab_producer.tail()

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
            ab_consumer.reset()
            peek = ab_consumer.try_wait()
            acc_pipeline.producer_acquire(acc_producer_state)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_tile in cutlass.range(0, self.k_tiles, 1, unroll=1):
                handle = ab_consumer.wait_and_advance(peek)
                num_kblocks = cute.size(tCrA, mode=[2])
                for kb in cutlass.range(num_kblocks, unroll_full=True):
                    kcrd = (None, None, kb, handle.index)
                    cute.gemm(tiled_mma, tCtAcc, tCrA[kcrd], tCrB[kcrd], tCtAcc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                handle.release()
                peek = cutlass.Boolean(1)
                if handle.count + 1 < self.k_tiles:
                    peek = ab_consumer.try_wait()
            acc_pipeline.producer_commit(acc_producer_state)
            acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            copy_atom_t2r = utils.sm100.get_tmem_load_op(
                self.cta_tile_shape_mnk,
                utils.LayoutEnum.ROW_MAJOR,
                self.acc_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            tTR_sP = thr_copy_t2r.partition_D(cute.flat_divide(sP, epi_tile))
            frag_shape = tTR_sP[(None, None, None, 0, 0)].shape
            tTR_rAcc = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
            tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
            tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
            if cutlass.const_expr(self.ss is not None):
                # Deferred rstd: this CTA's K slice lies in one stream; its epilogue threads
                # form that stream's rstd of the tile's rows from the producer's partial sums
                # of squares (read after the grid-dependency wait: the producer wrote them),
                # one row a thread, in a fixed order: ((v0 + v1) + (v2 + v3)) a 16-byte
                # vector, the vectors in unit order. The cluster reduce reads them.
                cute.arch.griddepcontrol_wait()
                units, _, eps, hidden_hex = self.ss
                q_ss: cutlass.Constexpr = self.ks // self.hc
                arow = tidx
                rv = cutlass.Float32(0.0)
                if (arow < m) & (tidx < self.bn):
                    sb = ss_base + (cutlass.Int64(arow) * self.hc + cutlass.Int64(kr // q_ss)) * (
                        units * 4
                    )
                    tot = cutlass.Float32(0.0)
                    for t4 in cutlass.range_constexpr(units // 4):
                        v4 = _ldg_v4f(sb + t4 * 16)
                        tot = _add_rn(tot, _add_rn(_add_rn(v4[0], v4[1]), _add_rn(v4[2], v4[3])))
                    rv = _rstd(tot, cutlass.Float32(eps), hidden_hex)
                    if (mt == 0) & (kr % q_ss == 0):
                        # One CTA a (row tile, stream) hands the rstd to the up projection.
                        _stg_f32(
                            rstd_base
                            + (cutlass.Int64(arow) * self.hc + cutlass.Int64(kr // q_ss)) * 4,
                            rv,
                        )
                if tidx < 128:
                    _sts_f32(r_base + tidx * 4, rv)
            acc_pipeline.consumer_wait(acc_consumer_state)
            for sub in cutlass.range_constexpr(self.bn // self.epi_cols):
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                cute.autovec_copy(tTR_rAcc, tTR_sP[(None, None, None, 0, sub)])
            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_consumer_state)
            acc_consumer_state.advance()

            cute.arch.barrier(
                barrier_id=self.epilog_sync_bar_id,
                number_of_threads=32 * len(self.epilogue_warp_id),
            )
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        # Release / acquire at cluster scope, every thread of every CTA: after it, each
        # CTA reads all `KS` partials of its column tile out of its peers' shared memory.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

        # This CTA's share of the tile's `rows * BN` outputs (`rows` of this M tile),
        # all 6 warps. Every load is issued before any sum (predicated on the thread's share,
        # indices clamped in bounds, so no branch separates them); the `KS` partials are summed
        # in slice order (deterministic).
        row0 = mt * self.tm
        total = cutlass.min(cutlass.Int32(self.n_cols) - row0, self.tm) * self.bn
        per = (total + self.ks - 1) // self.ks
        base = kr * per
        nthr = self.threads_per_cta
        vals = cute.make_rmem_tensor((self.red_iters * self.ks,), self.acc_dtype)
        p_base = cutlass.Int32(sP.iterator.toint())
        peers = [_mapa(p_base, j) for j in range(self.ks)]
        if cutlass.const_expr(self.ss is not None):
            # Stream s's rstd sits in the shared memory of its first K slice.
            rs = cute.make_rmem_tensor((self.red_iters * self.hc,), self.acc_dtype)
            rpeers = [_mapa(r_base, s * (self.ks // self.hc)) for s in range(self.hc)]
        for it in cutlass.range_constexpr(self.red_iters):
            fs = cutlass.min(base + tidx + it * nthr, total - 1)
            row = fs // self.bn
            col = fs - row * self.bn
            off = (row * self.p_stride + col) * 4
            # Only the loads of a step this thread sums (the sum's own condition): every load is
            # consumed before the exit barrier, so none is in flight when the peers exit.
            live = cutlass.Int32(0)
            if tidx + it * nthr < per and base + tidx + it * nthr < total:
                live = cutlass.Int32(1)
            for j in cutlass.range_constexpr(self.ks):
                vals[it * self.ks + j] = _ld_dsmem_f32_if(peers[j] + off, live)
            if cutlass.const_expr(self.ss is not None):
                for s in cutlass.range_constexpr(self.hc):
                    rs[it * self.hc + s] = _ld_dsmem_f32_if(rpeers[s] + col * 4, live)
        inv_hc = cutlass.Float32(1.0 / self.hc)
        for it in cutlass.range_constexpr(self.red_iters):
            local = tidx + it * nthr
            f = base + local
            if local < per and f < total:
                row = f // self.bn
                col = f - row * self.bn
                n = row0 + row  # rows-on-N: the weight row; `col` is the normed row
                acc = vals[it * self.ks]
                if cutlass.const_expr(self.ss is None):
                    for j in cutlass.range_constexpr(1, self.ks):
                        acc = acc + vals[it * self.ks + j]
                else:
                    # A stream's slices in slice order, times the stream's rstd, the streams
                    # in order (fp32, explicit rounding: no contraction).
                    qs: cutlass.Constexpr = self.ks // self.hc
                    for s in cutlass.range_constexpr(self.hc):
                        part = vals[it * self.ks + s * qs]
                        for j in cutlass.range_constexpr(1, qs):
                            part = _add_rn(part, vals[it * self.ks + s * qs + j])
                        term = _mul_rn(part, rs[it * self.hc + s])
                        if cutlass.const_expr(s == 0):
                            acc = term
                        else:
                            acc = _add_rn(acc, term)
                z = acc * inv_hc
                sg = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-z))
                if n < self.rank and col < m:
                    mLow[(col, n)] = (z * sg).to(self.io_dtype)
                if cutlass.const_expr(self.with_inject):
                    if n >= self.rank and n < self.rank + self.hc and col < m:
                        if cutlass.const_expr(self.inject_logit):
                            mInj[(col, n - self.rank)] = z.to(self.io_dtype)
                        else:
                            mInj[(col, n - self.rank)] = (cutlass.Float32(2.0) * sg).to(self.io_dtype)

        # No CTA may exit (releasing its shared memory) while a peer still reads it. A relaxed
        # arrive suffices because a thread arrives only after summing every load it issued; a
        # load issued but never summed would still be in flight here, and a peer could exit under
        # it (CUDBG_EXCEPTION_CLUSTER_BLOCK_NOT_PRESENT).
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()


_COMPILED: dict = {}


def _launcher(bn, ks, hc, rank, n_cols, k, with_inject, ptrs, tm=128):
    """Compile once per static configuration; the row count is a runtime argument
    and the TVM-FFI entry launches on the caller's current stream (graph-capturable).
    `ptrs` is `(normed, weight, low tensor, inject)`. `tm`: the M tile in rows."""
    key = (bn, ks, hc, rank, n_cols, k, with_inject, tm)
    fn = _COMPILED.get(key)
    if fn is None:
        kern = HcDecodeTcFirstKernel(bn, ks, hc, rank, n_cols, k, with_inject, tm=tm)
        gmem = cute.AddressSpace.gmem
        cptrs = [
            make_ptr(cutlass.BFloat16, ptrs[0], gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[1], gmem, assumed_align=16),
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.BFloat16, ptrs[3], gmem, assumed_align=2),
            # The deferred-rstd form's `ss` / `rstd`: never read by the plain kernel.
            make_ptr(cutlass.Float32, ptrs[1], gmem, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[1], gmem, assumed_align=16),
        ]
        fn = cute.compile(
            kern,
            MAX_ROWS,
            *cptrs,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


def hc_decode_tc_first(normed, first, rank, hc_count, with_inject, bn, ks, tm=128):
    """Launch with an explicit tile (`bn` columns, `ks`-way K split, `tm`-row M tile).
    `first` is the `[K, >= n_cols]` transposed view of the row-major weight, as
    `cublas_mm(normed, first)` takes it. Returns `(low, inject)`."""
    rows, k = normed.shape
    n_cols = rank + (hc_count if with_inject else 0)
    dev, dt = normed.device, normed.dtype
    low = torch.empty((rows, rank), dtype=dt, device=dev)
    inject = torch.empty((rows, hc_count), dtype=dt, device=dev) if with_inject else None
    if rows > 0:
        ptrs = (
            normed.data_ptr(),
            first.data_ptr(),
            low,
            (inject if with_inject else low).data_ptr(),
        )
        _launcher(bn, ks, hc_count, rank, n_cols, k, with_inject, ptrs, tm)(
            rows, *ptrs, ptrs[1], ptrs[1]
        )
    return low, inject


#: Rows-on-N plan: `(KS, weight rows a CTA)`. 16-way K split (the 128-row tile's, so the
#: outputs are bitwise), 64 weight rows a CTA: 6 M tiles over the 324 real rows = 96 CTAs.
#: GB300 micro, us a site against the 128-row tile: -0.55 to -0.60 at 65..80 rows (MMA N
#: 80), -0.14 to -0.23 at 81..96 (N 96), slower from 97 rows.
ROWSN_PLAN = (16, 64)
#: Rows the rows-on-N kernel serves in place of the 128-row tile (`Qwen4ExpHcDecodeTcFirst(...,
#: rows_on_n=True)`). It takes any row count up to its last (MMA N from 16); the target also runs
#: it at 8..16 rows in place of the 64-row tile under an opt-in.
ROWSN_ROWS = (65, 96)

_COMPILED_ROWSN: dict = {}


def _launcher_rowsn(bn, ks, hc, rank, n_cols, k, with_inject, ptrs, tm=64):
    """`_launcher` for `HcDecodeTcFirstRowsNKernel` (same operands and pointer order)."""
    key = (bn, ks, hc, rank, n_cols, k, with_inject, tm)
    fn = _COMPILED_ROWSN.get(key)
    if fn is None:
        kern = HcDecodeTcFirstRowsNKernel(bn, ks, hc, rank, n_cols, k, with_inject, tm=tm)
        gmem = cute.AddressSpace.gmem
        cptrs = [
            make_ptr(cutlass.BFloat16, ptrs[0], gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[1], gmem, assumed_align=16),
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.BFloat16, ptrs[3], gmem, assumed_align=2),
            # The deferred-rstd form's `ss` / `rstd`: never read by the plain kernel.
            make_ptr(cutlass.Float32, ptrs[1], gmem, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[1], gmem, assumed_align=16),
        ]
        fn = cute.compile(
            kern,
            bn,
            *cptrs,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED_ROWSN[key] = fn
    return fn


def hc_first_rowsn(normed, first, rank, hc_count, with_inject, bn):
    """`hc_decode_tc_first`'s operands and results on the rows-on-N kernel: the normed rows on
    an MMA N of `bn` (a multiple of 16, >= the row count), the plan `ROWSN_PLAN`. Bitwise
    `hc_decode_tc_first(..., 48, 16)` (the 128-row tile's plan at 5..128 rows)."""
    rows, k = normed.shape
    assert 0 < rows <= bn <= 256 and bn % 16 == 0, (rows, bn)
    ks, tm = ROWSN_PLAN
    n_cols = rank + (hc_count if with_inject else 0)
    dev, dt = normed.device, normed.dtype
    low = torch.empty((rows, rank), dtype=dt, device=dev)
    inject = torch.empty((rows, hc_count), dtype=dt, device=dev) if with_inject else None
    ptrs = (
        normed.data_ptr(),
        first.data_ptr(),
        low,
        (inject if with_inject else low).data_ptr(),
    )
    _launcher_rowsn(bn, ks, hc_count, rank, n_cols, k, with_inject, ptrs, tm)(
        rows, *ptrs, ptrs[1], ptrs[1]
    )
    return low, inject


def precompile_rowsn(k, rank, hc_count, device, bns, injects=(True,)) -> None:
    """Compile, without launching, the rows-on-N kernel for every MMA N in `bns`, for each
    `with_inject` in `injects` (placeholder operands, as `precompile`)."""
    normed = torch.empty((MAX_ROWS, k), dtype=torch.bfloat16, device=device)
    first = torch.empty((rank + hc_count, k), dtype=torch.bfloat16, device=device)
    low = torch.empty((MAX_ROWS, rank), dtype=torch.bfloat16, device=device)
    ptrs = (normed.data_ptr(), first.data_ptr(), low, low.data_ptr())
    ks, tm = ROWSN_PLAN
    for with_inject in injects:
        n_cols = rank + (hc_count if with_inject else 0)
        for bn in bns:
            _launcher_rowsn(bn, ks, hc_count, rank, n_cols, k, with_inject, ptrs, tm)


#: Tile `(BN, KS)` by row count: `BN` weight rows per CTA (48: 7 tiles cover the
#: 324 real rows of 336) and a `KS`-way K split, one cluster per column tile. One
#: M tile (<= 128 rows) runs 16-way (7 x 16 = 112 CTAs); two M tiles run 8-way, so
#: the grid (7 x 8 x 2 = 112 CTAs) stays one wave of one CTA an SM. Up to 4 rows the
#: split is 10-way (7 x 10 = 70 CTAs).
_TILES = ((4, (48, 10)), (128, (48, 16)), (MAX_ROWS, (48, 8)))
#: Every K split `_TILES` uses (16, 10, 8) divides K into 64-wide tiles per CTA when K
#: does by this.
_K_ALIGN = 64 * 80


#: The 64-row M tile (`tm=64`): `(BN, KS)` and the most rows it takes. One M tile, 7 x 16 =
#: 112 CTAs as the 128-row tile at the same rows, each with half the normed bytes (all 10 K
#: tiles of a slice fit the ring) and half the partial. GB300 micro, us a launch alone:
#: 5.1-5.6 -> 4.4-4.9 at 8-64 rows; two 64-row tiles above 64 rows are slower (224 CTAs, +1.0
#: to +1.5) and not offered.
_TILE64 = (48, 16)
TILE64_MAX_ROWS = 64

#: `tm64x2=True`: two 64-row M tiles on an 8-way K split (7 x 8 x 2 = 112 CTAs, one wave of one
#: CTA an SM), and the rows it serves. GB300 micro, us a launch with the injection against the
#: rows-on-N kernel: 5.41 / 5.46 / 5.47 -> 5.21 / 5.21 / 5.29 at 68 / 72 / 80 rows, 5.74 / 5.80
#: / 5.80 -> 5.29 at 84 / 88 / 96. Another K split than the 128-row tile's (8 slices of 1280
#: columns for 16 of 640): `low` within one bf16 step of the default plan's, `inject` measured
#: bitwise at 68..96 rows.
_TILE64X2 = (48, 8)
TILE64X2_ROWS = (TILE64_MAX_ROWS + 1, 128)


def _tile(rows: int) -> tuple[int, int]:
    return next(t for hi, t in _TILES if rows <= hi)


def precompile(
    k: int, rank: int, hc_count: int, device, tile64: bool = False, tile64x2: bool = False
) -> None:
    """Compile every `(tile, with_inject)` variant `Qwen4ExpHcDecodeTcFirst` can launch
    for a `[*, k]` stream, without launching: a variant first met by a serving step would
    stall it for the compile. Placeholder operands (the compile reads only their
    addresses and the `low` layout). `tile64`: also the two `tm=64` variants;
    `tile64x2`: the two `tm64x2` variants."""
    normed = torch.empty((MAX_ROWS, k), dtype=torch.bfloat16, device=device)
    first = torch.empty((rank + hc_count, k), dtype=torch.bfloat16, device=device)
    low = torch.empty((MAX_ROWS, rank), dtype=torch.bfloat16, device=device)
    ptrs = (normed.data_ptr(), first.data_ptr(), low, low.data_ptr())
    for _, (bn, ks) in _TILES:
        for with_inject in (True, False):
            n_cols = rank + (hc_count if with_inject else 0)
            _launcher(bn, ks, hc_count, rank, n_cols, k, with_inject, ptrs)
    if tile64:
        for with_inject in (True, False):
            n_cols = rank + (hc_count if with_inject else 0)
            _launcher(*_TILE64, hc_count, rank, n_cols, k, with_inject, ptrs, 64)
    if tile64x2:
        for with_inject in (True, False):
            n_cols = rank + (hc_count if with_inject else 0)
            _launcher(*_TILE64X2, hc_count, rank, n_cols, k, with_inject, ptrs, 64)


class Qwen4ExpHcDecodeTcFirst(OpWrapper):
    """With `R = rank`, `C = hc_count`, `normed` the `[T, K]` grouped-normed
    stream and `first` the `[K, >= R (+ C)]` transposed view of the load-time
    `[down; block_inject; 0]` weight, `L = normed @ first` in fp32::

        low = silu(L[:, :R] / C)  # [T, R], normed's dtype
        inject = 2 * sigmoid(L[:, R : R + C] / C)  # [T, C], only with_inject

    The projection accumulates in fp32 (tensor memory, then a fixed-order sum
    of the K-split partials); each activation is fp32 with one rounding.
    Returns fresh `(low, inject)`; `inject` is None exactly when `with_inject`
    is False. Fusion boundary: what `cublas_mm(normed, first, None, fp32)` +
    `qwen4_exp_hc_lowrank_act` compute (cuBLAS's split-K reduce included).
    """

    ARCHS = SERVED_ARCHS

    # spec: rows, inject (True). The checkpoint's geometry throughout: hc_count 4,
    # rank 320, hidden 2560, the padded [384, K] weight, bf16. HC is replicated, so the
    # rows are this rank's tokens at every member.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="1 row: a dep4 rank's smallest captured decode batch, 1 of a tile's 128 rows",
            spec=dict(rows=1),
        ),
        Cell(why="2 rows: one request's MTP-1 verify step at tep4", spec=dict(rows=2)),
        Cell(
            why="4 rows: one request's MTP-3 verify step (ll_tp4 / ll_tep4, concurrency 1)",
            spec=dict(rows=4),
        ),
        Cell(
            why="16 rows: a dep4 rank's padded decode batch at concurrency 128",
            spec=dict(rows=16),
        ),
        Cell(
            why="32 rows: dep4's per-rank graph cap; 4 requests x MTP-7 verify at tep4",
            spec=dict(rows=32),
        ),
        Cell(
            why="128 rows: one full M tile (a short prefill step's rows)",
            spec=dict(rows=128),
        ),
        Cell(why="129 rows: a 1-row second M tile", spec=dict(rows=129)),
        Cell(why="256 rows: MAX_ROWS, two full M tiles", spec=dict(rows=256)),
        Cell(
            why="stack-final mixer: 320 cols, no inject, 4 rows (MTP-3 verify)",
            spec=dict(rows=4, inject=False),
        ),
        Cell(
            why="stack-final mixer: 320 cols, no inject, 16 rows (dep4 decode)",
            spec=dict(rows=16, inject=False),
        ),
        Cell(
            why="stack-final mixer: 320 cols, no inject, 200 rows (two M tiles)",
            spec=dict(rows=200, inject=False),
        ),
        Cell(
            why="MTP draft head mixer: 320 cols, no inject, 1 row (ll draft step)",
            spec=dict(rows=1, inject=False),
        ),
        Cell(
            why="MTP draft head mixer: 320 cols, no inject, 32 rows (dep4 rank batch)",
            spec=dict(rows=32, inject=False),
        ),
    ) + tuple(
        # Attention-DP decode plans (dep4 / dep8 verify rows of 4 a request).
        Cell(why=why, spec=dict(rows=t, inject=inj, **plan))
        for t, inj, plan, why in (
            (5, True, dict(tm=64), "64-row tile, 5 rows: the smallest row count it takes"),
            (36, True, dict(tm=64), "64-row tile, 36 rows: dep8 at 9 requests a rank"),
            (64, True, dict(tm=64), "64-row tile, 64 rows: a full 64-row tile"),
            (36, False, dict(tm=64), "64-row tile, no inject: the stack-final mixer"),
            (65, True, dict(rows_on_n=True), "rows on N, 65 rows: MMA N 80"),
            (80, True, dict(rows_on_n=True), "rows on N, 80 rows: dep8 at 20 requests a rank"),
            (96, True, dict(rows_on_n=True), "rows on N, 96 rows: MMA N 96, the last it serves"),
            (8, True, dict(rows_on_n=True), "rows on N, 8 rows: MMA N 16, dep8 at 2 requests"),
            (65, True, dict(tm64x2=True), "two 64-row tiles, 8-way K, 65 rows: the first"),
            (80, True, dict(tm64x2=True), "two 64-row tiles, 80 rows: dep8 at 20 requests a rank"),
            (96, True, dict(tm64x2=True), "two 64-row tiles, 96 rows: dep8 at 24 requests"),
            (128, False, dict(tm64x2=True), "two 64-row tiles, no inject, 128 rows: the last"),
        )
    )
    note = """
    Tier 6 (CuTe DSL): tiers 1-5 have no GEMM whose epilogue applies an
    activation after a split-K reduction; cuBLAS at N = 384 runs split-K plus
    its own reduce kernel and writes fp32 logits that `qwen4_exp_hc_lowrank_act`
    reads back (three launches).
    Metadata consumed: none. Call sites: `_hc_mixer`, every trunk
    hyper-connection mixer of a step of at most `_HC_TC_FIRST_MAX_ROWS`
    (= MAX_ROWS) rows (every captured decode / MTP verify batch of tp4,
    tep4 and dep4, and short prefill steps), 97 per forward, and with MTP
    the draft layer's three sites per draft step (`_mtp_front`'s and
    `_mtp_tail`'s with the injection, `MTPLayer.shared_head`'s without:
    1 and 4 rows at ll, a rank's batch and its verify rows at dep4), each
    between `qwen4_exp_hc_inject_norm` (or the PLE tail) and
    `qwen4_exp_hc_up_gate_mean`. Preconditions (bf16): `normed`
    `[T, K]` contiguous, T <= 256; `first` the `.t()` view of a row-major
    `[N, K]` weight with N >= R (+ C); 16-byte aligned; K a multiple of
    64 * 80. Only the R (+ C) real weight rows are read (TMA zero-fills
    the tile past them), never the load-time padding.
    Launch: grid (KS, cdiv(R + C, BN), cdiv(T, 128)) CTAs of 6 warps,
    cluster (KS, 1, 1), one CTA per SM (~227 KB shared memory: the K tiles
    of the slice in flight, as many as fit, plus the padded fp32 partial);
    `(BN, KS)` = (48, 10) up to 4 rows (10 x 7 = 70 CTAs), (48, 16) up to 128
    rows (16 x 7 = 112 CTAs), (48, 8) above (8 x 7 x 2 = 112 CTAs). The
    partials are reduced through distributed shared memory between two
    cluster barriers; no global workspace.
    Deterministic (fixed K-slice order). Programmatic dependent launch
    (TRTLLM_ENABLE_PDL=0 turns it off): weight stages before
    `griddepcontrol.wait`, `normed` after it; dependents released at kernel
    start. Graph-capturable (current stream, no host sync, no persistent
    state). Compiles once per (BN, KS, C, R, N, K, inject); `precompile`
    builds every variant at load.
    Certified: bf16, 324 columns with the injection at 1, 2, 4, 16, 32,
    128, 129 and 256 rows, 320 columns without it at 1, 4, 16, 32 and 200
    rows;
    graph replay at 1, 4, 16 and 256 rows.
    `tm=64` (up to 64 rows) and `rows_on_n=True` (`ROWSN_ROWS`) are other plans of the same
    sums: bitwise the default plan's outputs at those rows; cells at 5 / 36 / 64 rows (with
    and without the injection) and at 65 / 80 / 96 rows (with it). `tm64x2=True`
    (`TILE64X2_ROWS`) sums in another order (an 8-way K split): cells at 65 / 80 / 96 rows
    with the injection and 128 without, under the same fp64 gate as the default plan.
    Not certified: hc_count other than 4, an unpadded weight (N = R + C), zero
    rows (no launch; accepted, no cell drives them), other row counts without
    the injection.
    """

    def __call__(
        self,
        normed: torch.Tensor,
        first: torch.Tensor,
        rank: int,
        hc_count: int,
        with_inject: bool,
        tm: int = 128,
        rows_on_n: bool = False,
        tm64x2: bool = False,
    ):
        if tm64x2:
            assert TILE64X2_ROWS[0] <= normed.shape[0] <= TILE64X2_ROWS[1], normed.shape
            return hc_decode_tc_first(normed, first, rank, hc_count, with_inject, *_TILE64X2, 64)
        if rows_on_n:
            bn = -(-normed.shape[0] // 16) * 16
            return hc_first_rowsn(normed, first, rank, hc_count, with_inject, bn)
        if tm == 64:
            assert normed.shape[0] <= TILE64_MAX_ROWS, normed.shape
            return hc_decode_tc_first(normed, first, rank, hc_count, with_inject, *_TILE64, 64)
        assert tm == 128, tm
        return hc_decode_tc_first(
            normed, first, rank, hc_count, with_inject, *_tile(normed.shape[0])
        )

    def reference(
        self,
        normed: torch.Tensor,
        first: torch.Tensor,
        rank: int,
        hc_count: int,
        with_inject: bool,
        tm: int = 128,
        rows_on_n: bool = False,
        tm64x2: bool = False,
    ):
        """float64 projection and activations, one rounding per output. `tm`, `rows_on_n` and
        `tm64x2` move no value: ignored."""
        n_cols = rank + (hc_count if with_inject else 0)
        lg = normed.double() @ first[:, :n_cols].double()
        low = F.silu(lg[:, :rank] / hc_count).to(normed.dtype)
        inject = None
        if with_inject:
            inject = (2.0 * torch.sigmoid(lg[:, rank:n_cols] / hc_count)).to(normed.dtype)
        return low, inject

    def is_valid(
        self,
        normed: torch.Tensor,
        first: torch.Tensor,
        rank: int,
        hc_count: int,
        with_inject: bool,
        tm: int = 128,
        rows_on_n: bool = False,
        tm64x2: bool = False,
    ) -> None:
        rows, k = normed.shape
        assert tm == 128 or (tm == 64 and rows <= TILE64_MAX_ROWS), "tm: 128, or 64 up to 64 rows"
        assert not rows_on_n or 1 <= rows <= ROWSN_ROWS[1], "rows on N: 1..96 rows"
        assert not tm64x2 or TILE64X2_ROWS[0] <= rows <= TILE64X2_ROWS[1], (
            "two 64-row tiles: 65..128 rows"
        )
        assert not (tm64x2 and (rows_on_n or tm != 128)), "one plan a call"
        n_cols = rank + (hc_count if with_inject else 0)
        assert normed.dtype == first.dtype == torch.bfloat16, "bf16 operands"
        assert rows <= MAX_ROWS, f"at most {MAX_ROWS} rows (two MMA tiles)"
        assert normed.stride() == (k, 1), "normed contiguous [T, K]"
        assert first.shape[0] == k and first.shape[1] >= n_cols, "first [K, >= n_cols]"
        assert first.stride() == (1, k), "first must be the .t() view of a row-major [N, K] weight"
        assert k % _K_ALIGN == 0, f"K must be a multiple of {_K_ALIGN}"
        for t in (normed, first):
            assert t.data_ptr() % 16 == 0, "16-byte aligned operands"


qwen4_exp_hc_decode_tc_first = Qwen4ExpHcDecodeTcFirst()


# ------------------------------------------------------------------- the deferred-rstd form
_COMPILED_SS: dict = {}


def ss_plan(rows: int, tm: int, rows_on_n: bool, tm64x2: bool) -> tuple:
    """`(kind, bn, ks, tm)` of the launch `Qwen4ExpHcDecodeTcFirst` gives the same plan
    arguments at `rows` rows: "tc" is `HcDecodeTcFirstKernel`, "rowsn" the rows-on-N kernel."""
    if tm64x2:
        return ("tc", *_TILE64X2, 64)
    if rows_on_n:
        return ("rowsn", -(-rows // 16) * 16, *ROWSN_PLAN)
    if tm == 64:
        return ("tc", *_TILE64, 64)
    return ("tc", *_tile(rows), 128)


def _launcher_ss(kind, bn, ks, hc, rank, k, tm, ss, ptrs, inject_logit=False):
    """Compile once per static configuration, with the injection, on the deferred-rstd form.
    `ptrs` is `(y, weight, low tensor, inject, ss, rstd)`."""
    key = (kind, bn, ks, hc, rank, k, tm, ss, inject_logit)
    fn = _COMPILED_SS.get(key)
    if fn is None:
        cls = HcDecodeTcFirstKernel if kind == "tc" else HcDecodeTcFirstRowsNKernel
        kern = cls(bn, ks, hc, rank, rank + hc, k, True, tm=tm, ss=ss, inject_logit=inject_logit)
        gmem = cute.AddressSpace.gmem
        cptrs = [
            make_ptr(cutlass.BFloat16, ptrs[0], gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[1], gmem, assumed_align=16),
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.BFloat16, ptrs[3], gmem, assumed_align=2),
            make_ptr(cutlass.Float32, ptrs[4], gmem, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[5], gmem, assumed_align=16),
        ]
        fn = cute.compile(
            kern,
            MAX_ROWS if kind == "tc" else bn,
            *cptrs,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED_SS[key] = fn
    return fn


def hc_first_ss(y, ss, first, rank, hc_count, eps, plan, compile_only=False, inject_logit=False):
    """The first projection with the injection on the deferred-rstd form (module docstring):
    `y [T, K]` bf16, `ss [T, C, units]` fp32, `plan` from `ss_plan`. Returns `(low, inject,
    rstd)`; `rstd` is fp32 `[T rounded up to 128, C]`, rows past T unwritten. `compile_only`:
    compile and launch nothing (placeholder operands of the right shapes)."""
    rows, k = y.shape
    kind, bn, ks, tm = plan
    hidden = k // hc_count
    dev, dt = y.device, y.dtype
    low = torch.empty((rows, rank), dtype=dt, device=dev)
    inject = torch.empty((rows, hc_count), dtype=dt, device=dev)
    rstd = torch.empty((-(-rows // 128) * 128, hc_count), dtype=torch.float32, device=dev)
    ptrs = (y.data_ptr(), first.data_ptr(), low, inject.data_ptr(), ss.data_ptr(), rstd.data_ptr())
    key = (int(ss.shape[2]), hidden, float(eps))
    fn = _launcher_ss(kind, bn, ks, hc_count, rank, k, tm, key, ptrs, inject_logit)
    if not compile_only and rows > 0:
        fn(rows, *ptrs)
    return low, inject, rstd


def ss_push_plan(rows: int) -> tuple:
    """HC3 (L49R): `(bn, ks, kmul)` of the push plan the plain form serves at `rows` (HCK3 / HCF, 64-row M tiles):
    `_TILE64` to 64 rows, `_TILE64X2` with 128-wide k-tiles at 65..128, MIDW_T64's 48x8 / 80x8 above."""
    if rows <= TILE64_MAX_ROWS:
        return (*_TILE64, 4)
    if rows <= 128:
        return (*_TILE64X2, 8)
    return (48 if rows <= 192 else 80, 8, 4)


def _launcher_ss_push(bn, ks, kmul, hc, rank, k, ss, ptrs, inject_logit=False, ss_lanes=1, ss_tma=False):
    key = ("push", bn, ks, kmul, hc, rank, k, ss, inject_logit, ss_lanes, ss_tma)
    fn = _COMPILED_SS.get(key)
    if fn is None:
        assert ss_lanes == 1 or (ss[0] // 4 % ss_lanes == 0 and 64 // ks * hc * ss_lanes <= 128), (ss, ks, ss_lanes)
        kern = HcDecodeTcFirstKernel(bn, ks, hc, rank, rank + hc, k, True, tm=64, ss=ss, inject_logit=inject_logit,
                                     push=True, kmul=kmul, ss_lanes=ss_lanes, ss_tma=ss_tma)
        gmem = cute.AddressSpace.gmem
        cptrs = [
            make_ptr(cutlass.BFloat16, ptrs[0], gmem, assumed_align=16),
            make_ptr(cutlass.BFloat16, ptrs[1], gmem, assumed_align=16),
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
            make_ptr(cutlass.BFloat16, ptrs[3], gmem, assumed_align=2),
            make_ptr(cutlass.Float32, ptrs[4], gmem, assumed_align=16),
            make_ptr(cutlass.Float32, ptrs[5], gmem, assumed_align=16),
        ]
        fn = cute.compile(kern, MAX_ROWS, *cptrs,
                          stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                          options="--opt-level 2 --enable-tvm-ffi")
        _COMPILED_SS[key] = fn
    return fn


SS_PUSH_LANES = int(os.environ.get("SGLANG_Q38_HC_SS_PUSH_LANES", "1"))
SS_PUSH_TMA = os.environ.get("SGLANG_Q38_HC_SS_PUSH_TMA", "0") == "1"


def hc_first_ss_push(y, ss, first, rank, hc_count, eps, inject_logit=False, compile_only=False, ss_lanes=None,
                     ss_tma=None):
    """`hc_first_ss` on the push plans (`ss_push_plan`): same contract and outputs; bitwise `hc_first_ss` where the
    K split matches (`_TILE64`, to 64 rows)."""
    rows, k = y.shape
    bn, ks, kmul = ss_push_plan(rows)
    hidden = k // hc_count
    dev, dt = y.device, y.dtype
    low = torch.empty((rows, rank), dtype=dt, device=dev)
    inject = torch.empty((rows, hc_count), dtype=dt, device=dev)
    rstd = torch.empty((-(-rows // 128) * 128, hc_count), dtype=torch.float32, device=dev)
    ptrs = (y.data_ptr(), first.data_ptr(), low, inject.data_ptr(), ss.data_ptr(), rstd.data_ptr())
    fn = _launcher_ss_push(bn, ks, kmul, hc_count, rank, k, (int(ss.shape[2]), hidden, float(eps)), ptrs, inject_logit,
                           SS_PUSH_LANES if ss_lanes is None else ss_lanes, SS_PUSH_TMA if ss_tma is None else ss_tma)
    if not compile_only and rows > 0:
        fn(rows, *ptrs)
    return low, inject, rstd


class Qwen4ExpHcDecodeTcFirstSs(OpWrapper):
    """`Qwen4ExpHcDecodeTcFirst` with the injection on the deferred-rstd form. With `y` the
    `[T, C*H]` stream before its rstd, `bf16(hc * (1 + w))`, and `ss` the fp32 `[T, C, U]`
    partial sums of squares of `hc` (`U` units a stream), `rstd[t, s] = rsqrt(sum_u ss[t, s, u]
    / H + eps)` and::

        L = sum_s rstd[:, s] * (y[:, s] @ first[s])  # fp32
        low = silu(L[:, :R] / C)  # [T, R], bf16
        inject = 2 * sigmoid(L[:, R : R + C] / C)  # [T, C], bf16

    Returns fresh `(low, inject, rstd)`, `rstd` fp32 `[T rounded up to 128, C]` (its first T
    rows written). Against `qwen4_exp_hc_inject_norm` + `Qwen4ExpHcDecodeTcFirst` the
    activation is rounded to bf16 once in both, before the rstd factor here and after it
    there, and rstd is summed in another order: rounding level, not bitwise. Fusion boundary:
    the first projection of a site whose norm the previous output projection folded
    (`mid_rows_mm.mid_mm_inject`).
    """

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=why, spec=dict(rows=t, **plan))
        for t, plan, why in (
            (48, dict(), "128-row tile, 48 rows: dep8 at 12 requests a rank, 16-way K"),
            (20, dict(tm=64), "64-row tile, 20 rows: dep8 at 5 requests a rank"),
            (64, dict(tm=64), "64-row tile, 64 rows: dep8 at 16 requests a rank"),
            (8, dict(rows_on_n=True), "rows on N, 8 rows: MMA N 16 (dep8 at 2 requests)"),
            (80, dict(rows_on_n=True), "rows on N, 80 rows: dep8 at 20 requests a rank"),
            (96, dict(tm64x2=True), "two 64-row tiles, 8-way K, 96 rows: dep8 at 24"),
            (144, dict(), "two 128-row tiles, 8-way K, 144 rows: the fold's last row count"),
        )
    )
    note = """
    Tier 6 (CuTe DSL), the kernels of `Qwen4ExpHcDecodeTcFirst` with a compile-time `ss`.
    Metadata consumed: none. Call site: `_siteb_site`, the MoE-side site of a trunk layer whose
    output projection ran `mid_mm_inject` (`DP_OUT_PROJ_INJECT_ENV`). Preconditions (bf16
    `y`, `first` as `Qwen4ExpHcDecodeTcFirst`'s; `ss` fp32 contiguous `[T, C, U]`, U a
    multiple of 4, 16-byte aligned): the plan's K split a multiple of C (every plan but the
    10-way split of up to 4 rows). `ss` and `y` are read after `griddepcontrol.wait`, with
    coherent loads.
    Certified: the cells, against the float64 reference of the same formula (rstd from `ss`
    in fp64, `y * rstd` unrounded).
    """

    def __call__(
        self,
        y: torch.Tensor,
        ss: torch.Tensor,
        first: torch.Tensor,
        rank: int,
        hc_count: int,
        eps: float,
        tm: int = 128,
        rows_on_n: bool = False,
        tm64x2: bool = False,
    ):
        plan = ss_plan(y.shape[0], tm, rows_on_n, tm64x2)
        return hc_first_ss(y, ss, first, rank, hc_count, eps, plan)

    def reference(
        self,
        y: torch.Tensor,
        ss: torch.Tensor,
        first: torch.Tensor,
        rank: int,
        hc_count: int,
        eps: float,
        tm: int = 128,
        rows_on_n: bool = False,
        tm64x2: bool = False,
    ):
        """float64: rstd from `ss`, the projection of `y * rstd`, one rounding an output. The
        plan arguments move no value: ignored. `rstd` is returned unpadded, `[T, C]` fp32."""
        rows, k = y.shape
        hidden = k // hc_count
        rstd = torch.rsqrt(ss.double().sum(-1) / hidden + eps)
        x = y.double().view(rows, hc_count, hidden) * rstd[:, :, None]
        lg = x.view(rows, k) @ first[:, : rank + hc_count].double()
        low = F.silu(lg[:, :rank] / hc_count).to(y.dtype)
        inject = (2.0 * torch.sigmoid(lg[:, rank:] / hc_count)).to(y.dtype)
        return low, inject, rstd.float()

    def is_valid(
        self,
        y: torch.Tensor,
        ss: torch.Tensor,
        first: torch.Tensor,
        rank: int,
        hc_count: int,
        eps: float,
        tm: int = 128,
        rows_on_n: bool = False,
        tm64x2: bool = False,
    ) -> None:
        rows, k = y.shape
        assert 0 < rows <= MAX_ROWS, f"1..{MAX_ROWS} rows"
        assert tm == 128 or (tm == 64 and rows <= TILE64_MAX_ROWS), "tm: 128, or 64 up to 64 rows"
        assert not rows_on_n or rows <= ROWSN_ROWS[1], "rows on N: 1..96 rows"
        assert not tm64x2 or TILE64X2_ROWS[0] <= rows <= TILE64X2_ROWS[1], "two 64-row tiles"
        assert sum((tm != 128, rows_on_n, tm64x2)) <= 1, "one plan a call"
        _, _, ks, _ = ss_plan(rows, tm, rows_on_n, tm64x2)
        assert ks % hc_count == 0, "the plan's K split must be a multiple of the stream count"
        assert y.dtype == first.dtype == torch.bfloat16 and ss.dtype == torch.float32
        assert y.stride() == (k, 1) and ss.is_contiguous(), "contiguous y and ss"
        assert ss.shape[0] == rows and ss.shape[1] == hc_count and ss.shape[2] % 4 == 0
        assert k == hc_count * (k // hc_count) and k % _K_ALIGN == 0
        assert (
            first.shape[0] == k and first.shape[1] >= rank + hc_count and first.stride() == (1, k)
        )
        for t in (y, first, ss):
            assert t.data_ptr() % 16 == 0, "16-byte aligned operands"


qwen4_exp_hc_decode_tc_first_ss = Qwen4ExpHcDecodeTcFirstSs()


# ------------------------------------------------------------- K1F: write-back + norm folded in
# HC2 (SGLANG_Q38_HC_K1F): the attention-side site's `qwen4_exp_hc_inject_norm` folded into the push
# form of `HcDecodeTcFirstKernel` (64-row M tiles, a K split that is a multiple of the stream count).
# The TMA warp lands the residual `r` and the block output `y` (the stream-local columns of the CTA's
# K slice) in one stage; the four epilogue warps, idle in the mainloop, form `x = bf16(r + 2 sigmoid(z)
# y)` (inject_norm's statements: the write-back, bitwise) and the operand `a = bf16(x * (1 + w))` in
# place of `r`, and keep the per-row partial sums of squares of `x`. The MMA consumes `a`; the push
# reduce carries each CTA's sums of squares in the partial's spare padding column, and the row owner
# forms `rstd[t, s]` (inject_norm's instructions) and `L = sum_s rstd[t, s] * (stream s's slice
# partials)`: the deferred-rstd form (`Qwen4ExpHcDecodeTcFirstSs`). Every (row, k-tile) of `x` and
# `a` is stored by one of the column tiles' CTAs ((row + k-tile) % n_tiles).


@dsl_user_op
def _mbar_init(addr, count, *, loc=None, ip=None):
    _asm(T.i32(), [cutlass.Int32(addr), cutlass.Int32(count)],
         "{ mbarrier.init.shared::cta.b64 [$1], $2; mov.u32 $0, 0; }", "=r,r,r", loc, ip, side_effects=True)


@dsl_user_op
def _mbar_arrive(addr, *, loc=None, ip=None):
    _asm(T.i32(), [cutlass.Int32(addr)],
         "{ mbarrier.arrive.shared::cta.b64 _, [$1]; mov.u32 $0, 0; }", "=r,r", loc, ip, side_effects=True)


@dsl_user_op
def _mbar_wait_par(addr, parity, *, loc=None, ip=None):
    """Wait for the phase of parity `parity` of a CTA mbarrier (acquire, CTA scope)."""
    _asm(T.i32(), [cutlass.Int32(addr), cutlass.Int32(parity)],
         "{ .reg .pred p; K1FW${:uid}: mbarrier.try_wait.parity.shared::cta.b64 p, [$1], $2; "
         "@!p bra K1FW${:uid}; mov.u32 $0, 0; }", "=r,r,r", loc, ip, side_effects=True)


@dsl_user_op
def _lds_v4b(addr, *, loc=None, ip=None):
    ty = T.i32()
    res = _asm(llvm.StructType.get_literal([ty] * 4), [cutlass.Int32(addr)],
               "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,r", loc, ip, side_effects=True)
    return [cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _lds_v4f(addr, *, loc=None, ip=None):
    ty = T.f32()
    res = _asm(llvm.StructType.get_literal([ty] * 4), [cutlass.Int32(addr)],
               "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,r", loc, ip, side_effects=True)
    return [cutlass.Float32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _sts_v4b(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(T.i32(), [cutlass.Int32(addr)] + [cutlass.Int32(v) for v in (a, b, c, d)],
         "{ st.shared.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }", "=r,r,r,r,r,r", loc, ip,
         side_effects=True)


@dsl_user_op
def _sts_v4f(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(T.i32(), [cutlass.Int32(addr)] + [cutlass.Float32(v) for v in (a, b, c, d)],
         "{ st.shared.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }", "=r,r,f,f,f,f", loc, ip,
         side_effects=True)


@dsl_user_op
def _stg_v4b(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(T.i32(), [cutlass.Int64(addr)] + [cutlass.Int32(v) for v in (a, b, c, d)],
         "{ st.global.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }", "=r,l,r,r,r,r", loc, ip,
         side_effects=True)


@dsl_user_op
def _ldg_nc_v4b(addr, *, loc=None, ip=None):
    """16 bytes of a static weight (read-only for the kernel: `ld.global.nc`, before the wait)."""
    ty = T.i32()
    res = _asm(llvm.StructType.get_literal([ty] * 4), [cutlass.Int64(addr)],
               "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", loc, ip, side_effects=True)
    return [cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _one_plus_bf16(word, hi: bool, *, loc=None, ip=None):
    """`1 + w` in fp32 (`add.rn`) of the low / high bf16 of `word`: the grouped norm's `(1 + w)`."""
    op = "and.b32 u, $1, -65536;" if hi else "shl.b32 u, $1, 16;"
    return cutlass.Float32(_asm(T.f32(), [cutlass.Int32(word)],
                                "{ .reg .b32 u; .reg .f32 t; " + op + " mov.b32 t, u; add.rn.f32 $0, t, 0f3F800000; }",
                                "=f,r", loc, ip))


@dsl_user_op
def _ldg_bf16_f32(addr, *, loc=None, ip=None):
    """One bf16 from global as fp32 (coherent: read after the grid-dependency wait)."""
    return cutlass.Float32(_asm(T.f32(), [cutlass.Int64(addr)],
                                "{ .reg .b16 h; .reg .b32 t; ld.global.b16 h, [$1]; cvt.u32.u16 t, h; "
                                "shl.b32 t, t, 16; mov.b32 $0, t; }",
                                "=f,l", loc, ip, side_effects=True))


@dsl_user_op
def _inject_gate(z, *, loc=None, ip=None):
    """`2 * sigmoid(z)` with Triton's `tl.sigmoid` instructions in `_hc_inject_norm_kernel`:
    `1 / (1 + exp(-z))`, exp as `ex2.approx(-z * log2 e)`, the division `div.full`."""
    return cutlass.Float32(_asm(
        T.f32(), [cutlass.Float32(z)],
        "{ .reg .f32 t, o; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
        "mov.f32 o, 0f3F800000; div.full.f32 t, o, t; mul.rn.f32 $0, t, 0f40000000; }",
        "=f,f", loc, ip))


@dsl_user_op
def _fold8(r, y, g, w, s0, s1, fma: bool, *, loc=None, ip=None):
    """One 16-byte chunk (8 bf16 of `r` and `y`, `w` the 8 fp32 `(1 + w)`): `x = bf16(r + g y)` (one
    `fma.rn` as Triton contracts it, or `mul.rn` + `add.rn`), `a = bf16(x * (1 + w))`, and
    `(s0, s1) += x^2` (even / odd columns). Returns `(x words, a words, s0, s1)`."""
    lines = ["{", ".reg .b32 rl, rh, yl, yh, ql, qh, xb;", ".reg .f32 xl, xh, al, ah;",
             ".reg .b64 r2, y2, g2, x2, q2, w2, a2, s2;",
             "mov.b64 g2, {$18, $18};", "mov.b64 s2, {$27, $28};"]
    for e in range(4):
        R, Y, X, A = f"${10 + e}", f"${14 + e}", f"${e}", f"${4 + e}"
        lines += [
            f"shl.b32 rl, {R}, 16; and.b32 rh, {R}, -65536;",
            f"shl.b32 yl, {Y}, 16; and.b32 yh, {Y}, -65536;",
            "mov.b64 r2, {rl, rh}; mov.b64 y2, {yl, yh};",
            "fma.rn.f32x2 x2, y2, g2, r2;" if fma else "mul.rn.f32x2 x2, y2, g2; add.rn.f32x2 x2, x2, r2;",
            "mov.b64 {xl, xh}, x2;",
            "cvt.rn.bf16x2.f32 xb, xh, xl;",
            f"mov.b32 {X}, xb;",
            "shl.b32 ql, xb, 16; and.b32 qh, xb, -65536;",
            "mov.b64 q2, {ql, qh};",
            "fma.rn.f32x2 s2, q2, q2, s2;",
            f"mov.b64 w2, {{${19 + 2 * e}, ${20 + 2 * e}}};",
            "mul.rn.f32x2 a2, q2, w2;",
            "mov.b64 {al, ah}, a2;",
            f"cvt.rn.bf16x2.f32 {A}, ah, al;",
        ]
    lines += ["mov.b64 {$8, $9}, s2;", "}"]
    ti, tf = T.i32(), T.f32()
    res = _asm(
        llvm.StructType.get_literal([ti] * 8 + [tf] * 2),
        [cutlass.Int32(v) for v in r] + [cutlass.Int32(v) for v in y] + [cutlass.Float32(g)]
        + [cutlass.Float32(v) for v in w] + [cutlass.Float32(s0), cutlass.Float32(s1)],
        " ".join(lines),
        ",".join(["=r"] * 8 + ["=f"] * 2 + ["r"] * 8 + ["f"] * 11),
        loc, ip)
    xs = [cutlass.Int32(llvm.extractvalue(ti, res, [i], loc=loc, ip=ip)) for i in range(4)]
    as_ = [cutlass.Int32(llvm.extractvalue(ti, res, [4 + i], loc=loc, ip=ip)) for i in range(4)]
    return xs, as_, cutlass.Float32(llvm.extractvalue(tf, res, [8], loc=loc, ip=ip)), cutlass.Float32(
        llvm.extractvalue(tf, res, [9], loc=loc, ip=ip))


@dsl_user_op
def _shfl_bfly_f32(v, lanemask, *, loc=None, ip=None):
    return cutlass.Float32(_asm(T.f32(), [cutlass.Float32(v), cutlass.Int32(lanemask)],
                                "{ .reg .b32 u, v; mov.b32 u, $1; shfl.sync.bfly.b32 v, u, $2, 31, -1; mov.b32 $0, v; }",
                                "=f,f,r", loc, ip, side_effects=True))


class HcDecodeTcFirstFoldKernel(HcDecodeTcFirstKernel):
    """K1F: `HcDecodeTcFirstKernel` (push reduce, 64-row M tiles, with the injection as its logit)
    fed by the site's write-back and norm, formed on chip (module section header). `fold` is
    `(hidden, eps)`; `fma`: the write-back's `r + g y` as one `fma.rn` (Triton's contraction) or
    `mul.rn` + `add.rn`. Outputs: `x` (the write-back, `[m, K]` bf16), `a = bf16(x * (1 + w))`
    (`[m, K]`, the up projection's stream before its rstd), `rstd` (`[m rounded up to 64, C]` fp32),
    `low` and the injection logits."""

    def __init__(self, bn, ks, hc, rank, n_cols, k, fold, fma=True, tw=4, diag=""):
        super().__init__(bn, ks, hc, rank, n_cols, k, True, tm=64, inject_logit=True, push=True, kmul=4)
        hidden, eps = int(fold[0]), float(fold[1])
        assert ks % hc == 0 and k == hc * hidden and (k // ks) % 64 == 0, (ks, hc, k, fold)
        self.hidden, self.eps, self.fma = hidden, eps, bool(fma)
        self.hidden_hex = "0f%08X" % struct.unpack("<I", struct.pack("<f", float(hidden)))[0]
        self.kslice = k // ks
        self.fold_bar_id = 3
        # `tw` transform warps: the 4 epilogue warps, plus (tw 8 / 16) 4 / 12 more after the TMA warp.
        # `diag` (bench only, wrong outputs): "skip" no transform, the stages pass straight to the MMA;
        # "alu" the arithmetic on register inputs (no shared / global traffic); "mem" the shared loads,
        # stores and global stores without the arithmetic.
        assert tw in (4, 8, 16) and diag in ("", "skip", "alu", "mem")
        self.tw, self.diag = tw, diag
        self.xtra_warp0 = self.tma_warp_id + 1
        self.threads_per_cta = 32 * (6 + tw - 4)

    def _setup(self, a_major, b_major):
        tiled_mma = utils.sm100.make_trivial_tiled_mma(
            self.io_dtype, a_major, b_major, self.acc_dtype, self.cta_group, self.mma_tiler[:2]
        )
        inst_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (self.mma_tiler[0], self.mma_tiler[1], inst_k * self.kmul)
        assert self.mma_tiler[2] == 64, "K1F: 64-wide k-tiles (one 128-byte swizzle row a tile row)"
        self.cta_tile_shape_mnk = self.mma_tiler
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.epi_tile = (self.mma_tiler[0], self.epi_cols)
        a_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.io_dtype, 1)
        b_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.io_dtype, 1)
        self.a_stage_bytes = cute.size_in_bytes(self.io_dtype, a_one)
        # A stage: the residual tile (transformed in place into the operand), the weight tile and
        # the block-output tile.
        ab_bytes = 2 * self.a_stage_bytes + cute.size_in_bytes(self.io_dtype, b_one)
        smem_capacity = utils.get_smem_capacity_in_bytes()
        self.k_tiles = self.k // self.mma_tiler[2] // self.ks
        assert self.k_tiles * self.mma_tiler[2] * self.ks == self.k
        assert self.tm % self.ks == 0
        self.p_stride = self.bn + 4
        # The partial + receive buffers and the fp32 (1 + w) of the K slice.
        p_bytes = 2 * self.tm * self.p_stride * 4 + self.kslice * 4 + 256
        self.num_ab_stage = max(2, min(self.k_tiles, (smem_capacity - 2048 - p_bytes) // ab_bytes))
        self.n_pre = min(self.num_ab_stage, self.k_tiles)
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.io_dtype, self.num_ab_stage
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
        self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(acc_fake, arch="sm_100")
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        m: cutlass.Int32,
        r_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        low_t: cute.Tensor,
        inj_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        z_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        a_ptr: cute.Pointer,
        rstd_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        k = self.k
        a = cute.make_tensor(r_ptr, cute.make_layout((m, k, 1), stride=(k, 1, 0)))
        yv = cute.make_tensor(y_ptr, cute.make_layout((m, self.hidden, 1), stride=(self.hidden, 1, 0)))
        b = cute.make_tensor(b_ptr, cute.make_layout((self.n_cols, k, 1), stride=(k, 1, 0)))
        low = cute.make_tensor(low_t.iterator, cute.make_layout((m, self.rank), stride=(self.rank, 1)))
        inj = cute.make_tensor(inj_ptr, cute.make_layout((m, self.hc), stride=(self.hc, 1)))
        k_major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = self._setup(k_major, k_major)
        a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_atom_y, tma_y = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, yv, a_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        self.num_tma_load_bytes = 2 * cute.size_in_bytes(self.io_dtype, a_smem) + cute.size_in_bytes(
            self.io_dtype, b_smem
        )
        self.kernel(
            tiled_mma, tma_atom_a, tma_a, tma_atom_b, tma_b, tma_atom_y, tma_y, low, inj, m,
            z_ptr.toint(), w_ptr.toint(), x_ptr.toint(), a_ptr.toint(), rstd_ptr.toint(),
            self.cluster_layout_vmnk, self.a_smem_layout_staged, self.b_smem_layout_staged, self.epi_tile,
        ).launch(
            grid=[self.ks, self.n_tiles, (m + self.tm - 1) // self.tm],
            block=[self.threads_per_cta, 1, 1],
            cluster=[self.ks, 1, 1],
            stream=stream,
            use_pdl=_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_y: cute.CopyAtom,
        mY_mkl: cute.Tensor,
        mLow: cute.Tensor,
        mInj: cute.Tensor,
        m: cutlass.Int32,
        z_base: cutlass.Int64,
        w_base: cutlass.Int64,
        x_base: cutlass.Int64,
        ao_base: cutlass.Int64,
        rstd_base: cutlass.Int64,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # The up projection (PDL) may start at once: it streams its own static weight, then waits.
        cute.arch.griddepcontrol_launch_dependents()
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_y)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()
        kr = bidx  # K slice == rank in the (KS, 1, 1) cluster
        nt = bidy  # column tile
        mt = bidz  # M tile of 64 rows
        S = self.num_ab_stage

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            a_ready_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            tmem_dealloc_mbar: cutlass.Int64
            recv_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ab_producer, ab_consumer = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        ).make_participants()
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilogue_warp_id)),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        full_base = cutlass.Int32(storage.ab_full_mbar_ptr.data_ptr().toint())
        ardy = cutlass.Int32(storage.a_ready_mbar_ptr.data_ptr().toint())
        if tidx == 0:
            # Operand-ready barriers: every transform thread arrives once a stage.
            for s_ in cutlass.range_constexpr(self.num_ab_stage):
                _mbar_init(ardy + s_ * 8, 32 * self.tw)
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        rmb = cutlass.Int32(storage.recv_mbar.ptr.toint())
        if tidx == 0:
            _mbar_init_tx(rmb, 1, self.tm * self.p_stride * 4)
        # Phase 1 of the cluster barrier: every peer's receive mbarrier is initialized.
        cute.arch.cluster_arrive_relaxed()

        sA = smem.allocate_tensor(element_type=self.io_dtype, layout=a_smem_layout_staged.outer,
                                  byte_alignment=1024, swizzle=a_smem_layout_staged.inner)
        sB = smem.allocate_tensor(element_type=self.io_dtype, layout=b_smem_layout_staged.outer,
                                  byte_alignment=1024, swizzle=b_smem_layout_staged.inner)
        sY = smem.allocate_tensor(element_type=self.io_dtype, layout=a_smem_layout_staged.outer,
                                  byte_alignment=1024, swizzle=a_smem_layout_staged.inner)
        sP = smem.allocate_tensor(element_type=self.acc_dtype,
                                  layout=cute.make_layout((self.tm, self.bn), stride=(self.p_stride, 1)),
                                  byte_alignment=128)
        sRv = smem.allocate_tensor(element_type=self.acc_dtype, layout=cute.make_layout((self.tm * self.p_stride,)),
                                   byte_alignment=128)
        sW = smem.allocate_tensor(element_type=self.acc_dtype, layout=cute.make_layout((self.kslice,)),
                                  byte_alignment=16)
        rcv = cutlass.Int32(sRv.iterator.toint())
        pb = cutlass.Int32(sP.iterator.toint())
        sw0 = cutlass.Int32(sW.iterator.toint())

        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gY_mkl = cute.local_tile(mY_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        k0 = kr * self.k_tiles
        # The block output's k-tiles of this K slice: the stream-local columns.
        y0 = (kr % (self.ks // self.hc)) * self.k_tiles

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgY = thr_mma.partition_A(gY_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tAsA, tAgA = cpasync.tma_partition(tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                                           cute.group_modes(tCgA, 0, 3))
        tYsY, tYgY = cpasync.tma_partition(tma_atom_y, 0, cute.make_layout(1), cute.group_modes(sY, 0, 3),
                                           cute.group_modes(tCgY, 0, 3))
        tBsB, tBgB = cpasync.tma_partition(tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                                           cute.group_modes(tCgB, 0, 3))
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        if warp_idx == self.tma_warp_id:
            tAgA_slice = tAgA[(None, mt, None, 0)]
            tYgY_slice = tYgY[(None, mt, None, 0)]
            tBgB_slice = tBgB[(None, nt, None, 0)]
            ab_producer.reset()
            pre = []
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = ab_producer.acquire_and_advance()
                cute.copy(tma_atom_b, tBgB_slice[(None, k0 + kk)], tBsB[(None, handle.index)],
                          tma_bar_ptr=handle.barrier)
                pre.append(handle)
            cute.arch.griddepcontrol_wait()
            for kk in cutlass.range_constexpr(self.n_pre):
                handle = pre[kk]
                cute.copy(tma_atom_a, tAgA_slice[(None, k0 + kk)], tAsA[(None, handle.index)],
                          tma_bar_ptr=handle.barrier)
                cute.copy(tma_atom_y, tYgY_slice[(None, y0 + kk)], tYsY[(None, handle.index)],
                          tma_bar_ptr=handle.barrier)
            for k_tile in cutlass.range(self.n_pre, self.k_tiles, 1, unroll=1):
                handle = ab_producer.acquire_and_advance()
                cute.copy(tma_atom_a, tAgA_slice[(None, k0 + k_tile)], tAsA[(None, handle.index)],
                          tma_bar_ptr=handle.barrier)
                cute.copy(tma_atom_y, tYgY_slice[(None, y0 + k_tile)], tYsY[(None, handle.index)],
                          tma_bar_ptr=handle.barrier)
                cute.copy(tma_atom_b, tBgB_slice[(None, k0 + k_tile)], tBsB[(None, handle.index)],
                          tma_bar_ptr=handle.barrier)
            ab_producer.tail()

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)
            tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
            ab_consumer.reset()
            peek = ab_consumer.try_wait()
            acc_pipeline.producer_acquire(acc_producer_state)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for k_tile in cutlass.range(0, self.k_tiles, 1, unroll=1):
                handle = ab_consumer.wait_and_advance(peek)
                # The stage's operand is formed by the transform threads.
                _mbar_wait_par(ardy + handle.index * 8, (k_tile // S) % 2)
                num_kblocks = cute.size(tCrA, mode=[2])
                for kb in cutlass.range(num_kblocks, unroll_full=True):
                    kcrd = (None, None, kb, handle.index)
                    cute.gemm(tiled_mma, tCtAcc, tCrA[kcrd], tCrB[kcrd], tCtAcc)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                handle.release()
                peek = cutlass.Boolean(1)
                if handle.count + 1 < self.k_tiles:
                    peek = ab_consumer.try_wait()
            acc_pipeline.producer_commit(acc_producer_state)
            acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        n_tw: cutlass.Constexpr = 32 * self.tw
        sa0 = cutlass.Int32(sA.iterator.toint())
        sy0 = cutlass.Int32(sY.iterator.toint())
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)
            copy_atom_t2r = utils.sm100.get_tmem_load_op(
                self.cta_tile_shape_mnk, utils.LayoutEnum.ROW_MAJOR, self.acc_dtype, self.acc_dtype, epi_tile, False,
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            tTR_sP = thr_copy_t2r.partition_D(cute.flat_divide(sP, epi_tile))
            frag_shape = tTR_sP[(None, None, None, 0, 0)].shape
            tTR_rAcc = cute.make_rmem_tensor(frag_shape, self.acc_dtype)
            tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
            tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

            self._transform(tidx, kr, nt, mt, m, sa0, sy0, sw0, pb, full_base, ardy, z_base, w_base, x_base, ao_base)

            acc_pipeline.consumer_wait(acc_consumer_state)
            for sub in cutlass.range_constexpr(self.bn // self.epi_cols):
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                cute.autovec_copy(tTR_rAcc, tTR_sP[(None, None, None, 0, sub)])
            _fence_proxy_async_smem()
            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_consumer_state)
            acc_consumer_state.advance()
            # The extra transform warps' sums of squares (fenced) are in sP too.
            cute.arch.barrier(barrier_id=self.epilog_sync_bar_id, number_of_threads=n_tw)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        if cutlass.const_expr(self.tw > 4):
            if warp_idx >= self.xtra_warp0:
                self._transform(tidx - 32 * (self.xtra_warp0 - 4), kr, nt, mt, m, sa0, sy0, sw0, pb, full_base, ardy,
                                z_base, w_base, x_base, ao_base)
                cute.arch.barrier_arrive(barrier_id=self.epilog_sync_bar_id, number_of_threads=n_tw)

        self._push_reduce_fold(tidx, kr, nt, mt, m, mLow, mInj, rmb, rcv, pb, rstd_base)

    @cute.jit
    def _transform(self, ti, kr, nt, mt, m, sa0, sy0, sw0, pb, full_base, ardy, z_base, w_base, x_base, ao_base):
        """Transform thread `ti` (0 .. 32 tw): the 16-byte chunks at physical offset 16 (ti + 32 tw j) of each
        stage tile (tile row (ti >> 3) + 4 tw j, physical chunk ti & 7 of the 128-byte row). Loads every chunk of
        the stage first, then forms them (rows past `m` are TMA zero fill with gate 0: x = a = 0, no store); the
        row's sum of squares of `x` goes to the partial's spare column `bn`."""
        n_tw: cutlass.Constexpr = 32 * self.tw
        S: cutlass.Constexpr = self.num_ab_stage
        # (1 + w) of the K slice (static) before the wait.
        if ti < self.kslice // 8:
            wv = _ldg_nc_v4b(w_base + (cutlass.Int64(kr) * self.kslice + ti * 8) * 2)
            _sts_v4f(sw0 + ti * 32, _one_plus_bf16(wv[0], False), _one_plus_bf16(wv[0], True),
                     _one_plus_bf16(wv[1], False), _one_plus_bf16(wv[1], True))
            _sts_v4f(sw0 + ti * 32 + 16, _one_plus_bf16(wv[2], False), _one_plus_bf16(wv[2], True),
                     _one_plus_bf16(wv[3], False), _one_plus_bf16(wv[3], True))
        cute.arch.barrier(barrier_id=self.fold_bar_id, number_of_threads=n_tw)
        cute.arch.griddepcontrol_wait()
        nch: cutlass.Constexpr = (self.tm * 8) // n_tw
        rstep: cutlass.Constexpr = n_tw // 8
        r0 = ti >> 3
        pc = ti & 7
        # Logical chunk of the thread's A chunks (the 128B swizzle XORs the chunk with the address's
        # 128-byte line index mod 8; rows 8 apart and stages 8 KB apart share it), and the physical
        # chunk of the same logical chunk in the block-output tile.
        q = pc ^ (((sa0 >> 7) + r0) & 7)
        pcy = q ^ (((sy0 >> 7) + r0) & 7)
        stream = kr // (self.ks // self.hc)
        gs = cute.make_rmem_tensor((nch,), self.acc_dtype)
        ssl = cute.make_rmem_tensor((nch,), self.acc_dtype)
        ssh = cute.make_rmem_tensor((nch,), self.acc_dtype)
        for j in cutlass.range_constexpr(nch):
            arow = mt * self.tm + r0 + rstep * j
            gs[j] = cutlass.Float32(0.0)
            ssl[j] = cutlass.Float32(0.0)
            ssh[j] = cutlass.Float32(0.0)
            if arow < m:
                gs[j] = _inject_gate(_ldg_bf16_f32(z_base + (cutlass.Int64(arow) * self.hc + stream) * 2))
        # One chunk a thread (tw 16): a warp whose 4 rows all lie past `m` only passes the stages on.
        busy = cutlass.Boolean(self.diag != "skip")
        if cutlass.const_expr(nch == 1):
            busy = busy & ((mt * self.tm + (ti >> 5) * 4) < m)
        for kt in cutlass.range(0, self.k_tiles, 1, unroll=1):
            stg = kt % S
            _mbar_wait_par(full_base + stg * 8, (kt // S) % 2)
            if busy:
                w0 = _lds_v4f(sw0 + (kt * 64 + q * 8) * 4)
                w1 = _lds_v4f(sw0 + (kt * 64 + q * 8) * 4 + 16)
                ww = [w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3]]
                pas = []
                rws = []
                yws = []
                for j in cutlass.range_constexpr(nch):
                    row = r0 + rstep * j
                    pa = sa0 + stg * self.a_stage_bytes + row * 128 + pc * 16
                    pas.append(pa)
                    if cutlass.const_expr(self.diag == "alu"):
                        rws.append([cutlass.Int32(ti + kt + e) for e in range(4)])
                        yws.append([cutlass.Int32(ti * 3 + kt + e) for e in range(4)])
                    else:
                        rws.append(_lds_v4b(pa))
                        yws.append(_lds_v4b(sy0 + stg * self.a_stage_bytes + row * 128 + pcy * 16))
                for j in cutlass.range_constexpr(nch):
                    row = r0 + rstep * j
                    if cutlass.const_expr(self.diag == "mem"):
                        xw, aw = yws[j], rws[j]
                    else:
                        xw, aw, s0, s1 = _fold8(rws[j], yws[j], gs[j], ww, ssl[j], ssh[j], self.fma)
                        ssl[j] = s0
                        ssh[j] = s1
                    if cutlass.const_expr(self.diag != "alu"):
                        _sts_v4b(pas[j], aw[0], aw[1], aw[2], aw[3])
                    if ((mt * self.tm + row) < m) & ((row + kt) % self.n_tiles == nt) & (self.diag != "alu"):
                        goff = (cutlass.Int64(mt * self.tm + row) * self.k
                                + cutlass.Int64(kr * self.kslice + kt * 64 + q * 8)) * 2
                        _stg_v4b(x_base + goff, xw[0], xw[1], xw[2], xw[3])
                        _stg_v4b(ao_base + goff, aw[0], aw[1], aw[2], aw[3])
                _fence_proxy_async_smem()
            _mbar_arrive(ardy + stg * 8)
        # Per row: the thread's even + odd column sums, then the 8 threads of the row (butterfly: every
        # lane ends with the same bits), into the partial's spare column (the push carries it).
        for j in cutlass.range_constexpr(nch):
            v = _add_rn(ssl[j], ssh[j])
            v = _add_rn(v, _shfl_bfly_f32(v, 1))
            v = _add_rn(v, _shfl_bfly_f32(v, 2))
            v = _add_rn(v, _shfl_bfly_f32(v, 4))
            if pc == 0:
                _sts_f32(pb + ((r0 + rstep * j) * self.p_stride + self.bn) * 4, v)
        _fence_proxy_async_smem()

    @cute.jit
    def _push_reduce_fold(self, tidx, kr, nt, mt, m, mLow, mInj, rmb, rcv, pb, rstd_base):
        R: cutlass.Constexpr = self.tm // self.ks
        row_b: cutlass.Constexpr = self.p_stride * 4
        chunk: cutlass.Constexpr = R * self.p_stride * 4
        qs: cutlass.Constexpr = self.ks // self.hc
        cute.arch.cluster_wait()
        if tidx == 0:
            # The epilogue warps fenced their partial (and sum-of-squares) stores before their barrier.
            for j in cutlass.range_constexpr(self.ks):
                _bulk_s2c(_mapa(rcv + kr * chunk, j), pb + j * chunk, chunk, _mapa(rmb, j))
        _mbar_wait0(rmb)
        cute.arch.cluster_arrive_relaxed()
        row0 = mt * self.tm
        inv_hc = cutlass.Float32(1.0 / self.hc)
        eps = cutlass.Float32(self.eps)
        per: cutlass.Constexpr = R * self.bn
        for it in cutlass.range_constexpr((per + self.threads_per_cta - 1) // self.threads_per_cta):
            f = tidx + it * self.threads_per_cta
            rr = f // self.bn
            col = f - rr * self.bn
            row = kr * R + rr
            if f < per:
                off = rcv + rr * row_b + col * 4
                sso = rcv + rr * row_b + self.bn * 4
                vals = [_lds_f32(off + j * chunk) for j in range(self.ks)]
                sqs = [_lds_f32(sso + j * chunk) for j in range(self.ks)]
                acc = cutlass.Float32(0.0)
                for s in cutlass.range_constexpr(self.hc):
                    # rstd of (row, stream s): its slices' sums of squares in slice order, inject_norm's
                    # instructions; then the stream's partials in slice order times it, the streams in
                    # order (the deferred-rstd form's sum).
                    tot = sqs[s * qs]
                    part = vals[s * qs]
                    for j in cutlass.range_constexpr(1, qs):
                        tot = _add_rn(tot, sqs[s * qs + j])
                        part = _add_rn(part, vals[s * qs + j])
                    rs = _rstd(tot, eps, self.hidden_hex)
                    if (nt == 0) & (col == 0):
                        _stg_f32(rstd_base + (cutlass.Int64(row0 + row) * self.hc + s) * 4, rs)
                    term = _mul_rn(part, rs)
                    if cutlass.const_expr(s == 0):
                        acc = term
                    else:
                        acc = _add_rn(acc, term)
                if row0 + row < m:
                    n = nt * self.bn + col
                    z = acc * inv_hc
                    sg = cutlass.Float32(1.0) / (cutlass.Float32(1.0) + cute.math.exp(-z))
                    if n < self.rank:
                        mLow[(row0 + row, n)] = (z * sg).to(self.io_dtype)
                    if n >= self.rank and n < self.rank + self.hc:
                        mInj[(row0 + row, n - self.rank)] = z.to(self.io_dtype)
        cute.arch.cluster_wait()


#: K1F plans `(BN, KS)` by row count (64-row M tiles, 16-way K so a CTA's K slice lies in one
#: stream): 7 x 16 = 112 CTAs up to 64 rows, 3 x 16 x 2 = 96 at 65..128, 3 x 16 x 3 = 144 at 129..192.
FOLD_PLANS = ((64, (48, 16)), (128, (112, 16)), (192, (112, 16)))
FOLD_MAX_ROWS = FOLD_PLANS[-1][0]
_COMPILED_FOLD: dict = {}


def fold_plan(rows: int) -> tuple[int, int]:
    return next(p for hi, p in FOLD_PLANS if rows <= hi)


def _launcher_fold(bn, ks, hc, rank, k, fold, fma, ptrs, tw=4, diag=""):
    """`ptrs`: `(r, weight, low tensor, inject, y, z, norm weight, x, a, rstd)`."""
    key = (bn, ks, hc, rank, k, fold, fma, tw, diag)
    fn = _COMPILED_FOLD.get(key)
    if fn is None:
        kern = HcDecodeTcFirstFoldKernel(bn, ks, hc, rank, rank + hc, k, fold, fma=fma, tw=tw, diag=diag)
        gmem = cute.AddressSpace.gmem
        bf = lambda p, al=16: make_ptr(cutlass.BFloat16, p, gmem, assumed_align=al)  # noqa: E731
        cptrs = [
            bf(ptrs[0]), bf(ptrs[1]),
            from_dlpack(ptrs[2], assumed_align=16).mark_layout_dynamic(leading_dim=1),
            bf(ptrs[3], 2), bf(ptrs[4]), bf(ptrs[5], 2), bf(ptrs[6]), bf(ptrs[7]), bf(ptrs[8]),
            make_ptr(cutlass.Float32, ptrs[9], gmem, assumed_align=16),
        ]
        fn = cute.compile(kern, MAX_ROWS, *cptrs, stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                          options="--opt-level 2 --enable-tvm-ffi")
        _COMPILED_FOLD[key] = fn
    return fn


def hc_first_fold(hc, y, gate_logits, norm_weight, w_cat, rank, hc_count, eps, plan=None, fma=True, tw=4, diag=""):
    """K1F: `hc [T, C*H]` (the residual streams), `y [T, H]` (the block output), `gate_logits [T, C]`
    (bf16, the injection logits of this site's previous read), `norm_weight [C*H]` bf16, `w_cat
    [R + C, C*H]` (row-major `[down; inject]`). Returns `(x, a, low, z, rstd)`: the write-back
    (bitwise `qwen4_exp_hc_inject_norm`'s `hc_out`), `a = bf16(x * (1 + w))`, `low = silu(L / C)`,
    the injection logits `z = L[:, R:] / C` (bf16) and `rstd` fp32 `[T rounded up to 64, C]` with
    `L = sum_s rstd[:, s] * (a[:, s] @ w_cat[:, s]^T)`."""
    rows, k = hc.shape
    hidden = k // hc_count
    bn, ks = plan or fold_plan(rows)
    dev, dt = hc.device, hc.dtype
    x = torch.empty_like(hc)
    a = torch.empty_like(hc)
    low = torch.empty((rows, rank), dtype=dt, device=dev)
    z = torch.empty((rows, hc_count), dtype=dt, device=dev)
    # Whole M tiles of the up/mean that reads it (64 rows up to 64, else 128).
    rstd = torch.empty((-(-rows // 64) * 64 if rows <= 64 else -(-rows // 128) * 128, hc_count),
                       dtype=torch.float32, device=dev)
    if rows > 0:
        ptrs = (hc.data_ptr(), w_cat.data_ptr(), low, z.data_ptr(), y.data_ptr(), gate_logits.data_ptr(),
                norm_weight.data_ptr(), x.data_ptr(), a.data_ptr(), rstd.data_ptr())
        fn = _launcher_fold(bn, ks, hc_count, rank, k, (hidden, float(eps)), bool(fma), ptrs, tw, diag)
        fn(rows, *ptrs)
    return x, a, low, z, rstd
