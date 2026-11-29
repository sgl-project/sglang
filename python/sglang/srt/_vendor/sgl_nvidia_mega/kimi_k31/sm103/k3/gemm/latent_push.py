# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""TP-sharded MLA latent projection: the folded [qkv-a | gate | wk | weights_proj | pad] split-K GEMM where each TP
rank streams only its share of the replicated 2112-row qkv-a block and all-gathers the latent from its epilogue.

The folded MLA projection (``projection.PreparedProjection`` over the packed [3840, 7168] weight at TP8) computes the
2112 qkv-a columns (q-LoRA 1536 + compressed KV 512 + rope 64) on every rank: 30 MB of the 55 MB it streams per layer
are the same on all ranks. Here the 33 qkv-a M tiles (64 rows each) split over the TP ranks (5 / 4 / ... tiles), the
gate / wk / weights_proj tiles stay per rank, and the GEMM's owner CTA of a qkv-a tile multicasts its BF16 tile into
every rank's copy of a symmetric Lamport box (``LatentBox``), at the same columns the replicated GEMM writes. The
consumers (the MLA query and the index front) poll the latent columns of the box row until no 32-bit word is the
sentinel; the local columns (gate, wk, weights_proj) are plain stores, complete at the GEMM's grid end as before.

Numerics: bitwise the folded projection. The main loop, split-K cluster reduction and BF16 rounding are SplitKGemm's
own warps with the same tactic, so every output column is the same FP32 sum in the same order; only the M tile a
column lives in moves. Negative-zero BF16 halves are sent as +0 (the box's sentinel is the pair (+0, -0)); a GEMM
over real activations does not produce -0.

Protocol (per MLA layer, parity = the layer's MLA ordinal % PARITIES; 24 MLA layers a step, a multiple of PARITIES, so
the sequence continues across steps): the push of layer L writes parity L % 3 and re-arms parity (L + 1) % 3, the
parity of layer L - 2, whose readers completed before this grid started (layer L - 2's MLA core starts only after both
readers: the index front joins the main stream before it and the core follows the query's QueryWait; every later
main-stream kernel starts after it), so the re-arm needs no PDL wait and runs from the kernel's start. Only the latent
owner CTAs re-arm (warp 3, idle in SplitKGemm), each its slice, then fence.sys, so every push of the CTA is ordered
after its re-arm. Before an owner CTA pushes, its warp 3 also waits until row 0 of every qkv-a tile of the previous
layer's parity (L - 1) % 3 is published in this rank's box: each of those chunks was pushed by a peer owner CTA after
that CTA re-armed its slice of parity L % 3, so this push lands in every peer's box after the peer's re-arm, whatever
the readers read. Data that landed a layer ago: the wait is off the critical path. ``LatentBox.arm`` publishes row 0
of parity 2 (the virtual layer -1).

Requirement: the projection of MLA layer L + 1 starts after the projection of layer L completed (the verify's MLA query
runs between them and releases its dependents only after its PDL wait), so layer L's warp-3 wait has ended before layer
L + 1 re-arms that parity. Back-to-back pushes with no such kernel between them can race."""

from functools import cache

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op
import torch

from ..common.host import architecture
from ..common.primitives import load_vector, published, wait_deadline_check, wait_deadline_start
from ..common.host import stream as current_stream
from .projection import matrix_view, weight_map
from .splitk import (
    OWNER_RANK,
    SplitKGemm,
    SplitKTactic,
    _fence_tcgen05,
    _smem,
    _store_shared_remote_v4,
    _wait_cluster,
)

QKV_A_COLUMNS = 2112  # q-LoRA 1536 + compressed KV 512 + rope 64: the replicated latent
LATENT_CHUNKS = QKV_A_COLUMNS // 8  # 16 B chunks per box row
SENTINEL = 0x80000000  # BF16 pair (+0, -0): a pushed pair never carries -0
PARITIES = 3  # box parities: layer L writes L % 3, re-arms (L + 1) % 3 (layer L - 2's)
_SYNC_STAGED, _SYNC_REARMED = 6, 7  # named barriers: epilogue warps; warp 3 + epilogue warps


def _asm(code, constraints, operands, loc, ip):
    llvm.inline_asm(
        None, operands, code, constraints, has_side_effects=True,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _push16(mc, smem, *, loc=None, ip=None):
    """Multicast the 16 B at shared ``smem`` to ``mc`` (every rank's box), -0 halves made +0."""
    code = "{ .reg .b32 w<4>, t; .reg .pred p; ld.shared.v4.b32 {w0, w1, w2, w3}, [$1]; "
    for w in ("w0", "w1", "w2", "w3"):
        code += f"and.b32 t, {w}, 0xffff; setp.eq.u32 p, t, 0x8000; @p and.b32 {w}, {w}, 0xffff0000; "
        code += f"shr.u32 t, {w}, 16; setp.eq.u32 p, t, 0x8000; @p and.b32 {w}, {w}, 0xffff; "
    code += "multimem.st.relaxed.sys.global.v4.bf16x2 [$0], {w0, w1, w2, w3}; }"
    _asm(code, "l,r", [mc.ir_value(), smem.toint().ir_value()], loc, ip)


@dsl_user_op
def _rearm16(address, *, loc=None, ip=None):
    code = "{ .reg .b32 s; mov.b32 s, 0x80000000; st.global.v4.b32 [$0], {s, s, s, s}; }"
    _asm(code, "l", [address.ir_value()], loc, ip)


@dsl_user_op
def _fence_sys(*, loc=None, ip=None):
    _asm("fence.acq_rel.sys;", "", [], loc, ip)


@dsl_user_op
def _bar_sync(barrier, threads, *, loc=None, ip=None):
    _asm(f"bar.sync {barrier}, {threads};", "", [], loc, ip)


@dsl_user_op
def _bar_arrive(barrier, threads, *, loc=None, ip=None):
    _asm(f"bar.arrive {barrier}, {threads};", "", [], loc, ip)


def latent_tiles(tp, rank, tile_rows=64):
    """(first qkv-a M tile, tiles) of ``rank``: the 33 tiles of 64 rows split as evenly as possible, the remainder on
    the lowest ranks (TP8: 5, 4, ..., 4; TP16: 3, 2, ..., 2)."""
    total = QKV_A_COLUMNS // tile_rows
    if total * tile_rows != QKV_A_COLUMNS:
        raise ValueError(f"qkv-a rows {QKV_A_COLUMNS} are not a multiple of the M tile {tile_rows}")
    base, extra = divmod(total, tp)
    first = rank * base + min(rank, extra)
    return first, base + (rank < extra)


class LatentPushGemm(SplitKGemm):
    def __init__(self, *, tactic, deadline_ns=0):
        super().__init__(tactic=tactic)
        self.deadline_ns = deadline_ns

    """SplitKGemm over a tile map: block x < ``n_lat`` computes qkv-a M tile ``lat0`` + x and multicasts it into
    every rank's box at ``mc`` (owner CTA, after its warp 3 re-armed its slice of the other parity at ``rearm``);
    block x >= ``n_lat`` computes M tile ``loc0`` + x - ``n_lat`` into the local output (``c``, the box's local
    copy) as SplitKGemm does. ``c`` and the box parities share one row pitch."""

    @cute.experimental.jit
    def __call__(
        self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor,
        a_map: cutlass.Int64, mc: cutlass.Int64, rearm: cutlass.Int64, prev: cutlass.Int64,
        tiles: cutlass.Int32, n_lat: cutlass.Int32, lat0: cutlass.Int32, loc0: cutlass.Int32,
        cap: cutlass.Int32, stream: _cuda.CUstream,
    ):  # fmt: skip
        self.kernel(a, b, c, bias, a_map, mc, rearm, prev, n_lat, lat0, loc0, cap).launch(
            grid=(tiles, cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(
        self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor,
        a_map: cutlass.Int64, mc: cutlass.Int64, rearm: cutlass.Int64, prev: cutlass.Int64,
        n_lat: cutlass.Int32, lat0: cutlass.Int32, loc0: cutlass.Int32, cap: cutlass.Int32,
    ):  # fmt: skip
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group,
            self.mma_tiler_mn,
        )  # fmt: skip

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # The M tile of this block: a qkv-a tile of this rank's share, else a local (gate / wk / weights_proj) tile.
        latent = bidx < n_lat
        m_tile = loc0 + bidx - n_lat
        if latent:
            m_tile = lat0 + bidx

        shape = (tiled_mma, mnk_tiler, ab_dtype, stages)
        sA = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_a(*shape))
        sB = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        bar_full = _smem(cutlass.Int64, stages, 8).iterator
        bar_empty = _smem(cutlass.Int64, stages, 8).iterator
        bar_tma_epilog = _smem(cutlass.Int64, 1, 8).iterator  # FlashInfer's bias
        bar_mma_epilog = _smem(cutlass.Int64, 1, 8).iterator
        bar_tmem_alloc = _smem(cutlass.Int64, 1, 8).iterator
        tmem_base_ptr = _smem(cutlass.Int32, 1, 4).iterator
        # The owner's BF16 tile, M-major as the output, for the 16 B multicast chunks.
        staged = _smem(
            mC.element_type, None, 128,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
        )  # fmt: skip
        mailbox, bar_reduce = sA, bar_mma_epilog  # split 1: compile-time dead
        if cutlass.const_expr(self.split_k > 1):
            mailbox = _smem(cutlass.Float32, self.mailbox_elements, 128)
            bar_reduce = _smem(cutlass.Int64, 1, 8).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                if cutlass.const_expr(self.split_k > 1):
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        tiles = (k_tile_start, k_tile_count)
        pusher = latent & (split_rank == OWNER_RANK)
        if warp_idx == 0:
            self.weight_warp(bar_full, bar_empty, sA, a_map, m_tile * self.cta_m, *tiles)
        elif warp_idx == 1:
            b_tile = cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.activation_warp(bar_full, bar_empty, b_tile, sB, b_map, *tiles)
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_warp(
                bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB,
                tmem_base_ptr, acc_layout, k_blocks, k_tile_count,
            )  # fmt: skip
        elif warp_idx == 3:
            if pusher:
                self.rearm_warp(mC, rearm, prev, cap, n_lat, bidx, n_idx)
        else:
            tile = cute.local_tile(mC, (self.cta_m, self.cta_n), (m_tile, n_idx, l_idx))
            self.push_epilog_warp(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, tile,
                cute.arch.thread_idx()[0] - 128, mC.element_type,
                utils.LayoutEnum.from_tensor(mC), mailbox, bar_reduce, split_rank,
                staged, mC, mc, latent, m_tile, n_idx,
            )  # fmt: skip

    @cute.experimental.jit
    def rearm_warp(
        self, mC: cute.Tensor, rearm: cutlass.Int64, prev: cutlass.Int64, cap: cutlass.Int32,
        n_lat: cutlass.Int32, bidx: cutlass.Int32, n_idx: cutlass.Int32,
    ):  # fmt: skip
        """This owner CTA's slice of the next parity's latent rows [0, cap) x columns [0, 2112): sentinel 16 B stores
        from the kernel's start (that parity's readers, MLA layer L - 2's, are done: see the module docstring), then
        fence.sys; then the wait for row 0 of the previous parity (``prev``, every peer's re-arm of this push's
        parity), then release the epilogue's pushes."""
        lane = cute.arch.lane_idx()
        pitch = mC.layout.stride[1]
        owners = n_lat * cute.ceil_div(mC.layout.shape[1], self.cta_n)
        owner = bidx * cute.ceil_div(mC.layout.shape[1], self.cta_n) + n_idx
        total = cap * LATENT_CHUNKS
        per = (total + owners - 1) // owners
        first = owner * per
        for chunk in cutlass.range(first + lane, first + per, 32, unroll=1):
            if chunk < total:
                row, column = chunk // LATENT_CHUNKS, chunk % LATENT_CHUNKS
                offset = Int64(row) * Int64(pitch) + Int64(column * 8)
                _rearm16(rearm + offset * 2)
        _fence_sys()
        per_lane: cutlass.Constexpr = -(-LATENT_CHUNKS // 32)
        # chunk lane + 32 i of row 0; the last pass's lanes 8.. re-poll its first 8 chunks (264 = 8 x 32 + 8)
        sources = [
            prev + Int64(((lane if 32 * i + 32 <= LATENT_CHUNKS else lane % (LATENT_CHUNKS - 32 * i)) + 32 * i) * 16)
            for i in range(per_lane)
        ]
        started = wait_deadline_start(self.deadline_ns)
        polls = Int32(0)
        # all of the lane's chunks in flight; while any is the sentinel all are read again (one round trip a retry)
        words = tuple(w for s in sources for w in load_vector(s, cache="volatile"))
        while not published(words):
            polls = wait_deadline_check(started, polls, self.deadline_ns)
            words = tuple(w for s in sources for w in load_vector(s, cache="volatile"))
        _bar_arrive(_SYNC_REARMED, 160)

    @cute.experimental.jit
    def push_epilog_warp(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr,
        acc_layout: cutlass.Constexpr, gD_tile: cute.Tensor, epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr, d_layout: cutlass.Constexpr, mailbox, bar_reduce,
        split_rank: cutlass.Int32, staged: cute.Tensor, mC: cute.Tensor, mc: cutlass.Int64,
        latent, m_tile: cutlass.Int32, n_idx: cutlass.Int32,
    ):  # fmt: skip
        """SplitKGemm.epilog_warp; the owner of a qkv-a tile stages its BF16 tile in SMEM and multicasts it."""
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _fence_tcgen05()

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.cta_n)
        load_op = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype, self.acc_dtype,
            epi_tile, False,
        )  # fmt: skip
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(load_op, acc_view)
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rmem = cute.AddressSpace.rmem
        rAcc = cute_ext.allocate(self.acc_dtype, rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _fence_tcgen05()
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        if cutlass.const_expr(self.split_k > 1):
            vpt = cutlass.const_expr(cute.size(rmem_layout))
            vpp = cutlass.const_expr(self.epilog_threads * vpt)
            if split_rank != OWNER_RANK:
                for i in cutlass.range_constexpr(0, vpt, 4):
                    words = (rAcc[i], rAcc[i + 1], rAcc[i + 2], rAcc[i + 3])
                    slot = mailbox.iterator + (split_rank - Int32(1)) * vpp
                    slot = slot + epi_tid * vpt + i
                    _store_shared_remote_v4(*words, slot, bar_reduce, Int32(OWNER_RANK))
            else:
                if epi_tid == 0:
                    expected = self.expected_transaction_bytes
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, expected)
                _wait_cluster(bar_reduce, Int32(0))
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for i in cutlass.range_constexpr(vpt):
                        rAcc[i] = rAcc[i] + mailbox[peer * vpp + epi_tid * vpt + i]

        if split_rank == OWNER_RANK:
            rD.store(rAcc.load().to(c_dtype))
            if latent:
                cute_ext.partition_and_copy(thr_t2r, rD, staged)
                _bar_sync(_SYNC_STAGED, 128)  # every epilogue thread's values are in SMEM
                _bar_sync(_SYNC_REARMED, 160)  # warp 3's re-arm slice is globally visible
                pitch = mC.layout.stride[1]
                rows = mC.layout.shape[1]
                chunks = self.cta_m // 8
                for chunk in cutlass.range(epi_tid, self.cta_n * chunks, 128, unroll=1):
                    n, j = chunk // chunks, chunk % chunks
                    row = n_idx * self.cta_n + n
                    if row < rows:
                        column = m_tile * self.cta_m + j * 8
                        offset = Int64(row) * Int64(pitch) + Int64(column)
                        _push16(mc + offset * 2, staged.iterator + (n * self.cta_m + j * 8))
            else:
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, 0])


@cache
def compile_push(tactic, arch, deadline_ns=0):
    """Code-only cache, as projection.compile_projection (``deadline_ns``: the peer wait's fail-stop)."""

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0)
    kernel = LatentPushGemm(tactic=SplitKTactic(*tactic), deadline_ns=deadline_ns)
    i32, i64 = cutlass.Int32(0), cutlass.Int64(0)
    args = (fake(1), fake(1), y, y, i64, i64, i64, i64, i32, i32, i32, i32, i32, make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


class PreparedLatentProjection:
    """The folded MLA projection of one layer as LatentPushGemm, per verify width: ``weight`` the packed
    [qkv-a | gate | wk | weights_proj | pad] rows (every rank's full weight; this rank streams its qkv-a tiles
    ``latent_tiles(tp, rank)`` and the rows from 2112), ``policies`` {rows: tactic} (the folded projection's own, so
    the columns are bitwise), ``box`` the LatentBox and ``parity`` this layer's. ``run`` returns the box view
    [rows, pitch] the consumers read (latent columns polled, the others local)."""

    def __init__(self, weight, policies, box, parity, tp, rank, deadline_ns=0):
        if weight.dim() != 2 or weight.dtype != torch.bfloat16 or weight.stride(1) != 1:
            raise ValueError("latent projection: a row-major BF16 [N, K] weight")
        rows = int(weight.shape[0])
        if rows != box.pitch or rows % 64 or rows <= QKV_A_COLUMNS:
            raise ValueError(f"latent projection: {rows} weight rows, box pitch {box.pitch}")
        for batch, tactic in policies.items():
            if tactic[0] != 64:
                raise ValueError(f"latent projection: B{batch} tactic {tactic} has no 64-row M tile")
            if batch > box.cap:
                raise ValueError(f"latent projection: B{batch} exceeds the box's {box.cap} rows")
        self.weight, self.device, self.policies = weight, weight.device, dict(policies)
        self.box, self.parity, self.deadline_ns = box, parity, int(deadline_ns)
        self.lat0, self.n_lat = latent_tiles(tp, rank)
        self.loc0 = QKV_A_COLUMNS // 64
        self.tiles = self.n_lat + (rows - QKV_A_COLUMNS) // 64
        self.weight_view = matrix_view(weight)
        self.kernels, self.a_map = {}, None
        self.rearm_rows = box.cap  # rows of the other parity this projection re-arms (all the box's)

    def prepare(self):
        arch = architecture(self.device)
        with torch.accelerator.device_index(self.device.index):
            for batch, tactic in self.policies.items():
                self.kernels[batch] = compile_push(tuple(tactic), arch, self.deadline_ns)
            self.a_map = weight_map(self.weight, 64)
        return self

    def run(self, x, out=None):
        """``x`` [rows, 7168] -> the box view of this layer's parity (``out`` unused)."""
        b = x.shape[0]
        if b not in self.kernels or x.shape[1] != self.weight.shape[1]:
            raise ValueError(f"latent projection input {tuple(x.shape)}: prepared {sorted(self.kernels)}")
        view = self.box.view(self.parity, b)
        y = matrix_view(view, output=True)
        self.kernels[b](
            self.weight_view, matrix_view(x), y, y, cutlass.Int64(self.a_map.data_ptr()),
            cutlass.Int64(self.box.mc(self.parity)), cutlass.Int64(self.box.local((self.parity + 1) % PARITIES)),
            cutlass.Int64(self.box.local((self.parity + PARITIES - 1) % PARITIES)),
            cutlass.Int32(self.tiles), cutlass.Int32(self.n_lat), cutlass.Int32(self.lat0),
            cutlass.Int32(self.loc0), cutlass.Int32(self.rearm_rows), current_stream(self.device),
        )  # fmt: skip
        return view
