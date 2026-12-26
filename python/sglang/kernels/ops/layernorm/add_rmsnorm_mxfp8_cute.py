# SPDX-License-Identifier: Apache-2.0
"""Residual add + RMSNorm for 1-384 decode rows, as BF16 or as the MXFP8
input of the next GEMM.

``residual = bf16(x + residual)`` in place, then the norm of the unrounded sum
rounded to BF16. Either that is written over ``x``, or it is quantized: E4M3
values ``[rows, hidden]`` and UE8M0 scales in FlashInfer's 128x4 swizzle (whole
128-row tiles, padding scales zeroed), and no BF16 norm is written.

The bytes are those of FlashInfer's CuTe DSL ``FusedAddRMSNormKernel``
(followed by ``mxfp8_quantize``) for whichever FlashInfer is installed. With
``threads_per_row`` at that kernel's own value this kernel takes its tile
geometry and calls its row reduction. A wider row (one row per CTA) gives each
thread fewer elements; the sum of squares is then still accumulated by that
kernel's thread count, each of those threads reading the squares' operands back
from shared memory in the order it would have held them. One thread holds 8
contiguous elements per pass, so a 32-element scale group is 4 neighbouring
lanes.
"""

from __future__ import annotations

import functools
import operator

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel
from flashinfer.norm.kernels.rmsnorm import RMSNormKernel
from flashinfer.norm.utils import (
    block_reduce_multirow,
    cvt_and_store_8xf32_to_e4m3_hw,
    get_ptr_as_int64,
    get_sm_version,
    predicate_k,
    row_reduce_sum_multirow,
    warp_reduce,
)
from flashinfer.utils import device_support_pdl

TILE_ROWS = 128  # rows of one tile of the scale swizzle
# 48 requests (the decode CUDA graph limit of the recipes) x 8 target-verify rows
MAX_ROWS = 3 * TILE_ROWS
_GROUP = 32  # elements per MXFP8 scale
_VEC = 8  # elements a thread holds per pass
THREADS_PER_ROW = (64, 128, 256)


def _asm(result, operands, text, constraints, side_effects):
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _f32_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    value = Float32(x).ir_value(loc=loc, ip=ip)
    return Int32(_asm(T.i32(), [value], "mov.b32 $0, $1;", "=r,f", False))


@dsl_user_op
def _bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    value = Int32(x).ir_value(loc=loc, ip=ip)
    return Float32(_asm(T.f32(), [value], "mov.b32 $0, $1;", "=f,r", False))


@dsl_user_op
def _amax(acc: Float32, x: Float32, *, loc=None, ip=None) -> Float32:
    """``max(acc, |x|)`` as two instructions. The DSL's own ``max`` carries
    NaN handling that made this loop a third of the kernel."""
    operands = [
        Float32(acc).ir_value(loc=loc, ip=ip),
        Float32(x).ir_value(loc=loc, ip=ip),
    ]
    text = "{ .reg .f32 a; abs.f32 a, $2; max.f32 $0, $1, a; }"
    return Float32(_asm(T.f32(), operands, text, "=f,f,f", False))


@dsl_user_op
def _fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    operands = [
        Float32(a).ir_value(loc=loc, ip=ip),
        Float32(b).ir_value(loc=loc, ip=ip),
    ]
    return Float32(_asm(T.f32(), operands, "max.f32 $0, $1, $2;", "=f,f,f", False))


@dsl_user_op
def _store_u8(value: Int32, addr: Int64, *, loc=None, ip=None):
    operands = [
        Int32(value).ir_value(loc=loc, ip=ip),
        Int64(addr).ir_value(loc=loc, ip=ip),
    ]
    _asm(None, operands, "st.global.b8 [$1], $0;", "r,l", True)


@dsl_user_op
def _store_u32(value: Int32, addr: Int64, *, loc=None, ip=None):
    operands = [
        Int32(value).ir_value(loc=loc, ip=ip),
        Int64(addr).ir_value(loc=loc, ip=ip),
    ]
    _asm(None, operands, "st.global.b32 [$1], $0;", "r,l", True)


class AddRMSNormMxfp8Kernel(FusedAddRMSNormKernel):
    """``mQ`` / ``mS`` are the E4M3 values and the scales as bytes; without
    ``mxfp8`` they are unused and the BF16 norm goes to ``mX``."""

    def __init__(
        self,
        dtype,
        H: int,
        weight_bias: float,
        sm_version: int,
        early_release: bool,
        threads_per_row: int = 0,
        mxfp8: bool = True,
        add_shared: bool = False,
    ):
        super().__init__(dtype, H, weight_bias, sm_version=sm_version)
        self.early_release = early_release
        self.mxfp8 = mxfp8
        # A second addend: x is bf16(x + shared) before the residual add.
        self.add_shared = add_shared
        # The geometry whose summation order the result keeps.
        self.sum_threads = self.threads_per_row
        self.sum_vec_blocks = self.num_vec_blocks
        self.wide = threads_per_row not in (0, self.sum_threads)
        # What the epilogue is written for; H = 6144 on SM100 gives 1 CTA per
        # 2 rows, 64 threads per row, 12 passes.
        ok = (
            self.cluster_n == 1
            and self.use_async_copy
            and self.vec_size == _VEC
            and self.threads_per_row % 32 == 0
            and self.num_threads == TILE_ROWS
            and self.cols_per_tile == H
            and H % 128 == 0
        )
        if self.wide:
            vectors = self.sum_threads * self.sum_vec_blocks
            ok = (
                ok
                and threads_per_row in THREADS_PER_ROW
                and threads_per_row > self.sum_threads
                and vectors % threads_per_row == 0
            )
        if not ok:
            raise NotImplementedError(
                f"no norm kernel for hidden size {H}, {threads_per_row} threads per row"
            )
        if self.wide:
            self.threads_per_row = self.num_threads = threads_per_row
            self.rows_per_block = 1
            self.warps_per_row = threads_per_row // 32
            self.num_vec_blocks = vectors // threads_per_row

    def _smem_size_in_bytes(self) -> int:
        # x and residual tiles, the reduction buffer, and the f32 sum of a row.
        tile = self.rows_per_block * self.cols_per_tile * 2
        tiles = 3 if self.add_shared else 2
        return tiles * tile + self.num_threads // 32 * 4 + (self.H * 4 + 16) * self.wide

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mA: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        M: Int64,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        tv_shape, tv_stride = RMSNormKernel._make_tv_layout(
            self.threads_per_row,
            self.rows_per_block,
            self.vec_size,
            self.num_vec_blocks,
        )
        tv_layout = cute.make_layout(tv_shape, stride=tv_stride)
        tiler_mn = (self.rows_per_block, self.cols_per_tile)
        # With MXFP8 one more CTA than the rows need: it zeroes the padding
        # scales.
        self.kernel(
            mX, mA, mR, mW, mQ, mS, M, eps, enable_pdl, tv_layout, tiler_mn
        ).launch(
            grid=[cute.ceil_div(M, self.rows_per_block) + int(self.mxfp8), 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mA: cute.Tensor,
        mR: cute.Tensor,
        mW: cute.Tensor,
        mQ: cute.Tensor,
        mS: cute.Tensor,
        M: Int64,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        tv_layout: cute.Layout,
        tiler_mn: cute.Shape,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(enable_pdl and self.early_release):
            cute.arch.griddepcontrol_launch_dependents()

        H = self.H
        threads_per_row = tv_layout.shape[0][0]
        rows_per_block = tiler_mn[0]
        warps_per_row = threads_per_row // 32
        num_vec_blocks = self.num_vec_blocks

        smem = cutlass.utils.SmemAllocator()
        sX = smem.allocate_tensor(
            mX.element_type,
            cute.make_ordered_layout(tiler_mn, order=(1, 0)),
            byte_alignment=16,
        )
        sR = smem.allocate_tensor(
            mR.element_type,
            cute.make_ordered_layout(tiler_mn, order=(1, 0)),
            byte_alignment=16,
        )
        reduction_buffer = smem.allocate_tensor(
            Float32,
            cute.make_layout((rows_per_block, warps_per_row)),
            byte_alignment=4,
        )
        if cutlass.const_expr(self.wide):
            sH = smem.allocate_tensor(
                Float32, cute.make_layout((H,)), byte_alignment=16
            )

        idX = cute.make_identity_tensor(mX.shape)
        gX = cute.local_tile(mX, tiler_mn, (bidx, 0))
        gR = cute.local_tile(mR, tiler_mn, (bidx, 0))
        cX = cute.local_tile(idX, tiler_mn, (bidx, 0))
        mW_2d = cute.make_tensor(
            mW.iterator,
            cute.prepend(mW.layout, cute.make_layout((tiler_mn[0],), stride=(0,))),
        )
        gW = cute.local_tile(mW_2d, tiler_mn, (0, 0))

        copy_bits = self.copy_bits
        copy_sync = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), mX.element_type, num_bits_per_copy=copy_bits
        )
        copy_async = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(), mX.element_type, num_bits_per_copy=copy_bits
        )
        thr_load = cute.make_tiled_copy(copy_async, tv_layout, tiler_mn).get_slice(tidx)
        thr_sync = cute.make_tiled_copy(copy_sync, tv_layout, tiler_mn).get_slice(tidx)

        tXgX = thr_load.partition_S(gX)
        tXcX = thr_load.partition_S(cX)
        tXrX = cute.make_fragment_like(tXgX)
        tRgR = thr_load.partition_S(gR)
        tRrR = cute.make_fragment_like(tRgR)
        tXsX = thr_load.partition_D(sX)
        tRsR = thr_load.partition_D(sR)
        tWgW = thr_sync.partition_S(gW)
        tWrW = cute.make_fragment_like(tWgW)
        tXrW = thr_load.retile(tWrW)
        if cutlass.const_expr(self.add_shared):
            sA = smem.allocate_tensor(
                mA.element_type,
                cute.make_ordered_layout(tiler_mn, order=(1, 0)),
                byte_alignment=16,
            )
            tAgA = thr_load.partition_S(cute.local_tile(mA, tiler_mn, (bidx, 0)))
            tAsA = thr_load.partition_D(sA)
            tArA = cute.make_fragment_like(tAgA)
        tRgO = thr_sync.partition_D(gR)
        tRrO = cute.make_fragment_like(tRgO)

        tXpX = predicate_k(tXcX, limit=H)
        tWpW = predicate_k(thr_sync.partition_S(cX), limit=H)
        row_in_bounds = tXcX[(0, 0), 0, 0][0] < M

        # The weight is a model constant: load it while the previous launch,
        # which writes x, is still finishing.
        cute.copy(copy_sync, tWgW, tWrW, pred=tWpW)
        if enable_pdl:
            cute.arch.griddepcontrol_wait()

        # Load x and the residual, write their sum back, reduce its squares.
        if row_in_bounds:
            cute.copy(copy_async, tXgX, tXsX, pred=tXpX)
            cute.copy(copy_async, tRgR, tRsR, pred=tXpX)
            if cutlass.const_expr(self.add_shared):
                cute.copy(copy_async, tAgA, tAsA, pred=tXpX)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.autovec_copy(tXsX, tXrX)
        cute.autovec_copy(tRsR, tRrR)

        x = tXrX.load().to(Float32)
        if cutlass.const_expr(self.add_shared):
            # The separate BF16 add this replaces rounds its sum to BF16.
            cute.autovec_copy(tAsA, tArA)
            x = (x + tArA.load().to(Float32)).to(mX.element_type).to(Float32)
        h = x + tRrR.load().to(Float32)
        tRrO.store(h.to(mR.element_type))
        if row_in_bounds:
            cute.copy(copy_sync, tRrO, tRgO, pred=tXpX)

        if cutlass.const_expr(self.wide):
            sum_sq = self._row_sum_sq(h, sH, reduction_buffer, tXrX.shape)
        else:
            sum_sq = row_reduce_sum_multirow(
                h * h, threads_per_row, reduction_buffer, None, 1
            )
        rstd = cute.math.rsqrt(sum_sq / Float32(H) + eps, fastmath=True)
        cute.arch.barrier()

        # The norm as the BF16 the plain kernel stores, then its MXFP8.
        w = tXrW.load().to(Float32)
        y = h * rstd * (w + Float32(self.weight_bias))
        if cutlass.const_expr(not self.mxfp8):
            tXgO = thr_sync.partition_D(gX)
            tXrO = cute.make_fragment_like(tXgO)
            tXrO.store(y.to(mX.element_type))
            if row_in_bounds:
                cute.copy(copy_sync, tXrO, tXgO, pred=tXpX)
        else:
            self._store_mxfp8(y, tXrX.shape, mQ, mS, M, tidx, bidx)

        if cutlass.const_expr(enable_pdl and not self.early_release):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _row_sum_sq(self, h, sH: cute.Tensor, reduction_buffer: cute.Tensor, shape):
        """The row's sum of squares in the order ``sum_threads`` threads of
        ``sum_vec_blocks`` passes each reduce it."""
        tidx, _, _ = cute.arch.thread_idx()
        tH = cute.make_rmem_tensor(shape, Float32)
        tH.store(h)
        for v in cutlass.range_constexpr(self.num_vec_blocks):
            for e in cutlass.range_constexpr(_VEC):
                sH[(v * self.threads_per_row + tidx) * _VEC + e] = tH[v * _VEC + e]
        cute.arch.barrier()

        local = Float32(0.0)
        if tidx < self.sum_threads:
            tC = cute.make_rmem_tensor(((_VEC, self.sum_vec_blocks), 1, 1), Float32)
            for v in cutlass.range_constexpr(self.sum_vec_blocks):
                for e in cutlass.range_constexpr(_VEC):
                    tC[v * _VEC + e] = sH[(v * self.sum_threads + tidx) * _VEC + e]
            c = tC.load()
            local = (c * c).reduce(
                cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
            )
        warp_val = warp_reduce(local, operator.add, width=32)
        # The other warps add zeros, after the sum of the first sum_threads / 32.
        return block_reduce_multirow(
            warp_val, operator.add, reduction_buffer, Float32(0.0)
        )

    @cute.jit
    def _store_mxfp8(self, y, shape, mQ: cute.Tensor, mS: cute.Tensor, M, tidx, bidx):
        H = self.H
        threads_per_row = self.threads_per_row
        rows_per_block = self.rows_per_block
        num_vec_blocks = self.num_vec_blocks
        tY = cute.make_rmem_tensor(shape, Float32)
        tY.store(y.to(cutlass.BFloat16).to(Float32))

        lane_in_row = tidx % threads_per_row
        row = Int64(bidx) * rows_per_block + tidx // threads_per_row
        # 128x4 swizzle: a tile of 128 rows after the other; inside it a
        # group's four scales are contiguous, and so are the 128 rows of a
        # group quad.
        tile_bytes = H // _GROUP * TILE_ROWS
        row_slot = (
            row // TILE_ROWS * tile_bytes + ((row % 32) * 4 + (row // 32) % 4) * 4
        )
        for v in cutlass.range_constexpr(num_vec_blocks):
            base = v * _VEC
            amax = Float32(0.0)
            for e in cutlass.range_constexpr(_VEC):
                amax = _amax(amax, tY[base + e])
            # The group's other three lanes are this lane's neighbours.
            amax = _fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
            amax = _fmax(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))

            # UE8M0 of amax / 448, rounded up (subnormals as mxfp8_quantize):
            # the exponent, plus one when the mantissa is not zero, except in
            # the lower half of the subnormals. Written without branches, which
            # would diverge inside the warp on every group.
            bits = _f32_bits(amax * Float32(1.0 / 448.0))
            exponent = bits >> 23
            mantissa = bits & 0x7FFFFF
            normal = min(exponent, Int32(1))
            bump = normal * min(mantissa, Int32(1)) + (Int32(1) - normal) * (
                (max(mantissa, Int32(1)) - 1) >> 22
            )
            sf = min(exponent + bump, Int32(254))
            # 2^(127 - sf), or 0 for an all-zero group (sf 0).
            inv = _bits_f32(((Int32(254) - sf) << 23) * min(sf, Int32(1)))

            col = (v * threads_per_row + lane_in_row) * _VEC
            if row < M:
                cvt_and_store_8xf32_to_e4m3_hw(
                    tY[base] * inv,
                    tY[base + 1] * inv,
                    tY[base + 2] * inv,
                    tY[base + 3] * inv,
                    tY[base + 4] * inv,
                    tY[base + 5] * inv,
                    tY[base + 6] * inv,
                    tY[base + 7] * inv,
                    get_ptr_as_int64(mQ, row * H + Int64(col)),
                )
                # All four lanes of the group store its (same) scale: cheaper
                # than a branch that picks one of them.
                group = col // _GROUP
                _store_u8(
                    sf,
                    get_ptr_as_int64(
                        mS, Int64((group // 4) * 512 + group % 4) + row_slot
                    ),
                )

        # The extra CTA: thread t owns scale slot t of every group quad of the
        # last tile.
        if Int64(bidx) == (M + rows_per_block - 1) // rows_per_block:
            last = (M - 1) // TILE_ROWS
            pad_row = last * TILE_ROWS + Int64(tidx // 4 + 32 * (tidx % 4))
            if tidx < TILE_ROWS and pad_row >= M:
                for quad in cutlass.range_constexpr(H // (4 * _GROUP)):
                    at = last * tile_bytes + Int64(quad * 512 + tidx * 4)
                    _store_u32(Int32(0), get_ptr_as_int64(mS, at))


@functools.cache
def _compiled(
    H: int,
    weight_bias: float,
    enable_pdl: bool,
    sm_version: int,
    early_release: bool,
    threads_per_row: int = 0,
    mxfp8: bool = True,
    add_shared: bool = False,
):
    dtype = cutlass.BFloat16
    kernel = AddRMSNormMxfp8Kernel(
        dtype,
        H,
        weight_bias,
        sm_version,
        early_release,
        threads_per_row,
        mxfp8,
        add_shared,
    )
    rows = cute.sym_int(64)
    # Rows are 2 * H bytes, a multiple of 128: any whole-row view keeps it.
    x, a, r = (
        cute.runtime.make_fake_compact_tensor(
            dtype, (rows, H), stride_order=(1, 0), assumed_align=128
        )
        for _ in range(3)
    )
    w = cute.runtime.make_fake_compact_tensor(dtype, (H,), assumed_align=16)
    # Without MXFP8 nothing reads q and s: any byte tensors do.
    q = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8,
        (rows, H if mxfp8 else cute.sym_int(64)),
        stride_order=(1, 0),
        assumed_align=16,
    )
    s = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (cute.sym_int(64),), assumed_align=16
    )
    return cute.compile(
        kernel,
        x,
        a,
        r,
        w,
        q,
        s,
        Int64(1),
        Float32(1e-6),
        enable_pdl,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def supports(x: torch.Tensor, residual: torch.Tensor) -> bool:
    """Whether the kernel takes these rows; host state only."""
    return (
        x.dim() == 2
        and 0 < x.shape[0] <= MAX_ROWS
        and x.shape == residual.shape
        and x.dtype == residual.dtype == torch.bfloat16
        and x.is_contiguous()
        and residual.is_contiguous()
    )


def precompile(
    hidden: int,
    weight_bias: float,
    device: torch.device,
    early_release: bool = False,
    threads_per_row: int = 0,
    mxfp8: bool = True,
    add_shared: bool = False,
) -> None:
    """Build the kernel ahead of the first batch; raises when it cannot be.
    ``threads_per_row`` 0 is FlashInfer's own geometry."""
    _compiled(
        hidden,
        weight_bias,
        device_support_pdl(device),
        get_sm_version(device),
        early_release,
        threads_per_row,
        mxfp8,
        add_shared,
    )


def add_rmsnorm_mxfp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    weight_bias: float = 0.0,
    early_release: bool = False,
    threads_per_row: int = 0,
    shared: torch.Tensor | None = None,
):
    """``residual += x`` in place; returns the norm of the sum times
    ``weight + weight_bias`` as (E4M3 ``[rows, hidden]``, swizzled UE8M0
    scales). ``x`` is left as it is. Waits (PDL) for the previous launch before
    it reads ``x`` and ``residual``, and releases the next one at its end.
    ``early_release`` releases it when this kernel starts instead: the next
    launch must then wait (PDL) before it reads anything written here.
    With ``shared`` (same shape as ``x``, read only) ``x`` stands for
    ``bf16(x + shared)``: the bytes of adding the two first, in one launch."""
    rows, hidden = x.shape
    q = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    tiles = (rows + TILE_ROWS - 1) // TILE_ROWS
    scales = torch.empty(
        (hidden // _GROUP) * TILE_ROWS * tiles, dtype=torch.uint8, device=x.device
    )
    kernel = _compiled(
        hidden,
        weight_bias,
        device_support_pdl(x.device),
        get_sm_version(x.device),
        early_release,
        threads_per_row,
        True,
        shared is not None,
    )
    kernel(
        x,
        x if shared is None else shared,
        residual,
        weight,
        q.view(torch.uint8),
        scales,
        rows,
        eps,
    )
    return q, scales


def add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    weight_bias: float = 0.0,
    threads_per_row: int = 0,
) -> None:
    """``residual += x`` in place, then ``x`` becomes the norm of the sum times
    ``weight + weight_bias``: ``fused_add_rmsnorm`` with a chosen row width.
    Waits (PDL) for the previous launch and releases the next one at its end."""
    kernel = _compiled(
        x.shape[1],
        weight_bias,
        device_support_pdl(x.device),
        get_sm_version(x.device),
        False,
        threads_per_row,
        False,
    )
    # No MXFP8 outputs: the two byte tensors are placeholders.
    unused = residual.view(torch.uint8)
    kernel(x, x, residual, weight, unused, unused.view(-1), x.shape[0], eps)
