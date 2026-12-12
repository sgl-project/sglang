# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
# A reimplementation of https://github.com/Dao-AILab/flash-attention/blob/main/hopper/flash_bwd_preprocess_kernel.h
# from Cutlass C++ to Cute-DSL.
#
# Computes D_i = (dO_i * O_i).sum(dim=-1), optionally adjusted for LSE gradient:
#   D'_i = D_i - dLSE_i
# This works because in the backward pass:
#   dS_ij = P_ij * (dP_ij - D_i)                     [standard]
# When LSE is differentiable, d(loss)/d(S_ij) gets an extra term dLSE_i * P_ij
# (since d(LSE_i)/d(S_ij) = P_ij), giving:
#   dS_ij = P_ij * (dP_ij - D_i) + dLSE_i * P_ij
#         = P_ij * (dP_ij - (D_i - dLSE_i))
# So the main backward kernel is unchanged; we just replace D with D' = D - dLSE here.
import enum
import math
import operator
from typing import Callable, Type, Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, const_expr
from cutlass.cutlass_dsl import Arch, BaseDSL

from quack import copy_utils, layout_utils

from sglang.kernels.ops.attention.flash_attn.cute.upstream import utils
from sglang.kernels.ops.attention.flash_attn.cute.upstream.seqlen_info import SeqlenInfo, sequence_row_offset
from quack.cute_dsl_utils import ParamsBase
from sglang.kernels.ops.attention.flash_attn.cute.upstream.tile_scheduler import (
    SingleTileScheduler,
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
)
from sglang.kernels.ops.attention.flash_attn.cute.upstream.pack_gqa import pack_gqa_layout


def offset_rows(mT: cute.Tensor, row_offset) -> cute.Tensor:
    """``mT`` (rows, ...) moved by ``row_offset`` rows; a packed ``((qh, t), ...)`` row mode
    (PackGQA.PER_QHEAD_OUTPUTS) is moved along its token mode."""
    off = row_offset if const_expr(cute.rank(mT.shape[0]) == 1) else (0, row_offset)
    return cute.domain_offset((off,) + (None,) * (cute.rank(mT) - 1), mT)


class PackGQA(enum.Enum):
    """How the preprocess folds the query heads of a KV head into the rows (one tile per KV head).
    O / dO / LSE are always read through packed views of the per-head tensors; the mode says
    where dPsum / LSElog2 / dQaccum go."""

    OFF = "off"
    # per query head, written through the same packed views (MLA backward)
    PER_QHEAD_OUTPUTS = "per_qhead_outputs"
    # allocated per KV head in packed row order, qhead_per_kvhead rows per token (the SM100
    # backward's pack_gqa, NOTE [bwd pack_gqa] in pack_gqa.py)
    PACKED_ROW_OUTPUTS = "packed_row_outputs"


class FlashAttentionBackwardPreprocess:
    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        head_dim: int,
        head_dim_v: int,
        tile_m: int = 128,
        num_threads: int = 256,
        use_padded_offsets: bool = True,
        nheads_major: bool = False,
        pack_gqa: PackGQA = PackGQA.OFF,
        qhead_per_kvhead: int = 1,
        nheads_kv: int = 1,
        hdim_multiple_of: int = 32,
    ):
        """
        All contiguous dimensions must be at least 16 bytes aligned which indicates the head dimension
        should be a multiple of 8.

        :param head_dim: head dimension
        :type head_dim: int
        :param tile_m: m block size
        :type tile_m: int
        :param num_threads: number of threads
        :type num_threads: int
        :param hdim_multiple_of: accumulator alignment shared with the main backward kernel.
        """
        self.use_pdl = BaseDSL._get_dsl().get_arch_enum() >= Arch.sm_90a
        self.dtype = dtype
        self.tile_m = tile_m
        self.head_dim_padded = int(math.ceil(head_dim / hdim_multiple_of) * hdim_multiple_of)
        self.head_dim_v_padded = int(math.ceil(head_dim_v / hdim_multiple_of) * hdim_multiple_of)
        self.check_hdim_v_oob = head_dim_v != self.head_dim_v_padded
        self.num_threads = num_threads
        self.use_padded_offsets = use_padded_offsets
        self.nheads_major = nheads_major
        self.pack_gqa = pack_gqa
        self.qhead_per_kvhead = qhead_per_kvhead
        self.nheads_kv = nheads_kv

    @staticmethod
    def can_implement(dtype, head_dim, tile_m, num_threads) -> bool:
        """Check if the kernel can be implemented with the given parameters.

        :param dtype: data type
        :type dtype: cutlass.Numeric
        :param head_dim: head dimension
        :type head_dim: int
        :param tile_m: m block size
        :type tile_m: int
        :param num_threads: number of threads
        :type num_threads: int

        :return: True if the kernel can be implemented, False otherwise
        :rtype: bool
        """
        if dtype not in [cutlass.Float16, cutlass.BFloat16]:
            return False
        if head_dim % 8 != 0:
            return False
        if num_threads % 32 != 0:
            return False
        if num_threads < tile_m:  # For multiplying lse with log2
            return False
        return True

    def _setup_attributes(self):
        # ///////////////////////////////////////////////////////////////////////////////
        # GMEM Tiled copy:
        # ///////////////////////////////////////////////////////////////////////////////
        # Thread layouts for copies
        # We want kBlockKGmem to be a power of 2 so that when we do the summing,
        # it's just between threads in the same warp
        gmem_k_block_size = (
            128
            if self.head_dim_v_padded % 128 == 0
            else (
                64
                if self.head_dim_v_padded % 64 == 0
                else (32 if self.head_dim_v_padded % 32 == 0 else 16)
            )
        )
        num_copy_elems = 128 // self.dtype.width
        threads_per_row = gmem_k_block_size // num_copy_elems
        self.gmem_tiled_copy_O = copy_utils.tiled_copy_2d(
            self.dtype, threads_per_row, self.num_threads, num_copy_elems
        )
        universal_copy_bits = 128
        num_copy_elems_dQaccum = universal_copy_bits // Float32.width
        assert (
            self.tile_m * self.head_dim_padded // num_copy_elems_dQaccum
        ) % self.num_threads == 0
        self.gmem_tiled_copy_dQaccum = copy_utils.tiled_copy_1d(
            Float32, self.num_threads, num_copy_elems_dQaccum
        )

    @cute.jit
    def __call__(
        self,
        mO: cute.Tensor,  # (batch, seqlen, nheads, head_dim_v) or (total_q, nheads, head_dim_v)
        mdO: cute.Tensor,  # same shape as mO
        mPdPsum: cute.Tensor,  # (batch, nheads, seqlen_padded) or (nheads, total_q_padded)
        mLSE: Optional[cute.Tensor],  # (batch, nheads, seqlen) or (nheads, total_q)
        mLSElog2: Optional[cute.Tensor],  # same shape as mPdPsum
        # (batch, nheads, seqlen_padded * head_dim_v) or (nheads, total_q_padded * head_dim_v)
        mdQaccum: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],  # (batch + 1,)
        mSeqUsedQ: Optional[cute.Tensor],  # (batch,)
        mdLSE: Optional[cute.Tensor],  # (batch, nheads, seqlen) or (nheads, total_q)
        mRowMax: Optional[cute.Tensor],  # (b, s, n, h) or (t, n, h)
        mScaleP: Optional[cute.Tensor],  # == mRowMax
        softmax_scale: Float32,
        mCuTotalMBlocks: Optional[cute.Tensor] = None,
        mOlo: Optional[cute.Tensor] = None,  # same shape/dtype as mO: bf16 rounding residual of O
        # Always keep stream as the last parameter (EnvStream: obtained implicitly via TVM FFI).
        stream: cuda.CUstream = None,
    ):
        # Get the data type and check if it is fp16 or bf16
        if const_expr(not (mO.element_type == mdO.element_type)):
            raise TypeError("All tensors must have the same data type")
        if const_expr(mOlo is not None):
            if const_expr(not (mOlo.element_type == mO.element_type)):
                raise TypeError("O residual must have O's data type")
        if const_expr(mO.element_type not in [cutlass.Float16, cutlass.BFloat16]):
            raise TypeError("Only Float16 or BFloat16 is supported")
        if const_expr(mPdPsum.element_type not in [Float32]):
            raise TypeError("PdPsum tensor must be Float32")
        if const_expr(mdQaccum is not None):
            assert self.nheads_major is False
            # pack_gqa: only with dQaccum allocated per KV head in packed row order
            assert self.pack_gqa in (PackGQA.OFF, PackGQA.PACKED_ROW_OUTPUTS)
            assert self.use_padded_offsets is True
            if const_expr(mdQaccum.element_type not in [Float32]):
                raise TypeError("dQaccum tensor must be Float32")
        if const_expr(mLSE is not None):
            if const_expr(mLSE.element_type not in [Float32]):
                raise TypeError("LSE tensor must be Float32")
        if const_expr(mLSElog2 is not None):
            if const_expr(mLSElog2.element_type not in [Float32]):
                raise TypeError("LSElog2 tensor must be Float32")
        if const_expr(mdLSE is not None):
            if const_expr(mdLSE.element_type not in [Float32]):
                raise TypeError("dLSE tensor must be Float32")
        if const_expr(mScaleP is not None):
            assert self.nheads_major is True
            assert self.pack_gqa != PackGQA.OFF
            assert mRowMax is not None
            if const_expr(mScaleP.element_type not in [Float32]):
                raise TypeError("ScaleP tensor must be Float32")
            if const_expr(mRowMax.element_type not in [Float32]):
                raise TypeError("RowMax tensor must be Float32")

        self._setup_attributes()

        # (b, s, h, d)  -> (s, d, h, b)  or
        # (total, h, d) -> (total, d, h)
        QO_layout_transpose = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
        mO, mdO, mOlo = [
            cute.make_tensor(mX.iterator, cute.select(mX.layout, mode=QO_layout_transpose))
            if mX is not None
            else None
            for mX in (mO, mdO, mOlo)
        ]

        if const_expr(not self.nheads_major):
            # (batch, nheads, seqlen) -> (seqlen, nheads, batch) or
            # (nheads, total_q) -> (total_q, nheads)
            transpose = [2, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 0]
        else:
            # (batch, seqlen, nheads) -> (seqlen, nheads, batch) or
            # (total_q, nheads) -> (total_q, nheads)
            transpose = [1, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 1]
        mPdPsum, mLSE, mLSElog2, mdLSE, mdQaccum = [
            layout_utils.select(mX, transpose) if mX is not None else None
            for mX in (mPdPsum, mLSE, mLSElog2, mdLSE, mdQaccum)
        ]

        # (b, s, n, h) => (s, n, h, b) or
        # (total, n, h) == (total, n, h)
        rowmax_layout_transpose = [1, 2, 3, 0] if const_expr(mCuSeqlensQ is None) else [0, 1, 2]
        if const_expr(mRowMax is not None):
            mRowMax = layout_utils.select(mRowMax, rowmax_layout_transpose)
        if const_expr(mScaleP is not None):
            mScaleP = layout_utils.select(mScaleP, rowmax_layout_transpose)

        # pack gqa
        if const_expr(self.pack_gqa != PackGQA.OFF):
            mO, mdO, mRowMax, mScaleP, mOlo = [
                pack_gqa_layout(mX, self.qhead_per_kvhead, self.nheads_kv, head_idx=2)
                if mX is not None
                else None
                for mX in (mO, mdO, mRowMax, mScaleP, mOlo)
            ]
            mLSE, mdLSE = [
                pack_gqa_layout(mX, self.qhead_per_kvhead, self.nheads_kv, head_idx=1)
                if mX is not None
                else None
                for mX in (mLSE, mdLSE)
            ]
            # (dQaccum, dPsum, LSElog2 are packed below unless already in packed row order)
            if const_expr(self.pack_gqa == PackGQA.PER_QHEAD_OUTPUTS):
                mPdPsum, mLSElog2, mdQaccum = [
                    pack_gqa_layout(mX, self.qhead_per_kvhead, self.nheads_kv, head_idx=1)
                    if mX is not None
                    else None
                    for mX in (mPdPsum, mLSElog2, mdQaccum)
                ]

        # mO: (s, d, h, b) or (total, d, h)
        if const_expr(mCuSeqlensQ is not None):
            TileScheduler = SingleTileVarlenScheduler
            num_head = mO.shape[2]
            num_batch = mCuSeqlensQ.shape[0] - 1
        else:
            TileScheduler = SingleTileScheduler
            num_head = mO.shape[2]
            num_batch = mO.shape[3]

        tile_sched_args = TileSchedulerArguments(
            num_block=cute.ceil_div(mO.shape[0], self.tile_m),
            num_head=num_head,
            num_batch=num_batch,
            num_splits=1,
            seqlen_k=0,
            headdim=0,
            headdim_v=mO.shape[1],
            total_q=cute.size(mO.shape[0])
            if const_expr(mCuSeqlensQ is not None)
            else cute.size(mO.shape[0]) * cute.size(mO.shape[3]),
            tile_shape_mn=(self.tile_m, 1),
            mCuSeqlensQ=mCuSeqlensQ,
            mSeqUsedQ=mSeqUsedQ,
            qhead_per_kvhead_packgqa=(
                self.qhead_per_kvhead if const_expr(self.pack_gqa != PackGQA.OFF) else 1
            ),
            cu_total_m_blocks_ptr=mCuTotalMBlocks,
        )

        tile_sched_params = TileScheduler.to_underlying_arguments(tile_sched_args)
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)

        LOG2_E = math.log2(math.e)
        softmax_scale_log2 = softmax_scale * LOG2_E

        self.kernel(
            mO,
            mdO,
            mOlo,
            mPdPsum,
            mLSE,
            mLSElog2,
            mdQaccum,
            mCuSeqlensQ,
            mSeqUsedQ,
            mdLSE,
            mRowMax,
            mScaleP,
            softmax_scale_log2,
            self.gmem_tiled_copy_O,
            self.gmem_tiled_copy_dQaccum,
            tile_sched_params,
            TileScheduler,
        ).launch(
            grid=grid_dim,
            block=[self.num_threads, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mOlo: Optional[cute.Tensor],
        mPdPsum: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mLSElog2: Optional[cute.Tensor],
        mdQaccum: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        mdLSE: Optional[cute.Tensor],
        mRowMax: Optional[cute.Tensor],
        mScaleP: Optional[cute.Tensor],
        softmax_scale_log2: Float32,
        gmem_tiled_copy_O: cute.TiledCopy,
        gmem_tiled_copy_dQaccum: cute.TiledCopy,
        tile_sched_params: ParamsBase,
        TileScheduler: cutlass.Constexpr[Callable],
    ):
        # Thread index, block index
        tidx, _, _ = cute.arch.thread_idx()

        tile_scheduler = TileScheduler.create(tile_sched_params)
        work_tile = tile_scheduler.initial_work_tile_info()
        m_block, head_idx, batch_idx, _ = work_tile.tile_idx

        # This kernel is launched with use_pdl=True, so the GPU may start executing it in
        # "prologue" mode while the previous stream kernel is still running. We must wait
        # before touching any upstream GMEM outputs (mO, mdO, mLSE); otherwise we risk
        # reading a partially-written dout, which silently corrupts dpsum = sum(O * dO) and
        # propagates to dQ/dK via dS = P * (dP - dpsum).
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if work_tile.is_valid_tile:
            # ///////////////////////////////////////////////////////////////////////////////
            # Get the appropriate tiles for this thread block.
            # ///////////////////////////////////////////////////////////////////////////////
            seqlen_static = (
                mO.shape[0] if const_expr(self.pack_gqa == PackGQA.OFF) else mO.shape[0][1]
            )
            seqlen = SeqlenInfo.create(
                batch_idx, seqlen_static, mCuSeqlensQ, mSeqUsedQ, tile=self.tile_m
            )
            # varlen offset of this sequence's dPsum / LSElog2 / dQaccum rows: with
            # PACKED_ROW_OUTPUTS they are per KV head, qhead_per_kvhead rows per token (with
            # PER_QHEAD_OUTPUTS they keep the packed (qh, t) row mode, see offset_rows)
            rows_per_token = (
                self.qhead_per_kvhead
                if const_expr(self.pack_gqa == PackGQA.PACKED_ROW_OUTPUTS)
                else 1
            )
            row_offset = sequence_row_offset(
                seqlen.offset,
                batch_idx,
                rows_per_token,
                self.tile_m,
                padded=self.use_padded_offsets,
            )
            # (seqlen, dv)
            mO_cur, mdO_cur = [
                seqlen.offset_batch(mX, batch_idx, dim=3)[None, None, head_idx] for mX in (mO, mdO)
            ]
            mOlo_cur = None
            if const_expr(mOlo is not None):
                mOlo_cur = seqlen.offset_batch(mOlo, batch_idx, dim=3)[None, None, head_idx]
            mPdPsum_cur = (
                mPdPsum[None, head_idx, batch_idx]
                if const_expr(not seqlen.has_cu_seqlens)
                else offset_rows(mPdPsum[None, head_idx], row_offset)
            )
            headdim_v = mO_cur.shape[1]
            seqlen_q = (
                seqlen.seqlen
                if const_expr(self.pack_gqa == PackGQA.OFF)
                else seqlen.seqlen * self.qhead_per_kvhead
            )
            seqlen_q_rounded = cute.round_up(seqlen_q, self.tile_m)
            seqlen_limit = seqlen_q - m_block * self.tile_m

            lse = None
            if const_expr(mLSE is not None):
                mLSE_cur = seqlen.offset_batch(mLSE, batch_idx, dim=2)[None, head_idx]
                gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (m_block,))
                lse = Float32.inf
                if tidx < seqlen_limit:
                    lse = gLSE[tidx]

            blk_shape = (self.tile_m, self.head_dim_v_padded)
            gO = cute.local_tile(mO_cur, blk_shape, (m_block, 0))
            gdO = cute.local_tile(mdO_cur, blk_shape, (m_block, 0))
            gmem_thr_copy_O = gmem_tiled_copy_O.get_slice(tidx)
            # (CPY_Atom, CPY_M, CPY_K)
            tOgO = gmem_thr_copy_O.partition_S(gO)
            tOgdO = gmem_thr_copy_O.partition_S(gdO)
            tOgOlo = None
            if const_expr(mOlo is not None):
                gOlo = cute.local_tile(mOlo_cur, blk_shape, (m_block, 0))
                tOgOlo = gmem_thr_copy_O.partition_S(gOlo)
            cO = cute.make_identity_tensor(blk_shape)
            tOcO = gmem_thr_copy_O.partition_S(cO)
            t0OcO = gmem_thr_copy_O.get_slice(0).partition_S(cO)
            tOpO = None
            if const_expr(self.check_hdim_v_oob):
                tOpO = copy_utils.predicate_k(tOcO, limit=headdim_v)
            # Each copy uses the predicate sliced to the current m (see loop below).
            copy = copy_utils.copy

            tOrO = cute.make_rmem_tensor_like(tOgO)
            tOrdO = cute.make_rmem_tensor_like(tOgdO)
            if const_expr(self.check_hdim_v_oob):
                tOrO.fill(0.0)
                tOrdO.fill(0.0)
            assert tOgO.shape == tOgdO.shape
            if const_expr(mOlo is None):
                for m in cutlass.range(cute.size(tOrO.shape[1]), unroll_full=True):
                    # Instead of using tOcO, we using t0OcO and subtract the offset from the limit.
                    # This is bc the entries of t0OcO are known at compile time.
                    if t0OcO[0, m, 0][0] < seqlen_limit - tOcO[0][0]:
                        # The predicate carries a CPY_M mode (broadcast over m); slice it to the
                        # current m so its shape matches the m-sliced copy source. Otherwise the
                        # vectorized copy atom's predicate-shape verification fails when head_dim_v
                        # is not a multiple of the copy-atom width (e.g. 72, 104).
                        tOpO_cur = tOpO[None, m, None] if const_expr(tOpO is not None) else None
                        copy(tOgO[None, m, None], tOrO[None, m, None], pred=tOpO_cur)
                        copy(tOgdO[None, m, None], tOrdO[None, m, None], pred=tOpO_cur)
                # O and dO loads are done; signal that the next kernel can start.
                # Correctness is ensured by griddepcontrol_wait() in bwd_sm90 before it reads our outputs.
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                # Sum across the "k" dimension
                pdpsum = (tOrO.load().to(Float32) * tOrdO.load().to(Float32)).reduce(
                    cute.ReductionOp.ADD, init_val=0.0, reduction_profile=(0, None, 1)
                )
            else:
                # O residual: O + O_lo recovers the forward's fp32 O to ~2^-16 relative, so
                # dpsum = rowsum(dO * O) no longer carries the bf16 output rounding (which
                # dominates dS = P * (dP - dpsum) for peaked attention rows). Three tiles do
                # not fit the register budget the (O, dO) pair already fills, so this variant
                # streams one row-slice at a time: load O/dO/O_lo for slice m, reduce over
                # the head dimension, keep only the per-row partial sums.
                tOrOlo = cute.make_rmem_tensor_like(tOgOlo)
                if const_expr(self.check_hdim_v_oob):
                    tOrOlo.fill(0.0)
                PdP_part = cute.make_rmem_tensor(cute.size(tOrO, mode=[1]), Float32)
                for m in cutlass.range(cute.size(tOrO.shape[1]), unroll_full=True):
                    if t0OcO[0, m, 0][0] < seqlen_limit - tOcO[0][0]:
                        tOpO_cur = tOpO[None, m, None] if const_expr(tOpO is not None) else None
                        copy(tOgO[None, m, None], tOrO[None, m, None], pred=tOpO_cur)
                        copy(tOgdO[None, m, None], tOrdO[None, m, None], pred=tOpO_cur)
                        copy(tOgOlo[None, m, None], tOrOlo[None, m, None], pred=tOpO_cur)
                    # Rows past seqlen_limit hold stale registers here, exactly as in the
                    # non-residual path; their partial sums are masked at the gmem write.
                    o_lo_f32 = tOrOlo[None, m, None].load().to(Float32)
                    o_f32 = tOrO[None, m, None].load().to(Float32) + o_lo_f32
                    PdP_part[m] = (o_f32 * tOrdO[None, m, None].load().to(Float32)).reduce(
                        cute.ReductionOp.ADD, init_val=0.0, reduction_profile=0
                    )
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                pdpsum = PdP_part.load()
            threads_per_row = gmem_tiled_copy_O.layout_src_tv_tiled[0].shape[0]
            assert cute.arch.WARP_SIZE % threads_per_row == 0
            pdpsum = utils.warp_reduce(pdpsum, operator.add, width=threads_per_row)
            PdP_sum = cute.make_rmem_tensor(cute.size(tOrO, mode=[1]), Float32)
            PdP_sum.store(pdpsum)

            # If dLSE is provided, compute D' = D - dLSE (see module docstring for derivation).
            gdLSE = None
            if const_expr(mdLSE is not None):
                mdLSE_cur = seqlen.offset_batch(mdLSE, batch_idx, dim=2)[None, head_idx]
                gdLSE = cute.local_tile(mdLSE_cur, (self.tile_m,), (m_block,))

            # Write PdPsum from rmem -> gmem
            gPdPsum = cute.local_tile(mPdPsum_cur, (self.tile_m,), (m_block,))
            # Only the thread corresponding to column 0 writes out the PdPsum to gmem
            if tOcO[0, 0, 0][1] == 0:
                for m in cutlass.range(cute.size(PdP_sum), unroll_full=True):
                    row = tOcO[0, m, 0][0]
                    PdPsum_val = 0.0
                    if row < seqlen_limit:
                        PdPsum_val = PdP_sum[m]
                        if const_expr(mdLSE is not None):
                            PdPsum_val -= gdLSE[row]
                    # Without padded per-sequence offsets there is no slack past seqlen: the
                    # zero-filled tail would alias the next sequence (or fall off the buffer).
                    if const_expr(self.use_padded_offsets) or row < seqlen_limit:
                        gPdPsum[row] = PdPsum_val

            # Clear dQaccum
            if const_expr(mdQaccum is not None):
                mdQaccum_cur = (
                    mdQaccum[None, head_idx, batch_idx]
                    if const_expr(not seqlen.has_cu_seqlens)
                    else offset_rows(mdQaccum[None, head_idx], row_offset * self.head_dim_padded)
                )
                blkdQaccum_shape = (self.tile_m * self.head_dim_padded,)
                gdQaccum = cute.local_tile(mdQaccum_cur, blkdQaccum_shape, (m_block,))
                gmem_thr_copy_dQaccum = gmem_tiled_copy_dQaccum.get_slice(tidx)
                tdQgdQaccum = gmem_thr_copy_dQaccum.partition_S(gdQaccum)
                zero = cute.make_rmem_tensor_like(tdQgdQaccum)
                zero.fill(0.0)
                cute.copy(gmem_tiled_copy_dQaccum, zero, tdQgdQaccum)

            LOG2_E = math.log2(math.e)
            lse_log2 = lse * LOG2_E if lse != -Float32.inf else 0.0
            if const_expr(mLSElog2 is not None):
                mLSElog2_cur = (
                    mLSElog2[None, head_idx, batch_idx]
                    if const_expr(not seqlen.has_cu_seqlens)
                    else offset_rows(mLSElog2[None, head_idx], row_offset)
                )
                gLSElog2 = cute.local_tile(mLSElog2_cur, (self.tile_m,), (m_block,))
                # Without padded per-sequence offsets there is no slack past seqlen: the
                # +inf tail would alias the next sequence's rows (or fall off the buffer).
                seqlen_q_stored = (
                    seqlen_q_rounded if const_expr(self.use_padded_offsets) else seqlen_q
                )
                if tidx < seqlen_q_stored - m_block * self.tile_m:
                    gLSElog2[tidx] = lse_log2

            if const_expr(mRowMax is not None):
                assert mLSE is not None
                # (s, n)
                mRowMax_cur, mScaleP_cur = [
                    seqlen.offset_batch(mX, batch_idx, dim=3)[None, None, head_idx]
                    for mX in (mRowMax, mScaleP)
                ]
                # (tile_m, n)
                gRowMax, gScaleP = [
                    cute.local_tile(mX, (self.tile_m,), (m_block, None))
                    for mX in (mRowMax_cur, mScaleP_cur)
                ]

                assert self.tile_m <= self.num_threads
                # Rows past seqlen_limit are outside row_max/scale_p (partial last tile).
                if (
                    const_expr(self.tile_m == self.num_threads) or tidx < self.tile_m
                ) and tidx < seqlen_limit:
                    for n in cutlass.range(gRowMax.shape[1], unroll=4):
                        row_max = gRowMax[tidx, n]
                        scale = 0.0
                        if row_max != -Float32.inf and lse != -Float32.inf:
                            scale = softmax_scale_log2 * row_max - lse_log2
                            scale = cute.math.exp2(scale, fastmath=True)
                        gScaleP[tidx, n] = scale
