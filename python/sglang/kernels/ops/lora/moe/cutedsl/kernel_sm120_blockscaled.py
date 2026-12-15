# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM120 native block-scaled grouped GEMM with in-place register fused down_b LoRA.

Targets GeForce and Workstation Blackwell (sm_120 / sm_121) using warp-level
block-scaled tensor core instructions (MmaMXF4NVF4Op for NVFP4, MmaMXF4Op for
MXFP4, MmaMXF8Op for MXFP8) with zero TMEM dependency, a 1-warp TMA producer
and 8 warp-level MMA/epilogue consumers, and a 99 KB opt-in SMEM cap.

When ``lora_k > 0``, the base accumulator stays in FP32 registers, applies
``col_alpha`` and optional per-token ``tok_scale`` in registers (preserving the
exact separate-multiply rounding contract), and then accumulates BF16 LoRA
``down_b`` directly into the same FP32 register fragment using ``MmaF16BF16Op``
(16x8x16, identical PTX m16n8 D-fragment ownership) while reusing the staged
``sA`` / ``sB`` shared-memory ring with zero extra SMEM allocation.
"""

from typing import Optional, Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.testing as testing
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm120_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu.warp.mma import Field as WarpField
from cutlass.cutlass_dsl import dsl_user_op

from sglang.kernels.ops.lora.moe.cutedsl.scheduler import (
    MoESchedulerParams,
    create_moe_tile_scheduler,
    resolve_scheduler_params_and_grid,
)
from sglang.kernels.ops.lora.moe.cutedsl.sm120_common import (
    SM120_BUFFER_ALIGN_BYTES,
    SM120_NUM_MMA_WARPS,
    SM120_SF_ALIGN_BYTES,
    SM120_THREADS_PER_CTA,
    SM120_THREADS_PER_WARP,
    ceil_div,
    compute_sm120_blockscaled_budget,
    sm120_lora_tile_k,
)


def _collapse_to_vmk(partitioned_sf: cute.Tensor) -> cute.Tensor:
    """Collapse a partitioned scale-factor view down to rank-3 (V, MN, K).

    MXFP4 (sf_vec_size=32, mma_nsf=2) leaves a non-degenerate K sub-mode
    (blk_sf // mma_nsf == 2) that yields a rank-4 view after flatten. Fold
    trailing K modes into mode 2 so the mainloop uniformly indexes
    ``t[None, tile, k_block]``.
    """
    rank = cute.rank(partitioned_sf)
    if rank > 3:
        partitioned_sf = cute.group_modes(partitioned_sf, 2, rank)
    return partitioned_sf


def _align_sf_copy_ranks(
    src: cute.Tensor, dst: cute.Tensor
) -> Tuple[cute.Tensor, cute.Tensor]:
    """Normalize filtered SMEM/RMEM scale-factor tensor ranks for cute.copy."""
    src_rank = cute.rank(src)
    dst_rank = cute.rank(dst)
    if src_rank > dst_rank:
        src = cute.group_modes(src, dst_rank - 1, src_rank)
    elif dst_rank > src_rank:
        dst = cute.group_modes(dst, src_rank - 1, dst_rank)
    return src, dst


@dsl_user_op
def _sm120_make_smem_layout_sf(
    tiled_mma: cute.TiledMma,
    mn_extent: int,
    tile_k: int,
    sf_vec_size: int,
    num_stages: int,
    *,
    loc=None,
    ip=None,
) -> cute.Layout:
    """Build staged 128x4 swizzled SMEM layout for SM120 SFA or SFB.

    Supports narrow token tiles (including ``mn_extent == 8`` and ``64``) by
    allocating one whole 128-row basic block per stage and slicing the active
    ``mn_extent`` rows inside the math warps.
    """
    del loc, ip
    assert sf_vec_size in (16, 32), "sf_vec_size must be 16 or 32"
    blk_mn = 128
    blk_sf = 4
    blk_elems = blk_mn * blk_sf
    mma_nsf = tiled_mma.shape_mnk[2] // sf_vec_size

    mn_basic_block_shape = (32, 4)
    mn_basic_block_stride = (16, 4)
    k_basic_block_shape = (sf_vec_size, mma_nsf)
    k_basic_block_stride = (0, 1)

    sf_tile_mn = max(blk_mn, ceil_div(mn_extent, blk_mn) * blk_mn)
    sf_shape_mn = (mn_basic_block_shape, sf_tile_mn // blk_mn)
    sf_stride_mn = (mn_basic_block_stride, blk_elems)

    assert tile_k % (sf_vec_size * blk_sf) == 0
    assert blk_sf % mma_nsf == 0
    sf_shape_k = (
        k_basic_block_shape,
        blk_sf // mma_nsf,
        tile_k // sf_vec_size // blk_sf,
    )
    sf_stride_k = (
        k_basic_block_stride,
        mma_nsf,
        (sf_tile_mn // blk_mn) * blk_elems,
    )
    layout = cute.make_layout(
        (sf_shape_mn, sf_shape_k), stride=(sf_stride_mn, sf_stride_k)
    )
    return cute.append(
        layout,
        cute.make_layout(num_stages, stride=cute.cosize(cute.filter_zeros(layout))),
    )


class GroupedGemmKernelSm120BlockScaled:
    """SM120 warp-level block-scaled grouped GEMM (NVFP4, MXFP4, MXFP8).

    Matches the ``GroupedGemmKernelSm100BlockScaled`` SGLang API contract:
    ``swap_ab=True`` places weights on M (``N_out``) and tokens on N (``M_tok``),
    supporting both ``masked`` (expert-major) and ``contiguous`` (route-major)
    segments, static or per-token NVFP4 scaling, and optional in-place register
    fused ``down_b`` multi-LoRA epilogue.
    """

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        mma_inst_tile_k: int = 4,
        persistent_clusters: Optional[int] = None,
        swap_ab: bool = False,
        contiguous_segments: bool = False,
        sf_vec_size: int = 16,
        sf_dtype: Type[cutlass.Numeric] = cutlass.Float8E4M3FN,
        lora_k: int = 0,
        lora_acc: str = "shared",
        tok_scale_full_tiles: bool = False,
    ):
        if not swap_ab:
            raise ValueError("SM120 block-scaled grouped GEMM requires swap_ab=True")
        if use_2cta_instrs:
            raise ValueError("2-CTA MMA is a tcgen05 feature; SM120 has none")
        if cluster_shape_mn != (1, 1):
            raise ValueError("SM120 block-scaled grouped GEMM requires (1, 1) cluster")
        if sf_vec_size not in (16, 32):
            raise ValueError(f"sf_vec_size must be 16 or 32, got {sf_vec_size}")
        if lora_k < 0 or (lora_k > 0 and lora_k % 16 != 0):
            raise ValueError(f"lora_k must be 0 or a multiple of 16, got {lora_k}")
        if lora_acc not in ("shared", "separate"):
            raise ValueError(f"unknown lora_acc mode {lora_acc!r}")

        self.acc_dtype = acc_dtype
        self.use_2cta_instrs = False
        self.mma_tiler_mn = tuple(mma_tiler_mn)
        self.cluster_shape_mn = (1, 1)
        self.cluster_shape_mnk = (1, 1, 1)
        self.mma_inst_tile_k = mma_inst_tile_k
        self.persistent_clusters = persistent_clusters
        self.swap_ab = swap_ab
        self.contiguous_segments = contiguous_segments
        self.sf_vec_size = sf_vec_size
        self.sf_dtype = sf_dtype
        self.lora_k = lora_k
        # On SM120 accumulators live in FP32 registers, so scaling base before
        # running BF16 LoRA MMA natively supports both "shared" and "separate"
        # semantics without a second accumulator.
        self.lora_acc = lora_acc
        self.tok_scale_full_tiles = tok_scale_full_tiles

        self.occupancy = 2 if self.mma_tiler_mn[1] == 8 else 1
        self.num_mma_warps = SM120_NUM_MMA_WARPS
        self.tma_load_warp_id = self.num_mma_warps
        self.num_threads_per_warp = SM120_THREADS_PER_WARP
        self.threads_per_cta = SM120_THREADS_PER_CTA
        self.buffer_align_bytes = SM120_BUFFER_ALIGN_BYTES
        self.sf_align_bytes = SM120_SF_ALIGN_BYTES

        self.mma_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.num_mma_warps * self.num_threads_per_warp,
        )
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.num_mma_warps * self.num_threads_per_warp,
        )

        # Populated during _setup_attributes / __call__
        self.a_dtype = None
        self.b_dtype = None
        self.c_dtype = None
        self.a_layout = None
        self.b_layout = None
        self.c_layout = None
        self.tile_shape_mnk = None
        self.cta_tile_shape_mnk = None
        self.sfa_tile_shape_mk = None
        self.sfb_tile_shape_nk = None
        self.sfb_tiles_per_atom = None
        self.direct_sfb = False
        self.atom_shape = None
        self.tiled_mma = None
        self.mma_atom = None
        self.num_m_tiles = None
        self.num_n_tiles = None
        self.num_k_blocks = None
        self.ab_stage = None
        self.epi_tile = None
        self.epi_stage = None
        self.use_tma_store = True
        self.smem_limit_bytes = 0
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None
        self.sfa_smem_layout_staged = None
        self.sfb_smem_layout_staged = None
        self.epi_smem_layout_staged = None
        self.lora_tile_k = 0
        self.num_lora_k_tiles = 0
        self.tiled_mma_lora = None
        self.lw_smem_layout_staged = None
        self.lp_smem_layout_staged = None
        self.shared_storage = None

    def _make_mma_op(self):
        is_mxfp8 = self.a_dtype == cutlass.Float8E4M3FN
        if is_mxfp8:
            return cute.nvgpu.warp.MmaMXF8Op(
                self.a_dtype, self.acc_dtype, self.sf_dtype
            ), True
        if self.sf_vec_size == 32:
            # MXFP4 (E2M1 + UE8M0 block-32) uses MmaMXF4Op; MmaMXF4NVF4Op is NVFP4-only.
            return cute.nvgpu.warp.MmaMXF4Op(
                self.a_dtype, self.acc_dtype, self.sf_dtype
            ), False
        return cute.nvgpu.warp.MmaMXF4NVF4Op(
            self.a_dtype, self.acc_dtype, self.sf_dtype
        ), False

    def _setup_attributes(self):
        cta_m, cta_n = self.mma_tiler_mn
        # Pin tile_k = 128 for NVFP4 (2x64), MXFP4 (2x64), and MXFP8 (4x32):
        # matches one whole 128-element MX atom and two 64-element NVFP4 atoms
        # while staying comfortably inside SM120's 99 KB SMEM cap.
        tile_k = 128
        self.tile_shape_mnk = (cta_m, cta_n, tile_k)
        self.cta_tile_shape_mnk = self.tile_shape_mnk

        budget = compute_sm120_blockscaled_budget(
            tile_m=cta_m,
            tile_n=cta_n,
            tile_k=tile_k,
            ab_elem_bits=self.a_dtype.width,
            sf_vec_size=self.sf_vec_size,
            occupancy=self.occupancy,
        )
        self.atom_shape = budget.atom_layout_mnk
        self.ab_stage = budget.ab_stage
        self.epi_tile = budget.epi_tile
        self.epi_stage = budget.epi_stage
        self.use_tma_store = budget.use_tma_store
        self.occupancy = budget.occupancy
        self.smem_limit_bytes = budget.smem_limit_bytes
        self.load_register_requirement = budget.load_regs
        self.mma_register_requirement = budget.mma_regs

        mma_op, is_mxfp8 = self._make_mma_op()
        atom_layout = cute.make_layout(self.atom_shape)
        permutation_mnk = sm120_utils.get_permutation_mnk(
            self.tile_shape_mnk, self.sf_vec_size, is_mxfp8
        )
        if cta_n < 32:
            # Generic N permutation spans 32 columns; narrow N=8 tiles use
            # direct SFB partitioning over an exact 8-column permutation.
            permutation_mnk = (
                permutation_mnk[0],
                cute.make_layout(cta_n),
                permutation_mnk[2],
            )
        self.direct_sfb = cta_n < 64
        self.tiled_mma = cute.make_tiled_mma(
            mma_op, atom_layout, permutation_mnk=permutation_mnk
        )
        self.mma_atom = cute.make_mma_atom(mma_op)

        mma_m = cute.size(self.tiled_mma.shape_mnk, mode=[0])
        mma_n = cute.size(self.tiled_mma.shape_mnk, mode=[1])
        mma_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        self.num_m_tiles = cta_m // (mma_m * self.atom_shape[0])
        self.num_n_tiles = cta_n // (mma_n * self.atom_shape[1])
        self.num_k_blocks = tile_k // mma_k

        self.cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)
        sfa_tile_m = max(128, ceil_div(cta_m, 128) * 128)
        sfb_tile_n = max(128, ceil_div(cta_n, 128) * 128)
        self.sfa_tile_shape_mk = (sfa_tile_m, tile_k)
        self.sfb_tile_shape_nk = (sfb_tile_n, tile_k)
        self.sfb_tiles_per_atom = sfb_tile_n // cta_n

        # A/B SMEM layouts (K-major swizzled)
        a_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(self.a_layout, self.a_dtype, tile_k),
            self.a_dtype,
        )
        self.a_smem_layout_staged = cute.tile_to_shape(
            a_smem_atom, (cta_m, tile_k, self.ab_stage), order=(0, 1, 2)
        )
        b_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(self.b_layout, self.b_dtype, tile_k),
            self.b_dtype,
        )
        self.b_smem_layout_staged = cute.tile_to_shape(
            b_smem_atom, (cta_n, tile_k, self.ab_stage), order=(0, 1, 2)
        )
        self.sfa_smem_layout_staged = _sm120_make_smem_layout_sf(
            self.tiled_mma, cta_m, tile_k, self.sf_vec_size, self.ab_stage
        )
        self.sfb_smem_layout_staged = _sm120_make_smem_layout_sf(
            self.tiled_mma, cta_n, tile_k, self.sf_vec_size, self.ab_stage
        )

        if self.use_tma_store:
            c_major_size = (
                self.epi_tile[1] if self.c_layout.is_n_major_c() else self.epi_tile[0]
            )
            c_smem_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
                sm90_utils.get_smem_layout_atom(
                    self.c_layout, self.c_dtype, c_major_size
                ),
                self.c_dtype,
            )
            self.epi_smem_layout_staged = cute.tile_to_shape(
                c_smem_atom,
                (self.epi_tile[0], self.epi_tile[1], self.epi_stage),
                order=(1, 0, 2) if self.c_layout.is_m_major_c() else (0, 1, 2),
            )
        else:
            self.epi_smem_layout_staged = None

        if self.lora_k > 0:
            self.lora_tile_k = sm120_lora_tile_k(
                self.lora_k, tile_k, self.a_dtype.width
            )
            self.num_lora_k_tiles = self.lora_k // self.lora_tile_k
            lora_mma_op = cute.nvgpu.warp.MmaF16BF16Op(
                cutlass.BFloat16, self.acc_dtype, (16, 8, 16)
            )
            self.tiled_mma_lora = cute.make_tiled_mma(
                lora_mma_op,
                atom_layout,
                permutation_mnk=(
                    permutation_mnk[0],
                    permutation_mnk[1],
                    self.lora_tile_k,
                ),
            )
            # Place each LoRA stage at the exact byte offset of the corresponding
            # base A/B stage so stage i of LoRA never overlaps stage j != i of
            # base even when lora_tile_k uses fewer bytes than a full base stage
            # (for example, rank <= 16 with k_tile_cnt == 1).
            lw_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
                sm90_utils.get_smem_layout_atom(
                    utils.LayoutEnum.ROW_MAJOR, cutlass.BFloat16, self.lora_tile_k
                ),
                cutlass.BFloat16,
            )
            lw_stage0 = cute.tile_to_shape(
                lw_atom, (cta_m, self.lora_tile_k), order=(0, 1)
            )
            a_stage_bf16_elems = (cta_m * tile_k * self.a_dtype.width) // 16
            self.lw_smem_layout_staged = cute.make_composed_layout(
                lw_stage0.inner,
                lw_stage0.offset,
                cute.append(
                    lw_stage0.outer,
                    cute.make_layout(self.ab_stage, stride=a_stage_bf16_elems),
                ),
            )

            lp_atom_kind = (
                cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_INTER
                if (cta_n < 16 and self.lora_tile_k == 16)
                else sm90_utils.get_smem_layout_atom(
                    utils.LayoutEnum.ROW_MAJOR, cutlass.BFloat16, self.lora_tile_k
                )
            )
            lp_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
                lp_atom_kind,
                cutlass.BFloat16,
            )
            lp_stage0 = cute.tile_to_shape(
                lp_atom, (cta_n, self.lora_tile_k), order=(0, 1)
            )
            b_stage_bf16_elems = (cta_n * tile_k * self.b_dtype.width) // 16
            self.lp_smem_layout_staged = cute.make_composed_layout(
                lp_stage0.inner,
                lp_stage0.offset,
                cute.append(
                    lp_stage0.outer,
                    cute.make_layout(self.ab_stage, stride=b_stage_bf16_elems),
                ),
            )
        else:
            self.lora_tile_k = 0
            self.num_lora_k_tiles = 0
            self.tiled_mma_lora = self.tiled_mma
            self.lw_smem_layout_staged = self.a_smem_layout_staged
            self.lp_smem_layout_staged = self.b_smem_layout_staged

    @staticmethod
    def _make_tma_atoms_and_tensors(
        tensor: cute.Tensor,
        smem_layout_staged,
        smem_tile: Tuple[int, int],
        internal_type: Optional[Type[cutlass.Numeric]] = None,
    ) -> Tuple[cute.CopyAtom, cute.Tensor]:
        smem_layout = cute.slice_(smem_layout_staged, (None, None, 0))
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            tensor,
            smem_layout,
            smem_tile,
            num_multicast=1,
            internal_type=internal_type,
        )

    @staticmethod
    def _make_tma_store_atoms_and_tensors(
        tensor_c: cute.Tensor,
        epi_smem_layout_staged: cute.ComposedLayout,
        epi_tile: Tuple[int, int],
    ) -> Tuple[cute.CopyAtom, cute.Tensor]:
        epi_smem_layout = cute.slice_(epi_smem_layout_staged, (None, None, 0))
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            tensor_c,
            epi_smem_layout,
            epi_tile,
        )

    def _thrfrg_SFA(self, sfa_tensor, tiled_mma: cute.TiledMma):
        atom_shape_mnk = tiled_mma.shape_mnk
        if cute.size(atom_shape_mnk[2]) == 32:
            atom_sfa_layout = cute.make_layout(
                shape=((2, 2, 8), (32, 1)), stride=((8, 0, 1), (16, 0))
            )
        else:
            atom_sfa_layout = cute.make_layout(
                shape=((2, 2, 8), 64), stride=((8, 0, 1), 16)
            )
        permutation_mnk = tiled_mma.permutation_mnk
        thr_layout_vmnk = tiled_mma.thr_layout_vmnk
        t_tile = (permutation_mnk[0], permutation_mnk[2])
        t_tensor = cute.logical_divide(sfa_tensor, t_tile)
        a_tile = (
            cute.make_layout((atom_shape_mnk[0])),
            cute.make_layout((atom_shape_mnk[2])),
        )
        a_tensor = cute.zipped_divide(t_tensor, a_tile)
        tv_tensor = cute.composition(a_tensor, (atom_sfa_layout, None))
        thr_tile = (
            None,
            (
                cute.make_layout(cute.size(thr_layout_vmnk[1])),
                cute.make_layout(cute.size(thr_layout_vmnk[3])),
            ),
        )
        return cute.zipped_divide(tv_tensor, thr_tile)

    def _thrfrg_SFB(self, sfb_tensor, tiled_mma: cute.TiledMma):
        atom_shape_mnk = tiled_mma.shape_mnk
        if cute.size(atom_shape_mnk[2]) == 32:
            atom_sfb_layout = cute.make_layout(
                shape=((4, 8), (32, 1)), stride=((0, 1), (8, 0))
            )
        else:
            atom_sfb_layout = cute.make_layout(shape=((4, 8), 64), stride=((0, 1), 8))
        permutation_mnk = tiled_mma.permutation_mnk
        thr_layout_vmnk = tiled_mma.thr_layout_vmnk
        t_tile = (permutation_mnk[1], permutation_mnk[2])
        t_tensor = cute.logical_divide(sfb_tensor, t_tile)
        a_tile = (
            cute.make_layout((atom_shape_mnk[1])),
            cute.make_layout((atom_shape_mnk[2])),
        )
        a_tensor = cute.zipped_divide(t_tensor, a_tile)
        tv_tensor = cute.composition(a_tensor, (atom_sfb_layout, None))
        thr_tile = (
            None,
            (
                cute.make_layout(cute.size(thr_layout_vmnk[2])),
                cute.make_layout(cute.size(thr_layout_vmnk[3])),
            ),
        )
        return cute.zipped_divide(tv_tensor, thr_tile)

    def _partition_sfb_view(
        self, sfb_tensor: cute.Tensor, thr_mma: cute.ThrMma, tidx
    ) -> cute.Tensor:
        thrfrg_sfb_layout = self._thrfrg_SFB(sfb_tensor.layout, thr_mma)
        thr_tensor = cute.make_tensor(sfb_tensor.iterator, thrfrg_sfb_layout)
        thr_vmnk = thr_mma.thr_layout_vmnk.get_flat_coord(tidx)
        thr_vnk = (thr_vmnk[0], (thr_vmnk[2], thr_vmnk[3]))
        partitioned_sfb = thr_tensor[thr_vnk, (None, None)]
        partitioned_sfb = cute.group_modes(cute.flatten(partitioned_sfb), 0, 2)
        if cutlass.const_expr(not self.direct_sfb and cute.rank(partitioned_sfb) >= 3):
            # Only merge the 2-level N permutation when permutation_mnk[1] has
            # (2, rest_n); direct_sfb uses a single-level N mode so mode 1 is
            # already N and trailing modes are K sub-modes for MXFP4/MXFP8.
            partitioned_sfb = cute.group_modes(partitioned_sfb, 1, 3)
        partitioned_sfb = _collapse_to_vmk(partitioned_sfb)
        if cutlass.const_expr(cute.rank(partitioned_sfb) == 2):
            partitioned_sfb = cute.make_tensor(
                partitioned_sfb.iterator,
                cute.make_layout(
                    (partitioned_sfb.shape[0], *partitioned_sfb.shape[1]),
                    stride=(partitioned_sfb.stride[0], *partitioned_sfb.stride[1]),
                ),
            )
        return partitioned_sfb

    def _partition_fragment_SFA(
        self, sfa_tensor: cute.Tensor, thr_mma: cute.ThrMma, tidx
    ):
        thrfrg_sfa_layout = self._thrfrg_SFA(sfa_tensor.layout, thr_mma)
        thr_tensor = cute.make_tensor(sfa_tensor.iterator, thrfrg_sfa_layout)
        thr_vmnk = thr_mma.thr_layout_vmnk.get_flat_coord(tidx)
        thr_vmk = (thr_vmnk[0], (thr_vmnk[1], thr_vmnk[3]))
        partitioned_sfa = thr_tensor[thr_vmk, (None, None)]
        partitioned_sfa = cute.group_modes(cute.flatten(partitioned_sfa), 0, 2)
        if cutlass.const_expr(
            self.sf_vec_size == 16 and cute.rank(partitioned_sfa) > 3
        ):
            partitioned_sfa = cute.group_modes(partitioned_sfa, 1, 3)
        else:
            partitioned_sfa = _collapse_to_vmk(partitioned_sfa)
        return cute.make_fragment_like(partitioned_sfa)

    def _partition_fragment_SFB(
        self, sfb_tensor: cute.Tensor, thr_mma: cute.ThrMma, tidx
    ):
        return cute.make_fragment_like(
            self._partition_sfb_view(sfb_tensor, thr_mma, tidx)
        )

    def _get_layoutSFA_TV(self, tiled_mma: cute.TiledMma):
        perm_m = tiled_mma.permutation_mnk[0]
        perm_k = tiled_mma.permutation_mnk[2]
        ref_a = cute.make_layout((cute.size(perm_m), cute.size(perm_k)))
        thr_layout_vmnk = tiled_mma.thr_layout_vmnk
        atile = (
            None,
            (
                cute.make_layout(
                    shape=(
                        cute.size(thr_layout_vmnk[1]),
                        cute.size(thr_layout_vmnk[2]),
                    ),
                    stride=(1, 0),
                ),
                None,
            ),
        )
        thridx_2_thrid = cute.right_inverse(thr_layout_vmnk)
        thrfrg_sfa = self._thrfrg_SFA(ref_a, tiled_mma)
        layout_tv_1 = cute.composition(thrfrg_sfa, (atile, None))
        return cute.composition(layout_tv_1, (thridx_2_thrid, None))

    def _get_layoutSFB_TV(self, tiled_mma: cute.TiledMma):
        perm_n = tiled_mma.permutation_mnk[1]
        perm_k = tiled_mma.permutation_mnk[2]
        ref_b = cute.make_layout((cute.size(perm_n), cute.size(perm_k)))
        thr_layout_vmnk = tiled_mma.thr_layout_vmnk
        atile = (
            None,
            (
                cute.make_layout(
                    shape=(
                        cute.size(thr_layout_vmnk[1]),
                        cute.size(thr_layout_vmnk[2]),
                    ),
                    stride=(0, 1),
                ),
                None,
            ),
        )
        thridx_2_thrid = cute.right_inverse(thr_layout_vmnk)
        thrfrg_sfb = self._thrfrg_SFB(ref_b, tiled_mma)
        layout_tv_1 = cute.composition(thrfrg_sfb, (atile, None))
        return cute.composition(layout_tv_1, (thridx_2_thrid, None))

    def _tile_coord_mnl(self, work_tile, group_m: cute.Tensor) -> Tuple:
        """Return (weight tile, token tile, slab), adding flat segment offset."""
        if self.contiguous_segments:
            seg_base_tile = group_m[work_tile.expert_idx] // self.cta_tile_shape_mnk[1]
            return (
                work_tile.tile_n_idx,
                seg_base_tile + work_tile.tile_m_idx,
                cutlass.Int32(0),
            )
        return (work_tile.tile_n_idx, work_tile.tile_m_idx, work_tile.expert_idx)

    def _build_shared_storage(self):
        """Build SharedStorage outside @cute.jit so CuTe does not rewrite class-body ifs."""
        use_tma_store = self.use_tma_store
        epi_elems = cute.cosize(self.epi_smem_layout_staged) if use_tma_store else 0

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.ab_stage * 2
            ]
            col_scale: cute.struct.MemRange[cutlass.Float32, self.tile_shape_mnk[1]]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                ],
                self.sf_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)
                ],
                self.sf_align_bytes,
            ]
            if use_tma_store:
                sC: cute.struct.Align[
                    cute.struct.MemRange[self.c_dtype, epi_elems],
                    self.buffer_align_bytes,
                ]

        assert SharedStorage.size_in_bytes() <= self.smem_limit_bytes, (
            f"SM120 SharedStorage ({SharedStorage.size_in_bytes()} B) exceeds "
            f"budget ({self.smem_limit_bytes} B)"
        )
        return SharedStorage

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        c: cute.Tensor,
        alpha: cute.Tensor,
        tok_scale: cute.Tensor,
        lora_w: cute.Tensor,
        lora_p: cute.Tensor,
        lora_slots: cute.Tensor,
        group_rows: cute.Tensor,
        group_m: cute.Tensor,
        direct_schedule: cute.Tensor,
        schedule_tiles: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        epilogue_op: cutlass.Constexpr = lambda x: x,
        use_alpha: cutlass.Constexpr = False,
        alpha_rows_per_half: cutlass.Constexpr = 1,
        use_tok_scale: cutlass.Constexpr = False,
        lora_experts: cutlass.Constexpr = 1,
    ):
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.sf_dtype = sfa.element_type
        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.from_tensor(c)

        self._setup_attributes()

        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size)
        sfa_tensor = cute.make_tensor(sfa.iterator, sfa_layout)
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(b.shape, self.sf_vec_size)
        sfb_tensor = cute.make_tensor(sfb.iterator, sfb_layout)

        tma_atom_a, tma_tensor_a = self._make_tma_atoms_and_tensors(
            a,
            self.a_smem_layout_staged,
            (self.tile_shape_mnk[0], self.tile_shape_mnk[2]),
        )
        tma_atom_b, tma_tensor_b = self._make_tma_atoms_and_tensors(
            b,
            self.b_smem_layout_staged,
            (self.tile_shape_mnk[1], self.tile_shape_mnk[2]),
        )
        tma_atom_sfa, tma_tensor_sfa = self._make_tma_atoms_and_tensors(
            sfa_tensor,
            self.sfa_smem_layout_staged,
            self.sfa_tile_shape_mk,
            internal_type=cutlass.Int16,
        )
        tma_atom_sfb, tma_tensor_sfb = self._make_tma_atoms_and_tensors(
            sfb_tensor,
            self.sfb_smem_layout_staged,
            self.sfb_tile_shape_nk,
            internal_type=cutlass.Int16,
        )

        if cutlass.const_expr(self.use_tma_store):
            tma_atom_c, tma_tensor_c = self._make_tma_store_atoms_and_tensors(
                c, self.epi_smem_layout_staged, self.epi_tile
            )
        else:
            tma_atom_c, tma_tensor_c = tma_atom_a, c

        if cutlass.const_expr(self.lora_k > 0):
            tma_atom_lw, tma_tensor_lw = self._make_tma_atoms_and_tensors(
                lora_w,
                self.lw_smem_layout_staged,
                (self.tile_shape_mnk[0], self.lora_tile_k),
            )
            tma_atom_lp, tma_tensor_lp = self._make_tma_atoms_and_tensors(
                lora_p,
                self.lp_smem_layout_staged,
                (self.tile_shape_mnk[1], self.lora_tile_k),
            )
        else:
            tma_atom_lw, tma_tensor_lw = tma_atom_a, tma_tensor_a
            tma_atom_lp, tma_tensor_lp = tma_atom_b, tma_tensor_b

        tile_sched_params, grid = resolve_scheduler_params_and_grid(
            a=a,
            cta_tile_k=self.tile_shape_mnk[2],
            cluster_shape_mn=self.cluster_shape_mn,
            swap_ab=self.swap_ab,
            persistent_clusters=self.persistent_clusters,
            max_active_clusters=max_active_clusters,
        )

        self.shared_storage = self._build_shared_storage()

        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            c,
            tma_atom_lw,
            tma_tensor_lw,
            tma_atom_lp,
            tma_tensor_lp,
            alpha,
            tok_scale,
            lora_slots,
            group_rows,
            group_m,
            direct_schedule,
            schedule_tiles,
            self.tiled_mma,
            self.mma_atom,
            self.tiled_mma_lora,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.epi_smem_layout_staged,
            self.lw_smem_layout_staged,
            self.lp_smem_layout_staged,
            tile_sched_params,
            epilogue_op,
            use_alpha,
            alpha_rows_per_half,
            use_tok_scale,
            lora_experts,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.occupancy,
        )
        return

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        directC_mnl: cute.Tensor,
        tma_atom_lw: cute.CopyAtom,
        mLW_mkl: cute.Tensor,
        tma_atom_lp: cute.CopyAtom,
        mLP_nkl: cute.Tensor,
        alpha: cute.Tensor,
        tok_scale: cute.Tensor,
        lora_slots: cute.Tensor,
        group_rows: cute.Tensor,
        group_m: cute.Tensor,
        direct_schedule: cute.Tensor,
        schedule_tiles: cute.Tensor,
        tiled_mma: cute.TiledMma,
        mma_atom: cute.MmaAtom,
        tiled_mma_lora: cute.TiledMma,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        epi_smem_layout_staged,
        lw_smem_layout_staged: cute.ComposedLayout,
        lp_smem_layout_staged: cute.ComposedLayout,
        tile_sched_params: MoESchedulerParams,
        epilogue_op: cutlass.Constexpr,
        use_alpha: cutlass.Constexpr,
        alpha_rows_per_half: cutlass.Constexpr,
        use_tok_scale: cutlass.Constexpr,
        lora_experts: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        if warp_idx == self.tma_load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            if cutlass.const_expr(self.use_tma_store):
                cpasync.prefetch_descriptor(tma_atom_c)
            if cutlass.const_expr(self.lora_k > 0):
                cpasync.prefetch_descriptor(tma_atom_lw)
                cpasync.prefetch_descriptor(tma_atom_lp)

        a_smem_stage0 = cute.slice_(a_smem_layout_staged, (None, None, 0))
        b_smem_stage0 = cute.slice_(b_smem_layout_staged, (None, None, 0))
        sfa_smem_stage0 = cute.slice_(sfa_smem_layout_staged, (None, None, 0))
        sfb_smem_stage0 = cute.slice_(sfb_smem_layout_staged, (None, None, 0))
        base_tma_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_stage0)
            + cute.size_in_bytes(self.b_dtype, b_smem_stage0)
            + cute.size_in_bytes(self.sf_dtype, sfa_smem_stage0)
            + cute.size_in_bytes(self.sf_dtype, sfb_smem_stage0)
        )
        if cutlass.const_expr(self.lora_k > 0):
            lora_tma_bytes = cute.size_in_bytes(
                cutlass.BFloat16, cute.slice_(lw_smem_layout_staged, (None, None, 0))
            ) + cute.size_in_bytes(
                cutlass.BFloat16, cute.slice_(lp_smem_layout_staged, (None, None, 0))
            )
        else:
            lora_tma_bytes = 0

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        sColScale = cute.make_tensor(
            storage.col_scale.data_ptr(),
            cute.make_layout(self.tile_shape_mnk[1]),
        )

        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_mma_warps
            ),
            tx_count=base_tma_bytes,
            barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
            cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)),
        )

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        if cutlass.const_expr(self.use_tma_store):
            sC = storage.sC.get_tensor(
                epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner
            )
        if cutlass.const_expr(self.lora_k > 0):
            sLW = storage.sA.get_tensor(
                lw_smem_layout_staged.outer,
                swizzle=lw_smem_layout_staged.inner,
                dtype=cutlass.BFloat16,
            )
            sLP = storage.sB.get_tensor(
                lp_smem_layout_staged.outer,
                swizzle=lp_smem_layout_staged.inner,
                dtype=cutlass.BFloat16,
            )

        gA_mkl = cute.local_tile(
            mA_mkl,
            cute.slice_(self.tile_shape_mnk, (None, 0, None)),
            (None, None, None),
        )
        gB_nkl = cute.local_tile(
            mB_nkl,
            cute.slice_(self.tile_shape_mnk, (0, None, None)),
            (None, None, None),
        )
        gSFA_mkl = cute.local_tile(mSFA_mkl, self.sfa_tile_shape_mk, (None, None, None))
        gSFB_nkl = cute.local_tile(mSFB_nkl, self.sfb_tile_shape_nk, (None, None, None))
        gC_mnl = cute.local_tile(
            mC_mnl,
            cute.slice_(self.tile_shape_mnk, (None, None, 0)),
            (None, None, None),
        )

        unit_cta = cute.make_layout(1)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            unit_cta,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mkl, 0, 2),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            unit_cta,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            0,
            unit_cta,
            cute.group_modes(sSFA, 0, 2),
            cute.group_modes(gSFA_mkl, 0, 2),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb,
            0,
            unit_cta,
            cute.group_modes(sSFB, 0, 2),
            cute.group_modes(gSFB_nkl, 0, 2),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        if cutlass.const_expr(self.lora_k > 0):
            gLW_mkl = cute.local_tile(
                mLW_mkl, (self.tile_shape_mnk[0], self.lora_tile_k), (None, None, None)
            )
            gLP_nkl = cute.local_tile(
                mLP_nkl, (self.tile_shape_mnk[1], self.lora_tile_k), (None, None, None)
            )
            tLWsLW, tLWgLW = cpasync.tma_partition(
                tma_atom_lw,
                0,
                unit_cta,
                cute.group_modes(sLW, 0, 2),
                cute.group_modes(gLW_mkl, 0, 2),
            )
            tLPsLP, tLPgLP = cpasync.tma_partition(
                tma_atom_lp,
                0,
                unit_cta,
                cute.group_modes(sLP, 0, 2),
                cute.group_modes(gLP_nkl, 0, 2),
            )

        cute.arch.sync_threads()

        tile_sched = create_moe_tile_scheduler(
            tile_sched_params=tile_sched_params,
            direct_schedule=direct_schedule,
            schedule_tiles=schedule_tiles,
            swap_ab=self.swap_ab,
        )
        work_tile = tile_sched.initial_work_tile_info()

        # Persistent producer/consumer pipeline states keep continuous (index, phase)
        # across tiles so mbarrier phases never desynchronize across persistent loops.
        mainloop_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.ab_stage
        )
        mainloop_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.ab_stage
        )

        # =====================================================================
        # TMA producer warp (1 warp)
        # =====================================================================
        if warp_idx == self.tma_load_warp_id:
            # Skip setmaxregister_decrease on 9-warp SM120 CTAs (not warpgroup-aligned).
            while work_tile.is_valid_tile:
                mma_tile_coord_mnl = self._tile_coord_mnl(work_tile, group_m)
                expert = work_tile.expert_idx
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, expert)]
                tAgSFA_slice = tAgSFA[(None, mma_tile_coord_mnl[0], None, expert)]
                tBgB_slice = tBgB[
                    (None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])
                ]
                tBgSFB_slice = tBgSFB[
                    (
                        None,
                        mma_tile_coord_mnl[1] // self.sfb_tiles_per_atom,
                        None,
                        mma_tile_coord_mnl[2],
                    )
                ]

                mainloop_producer_state.reset_count()
                for _k_tile in cutlass.range(0, work_tile.k_tile_cnt, 1, unroll=1):
                    mainloop_pipeline.producer_acquire(mainloop_producer_state)
                    cute.arch.fence_view_async_shared()
                    bar_ptr = mainloop_pipeline.producer_get_barrier(
                        mainloop_producer_state
                    )
                    stage_idx = mainloop_producer_state.index
                    k_idx = mainloop_producer_state.count
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, k_idx)],
                        tAsA[(None, stage_idx)],
                        tma_bar_ptr=bar_ptr,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, k_idx)],
                        tBsB[(None, stage_idx)],
                        tma_bar_ptr=bar_ptr,
                    )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_slice[(None, k_idx)],
                        tAsSFA[(None, stage_idx)],
                        tma_bar_ptr=bar_ptr,
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB_slice[(None, k_idx)],
                        tBsSFB[(None, stage_idx)],
                        tma_bar_ptr=bar_ptr,
                    )
                    mainloop_pipeline.producer_commit(mainloop_producer_state)
                    mainloop_producer_state.advance()

                if cutlass.const_expr(self.lora_k > 0):
                    num_slots = lora_slots[0]
                    for slot_i in cutlass.range(0, num_slots, 1, unroll=1):
                        slot = lora_slots[1 + slot_i]
                        weight_l = slot * lora_experts + expert
                        plane_l = slot
                        if cutlass.const_expr(not self.contiguous_segments):
                            plane_l = weight_l
                        for lk in cutlass.range_constexpr(self.num_lora_k_tiles):
                            # Reuse the mainloop ring with exact BF16 LoRA byte count.
                            mainloop_pipeline.sync_object_empty.wait(
                                mainloop_producer_state.index,
                                mainloop_producer_state.phase,
                            )
                            cute.arch.fence_view_async_shared()
                            mainloop_pipeline.sync_object_full.arrive_and_expect_tx(
                                mainloop_producer_state.index,
                                lora_tma_bytes,
                            )
                            bar_ptr = mainloop_pipeline.producer_get_barrier(
                                mainloop_producer_state
                            )
                            stage_idx = mainloop_producer_state.index
                            cute.copy(
                                tma_atom_lw,
                                tLWgLW[(None, mma_tile_coord_mnl[0], lk, weight_l)],
                                tLWsLW[(None, stage_idx)],
                                tma_bar_ptr=bar_ptr,
                            )
                            cute.copy(
                                tma_atom_lp,
                                tLPgLP[(None, mma_tile_coord_mnl[1], lk, plane_l)],
                                tLPsLP[(None, stage_idx)],
                                tma_bar_ptr=bar_ptr,
                            )
                            mainloop_pipeline.producer_commit(mainloop_producer_state)
                            mainloop_producer_state.advance()

                work_tile = tile_sched.advance_to_next_work()

            mainloop_pipeline.producer_tail(mainloop_producer_state)

        # =====================================================================
        # Math + epilogue warps (8 warps = 256 threads)
        # =====================================================================
        elif warp_idx < self.num_mma_warps:
            # Skip setmaxregister_increase on 9-warp SM120 CTAs (not warpgroup-aligned).

            thr_mma = tiled_mma.get_slice(tidx)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            tCrSFA = self._partition_fragment_SFA(sSFA[None, None, 0], thr_mma, tidx)
            sSFB_sub0 = cute.local_tile(
                sSFB,
                cute.slice_(self.tile_shape_mnk, (0, None, None)),
                (cutlass.Int32(0), 0, None),
            )
            tCrSFB_full = self._partition_fragment_SFB(
                sSFB_sub0[None, None, 0], thr_mma, tidx
            )

            c_identity = cute.make_identity_tensor(
                (self.tile_shape_mnk[0], self.tile_shape_mnk[1])
            )
            tCcC = thr_mma.partition_C(c_identity)
            accumulators = cute.make_rmem_tensor(tCcC.shape, self.acc_dtype)
            acc_flat = cute.group_modes(accumulators, 0, cute.rank(accumulators))
            coord_flat = cute.group_modes(tCcC, 0, cute.rank(tCcC))
            acc_num_elems = cute.size(accumulators)

            num_k_blocks = cute.size(tCrA, mode=[2])
            per_warp_n = self.tile_shape_mnk[1] // self.atom_shape[1]
            ldm_num_b = 4 if per_warp_n >= 16 else 2

            atom_ldm_a = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), self.a_dtype
            )
            atom_ldm_b = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, ldm_num_b), self.b_dtype
            )
            smem_copy_a = cute.make_tiled_copy_A(atom_ldm_a, tiled_mma)
            smem_copy_b = cute.make_tiled_copy_B(atom_ldm_b, tiled_mma)
            thr_copy_a = smem_copy_a.get_slice(tidx)
            thr_copy_b = smem_copy_b.get_slice(tidx)
            tCsA_view = thr_copy_a.partition_S(sA)
            tCrA_view = thr_copy_a.retile(tCrA)
            tCsB_view = thr_copy_b.partition_S(sB)
            tCrB_view = thr_copy_b.retile(tCrB)

            atom_copy_sf = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.sf_dtype
            )
            smem_copy_sfa = cute.make_tiled_copy(
                atom_copy_sf,
                self._get_layoutSFA_TV(tiled_mma),
                (
                    cute.size(tiled_mma.permutation_mnk[0]),
                    cute.size(tiled_mma.permutation_mnk[2]),
                ),
            )
            thr_copy_sfa = smem_copy_sfa.get_slice(tidx)
            tCsSFA_view = thr_copy_sfa.partition_S(sSFA)
            tCrSFA_view = thr_copy_sfa.retile(tCrSFA)

            if cutlass.const_expr(not self.direct_sfb):
                smem_copy_sfb = cute.make_tiled_copy(
                    atom_copy_sf,
                    self._get_layoutSFB_TV(tiled_mma),
                    (
                        cute.size(tiled_mma.permutation_mnk[1]),
                        cute.size(tiled_mma.permutation_mnk[2]),
                    ),
                )
                thr_copy_sfb = smem_copy_sfb.get_slice(tidx)
                tCsSFB_full_view = thr_copy_sfb.partition_S(sSFB)
                tCrSFB_full_view = thr_copy_sfb.retile(tCrSFB_full)

            if cutlass.const_expr(self.lora_k > 0):
                lora_thr_mma = tiled_mma_lora.get_slice(tidx)
                tCsLW = lora_thr_mma.partition_A(sLW)
                tCsLP = lora_thr_mma.partition_B(sLP)
                tCrLW = tiled_mma_lora.make_fragment_A(tCsLW[None, None, None, 0])
                tCrLP = tiled_mma_lora.make_fragment_B(tCsLP[None, None, None, 0])
                lora_ldm_a = cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16
                )
                lora_ldm_b = cute.make_copy_atom(
                    cute.nvgpu.warp.LdMatrix8x8x16bOp(False, ldm_num_b),
                    cutlass.BFloat16,
                )
                lora_copy_a = cute.make_tiled_copy_A(lora_ldm_a, tiled_mma_lora)
                lora_copy_b = cute.make_tiled_copy_B(lora_ldm_b, tiled_mma_lora)
                lora_thr_a = lora_copy_a.get_slice(tidx)
                lora_thr_b = lora_copy_b.get_slice(tidx)
                tCsLW_view = lora_thr_a.partition_S(sLW)
                tCrLW_view = lora_thr_a.retile(tCrLW)
                tCsLP_view = lora_thr_b.partition_S(sLP)
                tCrLP_view = lora_thr_b.retile(tCrLP)

            if cutlass.const_expr(self.use_tma_store):
                tma_store_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.epi_stage,
                    producer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread,
                        self.num_mma_warps * self.num_threads_per_warp,
                    ),
                )
                copy_atom_r2s = cute.make_copy_atom(
                    cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), 2),
                    self.c_dtype,
                )
                tiled_copy_c_atom = cute.make_tiled_copy_C_atom(
                    copy_atom_r2s, tiled_mma
                )
                tiled_copy_r2s = cute.make_tiled_copy_S(
                    copy_atom_r2s, tiled_copy_c_atom
                )
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sD = thr_copy_r2s.partition_D(sC)
                tRS_rAcc = tiled_copy_r2s.retile(accumulators)
                rD_shape = cute.shape(thr_copy_r2s.partition_S(sC))
                tRS_rD_layout = cute.make_layout(rD_shape[:3])
                tRS_rD = cute.make_rmem_tensor(tRS_rD_layout.shape, self.acc_dtype)
                tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, self.c_dtype)
                stores_issued = cutlass.Int32(0)

            while work_tile.is_valid_tile:
                mma_tile_coord_mnl = self._tile_coord_mnl(work_tile, group_m)
                expert = work_tile.expert_idx
                sfb_sub_offset = mma_tile_coord_mnl[1] % self.sfb_tiles_per_atom

                if cutlass.const_expr(self.sfb_tiles_per_atom > 1):
                    sSFB_tile = cute.local_tile(
                        sSFB,
                        cute.slice_(self.tile_shape_mnk, (0, None, None)),
                        (sfb_sub_offset, 0, None),
                    )
                    if cutlass.const_expr(self.direct_sfb):
                        tCrSFB_tile = tCrSFB_full
                    else:
                        tCsSFB_tile_view = thr_copy_sfb.partition_S(sSFB_tile)
                        tCrSFB_tile = self._partition_fragment_SFB(
                            sSFB_tile[None, None, 0], thr_mma, tidx
                        )
                        tCrSFB_tile_view = thr_copy_sfb.retile(tCrSFB_tile)
                else:
                    tCsSFB_tile_view = tCsSFB_full_view
                    tCrSFB_tile = tCrSFB_full
                    tCrSFB_tile_view = tCrSFB_full_view

                accumulators.fill(0.0)

                # Base block-scaled K-loop (handles k_tile_cnt == 0 cleanly).
                for _k_tile in cutlass.range(0, work_tile.k_tile_cnt, 1, unroll=1):
                    mainloop_pipeline.consumer_wait(mainloop_consumer_state)
                    stage_idx = mainloop_consumer_state.index

                    tCsA_p = tCsA_view[None, None, None, stage_idx]
                    tCsB_p = tCsB_view[None, None, None, stage_idx]
                    tCsSFA_p, tCrSFA_p = _align_sf_copy_ranks(
                        cute.filter_zeros(tCsSFA_view[None, None, None, stage_idx]),
                        cute.filter_zeros(tCrSFA_view),
                    )
                    cute.copy(smem_copy_sfa, tCsSFA_p, tCrSFA_p)

                    if cutlass.const_expr(self.direct_sfb):
                        sfb_part = self._partition_sfb_view(
                            sSFB_tile[None, None, stage_idx], thr_mma, tidx
                        )
                        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                            cute.autovec_copy(
                                cute.filter_zeros(sfb_part[None, None, k_block_idx]),
                                cute.filter_zeros(tCrSFB_tile[None, None, k_block_idx]),
                            )
                    else:
                        tCsSFB_p, tCrSFB_p = _align_sf_copy_ranks(
                            cute.filter_zeros(
                                tCsSFB_tile_view[None, None, None, stage_idx]
                            ),
                            cute.filter_zeros(tCrSFB_tile_view),
                        )
                        cute.copy(smem_copy_sfb, tCsSFB_p, tCrSFB_p)

                    for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                        cute.copy(
                            smem_copy_a,
                            tCsA_p[None, None, k_block_idx],
                            tCrA_view[None, None, k_block_idx],
                        )
                        cute.copy(
                            smem_copy_b,
                            tCsB_p[None, None, k_block_idx],
                            tCrB_view[None, None, k_block_idx],
                        )
                        for _mt in cutlass.range_constexpr(self.num_m_tiles):
                            for _nt in cutlass.range_constexpr(self.num_n_tiles):
                                mma_atom.set(
                                    WarpField.SFA,
                                    tCrSFA[None, _mt, k_block_idx].iterator,
                                )
                                mma_atom.set(
                                    WarpField.SFB,
                                    tCrSFB_tile[None, _nt, k_block_idx].iterator,
                                )
                                cute.gemm(
                                    mma_atom,
                                    accumulators[None, _mt, _nt],
                                    tCrA[None, _mt, k_block_idx],
                                    tCrB[None, _nt, k_block_idx],
                                    accumulators[None, _mt, _nt],
                                )

                    mainloop_pipeline.consumer_release(mainloop_consumer_state)
                    mainloop_consumer_state.advance()

                # In-place register scaling of the base accumulator BEFORE fused
                # BF16 LoRA MMA: preserves (C * alpha) * tok_scale FP32 rounding
                # prior to adding D with zero extra register accumulator.
                col_alpha = cutlass.Float32(1.0)
                if cutlass.const_expr(use_alpha):
                    half = (
                        mma_tile_coord_mnl[0] * self.tile_shape_mnk[0]
                    ) // alpha_rows_per_half
                    col_alpha = alpha[(expert, half)]

                if cutlass.const_expr(use_tok_scale):
                    token_base = mma_tile_coord_mnl[1] * self.tile_shape_mnk[1]
                    if tidx < self.tile_shape_mnk[1]:
                        token = token_base + tidx
                        if cutlass.const_expr(self.tok_scale_full_tiles):
                            sColScale[tidx] = tok_scale[(token, mma_tile_coord_mnl[2])]
                        else:
                            scale_val = cutlass.Float32(0.0)
                            if token < tok_scale.shape[0]:
                                scale_val = tok_scale[(token, mma_tile_coord_mnl[2])]
                            sColScale[tidx] = scale_val
                    self.mma_sync_barrier.arrive_and_wait()
                    for elem_i in cutlass.range_constexpr(acc_num_elems):
                        coord = coord_flat[elem_i]
                        val = acc_flat[elem_i]
                        if cutlass.const_expr(use_alpha):
                            val = val * col_alpha
                        acc_flat[elem_i] = val * sColScale[coord[1]]
                    # Ensure every math warp finishes reading sColScale before
                    # the next tile can overwrite it.
                    self.mma_sync_barrier.arrive_and_wait()
                elif cutlass.const_expr(use_alpha):
                    for elem_i in cutlass.range_constexpr(acc_num_elems):
                        acc_flat[elem_i] = acc_flat[elem_i] * col_alpha

                # In-place register fused down_b LoRA MMA (BF16 MmaF16BF16Op).
                if cutlass.const_expr(self.lora_k > 0):
                    num_slots = lora_slots[0]
                    for _slot_i in cutlass.range(0, num_slots, 1, unroll=1):
                        for _lk in cutlass.range_constexpr(self.num_lora_k_tiles):
                            mainloop_pipeline.consumer_wait(mainloop_consumer_state)
                            stage_idx = mainloop_consumer_state.index
                            cute.copy(
                                lora_copy_a,
                                tCsLW_view[None, None, None, stage_idx],
                                tCrLW_view,
                            )
                            cute.copy(
                                lora_copy_b,
                                tCsLP_view[None, None, None, stage_idx],
                                tCrLP_view,
                            )
                            cute.gemm(
                                tiled_mma_lora,
                                accumulators,
                                tCrLW,
                                tCrLP,
                                accumulators,
                            )
                            mainloop_pipeline.consumer_release(mainloop_consumer_state)
                            mainloop_consumer_state.advance()

                # Epilogue: store only live token columns without OOB writes.
                live_cols = (
                    group_rows[expert] - work_tile.tile_m_idx * self.tile_shape_mnk[1]
                )
                if cutlass.const_expr(self.use_tma_store):
                    if live_cols >= self.tile_shape_mnk[1]:
                        gC_slice = gC_mnl[(None, None, *mma_tile_coord_mnl)]
                        bSG_sD, bSG_gD = cpasync.tma_partition(
                            tma_atom_c,
                            0,
                            unit_cta,
                            cute.group_modes(sC, 0, 2),
                            cute.zipped_divide(gC_slice, self.epi_tile),
                        )
                        epi_rest_m = bSG_gD.shape[1][0]
                        epi_rest_n = bSG_gD.shape[1][1]
                        epi_tile_m = self.epi_tile[0]
                        epi_tile_n = self.epi_tile[1]
                        mma_tile_m = self.tile_shape_mnk[0] // cute.size(
                            tRS_rAcc, mode=[1]
                        )
                        mma_tile_n = self.tile_shape_mnk[1] // cute.size(
                            tRS_rAcc, mode=[2]
                        )
                        mma_m_per_epi = epi_tile_m // mma_tile_m
                        mma_n_per_epi = epi_tile_n // mma_tile_n

                        for epi_n in cutlass.range_constexpr(epi_rest_n):
                            for epi_m in cutlass.range_constexpr(epi_rest_m):
                                for mma_n_in_epi in cutlass.range_constexpr(
                                    mma_n_per_epi
                                ):
                                    for mma_m_in_epi in cutlass.range_constexpr(
                                        mma_m_per_epi
                                    ):
                                        mma_n = epi_n * mma_n_per_epi + mma_n_in_epi
                                        mma_m = epi_m * mma_m_per_epi + mma_m_in_epi
                                        tRS_rD_slice = tRS_rD[
                                            (None, mma_m_in_epi, mma_n_in_epi)
                                        ]
                                        tRS_rAcc_slice = tRS_rAcc[(None, mma_m, mma_n)]
                                        for elem_idx in cutlass.range_constexpr(
                                            cute.size(tRS_rD_slice)
                                        ):
                                            tRS_rD_slice[elem_idx] = tRS_rAcc_slice[
                                                elem_idx
                                            ]

                                tRS_rD_out.store(
                                    epilogue_op(tRS_rD.load()).to(self.c_dtype)
                                )
                                epi_buffer = stores_issued % self.epi_stage
                                cute.copy(
                                    tiled_copy_r2s,
                                    tRS_rD_out,
                                    tRS_sD[(None, None, None, epi_buffer)],
                                )
                                cute.arch.fence_proxy("async.shared", space="cta")
                                self.epilog_sync_barrier.arrive_and_wait()
                                if warp_idx == 0:
                                    cute.copy(
                                        tma_atom_c,
                                        bSG_sD[(None, epi_buffer)],
                                        bSG_gD[(None, (epi_m, epi_n))],
                                    )
                                    tma_store_pipeline.producer_commit()
                                    tma_store_pipeline.producer_acquire()
                                self.epilog_sync_barrier.arrive_and_wait()
                                stores_issued += 1
                    elif live_cols > 0:
                        # Partial tail tile: direct predicated global store preserves
                        # padding rows past live_cols with exact 1-row granularity.
                        m_base = mma_tile_coord_mnl[0] * self.tile_shape_mnk[0]
                        n_base = mma_tile_coord_mnl[1] * self.tile_shape_mnk[1]
                        c_slab = mma_tile_coord_mnl[2]
                        for elem_i in cutlass.range_constexpr(acc_num_elems):
                            m_coord = m_base + coord_flat[elem_i][0]
                            n_local = coord_flat[elem_i][1]
                            n_coord = n_base + n_local
                            if (
                                n_local < live_cols
                                and m_coord < directC_mnl.shape[0]
                                and n_coord < directC_mnl.shape[1]
                            ):
                                directC_mnl[(m_coord, n_coord, c_slab)] = epilogue_op(
                                    acc_flat[elem_i]
                                ).to(self.c_dtype)
                else:
                    # Direct predicated global store for narrow N=8 tiles (0 B sC).
                    if live_cols > 0:
                        m_base = mma_tile_coord_mnl[0] * self.tile_shape_mnk[0]
                        n_base = mma_tile_coord_mnl[1] * self.tile_shape_mnk[1]
                        c_slab = mma_tile_coord_mnl[2]
                        for elem_i in cutlass.range_constexpr(acc_num_elems):
                            m_coord = m_base + coord_flat[elem_i][0]
                            n_local = coord_flat[elem_i][1]
                            n_coord = n_base + n_local
                            if (
                                n_local < live_cols
                                and m_coord < directC_mnl.shape[0]
                                and n_coord < directC_mnl.shape[1]
                            ):
                                directC_mnl[(m_coord, n_coord, c_slab)] = epilogue_op(
                                    acc_flat[elem_i]
                                ).to(self.c_dtype)

                work_tile = tile_sched.advance_to_next_work()

            if cutlass.const_expr(self.use_tma_store):
                if warp_idx == 0:
                    tma_store_pipeline.producer_tail()

    def can_implement(
        self,
        problem_shape: Tuple[int, int, int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> bool:
        try:
            self._check_can_implement(
                problem_shape, a_dtype, b_dtype, c_dtype, a_major, b_major, c_major
            )
            return True
        except testing.CantImplementError:
            return False

    def _check_can_implement(
        self,
        problem_shape: Tuple[int, int, int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        c_dtype: Type[cutlass.Numeric],
        a_major: str,
        b_major: str,
        c_major: str,
    ) -> None:
        m, n, k, _l = problem_shape
        if a_dtype != b_dtype:
            raise testing.CantImplementError(
                f"A and B dtypes must match: {a_dtype} != {b_dtype}"
            )
        valid = {
            (cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, 32),
            (cutlass.Float4E2M1FN, cutlass.Float8E8M0FNU, 32),
            (cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, 16),
        }
        if (a_dtype, self.sf_dtype, self.sf_vec_size) not in valid:
            raise testing.CantImplementError(
                f"unsupported SM120 block-scaled combination {a_dtype}, "
                f"{self.sf_dtype}, sf_vec_size={self.sf_vec_size}"
            )
        if a_dtype == cutlass.Float8E4M3FN and not hasattr(
            cute.nvgpu.warp, "MmaMXF8Op"
        ):
            raise testing.CantImplementError(
                "installed CuTeDSL does not expose cute.nvgpu.warp.MmaMXF8Op"
            )
        if (
            a_dtype == cutlass.Float4E2M1FN
            and self.sf_vec_size == 32
            and not hasattr(cute.nvgpu.warp, "MmaMXF4Op")
        ):
            raise testing.CantImplementError(
                "installed CuTeDSL does not expose cute.nvgpu.warp.MmaMXF4Op"
            )
        if c_dtype is not cutlass.BFloat16:
            raise testing.CantImplementError(f"C must be BF16; got {c_dtype}")
        if a_major != "k" or b_major != "k" or c_major != "m":
            raise testing.CantImplementError(
                f"unsupported majors ({a_major}, {b_major}, {c_major}); "
                "expected ('k', 'k', 'm')"
            )
        if self.mma_tiler_mn[0] != 128 or self.mma_tiler_mn[1] not in (8, 64, 128):
            raise testing.CantImplementError(
                f"invalid SM120 block-scaled mma_tiler_mn {self.mma_tiler_mn}; "
                "expected (128, 8|64|128)"
            )
        if k % (4 * self.sf_vec_size) != 0:
            raise testing.CantImplementError(
                f"logical K = {k} must fill whole scale atoms of {4 * self.sf_vec_size}"
            )
        elem_align = 128 // a_dtype.width
        if k % elem_align != 0:
            raise testing.CantImplementError(
                f"K = {k} must be 16-byte aligned ({elem_align} elements)"
            )
        if m % 8 != 0:
            raise testing.CantImplementError(
                f"M = {m} must be 16-byte aligned for BF16 output (8 elements)"
            )
        if n <= 0 or m <= 0:
            raise testing.CantImplementError(f"M and N must be positive: {(m, n)}")
