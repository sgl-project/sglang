# Supported features:
# - BF16 & FP16 dtype
# - noncausal & causal attention
# - MHA, GQA, MQA
# - hdim 64, 96, 128, (192, 128).
# - varlen
# - sliding window
# - split-kv
# Unsupported features that will be added later:
# - page size != 128
# - more hdim (192, 256)
# Based on the cutlass example and cute-dsl example:
# https://github.com/NVIDIA/cutlass/tree/main/examples/77_blackwell_fmha
# https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/blackwell/fmha.py

import math
from typing import Tuple, Callable, Optional, Literal, NamedTuple
from functools import partial

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Boolean, const_expr
from cutlass.cute.nvgpu import cpasync
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.utils.blackwell_helpers as sm100_utils_basic
import cutlass.utils.blockscaled_layout as blockscaled_layout
from cutlass import pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.utils import ClcDynamicPersistentTileScheduler
from cutlass.cutlass_dsl import Arch, BaseDSL

from quack import copy_utils, layout_utils

from sglang.kernels.ops.attention.flash_attn.cute.compat import LayoutEnum, SmemAllocator, TmemAllocator
from sglang.kernels.ops.attention.flash_attn.cute.copy_utils import store_zero_fp32_row
from sglang.kernels.ops.attention.flash_attn.cute.paged_kv import PagedKVManager, resolve_paged_token
from sglang.kernels.ops.attention.flash_attn.cute.tensormap_utils import acquire_tensormap, bound_rows, cta_tensormap_slot
from sglang.kernels.ops.attention.flash_attn.cute.cute_dsl_utils import assume_tensor_aligned
from sglang.kernels.ops.attention.flash_attn.cute import utils
import sglang.kernels.ops.attention.flash_attn.cute.pipeline as pipeline_custom
import cutlass.pipeline as cutlass_pipeline
from sglang.kernels.ops.attention.flash_attn.cute.mask import AttentionMask
from sglang.kernels.ops.attention.flash_attn.cute.softmax import (
    SoftmaxSm100,
    apply_score_mod_inner,
    apply_learnable_sink,
    load_learnable_sink,
)
from sglang.kernels.ops.attention.flash_attn.cute.seqlen_info import SeqlenInfoQK
from sglang.kernels.ops.attention.flash_attn.cute.block_info import BlockInfo
from sglang.kernels.ops.attention.flash_attn.cute.block_sparsity import BlockSparseTensors
from sglang.kernels.ops.attention.flash_attn.cute.block_sparse_utils import (
    get_total_block_count,
    produce_block_sparse_loads_sm100,
    softmax_block_sparse_sm100,
    handle_block_sparse_empty_tile_correction_sm100,
)
from sglang.kernels.ops.attention.flash_attn.cute.pack_gqa import PackGQA, pack_gqa_layout
from sglang.kernels.ops.attention.flash_attn.cute import mma_sm100_desc as sm100_desc
from sglang.kernels.ops.attention.flash_attn.cute import blackwell_helpers as sm100_utils
from sglang.kernels.ops.attention.flash_attn.cute.named_barrier import NamedBarrierFwdSm100
from cutlass.cute import FastDivmodDivisorV2
from quack.cute_dsl_utils import ParamsBase
from sglang.kernels.ops.attention.flash_attn.cute.tile_scheduler import (
    SchedulerState,
    SchedulingMode,
    TileSchedulerArguments,
    TileSchedulerProtocol,
    SingleTileScheduler,
    StaticPersistentTileScheduler,
    SingleTileLPTScheduler,
    SingleTileVarlenScheduler,
    DynamicPersistentVarlenScheduler,
)
from sglang.kernels.ops.attention.flash_attn.cute.fa_logging import fa_log, fa_printf
from sglang.kernels.ops.attention.flash_attn.cute.utils import smid
from sglang.kernels.ops.attention.flash_attn.cute.utils import AuxData
from sglang.kernels.ops.attention.flash_attn.cute.config import (
    SM100_LAUNCH_REGISTERS,
    SM100_MAX_KV_STAGE,
    SM100_PV_ONES_ALIGN_BYTES,
    SM100_THREADS_PER_CTA,
    FwdConfig,
    sm100_num_softmax_stats,
    sm100_smem_capacity,
    sm100_uneven_kv_smem,
)

# Note [Low Precision Scaling]
# P is in (0, 1] and is cast to the input dtype before P @ V, so scaling it by 2^max_offset
# spends the dtype's unused upper code points on the probability tail. A positive
# rescale_threshold lets the row max lag by that many log2 units, so P can reach
# 2^(max_offset + rescale_threshold); above the dtype max the top probabilities saturate
# while the FP32 denominator still counts them in full, shrinking the output (#2716).

# log2 of the largest finite value representable in each supported input dtype.
_LOG2_DTYPE_MAX = {
    cutlass.Float8E4M3FN: math.log2(448.0),
    cutlass.Float8E5M2: math.log2(57344.0),
    cutlass.Float16: math.log2(65504.0),
    cutlass.BFloat16: math.log2(3.3895313892515355e38),
}


# NOTE [SM100 forward coordinate spaces]
# R = m_block_size, C = cta_group_size, S = q_stage; a work tile spans R*C*S effective rows.
#
#   physical CTA / CLC response
#        |  scheduler (NOTE [SM100 forward work coordinates], tile_scheduler.py)
#   (work_m, head, batch, split)        same on every CTA of a cluster
#        |  work_q_block(work_m, stage, cta_rank)
#   q_block                             R-row block index
#        |  * R + row_in_cta
#   q_row                               batch-local effective row, packed under pack_gqa
#        |  layouts, seqlen_info offsets
#   memory
#
# Row strides for (row_in_cta, cta_rank, stage, work_m) are (1, R, R*C, R*C*S).
# R=128, C=S=2, work_m=0:
#              CTA 0       CTA 1
#   stage 0    0..127      128..255
#   stage 1  256..383      384..511
#
# Users: LSE and non-TMA Q/O index by the CTA's q_block. TMA Q/O tile work_m and partition by
# stage and CTA. Mask and score_mod pass cta_rank=0 because their thr_mma partitions already
# include the CTA's rows; the block-sparse stage end is (work_q_block(work_m, stage, 0) + C) * R.
# q_row drives the Q/O/LSE tail predicates and the packed-GQA sink head.


def work_q_block(work_m, stage, cta_rank, *, q_stage: int, cta_group_size: int):
    """R-row block index for one CTA and Q stage of a work tile.

    See NOTE [SM100 forward coordinate spaces].
    """
    return (work_m * q_stage + stage) * cta_group_size + cta_rank


# MXFP8: one E8M0 scale per 32 elements along the MMA reduction axis.
MXFP8_SF_VEC_SIZE = 32


def with_stage_stride(layout: cute.ComposedLayout, stage_stride: int) -> cute.ComposedLayout:
    """Swizzled SMEM layout with its last (stage) mode re-strided to stage_stride elements."""
    outer = layout.outer
    return cute.make_composed_layout(
        layout.inner, 0, cute.make_layout(outer.shape, stride=(*outer.stride[:-1], stage_stride))
    )


class OnesSpec(NamedTuple):
    """One P @ ones MMA and the SMEM layout of its all-ones B tile, for one P dtype."""

    tiled_mma: cute.TiledMma
    smem_layout: cute.ComposedLayout


class OnesMma(NamedTuple):
    """One P @ ones MMA: the tiled MMA, its TMEM A fragments (last mode: S stage) and SMEM B."""

    tiled_mma: cute.TiledMma
    tA: cute.Tensor
    tB: cute.Tensor


class PvOnes(NamedTuple):
    """P @ ones row-sum MMAs: E4M3 P, BF16 P (causal diagonal, sm_107) and the accumulator tiles
    (last mode: holding stage; see ones_tile)."""

    fp8: OnesMma
    bf16: OnesMma | None
    acc: cute.Tensor


class OnesLoad(NamedTuple):
    """TMEM -> RMEM load of the ones MMA's row sum: thread copy, TMEM source, RMEM shape."""

    thr_copy: cute.TiledCopy
    src: cute.Tensor
    dst_shape: tuple


class DelayedRowSum(NamedTuple):
    """A row sum the ones MMA supplies some steps late: its load and the per-tile pending registers."""

    load: OnesLoad
    pending: cute.Tensor


class BlockScaledSf(NamedTuple):
    """TMEM scale factors of one block-scaled MMA (A and B) and their SMEM -> TMEM copies."""

    tSFA: cute.Tensor
    tSFB: cute.Tensor
    copy_a: cute.TiledCopy
    copy_b: cute.TiledCopy
    src_a: cute.Tensor  # SMEM descriptors; last mode is the SMEM stage
    src_b: cute.Tensor
    dst_a: cute.Tensor
    dst_b: cute.Tensor


class DescaleTensors(NamedTuple):
    q_descale: Optional[cute.Tensor] = None
    k_descale: Optional[cute.Tensor] = None
    v_descale: Optional[cute.Tensor] = None

    def __new_from_mlir_values__(self, values):
        # only the present members were extracted: put each value back in its own slot
        values = iter(values)
        return DescaleTensors(*(None if t is None else next(values) for t in self))


class FlashAttentionForwardSm100:

    def __init__(
        self,
        # dtype: Type[cutlass.Numeric],
        head_dim: int,
        head_dim_v: Optional[int] = None,
        qhead_per_kvhead: cutlass.Constexpr[int] = 1,
        is_causal: bool = False,
        is_local: bool = False,
        q_subtile_factor: int = 1,
        kv_subtile_factor: int = 1,
        score_mod: cutlass.Constexpr | None = None,
        mask_mod: cutlass.Constexpr | None = None,
        has_aux_tensors: cutlass.Constexpr = False,
        paged_kv_non_tma: bool = False,
        is_varlen_q: bool = False,
        has_tile_count_semaphore: bool = False,
        seqlen_k_per_split: Optional[int] = None,
        *,
        config: FwdConfig,
        qk_blockscaled: bool = False,
        pv_blockscaled: bool = False,
        pv_normalizer: str = "rounded_p",
        batch_invariant: bool = False,
    ):
        """config is a validated SM100/SM110 FwdConfig; the kernel copies its fields."""
        self.batch_invariant = batch_invariant
        self.pv_blockscaled = pv_blockscaled
        assert pv_normalizer == "rounded_p" or pv_blockscaled
        self.pv_fp32_normalizer = pv_normalizer == "fp32"
        self.pv_causal_bf16 = pv_blockscaled and is_causal
        if pv_blockscaled:
            assert qk_blockscaled and not is_local
        self.qk_blockscaled = qk_blockscaled
        if qk_blockscaled:
            assert head_dim in (64, 128) and head_dim_v in (None, 64, 128)
            assert not config.use_2cta_instrs
            assert not (config.pack_gqa or is_varlen_q or paged_kv_non_tma or config.num_splits > 1)
            assert config.tile_m == 128 and config.tile_n == 128
            assert not config.use_s_ping_pong
        self.use_tma_KV = not paged_kv_non_tma
        # self.dtype = dtype
        # padding head_dim to a multiple of 16 as k_block_size
        hdim_multiple_of = 16
        self.head_dim_padded = int(math.ceil(head_dim / hdim_multiple_of) * hdim_multiple_of)
        head_dim_v = head_dim_v if head_dim_v is not None else head_dim
        self.same_hdim_kv = head_dim == head_dim_v
        self.head_dim_v_padded = int(math.ceil(head_dim_v / hdim_multiple_of) * hdim_multiple_of)
        self.same_hdim_kv_padded = self.head_dim_padded == self.head_dim_v_padded
        self.check_hdim_oob = head_dim != self.head_dim_padded
        self.check_hdim_v_oob = head_dim_v != self.head_dim_v_padded
        self.m_block_size = config.tile_m
        self.n_block_size = config.tile_n
        self.q_stage = config.q_stage
        assert self.q_stage in [1, 2]
        self.use_2cta_instrs = config.use_2cta_instrs
        # If split_P_arrive, the softmax warps write some columns of P first, signal to the MMA warp
        # to being the P @ V MMA, then write the rest of P and signal again. This allows some overlap
        # between compute the last couple columns of P and the P @ V MMA.
        self.split_P_arrive = self.n_block_size // 4 * 3
        self.split_P_arrive = int(self.split_P_arrive / 32) * 32  # multiple of 32
        assert self.split_P_arrive % 32 == 0
        assert self.split_P_arrive < self.n_block_size
        assert seqlen_k_per_split is None or seqlen_k_per_split % self.n_block_size == 0
        self.num_n_blocks_per_split = (
            seqlen_k_per_split // self.n_block_size if seqlen_k_per_split is not None else None
        )
        self.arch = BaseDSL._get_dsl().get_arch_enum()
        assert self.arch.is_family_of(Arch.sm_100f) or self.arch.is_family_of(Arch.sm_110f), \
            "Only SM 10.x and 11.x are supported"
        # sm_107 block-scaled MMAs consume K=64 per instruction (sm_100/sm_103: K=32).
        self.is_sm107 = self.arch.major == 10 and self.arch.minor >= 7
        # Native PV on sm_107 gives its scale factors dedicated TMEM columns (exclusive allocation).
        self.dedicated_sf = pv_blockscaled and self.is_sm107
        # Otherwise, with two Q stages, QK_i's scale factors alias the other stage's S in TMEM
        # (see mma).
        self.sf_overlap = qk_blockscaled and self.q_stage == 2 and not self.dedicated_sf
        # sm_107 native PV schedule (config.SM107_MXFP8_PV_TUNING); validate_fwd_config admits
        # these fields only on this path.
        assert self.dedicated_sf or not (
            config.split_p_k64 or config.sm_stats_mbarrier or config.sm_stats_early
        ), "split_p_k64 / sm_stats_mbarrier / sm_stats_early need sm_107 native PV"
        self.sm_stats_mbarrier = config.sm_stats_mbarrier
        self.sm_stats_early = config.sm_stats_early
        if self.dedicated_sf:
            # sm_100/sm_103 split P arrival as for BF16. On sm_107 the split point must be a
            # multiple of the K=64 PV instruction.
            self.split_P_arrive = 64 if config.split_p_k64 else 0
        # NOTE [Rounded-P PV row sums in TMEM]
        # Rounded-P mode normalizes with the sum of the same quantized P that PV reads. The MMA warp
        # issues P @ ones on PV's TMEM P operand and an all-ones SMEM B tile (N=pv_ones_n), so each
        # of the 16 accumulator columns holds that row sum. The accumulator tile of stage s:
        #
        # sm_100/sm_103 (pv_ones_step_sum, two Q stages, no spare TMEM): the last 16 columns of
        # S_{1-s}, dead from softmax_{1-s}'s S load until QK_{1-s}(i+1). Stage s's sum MMA follows
        # that load (the sf_overlap acquire) and precedes QK_s(i+1), so softmax_s reads it with
        # S_s(i+1), one step late, before its own sf_overlap release. The tile's last PV has no
        # next QK to precede, and BF16-band P covers the borrowed columns, so those steps sum P in
        # software; the first E4M3 step after the band, with nothing pending, does not read them.
        # E4M3 sums are exact in FP32, so O is bitwise unchanged.
        #     S_t columns: [0,8) SF of QK_{1-t} | [64,96) E4M3 P_t | [96,104) SF of P_t/V
        #                  | [112,128) sum(P_{1-t})
        #
        # sm_107 (pv_ones_acc_sum): dedicated 16 columns after the scale factors. Every PV,
        # BF16 band included, accumulates its sum there as it accumulates O, so the correction
        # warps rescale column 0 with O; column 0 is then the running sum they normalize by.
        self.pv_ones_step_sum = pv_blockscaled and self.sf_overlap and not self.pv_fp32_normalizer
        self.pv_ones_acc_sum = self.dedicated_sf and not self.pv_fp32_normalizer
        self.pv_ones_sum = self.pv_ones_step_sum or self.pv_ones_acc_sum
        self.pv_ones_n = 16

        self.cta_group_size = 2 if self.use_2cta_instrs else 1
        # cta_tiler M covers one CTA; a scheduler work tile spans cta_group_size CTAs (work_q_block).
        self.cta_tiler = (self.q_stage * self.m_block_size, self.n_block_size, self.head_dim_padded)
        # With 2CTA, the MMA tiler M covers both CTAs, so it's cta_group_size * m_block_size.
        # Each CTA owns m_block_size rows; the 2CTA MMA instruction spans both.
        self.mma_tiler_qk = (
            self.cta_group_size * self.m_block_size, self.n_block_size, self.head_dim_padded
        )
        self.mma_tiler_pv = (
            self.cta_group_size * self.m_block_size, self.head_dim_v_padded, self.n_block_size
        )
        self.qk_acc_dtype = Float32
        self.pv_acc_dtype = Float32
        self.cluster_shape_mn = (2, 1) if self.use_2cta_instrs else (1, 1)
        self.is_static_persistent = config.is_static_persistent
        self.is_causal = is_causal
        self.is_local = is_local
        self.is_varlen_q = is_varlen_q
        self.qhead_per_kvhead = qhead_per_kvhead
        self.is_split_kv = config.num_splits > 1
        self.pack_gqa = config.pack_gqa
        # Half-width fp32 sO preserves two KV stages; unchanged column bounds require exact hd256.
        self.chunked_split_epi = self.is_split_kv and head_dim_v == 256
        self.epi_head_dim_v = 128 if self.chunked_split_epi else self.head_dim_v_padded
        assert not (config.use_tma_o and self.chunked_split_epi), "hd256 SplitKV uses a chunked epilogue"
        self.use_tma_O = config.use_tma_o
        self.use_correction_warps_for_epi = not self.use_tma_O
        self.q_subtile_factor = q_subtile_factor
        self.kv_subtile_factor = kv_subtile_factor
        assert (
            not self.is_split_kv or self.head_dim_v_padded < 192 or self.chunked_split_epi
        ), "SplitKV is not supported for hdim_v >= 192 except 256"
        self.score_mod = score_mod
        self.mask_mod = mask_mod
        self.score_vec_size: cutlass.Constexpr = getattr(
            score_mod, "__vec_size__", 1 if cutlass.const_expr(has_aux_tensors) else 2
        )
        self.mask_vec_size: cutlass.Constexpr = getattr(mask_mod, "__vec_size__", 1)
        # Does S1 need to wait for S0 to finish
        # self.s0_s1_barrier = self.head_dim_padded in [64, 96] and (not self.is_causal and not self.is_local)
        # SM103 ld.red is profitable except for D32 when scores are unmodified. is_family_of
        # intentionally also matches later sm_10x.
        self.use_ldred_rowmax = (
            self.arch.is_family_of(Arch.sm_103f)
            and self.score_mod is None
            and self.mask_mod is None
            and self.head_dim_padded != 32
        )
        # FwdConfig carries the exp2 emulation choice; see config.select_ex2_emu.
        self.ex2_emu_freq = config.ex2_emu_freq
        self.ex2_emu_start_frg = config.ex2_emu_start_frg
        self.s0_s1_barrier = False

        assert self.use_tma_KV or not (self.check_hdim_oob or self.check_hdim_v_oob), (
            "Paged KV does not support irregular head dim"
        )

        # validate_fwd_config rejects CLC without TMA KV or with a varlen-Q tile-count semaphore.
        assert not config.use_clc_scheduler or (
            self.use_tma_KV and not (has_tile_count_semaphore and is_varlen_q)
        ), "CLC requires TMA KV and no varlen-Q tile-count semaphore"
        self.use_clc_scheduler = config.use_clc_scheduler
        assert not config.use_dynamic_varlen or (has_tile_count_semaphore and is_varlen_q), (
            "use_dynamic_varlen needs the varlen-Q tile-count semaphore the interface allocates"
        )
        self.dynamic_persistent = (
            has_tile_count_semaphore and is_varlen_q
        ) or self.use_clc_scheduler
        self.is_persistent = self.dynamic_persistent or self.is_static_persistent
        # FwdConfig owns the SMEM layout (config.select_sm100_smem_layout); validate_fwd_config
        # checks it fits, and __call__ asserts the resulting SharedStorage does.
        self.overlap_sO_sQ = config.overlap_sO_sQ
        self.kv_stage = config.kv_stage
        assert 2 <= self.kv_stage <= SM100_MAX_KV_STAGE, f"kv_stage={self.kv_stage}"
        self.s_stage = 2
        assert self.s_stage >= self.q_stage
        # For hdim 192,128 1CTA, we don't have enough smem to store all 3 stages of KV:
        # 128 x 192 x 2 bytes x 3 stages = 144KB, and we need 96KB for Q.
        # Instead we store smem as [smem_large, smem_small, smem_large], where smem_large is
        # 128 x 192 and smem_small is 128 x 128. We set the stride between the stages to be
        # 128 * 160, so that indexing the 0th and 2nd stages will get the right address,
        # but for the 1st stage we need to add or subtract (depending on phase) 128 x 64.
        self.uneven_kv_smem = sm100_uneven_kv_smem(
            self.head_dim_padded, self.head_dim_v_padded, self.kv_stage, self.use_2cta_instrs
        )
        self.uneven_kv_smem_offset = (
            self.n_block_size * (self.head_dim_padded - self.head_dim_v_padded) // 2
            if self.uneven_kv_smem
            else 0
        )
        assert self.uneven_kv_smem_offset % 1024 == 0
        self.sched_stages = 1
        if self.use_clc_scheduler:
            assert self.cluster_shape_mn[1] == 1, f"CLC requires cluster N == 1: {self.cluster_shape_mn}"
            assert self.cluster_shape_mn[0] in (1, 2), f"bad CLC cluster M: {self.cluster_shape_mn}"
            assert self.cluster_shape_mn[0] == self.cta_group_size, (
                f"CLC cluster M != cta_group_size: {self.cluster_shape_mn}, {self.cta_group_size}"
            )

        self.scheduling_mode = (
            SchedulingMode.CLC if self.use_clc_scheduler
            else SchedulingMode.DYNAMIC if self.dynamic_persistent
            else SchedulingMode.STATIC
        )

        self.use_varlen_scheduler = False
        if is_varlen_q:
            if self.dynamic_persistent and not self.use_clc_scheduler:
                self.use_varlen_scheduler = True
                self.TileScheduler = DynamicPersistentVarlenScheduler
            elif self.is_static_persistent and not self.use_clc_scheduler:
                self.TileScheduler = StaticPersistentTileScheduler
            else:
                self.use_varlen_scheduler = True
                self.TileScheduler = SingleTileVarlenScheduler
        elif self.is_causal or self.is_local or self.use_clc_scheduler:
            self.TileScheduler = SingleTileLPTScheduler
        elif self.is_static_persistent:
            self.TileScheduler = StaticPersistentTileScheduler
        else:
            self.TileScheduler = SingleTileScheduler

        fa_log(1, f"TileScheduler={self.TileScheduler.__name__}, scheduling_mode={self.scheduling_mode.name}, USE_2CTA={self.use_2cta_instrs}")

        self.softmax0_warp_ids = (0, 1, 2, 3)
        self.softmax1_warp_ids = (4, 5, 6, 7)
        self.correction_warp_ids = (8, 9, 10, 11)
        self.mma_warp_id = 12
        self.epilogue_warp_ids = (13,)
        self.load_warp_ids = (14,)
        self.empty_warp_ids = (15,)
        self.tmem_arch = "sm_107" if self.dedicated_sf else "sm_100"
        self.tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols(self.tmem_arch)

        self.threads_per_cta = cute.arch.WARP_SIZE * len(
            (
                *self.softmax0_warp_ids,
                *self.softmax1_warp_ids,
                *self.correction_warp_ids,
                self.mma_warp_id,
                *self.load_warp_ids,
                *self.epilogue_warp_ids,
                *self.empty_warp_ids,
            )
        )
        # config.select_sm100_registers and its validation assume this launch shape.
        assert self.threads_per_cta == SM100_THREADS_PER_CTA

        self.use_tma_Q = not (self.pack_gqa and self.m_block_size % self.qhead_per_kvhead != 0)
        self.use_s_ping_pong = config.use_s_ping_pong
        if self.use_s_ping_pong:
            assert self.q_stage == 1, "S ping-pong requires q_stage == 1 (one Q tile per CTA)"
            assert self.head_dim_padded in (64, 128, 256) and self.n_block_size == 128
        # S/P/O pipeline depth: two ping-pong TMEM slots for S/P, else one per Q stage
        self.s_p_o_stage = 2 if self.use_s_ping_pong else self.q_stage

        if self.q_stage == 1:
            if not self.use_tma_KV or not self.use_tma_Q:
                self.empty_warp_ids = self.empty_warp_ids + self.load_warp_ids
                self.load_warp_ids = self.softmax1_warp_ids
            else:
                self.empty_warp_ids = self.empty_warp_ids + self.softmax1_warp_ids
            self.softmax1_warp_ids = ()
        elif not self.use_tma_KV:
            self.load_warp_ids = (14, 15)
            self.empty_warp_ids = ()

        if self.use_correction_warps_for_epi:
            self.empty_warp_ids = self.empty_warp_ids + self.epilogue_warp_ids
            self.epilogue_warp_ids = self.correction_warp_ids

        if self.use_clc_scheduler:
            assert len(self.empty_warp_ids) > 0, "CLC scheduling requires an empty warp"
        # CLC dedicates an empty warp to scheduling (idle under clc_late_claim, when the load warp
        # claims); dynamic scheduling claims from the first load warp after it issues the current
        # tile's loads.
        self.scheduler_warp_id = self.empty_warp_ids[0] if self.use_clc_scheduler else None
        # NOTE [global LPT] (config.py); validate_fwd_config admits it only on this scheduler path.
        self.lpt_global = config.lpt_global
        assert not self.lpt_global or (
            self.use_clc_scheduler
            and self.cta_group_size == 1
            and not self.is_split_kv
            and self.TileScheduler is SingleTileLPTScheduler
        ), "lpt_global needs 1CTA unsplit dense CLC"
        # Claim after the current tile's loads to avoid reserving work during long causal tiles.
        self.clc_late_claim = (
            self.use_clc_scheduler
            and self.cta_group_size == 1
            and self.TileScheduler is SingleTileLPTScheduler
            and not self.is_split_kv
            and len(self.load_warp_ids) == 1
        )

        self.tmem_s_offset = [0, self.n_block_size]  # e.g., 0, 128
        self.tmem_o_offset = [
            self.tmem_s_offset[-1] + self.n_block_size + i * self.head_dim_v_padded
            for i in range(self.q_stage)
        ]  # e.g., 256, 384
        self.tmem_total = self.tmem_o_offset[-1] + self.head_dim_v_padded
        self.tmem_sf_base = self.tmem_total
        # P @ ones accumulator tiles, indexed by the TMEM stage holding them (ones_tile maps a
        # stage to its tile; NOTE [Rounded-P PV row sums in TMEM]): the first column of holder 0,
        # then (number of holders, column stride between them).
        if self.pv_ones_step_sum:
            self.tmem_ones_offset = self.tmem_s_offset[0] + self.n_block_size - self.pv_ones_n
            self.tmem_ones_stages = (2, self.tmem_s_offset[1] - self.tmem_s_offset[0])
        if self.dedicated_sf:
            self.tmem_total += 16
        if self.pv_ones_acc_sum:
            self.tmem_ones_offset = self.tmem_total
            self.tmem_ones_stages = (self.q_stage, self.pv_ones_n)
            self.tmem_total += self.q_stage * self.pv_ones_n
        assert self.tmem_total <= self.tmem_alloc_cols
        self.tmem_s_to_p_offset = self.n_block_size // 2
        self.tmem_p_offset = [
            self.tmem_s_offset[i] + self.tmem_s_to_p_offset for i in range(2)
        ]  # 0, 128

        # vec buffer for row_max & row_sum
        self.tmem_vec_offset = self.tmem_s_offset

        self.num_regs_softmax = config.registers.softmax
        self.num_regs_correction = config.registers.correction
        self.num_regs_other = config.registers.other
        # See NOTE [softmax stats release order] in config.py.
        self.sm_stats_cross_stage = config.sm_stats_cross_stage

        self.buffer_align_bytes = 1024

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
        mK: cute.Tensor,  # (b_k, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k or (num_pages, page_size, h_k, d) if there is page_table
        mV: cute.Tensor,  # (b_k, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k or (num_pages, page_size, h_k, dv) if there is page_table
        mO: cute.Tensor,  # (b, s_q, h, dv) or (total_q, h, dv) if there is cu_seqlens_q
        mLSE: Optional[cute.Tensor],
        softmax_scale: Float32,
        mCuSeqlensQ: Optional[cute.Tensor] = None,
        mCuSeqlensK: Optional[cute.Tensor] = None,
        mSeqUsedQ: Optional[cute.Tensor] = None,
        mSeqUsedK: Optional[cute.Tensor] = None,
        mPageTable: Optional[cute.Tensor] = None,  # (b_k, max_num_pages_per_seq)
        window_size_left: Int32 | int | None = None,
        window_size_right: Int32 | int | None = None,
        learnable_sink: Optional[cute.Tensor] = None,
        descale_tensors: Optional[DescaleTensors] = None,
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
        aux_data: AuxData = AuxData(),
        num_splits_dynamic_ptr: Optional[cute.Tensor] = None,
        tile_count_semaphore: Optional[cute.Tensor] = None,
        virtual_batch_idx_ptr: Optional[cute.Tensor] = None,
        num_nheads_in_l2_ptr: Optional[cute.Tensor] = None,
        mCuTotalMBlocks: Optional[cute.Tensor] = None,
        mCuTotalSplitsMBlocks: Optional[cute.Tensor] = None,
        mBlocksToBatchIdx: Optional[cute.Tensor] = None,
        max_seqlen_q: Int32 | int | None = None,
        tensormap_workspace: Optional[cute.Tensor] = None,  # (num_ctas, 16) Int64, one TMA descriptor per CTA
        mSFQ: cute.Tensor | None = None,
        mSFK: cute.Tensor | None = None,
        mSFV: cute.Tensor | None = None,
        mV_bf16: cute.Tensor | None = None,
        # Always keep stream as the last parameter (EnvStream: obtained implicitly via TVM FFI).
        stream: cuda.CUstream = None,
    ):
        """Execute the Fused Multi-Head Attention operation on the provided tensors.

        This method prepares the input tensors for processing, validates their shapes and types,
        configures the computation parameters, and launches the CUDA kernel.

        The method handles:
        1. Tensor layout transformations for specific memory access patterns
        2. Validation of tensor shapes and data types
        3. Initialization of hardware-specific parameters and memory layouts
        4. Configuration of TMA (Tensor Memory Access) operations
        5. Grid and work scheduling computation
        6. Kernel launch with appropriate parameters
        """
        # setup static attributes before smem/grid/tma computation
        self.q_dtype = mQ.element_type
        self.k_dtype = mK.element_type
        self.v_dtype = mV.element_type
        self.o_dtype = mO.element_type
        mQ, mK, mV, mO = [assume_tensor_aligned(t) for t in (mQ, mK, mV, mO)]
        Q_layout_transpose = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
        mQ = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=Q_layout_transpose))
        # (s_k, d, h_k, b_k) or (total_k, d, h_k) if there's cu_seqlens_k or (page_size, d, h_k, num_pages) if there's page_table
        KV_layout_transpose = [1, 3, 2, 0] if const_expr(mCuSeqlensK is None) else [0, 2, 1]
        mK, mV = [
            cute.make_tensor(t.iterator, cute.select(t.layout, mode=KV_layout_transpose))
            for t in (mK, mV)
        ]
        if const_expr(self.is_split_kv):
            O_layout_transpose = [2, 4, 3, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 3, 2, 0]
            LSE_layout_transpose = [3, 2, 1, 0] if const_expr(mCuSeqlensQ is None) else [2, 1, 0]
            num_splits = mO.shape[0]
        else:
            O_layout_transpose = [1, 3, 2, 0] if const_expr(mCuSeqlensQ is None) else [0, 2, 1]
            LSE_layout_transpose = [2, 1, 0] if const_expr(mCuSeqlensQ is None) else [1, 0]
            num_splits = Int32(1)
        mO = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=O_layout_transpose))
        mLSE = (
            cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=LSE_layout_transpose))
            if const_expr(mLSE is not None)
            else None
        )
        # (s, d, h, b) -> (d, s, h, b)
        V_layout_transpose = [1, 0, 2, 3] if const_expr(mCuSeqlensK is None) else [1, 0, 2]
        mV = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=V_layout_transpose))
        if const_expr(self.pv_causal_bf16):
            assert mV_bf16 is not None and mCuSeqlensQ is None and mCuSeqlensK is None
            mV_bf16 = assume_tensor_aligned(mV_bf16)
            mV_bf16 = cute.make_tensor(mV_bf16.iterator, cute.select(mV_bf16.layout, mode=[3, 1, 2, 0]))
        else:
            mV_bf16 = None

        if const_expr(self.qk_blockscaled):
            self.mma_tiler_sf = (*self.mma_tiler_qk[:2], max(128, self.head_dim_padded))
            sf_atom = blockscaled_layout.BlockScaledBasicChunk(MXFP8_SF_VEC_SIZE).layout
            mSFQ = cute.make_tensor(mSFQ.iterator, cute.tile_to_shape(sf_atom, mQ.shape, (2, 1, 3, 4)))
            mSFK = cute.make_tensor(mSFK.iterator, cute.tile_to_shape(sf_atom, mK.shape, (2, 1, 3, 4)))
            # Without dedicated columns, QK_i's SFs reuse the other S slot below P.
            # With two Q stages, the softmax load fence + sf_overlap barrier protects reuse;
            # with one stage, that S slot is unused.
            self.tmem_sfq_offset = [
                self.tmem_sf_base if self.dedicated_sf else self.tmem_s_offset[1 - i]
                for i in range(self.q_stage)
            ]
            self.tmem_sfk_offset = [offset + 4 for offset in self.tmem_sfq_offset]
        if const_expr(self.pv_blockscaled):
            mSFV = cute.make_tensor(mSFV.iterator, cute.tile_to_shape(sf_atom, mV.shape, (2, 1, 3, 4)))
            # Without dedicated columns, E4M3 P leaves S[96:104] free until the next QK.
            # The first P-ready arrival already follows all S loads, so SF copies need not
            # wait for the last P split; same-warp issue order protects their MMA lifetime.
            self.tmem_sfp_offset = [
                self.tmem_sf_base + 8 if self.dedicated_sf else self.tmem_s_offset[i] + 96
                for i in range(self.q_stage)
            ]
            self.tmem_sfv_offset = [offset + 4 for offset in self.tmem_sfp_offset]

        # check type consistency
        if const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if const_expr(not self.qk_blockscaled and self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")

        cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        q_major_mode = cute.nvgpu.OperandMajorMode.K
        k_major_mode = cute.nvgpu.OperandMajorMode.K
        v_major_mode = cute.nvgpu.OperandMajorMode.MN
        self.o_layout = LayoutEnum.from_tensor(mO)
        # the intermediate tensor p is from tmem & mK-major
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = cute.nvgpu.OperandMajorMode.K
        if const_expr(not self.qk_blockscaled):
            tiled_mma_qk = sm100_utils_basic.make_trivial_tiled_mma(
                self.q_dtype,
                self.q_dtype,
                q_major_mode,
                k_major_mode,
                self.qk_acc_dtype,
                cta_group,
                self.mma_tiler_qk[:2],
            )
        else:
            # Do not require the new sm_107 enum/module on older DSL installs on B200.
            if const_expr(self.is_sm107):
                from cutlass.utils import rubin_helpers
                tiled_mma_qk = rubin_helpers.make_blockscaled_trivial_tiled_mma(
                    self.q_dtype, self.k_dtype, q_major_mode, k_major_mode,
                    cutlass.Float8E8M0FNU, MXFP8_SF_VEC_SIZE, cta_group,
                    (*self.mma_tiler_qk[:2], 64),
                )
            else:
                tiled_mma_qk = sm100_utils_basic.make_blockscaled_trivial_tiled_mma(
                    self.q_dtype, self.q_dtype, q_major_mode, k_major_mode,
                    cutlass.Float8E8M0FNU, MXFP8_SF_VEC_SIZE, cta_group,
                    self.mma_tiler_qk[:2],
                )
        if const_expr(self.pv_blockscaled):
            if const_expr(self.is_sm107):
                from cutlass.utils import rubin_helpers
                tiled_mma_pv = rubin_helpers.make_blockscaled_trivial_tiled_mma(
                    self.v_dtype, self.v_dtype, p_major_mode, v_major_mode,
                    cutlass.Float8E8M0FNU, 32, cta_group,
                    (*self.mma_tiler_pv[:2], 64), a_source=p_source,
                )
            else:
                tiled_mma_pv = sm100_utils_basic.make_blockscaled_trivial_tiled_mma(
                    self.v_dtype, self.v_dtype, p_major_mode, v_major_mode,
                    cutlass.Float8E8M0FNU, 32, cta_group,
                    self.mma_tiler_pv[:2], a_source=p_source,
                )
        else:
            tiled_mma_pv = sm100_utils_basic.make_trivial_tiled_mma(
                self.v_dtype,
                self.v_dtype,
                p_major_mode,
                v_major_mode,
                self.pv_acc_dtype,
                cta_group,
                self.mma_tiler_pv[:2],
                p_source,
            )

        # P @ ones for the tensor-core row sum: a non-scaled MMA with the same TMEM A operand as PV
        # and a K-major all-ones B tile (PV's P scale is the constant 2^0).
        ones_fp8, ones_bf16 = None, None
        if const_expr(self.pv_ones_sum):
            ones_tiler = (self.mma_tiler_pv[0], self.pv_ones_n, self.n_block_size)
            if const_expr(self.dedicated_sf):
                from cutlass.utils import rubin_helpers
                tiled_mma_ones = rubin_helpers.make_trivial_tiled_mma(
                    self.v_dtype, self.v_dtype, p_major_mode, k_major_mode, self.pv_acc_dtype,
                    cta_group, (*ones_tiler[:2], 64), a_source=p_source,
                )
            else:
                tiled_mma_ones = sm100_utils_basic.make_trivial_tiled_mma(
                    self.v_dtype, self.v_dtype, p_major_mode, k_major_mode, self.pv_acc_dtype,
                    cta_group, ones_tiler[:2], p_source,
                )
            ones_fp8 = OnesSpec(
                tiled_mma_ones,
                sm100_utils_basic.make_smem_layout_b(tiled_mma_ones, ones_tiler, self.v_dtype, 1),
            )
            if const_expr(self.pv_ones_acc_sum and self.pv_causal_bf16):
                tiled_mma_ones_bf16 = sm100_utils_basic.make_trivial_tiled_mma(
                    cutlass.BFloat16, cutlass.BFloat16, p_major_mode, k_major_mode, self.pv_acc_dtype,
                    cta_group, ones_tiler[:2], p_source,
                )
                ones_bf16 = OnesSpec(
                    tiled_mma_ones_bf16,
                    sm100_utils_basic.make_smem_layout_b(
                        tiled_mma_ones_bf16, ones_tiler, cutlass.BFloat16, 1
                    ),
                )

        tiled_mma_pv_bf16 = None
        if const_expr(self.pv_causal_bf16):
            tiled_mma_pv_bf16 = sm100_utils_basic.make_trivial_tiled_mma(
                cutlass.BFloat16, cutlass.BFloat16, p_major_mode, v_major_mode, self.pv_acc_dtype,
                cta_group, self.mma_tiler_pv[:2], p_source,
            )

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma_qk.thr_id.shape,)
        )

        # epi_tile is per-CTA (not full 2CTA) since each CTA writes its own O portion
        self.epi_tile = (self.m_block_size, self.epi_head_dim_v)

        sQ_layout = sm100_utils_basic.make_smem_layout_a(
            tiled_mma_qk, self.mma_tiler_qk, self.q_dtype, self.q_stage
        )
        sK_layout = sm100_utils_basic.make_smem_layout_b(
            tiled_mma_qk, self.mma_tiler_qk, self.k_dtype, self.kv_stage
        )
        tP_layout = sm100_utils_basic.make_smem_layout_a(
            tiled_mma_pv, self.mma_tiler_pv, self.v_dtype, self.s_stage
        )
        sV_layout = sm100_utils_basic.make_smem_layout_b(
            tiled_mma_pv, self.mma_tiler_pv, self.v_dtype, self.kv_stage
        )
        sO_layout = sm100_utils_basic.make_smem_layout_epi(
            self.o_dtype, self.o_layout, self.epi_tile, self.q_stage
        )
        sV_bf16_layout, tP_bf16_layout = None, None
        if const_expr(self.pv_causal_bf16):
            sV_bf16_layout = sm100_utils_basic.make_smem_layout_b(
                tiled_mma_pv_bf16, self.mma_tiler_pv, cutlass.BFloat16, self.kv_stage,
            )
            tP_bf16_layout = sm100_utils_basic.make_smem_layout_a(
                tiled_mma_pv_bf16, self.mma_tiler_pv, cutlass.BFloat16, self.s_stage,
            )
        if const_expr(self.qk_blockscaled):
            # K and V share one SMEM ring whose stages are counted in bytes: E4M3 K and its V
            # (possibly wider, possibly another head dim) get the same stage stride in bytes.
            kv_stage_bytes = max(
                sK_layout.outer.stride[-1] * self.k_dtype.width // 8,
                sV_layout.outer.stride[-1] * self.v_dtype.width // 8,
                # Causal PV's BF16 V for the diagonal blocks uses the same ring.
                sV_bf16_layout.outer.stride[-1] * 2 if const_expr(self.pv_causal_bf16) else 0,
            )
            sK_layout = with_stage_stride(sK_layout, kv_stage_bytes * 8 // self.k_dtype.width)
            sV_layout = with_stage_stride(sV_layout, kv_stage_bytes * 8 // self.v_dtype.width)
            if const_expr(self.pv_causal_bf16):
                sV_bf16_layout = with_stage_stride(sV_bf16_layout, kv_stage_bytes // 2)
        if const_expr(not self.same_hdim_kv_padded and not self.qk_blockscaled):
            # sK and sV are using the same physical smem so we need to adjust the stride so that they line up
            stride_sK = const_expr(
                max(sK_layout.outer.stride[-1], 0)
            )  # take max to turn tuple to Int32
            stride_sV = const_expr(max(sV_layout.outer.stride[-1], 0))
            stage_stride = const_expr(
                max(stride_sK, stride_sV)
                if not self.uneven_kv_smem
                else (stride_sK + stride_sV) // 2
            )
            sK_layout = cute.make_composed_layout(
                sK_layout.inner,
                0,
                cute.make_layout(
                    (*sK_layout.outer.shape[:-1], self.kv_stage),
                    stride=(*sK_layout.outer.stride[:-1], stage_stride),
                ),
            )
            sV_layout = cute.make_composed_layout(
                sV_layout.inner,
                0,
                cute.make_layout(
                    (*sV_layout.outer.shape[:-1], self.kv_stage),
                    stride=(*sV_layout.outer.stride[:-1], stage_stride),
                ),
            )

        if const_expr(self.pack_gqa):
            nheads_kv = mK.shape[2]
            mQ = pack_gqa_layout(mQ, self.qhead_per_kvhead, nheads_kv, head_idx=2)
            mO = pack_gqa_layout(mO, self.qhead_per_kvhead, nheads_kv, head_idx=2)
            if const_expr(mLSE is not None):
                mLSE = pack_gqa_layout(mLSE, self.qhead_per_kvhead, nheads_kv, head_idx=1)

        self.tma_copy_bytes = {
            name: cute.size_in_bytes(mX.element_type, cute.select(layout, mode=[0, 1, 2]))
            for name, mX, layout in [
                ("Q", mQ, sQ_layout),
                ("K", mK, sK_layout),
                ("V", mV, sV_layout),
                *([("V_bf16", mV_bf16, sV_bf16_layout)] if const_expr(self.pv_causal_bf16) else []),
            ]
        }
        for name in self.tma_copy_bytes:
            self.tma_copy_bytes[name] *= self.cta_group_size

        # TMA load for Q
        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_store_op = cpasync.CopyBulkTensorTileS2GOp()

        if const_expr(self.use_tma_Q):
            tma_atom_Q, mQ = cute.nvgpu.make_tiled_tma_atom_A(
                tma_load_op,
                mQ,
                cute.select(sQ_layout, mode=[0, 1, 2]),
                self.mma_tiler_qk,
                tiled_mma_qk,
                cta_layout_vmnk.shape,
            )
            gmem_tiled_copy_Q = None
        else:
            tma_atom_Q = None
            async_copy_elems = 128 // self.q_dtype.width
            num_load_threads = cute.arch.WARP_SIZE * len(self.load_warp_ids)
            threads_per_row = math.gcd(self.head_dim_padded // async_copy_elems, num_load_threads)
            gmem_tiled_copy_Q = copy_utils.tiled_copy_2d(
                self.q_dtype, threads_per_row, num_load_threads, async_copy_elems, is_async=True
            )

        tma_atom_K = None
        tma_atom_V = None
        # Bound V loads by the logical sequence length: the load warp rewrites its CTA's copy
        # of the V TMA descriptor per work tile (tensormap.replace) so rows at or past the
        # sequence end are out of bounds for TMA and arrive zero-filled. Masking P alone cannot
        # prevent unused NaN cache entries from entering the PV MMA (0 * NaN). A descriptor
        # trick with a per-launch extent is not an option: TMA prefetches past the tensor
        # footprint it was given (#3068).
        self.ragged_tma_V = (
            self.use_tma_KV
            and mPageTable is None
            and (mCuSeqlensK is not None or mSeqUsedK is not None)
            and not (isinstance(mV.stride[1], int) and mV.stride[1] == 0)
        )
        if const_expr(self.ragged_tma_V):
            assert tensormap_workspace is not None, "ragged V TMA loads need a tensormap workspace"
        mV_gmem = mV if const_expr(self.ragged_tma_V) else None
        if const_expr(self.use_tma_KV):
            # TMA load for K
            tma_atom_K, mK = cute.nvgpu.make_tiled_tma_atom_B(
                tma_load_op,
                mK,
                cute.select(sK_layout, mode=[0, 1, 2]),
                self.mma_tiler_qk,
                tiled_mma_qk,
                cta_layout_vmnk.shape,
            )
            # TMA load for V
            tma_atom_V, mV = cute.nvgpu.make_tiled_tma_atom_B(
                tma_load_op,
                mV,
                cute.select(sV_layout, mode=[0, 1, 2]),
                self.mma_tiler_pv,
                tiled_mma_pv,
                cta_layout_vmnk.shape,
            )

        tma_atom_V_bf16 = None
        if const_expr(self.pv_causal_bf16):
            tma_atom_V_bf16, mV_bf16 = cute.nvgpu.make_tiled_tma_atom_B(
                tma_load_op, mV_bf16, cute.select(sV_bf16_layout, mode=[0, 1, 2]),
                self.mma_tiler_pv, tiled_mma_pv_bf16, cta_layout_vmnk.shape,
            )

        sSFQ_layout, sSFK_layout, tma_atom_SFQ, tma_atom_SFK = None, None, None, None
        if const_expr(self.qk_blockscaled):
            sSFQ_layout = blockscaled_layout.make_smem_layout_sfa(
                tiled_mma_qk, self.mma_tiler_sf, MXFP8_SF_VEC_SIZE, self.q_stage,
            )
            sSFK_layout = blockscaled_layout.make_smem_layout_sfb(
                tiled_mma_qk, self.mma_tiler_sf, MXFP8_SF_VEC_SIZE, self.kv_stage,
            )
            tma_atom_SFQ, mSFQ = cute.nvgpu.make_tiled_tma_atom_A(
                tma_load_op, mSFQ, cute.select(sSFQ_layout, mode=[0, 1, 2]),
                self.mma_tiler_sf, tiled_mma_qk, cta_layout_vmnk.shape,
                internal_type=cutlass.Int16,
            )
            tma_atom_SFK, mSFK = cute.nvgpu.make_tiled_tma_atom_B(
                tma_load_op, mSFK, cute.select(sSFK_layout, mode=[0, 1, 2]),
                self.mma_tiler_sf, tiled_mma_qk, cta_layout_vmnk.shape,
                internal_type=cutlass.Int16,
            )
            self.tma_copy_bytes["Q"] += cute.size_in_bytes(
                cutlass.Float8E8M0FNU, cute.select(sSFQ_layout, mode=[0, 1, 2]),
            )
            self.tma_copy_bytes["K"] += cute.size_in_bytes(
                cutlass.Float8E8M0FNU, cute.select(sSFK_layout, mode=[0, 1, 2]),
            )

        sSFP_layout, sSFV_layout, tma_atom_SFV = None, None, None
        if const_expr(self.pv_blockscaled):
            self.mma_tiler_sfv = (self.mma_tiler_pv[0], 128, self.n_block_size)
            sSFP_layout = blockscaled_layout.make_smem_layout_sfa(
                tiled_mma_pv, self.mma_tiler_sfv, 32, 1,
            )
            # SFV transfers a complete 128-channel chunk even when PV has N=64.
            # QK's N=128 thread map describes that physical box (same scale K).
            sSFV_layout = blockscaled_layout.make_smem_layout_sfb(
                tiled_mma_qk, self.mma_tiler_sfv, 32, self.kv_stage,
            )
            tma_atom_SFV, mSFV = cute.nvgpu.make_tiled_tma_atom_B(
                tma_load_op, mSFV, cute.select(sSFV_layout, mode=[0, 1, 2]),
                self.mma_tiler_sfv, tiled_mma_qk, cta_layout_vmnk.shape,
                internal_type=cutlass.Int16,
            )
            self.tma_copy_bytes["V"] += cute.size_in_bytes(
                cutlass.Float8E8M0FNU, cute.select(sSFV_layout, mode=[0, 1, 2]),
            )

        self.num_epilogue_threads = cute.arch.WARP_SIZE * len(self.epilogue_warp_ids)
        # Empty sink-only splits store directly from the correction warpgroup, not via TMA.
        mO_gmem = mO if const_expr(
            self.use_tma_O and self.is_split_kv and blocksparse_tensors is None and learnable_sink is not None
        ) else None
        if const_expr(self.use_tma_O):
            tma_atom_O, mO = cpasync.make_tiled_tma_atom(
                tma_store_op, mO, cute.select(sO_layout, mode=[0, 1]), self.epi_tile
            )
            gmem_tiled_copy_O = None
        else:
            tma_atom_O = None
            universal_copy_bits = 128
            async_copy_elems = universal_copy_bits // self.o_dtype.width
            atom_universal_copy = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.o_dtype,
                num_bits_per_copy=universal_copy_bits,
            )
            tO_shape_dim_1 = sO_layout.outer.shape[1][0] // async_copy_elems
            tO_layout = cute.make_ordered_layout(
                (self.num_epilogue_threads // tO_shape_dim_1, tO_shape_dim_1),
                order=(1, 0),
            )
            # So that we don't have to check if we overshoot kBlockM when we store O
            assert self.m_block_size % tO_layout.shape[0] == 0
            vO_layout = cute.make_layout((1, async_copy_elems))
            gmem_tiled_copy_O = cute.make_tiled_copy_tv(atom_universal_copy, tO_layout, vO_layout)

        if const_expr(max_seqlen_q is None):
            eff_seqlen_q = cute.size(mQ.shape[0])
        else:
            eff_seqlen_q = max_seqlen_q if const_expr(not self.pack_gqa) else max_seqlen_q * self.qhead_per_kvhead
        TileScheduler = self.TileScheduler
        # Every scheduling policy counts logical work tiles and gives both CTAs of a cluster
        # the same one (use_cluster_idx); see work_q_block.
        num_work_m = cute.ceil_div(eff_seqlen_q, self.cta_tiler[0] * self.cta_group_size)
        tile_sched_args = TileSchedulerArguments(
            num_work_m,
            cute.size(mQ.shape[2]),
            cute.size(mQ.shape[3])
            if const_expr(mCuSeqlensQ is None)
            else cute.size(mCuSeqlensQ.shape[0] - 1),
            num_splits,
            cute.size(mK.shape[0])
            if const_expr(mPageTable is None)
            else mK.shape[0] * mPageTable.shape[1],
            mQ.shape[1],
            mV.shape[0],  # Note that this is different from Sm90 since we transpose mV in Sm100
            total_q=cute.size(mQ.shape[0])
            if const_expr(mCuSeqlensQ is not None)
            else cute.size(mQ.shape[0]) * cute.size(mQ.shape[3]),
            tile_shape_mn=self.cta_tiler[:2],
            mCuSeqlensQ=mCuSeqlensQ,
            mSeqUsedQ=mSeqUsedQ,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
            element_size=self.k_dtype.width // 8,
            is_persistent=self.is_persistent,
            lpt=self.is_causal or self.is_local,
            is_split_kv=self.is_split_kv,
            cluster_shape_mn=self.cluster_shape_mn,
            use_cluster_idx=self.cta_group_size > 1,
            lpt_global=self.lpt_global,
            num_splits_dynamic_ptr=num_splits_dynamic_ptr,
            virtual_batch_idx_ptr=virtual_batch_idx_ptr,
            num_nheads_in_l2_ptr=num_nheads_in_l2_ptr,
            cu_total_m_blocks_ptr=mCuTotalMBlocks,
            cu_total_splits_m_blocks_ptr=mCuTotalSplitsMBlocks,
            blocks_to_batch_idx_ptr=mBlocksToBatchIdx,
            tile_count_semaphore=tile_count_semaphore.iterator if tile_count_semaphore is not None else None,
        )
        tile_sched_params = TileScheduler.to_underlying_arguments(
            tile_sched_args, scheduling_mode=self.scheduling_mode
        )
        self.tile_scheduler_cls = TileScheduler
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)

        sO_size = cute.cosize(sO_layout) if const_expr(not self.overlap_sO_sQ) else 0
        sQ_size = (
            cute.cosize(sQ_layout) if const_expr(not self.overlap_sO_sQ) else
            cutlass.max(cute.cosize(sQ_layout), cute.cosize(sO_layout) * self.o_dtype.width // self.q_dtype.width)
        )
        # K and V alias the same physical buffer and may have different extents.
        sKV_size = cutlass.max(cute.cosize(sK_layout), cute.cosize(sV_layout))
        if const_expr(self.qk_blockscaled):
            sKV_size = self.kv_stage * kv_stage_bytes * 8 // self.k_dtype.width
        sSFQ_size = cute.cosize(sSFQ_layout) if const_expr(self.qk_blockscaled) else 0
        sSFK_size = cute.cosize(sSFK_layout) if const_expr(self.qk_blockscaled) else 0

        sched_response_size = self.sched_stages * 4 if self.dynamic_persistent else 0
        sched_mbar_size = self.sched_stages * 2 if self.dynamic_persistent else 0
        load_epi_mbar_size = 2 if const_expr(self.overlap_sO_sQ) else 0
        sf_overlap_mbar_size = 4 if const_expr(self.sf_overlap) else 0
        sfp_size = 512 if const_expr(self.pv_blockscaled) else 0
        ones_size = cute.cosize(ones_fp8.smem_layout) if const_expr(ones_fp8 is not None) else 0
        onesb_size = cute.cosize(ones_bf16.smem_layout) if const_expr(ones_bf16 is not None) else 0
        ones_align = SM100_PV_ONES_ALIGN_BYTES if const_expr(self.pv_ones_sum) else 128
        # Track the FP32 sum for LSE or the FP32 normalizer.
        self.track_unquantized_sum = self.pv_blockscaled and (mLSE is not None or self.pv_fp32_normalizer)
        self.num_stats = sm100_num_softmax_stats(
            native_pv=self.pv_blockscaled, has_lse=mLSE is not None,
            fp32_normalizer=self.pv_fp32_normalizer, dedicated_sf=self.dedicated_sf,
        )

        @cute.struct
        class SharedStorage:
            # m_barriers for pipelines
            mbar_load_Q: cute.struct.MemRange[Int64, self.q_stage * 2]
            mbar_load_KV: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mbar_S_full_P_full_O_rescaled: cute.struct.MemRange[Int64, self.s_p_o_stage * 2]
            mbar_P_full_lastsplit: cute.struct.MemRange[Int64, self.s_p_o_stage * 2]
            mbar_O_full: cute.struct.MemRange[Int64, self.s_p_o_stage * 2]
            mbar_softmax_stats: cute.struct.MemRange[Int64, self.s_p_o_stage * 2]
            # mbar_softmax_stats: cute.struct.MemRange[Int64, self.q_stage * 4 * 2]
            mbar_O_epi: cute.struct.MemRange[Int64, self.q_stage * 2]
            mbar_load_epi: cute.struct.MemRange[Int64, load_epi_mbar_size]
            mbar_s0_s1_sequence: cute.struct.MemRange[Int64, 2 * 2]
            mbar_s0_s1_empty_for_sf: cute.struct.MemRange[Int64, sf_overlap_mbar_size]
            # Tmem dealloc cluster barrier
            tmem_dealloc_mbar: Int64
            # Tmem holding buffer
            tmem_holding_buf: Int32
            # Smem tensors
            # store row max and row sum
            sScale: cute.struct.MemRange[Float32, self.s_p_o_stage * self.m_block_size * self.num_stats]
            # Scheduler buffers placed here to utilize padding before sO's 1024-byte
            # alignment. This avoids adding bytes at the end when we're at the smem limit.
            # PipelineClcFetchAsync / PipelineAsync both expect
            # 2 * sched_stages mbarriers (full + empty). Response is 4 Int32 per stage
            # (CLC HW response, or work_info written by dynamic persistent producer).
            sched_mbar_ptr: cute.struct.MemRange[Int64, sched_mbar_size]
            sched_response: cute.struct.MemRange[Int32, sched_response_size]
            # Large TMA buffers with 1024-byte alignment
            sO: cute.struct.Align[
                cute.struct.MemRange[self.o_dtype, sO_size], self.buffer_align_bytes
            ]
            sQ: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, sQ_size], self.buffer_align_bytes
            ]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, sKV_size],
                self.buffer_align_bytes,
            ]

            sSFQ: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sSFQ_size], 128]
            sSFK: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sSFK_size], 128]
            sSFP: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E8M0FNU, sfp_size], 128]
            sOnes: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, ones_size], ones_align]
            sOnesB: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, onesb_size], ones_align]

        self.shared_storage = SharedStorage
        smem_capacity = sm100_smem_capacity(self.arch.major * 10 + self.arch.minor)
        assert SharedStorage.size_in_bytes() <= smem_capacity, (
            f"SMEM {SharedStorage.size_in_bytes()} > {smem_capacity}: "
            f"overlap_sO_sQ={self.overlap_sO_sQ}, kv_stage={self.kv_stage}"
        )

        softmax_scale_log2, softmax_scale = utils.compute_softmax_scale_log2(softmax_scale, self.score_mod)
        window_size_left = Int32(window_size_left) if window_size_left is not None else None
        window_size_right = Int32(window_size_right) if window_size_right is not None else None
        fastdiv_mods = None
        if const_expr(self.mask_mod is not None):
            fastdiv_mods = utils.compute_fastdiv_mods(mQ, mK, self.qhead_per_kvhead, self.pack_gqa, aux_data.tensors, mPageTable)

        head_divmod = None
        if cutlass.const_expr(self.pack_gqa):
            head_divmod = FastDivmodDivisorV2(self.qhead_per_kvhead)

        self.use_block_sparsity = cutlass.const_expr(blocksparse_tensors is not None)
        if cutlass.const_expr(self.use_block_sparsity and self.use_s_ping_pong):
            raise NotImplementedError("Block sparsity + S ping-pong not supported on SM100")
        if cutlass.const_expr(self.use_block_sparsity and mPageTable is not None):
            raise NotImplementedError("Block sparsity + paged KV not supported on SM100")
        if cutlass.const_expr(self.use_block_sparsity and self.is_varlen_q):
            assert const_expr(blocksparse_tensors.cu_total_m_blocks is not None), (
                "blocksparse_tensors.cu_total_m_blocks must be provided for varlen blocksparsity"
            )
        # Launch the kernel synchronously
        self.kernel(
            mQ,
            mK,
            mV,
            mV_gmem,
            tensormap_workspace if const_expr(self.ragged_tma_V) else None,
            mO,
            mLSE,
            mCuSeqlensQ,
            mCuSeqlensK,
            mSeqUsedQ,
            mSeqUsedK,
            mPageTable,
            tma_atom_Q,
            tma_atom_K,
            tma_atom_V,
            tma_atom_O,
            softmax_scale_log2,
            softmax_scale,
            window_size_left,
            window_size_right,
            learnable_sink,
            descale_tensors,
            blocksparse_tensors,
            sQ_layout,
            sK_layout,
            tP_layout,
            sV_layout,
            sO_layout,
            gmem_tiled_copy_Q,
            gmem_tiled_copy_O,
            tiled_mma_qk,
            tiled_mma_pv,
            tile_sched_params,
            num_splits,
            num_splits_dynamic_ptr,
            tile_count_semaphore,
            virtual_batch_idx_ptr,
            num_nheads_in_l2_ptr,
            aux_data,
            fastdiv_mods,
            head_divmod,
            mSFQ, mSFK, tma_atom_SFQ, tma_atom_SFK, sSFQ_layout, sSFK_layout,
            mSFV, tma_atom_SFV, sSFP_layout, sSFV_layout,
            mV_bf16, tma_atom_V_bf16, sV_bf16_layout, tP_bf16_layout, tiled_mma_pv_bf16,
            ones_fp8, ones_bf16,
            mO_gmem=mO_gmem,
        ).launch(
            grid=grid_dim,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk if cute.size(self.cluster_shape_mnk) > 1 else None,
            stream=stream,
            min_blocks_per_mp=1,
        )

    def _generate_attention_mask_cls(self, window_size_left, window_size_right):
        return partial(
            AttentionMask,
            self.m_block_size,
            self.n_block_size,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            qhead_per_kvhead_packgqa=(
                self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1
            ),
        )

    #  GPU device kernel
    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,  # (s_q, d, h, b) or (total_q, d, h) if there is cu_seqlens_q
        mK: cute.Tensor,  # (s_k, d, h_k, b_k) or (total_k, d, h_k) if there is cu_seqlens_k or (page_size, d, h_k, num_pages) if there is page_table
        mV: cute.Tensor,  # (d, s_k, h_k, b_k) or (d, total_k, h_k) if there is cu_seqlens_k or (d, page_size, h_k, num_pages) if there is page_table
        mV_gmem: Optional[cute.Tensor],  # the gmem V tensor behind tma_atom_V (ragged V only)
        tensormap_workspace: Optional[cute.Tensor],  # (num_ctas, 16) Int64 (ragged V only)
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mSeqUsedQ: Optional[cute.Tensor],
        mSeqUsedK: Optional[cute.Tensor],
        mPageTable: Optional[cute.Tensor],
        tma_atom_Q: Optional[cute.CopyAtom],
        tma_atom_K: Optional[cute.CopyAtom],
        tma_atom_V: Optional[cute.CopyAtom],
        tma_atom_O: Optional[cute.CopyAtom],
        softmax_scale_log2: Float32,
        softmax_scale: Float32 | None,
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        learnable_sink: Optional[cute.Tensor],
        descale_tensors: Optional[DescaleTensors],
        blocksparse_tensors: Optional[BlockSparseTensors],
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        tP_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sO_layout: cute.ComposedLayout,
        gmem_tiled_copy_Q: Optional[cute.TiledCopy],
        gmem_tiled_copy_O: Optional[cute.TiledCopy],
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tile_sched_params: ParamsBase,
        num_splits: Int32,
        num_splits_dynamic_ptr: Optional[cute.Tensor] = None,
        tile_count_semaphore: Optional[cute.Tensor] = None,
        virtual_batch_idx_ptr: Optional[cute.Tensor] = None,
        num_nheads_in_l2_ptr: Optional[cute.Tensor] = None,
        aux_data: AuxData = AuxData(),
        fastdiv_mods=(None, None),
        head_divmod=None,
        mSFQ: cute.Tensor | None = None,
        mSFK: cute.Tensor | None = None,
        tma_atom_SFQ: cute.CopyAtom | None = None,
        tma_atom_SFK: cute.CopyAtom | None = None,
        sSFQ_layout: cute.Layout | None = None,
        sSFK_layout: cute.Layout | None = None,
        mSFV: cute.Tensor | None = None,
        tma_atom_SFV: cute.CopyAtom | None = None,
        sSFP_layout: cute.Layout | None = None,
        sSFV_layout: cute.Layout | None = None,
        mV_bf16: cute.Tensor | None = None,
        tma_atom_V_bf16: cute.CopyAtom | None = None,
        sV_bf16_layout: cute.ComposedLayout | None = None,
        tP_bf16_layout: cute.ComposedLayout | None = None,
        tiled_mma_pv_bf16: cute.TiledMma | None = None,
        ones_fp8: OnesSpec | None = None,
        ones_bf16: OnesSpec | None = None,
        mO_gmem: Optional[cute.Tensor] = None,
    ):
        """The device kernel implementation of the Fused Multi-Head Attention.

        This kernel coordinates multiple specialized warps to perform different phases of the FMHA computation:
        1. Load warp: Loads Q, K, V data from global memory to shared memory using TMA
        2. MMA warp: Performs matrix multiplications (Q*K^T and P*V)
        3. Softmax warps: Compute softmax normalization on attention scores
        4. Correction warps: Apply adjustments to intermediate results
        5. Epilogue warp: Handles final output transformation and storage

        The kernel implements a complex pipeline with overlapping computation and memory operations,
        using tensor memory access (TMA) for efficient data loading, warp specialization for different
        computation phases, and optional attention masking.
        """

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        # Prefetch tma descriptor
        if warp_idx == 0:
            for tma_atom in (tma_atom_Q, tma_atom_K, tma_atom_V, tma_atom_O, tma_atom_SFQ, tma_atom_SFK, tma_atom_V_bf16):
                if const_expr(tma_atom is not None):
                    cpasync.prefetch_descriptor(tma_atom)

        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma_qk.thr_id.shape,)
        )
        # Setup cta/thread coordinates
        bidx, _, _ = cute.arch.block_idx()
        if const_expr(cute.size(tiled_mma_qk.thr_id.shape) == 1):
            mma_tile_coord_v = 0
        else:
            mma_tile_coord_v = bidx % cute.size(tiled_mma_qk.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0

        # Alloc
        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # TMEM handoffs span warp-role branches, so all waits and arrivals must be unaligned.
        tmem_alloc_barrier = pipeline_custom.NamedBarrier(
            barrier_id=int(NamedBarrierFwdSm100.TmemPtr),
            num_threads=cute.arch.WARP_SIZE * len(
                (self.mma_warp_id,
                 *self.softmax0_warp_ids,
                 *self.softmax1_warp_ids,
                 *self.correction_warp_ids)
            ),
        )
        # Tensor memory dealloc barrier init
        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=self.use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            arch=self.tmem_arch,
        )

        ThreadCooperativeGroup = partial(pipeline.CooperativeGroup, pipeline.Agent.Thread)
        mma_warp = ThreadCooperativeGroup(len([self.mma_warp_id]))
        tma_warp = ThreadCooperativeGroup(1)
        load_warps = ThreadCooperativeGroup(len(self.load_warp_ids))
        load_threads = ThreadCooperativeGroup(len(self.load_warp_ids) * cute.arch.WARP_SIZE)
        softmax_warps = ThreadCooperativeGroup(len(self.softmax0_warp_ids))
        softmax_threads = ThreadCooperativeGroup(cute.arch.WARP_SIZE * len(self.softmax0_warp_ids))
        # softmax_threads = ThreadCooperativeGroup(cute.arch.WARP_SIZE)
        correction_threads = ThreadCooperativeGroup(
            cute.arch.WARP_SIZE * len(self.correction_warp_ids)
        )
        # correction_threads = ThreadCooperativeGroup(cute.arch.WARP_SIZE)
        softmax_correction_threads = ThreadCooperativeGroup(
            cute.arch.WARP_SIZE * len(self.softmax0_warp_ids + self.correction_warp_ids)
        )
        epilogue_warps = ThreadCooperativeGroup(len(self.epilogue_warp_ids))
        epilogue_threads = ThreadCooperativeGroup(cute.arch.WARP_SIZE * len(self.epilogue_warp_ids))
        # For UMMA-bridging pipelines: the non-MMA side spans both CTAs in the cluster,
        # so the thread count must include warps from both CTAs.
        softmax_warps_cluster = ThreadCooperativeGroup(
            len(self.softmax0_warp_ids) * self.cta_group_size
        )
        correction_threads_cluster = ThreadCooperativeGroup(
            cute.arch.WARP_SIZE * len(self.correction_warp_ids) * self.cta_group_size
        )
        softmax_correction_threads_cluster = ThreadCooperativeGroup(
            cute.arch.WARP_SIZE * len(self.softmax0_warp_ids + self.correction_warp_ids) * self.cta_group_size
        )
        if const_expr(self.use_tma_Q):
            pipeline_q = pipeline_custom.PipelineTmaUmma.create(
                barrier_storage=storage.mbar_load_Q.data_ptr(),
                num_stages=self.q_stage,
                producer_group=tma_warp,
                consumer_group=mma_warp,
                tx_count=self.tma_copy_bytes["Q"],
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
        else:
            pipeline_q = pipeline_custom.PipelineAsyncUmma.create(
                barrier_storage=storage.mbar_load_Q.data_ptr(),
                num_stages=self.q_stage,
                producer_group=load_threads,
                consumer_group=mma_warp,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
        if const_expr(self.use_tma_KV):
            pipeline_kv = pipeline_custom.PipelineTmaUmma.create(
                barrier_storage=storage.mbar_load_KV.data_ptr(),
                num_stages=self.kv_stage,
                producer_group=tma_warp,
                consumer_group=mma_warp,
                tx_count=self.tma_copy_bytes["K"],
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
        else:
            pipeline_kv = pipeline.PipelineAsyncUmma.create(
                barrier_storage=storage.mbar_load_KV.data_ptr(),
                num_stages=self.kv_stage,
                producer_group=load_threads,
                consumer_group=mma_warp,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
        # This pipeline is not the typical producer-consumer pipeline. The "producer" mma warp
        # uses it to signal that S is ready, and the softmax threads wait for S to be ready.
        # When softmax threads write P to tmem and the correction threads have rescaled O, they
        # signal as "consumer". The mma warp then waits for that signal to do the P @ V gemm.
        pipeline_s_p_o = pipeline_custom.PipelineUmmaAsync.create(
            barrier_storage=storage.mbar_S_full_P_full_O_rescaled.data_ptr(),
            num_stages=self.s_p_o_stage,
            producer_group=mma_warp,
            consumer_group=softmax_correction_threads_cluster,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        pipeline_p_lastsplit = pipeline_custom.PipelineAsyncUmma.create(
            barrier_storage=storage.mbar_P_full_lastsplit.data_ptr(),
            num_stages=self.s_p_o_stage,
            producer_group=softmax_warps_cluster,
            consumer_group=mma_warp,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        # MMA warp uses this to signal to the correction warps that O is ready.
        # Ping-pong commits it after every PV (slot pv_count & 1); otherwise once per tile per stage.
        pipeline_o_acc = pipeline_custom.PipelineUmmaAsync.create(
            barrier_storage=storage.mbar_O_full.data_ptr(),
            num_stages=self.s_p_o_stage,
            producer_group=mma_warp,
            consumer_group=correction_threads_cluster,
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        pipeline_sf_overlap = None
        if const_expr(self.sf_overlap):
            # Empty-only handoff: SF for QK stage i reuse S[1-i] after softmax's TMEM-load fence.
            # The full barriers are unused; each empty barrier expects one softmax WG's threads.
            pipeline_sf_overlap = pipeline_custom.PipelineUmmaAsync.create(
                barrier_storage=storage.mbar_s0_s1_empty_for_sf.data_ptr(),
                num_stages=self.q_stage,
                producer_group=mma_warp,
                consumer_group=softmax_threads,
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
        pipeline_s0_s1_sequence = None
        if const_expr(self.s0_s1_barrier and self.q_stage > 1):
            # This is not a typical producer-consumer pipeline. We will directly use
            # pipeline_s0_s1_sequence.sync_object_full and will not use
            # pipeline_s0_s1_sequence.sync_object_empty.
            pipeline_s0_s1_sequence = pipeline_custom.PipelineAsync.create(
                barrier_storage=storage.mbar_s0_s1_sequence.data_ptr(),
                num_stages=2,
                producer_group=softmax_threads,
                consumer_group=softmax_threads,
                defer_sync=True,
            )
        pipeline_sm_stats = pipeline_custom.PipelineAsync.create(
            barrier_storage=storage.mbar_softmax_stats.data_ptr(),
            num_stages=self.s_p_o_stage,
            producer_group=softmax_threads,
            consumer_group=correction_threads,
            defer_sync=True,
        )
        # Should put the NamedBarrier inside the pipeline class so we'll just have pipeline_sm_stats
        sm_stats_barrier = pipeline_custom.NamedBarrier(
            barrier_id=int(NamedBarrierFwdSm100.SoftmaxStatsW0), num_threads=cute.arch.WARP_SIZE * 2
        )
        pipeline_o_epi = None
        if const_expr(not self.use_correction_warps_for_epi):
            pipeline_o_epi = pipeline_custom.PipelineAsync.create(
                barrier_storage=storage.mbar_O_epi.data_ptr(),
                num_stages=self.q_stage,
                producer_group=correction_threads,
                consumer_group=epilogue_threads,
                defer_sync=True,
            )

        pipeline_load_epi = None
        if const_expr(self.overlap_sO_sQ and self.is_persistent):
            # when overlapping sO and sQ with a persistent kernel, we need this
            # additional pipeline to ensure sO from the previous work tile is
            # free for use by sQ in the current one.
            epi_warps_for_release = (
                ThreadCooperativeGroup(len(self.correction_warp_ids))
                if self.use_correction_warps_for_epi
                else epilogue_warps
            )
            pipeline_load_epi = pipeline_custom.PipelineAsync.create(
                barrier_storage=storage.mbar_load_epi.data_ptr(),
                num_stages=1,
                producer_group=epi_warps_for_release,
                consumer_group=load_warps,
                defer_sync=True,
            )


        # Cluster arrive after barrier init
        pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

        #  Generate smem tensor Q/K/V/O
        # (MMA, MMA_Q, MMA_D, PIPE)
        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        # (MMA, MMA_K, MMA_D, PIPE)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        # (MMA, MMA_K, MMA_D, PIPE)
        # Strip swizzle info to reuse smem
        sV = cute.make_tensor(cute.recast_ptr(sK.iterator, sV_layout.inner, self.v_dtype), sV_layout.outer)
        sV_bf16 = None
        if const_expr(self.pv_causal_bf16):
            sV_bf16 = cute.make_tensor(
                cute.recast_ptr(sK.iterator, sV_bf16_layout.inner, cutlass.BFloat16),
                sV_bf16_layout.outer,
            )
        sSFQ, sSFK = None, None
        if const_expr(self.qk_blockscaled):
            sSFQ = storage.sSFQ.get_tensor(sSFQ_layout)
            sSFK = storage.sSFK.get_tensor(sSFK_layout)
        if const_expr(not self.overlap_sO_sQ):
            sO = storage.sO.get_tensor(sO_layout.outer, swizzle=sO_layout.inner)
        else:
            sO = cute.make_tensor(cute.recast_ptr(sQ.iterator, sO_layout.inner, self.o_dtype), sO_layout.outer)

        sSFP, sSFV = None, None
        if const_expr(self.pv_blockscaled):
            sSFP = storage.sSFP.get_tensor(sSFP_layout)
            sSFV = storage.sSFK.get_tensor(sSFV_layout)
            # Each CTA thread writes one unit E8M0 scale (0x7F); fence before pipeline_init_wait.
            sfp_bytes = cute.make_tensor(cute.recast_ptr(sSFP.iterator, dtype=cutlass.Uint8), cute.make_layout(512))
            sfp_bytes[cute.arch.thread_idx()[0]] = cutlass.Uint8(0x7F)
            if const_expr(self.pv_ones_sum):
                # Every element is 1.0 (E4M3 0x38, BF16 0x3F80), so the swizzle does not matter.
                self.fill_smem_words(storage.sOnes.data_ptr(), cute.cosize(ones_fp8.smem_layout) // 4, 0x38383838)
                if const_expr(ones_bf16 is not None):
                    self.fill_smem_words(
                        storage.sOnesB.data_ptr(), cute.cosize(ones_bf16.smem_layout) // 2, 0x3F803F80
                    )
            cute.arch.fence_view_async_shared()
        sScale = storage.sScale.get_tensor(cute.make_layout(self.s_p_o_stage * self.m_block_size * self.num_stats))

        thr_mma_qk = tiled_mma_qk.get_slice(mma_tile_coord_v)
        thr_mma_pv = tiled_mma_pv.get_slice(mma_tile_coord_v)

        qk_acc_shape = thr_mma_qk.partition_shape_C(self.mma_tiler_qk[:2])
        # This is a fake tensor, by right we need to retrieve tmem_ptr. But we know that we always
        # request 512 columns of tmem, so we know that it starts at 0.
        tStS = thr_mma_qk.make_fragment_C(cute.append(qk_acc_shape, self.s_stage))
        pv_acc_shape = thr_mma_pv.partition_shape_C(self.mma_tiler_pv[:2])
        tOtO = thr_mma_pv.make_fragment_C(cute.append(pv_acc_shape, self.q_stage))
        tOtO = cute.make_tensor(tOtO.iterator + self.tmem_o_offset[0], tOtO.layout)
        tOrP = self.staged_p_fragment_A(thr_mma_pv, tStS, tP_layout, self.v_dtype)

        thr_mma_pv_bf16, tOrP_bf16 = None, None
        if const_expr(self.pv_causal_bf16):
            thr_mma_pv_bf16 = tiled_mma_pv_bf16.get_slice(mma_tile_coord_v)
            tOrP_bf16 = self.staged_p_fragment_A(thr_mma_pv_bf16, tStS, tP_bf16_layout, cutlass.BFloat16)

        pv_ones = None
        if const_expr(self.pv_ones_sum):

            def ones_mma(spec: OnesSpec, smem, p_layout: cute.ComposedLayout, p_dtype) -> OnesMma:
                sB = smem.get_tensor(spec.smem_layout.outer, swizzle=spec.smem_layout.inner)
                return OnesMma(
                    spec.tiled_mma,
                    self.staged_p_fragment_A(
                        spec.tiled_mma.get_slice(mma_tile_coord_v), tStS, p_layout, p_dtype
                    ),
                    spec.tiled_mma.make_fragment_B(sB)[None, None, None, 0],
                )

            thr_mma_ones = ones_fp8.tiled_mma.get_slice(mma_tile_coord_v)
            ones_acc = thr_mma_ones.make_fragment_C(
                thr_mma_ones.partition_shape_C((self.mma_tiler_pv[0], self.pv_ones_n))
            )
            num_ones_stages, ones_stage_stride = self.tmem_ones_stages
            pv_ones = PvOnes(
                ones_mma(ones_fp8, storage.sOnes, tP_layout, self.v_dtype),
                ones_mma(ones_bf16, storage.sOnesB, tP_bf16_layout, cutlass.BFloat16)
                if const_expr(ones_bf16 is not None) else None,
                cute.make_tensor(
                    ones_acc.iterator + self.tmem_ones_offset,
                    cute.append(ones_acc.layout, cute.make_layout(num_ones_stages, stride=ones_stage_stride)),
                ),
            )

        block_info = BlockInfo(
            # A 2CTA pair shares one cluster-wide K/V range.
            self.cta_tiler[0] * self.cta_group_size,
            self.cta_tiler[1],
            self.is_causal,
            self.is_local,
            self.is_split_kv,
            window_size_left,
            window_size_right,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
            num_splits=num_splits,
            pack_split_idx=num_splits_dynamic_ptr is not None,
            num_n_blocks_per_split=self.num_n_blocks_per_split,
            batch_invariant=self.batch_invariant,
        )
        SeqlenInfoCls = partial(
            SeqlenInfoQK.create,
            seqlen_q_static=mQ.shape[0] if const_expr(not self.pack_gqa) else mQ.shape[0][1],
            seqlen_k_static=mK.shape[0]
            if const_expr(mPageTable is None)
            else mK.shape[0] * mPageTable.shape[1],
            mCuSeqlensQ=mCuSeqlensQ,
            mCuSeqlensK=mCuSeqlensK,
            mSeqUsedQ=mSeqUsedQ,
            mSeqUsedK=mSeqUsedK,
            mCuTotalMBlocks=(
                blocksparse_tensors.cu_total_m_blocks if blocksparse_tensors is not None else None
            ),
            mCuBlockIdxOffsets=(
                blocksparse_tensors.cu_block_idx_offsets
                if blocksparse_tensors is not None
                else None
            ),
        )
        AttentionMaskCls = self._generate_attention_mask_cls(
            window_size_left, window_size_right
        )
        # Cluster wait before tensor memory alloc
        pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)

        sched_ctx = None
        if const_expr(self.use_clc_scheduler or self.dynamic_persistent):
            sched_response_ptr = storage.sched_response.data_ptr()
            sched_mbar_ptr = storage.sched_mbar_ptr.data_ptr()
            sched_producer_group = cutlass_pipeline.CooperativeGroup(
                cutlass_pipeline.Agent.Thread
            )
            num_sched_consumer_warps_per_cta = self.threads_per_cta // cute.arch.WARP_SIZE
            # NB on CTA0 warp15 == scheduler on CTA1 == empty but still both consume
            num_sched_consumer_warps = num_sched_consumer_warps_per_cta * self.cta_group_size
            sched_consumer_group = cutlass_pipeline.CooperativeGroup(
                cutlass_pipeline.Agent.Thread,
                cute.arch.WARP_SIZE * num_sched_consumer_warps,
            )
            if const_expr(self.use_clc_scheduler):
                _block_idx = cute.arch.block_idx()
                sched_ctx = SchedulerState.create_clc(
                    hw_scheduler=ClcDynamicPersistentTileScheduler.create(
                        self.tile_scheduler_cls.clc_problem_shape(tile_sched_params),
                        _block_idx,
                        cute.arch.grid_dim(),
                        sched_response_ptr,
                    ),
                    pipeline=cutlass_pipeline.PipelineClcFetchAsync.create(
                        barrier_storage=sched_mbar_ptr,
                        num_stages=self.sched_stages,
                        producer_group=sched_producer_group,
                        consumer_group=sched_consumer_group,
                        tx_count=16,
                        cta_layout_vmnk=cta_layout_vmnk,
                    ),
                    consumer_state=cutlass_pipeline.make_pipeline_state(
                        cutlass_pipeline.PipelineUserType.Consumer, self.sched_stages
                    ),
                    producer_state=cutlass_pipeline.make_pipeline_state(
                        cutlass_pipeline.PipelineUserType.Producer, self.sched_stages
                    ),
                )
            else:
                assert tile_count_semaphore is not None
                sched_ctx = SchedulerState.create_dynamic_persistent(
                    work_info=storage.sched_response.get_tensor((4,)),
                    pipeline=cutlass_pipeline.PipelineAsync.create(
                        barrier_storage=sched_mbar_ptr,
                        num_stages=self.sched_stages,
                        producer_group=sched_producer_group,
                        consumer_group=sched_consumer_group,
                    ),
                    consumer_state=cutlass_pipeline.make_pipeline_state(
                        cutlass_pipeline.PipelineUserType.Consumer, self.sched_stages
                    ),
                    producer_state=cutlass_pipeline.make_pipeline_state(
                        cutlass_pipeline.PipelineUserType.Producer, self.sched_stages
                    ),
                )
        if const_expr(self.use_clc_scheduler or self.dynamic_persistent):
            tile_scheduler = self.tile_scheduler_cls.create(tile_sched_params, ctx=sched_ctx)
        else:
            tile_scheduler = self.tile_scheduler_cls.create(tile_sched_params)
        assert isinstance(tile_scheduler, TileSchedulerProtocol), f"tile_scheduler is not a TileSchedulerProtocol: {type(tile_scheduler)}"

        # ///////////////////////////////////////////////////////////////////////////////
        #  EMPTY / SCHEDULER WARP
        # ///////////////////////////////////////////////////////////////////////////////
        if const_expr(self.use_clc_scheduler):
            if warp_idx == self.scheduler_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_other)
                # CLC: only the leader produces; late claims belong to the load warp.
                if is_leader_cta and not self.clc_late_claim:
                    self.scheduler_warp(tile_scheduler)
                else:
                    self.empty_warp(tile_scheduler)
        for i in cutlass.range_constexpr(len(self.empty_warp_ids)):
            if const_expr(self.empty_warp_ids[i] != self.scheduler_warp_id):
                if warp_idx == self.empty_warp_ids[i]:
                    cute.arch.setmaxregister_decrease(self.num_regs_other)
                    # Dynamic schedulers need every warp to consume each published tile.
                    if const_expr(self.dynamic_persistent):
                        self.empty_warp(tile_scheduler)

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.load_warp_ids[0] and warp_idx <= self.load_warp_ids[-1]:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            self.load(
                thr_mma_qk,
                thr_mma_pv,
                mQ,
                mK,
                mV,
                mV_gmem,
                tensormap_workspace,
                sQ,
                sK,
                sV,
                mPageTable,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_V,
                gmem_tiled_copy_Q,
                pipeline_q,
                pipeline_kv,
                pipeline_load_epi,
                block_info,
                num_splits,
                SeqlenInfoCls,
                blocksparse_tensors,
                tile_scheduler=tile_scheduler,
                mSFQ=mSFQ, mSFK=mSFK, sSFQ=sSFQ, sSFK=sSFK,
                tma_atom_SFQ=tma_atom_SFQ, tma_atom_SFK=tma_atom_SFK,
                mSFV=mSFV, sSFV=sSFV, tma_atom_SFV=tma_atom_SFV,
                mV_bf16=mV_bf16, sV_bf16=sV_bf16, tma_atom_V_bf16=tma_atom_V_bf16,
                thr_mma_pv_bf16=thr_mma_pv_bf16,
            )

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            # Alloc tensor memory buffer
            tmem.allocate(self.tmem_alloc_cols)
            tmem_alloc_barrier.arrive_and_wait_unaligned()
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
            self.mma(
                tiled_mma_qk,
                tiled_mma_pv,
                sQ,
                sK,
                sV,
                tStS,
                tOtO,
                tOrP,
                pipeline_q,
                pipeline_kv,
                pipeline_s_p_o,
                pipeline_p_lastsplit,
                pipeline_o_acc,
                is_leader_cta,
                block_info,
                num_splits,
                SeqlenInfoCls,
                blocksparse_tensors,
                tile_scheduler=tile_scheduler,
                sSFQ=sSFQ, sSFK=sSFK, tmem_ptr=tmem_ptr,
                sSFP=sSFP, sSFV=sSFV,
                tiled_mma_pv_bf16=tiled_mma_pv_bf16, sV_bf16=sV_bf16, tOrP_bf16=tOrP_bf16,
                pv_ones=pv_ones,
                pipeline_sf_overlap=pipeline_sf_overlap,
            )
            # Dealloc the tensor memory buffer
            tmem.relinquish_alloc_permit()
            tmem_alloc_barrier.arrive_and_wait_unaligned()
            tmem.free(tmem_ptr)

        # ///////////////////////////////////////////////////////////////////////////////
        #  Epilogue
        # ///////////////////////////////////////////////////////////////////////////////
        if const_expr(not self.use_correction_warps_for_epi):
            if warp_idx >= self.epilogue_warp_ids[0] and warp_idx <= self.epilogue_warp_ids[-1]:
                cute.arch.setmaxregister_decrease(self.num_regs_other)
                self.epilogue_s2g(
                    mO,
                    sO,
                    gmem_tiled_copy_O,
                    tma_atom_O,
                    pipeline_o_epi,
                    pipeline_load_epi,
                    block_info,
                    num_splits,
                    SeqlenInfoCls,
                    mma_tile_coord_v,
                    blocksparse_tensors=blocksparse_tensors,
                    tile_scheduler=tile_scheduler,
                )

        # ///////////////////////////////////////////////////////////////////////////////
        #  Softmax
        # ///////////////////////////////////////////////////////////////////////////////
        if (
            (const_expr(self.q_stage == 2) and warp_idx <= self.softmax1_warp_ids[-1]) or
            (const_expr(self.q_stage == 1) and warp_idx <= self.softmax0_warp_ids[-1])
        ):
            # increase register after decreasing
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            # sync with mma warp before retrieving tmem ptr
            tmem_alloc_barrier.arrive_and_wait_unaligned()
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
            softmax_loop = partial(
                self.softmax_loop,
                softmax_scale_log2=softmax_scale_log2,
                softmax_scale=softmax_scale,
                descale_tensors=descale_tensors,
                thr_mma_qk=thr_mma_qk,
                sScale=sScale,
                mLSE=mLSE,
                pipeline_s_p_o=pipeline_s_p_o,
                pipeline_p_lastsplit=pipeline_p_lastsplit,
                pipeline_sm_stats=pipeline_sm_stats,
                sm_stats_barrier=sm_stats_barrier,
                pipeline_s0_s1_sequence=pipeline_s0_s1_sequence,
                pipeline_sf_overlap=pipeline_sf_overlap,
                learnable_sink=learnable_sink,
                block_info=block_info,
                num_splits=num_splits,
                SeqlenInfoCls=SeqlenInfoCls,
                AttentionMaskCls=AttentionMaskCls,
                aux_data=aux_data,
                fastdiv_mods=fastdiv_mods,
                head_divmod=head_divmod,
                blocksparse_tensors=blocksparse_tensors,
                tile_scheduler=tile_scheduler,
                tOnes=None if const_expr(pv_ones is None) else pv_ones.acc,
            )

            if const_expr(not self.s0_s1_barrier):
                stage = Int32(0 if const_expr(self.q_stage == 1) or warp_idx < self.softmax1_warp_ids[0] else 1)
                softmax_loop(stage=stage, tStS=tStS)
            else:
                # If there's s0_s1_barrier, it's faster to have 2 WGs having different code
                if warp_idx < self.softmax1_warp_ids[0]:
                    softmax_loop(stage=0, tStS=tStS)
                if warp_idx < self.correction_warp_ids[0] and warp_idx >= self.softmax1_warp_ids[0]:
                    softmax_loop(stage=1, tStS=tStS)

            tmem_alloc_barrier.arrive_unaligned()

        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.correction_warp_ids[0] and warp_idx < self.mma_warp_id:
            # setmaxnreg.dec cannot exceed the launch register count.
            if const_expr(self.num_regs_correction > SM100_LAUNCH_REGISTERS):
                cute.arch.setmaxregister_increase(self.num_regs_correction)
            else:
                cute.arch.setmaxregister_decrease(self.num_regs_correction)
            # sync with mma warp before retrieving tmem ptr
            tmem_alloc_barrier.arrive_and_wait_unaligned()
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
            self.correction_loop(
                thr_mma_qk,
                thr_mma_pv,
                tStS,
                tOtO,
                sScale,
                mO,
                mLSE,
                sO,
                pipeline_s_p_o,
                pipeline_o_acc,
                pipeline_sm_stats,
                sm_stats_barrier,
                pipeline_o_epi,
                pipeline_load_epi,
                learnable_sink,
                descale_tensors,
                gmem_tiled_copy_O,
                tma_atom_O,
                softmax_scale_log2,
                block_info,
                num_splits,
                SeqlenInfoCls,
                blocksparse_tensors,
                tile_scheduler=tile_scheduler,
                mO_gmem=mO_gmem,
                tOnes=None if const_expr(pv_ones is None) else pv_ones.acc,
            )
            tmem_alloc_barrier.arrive_unaligned()

        return

    @cute.jit
    def load(
        self,
        thr_mma_qk: cute.ThrMma,
        thr_mma_pv: cute.ThrMma,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mV_gmem: Optional[cute.Tensor],
        tensormap_workspace: Optional[cute.Tensor],
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        mPageTable: Optional[cute.Tensor],
        tma_atom_Q: Optional[cute.CopyAtom],
        tma_atom_K: Optional[cute.CopyAtom],
        tma_atom_V: Optional[cute.CopyAtom],
        gmem_tiled_copy_Q: Optional[cute.TiledCopy],
        pipeline_q: pipeline.PipelineAsync,
        pipeline_kv: pipeline.PipelineAsync,
        pipeline_load_epi: Optional[pipeline.PipelineAsync],
        block_info: BlockInfo,
        num_splits: Int32,
        SeqlenInfoCls: Callable,
        blocksparse_tensors: Optional[BlockSparseTensors],
        tile_scheduler: TileSchedulerProtocol,
        mSFQ: cute.Tensor | None = None,
        mSFK: cute.Tensor | None = None,
        sSFQ: cute.Tensor | None = None,
        sSFK: cute.Tensor | None = None,
        tma_atom_SFQ: cute.CopyAtom | None = None,
        tma_atom_SFK: cute.CopyAtom | None = None,
        mSFV: cute.Tensor | None = None,
        sSFV: cute.Tensor | None = None,
        tma_atom_SFV: cute.CopyAtom | None = None,
        mV_bf16: cute.Tensor | None = None,
        sV_bf16: cute.Tensor | None = None,
        tma_atom_V_bf16: cute.CopyAtom | None = None,
        thr_mma_pv_bf16: cute.ThrMma | None = None,
    ):
        num_load_threads = len(self.load_warp_ids) * cute.arch.WARP_SIZE
        tidx = cute.arch.thread_idx()[0] % num_load_threads
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        load_epi_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, 1
        )
        issue_kv_for_this_warp = (
            const_expr(not self.use_tma_KV or len(self.load_warp_ids) == 1) or
            warp_idx == self.load_warp_ids[0]
        )
        issue_q_for_this_warp = (
            const_expr(not self.use_tma_Q or len(self.load_warp_ids) == 1) or
            warp_idx == self.load_warp_ids[0]
        )
        is_scheduler_producer = const_expr(self.clc_late_claim) or (
            const_expr(self.scheduling_mode == SchedulingMode.DYNAMIC)
            and warp_idx == self.load_warp_ids[0]
        )
        q_producer_phase = Int32(1)
        kv_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.kv_stage
        )
        tensormap_manager = None
        tensormap_V_gmem = None
        v_desc_ptr = None
        if const_expr(self.ragged_tma_V):
            tensormap_manager, tensormap_V_gmem, v_desc_ptr = cta_tensormap_slot(
                tensormap_workspace
            )
            tensormap_manager.init_tensormap_from_atom(
                tma_atom_V, tensormap_V_gmem, self.load_warp_ids[0]
            )
            tensormap_manager.fence_tensormap_initialization()
        # The V extent depends on the batch only: rewrite the descriptor when it changes and
        # acquire it right before the first V load so the K/Q issue overlaps the fence.
        v_desc_batch_idx = Int32(-1)
        v_desc_acquire = Int32(0)
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            work_m, head_idx, batch_idx, split_idx = work_tile.tile_idx
            seqlen = SeqlenInfoCls(batch_idx)
            mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx]
            if const_expr(self.ragged_tma_V) and batch_idx != v_desc_batch_idx:
                # Shrink the rows extent of V to this sequence's end (packed: absolute row;
                # dense: per-batch row). The TMA unit then zero-fills every row at or past
                # the end and never touches memory beyond it. Extents must stay >= 1.
                v_desc_batch_idx = batch_idx
                v_desc_acquire = Int32(1)
                v_rows_end = (
                    seqlen.offset_k + seqlen.seqlen_k
                    if const_expr(seqlen.has_cu_seqlens_k)
                    else seqlen.seqlen_k
                )
                tensormap_manager.update_tensormap(
                    (bound_rows(mV_gmem, v_rows_end),), (tma_atom_V,), (tensormap_V_gmem,),
                    self.load_warp_ids[0], (None,),
                )

            head_idx_kv = (
                head_idx // self.qhead_per_kvhead if const_expr(not self.pack_gqa) else head_idx
            )
            if const_expr(mPageTable is None):
                if const_expr(not seqlen.has_cu_seqlens_k):
                    mK_cur = mK[None, None, head_idx_kv, batch_idx]
                else:
                    mK_cur = cute.domain_offset((seqlen.offset_k, 0), mK[None, None, head_idx_kv])
                if const_expr(not seqlen.has_cu_seqlens_k):
                    mV_cur = mV[None, None, head_idx_kv, batch_idx]
                else:
                    mV_cur = cute.domain_offset((0, seqlen.offset_k), mV[None, None, head_idx_kv])
                gK = cute.local_tile(mK_cur, cute.select(self.mma_tiler_qk, mode=[1, 2]), (None, 0))
                gV = cute.local_tile(mV_cur, cute.select(self.mma_tiler_pv, mode=[1, 2]), (0, None))
            else:
                # Need to keep batch coord None since we'll index into it with page idx
                mK_cur, mV_cur = [t[None, None, head_idx_kv, None] for t in (mK, mV)]
                gK = cute.local_tile(
                    mK_cur, cute.select(self.mma_tiler_qk, mode=[1, 2]), (None, 0, None)
                )
                gV = cute.local_tile(
                    mV_cur, cute.select(self.mma_tiler_pv, mode=[1, 2]), (0, None, None)
                )
            tSgK = thr_mma_qk.partition_B(gK)
            tOgV = thr_mma_pv.partition_B(gV) if const_expr(gV is not None) else None
            if const_expr(self.use_tma_Q):
                tiler_gQ = ((self.mma_tiler_qk[0] * self.q_stage), self.head_dim_padded)
                gQ = cute.local_tile(mQ_cur, tiler_gQ, (work_m, 0))  # (128 * 2, 128)
                gQ = layout_utils.select(
                    cute.flat_divide(gQ, (self.mma_tiler_qk[0],)), mode=[0, 2, 1]
                )  # (128, 128, 2)
                tSgQ = thr_mma_qk.partition_A(gQ)
                load_Q_fn, _, _ = copy_utils.tma_get_copy_fn(
                    tma_atom_Q, 0, cute.make_layout(1), tSgQ, sQ
                )
                load_Q = partial(self.load_Q, load_Q_fn, pipeline_q=pipeline_q, phase=q_producer_phase)
            else:
                assert gmem_tiled_copy_Q is not None
                load_Q = partial(
                    self.load_Q_non_tma,
                    mQ_cur,
                    sQ,
                    gmem_tiled_copy_Q,
                    pipeline_q,
                    tidx,
                    seqlen.seqlen_q,
                    work_m,
                    phase=q_producer_phase,
                )

            load_SFQ_fn, tKsSFK, tKgSFK = None, None, None
            if const_expr(self.qk_blockscaled):
                mSFQ_cur = mSFQ[None, None, head_idx, batch_idx]
                gSFQ = cute.local_tile(mSFQ_cur, (tiler_gQ[0], self.mma_tiler_sf[2]), (work_m, 0))
                gSFQ = layout_utils.select(
                    cute.flat_divide(gSFQ, (self.mma_tiler_qk[0],)), mode=[0, 2, 1],
                )
                load_SFQ_fn, _, _ = copy_utils.tma_get_copy_fn(
                    tma_atom_SFQ, 0, cute.make_layout(1), thr_mma_qk.partition_A(gSFQ), sSFQ,
                    filter_zeros=True,
                )
                load_Q = partial(self.load_Q, load_Q_fn, pipeline_q=pipeline_q,
                                 phase=q_producer_phase, load_SFQ_fn=load_SFQ_fn)
                gSFK = cute.local_tile(
                    mSFK[None, None, head_idx_kv, batch_idx],
                    cute.select(self.mma_tiler_sf, mode=[1, 2]), (None, 0),
                )
                # Broadcast K lanes share one scale: transfer the physical chunk only once.
                _, tKsSFK, tKgSFK = copy_utils.tma_get_copy_fn(
                    tma_atom_SFK, 0, cute.make_layout(1), thr_mma_qk.partition_B(gSFK), sSFK,
                    filter_zeros=True,
                )

            if const_expr(self.use_tma_KV):
                tKsK, tKgK = cpasync.tma_partition(
                    tma_atom_K,
                    0,  # no multicast
                    cute.make_layout(1),
                    cute.group_modes(sK, 0, 3),
                    cute.group_modes(tSgK, 0, 3),
                )
                tVsV, tVgV = cpasync.tma_partition(
                    tma_atom_V,
                    0,  # no multicast
                    cute.make_layout(1),
                    cute.group_modes(sV, 0, 3),
                    cute.group_modes(tOgV, 0, 3),
                )
                paged_kv_manager = None
            else:
                page_size = mK.shape[0]
                paged_kv_manager = PagedKVManager.create(
                    mPageTable,
                    mK,
                    mV,
                    FastDivmodDivisorV2(page_size),
                    batch_idx,
                    head_idx_kv,
                    tidx,
                    seqlen.seqlen_k,
                    0,  # leftpad_k
                    self.n_block_size,
                    self.head_dim_padded,
                    self.head_dim_v_padded,
                    num_load_threads,
                    mK.element_type,
                    same_hdim_kv=self.same_hdim_kv,
                )
                tKsK, tKgK = None, None
                tVsV, tVgV = None, None

            tVsSFV, tVgSFV = None, None
            if const_expr(self.pv_blockscaled):
                gSFV = cute.local_tile(
                    mSFV[None, None, head_idx_kv, batch_idx],
                    cute.select(self.mma_tiler_sfv, mode=[1, 2]), (0, None),
                )
                _, tVsSFV, tVgSFV = copy_utils.tma_get_copy_fn(
                    tma_atom_SFV, 0, cute.make_layout(1), thr_mma_qk.partition_B(gSFV), sSFV,
                    filter_zeros=True,
                )

            load_K = partial(
                self.load_KV,
                tma_atom_K,
                tKgK,
                tKsK,
                paged_kv_manager,
                sK,
                pipeline_kv=pipeline_kv,
                K_or_V="K",
                tma_atom_SF=tma_atom_SFK, tXgSF=tKgSFK, tXsSF=tKsSFK,
            )
            load_V = partial(
                self.load_KV,
                tma_atom_V,
                tVgV,
                tVsV,
                paged_kv_manager,
                sV,
                pipeline_kv=pipeline_kv,
                K_or_V="V",
                tma_desc_ptr=v_desc_ptr,
                tma_atom_SF=tma_atom_SFV, tXgSF=tVgSFV, tXsSF=tVsSFV,
            )

            if const_expr(self.pv_causal_bf16):
                gV_bf16 = cute.local_tile(
                    mV_bf16[None, None, head_idx_kv, batch_idx],
                    cute.select(self.mma_tiler_pv, mode=[1, 2]), (0, None),
                )
                tVsV_bf16, tVgV_bf16 = cpasync.tma_partition(
                    tma_atom_V_bf16, 0, cute.make_layout(1),
                    cute.group_modes(sV_bf16, 0, 3),
                    cute.group_modes(thr_mma_pv_bf16.partition_B(gV_bf16), 0, 3),
                )
                load_V_bf16 = partial(
                    self.load_KV, tma_atom_V_bf16, tVgV_bf16, tVsV_bf16, None, sV_bf16,
                    pipeline_kv=pipeline_kv, K_or_V="V_bf16",
                )

            if const_expr(not self.use_block_sparsity):
                n_block_min, n_block_max = block_info.get_n_block_min_max(
                    seqlen,
                    work_m,
                    split_idx=split_idx,
                    num_splits=num_splits,
                )
                if const_expr(self.is_split_kv and block_info.pack_split_idx):
                    split_idx = split_idx & 0xFFFF
                if const_expr(self.pv_causal_bf16):
                    load_V = partial(
                        self.load_V_causal, load_V, load_V_bf16,
                        self.get_n_block_min_bf16(block_info, seqlen, work_m, n_block_min, n_block_max),
                    )
                if self.process_work_tile(block_info, seqlen, n_block_min, n_block_max):
                    n_block_first = n_block_max - 1 if n_block_max > 0 else 0
                    page_idx = (
                        resolve_paged_token(
                            mPageTable[batch_idx, None], n_block_first * self.n_block_size, self.n_block_size
                        )[0]
                        if const_expr(mPageTable is not None and self.use_tma_KV)
                        else None
                    )
                    if const_expr(not self.use_tma_KV):
                        paged_kv_manager.load_page_table(n_block_first)
                    if issue_kv_for_this_warp:
                        load_K(block=n_block_max - 1, producer_state=kv_producer_state, page_idx=page_idx)  # K0
                    # load_K(block=n_block_max - 1, producer_state=kv_producer_state, page_idx=page_idx, extra_tx_count=self.tma_copy_bytes["Q"])  # K0
                    if issue_q_for_this_warp:
                        load_Q(block=0, stage=0)
                    if issue_kv_for_this_warp:
                        kv_producer_state.advance()
                    if const_expr(self.q_stage == 2) and issue_q_for_this_warp:
                        load_Q(block=1, stage=1)
                    if const_expr(self.ragged_tma_V) and v_desc_acquire == 1:
                        acquire_tensormap(tensormap_manager, tensormap_V_gmem)
                        v_desc_acquire = Int32(0)
                    q_producer_phase ^= 1
                    if const_expr(not self.use_s_ping_pong):
                        if issue_kv_for_this_warp:
                            load_V(block=n_block_max - 1, producer_state=kv_producer_state, page_idx=page_idx)  # V0
                            kv_producer_state.advance()
                    for i in cutlass.range(n_block_max - 1 - n_block_min, unroll=1):
                        n_block = n_block_max - 2 - i
                        page_idx = (
                            resolve_paged_token(
                                mPageTable[batch_idx, None], n_block * self.n_block_size, self.n_block_size
                            )[0]
                            if const_expr(mPageTable is not None and self.use_tma_KV)
                            else None
                        )
                        if const_expr(not self.use_tma_KV):
                            paged_kv_manager.load_page_table(n_block)
                    # if cute.arch.thread_idx()[0] % 32 == 0: cute.printf("n_block = {}, page_idx = {}", n_block, page_idx)
                        if issue_kv_for_this_warp:
                            load_K(block=n_block, producer_state=kv_producer_state, page_idx=page_idx)  # Ki
                            kv_producer_state.advance()
                            if const_expr(self.use_s_ping_pong):
                                # V lags K by one block to match the MMA order QK(i+1) -> PV(i)
                                page_idx_v = (
                                    resolve_paged_token(
                                        mPageTable[batch_idx, None], (n_block + 1) * self.n_block_size, self.n_block_size
                                    )[0]
                                    if const_expr(mPageTable is not None and self.use_tma_KV)
                                    else None
                                )
                                load_V(block=n_block + 1, producer_state=kv_producer_state, page_idx=page_idx_v)  # V(i-1)
                            else:
                                load_V(block=n_block, producer_state=kv_producer_state, page_idx=page_idx)  # Vi
                            kv_producer_state.advance()
                    if const_expr(self.use_s_ping_pong):
                        if issue_kv_for_this_warp:
                            page_idx_v = (
                                resolve_paged_token(
                                    mPageTable[batch_idx, None], n_block_min * self.n_block_size, self.n_block_size
                                )[0]
                                if const_expr(mPageTable is not None and self.use_tma_KV)
                                else None
                            )
                            load_V(block=n_block_min, producer_state=kv_producer_state, page_idx=page_idx_v)  # V_last
                            kv_producer_state.advance()

            else:
                # Match the dense path (get_n_block_min_max): the scheduler packs the
                # per-batch dynamic num_splits into the top 16 bits of split_idx.
                if const_expr(self.ragged_tma_V) and v_desc_acquire == 1:
                    acquire_tensormap(tensormap_manager, tensormap_V_gmem)
                    v_desc_acquire = Int32(0)
                num_splits_dyn = num_splits
                if const_expr(self.is_split_kv and block_info.pack_split_idx):
                    num_splits_dyn = split_idx >> 16
                    split_idx = split_idx & 0xFFFF
                kv_producer_state, q_producer_phase = produce_block_sparse_loads_sm100(
                    blocksparse_tensors,
                    batch_idx,
                    head_idx,
                    work_m,
                    seqlen,
                    split_idx,
                    num_splits_dyn,
                    kv_producer_state,
                    load_Q,
                    load_K,
                    load_V,
                    pipeline_kv,
                    self.q_stage,
                    q_producer_phase,
                    self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
                    self.q_subtile_factor,
                    self.kv_subtile_factor,
                )

            if is_scheduler_producer:
                tile_scheduler.prefetch_next_work()
            work_tile = tile_scheduler.advance_to_next_work()
            if const_expr(pipeline_load_epi is not None):
                pipeline_load_epi.consumer_wait(load_epi_consumer_state)
                with cute.arch.elect_one():
                    pipeline_load_epi.consumer_release(load_epi_consumer_state)
                load_epi_consumer_state.advance()

        if is_scheduler_producer:
            tile_scheduler.producer_tail()
        if issue_kv_for_this_warp:
            pipeline_kv.producer_tail(kv_producer_state)
        # This is equivalent to pipeline_q.producer_tail for the TMA-Q producer warp.
        if issue_q_for_this_warp:
            pipeline_q.producer_acquire_w_index_phase(self.q_stage - 1, q_producer_phase)

    @cute.jit
    def mma(
        self,
        tiled_mma_qk: cute.ThrMma,
        tiled_mma_pv: cute.ThrMma,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        tStS: cute.Tensor,
        tOtO: cute.Tensor,
        tOrP: cute.Tensor,
        pipeline_q: pipeline.PipelineAsync,
        pipeline_kv: pipeline.PipelineAsync,
        pipeline_s_p_o: pipeline.PipelineAsync,
        pipeline_p_lastsplit: pipeline.PipelineAsync,
        pipeline_o_acc: pipeline.PipelineAsync,
        is_leader_cta: Boolean,
        block_info: BlockInfo,
        num_splits: Int32,
        SeqlenInfoCls: Callable,
        blocksparse_tensors: Optional[BlockSparseTensors],
        tile_scheduler=None,
        sSFQ: cute.Tensor | None = None,
        sSFK: cute.Tensor | None = None,
        tmem_ptr: cute.Pointer | None = None,
        pipeline_sf_overlap: pipeline.PipelineAsync | None = None,
        sSFP: cute.Tensor | None = None,
        sSFV: cute.Tensor | None = None,
        tiled_mma_pv_bf16: cute.TiledMma | None = None,
        sV_bf16: cute.Tensor | None = None,
        tOrP_bf16: cute.Tensor | None = None,
        pv_ones: PvOnes | None = None,
    ):
        tSrQ = tiled_mma_qk.make_fragment_A(sQ)
        tSrK = tiled_mma_qk.make_fragment_B(sK)
        tOrV = tiled_mma_pv.make_fragment_B(sV)
        tOrV_bf16 = tiled_mma_pv_bf16.make_fragment_B(sV_bf16) if const_expr(self.pv_causal_bf16) else None
        if const_expr(self.q_stage == 2):
            tSrQs = (tSrQ[None, None, None, 0], tSrQ[None, None, None, 1])
        else:
            tSrQs = (tSrQ[None, None, None, 0],)

        qk_mma_op, pv_mma_op = tiled_mma_qk.op, tiled_mma_pv.op
        if const_expr(not self.qk_blockscaled):
            qk_mma_idesc, pv_mma_idesc = sm100_desc.mma_op_to_idesc(qk_mma_op), sm100_desc.mma_op_to_idesc(pv_mma_op)
            qk_mma_kind = sm100_utils._tcgen05_mma_kind(qk_mma_op)
            q_smem_base = sm100_desc.smem_desc_base_from_tensor(sQ, sm100_desc.Major.K)
            k_smem_base = sm100_desc.smem_desc_base_from_tensor(sK, sm100_desc.Major.K)
            v_smem_base = sm100_desc.smem_desc_base_from_tensor(sV, sm100_desc.Major.MN)
            q_smem_start = [sm100_desc.make_smem_desc_start_addr(sQ[None, None, None, stage].iterator) for stage in range(self.q_stage)]

            sm100_utils.declare_ptx_smem_desc(q_smem_start[self.q_stage - 1], q_smem_base, tSrQ[None, None, None, 0].layout, var_name_prefix="fa_fwd_q_smem_desc")
            sm100_utils.declare_ptx_idesc(qk_mma_op, var_name="fa_fwd_qk_mma_idesc")
            sm100_utils.declare_ptx_idesc(pv_mma_op, var_name="fa_fwd_pv_mma_idesc")

            sQ_stage_stride = (sQ.layout.stride[-1] * sQ.element_type.width // 8) >> 4
            if const_expr(self.q_stage == 1):
                sQ_stage_stride = 0
            gemm_Si = [
                partial(
                    # sm100_utils.gemm_ptx_precomputed,
                    # self.tmem_s_offset[stage],
                    # smem_desc_start_a=q_smem_start[stage],
                    # idesc=qk_mma_idesc,
                    # smem_desc_base_a=q_smem_base,
                    # smem_desc_base_b=k_smem_base,
                    # tCrA_layout=tSrQ[None, None, None, 0].layout,
                    sm100_utils.gemm_ptx_precomputed_varname,
                    self.tmem_s_offset[stage],
                    # idesc=qk_mma_idesc,
                    smem_desc_base_b=k_smem_base,
                    tCrB_layout=tSrK[None, None, None, 0].layout,
                    smem_var_name_prefix="fa_fwd_q_smem_desc",
                    idesc_var_name="fa_fwd_qk_mma_idesc",
                    kind=qk_mma_kind,
                    smem_offset=-sQ_stage_stride if stage == 0 else sQ_stage_stride,
                    zero_init=True,
                    cta_group=self.cta_group_size,
                )
                for stage in range(self.s_p_o_stage)
            ]
            # gemm_Si = [
            #     partial(
            #         sm100_utils.gemm,
            #         tiled_mma_qk,
            #         tStS[None, None, None, stage],
            #         tCrA=tSrQ[None, None, None, stage],
            #         zero_init=True,
            #     )
            #     for stage in range(self.q_stage)
            # ]
        else:
            sf_copies = [
                self.make_sf_tmem_copies(
                    tmem_ptr, tiled_mma_qk, self.mma_tiler_qk, sSFQ, sSFK,
                    self.tmem_sfq_offset[stage], self.tmem_sfk_offset[stage],
                )
                for stage in range(self.q_stage)
            ]
            gemm_Si = [partial(
                sm100_utils.gemm_blockscaled, tiled_mma_qk,
                tStS[None, None, None, stage], tSrQ[None, None, None, stage],
                tCtSFA=sf_copies[stage].tSFA, tCtSFB=sf_copies[stage].tSFB,
            ) for stage in range(self.q_stage)]
            if const_expr(not self.pv_blockscaled):
                sm100_utils.declare_ptx_idesc(pv_mma_op, var_name="fa_fwd_pv_mma_idesc")
        pv_sf_copies = None
        if const_expr(self.pv_blockscaled):
            pv_sf_copies = [
                self.make_sf_tmem_copies(
                    tmem_ptr, tiled_mma_pv, self.mma_tiler_pv, sSFP, sSFV,
                    self.tmem_sfp_offset[stage], self.tmem_sfv_offset[stage],
                )
                for stage in range(self.q_stage)
            ]
        # Causal native PV's non-scaled PV is its BF16 band: BF16 P with the original V.
        pv_dense_op, tOrP_dense = (
            (tiled_mma_pv_bf16.op, tOrP_bf16) if const_expr(self.pv_causal_bf16) else (pv_mma_op, tOrP)
        )
        gemm_Pi = [
            partial(
                # sm100_utils.gemm_ptx_precomputed,
                sm100_utils.gemm_ptx_partial,
                pv_dense_op,
                self.tmem_o_offset[stage % self.q_stage],
                tOrP_dense[None, None, None, stage],
                sA=None,
                split_arrive=self.split_P_arrive if self.split_P_arrive > 0 else None,
                # smem_desc_start_a=tOrP[None, None, None, stage].iterator.toint(),
                # smem_desc_start_a=self.tmem_p_offset[stage],
                # idesc=pv_mma_idesc,
                # smem_desc_base_a=None,
                # smem_desc_base_b=v_smem_base,
                # tCrA_layout=tOrP[None, None, None, 0].layout,
                # tCrB_layout=tOrV[None, None, None, 0].layout
                cta_group=self.cta_group_size,
            )
            for stage in range(self.s_p_o_stage)
        ]
        # gemm_Pi = [
        #     partial(
        #         sm100_utils.gemm, tOtO[None, None, None, stage], tCrA=tOrP[None, None, None, stage]
        #     )
        #     for stage in range(self.q_stage)
        # ]

        mma_q_consumer_phase = Int32(0)
        mma_kv_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.kv_stage
        )
        P_full_O_rescaled_phase = Int32(0)
        if const_expr(self.use_s_ping_pong):
            mma_pv_count = Int32(0)
        # Acquire uses phase ^ stage: stage 0 starts on empty S1; stage 1 waits for S0's
        # first load. Preserve this stagger across KV blocks and persistent work tiles.
        sf_overlap_phase = Int32(1)

        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            work_m, head_idx, batch_idx, split_idx = work_tile.tile_idx
            seqlen = SeqlenInfoCls(batch_idx)
            block_iter_count = Int32(0)
            process_tile = False
            n_block_min_bf16 = Int32(0)

            if const_expr(self.use_block_sparsity):
                # See the load warp: unpack dynamic num_splits packed by the scheduler.
                num_splits_dyn = num_splits
                if const_expr(self.is_split_kv and block_info.pack_split_idx):
                    num_splits_dyn = split_idx >> 16
                    split_idx = split_idx & 0xFFFF
                block_iter_count = get_total_block_count(
                    blocksparse_tensors,
                    batch_idx,
                    head_idx,
                    work_m,
                    split_idx,
                    num_splits_dyn,
                    self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
                    self.q_subtile_factor,
                    seqlen_info=seqlen,
                    kv_subtile_factor=self.kv_subtile_factor,
                )
                process_tile = block_iter_count > Int32(0)
            else:
                n_block_min, n_block_max = block_info.get_n_block_min_max(
                    seqlen,
                    work_m,
                    split_idx=split_idx,
                    num_splits=num_splits,
                )
                block_iter_count = n_block_max - n_block_min
                process_tile = self.process_work_tile(block_info, seqlen, n_block_min, n_block_max)
                if const_expr(self.pv_causal_bf16):
                    n_block_min_bf16 = self.get_n_block_min_bf16(
                        block_info, seqlen, work_m, n_block_min, n_block_max
                    )

            if process_tile and is_leader_cta:
                if const_expr(self.use_s_ping_pong):
                    # Software pipeline: QK(0); [QK(i+1), PV(i)] for i in 0..n-2; PV(n-1).
                    # Block i uses S/P slot i & 1; the slot's barrier phase flips on each reuse.
                    pipeline_q.consumer_wait_w_index_phase(0, mma_q_consumer_phase)
                    pipeline_kv.consumer_wait(mma_kv_consumer_state)
                    sK_cur = self.kv_smem_stage(sK, mma_kv_consumer_state)
                    self.mma_ping_pong_qk(gemm_Si, pipeline_s_p_o, sK_cur, mma_pv_count)
                    mma_q_consumer_phase ^= 1
                    pipeline_kv.consumer_release(mma_kv_consumer_state)
                    mma_kv_consumer_state.advance()
                    # O hasn't been accumulated yet, its first MMA calculation doesn't need to accumulate
                    O_should_accumulate = False
                    for i in cutlass.range(block_iter_count - 1, unroll=1):
                        pipeline_kv.consumer_wait(mma_kv_consumer_state)
                        sK_cur = self.kv_smem_stage(sK, mma_kv_consumer_state)
                        self.mma_ping_pong_qk(gemm_Si, pipeline_s_p_o, sK_cur, mma_pv_count + 1)
                        pipeline_kv.consumer_release(mma_kv_consumer_state)
                        mma_kv_consumer_state.advance()
                        pipeline_kv.consumer_wait(mma_kv_consumer_state)
                        tOrVi = tOrV[None, None, None, mma_kv_consumer_state.index]
                        sV_cur = self.kv_smem_stage(sV, mma_kv_consumer_state)
                        self.mma_ping_pong_pv(
                            gemm_Pi, pipeline_s_p_o, pipeline_p_lastsplit, pipeline_o_acc,
                            tOrVi, sV_cur, O_should_accumulate, mma_pv_count,
                        )
                        mma_pv_count += 1
                        pipeline_kv.consumer_release(mma_kv_consumer_state)
                        mma_kv_consumer_state.advance()
                        O_should_accumulate = True
                    for stage in cutlass.range(self.q_stage):
                        pipeline_q.consumer_release_w_index(stage)
                    pipeline_kv.consumer_wait(mma_kv_consumer_state)
                    tOrVi = tOrV[None, None, None, mma_kv_consumer_state.index]
                    sV_cur = self.kv_smem_stage(sV, mma_kv_consumer_state)
                    self.mma_ping_pong_pv(
                        gemm_Pi, pipeline_s_p_o, pipeline_p_lastsplit, pipeline_o_acc,
                        tOrVi, sV_cur, O_should_accumulate, mma_pv_count,
                    )
                    mma_pv_count += 1
                    pipeline_kv.consumer_release(mma_kv_consumer_state)
                    mma_kv_consumer_state.advance()
                else:
                    for stage in cutlass.range_constexpr(self.q_stage):
                        # GEMM_QK00 (Q0 * K0 -> S0) or GEMM_QK01 (Q1 * K0 -> S1)
                        # 1. wait for Q0 / Q1
                        pipeline_q.consumer_wait_w_index_phase(stage, mma_q_consumer_phase)
                        # 2. wait for K0
                        if const_expr(stage == 0):
                            pipeline_kv.consumer_wait(mma_kv_consumer_state)
                        Ki_index, Ki_phase = mma_kv_consumer_state.index, mma_kv_consumer_state.phase
                        tSrKi = tSrK[None, None, None, Ki_index]
                        # We don't need to acquire empty S0 / S1.
                        # For the first iteration, we don't need to wait as we're guaranteed S0 / S1
                        # are empty. For subsequent iterations, the wait happened at the end
                        # of the while loop.
                        # 3. gemm
                        # sm100_utils.gemm(tiled_mma_qk, tStS[None, None, None, stage], tSrQ[None, None, None, stage], tSrKi, zero_init=True)
                        sK_cur = sK[None, None, None, Ki_index]
                        if const_expr(self.uneven_kv_smem):
                            sK_cur = self.offset_kv_smem(sK_cur, Ki_index, Ki_phase)
                        # gemm_Si[stage](tCrB=tSrKi, sB=sK_cur)
                        if const_expr(self.qk_blockscaled):
                            if const_expr(self.sf_overlap):
                                pipeline_sf_overlap.producer_acquire_w_index_phase(stage, sf_overlap_phase ^ stage)
                            self.copy_sf_to_tmem(sf_copies[stage], stage, Ki_index)
                            gemm_Si[stage](tCrB=tSrK[None, None, None, Ki_index])
                        else:
                            gemm_Si[stage](
                                smem_desc_start_b=sm100_desc.make_smem_desc_start_addr(sK_cur.iterator)
                            )
                        # gemm_Si[stage](tCrB=tSrKi)
                        # 4. release S0 / S1
                        pipeline_s_p_o.producer_commit_w_index(stage)
                    if const_expr(self.sf_overlap):
                        sf_overlap_phase ^= 1
                    mma_q_consumer_phase ^= 1
                    # 5. release K0
                    pipeline_kv.consumer_release(mma_kv_consumer_state)
                    mma_kv_consumer_state.advance()
                    # End of GEMM (Q1 * K0 -> S1)
                    # Note: Q0 & Q1 are still needed in the seqlen_kv loop
                    # so we need to release them after the seqlen_kv loop

                    # O hasn't been accumulated yet, its first MMA calculation doesn't need to accumulate
                    block_loop_count = block_iter_count - 1
                    O_should_accumulate = False
                    for i in cutlass.range(block_loop_count, unroll=1):
                        # GEMM_PV00 (P0 * V0 -> O0_partial), O0 needs to be accumulated in the seqlen_kv loop
                        # 1. wait for V0
                        pipeline_kv.consumer_wait(mma_kv_consumer_state)
                        mma_kv_release_state = mma_kv_consumer_state.clone()
                        for stage in cutlass.range_constexpr(self.q_stage):
                            # 2. acquire corrected O0/O1_partial and P0 / P1
                            # For the first iteration in this work tile, waiting for O0/O1_partial
                            # means that the correction warps has finished reading tO during
                            # the last iteration of the previous work tile.
                            pipeline_s_p_o.producer_acquire_w_index_phase(stage, P_full_O_rescaled_phase)
                            # 3. gemm
                            # sm100_utils.gemm(tiled_mma_pv, tOtO0, tOrP0, tOrVi, zero_init=True)
                            # gemm_Pi[stage](tCrB=tOrVi, sB=sV[None, None, None, Vi_index], zero_init=not O_should_accumulate)
                            self.gemm_pv(
                                gemm_Pi, tiled_mma_pv, tOtO, tOrP, tOrV, sV, pv_sf_copies,
                                pipeline_p_lastsplit, stage, mma_kv_release_state,
                                const_expr(self.pv_causal_bf16)
                                and n_block_max - 1 - i >= n_block_min_bf16,
                                not O_should_accumulate, P_full_O_rescaled_phase,
                                tV_bf16=tOrV_bf16, sV_bf16=sV_bf16, ones=pv_ones,
                            )
                            # Don't need to signal O_full to the correction warps since the
                            # correction warps wait for the softmax warps anyway. By the time the softmax
                            # warps finished, S_i for the next iteration must have been done, so O_i-1
                            # must have been done as well.
                            # pipeline_o_acc.producer_commit_w_index(stage)
                            # 4. release V(i-1)
                            if const_expr(stage == self.q_stage - 1):
                                pipeline_kv.consumer_release(mma_kv_release_state)
                                mma_kv_release_state.advance()
                            # End of GEMM_PV00 (P0 * V0 -> O0_partial)

                            # GEMM_QK0i (Q0 * Ki -> S0)
                            # 1. wait for Ki
                            if const_expr(stage == 0):
                                mma_kv_consumer_state.advance()
                                pipeline_kv.consumer_wait(mma_kv_consumer_state)
                            Ki_index, Ki_phase = mma_kv_consumer_state.index, mma_kv_consumer_state.phase
                            # 2. gemm
                            # Don't need to wait for the softmax warp to have finished reading the previous
                            # Si, since this gemm is scheduled after the PV gemm, which guaranteed that Si
                            # has been read and Pi has been written.
                            # sm100_utils.gemm(tiled_mma_qk, tStS[None, None, None, stage], tSrQ[None, None, None, stage], tSrK[None, None, None, Ki_index], zero_init=True)
                            sK_cur = sK[None, None, None, Ki_index]
                            if const_expr(self.uneven_kv_smem):
                                sK_cur = self.offset_kv_smem(sK_cur, Ki_index, Ki_phase)
                            # gemm_Si[stage](tCrB=tSrK[None, None, None, Ki_index], sB=sK_cur)
                            if const_expr(self.qk_blockscaled):
                                if const_expr(self.sf_overlap):
                                    pipeline_sf_overlap.producer_acquire_w_index_phase(stage, sf_overlap_phase ^ stage)
                                if const_expr(self.pv_ones_step_sum):
                                    # For stage 0, softmax has finished reading stage 1's scores. Store
                                    # stage 0's row sum in the last 16 columns of stage 1 before the next
                                    # QK overwrites stage 0's P. Swap the stages for stage 1. BF16-band
                                    # PVs have no sum MMA (NOTE [Rounded-P PV row sums in TMEM]).
                                    if const_expr(not self.pv_causal_bf16) or n_block_max - 1 - i < n_block_min_bf16:
                                        self.gemm_p_ones(
                                            pv_ones.fp8, self.ones_tile(pv_ones.acc, stage), stage, True
                                        )
                                self.copy_sf_to_tmem(sf_copies[stage], stage, Ki_index)
                                gemm_Si[stage](tCrB=tSrK[None, None, None, Ki_index])
                            else:
                                gemm_Si[stage](
                                    smem_desc_start_b=sm100_desc.make_smem_desc_start_addr(sK_cur.iterator)
                                )
                            # gemm_Si[stage](tCrB=tSrK[None, None, None, Ki_index])
                            # 3. release S0 / S1
                            pipeline_s_p_o.producer_commit_w_index(stage)
                            # End of GEMM_QK0i (Q0 * Ki -> S0)
                        # 4. release Ki
                        pipeline_kv.consumer_release(mma_kv_consumer_state)
                        mma_kv_consumer_state.advance()
                        if const_expr(self.sf_overlap):
                            sf_overlap_phase ^= 1
                        P_full_O_rescaled_phase ^= 1
                        O_should_accumulate = True
                    # End of seqlen_kv loop

                    # release Q0 & Q1
                    for stage in cutlass.range(self.q_stage):
                        pipeline_q.consumer_release_w_index(stage)

                    # GEMM_PV00 (P0 * V0 -> O0_partial), O0 needs to be accumulated in the seqlen_kv loop
                    # 1. wait for V0
                    pipeline_kv.consumer_wait(mma_kv_consumer_state)
                    for stage in cutlass.range_constexpr(self.q_stage):
                        # 2. acquire corrected Oi_partial and Pi
                        pipeline_s_p_o.producer_acquire_w_index_phase(stage, P_full_O_rescaled_phase)
                        # 3. gemm
                        # sm100_utils.gemm(tiled_mma_pv, tOtO0, tOrP0, tOrVi, zero_init=True)
                        # gemm_Pi[stage](tCrB=tOrVi, sB=sV[None, None, None, Vi_index], zero_init=not O_should_accumulate)
                        self.gemm_pv(
                            gemm_Pi, tiled_mma_pv, tOtO, tOrP, tOrV, sV, pv_sf_copies,
                            pipeline_p_lastsplit, stage, mma_kv_consumer_state,
                            const_expr(self.pv_causal_bf16) and n_block_min >= n_block_min_bf16,
                            not O_should_accumulate, P_full_O_rescaled_phase,
                            tV_bf16=tOrV_bf16, sV_bf16=sV_bf16, ones=pv_ones,
                        )
                        # 4. release accumulated O0_partial
                        # We do need O_full here since for the last tile, by the time the softmax warp
                        # has signaled to the correction warps, the softmax warp has just finished
                        # computing the row sum of the current tile. It does not guarantee that the 1st
                        # tile of the next work tile has been computed yet.
                        pipeline_o_acc.producer_commit_w_index(stage)
                        # End of GEMM_PV00 (P0 * V0 -> O0_partial)
                    P_full_O_rescaled_phase ^= 1
                    # 5. release Vi_end
                    pipeline_kv.consumer_release(mma_kv_consumer_state)
                    mma_kv_consumer_state.advance()
                    # End of GEMM_PV1(i_end) (P1 * Vi_end -> O1)

            # Advance to next tile
            work_tile = tile_scheduler.advance_to_next_work()
        # End of persistent scheduler loop

        # We don't need pipeline_s_p_o.producer_tail() since there's no dangling mbarrier at the end
        # pipeline_s_p_o.producer_acquire_w_index_phase(self.q_stage - 1, P_full_O_rescaled_phase)
        # We don't need pipeline_o_acc.producer_tail() since we don't call
        # pipeline_o_acc.producer_acquire() inside the loop.

    @cute.jit
    def kv_smem_stage(self, sX: cute.Tensor, kv_state: pipeline.PipelineState):
        """K or V smem for the stage kv_state points at."""
        sX_cur = sX[None, None, None, kv_state.index]
        if const_expr(self.uneven_kv_smem):
            sX_cur = self.offset_kv_smem(sX_cur, kv_state.index, kv_state.phase)
        return sX_cur

    @cute.jit
    def mma_ping_pong_qk(
        self,
        gemm_Si: list,
        pipeline_s_p_o: pipeline.PipelineAsync,
        sK_cur: cute.Tensor,
        block_count: Int32,
    ):
        """Issue QK for the block with global count block_count into S slot block_count & 1."""
        if (block_count & 1) == 0:
            gemm_Si[0](smem_desc_start_b=sm100_desc.make_smem_desc_start_addr(sK_cur.iterator))
            pipeline_s_p_o.producer_commit_w_index(0)
        else:
            gemm_Si[1](smem_desc_start_b=sm100_desc.make_smem_desc_start_addr(sK_cur.iterator))
            pipeline_s_p_o.producer_commit_w_index(1)

    @cute.jit
    def mma_ping_pong_pv(
        self,
        gemm_Pi: list,
        pipeline_s_p_o: pipeline.PipelineAsync,
        pipeline_p_lastsplit: pipeline.PipelineAsync,
        pipeline_o_acc: pipeline.PipelineAsync,
        tOrVi: cute.Tensor,
        sV_cur: cute.Tensor,
        O_should_accumulate: Boolean,
        pv_count: Int32,
    ):
        """Issue PV for the block with global count pv_count from P slot pv_count & 1."""
        pv_phase = (pv_count >> 1) & 1
        if (pv_count & 1) == 0:
            pipeline_s_p_o.producer_acquire_w_index_phase(0, pv_phase)
            gemm_Pi[0](
                tCrB=tOrVi,
                sB=sV_cur,
                zero_init=not O_should_accumulate,
                mbar_ptr=pipeline_p_lastsplit.sync_object_full.get_barrier(0) if self.split_P_arrive > 0 else None,
                mbar_phase=pv_phase,
            )
        else:
            pipeline_s_p_o.producer_acquire_w_index_phase(1, pv_phase)
            gemm_Pi[1](
                tCrB=tOrVi,
                sB=sV_cur,
                zero_init=not O_should_accumulate,
                mbar_ptr=pipeline_p_lastsplit.sync_object_full.get_barrier(1) if self.split_P_arrive > 0 else None,
                mbar_phase=pv_phase,
            )
        # QK(i+1) is issued before PV(i), so S(i+1) being ready no longer implies O(i) is done:
        # the correction warps wait on O_full before every O read.
        pipeline_o_acc.producer_commit_w_index(pv_count & 1)

    def _q_block(self, work_m, stage, cta_rank=0):
        return work_q_block(
            work_m, stage, cta_rank, q_stage=self.q_stage, cta_group_size=self.cta_group_size
        )

    # for both softmax0 and softmax1 warp group
    @cute.jit
    def _kv_head_idx(self, head_idx: Int32) -> Int32:
        """Map query-head tile index -> KV-head index (FA3 descale semantics)."""
        if cutlass.const_expr(self.pack_gqa):
            return head_idx
        return head_idx // self.qhead_per_kvhead

    @cute.jit
    def _load_effective_descales(
        self,
        descale_tensors: Optional[DescaleTensors],
        batch_idx: Int32,
        kv_head_idx: Int32,
    ) -> Tuple[Float32, Float32]:
        """Load effective QK and V descales, defaulting unspecified tensors to identity."""
        qk_descale = Float32(1.0)
        v_descale = Float32(1.0)
        if cutlass.const_expr(descale_tensors is not None):
            if cutlass.const_expr(descale_tensors.q_descale is not None):
                qk_descale = qk_descale * Float32(descale_tensors.q_descale[batch_idx, kv_head_idx])
            if cutlass.const_expr(descale_tensors.k_descale is not None):
                qk_descale = qk_descale * Float32(descale_tensors.k_descale[batch_idx, kv_head_idx])
            if cutlass.const_expr(descale_tensors.v_descale is not None):
                v_descale = Float32(descale_tensors.v_descale[batch_idx, kv_head_idx])
        return qk_descale, v_descale

    @cute.jit
    def softmax_loop(
        self,
        stage: int | Int32,
        softmax_scale_log2: Float32,
        softmax_scale: Float32 | None,
        descale_tensors: Optional[DescaleTensors],
        thr_mma_qk: cute.ThrMma,
        tStS: cute.Tensor,  # ((TILE_M, TILE_N), 1, 1, q_stage)
        sScale: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        pipeline_s_p_o: pipeline.PipelineAsync,
        pipeline_p_lastsplit: pipeline.PipelineAsync,
        pipeline_sm_stats: pipeline.PipelineAsync,
        sm_stats_barrier: pipeline.NamedBarrier,
        pipeline_s0_s1_sequence: Optional[pipeline.PipelineAsync],
        pipeline_sf_overlap: pipeline.PipelineAsync | None,
        learnable_sink: Optional[cute.Tensor],
        block_info: BlockInfo,
        num_splits: Int32,
        SeqlenInfoCls: Callable,
        AttentionMaskCls: Callable,
        aux_data: AuxData = AuxData(),
        fastdiv_mods=(None, None),
        head_divmod=None,
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
        tile_scheduler=None,
        tOnes: cute.Tensor | None = None,
    ):
        """Compute softmax on attention scores from QK matrix multiplication.

        This method handles the softmax computation for either the first or second half of the
        attention matrix, depending on the 'stage' parameter. It calculates row-wise maximum
        and sum values needed for stable softmax computation, applies optional masking, and
        transforms raw attention scores into probability distributions.

        The implementation uses specialized memory access patterns and efficient math operations
        for computing exp(x) using exp2 functions. It also coordinates pipeline
        synchronization between MMA, correction, and sequence processing stages.
        """
        tidx = cute.arch.thread_idx()[0] % (
            cute.arch.WARP_SIZE
            # * (len(self.softmax0_warp_ids) if stage == 0 else len(self.softmax1_warp_ids)
            * (len(self.softmax0_warp_ids))
        )
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        aux_tensors = aux_data.tensors

        cta_qk_tiler = (self.mma_tiler_qk[0] // thr_mma_qk.thr_id.shape, self.mma_tiler_qk[1])
        tSAcc = tStS[(None, None), 0, 0, stage]  # (128, 128)
        tStScale = cute.composition(tSAcc, cute.make_layout((self.m_block_size, 1)))
        tScS = thr_mma_qk.partition_C(cute.make_identity_tensor(self.mma_tiler_qk[:2]))
        tScS = tScS[(None, None), 0, 0]  # (128, 128)
        tScScale = cute.composition(tScS, cute.make_layout((self.m_block_size, 1)))

        tmem_load_op = (
            tcgen05.copy.LdRed32x32bOp(tcgen05.copy.Repetition(32))
            if const_expr(self.use_ldred_rowmax)
            else tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32))
        )
        tmem_load_atom = cute.make_copy_atom(tmem_load_op, self.qk_acc_dtype)
        thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tSAcc).get_slice(tidx)
        tStS_t2r = thr_tmem_load.partition_S(tSAcc)  # (((32,32),1),1,4)

        tmem_store_scale_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(1)), Float32
        )
        thr_tmem_store_scale = tcgen05.make_tmem_copy(tmem_store_scale_atom, tStScale).get_slice(
            tidx
        )
        tStScale_r2t = thr_tmem_store_scale.partition_D(tStScale)
        thr_tmem_store, tStP_r2t = self.tmem_p_store(tSAcc, tidx, self.v_dtype)  # (((16,32),1),1,4)
        thr_tmem_store_bf16, tStP_bf16_r2t = (
            self.tmem_p_store(tSAcc, tidx, cutlass.BFloat16) if const_expr(self.pv_causal_bf16)
            else (None, None)
        )

        ones_load = None
        if const_expr(self.pv_ones_step_sum):
            # This stage's per-step sum(P) (stage is a run-time value here).
            tStOnes = self.ones_sum_column(tOnes, stage)
            thr_tmem_load_ones = tcgen05.make_tmem_copy(
                cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(1)), Float32), tStOnes
            ).get_slice(tidx)
            ones_load = OnesLoad(
                thr_tmem_load_ones, thr_tmem_load_ones.partition_S(tStOnes),
                thr_tmem_load_ones.partition_D(tScScale).shape,
            )

        s_p_o_consumer_count = Int32(0)
        sm_stats_producer_phase = Int32(1)
        s0_s1_sequence_phase = Int32(1 if stage == 0 else 0)

        # self.warp_scheduler_barrier_init()

        warp_idx_in_wg = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4

        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            work_m, head_idx, batch_idx, split_idx = work_tile.tile_idx
            kv_head_idx = self._kv_head_idx(head_idx)
            seqlen = SeqlenInfoCls(batch_idx)
            n_block_min, n_block_max = block_info.get_n_block_min_max(
                seqlen, work_m, split_idx=split_idx, num_splits=num_splits,
            )
            # Keep the dynamic num_splits for the block-sparse helpers below.
            num_splits_dyn = num_splits
            if const_expr(self.is_split_kv and block_info.pack_split_idx):
                num_splits_dyn = split_idx >> 16
                split_idx = split_idx & 0xFFFF

            mask = AttentionMaskCls(seqlen)
            shared_mask_kwargs = dict(
                # cta_rank=0: see NOTE [SM100 forward coordinate spaces].
                m_block=self._q_block(work_m, stage),
                thr_mma=thr_mma_qk,
                thr_tmem_load=thr_tmem_load,
                mask_causal=self.is_causal,
                mask_local=self.is_local,
                batch_idx=batch_idx,
                head_idx=head_idx,
                aux_data=aux_data,
                vec_size=self.mask_vec_size,
            )

            # Recompute fastdiv_mods if necessary
            recompute_fastdiv_mods_q = cutlass.const_expr(
                aux_tensors is not None and (seqlen.has_cu_seqlens_q or seqlen.has_seqused_q)
            )
            recompute_fastdiv_mods_k = cutlass.const_expr(
                aux_tensors is not None and (seqlen.has_cu_seqlens_k or seqlen.has_seqused_k)
            )

            if cutlass.const_expr(fastdiv_mods is not None):
                seqlen_q_divmod, seqlen_k_divmod = fastdiv_mods
                fastdiv_mods = (
                    seqlen_q_divmod
                    if not recompute_fastdiv_mods_q
                    else FastDivmodDivisorV2(seqlen.seqlen_q),
                    seqlen_k_divmod
                    if not recompute_fastdiv_mods_k
                    else FastDivmodDivisorV2(seqlen.seqlen_k),
                )

            mask_mod = self.mask_mod if const_expr(self.mask_mod is not None) else None
            mask_fn = partial(
                mask.apply_mask_sm100,
                mask_mod=mask_mod,
                # Sparse traversal overrides this for interior Q tiles.
                check_q_boundary=True,
                fastdiv_mods=fastdiv_mods,
                head_divmod=head_divmod,
                **shared_mask_kwargs,
            )
            if const_expr(self.use_block_sparsity):
                #  Full blocks dont need mask_mod
                mask_fn_none = partial(
                    mask.apply_mask_sm100,
                    mask_mod=None,
                    fastdiv_mods=fastdiv_mods,
                    head_divmod=head_divmod,
                    **shared_mask_kwargs,
                )
            else:
                mask_fn_none = None

            qk_descale, _ = self._load_effective_descales(descale_tensors, batch_idx, kv_head_idx)

            # See Note [Low Precision Scaling]
            max_offset = 8 if cutlass.const_expr(self.v_dtype.width == 8) else 0
            if const_expr(self.score_mod is None):
                softmax_scale_log2_eff = softmax_scale_log2 * qk_descale
                softmax_scale_eff = None
            else:
                softmax_scale_log2_eff = softmax_scale_log2
                softmax_scale_eff = softmax_scale * qk_descale

            rescale_threshold = 8.0 if const_expr(self.v_dtype.width == 16) else 0.0
            # See Note [Low Precision Scaling]
            assert max_offset + rescale_threshold < _LOG2_DTYPE_MAX[self.v_dtype], (
                f"max_offset ({max_offset}) + rescale_threshold ({rescale_threshold}) must stay "
                f"below log2(max {self.v_dtype} value) to avoid saturating P"
            )
            softmax = SoftmaxSm100.create(
                softmax_scale_log2_eff,
                rescale_threshold=rescale_threshold,
                softmax_scale=softmax_scale_eff,
                max_offset=max_offset,
                track_unquantized_sum=self.track_unquantized_sum,
            )
            softmax.reset()
            delayed_sum = None
            if const_expr(self.pv_ones_step_sum):
                # (pending, scale): a step whose sum comes from the ones MMA adds it one step later.
                ones_pend = cute.make_rmem_tensor(2, Float32)
                ones_pend[0] = Float32(0.0)
                ones_pend[1] = Float32(1.0)
                delayed_sum = DelayedRowSum(ones_load, ones_pend)

            if const_expr(self.use_block_sparsity):
                tile_block_count = get_total_block_count(
                    blocksparse_tensors,
                    batch_idx,
                    head_idx,
                    work_m,
                    split_idx,
                    num_splits_dyn,
                    self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
                    self.q_subtile_factor,
                    seqlen_info=seqlen,
                    kv_subtile_factor=self.kv_subtile_factor,
                )
                has_work = tile_block_count > Int32(0)
            else:
                tile_block_count = n_block_max - n_block_min
                has_work = self.process_work_tile(block_info, seqlen, n_block_min, n_block_max)

            softmax_step = partial(
                self.softmax_step,
                softmax=softmax,
                thr_mma_qk=thr_mma_qk,
                pipeline_s_p_o=pipeline_s_p_o,
                pipeline_p_lastsplit=pipeline_p_lastsplit,
                pipeline_sm_stats=pipeline_sm_stats,
                sm_stats_barrier=sm_stats_barrier,
                pipeline_s0_s1_sequence=pipeline_s0_s1_sequence,
                pipeline_sf_overlap=pipeline_sf_overlap,
                thr_tmem_load=thr_tmem_load,
                thr_tmem_store=thr_tmem_store,
                thr_tmem_store_scale=thr_tmem_store_scale,
                tStS_t2r=tStS_t2r,
                tStScale_r2t=tStScale_r2t,
                tStP_r2t=tStP_r2t,
                sScale=sScale,
                stage=stage,
                batch_idx=batch_idx,
                head_idx=head_idx,
                m_block=self._q_block(work_m, stage),
                seqlen=seqlen,
                aux_data=aux_data,
                head_divmod=head_divmod,
                delayed_sum=delayed_sum,
                n_block_min=n_block_min,
            )

            softmax_step_masked = softmax_step
            if const_expr(self.pv_causal_bf16):
                softmax_step_masked = partial(
                    softmax_step, p_dtype=cutlass.BFloat16,
                    thr_tmem_store=thr_tmem_store_bf16, tStP_r2t=tStP_bf16_r2t,
                )

            if const_expr(not self.use_s_ping_pong):
                if const_expr(self.use_block_sparsity) or has_work:
                    pipeline_sm_stats.producer_acquire_w_index_phase(stage, sm_stats_producer_phase)
                    sm_stats_producer_phase ^= 1

            # Block sparse or dense iteration
            if const_expr(self.use_block_sparsity):
                # When aux_tensors exist, Q indices beyond seqlen_q must be bounded to avoid
                # OOB aux_tensor access. Only edge tiles (where m_tile_end > seqlen_q) need this.
                if const_expr(aux_tensors is not None):
                    m_tile_end = (self._q_block(work_m, stage) + self.cta_group_size) * self.m_block_size
                    seqlen_q_packed = (
                        seqlen.seqlen_q * self.qhead_per_kvhead
                        if const_expr(self.pack_gqa)
                        else seqlen.seqlen_q
                    )
                    check_m_boundary = m_tile_end > seqlen_q_packed
                else:
                    check_m_boundary = False
                (
                    s_p_o_consumer_count,
                    sm_stats_producer_phase,
                    s0_s1_sequence_phase,
                    empty_tile,
                ) = softmax_block_sparse_sm100(
                    blocksparse_tensors,
                    batch_idx,
                    head_idx,
                    work_m,
                    seqlen,
                    split_idx,
                    num_splits_dyn,
                    softmax_step,
                    mask_fn,
                    mask_fn_none,
                    s_p_o_consumer_count,
                    sm_stats_producer_phase,
                    s0_s1_sequence_phase,
                    pipeline_sm_stats,
                    sm_stats_barrier,
                    self.q_stage,
                    Int32(stage),
                    check_m_boundary,
                    self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
                    self.q_subtile_factor,
                    self.kv_subtile_factor,
                )
                if not empty_tile:
                    sScale[tidx + stage * self.m_block_size] = softmax.row_sum[0]
                    if const_expr(mLSE is not None or learnable_sink is not None):
                        sScale[
                            tidx + stage * self.m_block_size + self.q_stage * self.m_block_size
                        ] = softmax.row_max[0]
                    # if tidx == 0:
                    #     cute.printf("softmax row sum stage %d: %f, row_max = %f\n", stage, softmax.row_sum[0], softmax.row_max[0])
                    # See block_sparse_utils.py NOTE [SM100 block-sparse empty tiles: mbarrier contract].
                    # pipeline_sm_stats.producer_commit_w_index(stage)
                    sm_stats_barrier.arrive_w_index(index=stage * 4 + warp_idx)
                    # if tidx == 0: cute.printf("softmax row sum stage %d: %f\n", stage, softmax.row_sum[0])
            else:
                if has_work:
                    s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase = softmax_step_masked(
                        s_p_o_consumer_count,
                        sm_stats_producer_phase,
                        s0_s1_sequence_phase,
                        n_block_max - 1,
                        is_first=True,
                        mask_fn=partial(mask_fn, mask_seqlen=True),
                    )
                    n_block_max -= 1
                    # Next couple of iterations with causal masking
                    if const_expr(self.is_causal or self.is_local):
                        n_block_min_causal_local_mask = block_info.get_n_block_min_causal_local_mask(
                            seqlen, work_m, n_block_min
                        )
                        for n_tile in cutlass.range(n_block_max - n_block_min_causal_local_mask, unroll=1):
                            n_block = n_block_max - 1 - n_tile
                            s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase = (
                                softmax_step_masked(
                                    s_p_o_consumer_count,
                                    sm_stats_producer_phase,
                                    s0_s1_sequence_phase,
                                    n_block,
                                    mask_fn=partial(mask_fn, mask_seqlen=False),
                                )
                            )
                        n_block_max = cutlass.min(n_block_max, n_block_min_causal_local_mask)
                    # The remaining iterations have no masking (but may still need mask_mod)
                    n_block_min_before_local_mask = block_info.get_n_block_min_before_local_mask(
                        seqlen, work_m, n_block_min
                    )
                    n_unmasked = n_block_max - n_block_min_before_local_mask
                    if const_expr(self.pv_ones_step_sum):
                        # Peel the tile's last step (it sums its own P): a runtime last-step
                        # branch in the loop body is measurably slower.
                        n_unmasked -= 1
                    for n_tile in cutlass.range(n_unmasked, unroll=1):
                        n_block = n_block_max - n_tile - 1
                        if const_expr(self.pv_ones_step_sum):
                            s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase = softmax_step(
                                s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase, n_block,
                                tile_last=False,
                            )
                        elif const_expr(self.mask_mod is not None):
                            s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase = softmax_step(
                                s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase, n_block,
                                mask_fn=partial(mask_fn, mask_seqlen=False),
                            )
                        else:
                            s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase = softmax_step(
                                s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase, n_block,
                            )
                    if const_expr(self.pv_ones_step_sum):
                        if n_unmasked >= 0:
                            s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase = softmax_step(
                                s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase,
                                n_block_max - n_unmasked - 1, tile_last=True,
                            )
                    # Separate iterations with local masking on the left
                    if const_expr(self.is_local and block_info.window_size_left is not None):
                        n_block_max = cutlass.min(n_block_max, n_block_min_before_local_mask)
                        for n_tile in cutlass.range(0, n_block_max - n_block_min, unroll=1):
                            n_block = n_block_max - 1 - n_tile
                            s_p_o_consumer_count, sm_stats_producer_phase, s0_s1_sequence_phase = (
                                softmax_step(
                                    s_p_o_consumer_count,
                                    sm_stats_producer_phase,
                                    s0_s1_sequence_phase,
                                    n_block,
                                    mask_fn=partial(mask_fn, mask_seqlen=False),
                                )
                            )
                            # Now that we no longer already have the 1st iteration, need mask_seqlen=True here

                    # Dense path always writes scale / signals
                    if const_expr(self.use_s_ping_pong):
                        sm_stats_index = (s_p_o_consumer_count - 1) & 1
                    else:
                        sm_stats_index = stage
                    sScale[tidx + sm_stats_index * self.m_block_size] = softmax.row_sum[0]
                    if const_expr(self.num_stats == 3):
                        sScale[tidx + (stage + 2 * self.q_stage) * self.m_block_size] = softmax.row_sum_unquantized[0]
                    if const_expr(mLSE is not None or learnable_sink is not None):
                        sScale[
                            tidx + sm_stats_index * self.m_block_size + self.s_p_o_stage * self.m_block_size
                        ] = softmax.row_max[0]
                    self.sm_stats_commit(pipeline_sm_stats, sm_stats_barrier, sm_stats_index, warp_idx)

            # # Write LSE to gmem
            # if const_expr(mLSE is not None):
            #     acc_O_mn_row_is_zero_or_nan = softmax.row_sum[0] == 0.0 or softmax.row_sum[0] != softmax.row_sum[0]
            #     scale = (
            #         cute.arch.rcp_approx(softmax.row_sum[0] if not acc_O_mn_row_is_zero_or_nan else 1.0)
            #     )
            #     LN2 = math.log(2.0)
            #     lse = (
            #         (softmax.row_max[0] * softmax.scale_log2 + cute.math.log2(softmax.row_sum[0], fastmath=True)) * LN2
            #         if not acc_O_mn_row_is_zero_or_nan else -Float32.inf
            #     )
            #     if const_expr(not seqlen.has_cu_seqlens_q):
            #         mLSE_cur = mLSE[None, head_idx, batch_idx]
            #     else:
            #         mLSE_cur = cute.domain_offset((seqlen.offset_q,), mLSE[None, head_idx])
            #     gLSE = cute.local_tile(mLSE_cur, (self.m_block_size,), (work_m * 2 + stage,))
            #     if tidx < seqlen.seqlen_q - (work_m * 2 + stage) * self.m_block_size:
            #         gLSE[tidx] = lse

            # Advance to next tile
            work_tile = tile_scheduler.advance_to_next_work()
        # End of persistent scheduler loop

        # This is equivalent to pipeline_sm_stats.producer_tail
        if const_expr(self.use_s_ping_pong):
            pipeline_sm_stats.producer_acquire_w_index_phase(
                s_p_o_consumer_count & 1, 1 ^ ((s_p_o_consumer_count >> 1) & 1)
            )
        else:
            pipeline_sm_stats.producer_acquire_w_index_phase(stage, sm_stats_producer_phase)
        # This is equivalent to pipeline_s0_s1.producer_tail
        if const_expr(self.s0_s1_barrier):
            if stage == 0:
                pipeline_s0_s1_sequence.sync_object_full.wait(stage, s0_s1_sequence_phase)

    @cute.jit
    def softmax_step(
        self,
        s_p_o_consumer_count: Int32,
        sm_stats_producer_phase: Int32,
        s0_s1_sequence_phase: Int32,
        n_block: Int32,
        softmax: SoftmaxSm100,
        thr_mma_qk: cute.ThrMma,
        pipeline_s_p_o: pipeline.PipelineAsync,
        pipeline_p_lastsplit: pipeline.PipelineAsync,
        pipeline_sm_stats: pipeline.PipelineAsync,
        sm_stats_barrier: pipeline.NamedBarrier,
        pipeline_s0_s1_sequence: Optional[pipeline.PipelineAsync],
        pipeline_sf_overlap: pipeline.PipelineAsync | None,
        thr_tmem_load: cute.CopyAtom,
        thr_tmem_store: cute.CopyAtom,
        thr_tmem_store_scale: cute.CopyAtom,
        tStS_t2r: cute.Tensor,
        tStScale_r2t: cute.Tensor,
        tStP_r2t: cute.Tensor,
        sScale: cute.Tensor,
        stage: int | Int32,
        batch_idx: Int32,
        head_idx: Int32,
        m_block: Int32,
        seqlen,
        aux_data: AuxData = AuxData(),
        head_divmod=None,
        mask_fn: Optional[Callable] = None,
        is_first: bool = False,
        p_dtype: cutlass.Constexpr = None,
        delayed_sum: DelayedRowSum | None = None,
        n_block_min: Int32 | None = None,
        tile_last: cutlass.Constexpr[bool | None] = None,
    ) -> Tuple[cute.Int32, cute.Int32, cute.Int32]:
        """Update online-softmax statistics and publish P for one KV block.

        mask_fn=None permits the tcgen05.ld.red maximum when enabled.
        s_p_o_consumer_count is the block count with S ping-pong, otherwise the S phase.
        tile_last (pv_ones_step_sum): this block is the tile's last, so its softmax sums its own
        P; None decides at run time from n_block == n_block_min.
        """
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        p_dtype = self.v_dtype if const_expr(p_dtype is None) else p_dtype
        tilePlikeFP32 = self.mma_tiler_qk[1] // Float32.width * p_dtype.width
        tScS = thr_mma_qk.partition_C(cute.make_identity_tensor(self.mma_tiler_qk[:2]))
        tScS = tScS[(None, None), 0, 0]  # (128, 128)
        # tScScale = cute.composition(tScS, cute.make_layout((self.m_block_size, 1)))
        cta_qk_tiler = (self.mma_tiler_qk[0] // thr_mma_qk.thr_id.shape, self.mma_tiler_qk[1])
        tScS_shape = cta_qk_tiler  # (128, 128)
        tScP_shape = (tScS_shape[0], tilePlikeFP32)  # (128, 64)

        # Wait for Si
        if const_expr(self.use_s_ping_pong):
            s_p_o_index = s_p_o_consumer_count & 1
            s_p_o_phase = (s_p_o_consumer_count >> 1) & 1
            pipeline_s_p_o.consumer_wait_w_index_phase(s_p_o_index, s_p_o_phase)
            tmem_s_p_offset = s_p_o_index * self.n_block_size
            tStS_t2r = cute.make_tensor(tStS_t2r.iterator + tmem_s_p_offset, tStS_t2r.layout)
            tStP_r2t = cute.make_tensor(tStP_r2t.iterator + tmem_s_p_offset, tStP_r2t.layout)
        else:
            s_p_o_index = stage
            pipeline_s_p_o.consumer_wait_w_index_phase(stage, s_p_o_consumer_count)
        tSrS_t2r = cute.make_rmem_tensor(thr_tmem_load.partition_D(tScS).shape, self.qk_acc_dtype)
        hw_row_max = Float32(-Float32.inf)
        if const_expr(self.use_ldred_rowmax):
            # ld.red returns each x32 tile's max in an extra register.
            tSrS_red = cute.make_rmem_tensor(((1, 1), *tSrS_t2r.shape[1:]), self.qk_acc_dtype)
            cute.copy(thr_tmem_load, tStS_t2r, (tSrS_t2r, tSrS_red))
            for i in cutlass.range_constexpr(cute.size(tSrS_red.shape)):
                hw_row_max = cute.arch.fmax(hw_row_max, tSrS_red[i])
        else:
            cute.copy(thr_tmem_load, tStS_t2r, tSrS_t2r)
        tSrOnes = None
        if const_expr(self.pv_ones_step_sum and not is_first and p_dtype.width == 8):
            # The previous step's sum(P), valid iff pending. Read before the sf_overlap release
            # below, which lets the other stage's next QK overwrite these columns.
            ones_load = delayed_sum.load
            tStOnes = ones_load.src
            if const_expr(self.pv_causal_bf16):
                # After the BF16 band nothing is pending, and the other stage may still write P
                # here. The discarded read is harmless, but we guard it regardless: read this
                # stage's own S columns (a branch was slower). NOTE [Rounded-P PV row sums in TMEM].
                idle = Int32(delayed_sum.pending[0] == Float32(0.0))
                tStOnes = cute.make_tensor(
                    tStOnes.iterator + idle * (2 * stage - 1) * self.tmem_ones_stages[1], tStOnes.layout
                )
            tSrOnes = cute.make_rmem_tensor(ones_load.dst_shape, Float32)
            cute.copy(ones_load.thr_copy, tStOnes, tSrOnes)
        if const_expr(self.sf_overlap):
            # All lanes must finish the asynchronous S load before tcgen05.cp can reuse it.
            cute.arch.fence_view_async_tmem_load()
            pipeline_sf_overlap.consumer_release_w_index(1 - stage)
        # tSrS_t2r = copy_utils.load_t2r(thr_tmem_load, tScS_shape, tStS_t2r)
        # A dummy tile advances the pipeline but has no valid auxiliary callback indices.
        # Block-sparse kernels clamp empty sequences to 0 blocks in get_curr_blocksparse_tensors
        # across all warp groups, avoiding an inner-loop scf.if that spills tSrS_t2r.
        check_empty = const_expr(
            aux_data.tensors is not None
            and (self.score_mod is not None or self.mask_mod is not None)
            and not self.use_block_sparsity
            and is_first
            and not self.is_split_kv
        )
        valid = (n_block >= 0 and seqlen.seqlen_q > 0 and seqlen.seqlen_k > 0) if check_empty else True
        if const_expr(self.mask_mod is None) or valid:
            if const_expr(self.score_mod is not None):
                self.apply_score_mod(
                    tSrS_t2r,
                    thr_tmem_load,
                    thr_mma_qk,
                    batch_idx,
                    head_idx,
                    m_block,
                    n_block,
                    softmax,
                    seqlen,
                    aux_data,
                    head_divmod,
                    valid=valid if const_expr(self.mask_mod is None) else True,
                )
            if const_expr(mask_fn is not None):
                mask_fn(tSrS_t2r, n_block=n_block)
        else:
            tSrS_t2r.fill(-Float32.inf)
        # Masked iterations reduce over post-mask values in software.
        if const_expr(self.use_ldred_rowmax and mask_fn is None):
            row_max, acc_scale = softmax.update_row_max_precomputed(hw_row_max, is_first)
        else:
            row_max, acc_scale = softmax.update_row_max(tSrS_t2r.load(), is_first)

        if const_expr(self.use_s_ping_pong):
            sm_stats_index = (s_p_o_consumer_count - 1) & 1
        else:
            sm_stats_index = s_p_o_index
        if const_expr(not is_first):
            thread_idx = thr_tmem_load.thr_idx
            sScale[thread_idx + sm_stats_index * self.m_block_size] = acc_scale
        # Publish the rescale factor; the first signal requires no correction.
        if const_expr(not self.use_s_ping_pong or not is_first):
            self.sm_stats_commit(pipeline_sm_stats, sm_stats_barrier, sm_stats_index, warp_idx)
        if const_expr(self.sm_stats_early and not is_first):
            # Non-first blocks have 0 <= n_block < 2**30; the shift supplies an opaque zero.
            row_max = utils.order_after(row_max, acc_scale, n_block >> 30)

        # if thread_idx == 0 and stage == 0: cute.print_tensor(tSrS_t2r)
        softmax.scale_subtract_rowmax(tSrS_t2r, row_max)
        # Sequence barrier wait
        if const_expr(self.s0_s1_barrier):
            pipeline_s0_s1_sequence.sync_object_full.wait(stage, s0_s1_sequence_phase)
        tSrP_r2t_f32 = cute.make_rmem_tensor(
            thr_tmem_store.partition_S(cute.make_identity_tensor(tScP_shape)).shape, Float32
        )
        tSrP_r2t = cute.make_tensor(
            cute.recast_ptr(tSrP_r2t_f32.iterator, dtype=p_dtype), tSrS_t2r.layout
        )
        unquantized_sum_init = None
        if const_expr(self.track_unquantized_sum):
            unquantized_sum_init = Float32(0.0)
            if const_expr(not is_first):
                unquantized_sum_init = softmax.row_sum_unquantized[0] * acc_scale
        # softmax.scale_apply_exp2_convert(tSrS_t2r, row_max, tSrP_r2t)
        softmax.apply_exp2_convert(
            tSrS_t2r,
            tSrP_r2t,
            ex2_emu_freq=self.ex2_emu_freq
            if const_expr(
                mask_fn is None
                and not (self.use_block_sparsity and aux_data.tensors is not None)
            )
            else 0,
            ex2_emu_start_frg=self.ex2_emu_start_frg,
            unquantized_sum_init=unquantized_sum_init,
        )
        # Sequence barrier arrive
        if const_expr(self.s0_s1_barrier):
            pipeline_s0_s1_sequence.sync_object_full.arrive(1 - stage, dst=None)
        # print(tSrP_r2t_f32, tStP_r2t)
        # cute.copy(thr_tmem_store, tSrP_r2t_f32, tStP_r2t)
        for i in cutlass.range_constexpr(cute.size(tStP_r2t.shape[2])):
            cute.copy(thr_tmem_store, tSrP_r2t_f32[None, None, i], tStP_r2t[None, None, i])
            if const_expr(self.split_P_arrive > 0):
                split_P_arrive_idx = cute.size(tStP_r2t.shape[2]) * self.split_P_arrive // self.n_block_size
                if const_expr(i + 1 == split_P_arrive_idx):
                    # Notify mma warp that the 1st half of P is ready
                    cute.arch.fence_view_async_tmem_store()
                    pipeline_s_p_o.consumer_release_w_index(s_p_o_index)
        # Notify mma warp that the 2nd half of P is ready
        cute.arch.fence_view_async_tmem_store()
        if const_expr(self.split_P_arrive > 0):
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pipeline_p_lastsplit.producer_commit_w_index(s_p_o_index)
        else:
            pipeline_s_p_o.consumer_release_w_index(s_p_o_index)
        if const_expr(self.use_s_ping_pong):
            pipeline_sm_stats.producer_acquire_w_index_phase(
                s_p_o_consumer_count & 1, 1 ^ ((s_p_o_consumer_count >> 1) & 1)
            )
        else:
            pipeline_sm_stats.producer_acquire_w_index_phase(stage, sm_stats_producer_phase)
        if const_expr(self.pv_fp32_normalizer):
            # O and LSE share the FP32 sum reduced per fragment in apply_exp2_convert.
            softmax.row_sum[0] = softmax.row_sum_unquantized[0]
        elif const_expr(self.pv_ones_acc_sum):
            pass  # The correction warps read the tensor-core sum of the quantized P.
        elif const_expr(self.pv_ones_step_sum and p_dtype.width == 8):
            # row_sum = row_sum * acc_scale + sum(P), as update_row_sum_quantized_streaming, but one
            # step late when the ones MMA supplies sum(P) (NOTE [Rounded-P PV row sums in TMEM]).
            # BF16 diagonal steps precede every E4M3 step and keep the software sum (next branch).
            ones_pend = delayed_sum.pending
            if const_expr(is_first):
                softmax.row_sum[0] = Float32(0.0)
            else:
                if ones_pend[0] != Float32(0.0):
                    softmax.row_sum[0] = softmax.row_sum[0] * ones_pend[1] + tSrOnes[0]
            # The tile's last PV has no ones MMA, so that step sums its own P.
            sums_own_p = n_block == n_block_min if const_expr(tile_last is None) else tile_last
            if sums_own_p:
                ones_pend[0] = Float32(0.0)
                ones_pend[1] = Float32(1.0)
                softmax.update_row_sum_quantized_streaming(tSrP_r2t_f32, p_dtype, acc_scale, False)
            else:
                ones_pend[0] = Float32(1.0)
                ones_pend[1] = acc_scale
        elif const_expr(self.pv_blockscaled):
            softmax.update_row_sum_quantized_streaming(tSrP_r2t_f32, p_dtype, acc_scale, is_first)
        else:
            softmax.update_row_sum(tSrS_t2r.load(), acc_scale, is_first)
        # acc_scale = cute.math.exp2(acc_scale_, fastmath=True)
        if const_expr(self.use_s_ping_pong):
            return s_p_o_consumer_count + 1, sm_stats_producer_phase, s0_s1_sequence_phase ^ 1
        return s_p_o_consumer_count ^ 1, sm_stats_producer_phase ^ 1, s0_s1_sequence_phase ^ 1

    @cute.jit
    def correction_loop(
        self,
        thr_mma_qk: cute.ThrMma,
        thr_mma_pv: cute.ThrMma,
        tStS: cute.Tensor,
        tOtO: cute.Tensor,
        sScale: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        sO: cute.Tensor,
        pipeline_s_p_o: pipeline.PipelineAsync,
        pipeline_o_acc: pipeline.PipelineAsync,
        pipeline_sm_stats: pipeline.PipelineAsync,
        sm_stats_barrier: pipeline.NamedBarrier,
        pipeline_o_epi: pipeline.PipelineAsync,
        pipeline_load_epi: Optional[pipeline.PipelineAsync],
        learnable_sink: Optional[cute.Tensor],
        descale_tensors: Optional[DescaleTensors],
        gmem_tiled_copy_O: cute.TiledCopy,
        tma_atom_O: cute.CopyAtom,
        softmax_scale_log2: Float32,
        block_info: BlockInfo,
        num_splits: Int32,
        SeqlenInfoCls: Callable,
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
        tile_scheduler=None,
        mO_gmem: Optional[cute.Tensor] = None,
        tOnes: cute.Tensor | None = None,
    ):
        tidx = cute.arch.thread_idx()[0] % (cute.arch.WARP_SIZE * len(self.correction_warp_ids))
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4
        mma_tile_coord_v = thr_mma_qk.thr_idx

        tScS = thr_mma_qk.partition_C(cute.make_identity_tensor(self.mma_tiler_qk[:2]))
        tStScale_layout = cute.composition(tStS.layout, cute.make_layout((self.m_block_size, 1)))
        tStScales = tuple(
            cute.make_tensor(tStS.iterator + self.tmem_vec_offset[stage], tStScale_layout)
            for stage in range(self.q_stage)
        )
        tScScale = cute.composition(tScS, cute.make_layout((self.m_block_size, 1)))
        tmem_load_v_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(1)), self.qk_acc_dtype
        )
        thr_tmem_load_vec = tcgen05.make_tmem_copy(tmem_load_v_atom, tStScales[0]).get_slice(tidx)

        tStScales_t2r = [thr_tmem_load_vec.partition_S(tStScales[stage]) for stage in range(self.q_stage)]
        tSrScale_t2r_shape = thr_tmem_load_vec.partition_D(tScScale).shape
        tStOnes_t2r, tStOnes_r2t, thr_tmem_store_vec = None, None, None
        if const_expr(self.pv_ones_acc_sum):
            # This thread's running row sum of P (NOTE [Rounded-P PV row sums in TMEM]).
            tStOnes = [self.ones_sum_column(tOnes, stage) for stage in range(self.q_stage)]
            tmem_store_v_atom = cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(1)), self.qk_acc_dtype
            )
            thr_tmem_store_vec = tcgen05.make_tmem_copy(tmem_store_v_atom, tStOnes[0]).get_slice(tidx)
            tStOnes_t2r = [thr_tmem_load_vec.partition_S(t) for t in tStOnes]
            tStOnes_r2t = [thr_tmem_store_vec.partition_D(t) for t in tStOnes]

        # First iter: no correction is required
        # Notify mma warp that O has been rescaled
        for stage in cutlass.range(self.q_stage):
            pipeline_s_p_o.consumer_release_w_index(stage)

        sm_stats_consumer_phase = Int32(0)
        o_corr_consumer_phase = Int32(0)
        corr_epi_producer_phase = Int32(1)
        if const_expr(self.use_s_ping_pong):
            o_acc_consumer_count = Int32(0)
        load_epi_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, 1
        )

        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            work_m, head_idx, batch_idx, split_idx = work_tile.tile_idx
            kv_head_idx = self._kv_head_idx(head_idx)
            qk_descale, v_descale = self._load_effective_descales(descale_tensors, batch_idx, kv_head_idx)
            if const_expr(self.score_mod is None):
                softmax_scale_log2_eff = softmax_scale_log2 * qk_descale
            else:
                softmax_scale_log2_eff = softmax_scale_log2

            # Must match the softmax warp's max_offset; max_offset_scale = 2^max_offset.
            max_offset = Float32(8.0) if cutlass.const_expr(self.v_dtype.width == 8) else Float32(0.0)
            max_offset_scale = (
                Float32(256.0) if cutlass.const_expr(self.v_dtype.width == 8) else Float32(1.0)
            )
            seqlen = SeqlenInfoCls(batch_idx)
            n_block_min, n_block_max = block_info.get_n_block_min_max(
                seqlen, work_m, split_idx=split_idx, num_splits=num_splits,
            )
            # Keep the dynamic num_splits for the block-sparse helper below.
            num_splits_dyn = num_splits
            if const_expr(self.is_split_kv and block_info.pack_split_idx):
                num_splits_dyn = split_idx >> 16
                split_idx = split_idx & 0xFFFF

            if const_expr(self.is_split_kv):
                mO_cur = seqlen.offset_batch_Q(mO, batch_idx, dim=3)[None, None, head_idx, split_idx]
            else:
                mO_cur = seqlen.offset_batch_Q(mO, batch_idx, dim=3)[None, None, head_idx]
            gO = None
            if const_expr(self.use_tma_O or not self.pack_gqa):
                tiler_gO = ((self.mma_tiler_pv[0] * self.q_stage), self.epi_head_dim_v)
                gO = cute.local_tile(mO_cur, tiler_gO, (work_m, 0))  # (128 * 2, 128)
                gO = layout_utils.select(
                    cute.flat_divide(gO, (self.mma_tiler_pv[0],)), mode=[0, 2, 1]
                )  # (128, 128, 2)
                gO = cute.flat_divide(gO, (self.mma_tiler_pv[0] // self.cta_group_size,))[None, mma_tile_coord_v, None, None]

            # Default LSE to -inf for invalid split_idx tiles
            stats = [(0.0, -Float32.inf if const_expr(mLSE is not None or learnable_sink is not None) else None, True)] * self.q_stage

            if const_expr(self.use_block_sparsity):
                total_block_count = get_total_block_count(
                    blocksparse_tensors,
                    batch_idx,
                    head_idx,
                    work_m,
                    split_idx,
                    num_splits_dyn,
                    self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
                    self.q_subtile_factor,
                    seqlen_info=seqlen,
                    kv_subtile_factor=self.kv_subtile_factor,
                )
                has_work = total_block_count > Int32(0)
            else:
                total_block_count = n_block_max - n_block_min
                has_work = self.process_work_tile(block_info, seqlen, n_block_min, n_block_max)

            if has_work:
                # Ignore first signal from softmax as no correction is required
                if const_expr(not self.use_s_ping_pong):
                    for stage in cutlass.range_constexpr(self.q_stage):
                        self.sm_stats_wait(
                            pipeline_sm_stats, sm_stats_barrier, stage, sm_stats_consumer_phase, warp_idx
                        )
                        # See NOTE [softmax stats release order]: cross-stage holds slot 1 until
                        # after the next O0 rescale.
                        if const_expr(stage == 0 or not self.sm_stats_cross_stage):
                            pipeline_sm_stats.consumer_release_w_index(stage)
                sm_stats_consumer_phase ^= 1

                tSrScale_t2r = cute.make_rmem_tensor(tSrScale_t2r_shape, Float32)
                for i in cutlass.range(total_block_count - 1, unroll=1):
                    for stage in cutlass.range_constexpr(self.q_stage):
                        if const_expr(self.use_s_ping_pong):
                            sm_stats_index = o_acc_consumer_count & 1
                        else:
                            sm_stats_index = stage
                        # wait for S0 / S1
                        self.sm_stats_wait(
                            pipeline_sm_stats, sm_stats_barrier, sm_stats_index, sm_stats_consumer_phase,
                            warp_idx,
                        )
                        scale = sScale[tidx + sm_stats_index * self.m_block_size]
                        # Same-stage frees the slot once this thread has loaded its scale; see
                        # NOTE [softmax stats release order].
                        if const_expr(not self.use_s_ping_pong and not self.sm_stats_cross_stage):
                            pipeline_sm_stats.consumer_release_w_index(stage)
                        should_rescale = cute.arch.vote_ballot_sync(scale < 1.0) != 0
                        # should_rescale = True
                        # if tidx == 0: cute.printf("Correction scale i = %d, for stage %d: %f, should_rescale = %d\n", i, stage, scale, should_rescale)
                        # Don't need O_full anymore, since by the time softmax has signaled the correction
                        # warps, S_i must have been done, so O_i-1 must have been done as well.
                        # pipeline_o_acc.consumer_wait_w_index_phase(stage, o_corr_consumer_phase)
                        if should_rescale:
                            if const_expr(self.use_s_ping_pong):
                                # Ping-pong issues QK(i+1) before PV(i), so S_i+1 does not imply O_i is done
                                pipeline_o_acc.consumer_wait_w_index_phase(
                                    o_acc_consumer_count & 1, (o_acc_consumer_count >> 1) & 1
                                )
                            self.correction_rescale(thr_mma_pv, tOtO[None, None, None, stage], tidx, scale)
                            if const_expr(self.pv_ones_acc_sum):
                                # The P row sum accumulates like O, so it takes the same rescale
                                # (NOTE [Rounded-P PV row sums in TMEM]).
                                tSrOnes = cute.make_rmem_tensor(tSrScale_t2r_shape, Float32)
                                cute.copy(thr_tmem_load_vec, tStOnes_t2r[stage], tSrOnes)
                                tSrOnes[0] = tSrOnes[0] * scale
                                cute.copy(thr_tmem_store_vec, tSrOnes, tStOnes_r2t[stage])
                                cute.arch.fence_view_async_tmem_store()
                        # Notify mma warp that O has been rescaled
                        if const_expr(self.use_s_ping_pong):
                            pipeline_s_p_o.consumer_release_w_index((o_acc_consumer_count + 1) & 1)
                            pipeline_sm_stats.consumer_release_w_index(sm_stats_index)
                            o_acc_consumer_count += 1
                        else:
                            pipeline_s_p_o.consumer_release_w_index(stage)
                            if const_expr(self.sm_stats_cross_stage):
                                pipeline_sm_stats.consumer_release_w_index(self.q_stage - 1 - stage)
                    sm_stats_consumer_phase ^= 1
                    # o_corr_consumer_phase ^= 1
                if const_expr(self.q_stage == 2 and self.sm_stats_cross_stage):
                    # See NOTE [softmax stats release order]: the last stage-1 slot read above.
                    pipeline_sm_stats.consumer_release_w_index(1)
                # End of seqlen_corr_loop_steps

                # Even in the case of self.overlap_sO_sQ, we can write to stage 0 of sO without
                # additional sync because the MMA in the top half must have been done.
                # Similarly we can write to stage 1 of sO without additional sync.
                learnable_sink_val = [None] * self.q_stage
                if const_expr(learnable_sink is not None):
                    if const_expr(not self.pack_gqa):
                        learnable_sink_val = [Float32(learnable_sink[head_idx])] * self.q_stage
                    else:  # Each thread might have a different sink value due to different q_head
                        for stage in cutlass.range_constexpr(self.q_stage):
                            packed_row = (
                                self._q_block(work_m, stage, mma_tile_coord_v) * self.m_block_size + tidx
                            )
                            learnable_sink_val[stage] = load_learnable_sink(
                                learnable_sink, head_idx, packed_row, self.qhead_per_kvhead, self.pack_gqa
                            )
                for stage in cutlass.range_constexpr(self.q_stage):
                    if const_expr(self.use_s_ping_pong):
                        sm_stats_index = o_acc_consumer_count & 1
                    else:
                        sm_stats_index = stage
                    self.sm_stats_wait(
                        pipeline_sm_stats, sm_stats_barrier, sm_stats_index, sm_stats_consumer_phase,
                        warp_idx,
                    )
                    row_sum = sScale[tidx + sm_stats_index * self.m_block_size]
                    if const_expr(mLSE is not None or learnable_sink is not None):
                        row_max = sScale[tidx + sm_stats_index * self.m_block_size + self.s_p_o_stage * self.m_block_size]
                    else:
                        row_max = None
                    if const_expr(self.num_stats == 3):
                        row_sum_lse = sScale[tidx + (stage + 2 * self.q_stage) * self.m_block_size]
                    else:
                        row_sum_lse = row_sum
                    pipeline_sm_stats.consumer_release_w_index(sm_stats_index)
                    row_max_log2 = row_max * softmax_scale_log2_eff if const_expr(row_max is not None) else None
                    output_correction = Float32(1.0)
                    if const_expr(self.pv_ones_acc_sum):
                        # Normalize by the running sum of the quantized P once the last PV is done
                        # (NOTE [Rounded-P PV row sums in TMEM]).
                        pipeline_o_acc.consumer_wait_w_index_phase(stage, o_corr_consumer_phase)
                        tSrOnes = cute.make_rmem_tensor(tSrScale_t2r_shape, Float32)
                        cute.copy(thr_tmem_load_vec, tStOnes_t2r[stage], tSrOnes)
                        row_sum = tSrOnes[0]
                    if const_expr(learnable_sink is not None):
                        # Only the first split owns the sink column; empty rows occur with splitKV.
                        if const_expr(not self.is_split_kv) or split_idx == 0:
                            row_max_log2, row_sum, output_correction = apply_learnable_sink(
                                row_max_log2,
                                row_sum,
                                learnable_sink_val[stage],
                                max_offset=max_offset,
                                empty_row_sum=max_offset_scale,
                            )
                    acc_O_mn_row_is_zero_or_nan = row_sum == 0.0 or row_sum != row_sum
                    stats[stage] = (
                        row_sum_lse if const_expr(self.pv_blockscaled) else row_sum,
                        row_max_log2,
                        acc_O_mn_row_is_zero_or_nan,
                    )
                    scale = cute.arch.rcp_approx(row_sum if not acc_O_mn_row_is_zero_or_nan else 1.0)
                    scale = scale * output_correction * v_descale
                    # Wait for the last O to be ready from the MMA warp
                    if const_expr(self.use_s_ping_pong):
                        pipeline_o_acc.consumer_wait_w_index_phase(
                            o_acc_consumer_count & 1, (o_acc_consumer_count >> 1) & 1
                        )
                    elif const_expr(not self.pv_ones_acc_sum):
                        pipeline_o_acc.consumer_wait_w_index_phase(stage, o_corr_consumer_phase)
                    if const_expr(not self.use_correction_warps_for_epi):
                        pipeline_o_epi.producer_acquire_w_index_phase(stage, corr_epi_producer_phase)
                    gO_stage = gO[None, None, stage] if const_expr(gO is not None) else None
                    self.correction_epilogue(
                        thr_mma_pv,
                        tOtO[None, None, None, stage],
                        tidx,
                        stage,
                        work_m,
                        seqlen.seqlen_q,
                        scale,
                        sO[None, None, stage],
                        mO_cur,
                        gO_stage,
                        gmem_tiled_copy_O,
                        # TMA KV loads a dummy tile when seqlen_k == 0 (see correction_epilogue).
                        # MXFP8 is dense-only and the interface returns before launch when
                        # seqlen_k == 0, so it skips this run-time check.
                        zero_fill=(
                            seqlen.seqlen_k == 0
                            if const_expr(self.use_tma_KV and not self.qk_blockscaled)
                            else False
                        ),
                    )
                    # Signal for the next work tile that O buffers in tmem are already read, so
                    # mma warp can write to them
                    if const_expr(self.use_s_ping_pong):
                        pipeline_s_p_o.consumer_release_w_index((o_acc_consumer_count + 1) & 1)
                        o_acc_consumer_count += 1
                    else:
                        pipeline_s_p_o.consumer_release_w_index(stage)
                    if const_expr(not self.use_correction_warps_for_epi):
                        pipeline_o_epi.producer_commit_w_index(stage)
                    # if tidx == 0: cute.printf("Correction final scale for stage %d: %f\n", stage, scale)

                o_corr_consumer_phase ^= 1
                sm_stats_consumer_phase ^= 1
                corr_epi_producer_phase ^= 1
            else:
                gmem_tiled_copy_O_for_empty_tile = None
                if const_expr(self.use_correction_warps_for_epi):
                    gmem_tiled_copy_O_for_empty_tile = gmem_tiled_copy_O
                if const_expr(self.use_block_sparsity):
                    (
                        sm_stats_consumer_phase,
                        o_corr_consumer_phase,
                        corr_epi_producer_phase,
                    ) = handle_block_sparse_empty_tile_correction_sm100(
                        tidx,
                        self.q_stage,
                        self.m_block_size,
                        self.qhead_per_kvhead,
                        self.pack_gqa,
                        self.is_split_kv,
                        learnable_sink,
                        mLSE,
                        seqlen,
                        work_m,
                        head_idx,
                        batch_idx,
                        split_idx,
                        sScale,
                        stats,
                        self.correction_epilogue,
                        thr_mma_pv,
                        tOtO,
                        sO,
                        pipeline_sm_stats,
                        sm_stats_barrier,
                        pipeline_o_epi,
                        sm_stats_consumer_phase,
                        o_corr_consumer_phase,
                        corr_epi_producer_phase,
                        max_offset,
                        max_offset_scale,
                        mO_cur,
                        gO,
                        gmem_tiled_copy_O_for_empty_tile,
                    )

            if const_expr(mLSE is not None):
                if const_expr(not seqlen.has_cu_seqlens_q):
                    if const_expr(self.is_split_kv):
                        mLSE_cur = mLSE[None, head_idx, batch_idx, split_idx]
                    else:
                        mLSE_cur = mLSE[None, head_idx, batch_idx]
                else:
                    offset = (
                        seqlen.offset_q if const_expr(not self.pack_gqa) else (0, seqlen.offset_q)
                    )
                    if const_expr(self.is_split_kv):
                        mLSE_cur = cute.domain_offset((offset,), mLSE[None, head_idx, split_idx])
                    else:
                        mLSE_cur = cute.domain_offset((offset,), mLSE[None, head_idx])
                for stage in cutlass.range_constexpr(self.q_stage):
                    q_block = self._q_block(work_m, stage, mma_tile_coord_v)
                    row_sum, row_max_log2, acc_O_mn_row_is_zero_or_nan = stats[stage]
                    LN2 = math.log(2.0)
                    lse = (
                        (row_max_log2 + (cute.math.log2(row_sum, fastmath=True) - max_offset)) * LN2
                        if not acc_O_mn_row_is_zero_or_nan
                        else -Float32.inf
                    )
                    seqlen_q = (
                        seqlen.seqlen_q
                        if const_expr(not self.pack_gqa)
                        else seqlen.seqlen_q * self.qhead_per_kvhead
                    )
                    packed_row = q_block * self.m_block_size + tidx
                    if packed_row < seqlen_q:
                        if const_expr(self.is_split_kv and not self.use_block_sparsity and learnable_sink is not None):
                            if not has_work and split_idx == 0:
                                # A finite LSE makes combine consume this row's O partial.
                                # No other warp writes O for a dense split with no KV work.
                                lse = load_learnable_sink(
                                    learnable_sink, head_idx, packed_row, self.qhead_per_kvhead, self.pack_gqa
                                )
                                mO_empty = mO_cur
                                if const_expr(mO_gmem is not None):
                                    mO_empty = seqlen.offset_batch_Q(mO_gmem, batch_idx, dim=3)[None, None, head_idx, split_idx]
                                row = (
                                    (packed_row % self.qhead_per_kvhead, packed_row // self.qhead_per_kvhead)
                                    if const_expr(self.pack_gqa) else packed_row
                                )
                                store_zero_fp32_row(mO_empty[row, None])
                        if const_expr(not self.pack_gqa or self.m_block_size % self.qhead_per_kvhead == 0):
                            gLSE = cute.local_tile(mLSE_cur, (self.m_block_size,), (q_block,))
                            # This actually just works with PackGQA too
                            gLSE[tidx] = lse
                        else:
                            m_idx = packed_row // self.qhead_per_kvhead
                            h_idx = packed_row - m_idx * self.qhead_per_kvhead
                            lse_ptr_i64 = utils.elem_pointer(mLSE_cur, ((h_idx, m_idx),)).toint()
                            lse_gmem_ptr = cute.make_ptr(
                                mLSE_cur.element_type, lse_ptr_i64, cute.AddressSpace.gmem, assumed_align=4
                            )
                            cute.make_tensor(lse_gmem_ptr, (1,))[0] = lse

            if const_expr(pipeline_load_epi is not None and self.use_correction_warps_for_epi):
                pipeline_load_epi.producer_acquire(load_epi_producer_state)
                with cute.arch.elect_one():
                    pipeline_load_epi.producer_commit(load_epi_producer_state)
                load_epi_producer_state.advance()

            # Advance to next tile
            work_tile = tile_scheduler.advance_to_next_work()
        # End of persistent scheduler loop

        # This is equivalent to pipeline_o_epi.consumer_tail() for the correction warps
        if const_expr(not self.use_correction_warps_for_epi):
            pipeline_o_epi.producer_acquire_w_index_phase(self.q_stage - 1, corr_epi_producer_phase)

    @cute.jit
    def correction_rescale(
        self,
        thr_mma: cute.ThrMma,
        tOtO: cute.Tensor,
        tidx: Int32,
        scale: Float32,
    ):
        """Rescale intermediate attention results based on softmax normalization factor.

        This method performs a crucial correction step in the attention computation pipeline.
        When processing attention in blocks, the softmax normalization factors may change
        as new blocks are processed. This method rescales previously computed partial
        output values to account for updated normalization factors.

        The implementation uses efficient tensor memory operations to:
        1. Load existing partial attention output from tensor memory
        2. Apply the scaling factor to all elements
        3. Store the rescaled results back to tensor memory
        """
        tOcO = thr_mma.partition_C(cute.make_identity_tensor(self.mma_tiler_pv[:2]))
        corr_tile_size = 16  # tuneable parameter
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr_tile_size)), self.pv_acc_dtype
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(corr_tile_size)),
            self.pv_acc_dtype,
        )
        tOtO_i = cute.composition(tOtO, cute.make_layout((self.m_block_size, corr_tile_size)))
        tOcO_i = cute.composition(tOcO, cute.make_layout((self.m_block_size, corr_tile_size)))
        thr_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tOtO_i).get_slice(tidx)
        thr_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tOtO_i).get_slice(tidx)
        tOtO_t2r = thr_tmem_load.partition_S(tOtO_i)
        tOrO_t2r_shape = thr_tmem_load.partition_D(tOcO_i).shape
        tOtO_r2t = thr_tmem_store.partition_D(tOtO_i)

        frg_count = self.head_dim_v_padded // corr_tile_size
        tOrO_frg = cute.make_rmem_tensor((tOrO_t2r_shape, frg_count), self.pv_acc_dtype)
        for i in cutlass.range_constexpr(frg_count):
            tOrO_frg = cute.make_rmem_tensor(tOrO_t2r_shape, self.pv_acc_dtype)
            tOtO_t2r_i = cute.make_tensor(tOtO_t2r.iterator + i * corr_tile_size, tOtO_t2r.layout)
            cute.copy(thr_tmem_load, tOtO_t2r_i, tOrO_frg)
            for j in cutlass.range(0, cute.size(tOrO_frg), 2, unroll_full=True):
                tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                    (tOrO_frg[j], tOrO_frg[j + 1]), (scale, scale)
                )
            tOtO_r2t_i = cute.make_tensor(tOtO_r2t.iterator + i * corr_tile_size, tOtO_r2t.layout)
            cute.copy(thr_tmem_store, tOrO_frg, tOtO_r2t_i)
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def correction_epilogue(
        self,
        thr_mma: cute.ThrMma,
        tOtO: cute.Tensor,
        tidx: Int32,
        stage: Int32,
        work_m: Int32,
        seqlen_q: Int32,
        scale: Float32,
        sO: cute.Tensor,
        mO_cur: Optional[cute.Tensor] = None,
        gO: Optional[cute.Tensor] = None,
        gmem_tiled_copy_O: Optional[cute.TiledCopy] = None,
        zero_fill: bool | Boolean = False,
    ):
        """Apply final scaling and transformation to attention output before writing to global memory.

        This correction_epilogue function handles the final processing step for attention output values.
        It applies a scaling factor to the accumulated attention results and prepares the
        data for efficient transfer back to global memory.

        The method performs:
        1. Loading of accumulated attention results from tensor memory
        2. Application of the final output scaling factor
        3. Type conversion if necessary (typically from higher precision accumulator to output precision)
        4. Reorganization of data for optimal memory access patterns
        5. Preparation for efficient TMA store operations

        :param thr_mma: Thread MMA operation for the computation
        :type thr_mma: cute.ThrMma
        :param tOtO: Tensor containing accumulated attention output
        :type tOtO: cute.Tensor
        :param scale: Final scaling factor to apply to the output
        :type scale: Float32
        :param sO: Shared memory tensor for the final output
        :type sO: cute.Tensor
        """

        corr_tile_size = 32 if const_expr(self.chunked_split_epi) else 8 * 32 // self.o_dtype.width
        # Use CTA 0 mapping for smem partitioning since sO is per-CTA sized
        tOsO = thr_mma.get_slice(0).partition_C(sO)
        tOcO = thr_mma.partition_C(cute.make_identity_tensor(self.mma_tiler_pv[:2]))

        tOtO_i = cute.logical_divide(tOtO, cute.make_layout((self.m_block_size, corr_tile_size)))
        tOcO_i = cute.logical_divide(tOcO, cute.make_layout((self.m_block_size, corr_tile_size)))
        tOsO_i = cute.logical_divide(tOsO, cute.make_layout((self.m_block_size, corr_tile_size)))

        epi_subtile = (self.epi_tile[0], corr_tile_size)
        tmem_copy_atom = sm100_utils_basic.get_tmem_load_op(
            self.mma_tiler_pv,
            self.o_layout,
            self.o_dtype,
            self.pv_acc_dtype,
            epi_subtile,
            use_2cta_instrs=self.use_2cta_instrs,
        )
        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_copy_atom, tOtO_i[(None, None), 0])
        thr_tmem_load = tiled_tmem_load.get_slice(tidx)
        smem_copy_atom = sm100_utils_basic.get_smem_store_op(
            self.o_layout, self.o_dtype, self.pv_acc_dtype, tiled_tmem_load
        )
        tiled_smem_store = cute.make_tiled_copy_D(smem_copy_atom, tiled_tmem_load)

        tOtO_t2r = thr_tmem_load.partition_S(tOtO_i[(None, None), None])
        tOsO_s2r = copy_utils.partition_D_position_independent(thr_tmem_load, tOsO_i[(None, None), None])
        tOcO_t2r = thr_tmem_load.partition_D(tOcO_i[(None, None), None])
        num_frg_per_chunk = self.epi_head_dim_v // corr_tile_size
        for chunk in cutlass.range_constexpr(self.head_dim_v_padded // self.epi_head_dim_v):
            if const_expr(chunk > 0):
                # All correction warps must finish reading sO before it is reused.
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierFwdSm100.Epilogue),
                    number_of_threads=self.num_epilogue_threads,
                )
                tOtO_t2r = cute.domain_offset((0, 0, 0, num_frg_per_chunk), tOtO_t2r)
                mO_cur = cute.domain_offset((0, self.epi_head_dim_v), mO_cur)
                if const_expr(gO is not None):
                    gO = cute.domain_offset((0, self.epi_head_dim_v), gO)
            for i in cutlass.range(num_frg_per_chunk, unroll_full=True):
                tOtO_t2r_i = tOtO_t2r[None, 0, 0, i]
                tOsO_r2s_i = tOsO_s2r[None, 0, 0, i]
                tOrO_frg = cute.make_rmem_tensor(tOcO_t2r[None, 0, 0, i].shape, self.pv_acc_dtype)
                if const_expr(zero_fill is True):
                    # Empty tile: O accumulator was never written, so write zeros directly
                    # rather than scaling whatever the TMEM columns happen to hold.
                    tOrO_frg.fill(0.0)
                elif zero_fill:
                    # Run time (seqlen_k == 0 with TMA KV): the fully masked dummy block still loaded
                    # a KV tile, and P = 0 times a NaN V row is NaN; scaling by 0 would keep it.
                    tOrO_frg.fill(0.0)
                else:
                    cute.copy(tiled_tmem_load, tOtO_t2r_i, tOrO_frg)
                    for j in cutlass.range(0, cute.size(tOrO_frg), 2, unroll_full=True):
                        tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                            (tOrO_frg[j], tOrO_frg[j + 1]), (scale, scale)
                        )
                copy_utils.cvt_copy(tiled_smem_store, tOrO_frg, tOsO_r2s_i)
            cute.arch.fence_view_async_shared()

            if const_expr(self.use_correction_warps_for_epi):
                assert(not self.use_tma_O)
                assert(gmem_tiled_copy_O is not None)
                cute.arch.barrier(barrier_id=int(NamedBarrierFwdSm100.Epilogue),
                                  number_of_threads=self.num_epilogue_threads)
                mma_tile_coord_v = thr_mma.thr_idx
                q_block = self._q_block(work_m, stage, mma_tile_coord_v)
                self._store_O_to_gmem(
                    sO, gO, mO_cur, gmem_tiled_copy_O, tidx, seqlen_q, q_block
                )

    @cute.jit
    def _store_O_to_gmem(
        self,
        sO_stage: cute.Tensor,
        gO: Optional[cute.Tensor],
        mO_cur: cute.Tensor,
        gmem_tiled_copy_O: cute.TiledCopy,
        tidx: Int32,
        seqlen_q: Int32,
        q_block: Int32,
    ):
        """Copy a single stage of O from smem to gmem via registers."""
        gmem_thr_copy_O = gmem_tiled_copy_O.get_slice(tidx)
        tOsO = gmem_thr_copy_O.partition_S(sO_stage)
        cO = cute.make_identity_tensor(self.epi_tile)
        tOcO = gmem_thr_copy_O.partition_S(cO)
        t0OcO = gmem_tiled_copy_O.get_slice(0).partition_S(cO)
        tOpO = copy_utils.predicate_k(tOcO, limit=mO_cur.shape[1])
        pack_gqa = PackGQA(
            self.m_block_size,
            self.epi_head_dim_v,
            self.check_hdim_v_oob,
            self.qhead_per_kvhead,
        )

        # load acc O from smem to rmem for wider vectorization
        tOrO = cute.make_fragment_like(tOsO, self.o_dtype)
        cute.autovec_copy(tOsO, tOrO)
        # copy acc O from rmem to gmem
        if const_expr(not self.pack_gqa):
            assert gO is not None
            tOgO = gmem_thr_copy_O.partition_D(gO)
            for rest_m in cutlass.range_constexpr(cute.size(tOrO.shape[1])):
                if (
                    t0OcO[0, rest_m, 0][0] < seqlen_q - q_block * self.m_block_size - tOcO[0][0]
                ):
                    cute.copy(
                        gmem_tiled_copy_O,
                        tOrO[None, rest_m, None],
                        tOgO[None, rest_m, None],
                        pred=tOpO[None, rest_m, None]
                        if const_expr(self.check_hdim_v_oob)
                        else None,
                    )
        else:
            pack_gqa.store_O(
                mO_cur, tOrO, gmem_tiled_copy_O, tidx, q_block, seqlen_q
            )

    @cute.jit
    def epilogue_s2g(
        self,
        mO: cute.Tensor,
        sO: cute.Tensor,
        gmem_tiled_copy_O: cute.TiledCopy,
        tma_atom_O: Optional[cute.CopyAtom],
        pipeline_o_epi: pipeline.PipelineAsync,
        pipeline_load_epi: Optional[pipeline.PipelineAsync],
        block_info: BlockInfo,
        num_splits: int,
        SeqlenInfoCls: Callable,
        mma_tile_coord_v: Int32 = 0,
        blocksparse_tensors: Optional[BlockSparseTensors] = None,
        tile_scheduler=None,
    ):
        epi_consumer_phase = Int32(0)
        load_epi_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, 1
        )
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            work_m, head_idx, batch_idx, split_idx = work_tile.tile_idx
            seqlen = SeqlenInfoCls(batch_idx)
            n_block_min, n_block_max = block_info.get_n_block_min_max(
                seqlen, work_m, split_idx=split_idx, num_splits=num_splits,
            )
            if const_expr(self.is_split_kv and block_info.pack_split_idx):
                split_idx = split_idx & 0xFFFF

            if const_expr(self.use_block_sparsity) or self.process_work_tile(
                block_info, seqlen, n_block_min, n_block_max
            ):
                if const_expr(self.is_split_kv):
                    mO_cur = seqlen.offset_batch_Q(mO, batch_idx, dim=3)[None, None, head_idx, split_idx]
                else:
                    mO_cur = seqlen.offset_batch_Q(mO, batch_idx, dim=3)[None, None, head_idx]
                gO = None
                if const_expr(self.use_tma_O or not self.pack_gqa):
                    tiler_gO = ((self.mma_tiler_pv[0] * self.q_stage), self.head_dim_v_padded)
                    gO = cute.local_tile(mO_cur, tiler_gO, (work_m, 0))  # (128 * 2, 128)
                    gO = layout_utils.select(
                        cute.flat_divide(gO, (self.mma_tiler_pv[0],)), mode=[0, 2, 1]
                    )  # (128, 128, 2)
                    gO = cute.flat_divide(gO, (self.mma_tiler_pv[0] // self.cta_group_size,))[None, mma_tile_coord_v, None, None]

                if const_expr(self.use_tma_O):
                    store_O, _, _ = copy_utils.tma_get_copy_fn(
                        tma_atom_O, 0, cute.make_layout(1), sO, gO
                    )
                    for stage in cutlass.range(self.q_stage, unroll_full=True):
                        # wait from corr, issue tma store on smem
                        # 1. wait for O0 / O1 final
                        pipeline_o_epi.consumer_wait_w_index_phase(stage, epi_consumer_phase)
                        # 2. copy O0 / O1 to gmem
                        store_O(src_idx=stage, dst_idx=stage)
                        cute.arch.cp_async_bulk_commit_group()
                    for stage in cutlass.range_constexpr(self.q_stage):
                        # Ensure O0 / O1 buffer is ready to be released
                        cute.arch.cp_async_bulk_wait_group(self.q_stage - 1 - stage, read=True)
                        pipeline_o_epi.consumer_release_w_index(stage)
                else:
                    tidx = cute.arch.thread_idx()[0] % (
                        cute.arch.WARP_SIZE * len(self.epilogue_warp_ids)
                    )
                    for stage in cutlass.range_constexpr(self.q_stage):
                        # wait from corr, issue tma store on smem
                        # 1. wait for O0 / O1 final
                        pipeline_o_epi.consumer_wait_w_index_phase(stage, epi_consumer_phase)
                        # 2. copy O0 / O1 to gmem
                        q_block = self._q_block(work_m, stage, mma_tile_coord_v)
                        gO_stage = gO[None, None, stage] if const_expr(gO is not None) else None
                        self._store_O_to_gmem(
                            sO[None, None, stage], gO_stage, mO_cur, gmem_tiled_copy_O,
                            tidx, seqlen.seqlen_q, q_block,
                        )
                        pipeline_o_epi.consumer_release_w_index(stage)

                epi_consumer_phase ^= 1

            if const_expr(pipeline_load_epi is not None):
                pipeline_load_epi.producer_acquire(load_epi_producer_state)
                with cute.arch.elect_one():
                    pipeline_load_epi.producer_commit(load_epi_producer_state)
                load_epi_producer_state.advance()

            # Advance to next tile
            work_tile = tile_scheduler.advance_to_next_work()

    @cute.jit
    def scheduler_warp(
        self,
        tile_scheduler: TileSchedulerProtocol,
    ):
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            tile_scheduler.prefetch_next_work()
            work_tile = tile_scheduler.advance_to_next_work()
            if cute.arch.thread_idx()[0] == self.scheduler_warp_id * cute.arch.WARP_SIZE:
                fa_printf(
                    3,
                    "[CLC] query sm={} cta={} (m_blk={},h={},b={},s={}) valid={}\n",
                    smid(),
                    cute.arch.block_idx()[0],
                    work_tile.tile_idx[0],
                    work_tile.tile_idx[1],
                    work_tile.tile_idx[2],
                    work_tile.tile_idx[3],
                    work_tile.is_valid_tile,
                )
        tile_scheduler.producer_tail()

    @cute.jit
    def empty_warp(
        self,
        tile_scheduler: TileSchedulerProtocol,
    ):
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            work_tile = tile_scheduler.advance_to_next_work()

    def load_Q(
        self,
        load_Q_fn: Callable,
        pipeline_q: pipeline.PipelineAsync,
        block: Int32,
        stage: int,
        phase: Int32,
        load_SFQ_fn: Callable | None = None,
    ):
        pipeline_q.producer_acquire_w_index_phase(stage, phase)
        load_Q_fn(src_idx=block, dst_idx=stage, tma_bar_ptr=pipeline_q.sync_object_full.get_barrier(stage))
        if const_expr(load_SFQ_fn is not None):
            load_SFQ_fn(src_idx=block, dst_idx=stage, tma_bar_ptr=pipeline_q.sync_object_full.get_barrier(stage))

    def load_Q_non_tma(
        self,
        mQ: cute.Tensor,
        sQ: cute.Tensor,
        gmem_tiled_copy_Q: cute.TiledCopy,
        pipeline_q: pipeline.PipelineAsync,
        tidx: Int32,
        seqlen_q: Int32,
        work_m: Int32,
        block: Int32,
        stage: int,
        phase: Int32,
    ):
        assert self.cta_group_size == 1, "cta_group_size must be 1 for non-tma Q load"
        pipeline_q.producer_acquire_w_index_phase(stage, phase)
        pack_gqa = PackGQA(
            self.m_block_size,
            self.head_dim_padded,
            self.check_hdim_oob,
            self.qhead_per_kvhead,
        )
        sQ_stage = sQ[None, None, None, stage]
        sQ_pi = cute.make_tensor(
            sQ_stage.iterator,
            cute.make_layout(
                (sQ_stage.shape[0][0], (sQ_stage.shape[0][1], sQ_stage.shape[2])),
                stride=(sQ_stage.stride[0][0], (sQ_stage.stride[0][1], sQ_stage.stride[2])),
            ),
        )
        pack_gqa.load_Q(mQ, sQ_pi, gmem_tiled_copy_Q, tidx, self._q_block(work_m, block), seqlen_q)
        cute.arch.cp_async_commit_group()
        pipeline_q.sync_object_full.arrive_cp_async_mbarrier(stage)

    @cute.jit
    def load_KV(
        self,
        tma_atom: Optional[cute.CopyAtom],
        tXgX: Optional[cute.Tensor],
        tXsX: Optional[cute.Tensor],
        paged_kv_manager: Optional[PagedKVManager],
        sX: cute.Tensor,
        block: Int32,
        pipeline_kv: pipeline.PipelineAsync,
        producer_state: pipeline.PipelineState,
        K_or_V: Literal["K", "V", "V_bf16"],
        page_idx: Optional[Int32] = None,
        extra_tx_count: Optional[Int32] = None,
        tma_desc_ptr: Optional[cute.Pointer] = None,
        tma_atom_SF: cute.CopyAtom | None = None,
        tXgSF: cute.Tensor | None = None,
        tXsSF: cute.Tensor | None = None,
    ):
        assert K_or_V in ("K", "V", "V_bf16")
        stage, phase = producer_state.index, producer_state.phase
        extra_tx_count_kv = self.tma_copy_bytes[K_or_V] - self.tma_copy_bytes["K"]
        extra_tx_count = (
            extra_tx_count_kv + (extra_tx_count if extra_tx_count is not None else 0) if const_expr(self.use_tma_KV)
            else None
        )
        extra_kwargs = {"extra_tx_count": extra_tx_count} if const_expr(self.use_tma_KV) else {}
        pipeline_kv.producer_acquire(producer_state, **extra_kwargs)
        if const_expr(K_or_V == "K" and self.uneven_kv_smem):
            # Before this round, the smem location was occupied by V, which is smaller than
            # K. So we need to wait for the stage after that (stage 1) to be empty as well.
            if stage == 0:
                pipeline_kv.sync_object_empty.wait(1, phase)

        if const_expr(self.use_tma_KV):
            assert tXgX is not None and tXsX is not None and tma_atom is not None
            tXsX_cur = tXsX[None, stage]
            if const_expr(self.uneven_kv_smem):
                # Since this is the producer_state, the phase starts at 1, so we have to invert it
                tXsX_cur = self.offset_kv_smem(tXsX_cur, stage, phase ^ 1)
            # Currently we assume that page_size == n_block_size so we index into tXgX with block = 0
            tXgX_cur = tXgX[None, block] if const_expr(page_idx is None) else tXgX[None, 0, page_idx]
            desc_kwargs = {"tma_desc_ptr": tma_desc_ptr} if const_expr(tma_desc_ptr is not None) else {}
            cute.copy(
                tma_atom, tXgX_cur, tXsX_cur,
                tma_bar_ptr=pipeline_kv.producer_get_barrier(producer_state), **desc_kwargs,
            )
            if const_expr(tma_atom_SF is not None):
                cute.copy(tma_atom_SF, tXgSF[None, block], tXsSF[None, stage],
                          tma_bar_ptr=pipeline_kv.producer_get_barrier(producer_state))
        else:
            assert paged_kv_manager is not None
            assert extra_tx_count is None
            sX_cur = sX[None, None, None, stage]
            if const_expr(self.uneven_kv_smem):
                sX_cur = self.offset_kv_smem(sX_cur, stage, phase ^ 1)
            paged_kv_manager.load_KV(block, sX_cur, K_or_V)
            cute.arch.cp_async_commit_group()
            pipeline_kv.sync_object_full.arrive_cp_async_mbarrier(stage)

    @cute.jit
    def sm_stats_commit(
        self,
        pipeline_sm_stats: pipeline_custom.PipelineAsync,
        sm_stats_barrier: pipeline_custom.NamedBarrier,
        index: int | Int32,
        warp_idx: Int32,
    ):
        """Signal the correction warps that softmax stats slot index is written."""
        if const_expr(self.sm_stats_mbarrier):
            pipeline_sm_stats.producer_commit_w_index(index)
        else:
            sm_stats_barrier.arrive_w_index(index=index * 4 + warp_idx)

    @cute.jit
    def sm_stats_wait(
        self,
        pipeline_sm_stats: pipeline_custom.PipelineAsync,
        sm_stats_barrier: pipeline_custom.NamedBarrier,
        index: int | Int32,
        phase: Int32,
        warp_idx: Int32,
    ):
        """Wait for the softmax warps' signal on stats slot index (phase: mbarrier transport)."""
        if const_expr(self.sm_stats_mbarrier):
            pipeline_sm_stats.consumer_wait_w_index_phase(index, phase)
        else:
            sm_stats_barrier.arrive_and_wait_w_index(index=index * 4 + warp_idx)

    @cute.jit
    def get_n_block_min_bf16(self, block_info: BlockInfo, seqlen, m_block, n_block_min, n_block_max):
        """First KV block of causal native PV's BF16 band.

        This block and later ones may hold a key that some row of the work tile masks, so they
        run BF16 P with the original V. These are the blocks the softmax warps mask, including
        the single block of an entirely masked tile (n_block_max - 1).
        """
        return cutlass.min(
            block_info.get_n_block_min_causal_local_mask(seqlen, m_block, n_block_min),
            n_block_max - 1,
        )

    @cute.jit
    def load_V_causal(self, load_V_fp8, load_V_bf16, n_block_min_bf16, block, producer_state, page_idx=None):
        """Load the original V for the BF16 band (block >= n_block_min_bf16), else MXFP8 V.

        An entirely masked tile's block is negative; its TMA is zero-filled.
        """
        if block >= n_block_min_bf16:
            load_V_bf16(block=block, producer_state=producer_state)
        else:
            load_V_fp8(block=block, producer_state=producer_state, page_idx=page_idx)

    @cute.jit
    def gemm_pv(
        self, gemm_Pi: list, tiled_mma, tO, tP, tV, sV, sf_copies, pipeline_p_lastsplit,
        stage: cutlass.Constexpr, v_state: pipeline.PipelineState, use_bf16, zero_init, mbar_phase,
        tV_bf16=None, sV_bf16=None, ones: PvOnes | None = None,
    ):
        """O[stage] (+)= P[stage] @ V for the V stage v_state, on native MXFP8 or gemm_Pi.

        Causal native PV runs its BF16 band (use_bf16) on gemm_Pi with the original V
        (tV_bf16, sV_bf16). With split P arrival, the MMA waits on the stage's last-split
        barrier at mbar_phase. With pv_ones_acc_sum, each native PV is followed by P @ ones
        (ones) into the stage's row-sum columns, in the P dtype of that block.
        """
        mbar_ptr = (
            pipeline_p_lastsplit.sync_object_full.get_barrier(stage)
            if const_expr(self.split_P_arrive > 0) else None
        )
        gemm_dense = partial(gemm_Pi[stage], zero_init=zero_init, mbar_ptr=mbar_ptr, mbar_phase=mbar_phase)
        if const_expr(self.pv_causal_bf16):
            if use_bf16:
                gemm_dense(
                    tCrB=tV_bf16[None, None, None, v_state.index],
                    sB=sV_bf16[None, None, None, v_state.index],
                )
                if const_expr(self.pv_ones_acc_sum):
                    self.gemm_p_ones(ones.bf16, self.ones_tile(ones.acc, stage), stage, zero_init)
            else:
                self.gemm_pv_native(
                    tiled_mma, tO, tP, tV, sf_copies[stage], stage, v_state.index, zero_init,
                    mbar_ptr=mbar_ptr, mbar_phase=mbar_phase, ones=ones,
                )
        elif const_expr(self.pv_blockscaled):
            self.gemm_pv_native(
                tiled_mma, tO, tP, tV, sf_copies[stage], stage, v_state.index, zero_init,
                mbar_ptr=mbar_ptr, mbar_phase=mbar_phase, ones=ones,
            )
        else:
            gemm_dense(tCrB=tV[None, None, None, v_state.index], sB=self.kv_smem_stage(sV, v_state))

    @cute.jit
    def gemm_pv_native(
        self, tiled_mma, tO, tP, tV, sf: BlockScaledSf, stage: cutlass.Constexpr, v_index,
        zero_init, mbar_ptr=None, mbar_phase=None, ones: PvOnes | None = None,
    ):
        """O[stage] (+)= P[stage] @ V[v_index] with E4M3 P and MXFP8 V.

        With split P arrival, mbar_ptr is the stage's last-split barrier. With pv_ones_acc_sum,
        P[stage] @ ones follows into the stage's row-sum columns.
        """
        self.copy_sf_to_tmem(sf, 0, v_index)
        sm100_utils.gemm_blockscaled(
            tiled_mma, tO[None, None, None, stage], tP[None, None, None, stage],
            tV[None, None, None, v_index], sf.tSFA, sf.tSFB, zero_init=zero_init,
            mbar_ptr=mbar_ptr, mbar_phase=mbar_phase,
            split_k=self.split_P_arrive // tiled_mma.op.shape_mnk[2],
        )
        if const_expr(self.pv_ones_acc_sum):
            self.gemm_p_ones(ones.fp8, self.ones_tile(ones.acc, stage), stage, zero_init)

    def staged_p_fragment_A(
        self, thr_mma: cute.ThrMma, tStS: cute.Tensor, tP_layout: cute.ComposedLayout,
        p_dtype: type[cutlass.Numeric],
    ) -> cute.Tensor:
        """P in TMEM as thr_mma's A operand, with the S stage appended as the last mode.

        TMEM offsets count FP32 columns, hence the p_dtype width ratio; the P stages are not
        contiguous in TMEM, so the stage stride is set by hand.
        """
        tOrP = thr_mma.make_fragment_A(cute.make_tensor(tStS.iterator, tP_layout.outer))[None, None, None, 0]
        width_ratio = Float32.width // p_dtype.width
        stage_stride = (self.tmem_p_offset[1] - self.tmem_p_offset[0]) * width_ratio
        return cute.make_tensor(
            tOrP.iterator + self.tmem_p_offset[0] * width_ratio,
            cute.append(tOrP.layout, cute.make_layout((self.s_stage,), stride=(stage_stride,))),
        )

    def tmem_p_store(self, tSAcc: cute.Tensor, tidx: Int32, p_dtype: type[cutlass.Numeric]):
        """This thread's TMEM store of P (p_dtype) into S stage tSAcc: (thread copy, TMEM dest).

        P is packed into tile_n * p_dtype.width / 32 FP32 columns from tmem_s_to_p_offset.
        """
        p_cols = self.mma_tiler_qk[1] // Float32.width * p_dtype.width
        tStP = cute.make_tensor(
            tSAcc.iterator + self.tmem_s_to_p_offset,
            cute.composition(tSAcc.layout, cute.make_layout((self.m_block_size, p_cols))),
        )
        atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(8 if p_dtype.width == 8 else 16)), Float32
        )
        thr_tmem_store = tcgen05.make_tmem_copy(atom, tStP).get_slice(tidx)
        return thr_tmem_store, thr_tmem_store.partition_D(tStP)

    def ones_tile(self, tOnes: cute.Tensor, stage: int | Int32) -> cute.Tensor:
        """Stage's slice of tOnes, whose last mode is the TMEM stage holding each P @ ones tile:
        S_{1-stage} on sm_100/sm_103, the stage's own dedicated tile on sm_107
        (NOTE [Rounded-P PV row sums in TMEM])."""
        holder = stage if const_expr(self.pv_ones_acc_sum) else 1 - stage
        return tOnes[(None,) * (cute.rank(tOnes) - 1) + (holder,)]

    def ones_sum_column(self, tOnes: cute.Tensor, stage: int | Int32) -> cute.Tensor:
        """(m_block_size, 1) TMEM view of column 0 of stage's P @ ones tile: each row's sum(P)."""
        tile = self.ones_tile(tOnes, stage)
        return cute.make_tensor(
            tile.iterator, cute.composition(tile.layout, cute.make_layout((self.m_block_size, 1)))
        )

    @cute.jit
    def gemm_p_ones(self, ones: OnesMma, acc, stage: cutlass.Constexpr, zero_init):
        """Add this P block's row sum to each accumulator column (zero_init: store it).

        On sm_107, correction rescales only column 0, so that's the column to read for normalization.
        """
        tA = ones.tA[None, None, None, stage]
        for k in cutlass.range(cute.size(tA.shape[2]), unroll_full=True):
            ones.tiled_mma.set(tcgen05.Field.ACCUMULATE, not zero_init or k != 0)
            cute.gemm(ones.tiled_mma, acc, tA[None, None, k], ones.tB[None, None, k], acc)

    @cute.jit
    def fill_smem_words(self, ptr: cute.Pointer, num_words: cutlass.Constexpr, value: cutlass.Constexpr):
        """All CTA threads fill num_words 32-bit words at ptr with value (caller fences)."""
        assert num_words % self.threads_per_cta == 0, (num_words, self.threads_per_cta)
        words = cute.make_tensor(cute.recast_ptr(ptr, dtype=cutlass.Uint32), cute.make_layout(num_words))
        # (threads_per_cta, tiles): each thread stores one word per threads_per_cta-word tile.
        tiles = cute.zipped_divide(words, (self.threads_per_cta,))
        thread_words = tiles[cute.arch.thread_idx()[0], None]
        for w in cutlass.range_constexpr(cute.size(thread_words)):
            thread_words[w] = cutlass.Uint32(value)

    @cute.jit
    def offset_kv_smem(self, sX: cute.Tensor, stage: Int32, phase: Int32):
        if const_expr(self.uneven_kv_smem):
            # smem layout is [smem_large, smem_small, smem_large], and the current stride is
            # (smem_large + smem_small) // 2. So for stage == 1, move right by offset if
            # phase == 0, or left by offset if phase == 1.
            offset = 0 if stage != 1 else self.uneven_kv_smem_offset * (1 - 2 * phase)
            # Hint that the offset is 128-bit aligned so that
            # ptr + offset preserves the alignment needed by cp.async.
            offset = cute.assume(offset, divby=128 // self.k_dtype.width)
            return cute.make_tensor(sX.iterator + offset, sX.layout)
        else:
            return sX

    # @cute.jit
    # def warp_scheduler_barrier_init(self):
    #     warp_group_idx = utils.canonical_warp_group_idx(sync=False)
    #     if warp_group_idx == 0:
    #         cute.arch.barrier_arrive(
    #             barrier_id=int(NamedBarrierFwdSm100.WarpSchedulerWG1), number_of_threads=2 * 128,
    #         )

    # def warp_scheduler_barrier_sync(self):
    #     cute.arch.barrier(
    #         barrier_id=int(NamedBarrierFwdSm100.WarpSchedulerWG1) + utils.canonical_warp_group_idx(sync=False),
    #         number_of_threads=2 * 128
    #     )

    # def warp_scheduler_barrier_arrive(self):
    #     cur_wg = utils.canonical_warp_group_idx(sync=False)
    #     next_wg = 1 - cur_wg
    #     cute.arch.barrier_arrive(
    #         barrier_id=int(NamedBarrierFwdSm100.WarpSchedulerWG1) + next_wg, number_of_threads=2 * 128,
    #     )

    @cute.jit
    def apply_score_mod(
        self,
        tSrS_t2r,
        thr_tmem_load,
        thr_mma_qk,
        batch_idx,
        head_idx,
        m_block,
        n_block,
        softmax,
        seqlen: SeqlenInfoQK,
        aux_data: AuxData = AuxData(),
        head_divmod=None,
        valid=True,
    ):
        """Apply score modification for SM100 (constant q_idx)."""
        # Prepare index tensor with extra partition
        cS = cute.make_identity_tensor((self.m_block_size, self.n_block_size))
        cS = cute.domain_offset((m_block * self.m_block_size, n_block * self.n_block_size), cS)
        tScS = thr_mma_qk.partition_C(cS)
        tScS = tScS[(None, None), 0, 0]
        tScS_t2r = thr_tmem_load.partition_D(tScS)

        # Shared q_idx for all scores
        q_idx_logical = tScS_t2r[0][0]

        # For Pack-GQA, compute the logical head index for this tile
        if cutlass.const_expr(self.pack_gqa):
            assert head_divmod is not None
            # Building up the logical q_head idx: final_q_head = kv_head * qhead_per_kvhead + (q_physical % qhead_per_kvhead)
            q_physical = q_idx_logical
            q_idx_logical, head_offset = divmod(q_physical, head_divmod)
            head_idx = head_idx * self.qhead_per_kvhead + head_offset

        apply_score_mod_inner(
            tSrS_t2r,
            tScS_t2r,
            self.score_mod,
            batch_idx,
            head_idx,
            softmax.softmax_scale,
            self.score_vec_size,
            self.qk_acc_dtype,
            aux_data,
            seqlen_info=seqlen,
            constant_q_idx=q_idx_logical,
            valid=valid,
            qhead_per_kvhead=self.qhead_per_kvhead if cutlass.const_expr(self.pack_gqa) else 1,
        )

    @cute.jit
    def process_work_tile(
        self,
        block_info: BlockInfo,
        seqlen_info: SeqlenInfoQK,
        n_block_min: Int32,
        n_block_max: Int32,
    ):
        is_varlen_q = seqlen_info.has_cu_seqlens_q or seqlen_info.has_seqused_q
        process_work_tile_k = block_info.has_kv_work(n_block_min, n_block_max)
        if const_expr(is_varlen_q and not self.use_varlen_scheduler):
            process_work_tile_q = seqlen_info.seqlen_q > 0
        else:
            process_work_tile_q = True
        return process_work_tile_k and process_work_tile_q

    @cute.jit
    def make_sf_tmem_copies(
        self, tmem_ptr, tiled_mma, mma_tiler, sSFA, sSFB, tmem_sfa_offset, tmem_sfb_offset
    ) -> BlockScaledSf:
        sfa_layout = blockscaled_layout.make_tmem_layout_sfa(
            tiled_mma, mma_tiler, MXFP8_SF_VEC_SIZE,
            cute.slice_(sSFA.layout, (None, None, None, 0)),
        )
        sfb_layout = blockscaled_layout.make_tmem_layout_sfb(
            tiled_mma, mma_tiler, MXFP8_SF_VEC_SIZE,
            cute.slice_(sSFB.layout, (None, None, None, 0)),
        )
        tSFA = cute.make_tensor(cute.recast_ptr(tmem_ptr + tmem_sfa_offset,
                               dtype=cutlass.Float8E8M0FNU), sfa_layout)
        tSFB = cute.make_tensor(cute.recast_ptr(tmem_ptr + tmem_sfb_offset,
                               dtype=cutlass.Float8E8M0FNU), sfb_layout)
        copy_atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE),
                                       cutlass.Float8E8M0FNU)
        copy_a = tcgen05.make_s2t_copy(copy_atom, cute.filter_zeros(tSFA))
        copy_b = tcgen05.make_s2t_copy(copy_atom, cute.filter_zeros(tSFB))
        thr_a, thr_b = copy_a.get_slice(0), copy_b.get_slice(0)
        src_a = tcgen05.get_s2t_smem_desc_tensor(copy_a, thr_a.partition_S(cute.filter_zeros(sSFA)))
        src_b = tcgen05.get_s2t_smem_desc_tensor(copy_b, thr_b.partition_S(cute.filter_zeros(sSFB)))
        return BlockScaledSf(
            tSFA, tSFB, copy_a, copy_b, src_a, src_b,
            thr_a.partition_D(cute.filter_zeros(tSFA)), thr_b.partition_D(cute.filter_zeros(tSFB)),
        )

    @cute.jit
    def copy_sf_to_tmem(self, sf: BlockScaledSf, a_stage, b_stage):
        # Issued by the MMA warp in program order with the consuming block-scaled MMA.
        cute.copy(sf.copy_a, sf.src_a[None, None, None, None, a_stage], sf.dst_a)
        cute.copy(sf.copy_b, sf.src_b[None, None, None, None, b_stage], sf.dst_b)
