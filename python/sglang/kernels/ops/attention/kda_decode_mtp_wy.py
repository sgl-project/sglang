# SPDX-License-Identifier: Apache-2.0
"""Compact SM100/SM107 verify-only KDA MTP decode kernel (1xTF32 tcgen05 WY form).

Implements the exact same ReplaySSM verify contract as ``kda_decode_mtp.py``
(read-only ``h0``, BF16 output ``o``, ReplaySSM rings + intermediate conv
windows, optional fused gated RMSNorm), replacing the serial CUDA-core Phase 2
recurrence with a 3-MMA 1xTF32 tcgen05 WY chunk form:

  * GEMM1: ``[U0; O0] = S0 @ [K~; Q~]``  (128 x 32)
  * GEMM3: ``[L; B]   = [K_f; Q_f] @ K_b^T``  (64 x 16, padded from 32 x 16)
  * Forward-sub: ``V' = (I + diag(beta) L)^-1 diag(beta) (V - U0)``
  * GEMM4: ``O_delta  = V' @ B^T``  (128 x 16), ``O = O0 + O_delta``

Because state commit remains in the bit-identical ReplaySSM exact fold, no
``S0_lo`` sweep, ``GEMM2``, TMA state store, or lagged-state protocol is needed.
Total TMEM is 192 cols (<= 256) and SMEM is ~81 KB (<= 114 KB), so a single
512-thread kernel runs 2 CTAs/SM natively on SM100/SM107.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.cute_aot_cache import get_jit_cache

WARP_SIZE = 32
NUM_THREADS = 512
NUM_WARPS = NUM_THREADS // WARP_SIZE
TILE_K = 128
HEAD_DIM = TILE_K
KERNEL_WIDTH = 4
VEC_SIZE = HEAD_DIM // WARP_SIZE
T_PAD = 16
MAX_NUM_SPEC = T_PAD - 1
TMEM_COLS = 256
# 64 KB shared scratch: holds S0 TMA boxes during load, then [sB1; sA3; sB3]
# (56 KB total) during GEMM1/GEMM3, then [sLB; sA4; sB4] (13 KB) during GEMM4.
REGION_FLOATS = HEAD_DIM * TILE_K


def _swz64_k16(n, k):
    off = n * 16 + k
    return off ^ (((off >> 5) & 3) << 2)


@dsl_user_op
def _tcgen05_fence_before(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.fence::before_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_fence_after(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.fence::after_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tmem_ld_x1(taddr, *, loc=None, ip=None) -> cutlass.Float32:
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(taddr).ir_value(loc=loc, ip=ip)],
            "tcgen05.ld.sync.aligned.32x32b.x1.b32 {$0}, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _state_tiles_tma(state: cute.Tensor):
    stride = state.layout.stride
    return cute.make_tensor(
        state.iterator,
        cute.make_layout(
            (TILE_K, TILE_K, (state.shape[1], state.shape[0])),
            stride=(stride[2], stride[3], (stride[1], stride[0])),
        ),
    )


@cute.kernel
def kda_decode_mtp_wy_kernel(
    tma_atom_l: cute.CopyAtom,
    mS_tma: cute.Tensor,
    box_layout: cute.ComposedLayout,
    tiled_mma1: cute.TiledMma,
    smem_layout_b1: cute.ComposedLayout,
    tiled_mma3: cute.TiledMma,
    smem_layout_a3: cute.ComposedLayout,
    smem_layout_b3: cute.ComposedLayout,
    tiled_mma4: cute.TiledMma,
    smem_layout_a4: cute.ComposedLayout,
    smem_layout_b4: cute.ComposedLayout,
    x_q: cute.Tensor,
    x_k: cute.Tensor,
    x_v: cute.Tensor,
    w_q: cute.Tensor,
    w_k: cute.Tensor,
    w_v: cute.Tensor,
    cs_q: cute.Tensor,
    cs_k: cute.Tensor,
    cs_v: cute.Tensor,
    A_log: cute.Tensor,
    g: cute.Tensor,
    dt_bias: cute.Tensor,
    beta: cute.Tensor,
    o: cute.Tensor,
    intermediate_state_indices: cute.Tensor,
    intermediate_conv_q: cute.Tensor,
    intermediate_conv_k: cute.Tensor,
    intermediate_conv_v: cute.Tensor,
    ring_rawv: cute.Tensor,
    ring_rawk: cute.Tensor,
    ring_g: cute.Tensor,
    ring_beta: cute.Tensor,
    onorm_g: cute.Tensor,
    onorm_weight: cute.Tensor,
    ring_indices: cute.Tensor,
    ssm_state_indices: cute.Tensor,
    cu_seqlens: cute.Tensor,
    scale: cutlass.Constexpr[float],
    NUM_SPEC: cutlass.Constexpr[int],
    lower_bound: cutlass.Constexpr[float],
    SEPARATE_RING_INDEX: cutlass.Constexpr[bool],
    APPLY_ONORM: cutlass.Constexpr[bool],
    onorm_eps: cutlass.Constexpr[float],
    STATE_BF16: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    in_warp_tid = tidx % WARP_SIZE
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    wg = warp_idx // 4
    wg_tidx = tidx % 128
    i_hv, i_n, _ = cute.arch.block_idx()
    head_off = i_hv * HEAD_DIM
    T_LOOP = 1 + NUM_SPEC
    STATE_DTYPE = cutlass.BFloat16 if STATE_BF16 else cutlass.Float32
    BOX_COLS = 64 if STATE_BF16 else 32
    NUM_SLABS = TILE_K // BOX_COLS

    smem = cutlass.utils.SmemAllocator()
    sRegion = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((REGION_FLOATS,)), 128
    )
    sQ = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T_LOOP, HEAD_DIM)), 16)
    sK = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T_LOOP, HEAD_DIM)), 16)
    sG = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T_LOOP, HEAD_DIM)), 16)
    sVall = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((T_LOOP * HEAD_DIM,)), 16
    )
    sBeta = smem.allocate_tensor(cutlass.Float32, cute.make_layout((T_LOOP,)), 16)
    mbar_ld = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), 8).iterator
    mbar1 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), 8).iterator
    mbar4 = smem.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), 8).iterator
    tmem_holder = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout((1,)), 8
    ).iterator

    slot = ssm_state_indices[i_n]
    if slot < 0:
        cute.arch.griddepcontrol_wait()
        pad_bos = cu_seqlens[i_n]
        for i_t in cutlass.range_constexpr(T_LOOP):
            if tidx < HEAD_DIM:
                o[0, pad_bos + i_t, i_hv, tidx] = cutlass.BFloat16(0.0)
        cute.arch.griddepcontrol_launch_dependents()
        nvvm.exit()

    slot = cutlass.Int64(slot)
    ring_slot = slot
    if cutlass.const_expr(SEPARATE_RING_INDEX):
        ring_slot = cutlass.Int64(ring_indices[i_n])

    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(mbar_ld, 1)
            cute.arch.mbarrier_init(mbar1, 1)
            cute.arch.mbarrier_init(mbar4, 1)
        cute.arch.alloc_tmem(TMEM_COLS, tmem_holder)
        # Release the alloc permit immediately so the SM's second CTA can
        # allocate its 256 TMEM columns concurrently.
        cute.arch.relinquish_tmem_alloc_permit()
    cute.arch.mbarrier_init_fence()
    cute.arch.barrier()

    # Issue TMA bulk load of S0 into sRegion while Phase 1 runs.
    if warp_idx == 0:
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                mbar_ld, HEAD_DIM * TILE_K * (2 if STATE_BF16 else 4)
            )
    for sl in cutlass.range_constexpr(NUM_SLABS):
        sTl = cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator
                + sl * (HEAD_DIM * (BOX_COLS // (2 if STATE_BF16 else 1))),
                box_layout.inner,
                dtype=STATE_DTYPE,
            ),
            box_layout.outer,
        )
        gS_all = cute.local_tile(mS_tma, (HEAD_DIM, BOX_COLS, 1), (0, sl, None))
        gS = gS_all[(None, None, 0, (i_hv, slot))]
        tSl, tGl = cpasync.tma_partition(
            tma_atom_l,
            0,
            cute.make_layout(1),
            cute.group_modes(sTl, 0, 2),
            cute.group_modes(gS, 0, 2),
        )
        if warp_idx == 0:
            cute.copy(tma_atom_l, tGl, tSl, tma_bar_ptr=mbar_ld)

    # ---- Phase 1: 4 warpgroups = {q, k, g, v}, 4 warps each.
    r_win = cute.make_rmem_tensor(
        cute.make_layout(((KERNEL_WIDTH - 1) * VEC_SIZE,)), cutlass.Float32
    )
    r_w = cute.make_rmem_tensor(
        cute.make_layout((KERNEL_WIDTH * VEC_SIZE,)), cutlass.Float32
    )
    r_w4 = cute.make_rmem_tensor(cute.make_layout((KERNEL_WIDTH,)), cutlass.Float32)
    r_tmp = cute.make_rmem_tensor(cute.make_layout((VEC_SIZE,)), cutlass.Float32)
    p1_par = warp_idx % 4

    if wg == 0:
        for i in cutlass.range_constexpr(VEC_SIZE):
            k_idx = i * 32 + in_warp_tid
            for w in cutlass.range_constexpr(KERNEL_WIDTH - 1):
                r_win[w * VEC_SIZE + i] = cutlass.Float32(
                    cs_q[slot, head_off + k_idx, w]
                )
            cute.autovec_copy(w_q[(head_off + k_idx, None)], r_w4)
            for w in cutlass.range_constexpr(KERNEL_WIDTH):
                r_w[w * VEC_SIZE + i] = r_w4[w]
    elif wg == 1:
        for i in cutlass.range_constexpr(VEC_SIZE):
            k_idx = i * 32 + in_warp_tid
            for w in cutlass.range_constexpr(KERNEL_WIDTH - 1):
                r_win[w * VEC_SIZE + i] = cutlass.Float32(
                    cs_k[slot, head_off + k_idx, w]
                )
            cute.autovec_copy(w_k[(head_off + k_idx, None)], r_w4)
            for w in cutlass.range_constexpr(KERNEL_WIDTH):
                r_w[w * VEC_SIZE + i] = r_w4[w]
    elif wg == 2:
        for i in cutlass.range_constexpr(VEC_SIZE):
            r_win[i] = cutlass.Float32(dt_bias[head_off + i * 32 + in_warp_tid])
    else:
        for i in cutlass.range_constexpr(VEC_SIZE):
            k_idx = i * 32 + in_warp_tid
            for w in cutlass.range_constexpr(KERNEL_WIDTH - 1):
                r_win[w * VEC_SIZE + i] = cutlass.Float32(
                    cs_v[slot, head_off + k_idx, w]
                )
            cute.autovec_copy(w_v[(head_off + k_idx, None)], r_w4)
            for w in cutlass.range_constexpr(KERNEL_WIDTH):
                r_w[w * VEC_SIZE + i] = r_w4[w]

    cute.arch.griddepcontrol_wait()
    bos = cu_seqlens[i_n]
    eos = cu_seqlens[i_n + 1]
    n_tok = eos - bos
    scratch_row = intermediate_state_indices[i_n]

    if wg == 0:
        for _pi in cutlass.range_constexpr(3):
            if _pi < cutlass.min(p1_par, n_tok):
                for i in cutlass.range_constexpr(VEC_SIZE):
                    xn = cutlass.Float32(x_q[0, bos + _pi, i_hv, i * 32 + in_warp_tid])
                    r_win[0 * VEC_SIZE + i] = r_win[1 * VEC_SIZE + i]
                    r_win[1 * VEC_SIZE + i] = r_win[2 * VEC_SIZE + i]
                    r_win[2 * VEC_SIZE + i] = xn
        for step in cutlass.range_constexpr((T_LOOP + 3) // 4):
            i_t = p1_par + step * 4
            if cutlass.const_expr(T_LOOP % 4 == 0) or i_t < T_LOOP:
                token = bos + cutlass.min(i_t, n_tok - 1)
                sum_q = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(VEC_SIZE):
                    k_idx = i * 32 + in_warp_tid
                    xn = cutlass.Float32(x_q[0, token, i_hv, k_idx])
                    rc = (
                        r_win[0 * VEC_SIZE + i] * r_w[0 * VEC_SIZE + i]
                        + r_win[1 * VEC_SIZE + i] * r_w[1 * VEC_SIZE + i]
                        + r_win[2 * VEC_SIZE + i] * r_w[2 * VEC_SIZE + i]
                        + xn * r_w[3 * VEC_SIZE + i]
                    )
                    rc = rc * cute.arch.rcp_approx(
                        cutlass.Float32(1.0) + cute.math.exp(-rc, fastmath=True)
                    )
                    r_tmp[i] = rc
                    sum_q += rc * rc
                    r_win[0 * VEC_SIZE + i] = r_win[1 * VEC_SIZE + i]
                    r_win[1 * VEC_SIZE + i] = r_win[2 * VEC_SIZE + i]
                    r_win[2 * VEC_SIZE + i] = xn
                    for w in cutlass.range_constexpr(KERNEL_WIDTH - 1):
                        intermediate_conv_q[scratch_row, i_t, head_off + k_idx, w] = (
                            cutlass.BFloat16(r_win[w * VEC_SIZE + i])
                        )
                for offset in [16, 8, 4, 2, 1]:
                    sum_q += cute.arch.shuffle_sync_bfly(
                        sum_q, offset=offset, mask=-1, mask_and_clamp=31
                    )
                rq = cute.math.rsqrt(sum_q + 1e-6, fastmath=True) * scale
                for i in cutlass.range_constexpr(VEC_SIZE):
                    sQ[i_t, i * 32 + in_warp_tid] = r_tmp[i] * rq
                for _a in cutlass.range_constexpr(3):
                    nx = bos + cutlass.min(i_t + 1 + _a, T_LOOP - 1)
                    for i in cutlass.range_constexpr(VEC_SIZE):
                        xn = cutlass.Float32(x_q[0, nx, i_hv, i * 32 + in_warp_tid])
                        r_win[0 * VEC_SIZE + i] = r_win[1 * VEC_SIZE + i]
                        r_win[1 * VEC_SIZE + i] = r_win[2 * VEC_SIZE + i]
                        r_win[2 * VEC_SIZE + i] = xn
    elif wg == 1:
        for _pi in cutlass.range_constexpr(3):
            if _pi < cutlass.min(p1_par, n_tok):
                for i in cutlass.range_constexpr(VEC_SIZE):
                    xn = cutlass.Float32(x_k[0, bos + _pi, i_hv, i * 32 + in_warp_tid])
                    r_win[0 * VEC_SIZE + i] = r_win[1 * VEC_SIZE + i]
                    r_win[1 * VEC_SIZE + i] = r_win[2 * VEC_SIZE + i]
                    r_win[2 * VEC_SIZE + i] = xn
        for step in cutlass.range_constexpr((T_LOOP + 3) // 4):
            i_t = p1_par + step * 4
            if cutlass.const_expr(T_LOOP % 4 == 0) or i_t < T_LOOP:
                token = bos + cutlass.min(i_t, n_tok - 1)
                r_b_raw = cutlass.Float32(0.0)
                if in_warp_tid == 0:
                    r_b_raw = cutlass.Float32(beta[0, token, i_hv])
                sum_k = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(VEC_SIZE):
                    k_idx = i * 32 + in_warp_tid
                    xn = cutlass.Float32(x_k[0, token, i_hv, k_idx])
                    rc = (
                        r_win[0 * VEC_SIZE + i] * r_w[0 * VEC_SIZE + i]
                        + r_win[1 * VEC_SIZE + i] * r_w[1 * VEC_SIZE + i]
                        + r_win[2 * VEC_SIZE + i] * r_w[2 * VEC_SIZE + i]
                        + xn * r_w[3 * VEC_SIZE + i]
                    )
                    rc = rc * cute.arch.rcp_approx(
                        cutlass.Float32(1.0) + cute.math.exp(-rc, fastmath=True)
                    )
                    r_tmp[i] = rc
                    ring_rawk[ring_slot, i_hv, i_t, k_idx] = cutlass.BFloat16(rc)
                    sum_k += rc * rc
                    r_win[0 * VEC_SIZE + i] = r_win[1 * VEC_SIZE + i]
                    r_win[1 * VEC_SIZE + i] = r_win[2 * VEC_SIZE + i]
                    r_win[2 * VEC_SIZE + i] = xn
                    for w in cutlass.range_constexpr(KERNEL_WIDTH - 1):
                        intermediate_conv_k[scratch_row, i_t, head_off + k_idx, w] = (
                            cutlass.BFloat16(r_win[w * VEC_SIZE + i])
                        )
                for offset in [16, 8, 4, 2, 1]:
                    sum_k += cute.arch.shuffle_sync_bfly(
                        sum_k, offset=offset, mask=-1, mask_and_clamp=31
                    )
                rk = cute.math.rsqrt(sum_k + 1e-6, fastmath=True)
                for i in cutlass.range_constexpr(VEC_SIZE):
                    sK[i_t, i * 32 + in_warp_tid] = r_tmp[i] * rk
                if in_warp_tid == 0:
                    bv = cute.arch.rcp_approx(
                        cutlass.Float32(1.0) + cute.math.exp(-r_b_raw, fastmath=True)
                    )
                    sBeta[i_t] = bv
                    ring_beta[ring_slot, i_hv, i_t] = bv
                for _a in cutlass.range_constexpr(3):
                    nx = bos + cutlass.min(i_t + 1 + _a, T_LOOP - 1)
                    for i in cutlass.range_constexpr(VEC_SIZE):
                        xn = cutlass.Float32(x_k[0, nx, i_hv, i * 32 + in_warp_tid])
                        r_win[0 * VEC_SIZE + i] = r_win[1 * VEC_SIZE + i]
                        r_win[1 * VEC_SIZE + i] = r_win[2 * VEC_SIZE + i]
                        r_win[2 * VEC_SIZE + i] = xn
    elif wg == 2:
        r_exp_A = cute.math.exp(cutlass.Float32(A_log[i_hv]), fastmath=True)
        for step in cutlass.range_constexpr((T_LOOP + 3) // 4):
            i_t = p1_par + step * 4
            if cutlass.const_expr(T_LOOP % 4 == 0) or i_t < T_LOOP:
                token = bos + cutlass.min(i_t, n_tok - 1)
                for i in cutlass.range_constexpr(VEC_SIZE):
                    k_idx = i * 32 + in_warp_tid
                    gv = cutlass.Float32(g[0, token, i_hv, k_idx]) + r_win[i]
                    sig = cute.arch.rcp_approx(
                        cutlass.Float32(1.0)
                        + cute.math.exp(-r_exp_A * gv, fastmath=True)
                    )
                    r_gk = lower_bound * sig
                    sG[i_t, k_idx] = r_gk
                    ring_g[ring_slot, i_hv, i_t, k_idx] = r_gk
    else:
        for _pi in cutlass.range_constexpr(3):
            if _pi < cutlass.min(p1_par, n_tok):
                for i in cutlass.range_constexpr(VEC_SIZE):
                    xn = cutlass.Float32(x_v[0, bos + _pi, i_hv, i * 32 + in_warp_tid])
                    r_win[0 * VEC_SIZE + i] = r_win[1 * VEC_SIZE + i]
                    r_win[1 * VEC_SIZE + i] = r_win[2 * VEC_SIZE + i]
                    r_win[2 * VEC_SIZE + i] = xn
        for step in cutlass.range_constexpr((T_LOOP + 3) // 4):
            i_t = p1_par + step * 4
            if cutlass.const_expr(T_LOOP % 4 == 0) or i_t < T_LOOP:
                token = bos + cutlass.min(i_t, n_tok - 1)
                for i in cutlass.range_constexpr(VEC_SIZE):
                    k_idx = i * 32 + in_warp_tid
                    xn = cutlass.Float32(x_v[0, token, i_hv, k_idx])
                    rc = (
                        r_win[0 * VEC_SIZE + i] * r_w[0 * VEC_SIZE + i]
                        + r_win[1 * VEC_SIZE + i] * r_w[1 * VEC_SIZE + i]
                        + r_win[2 * VEC_SIZE + i] * r_w[2 * VEC_SIZE + i]
                        + xn * r_w[3 * VEC_SIZE + i]
                    )
                    rc = rc * cute.arch.rcp_approx(
                        cutlass.Float32(1.0) + cute.math.exp(-rc, fastmath=True)
                    )
                    sVall[i_t * HEAD_DIM + k_idx] = rc
                    ring_rawv[ring_slot, i_hv, i_t, k_idx] = cutlass.BFloat16(rc)
                    r_win[0 * VEC_SIZE + i] = r_win[1 * VEC_SIZE + i]
                    r_win[1 * VEC_SIZE + i] = r_win[2 * VEC_SIZE + i]
                    r_win[2 * VEC_SIZE + i] = xn
                    for w in cutlass.range_constexpr(KERNEL_WIDTH - 1):
                        intermediate_conv_v[scratch_row, i_t, head_off + k_idx, w] = (
                            cutlass.BFloat16(r_win[w * VEC_SIZE + i])
                        )
                for _a in cutlass.range_constexpr(3):
                    nx = bos + cutlass.min(i_t + 1 + _a, T_LOOP - 1)
                    for i in cutlass.range_constexpr(VEC_SIZE):
                        xn = cutlass.Float32(x_v[0, nx, i_hv, i * 32 + in_warp_tid])
                        r_win[0 * VEC_SIZE + i] = r_win[1 * VEC_SIZE + i]
                        r_win[1 * VEC_SIZE + i] = r_win[2 * VEC_SIZE + i]
                        r_win[2 * VEC_SIZE + i] = xn

    # ---- Phase 2: 1xTF32 tcgen05 WY chunk form.
    tmem_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 16, tmem_holder)
    pool = cutlass.utils.TmemBufferPool(tmem_ptr, TMEM_COLS)
    tX_frag = tiled_mma1.make_fragment_A(
        tiled_mma1.partition_shape_A((HEAD_DIM, TILE_K))
    )
    tX = pool.allocate_tensor(tX_frag.layout, cutlass.Float32)
    tD1_frag = tiled_mma1.make_fragment_C(
        tiled_mma1.partition_shape_C((HEAD_DIM, 2 * T_PAD))
    )
    tD1 = pool.allocate_tensor(tD1_frag.layout, cutlass.Float32)
    tD3_frag = tiled_mma3.make_fragment_C(
        tiled_mma3.partition_shape_C((4 * T_PAD, T_PAD))
    )
    tD3 = pool.allocate_tensor(tD3_frag.layout, cutlass.Float32)
    tD4_frag = tiled_mma4.make_fragment_C(
        tiled_mma4.partition_shape_C((HEAD_DIM, T_PAD))
    )
    tD4 = pool.allocate_tensor(tD4_frag.layout, cutlass.Float32)

    st8 = cute.make_copy_atom(
        tcgen05.St32x32bOp(tcgen05.Repetition.x8), cutlass.Float32
    )
    thr_st8 = tcgen05.make_tmem_copy(st8, tX).get_slice(wg_tidx)
    tX_st8 = thr_st8.partition_D(tX)
    r8 = cute.make_rmem_tensor(thr_st8.partition_S(tX).shape[:-1], cutlass.Float32)

    # Stage S0 from TMA boxes in sRegion -> TMEM tX (wg owns 32 columns).
    v_row = wg_tidx
    vx = 4 * (wg_tidx % 8)
    sBoxf = cute.make_tensor(sRegion.iterator, cute.make_layout((REGION_FLOATS,)))
    sBoxh = cute.make_tensor(
        cute.recast_ptr(sRegion.iterator, dtype=cutlass.BFloat16),
        cute.make_layout((2 * REGION_FLOATS,)),
    )
    cute.arch.mbarrier_wait(mbar_ld, 0)
    for jj in cutlass.range_constexpr(4):
        if wg == jj:
            for c in cutlass.range_constexpr(4):
                if cutlass.const_expr(STATE_BF16):
                    chunk = (4 * (jj % 2) + c) ^ (wg_tidx % 8)
                    off_b = (jj // 2) * (HEAD_DIM * 64) + 64 * wg_tidx + 8 * chunk
                    for i in cutlass.range_constexpr(8):
                        r8[i] = cutlass.Float32(sBoxh[off_b + i])
                else:
                    off0 = jj * (HEAD_DIM * 32) + 32 * wg_tidx + ((8 * c) ^ vx)
                    off1 = jj * (HEAD_DIM * 32) + 32 * wg_tidx + ((8 * c + 4) ^ vx)
                    for i in cutlass.range_constexpr(4):
                        r8[i] = sBoxf[off0 + i]
                        r8[4 + i] = sBoxf[off1 + i]
                cute.copy(st8, r8, tX_st8[(None, None, None, 4 * jj + c)])
    cute.arch.fence_view_async_tmem_store()
    cute.arch.barrier()
    cute.arch.griddepcontrol_launch_dependents()

    # Build sB1 [32, 128], sA3 [64, 128], sB3 [16, 128] simultaneously in sRegion (56 KB).
    OFF_B1 = 0
    OFF_A3 = 2 * T_PAD * TILE_K
    OFF_B3 = OFF_A3 + 4 * T_PAD * TILE_K
    kq = tidx % TILE_K
    quarter = tidx // TILE_K
    t_mid = T_LOOP // 2
    r_G = cute.make_rmem_tensor(cute.make_layout((T_LOOP,)), cutlass.Float32)
    g_run = cutlass.Float32(0.0)
    for t in cutlass.range_constexpr(T_LOOP):
        g_run = g_run + sG[t, kq]
        r_G[t] = g_run
    g_mid = r_G[t_mid]
    exp_clamp = cutlass.Float32(87.0)
    ka = kq // 32
    kc = kq % 32
    b1_base = OFF_B1 + ka * (2 * T_PAD * 32)
    a3_base = OFF_A3 + ka * (4 * T_PAD * 32)
    b3_base = OFF_B3 + ka * (T_PAD * 32)
    for t in cutlass.range_constexpr(T_PAD):
        if quarter == t % 4:
            kt = cutlass.Float32(0.0)
            qt = cutlass.Float32(0.0)
            kf = cutlass.Float32(0.0)
            qf = cutlass.Float32(0.0)
            kb = cutlass.Float32(0.0)
            if cutlass.const_expr(t < T_LOOP):
                d_t = r_G[t] - g_mid
                e_t = cute.math.exp(-cute.arch.fmax(-d_t, -exp_clamp), fastmath=True)
                e_bt = cute.math.exp(-cute.arch.fmax(d_t, -exp_clamp), fastmath=True)
                eg_t = cute.math.exp(r_G[t], fastmath=True)
                k_t = sK[t, kq]
                q_t = sQ[t, kq]
                kt = k_t * eg_t
                qt = q_t * eg_t
                kf = k_t * e_t
                qf = q_t * e_t
                kb = k_t * e_bt
            xc = kc ^ (4 * (t % 8))
            sBoxf[b1_base + 32 * t + xc] = kt
            sBoxf[b1_base + 32 * (T_PAD + t) + xc] = qt
            sBoxf[a3_base + 32 * t + xc] = kf
            sBoxf[a3_base + 32 * (T_PAD + t) + xc] = qf
            sBoxf[a3_base + 32 * (2 * T_PAD + t) + xc] = cutlass.Float32(0.0)
            sBoxf[a3_base + 32 * (3 * T_PAD + t) + xc] = cutlass.Float32(0.0)
            sBoxf[b3_base + 32 * t + xc] = kb

    cute.arch.fence_view_async_shared()
    _tcgen05_fence_before()
    cute.arch.barrier()
    _tcgen05_fence_after()

    # Issue GEMM1 and GEMM3 back-to-back under one commit.
    tX_tf = cute.make_tensor(
        cute.recast_ptr(tX.iterator, dtype=cutlass.TFloat32), tX.layout
    )
    tCrB1 = tiled_mma1.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + OFF_B1, smem_layout_b1.inner, dtype=cutlass.TFloat32
            ),
            smem_layout_b1.outer,
        )
    )
    tCrA3 = tiled_mma3.make_fragment_A(
        cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + OFF_A3, smem_layout_a3.inner, dtype=cutlass.TFloat32
            ),
            smem_layout_a3.outer,
        )
    )
    tCrB3 = tiled_mma3.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + OFF_B3, smem_layout_b3.inner, dtype=cutlass.TFloat32
            ),
            smem_layout_b3.outer,
        )
    )
    if warp_idx == 0:
        tiled_mma1.set(tcgen05.Field.ACCUMULATE, False)
        for kb_i in cutlass.range_constexpr(TILE_K // 8):
            cute.gemm(
                tiled_mma1,
                tD1,
                tX_tf[(None, None, kb_i)],
                tCrB1[(None, None, kb_i, 0)],
                tD1,
            )
            tiled_mma1.set(tcgen05.Field.ACCUMULATE, True)
        tiled_mma3.set(tcgen05.Field.ACCUMULATE, False)
        for kb_i in cutlass.range_constexpr(TILE_K // 8):
            cute.gemm(
                tiled_mma3,
                tD3,
                tCrA3[(None, None, kb_i, 0)],
                tCrB3[(None, None, kb_i, 0)],
                tD3,
            )
            tiled_mma3.set(tcgen05.Field.ACCUMULATE, True)
        with cute.arch.elect_one():
            tcgen05.commit(mbar1)

    cute.arch.mbarrier_wait(mbar1, 0)
    _tcgen05_fence_after()

    # Copy D3 ([L; B]) to sRegion[0..1024), then wg 0 solves V' -> sA4, wg 1 stages B -> sB4.
    OFF_A4 = 4 * T_PAD * T_PAD
    OFF_B4 = OFF_A4 + HEAD_DIM * T_PAD
    sLB = cute.make_tensor(
        sRegion.iterator, cute.make_layout((4 * T_PAD, T_PAD), stride=(T_PAD, 1))
    )
    ld3 = cute.make_copy_atom(
        tcgen05.Ld16x128bOp(tcgen05.Repetition(T_PAD * 32 // 128)), cutlass.Float32
    )
    thr_ld3 = tcgen05.make_tmem_copy(ld3, tD3).get_slice(wg_tidx)
    tD3_ld = thr_ld3.partition_S(tD3)
    sLB3 = cute.make_tensor(
        sRegion.iterator,
        cute.make_layout(((4 * T_PAD, T_PAD), 1, 1), stride=((T_PAD, 1), 0, 0)),
    )
    tD3_sm = thr_ld3.partition_D(sLB3)
    rD3 = cute.make_rmem_tensor(tD3_sm.shape, cutlass.Float32)
    if wg == 0:
        cute.copy(ld3, tD3_ld, rD3)
        cute.arch.fence_view_async_tmem_load()
        cute.autovec_copy(rD3, tD3_sm)
    cute.arch.barrier()

    # Forward substitution on wg 0 (row v_row per thread) -> sA4 (SW64).
    ld16 = cute.make_copy_atom(
        tcgen05.Ld32x32bOp(tcgen05.Repetition.x16), cutlass.Float32
    )
    thr_ld1 = tcgen05.make_tmem_copy(ld16, tD1).get_slice(wg_tidx)
    tD1_ld = thr_ld1.partition_S(tD1)
    rD1_shape = thr_ld1.partition_D(tD1)[(None, 0, None, None)].shape
    rU0 = cute.make_rmem_tensor(rD1_shape, cutlass.Float32)
    rU0_flat = cute.make_tensor(rU0.iterator, cute.make_layout((T_PAD,)))
    if wg == 0:
        cute.copy(ld16, tD1_ld[(None, 0, None, None)], rU0)
        cute.arch.fence_view_async_tmem_load()
        r_V = cute.make_rmem_tensor(cute.make_layout((T_PAD,)), cutlass.Float32)
        for t in cutlass.range_constexpr(T_PAD):
            vp = cutlass.Float32(0.0)
            if cutlass.const_expr(t < T_LOOP):
                acc = cutlass.Float32(0.0)
                for s in cutlass.range_constexpr(t):
                    acc = acc + sLB[t, s] * r_V[s]
                vp = sBeta[t] * (sVall[t * HEAD_DIM + v_row] - rU0_flat[t] - acc)
            r_V[t] = vp
            sBoxf[OFF_A4 + _swz64_k16(v_row, t)] = vp
    # Stage lower-triangular B (s <= t) -> sB4 (SW64) on wg 1..2.
    if (tidx >= 128) & (tidx < 128 + T_PAD * T_PAD):
        t4 = (tidx - 128) // T_PAD
        s4 = (tidx - 128) % T_PAD
        bc = cutlass.Float32(0.0)
        if (t4 < T_LOOP) & (s4 <= t4):
            bc = sLB[T_PAD + t4, s4]
        sBoxf[OFF_B4 + _swz64_k16(t4, s4)] = bc

    cute.arch.fence_view_async_shared()
    _tcgen05_fence_before()
    cute.arch.barrier()
    _tcgen05_fence_after()

    # GEMM4: D4 = V' @ B^T (128 x 16).
    tCrA4 = tiled_mma4.make_fragment_A(
        cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + OFF_A4, smem_layout_a4.inner, dtype=cutlass.TFloat32
            ),
            smem_layout_a4.outer,
        )
    )
    tCrB4 = tiled_mma4.make_fragment_B(
        cute.make_tensor(
            cute.recast_ptr(
                sRegion.iterator + OFF_B4, smem_layout_b4.inner, dtype=cutlass.TFloat32
            ),
            smem_layout_b4.outer,
        )
    )
    if warp_idx == 0:
        tiled_mma4.set(tcgen05.Field.ACCUMULATE, False)
        for kb_i in cutlass.range_constexpr(T_PAD // 8):
            cute.gemm(
                tiled_mma4,
                tD4,
                tCrA4[(None, None, kb_i, 0)],
                tCrB4[(None, None, kb_i, 0)],
                tD4,
            )
            tiled_mma4.set(tcgen05.Field.ACCUMULATE, True)
        with cute.arch.elect_one():
            tcgen05.commit(mbar4)

    # Pre-load onorm inputs while GEMM4 executes.
    r_og = cute.make_rmem_tensor(cute.make_layout((VEC_SIZE,)), cutlass.Float32)
    r_ow = cute.make_rmem_tensor(cute.make_layout((VEC_SIZE,)), cutlass.Float32)
    if cutlass.const_expr(APPLY_ONORM):
        if warp_idx < T_LOOP:
            tok_o = bos + cutlass.min(warp_idx, n_tok - 1)
            for i in cutlass.range_constexpr(VEC_SIZE):
                v_i = i * 32 + in_warp_tid
                r_og[i] = cutlass.Float32(onorm_g[0, tok_o, i_hv, v_i])
                r_ow[i] = cutlass.Float32(onorm_weight[v_i])

    cute.arch.mbarrier_wait(mbar4, 0)
    _tcgen05_fence_after()

    # Combine O = O0 + D4 into sVall (reused as output tile), then free TMEM.
    lane_hi = (warp_idx % 4) << 21
    d1q_col = cutlass.Int32(tD1.iterator.toint()) + lane_hi + T_PAD
    d4_col = cutlass.Int32(tD4.iterator.toint()) + lane_hi
    for jw in cutlass.range_constexpr((T_LOOP + 3) // 4):
        t_out = wg + 4 * jw
        if cutlass.const_expr(T_LOOP % 4 == 0) or t_out < T_LOOP:
            o_val = _tmem_ld_x1(d1q_col + t_out) + _tmem_ld_x1(d4_col + t_out)
            cute.arch.fence_view_async_tmem_load()
            if cutlass.const_expr(APPLY_ONORM):
                sVall[t_out * HEAD_DIM + v_row] = o_val
            else:
                if t_out < n_tok:
                    o[0, bos + t_out, i_hv, v_row] = cutlass.BFloat16(o_val)
    _tcgen05_fence_before()
    cute.arch.barrier()
    if warp_idx == 0:
        _tcgen05_fence_after()
        cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS)

    if cutlass.const_expr(APPLY_ONORM):
        if warp_idx < T_LOOP:
            sumsq = cutlass.Float32(0.0)
            for i in cutlass.range_constexpr(VEC_SIZE):
                _o = sVall[warp_idx * HEAD_DIM + i * 32 + in_warp_tid]
                r_tmp[i] = _o
                sumsq += _o * _o
            for offset in [16, 8, 4, 2, 1]:
                sumsq += cute.arch.shuffle_sync_bfly(
                    sumsq, offset=offset, mask=-1, mask_and_clamp=31
                )
            rms = cute.math.rsqrt(
                sumsq / cutlass.Float32(HEAD_DIM) + onorm_eps, fastmath=True
            )
            if warp_idx < n_tok:
                for i in cutlass.range_constexpr(VEC_SIZE):
                    v_i = i * 32 + in_warp_tid
                    gate = cute.arch.rcp_approx(
                        cutlass.Float32(1.0) + cute.math.exp(-r_og[i], fastmath=True)
                    )
                    o[0, bos + warp_idx, i_hv, v_i] = cutlass.BFloat16(
                        r_tmp[i] * rms * r_ow[i] * gate
                    )


@cute.jit
def _run_kda_decode_mtp_wy(
    h0: cute.Tensor,
    x_q: cute.Tensor,
    x_k: cute.Tensor,
    x_v: cute.Tensor,
    w_q: cute.Tensor,
    w_k: cute.Tensor,
    w_v: cute.Tensor,
    cs_q: cute.Tensor,
    cs_k: cute.Tensor,
    cs_v: cute.Tensor,
    A_log: cute.Tensor,
    g: cute.Tensor,
    dt_bias: cute.Tensor,
    beta: cute.Tensor,
    out: cute.Tensor,
    intermediate_state_indices: cute.Tensor,
    intermediate_conv_q: cute.Tensor,
    intermediate_conv_k: cute.Tensor,
    intermediate_conv_v: cute.Tensor,
    ring_rawv: cute.Tensor,
    ring_rawk: cute.Tensor,
    ring_g: cute.Tensor,
    ring_beta: cute.Tensor,
    onorm_g: cute.Tensor,
    onorm_weight: cute.Tensor,
    ring_indices: cute.Tensor,
    ssm_state_indices: cute.Tensor,
    cu_seqlens: cute.Tensor,
    scale: cutlass.Constexpr[float],
    H: cutlass.Constexpr[int],
    N: cutlass.Constexpr[int],
    NUM_SPEC: cutlass.Constexpr[int],
    lower_bound: cutlass.Constexpr[float],
    SEPARATE_RING_INDEX: cutlass.Constexpr[bool],
    APPLY_ONORM: cutlass.Constexpr[bool],
    onorm_eps: cutlass.Constexpr[float],
    STATE_BF16: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    f32 = cutlass.Float32
    state_dtype = h0.element_type
    box_cols = 128 // (state_dtype.width // 8)
    box_atom = sm100_utils.make_smem_layout_atom(
        tcgen05.SmemLayoutAtomKind.K_SW128, state_dtype
    )
    box_layout = cute.tile_to_shape(box_atom, (HEAD_DIM, box_cols), order=(0, 1))
    tma_atom_l, mS_tma = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        _state_tiles_tma(h0),
        box_layout,
        (HEAD_DIM, box_cols),
    )

    def mma(shape_mn, source):
        return sm100_utils.make_trivial_tiled_mma(
            f32,
            OperandMajorMode.K,
            OperandMajorMode.K,
            f32,
            tcgen05.CtaGroup.ONE,
            shape_mn,
            source,
        )

    tiled_mma1 = mma((HEAD_DIM, 2 * T_PAD), tcgen05.OperandSource.TMEM)
    smem_layout_b1 = sm100_utils.make_smem_layout_b(
        tiled_mma1, (HEAD_DIM, 2 * T_PAD, TILE_K), f32, 1
    )
    tiled_mma3 = mma((4 * T_PAD, T_PAD), tcgen05.OperandSource.SMEM)
    smem_layout_a3 = sm100_utils.make_smem_layout_a(
        tiled_mma3, (4 * T_PAD, T_PAD, TILE_K), f32, 1
    )
    smem_layout_b3 = sm100_utils.make_smem_layout_b(
        tiled_mma3, (4 * T_PAD, T_PAD, TILE_K), f32, 1
    )
    tiled_mma4 = mma((HEAD_DIM, T_PAD), tcgen05.OperandSource.SMEM)
    smem_layout_a4 = sm100_utils.make_smem_layout_a(
        tiled_mma4, (HEAD_DIM, T_PAD, T_PAD), f32, 1
    )
    smem_layout_b4 = sm100_utils.make_smem_layout_b(
        tiled_mma4, (HEAD_DIM, T_PAD, T_PAD), f32, 1
    )

    t_loop = 1 + NUM_SPEC
    smem_bytes = (REGION_FLOATS + 4 * t_loop * HEAD_DIM + t_loop) * 4 + 512
    kda_decode_mtp_wy_kernel(
        tma_atom_l,
        mS_tma,
        box_layout,
        tiled_mma1,
        smem_layout_b1,
        tiled_mma3,
        smem_layout_a3,
        smem_layout_b3,
        tiled_mma4,
        smem_layout_a4,
        smem_layout_b4,
        x_q,
        x_k,
        x_v,
        w_q,
        w_k,
        w_v,
        cs_q,
        cs_k,
        cs_v,
        A_log,
        g,
        dt_bias,
        beta,
        out,
        intermediate_state_indices,
        intermediate_conv_q,
        intermediate_conv_k,
        intermediate_conv_v,
        ring_rawv,
        ring_rawk,
        ring_g,
        ring_beta,
        onorm_g,
        onorm_weight,
        ring_indices,
        ssm_state_indices,
        cu_seqlens,
        scale,
        NUM_SPEC,
        lower_bound,
        SEPARATE_RING_INDEX,
        APPLY_ONORM,
        onorm_eps,
        STATE_BF16,
    ).launch(
        grid=(H, N, 1),
        block=[NUM_THREADS, 1, 1],
        smem=smem_bytes,
        stream=stream,
        use_pdl=True,
        min_blocks_per_mp=2,
    )


_WY_COMPILED = get_jit_cache(
    "kimi_k3_kda_mtp_verify_wy",
    source_paths=(__file__,),
    enable_tvm_ffi=False,
)


def _fits_32bit_stride(tensor):
    max_offset = int(tensor.storage_offset())
    for size, stride in zip(tensor.shape, tensor.stride()):
        if abs(int(stride)) > 2**31 - 1:
            return False
        if size:
            max_offset += (int(size) - 1) * abs(int(stride))
            if max_offset > 2**31 - 1:
                return False
    return True


def _cute_tensor(tensor, *, dynamic=True, fits_32bit_stride=None):
    if tensor.requires_grad:
        tensor = tensor.detach()
    if fits_32bit_stride is None:
        fits_32bit_stride = _fits_32bit_stride(tensor)
    value = from_dlpack(
        tensor,
        assumed_align=16,
        use_32bit_stride=fits_32bit_stride,
    )
    leading_dim = next(
        (dim for dim, stride in enumerate(tensor.stride()) if stride == 1), None
    )
    if not dynamic or leading_dim is None:
        return value
    return value.mark_layout_dynamic(leading_dim)


def fused_kda_decode_mtp_wy(
    *,
    x_q,
    x_k,
    x_v,
    w_q,
    w_k,
    w_v,
    cs_q,
    cs_k,
    cs_v,
    g,
    beta,
    A_log,
    dt_bias,
    recurrent_state,
    intermediate_state_indices,
    intermediate_conv_q,
    intermediate_conv_k,
    intermediate_conv_v,
    ssm_state_indices,
    cu_seqlens,
    lower_bound,
    replayssm_rawv,
    replayssm_rawk,
    replayssm_g,
    replayssm_beta,
    scale=None,
    onorm_gate=None,
    onorm_weight=None,
    onorm_eps=None,
    replayssm_ring_indices=None,
):
    import torch

    H = x_q.shape[2]
    N = cu_seqlens.numel() - 1
    T = x_q.shape[1]
    num_spec = T // N - 1
    if not (1 <= num_spec <= MAX_NUM_SPEC):
        raise ValueError(
            f"WY verify requires 1 <= num_spec <= {MAX_NUM_SPEC}, got {num_spec}"
        )
    if scale is None:
        scale = TILE_K**-0.5
    apply_onorm = (
        onorm_gate is not None and onorm_weight is not None and onorm_eps is not None
    )
    separate_ring_index = replayssm_ring_indices is not None
    state_bf16 = recurrent_state.dtype == torch.bfloat16
    out = torch.empty_like(x_v)
    args = (
        recurrent_state,
        x_q,
        x_k,
        x_v,
        w_q,
        w_k,
        w_v,
        cs_q,
        cs_k,
        cs_v,
        A_log,
        g,
        dt_bias,
        beta,
        out,
        intermediate_state_indices,
        intermediate_conv_q,
        intermediate_conv_k,
        intermediate_conv_v,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        onorm_gate if apply_onorm else x_v,
        onorm_weight if apply_onorm else dt_bias,
        replayssm_ring_indices if separate_ring_index else ssm_state_indices,
        ssm_state_indices,
        cu_seqlens,
    )
    fits_32bit = tuple(_fits_32bit_stride(t) for t in args)
    key = (
        current_arch().cuda.capability,
        H,
        N,
        num_spec,
        separate_ring_index,
        apply_onorm,
        float(onorm_eps) if apply_onorm else 0.0,
        float(scale),
        float(lower_bound),
        state_bf16,
        *(
            (t.device, t.dtype, tuple(t.shape), tuple(t.stride()), fits)
            for t, fits in zip(args, fits_32bit)
        ),
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    compiled = _WY_COMPILED[key] if key in _WY_COMPILED else None
    if compiled is None:
        cute_args = tuple(
            _cute_tensor(t, dynamic=False, fits_32bit_stride=fits)
            for t, fits in zip(args, fits_32bit)
        )
        compiled = cute.compile(
            _run_kda_decode_mtp_wy,
            *cute_args,
            scale=float(scale),
            H=H,
            N=N,
            NUM_SPEC=num_spec,
            lower_bound=float(lower_bound),
            SEPARATE_RING_INDEX=separate_ring_index,
            APPLY_ONORM=apply_onorm,
            onorm_eps=float(onorm_eps) if apply_onorm else 0.0,
            STATE_BF16=state_bf16,
            stream=stream,
            options="--opt-level 3",
        )
        _WY_COMPILED[key] = compiled
    compiled(
        *(_cute_tensor(t, fits_32bit_stride=fits) for t, fits in zip(args, fits_32bit)),
        stream,
    )
    return out
