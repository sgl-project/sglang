"""SM90 multi-row hc_mix stats for DeepSeek-V4.1, bitwise the split-K partials of
``mhc.hc_mix_stats`` followed by the TileLang ``hc_split_sinkhorn``.

The partials come from one of three kernels that write the same bits, picked by the
row count: the production ``_hc_mix_stats_partial_kernel``, its tf32x3 dot written
out (``_hc_mix_stats_partial_v2_kernel``), or the wgmma kernel in
``mhc_mix_wgmma``. The reduce and the sinkhorn run in one Gluon kernel
(``mhc_reduce_sinkhorn``). A row's bits therefore do not depend on the batch size,
and the row thresholds, which the caller passes, move only time. The caller
guarantees an SM90 device, where these lowerings were checked.
"""

import os
from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.layernorm.mhc import (
    _HC_MIX_BLOCK_K,
    _HC_MIX_DOT_PRECISION,
    _HC_MIX_NUM_STAGES,
    _HC_MIX_NUM_WARPS,
    _block_m_for,
    _hc_mix_stats_partial_kernel,
    _num_slices_for,
)
from sglang.srt.environ import envs

_WGMMA_MAX_MIX = 32
# Launch-only (like BLOCK_M); the fastest measured on H20 below the wgmma rows.
_V2_NUM_WARPS = 4
_V2_NUM_STAGES = 1

# Pre-zeroed int32 arrival-counter pool for single-launch last-CTA reduction.
# Each CUDA stream gets _COUNTER_RING 8 KiB (128B-cacheline-disjoint) slots of
# _COUNTER_STRIDE int32s (covering grid_m <= 2048, i.e. M <= 65536). Every
# launch resets its own cnt_ptr[pid_m] back to 0 in the last CTA, so CUDA Graph
# capture needs no memset and 100+ consecutive replays never drift or race
# between main_stream and hc_stats_stream.
_COUNTER_RING = 4
_COUNTER_STRIDE = 2048
_stream_counter_rings: Dict[Tuple[int, int], torch.Tensor] = {}
_stream_ring_step: Dict[Tuple[int, int], int] = {}
_retired_counters: List[torch.Tensor] = []


def mhc_single_launch_enabled() -> bool:
    """Whether SGLANG_OPT_DSV41_MHC_SINGLE_LAUNCH (default off on H20 where 2-kernel
    PDL v2+Sinkhorn achieves higher 78-SM occupancy: 15.35 us vs 20.41 us at M=80)
    fuses partial v2 and reduce+sinkhorn into a single SM90 kernel launch."""
    return os.environ.get("SGLANG_OPT_DSV41_MHC_SINGLE_LAUNCH", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _effective_wgmma_min_rows(wgmma_min_rows: Optional[int]) -> Optional[int]:
    raw = os.environ.get("SGLANG_OPT_DSV41_MHC_SINGLE_LAUNCH_WGMMA_MIN", "").strip()
    if raw:
        if raw.lower() in ("none", "off", "-1"):
            return None
        return int(raw)
    return wgmma_min_rows


def _get_mhc_counters(dev: torch.device, grid_m: int) -> Optional[torch.Tensor]:
    """Return a zeroed int32 counter slice of length >= grid_m isolated per
    (device, cuda_stream) and initialized on that stream with ring rotation."""
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    is_capturing = torch.cuda.is_current_stream_capturing()
    stream_handle = torch.cuda.current_stream(dev).cuda_stream
    skey = (dev_idx, stream_handle)
    ring = _stream_counter_rings.get(skey)
    if ring is None or ring.shape[1] < grid_m:
        if is_capturing:
            # Never allocate into a private CUDAGraph pool or emit a captured memset.
            return None
        if ring is not None:
            _retired_counters.append(ring)
        stride = max(_COUNTER_STRIDE, triton.next_power_of_2(grid_m))
        ring = torch.zeros(
            (_COUNTER_RING, stride),
            dtype=torch.int32,
            device=dev,
        )
        _stream_counter_rings[skey] = ring

    step = _stream_ring_step.get(skey, 0)
    _stream_ring_step[skey] = step + 1
    return ring[step % _COUNTER_RING]


@triton.jit
def _tf32_rna(v):
    # The rounding Triton's tf32x3 lowering (F32DotTC) applies to the "big" halves.
    return tl.inline_asm_elementwise(
        "cvt.rna.tf32.f32 $0, $1;",
        "=r,r",
        [v],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _sigmoid_nvcc_tl(t):
    # Exact nvcc PTX sequence from mhc_reduce_sinkhorn._sigmoid_nvcc:
    # 1 / (1 + expf(0 - t)) with final expf multiply contracted into "+ 1".
    return tl.inline_asm_elementwise(
        """
        {
        .reg .f32 x, a, b, c, d, e, f, g;
        .reg .b32 n;
        mov.f32 a, 0f00000000;
        sub.f32 x, a, $1;
        fma.rn.f32 a, x, 0f3BBB989D, 0f3F000000;
        cvt.sat.f32.f32 a, a;
        fma.rm.f32 b, a, 0f437C0000, 0f4B400001;
        add.f32 c, b, 0fCB40007F;
        neg.f32 c, c;
        fma.rn.f32 d, x, 0f3FB8AA3B, c;
        fma.rn.f32 d, x, 0f32A57060, d;
        mov.b32 n, b;
        shl.b32 n, n, 23;
        mov.b32 e, n;
        ex2.approx.ftz.f32 f, d;
        fma.rn.f32 g, f, e, 0f3F800000;
        rcp.rn.f32 $0, g;
        }
        """,
        "=r,r",
        [t],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _expf_nvcc_tl(x):
    # Exact non-fast-math libdevice expf PTX from mhc_reduce_sinkhorn._expf_nvcc.
    # mul.rn prevents ptxas from contracting into the following Sinkhorn row sum.
    return tl.inline_asm_elementwise(
        """
        {
        .reg .f32 a, b, c, d, e, f;
        .reg .b32 n;
        fma.rn.f32 a, $1, 0f3BBB989D, 0f3F000000;
        cvt.sat.f32.f32 a, a;
        fma.rm.f32 b, a, 0f437C0000, 0f4B400001;
        add.f32 c, b, 0fCB40007F;
        neg.f32 c, c;
        fma.rn.f32 d, $1, 0f3FB8AA3B, c;
        fma.rn.f32 d, $1, 0f32A57060, d;
        mov.b32 n, b;
        shl.b32 n, n, 23;
        mov.b32 e, n;
        ex2.approx.ftz.f32 f, d;
        mul.rn.f32 $0, f, e;
        }
        """,
        "=r,r",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _div_rn_tl(a, b):
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _fadd_rn_tl(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _fmul_rn_tl(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _bfly_row_max4(x, BLOCK_M: tl.constexpr):
    """Row max over axis=2 of [BLOCK_M, 4, 4] matching TileLang/Gluon shfl.bfly
    xor 2 then xor 1, starting from -inf. Each step is a size-2 max, so the
    result is independent of Triton's tensor layout."""
    t = tl.maximum(x, float("-inf"))
    t = tl.max(tl.reshape(t, (BLOCK_M, 4, 2, 2)), axis=2)
    return tl.max(t, axis=2)


@triton.jit
def _bfly_row_sum4(x, BLOCK_M: tl.constexpr):
    """Row sum over axis=2 of [BLOCK_M, 4, 4] matching shfl.bfly xor 2 then xor 1:
    (x[..., 0] + x[..., 2]) + (x[..., 1] + x[..., 3])."""
    t = tl.sum(tl.reshape(x, (BLOCK_M, 4, 2, 2)), axis=2)
    return tl.sum(t, axis=2)


@triton.jit
def _bfly_col_sum4(x, BLOCK_M: tl.constexpr):
    """Column sum over axis=1 of [BLOCK_M, 4, 4] matching shfl.bfly xor 8 then xor 4:
    (x[:, 0, :] + x[:, 2, :]) + (x[:, 1, :] + x[:, 3, :])."""
    t = tl.sum(tl.reshape(x, (BLOCK_M, 2, 2, 4)), axis=1)
    return tl.sum(t, axis=1)


@triton.jit
def _reduce_sinkhorn_last_cta(
    part_mix_ptr,
    part_sq_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    mixes_ptr,
    M,
    pid_m,
    inv_k,
    rms_eps,
    MIX: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    WRITE_MIXES: tl.constexpr,
):
    """Exact slice-0..NUM_SLICES-1 FP32 reduction + RMS scaling + TileLang-bitwise
    Sinkhorn executed by the last arriving CTA of row tile ``pid_m``.

    Takes only 0D scalars/pointers from Phase 1 so Phase 1's tensor SSA layout
    is completely unperturbed.
    """
    tl.static_assert(MIX == 24, "Sinkhorn layout expects HC=4, MIX=24")
    r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    g8 = tl.arange(0, 8)
    c4 = tl.arange(0, 4)
    # Groups 0..3 load comb rows (cols 8..23); groups 4, 5 load pre, post (cols 0..7);
    # groups 6, 7 are masked padding. Every [g8, 0..3] group is 16-byte aligned.
    src_g = tl.where(g8 < 4, g8 + 2, g8 - 4)
    mix_off = r[:, None, None] * MIX + src_g[None, :, None] * 4 + c4[None, None, :]
    r_ok = r < M
    mix_mask = r_ok[:, None, None] & (g8 < 6)[None, :, None] & (c4 < 4)[None, None, :]
    stride_sm = M * MIX

    acc_mix = tl.zeros([BLOCK_M, 8, 4], dtype=tl.float32)
    acc_sq = tl.zeros([BLOCK_M], dtype=tl.float32)

    if NUM_SLICES % 4 == 0:
        for s0 in range(0, NUM_SLICES, 4):
            m0 = tl.load(
                part_mix_ptr + (s0 + 0) * stride_sm + mix_off,
                mask=mix_mask,
                other=0.0,
                cache_modifier=".cg",
            )
            m1 = tl.load(
                part_mix_ptr + (s0 + 1) * stride_sm + mix_off,
                mask=mix_mask,
                other=0.0,
                cache_modifier=".cg",
            )
            m2 = tl.load(
                part_mix_ptr + (s0 + 2) * stride_sm + mix_off,
                mask=mix_mask,
                other=0.0,
                cache_modifier=".cg",
            )
            m3 = tl.load(
                part_mix_ptr + (s0 + 3) * stride_sm + mix_off,
                mask=mix_mask,
                other=0.0,
                cache_modifier=".cg",
            )
            q0 = tl.load(
                part_sq_ptr + (s0 + 0) * M + r,
                mask=r_ok,
                other=0.0,
                cache_modifier=".cg",
            )
            q1 = tl.load(
                part_sq_ptr + (s0 + 1) * M + r,
                mask=r_ok,
                other=0.0,
                cache_modifier=".cg",
            )
            q2 = tl.load(
                part_sq_ptr + (s0 + 2) * M + r,
                mask=r_ok,
                other=0.0,
                cache_modifier=".cg",
            )
            q3 = tl.load(
                part_sq_ptr + (s0 + 3) * M + r,
                mask=r_ok,
                other=0.0,
                cache_modifier=".cg",
            )
            acc_mix = _fadd_rn_tl(acc_mix, m0)
            acc_mix = _fadd_rn_tl(acc_mix, m1)
            acc_mix = _fadd_rn_tl(acc_mix, m2)
            acc_mix = _fadd_rn_tl(acc_mix, m3)
            acc_sq = _fadd_rn_tl(acc_sq, q0)
            acc_sq = _fadd_rn_tl(acc_sq, q1)
            acc_sq = _fadd_rn_tl(acc_sq, q2)
            acc_sq = _fadd_rn_tl(acc_sq, q3)
    else:
        for s in tl.static_range(NUM_SLICES):
            ms = tl.load(
                part_mix_ptr + s * stride_sm + mix_off,
                mask=mix_mask,
                other=0.0,
                cache_modifier=".cg",
            )
            qs = tl.load(
                part_sq_ptr + s * M + r,
                mask=r_ok,
                other=0.0,
                cache_modifier=".cg",
            )
            acc_mix = _fadd_rn_tl(acc_mix, ms)
            acc_sq = _fadd_rn_tl(acc_sq, qs)

    # Same RMS expression as _hc_mix_stats_reduce_kernel / mhc_reduce_sinkhorn
    # (fma, sqrt.approx, div.full), followed by mul.rn.f32.
    rsqrt = 1.0 / tl.sqrt(acc_sq * inv_k + rms_eps)
    mix = _fmul_rn_tl(acc_mix, rsqrt[:, None, None])
    if WRITE_MIXES:
        tl.store(mixes_ptr + mix_off, mix, mask=mix_mask)

    comb, pp_idle = tl.split(
        tl.permute(tl.reshape(mix, (BLOCK_M, 2, 4, 4)), (0, 2, 3, 1))
    )

    j3 = tl.arange(0, 4)[None, :, None]
    k3 = tl.arange(0, 4)[None, None, :]
    jk = j3 * 4 + k3
    rmask = r_ok[:, None, None]

    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    pp_base = tl.load(base_ptr + jk, mask=(j3 < 2) & (k3 < 4), other=0.0)
    c_base = tl.load(base_ptr + 8 + jk)

    sig = _sigmoid_nvcc_tl(tl.fma(pp_idle, tl.where(j3 == 0, s0, s1), pp_base))
    pp = tl.where(j3 == 0, sig + EPS, sig + sig)
    out_off = r[:, None, None] * 4 + j3 * 0 + k3
    tl.store(pre_ptr + out_off, pp, mask=rmask & (j3 == 0) & (k3 < 4))
    tl.store(post_ptr + out_off, pp, mask=rmask & (j3 == 1) & (k3 < 4))

    comb = tl.fma(comb, s2, c_base)
    row_max = _bfly_row_max4(comb, BLOCK_M)
    comb = _expf_nvcc_tl(comb - row_max[:, :, None])
    comb = _div_rn_tl(comb, _bfly_row_sum4(comb, BLOCK_M)[:, :, None]) + EPS
    comb = _div_rn_tl(comb, _bfly_col_sum4(comb, BLOCK_M)[:, None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        comb = _div_rn_tl(comb, _bfly_row_sum4(comb, BLOCK_M)[:, :, None] + EPS)
        comb = _div_rn_tl(comb, _bfly_col_sum4(comb, BLOCK_M)[:, None, :] + EPS)
    tl.store(comb_ptr + r[:, None, None] * 16 + jk, comb, mask=rmask & (jk < 16))


@triton.jit
def _hc_mix_sq_tree64(
    x_tile,
    x_ptr,
    offs_m,
    mask_m,
    x_stride_m,
    k0,
    BLOCK_M: tl.constexpr,
    REUSE_X: tl.constexpr,
):
    """sum(x[rows, k0:k0 + 64]^2) with the reduction tree the production kernel's
    tl.sum lowers to on SM90 (x tile sizePerThread [1, 1], threadsPerWarp [1, 32],
    two warps along K): per 32-wide half, lane 0's butterfly whose first stage is
    contracted to fma(x_j, x_j, x_{j+16}^2), then offsets 8, 4, 2, 1, then the sum
    of the two halves. Every step below is one fp32 add of two values (a size-2
    sum), so the result does not depend on the layout Triton picks here."""
    if REUSE_X:
        # Within each 32-wide half, pair lane j with lane j+16 for the first FMA.
        halves = tl.reshape(x_tile, (BLOCK_M, 2, 2, 16))
        own, partner = tl.split(tl.permute(halves, (0, 1, 3, 2)))
    else:
        h = tl.arange(0, 2)
        j = tl.arange(0, 16)
        ptrs = (
            x_ptr
            + offs_m[:, None, None] * x_stride_m
            + k0
            + h[None, :, None] * 32
            + j[None, None, :]
        )
        msk = mask_m[:, None, None]
        own = tl.load(ptrs, mask=msk, other=0.0).to(tl.float32)
        partner = tl.load(ptrs + 16, mask=msk, other=0.0).to(tl.float32)
    a = tl.fma(own, own, partner * partner)
    b = tl.sum(tl.reshape(a, (BLOCK_M, 2, 2, 8)), axis=2)
    c = tl.sum(tl.reshape(b, (BLOCK_M, 2, 2, 4)), axis=2)
    d = tl.sum(tl.reshape(c, (BLOCK_M, 2, 2, 2)), axis=2)
    e = tl.sum(d, axis=2)
    return tl.sum(e, axis=1)


@triton.jit
def _hc_mix_stats_partial_v2_kernel(
    x_ptr,
    w_ptr,
    part_mix_ptr,
    part_sq_ptr,
    M,
    K,
    x_stride_m,
    w_stride_n,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_PER_SLICE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    # This signature is also used by the recorded SM90 offline JIT manifest.
    _hc_mix_stats_partial_v2_impl(
        x_ptr,
        w_ptr,
        part_mix_ptr,
        part_sq_ptr,
        M,
        K,
        x_stride_m,
        w_stride_n,
        MIX,
        MIX_PAD,
        NUM_SLICES,
        BLOCK_M,
        BLOCK_K,
        K_PER_SLICE,
        USE_PDL,
        REUSE_X=False,
    )


@triton.jit
def _hc_mix_stats_partial_v2_impl(
    x_ptr,
    w_ptr,
    part_mix_ptr,
    part_sq_ptr,
    M,
    K,
    x_stride_m,
    w_stride_n,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_PER_SLICE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    REUSE_X: tl.constexpr = True,
):
    """``_hc_mix_stats_partial_kernel`` with its tf32x3 dot written out, for bf16 x.

    On SM8x/9x Triton lowers dot(a, b, acc, "tf32x3") to
        dot(aBig, bBig, nanz(dot(aBig, bSmall, dot(aSmall, bBig, 0)))) + acc
    with xBig = cvt.rna.tf32(x) and xSmall = x - xBig. x is loaded from bf16, which
    tf32 represents exactly, so aBig == x and aSmall == +0, and dot(+0, bBig, +0) is
    +0 -- the same accumulator the aBig*bSmall chain starts from. Each output element
    therefore sees the same mma.sync operands, chain order and rounding as the
    production kernel for finite x and W (|W| below the tf32 overflow threshold);
    non-finite inputs give non-finite outputs either way, possibly another inf/NaN.

    x and W load through a constexpr slice offset (vectorized; K_PER_SLICE ==
    K // NUM_SLICES, a BLOCK_K multiple), and the sum of squares is
    ``_hc_mix_sq_tree64``, the production reduction tree spelled out.
    """
    tl.static_assert(BLOCK_K == 64, "_hc_mix_sq_tree64 spells out a 64-wide tile")
    pid_m = tl.program_id(0)
    slice_id = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, MIX_PAD)
    mask_m = offs_m < M
    mask_n = offs_n < MIX
    k_per_slice = K // NUM_SLICES
    acc = tl.zeros([BLOCK_M, MIX_PAD], dtype=tl.float32)
    sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for kb in tl.range(0, k_per_slice, BLOCK_K):
        offs_k = slice_id * K_PER_SLICE + kb + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * x_stride_m + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        w_tile = tl.load(
            w_ptr + offs_n[None, :] * w_stride_n + offs_k[:, None],
            mask=mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        w_big = _tf32_rna(w_tile)
        w_small = w_tile - w_big
        d = tl.dot(x_tile, w_small, input_precision="tf32")
        d = tl.where(d != d, 0.0, d)
        d = tl.dot(x_tile, w_big, d, input_precision="tf32")
        acc = d + acc
        sq += _hc_mix_sq_tree64(
            x_tile,
            x_ptr,
            offs_m,
            mask_m,
            x_stride_m,
            slice_id * K_PER_SLICE + kb,
            BLOCK_M,
            REUSE_X,
        )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(
        part_mix_ptr + (slice_id * M + offs_m[:, None]) * MIX + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )
    tl.store(part_sq_ptr + slice_id * M + offs_m, sq, mask=mask_m)


@triton.jit
def _hc_mix_stats_fused_v2_sinkhorn_kernel(
    x_ptr,
    w_ptr,
    part_mix_ptr,
    part_sq_ptr,
    cnt_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    mixes_ptr,
    M,
    K,
    x_stride_m,
    w_stride_n,
    inv_k,
    rms_eps,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_PER_SLICE: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    WRITE_MIXES: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    REUSE_X: tl.constexpr = False,
):
    """Single-launch SM90 fusion of ``_hc_mix_stats_partial_v2_kernel`` and
    ``_hc_mix_reduce_sinkhorn_tl_kernel``, bit-for-bit equal to running the two
    kernels sequentially.

    Each CTA ``(pid_m, slice_id)`` writes its slice partials to L2 with ``.cg``,
    synchronizes all warps via ``tl.debug_barrier()``, and increments scalar
    ``cnt_ptr + pid_m`` once per CTA with ``acq_rel`` GPU-scope semantics. Only
    the last arriving slice CTA (``arrived == NUM_SLICES - 1``) executes the
    slice-0..NUM_SLICES-1 FP32 sum + TileLang-PTX butterfly Sinkhorn, then resets
    ``cnt_ptr[pid_m] = 0`` so CUDA Graph replays require zero ``memset``.
    """
    tl.static_assert(BLOCK_K == 64, "_hc_mix_sq_tree64 spells out a 64-wide tile")
    pid_m = tl.program_id(0)
    slice_id = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, MIX_PAD)
    mask_m = offs_m < M
    mask_n = offs_n < MIX
    k_per_slice = K // NUM_SLICES
    acc = tl.zeros([BLOCK_M, MIX_PAD], dtype=tl.float32)
    sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for kb in tl.range(0, k_per_slice, BLOCK_K):
        offs_k = slice_id * K_PER_SLICE + kb + tl.arange(0, BLOCK_K)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * x_stride_m + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        w_tile = tl.load(
            w_ptr + offs_n[None, :] * w_stride_n + offs_k[:, None],
            mask=mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        w_big = _tf32_rna(w_tile)
        w_small = w_tile - w_big
        d = tl.dot(x_tile, w_small, input_precision="tf32")
        d = tl.where(d != d, 0.0, d)
        d = tl.dot(x_tile, w_big, d, input_precision="tf32")
        acc = d + acc
        sq += _hc_mix_sq_tree64(
            x_tile,
            x_ptr,
            offs_m,
            mask_m,
            x_stride_m,
            slice_id * K_PER_SLICE + kb,
            BLOCK_M,
            REUSE_X,
        )
    tl.store(
        part_mix_ptr + (slice_id * M + offs_m[:, None]) * MIX + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
        cache_modifier=".cg",
    )
    tl.store(
        part_sq_ptr + slice_id * M + offs_m,
        sq,
        mask=mask_m,
        cache_modifier=".cg",
    )

    tl.debug_barrier()
    arrived = tl.atomic_add(cnt_ptr + pid_m, 1, sem="acq_rel", scope="gpu")
    if arrived == NUM_SLICES - 1:
        _reduce_sinkhorn_last_cta(
            part_mix_ptr,
            part_sq_ptr,
            scale_ptr,
            base_ptr,
            pre_ptr,
            post_ptr,
            comb_ptr,
            mixes_ptr,
            M,
            pid_m,
            inv_k,
            rms_eps,
            MIX=MIX,
            NUM_SLICES=NUM_SLICES,
            BLOCK_M=BLOCK_M,
            ITERS=ITERS,
            EPS=EPS,
            WRITE_MIXES=WRITE_MIXES,
        )
        tl.debug_barrier()
        tl.atomic_xchg(cnt_ptr + pid_m, 0, sem="release", scope="gpu")
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _wgmma_ok(x_flat: torch.Tensor, mix: int) -> bool:
    # The wgmma kernel reads x as int32 words of bf16 pairs.
    return (
        mix <= _WGMMA_MAX_MIX
        and x_flat.stride(0) % 2 == 0
        and x_flat.storage_offset() % 2 == 0
    )


def hc_mix_partial_sm90(
    x_flat: torch.Tensor,
    hc_fn: torch.Tensor,
    part_mix: torch.Tensor,
    part_sq: torch.Tensor,
    *,
    v2_min_rows: Optional[int],
    wgmma_min_rows: Optional[int],
) -> None:
    """Fill the split-K partials part_mix [S, M, MIX] and part_sq [S, M] of bf16
    x_flat [M, K] and fp32 hc_fn [MIX, K], S = ``mhc._num_slices_for(K)``. The v2 and
    wgmma kernels take the batches from their min rows on; None never takes them."""
    m, k = x_flat.shape
    mix = hc_fn.shape[0]
    num_slices = part_mix.shape[0]
    assert x_flat.dtype == torch.bfloat16 and hc_fn.dtype == torch.float32
    assert x_flat.stride(1) == 1 and hc_fn.stride(1) == 1
    assert num_slices == _num_slices_for(k)
    if m == 0:
        return
    exact_slices = k % (num_slices * _HC_MIX_BLOCK_K) == 0
    if (
        wgmma_min_rows is not None
        and m >= wgmma_min_rows
        and exact_slices
        and _wgmma_ok(x_flat, mix)
    ):
        from sglang.kernels.ops.layernorm.mhc_mix_wgmma import hc_mix_partial_wgmma

        hc_mix_partial_wgmma(x_flat, hc_fn, part_mix, part_sq, num_slices, slice_w=True)
        return
    mix_pad = max(16, triton.next_power_of_2(mix))
    block_m = _block_m_for(m)
    grid = (triton.cdiv(m, block_m), num_slices)
    if v2_min_rows is not None and m >= v2_min_rows and exact_slices:
        use_pdl = is_arch_support_pdl()
        kernel = (
            _hc_mix_stats_partial_v2_impl
            if envs.SGLANG_OPT_DSV41_MHC_STATS_REG_REUSE.get()
            else _hc_mix_stats_partial_v2_kernel
        )
        kernel[grid](
            x_flat,
            hc_fn,
            part_mix,
            part_sq,
            m,
            k,
            x_flat.stride(0),
            hc_fn.stride(0),
            MIX=mix,
            MIX_PAD=mix_pad,
            NUM_SLICES=num_slices,
            BLOCK_M=block_m,
            BLOCK_K=_HC_MIX_BLOCK_K,
            K_PER_SLICE=k // num_slices,
            USE_PDL=use_pdl,
            num_warps=_V2_NUM_WARPS,
            num_stages=_V2_NUM_STAGES,
            launch_pdl=use_pdl,
        )
        return
    _hc_mix_stats_partial_kernel[grid](
        x_flat,
        hc_fn,
        part_mix,
        part_sq,
        m,
        k,
        x_flat.stride(0),
        hc_fn.stride(0),
        MIX=mix,
        MIX_PAD=mix_pad,
        NUM_SLICES=num_slices,
        BLOCK_M=block_m,
        BLOCK_K=_HC_MIX_BLOCK_K,
        DOT_PRECISION=_HC_MIX_DOT_PRECISION,
        num_warps=_HC_MIX_NUM_WARPS,
        num_stages=_HC_MIX_NUM_STAGES,
    )


def hc_mix_stats_fused_sm90(
    x_flat: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    rms_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    *,
    mixes: Optional[torch.Tensor] = None,
    counters: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch SM90 mHC partial stats + slice reduction + Sinkhorn.

    Bitwise equal to ``hc_mix_partial_sm90`` followed by ``hc_mix_reduce_sinkhorn``
    across all ``M >= 1``, ``sinkhorn_iters`` and ``mixes``.
    """
    assert x_flat.dim() == 2 and hc_fn.dim() == 2
    m, k = x_flat.shape
    mix = hc_fn.shape[0]
    assert hc_mult == 4 and mix == 24 and hc_fn.shape[1] == k
    assert x_flat.dtype == torch.bfloat16 and hc_fn.dtype == torch.float32
    assert x_flat.stride(1) == 1 and hc_fn.stride(1) == 1
    assert hc_scale.dtype == hc_base.dtype == torch.float32
    dev = x_flat.device
    pre = torch.empty(m, 4, dtype=torch.float32, device=dev)
    post = torch.empty(m, 4, dtype=torch.float32, device=dev)
    comb = torch.empty(m, 4, 4, dtype=torch.float32, device=dev)
    if mixes is not None:
        assert (
            mixes.shape == (m, mix)
            and mixes.dtype == torch.float32
            and mixes.is_contiguous()
        )
    if m == 0:
        return pre, post, comb

    num_slices = _num_slices_for(k)
    assert k % (num_slices * _HC_MIX_BLOCK_K) == 0
    block_m = _block_m_for(m)
    grid_m = triton.cdiv(m, block_m)
    mix_pad = max(16, triton.next_power_of_2(mix))

    if counters is None:
        counters = _get_mhc_counters(dev, grid_m)
        if counters is None:
            from sglang.kernels.ops.layernorm.mhc_reduce_sinkhorn import (
                hc_mix_reduce_sinkhorn,
            )

            part_mix = torch.empty((num_slices, m, mix), dtype=torch.float32, device=dev)
            part_sq = torch.empty((num_slices, m), dtype=torch.float32, device=dev)
            hc_mix_partial_sm90(
                x_flat, hc_fn, part_mix, part_sq, v2_min_rows=1, wgmma_min_rows=None
            )
            return hc_mix_reduce_sinkhorn(
                part_mix,
                part_sq,
                hc_scale,
                hc_base,
                1.0 / k,
                rms_eps,
                sinkhorn_iters=sinkhorn_iters,
                hc_eps=hc_eps,
                mixes=mixes,
                pdl=pdl,
            )
    else:
        assert (
            counters.dtype == torch.int32
            and counters.is_contiguous()
            and counters.numel() >= grid_m
        )

    part_mix = torch.empty((num_slices, m, mix), dtype=torch.float32, device=dev)
    part_sq = torch.empty((num_slices, m), dtype=torch.float32, device=dev)
    if pdl is None:
        use_pdl = is_arch_support_pdl()
    else:
        use_pdl = bool(pdl) and is_arch_support_pdl()

    _hc_mix_stats_fused_v2_sinkhorn_kernel[(grid_m, num_slices)](
        x_flat,
        hc_fn,
        part_mix,
        part_sq,
        counters,
        hc_scale.contiguous(),
        hc_base.contiguous(),
        pre,
        post,
        comb,
        mixes if mixes is not None else pre,
        m,
        k,
        x_flat.stride(0),
        hc_fn.stride(0),
        1.0 / k,
        rms_eps,
        MIX=mix,
        MIX_PAD=mix_pad,
        NUM_SLICES=num_slices,
        BLOCK_M=block_m,
        BLOCK_K=_HC_MIX_BLOCK_K,
        K_PER_SLICE=k // num_slices,
        ITERS=sinkhorn_iters,
        EPS=hc_eps,
        WRITE_MIXES=mixes is not None,
        USE_PDL=use_pdl,
        REUSE_X=envs.SGLANG_OPT_DSV41_MHC_STATS_REG_REUSE.get(),
        num_warps=_V2_NUM_WARPS,
        num_stages=_V2_NUM_STAGES,
        launch_pdl=use_pdl,
    )
    return pre, post, comb


def hc_mix_stats_split_sinkhorn(
    x_flat: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    rms_eps: float,
    hc_eps: float,
    *,
    v2_min_rows: Optional[int],
    wgmma_min_rows: Optional[int],
    mixes: Optional[torch.Tensor] = None,
    single_launch: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """hc_split_sinkhorn(hc_mix_stats(x_flat, hc_fn, rms_eps)[:, None], ...) bit for bit
    with the TileLang sinkhorn (SM90, HC=4, bf16 x_flat [M, K]). Returns pre [M, 4],
    post [M, 4] and comb [M, 4, 4] fp32."""
    assert x_flat.dim() == 2 and hc_fn.dim() == 2
    m, k = x_flat.shape
    mix = hc_fn.shape[0]
    assert hc_mult == 4 and mix == (2 + hc_mult) * hc_mult and hc_fn.shape[1] == k
    num_slices = _num_slices_for(k)
    exact_slices = k % (num_slices * _HC_MIX_BLOCK_K) == 0

    use_single = mhc_single_launch_enabled() if single_launch is None else single_launch
    eff_wgmma_min = (
        _effective_wgmma_min_rows(wgmma_min_rows) if use_single else wgmma_min_rows
    )
    if use_single and v2_min_rows is not None and exact_slices:
        use_wgmma = (
            eff_wgmma_min is not None
            and m >= eff_wgmma_min
            and _wgmma_ok(x_flat, mix)
        )
        if not use_wgmma:
            return hc_mix_stats_fused_sm90(
                x_flat,
                hc_fn,
                hc_scale,
                hc_base,
                hc_mult,
                sinkhorn_iters,
                rms_eps,
                hc_eps,
                mixes=mixes,
            )

    from sglang.kernels.ops.layernorm.mhc_reduce_sinkhorn import (
        hc_mix_reduce_sinkhorn,
    )

    dev = x_flat.device
    part_mix = torch.empty((num_slices, m, mix), dtype=torch.float32, device=dev)
    part_sq = torch.empty((num_slices, m), dtype=torch.float32, device=dev)
    hc_mix_partial_sm90(
        x_flat,
        hc_fn,
        part_mix,
        part_sq,
        v2_min_rows=v2_min_rows,
        wgmma_min_rows=eff_wgmma_min,
    )
    return hc_mix_reduce_sinkhorn(
        part_mix,
        part_sq,
        hc_scale,
        hc_base,
        1.0 / k,
        rms_eps,
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
        mixes=mixes,
    )
