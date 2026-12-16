"""Block-32 ue8m0 activation quantization that writes DeepGEMM's SM90 scale layout.

sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True) writes row-major fp32
power-of-two scales, which deep_gemm.fp8_gemm_nt(recipe=(1, 32, 32)) then copies
into an MN-major, TMA-aligned buffer with a separate transpose launch. This kernel
writes that buffer directly (and the same FP8 values), so DeepGEMM and the swap-AB
GEMM use the scales as given. The per-group arithmetic repeats
per_token_group_quant_8bit_v2 (float32 scale storage, ue8m0 rounding) and is
bitwise identical to it.
"""

import os
from typing import Optional, Tuple, Union

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.numerics import div_rn_f32, mul_rn_f32, rsqrt_approx_f32
from sglang.srt.environ import envs

# DeepGEMM's TMA needs 16-byte aligned scale columns: 4 fp32 rows.
_TMA_ALIGN_ROWS = 4
# Small-K decode thresholds (K <= 512, e.g. shared_experts K=288 -> 9 groups;
# M <= 2048 so prefill M >= 4096 stays untouched) for the 1-group-per-CTA v2 kernel.
_SILU_MUL_V2_MAX_GROUPS = 16
_SILU_MUL_V2_MAX_M = 2048
# Prefill K=288 (9 groups) opt-in cap for the zero-waste g1 kernel (grid_y == 9).
_SILU_MUL_PREFILL_K288_GROUPS = 9
_SILU_MUL_PREFILL_K288_MAX_M = 32768
_silu_mul_v2_cached: Optional[bool] = None


def _parse_env_bool(raw: Optional[str], default: bool = False) -> bool:
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off", ""):
        return False
    return default


def _silu_mul_v2_enabled() -> bool:
    global _silu_mul_v2_cached
    cached = _silu_mul_v2_cached
    if cached is not None:
        return cached
    enabled = _parse_env_bool(os.environ.get("SGLANG_OPT_DSV41_H20_SILU_MUL_B32_V2"))
    _silu_mul_v2_cached = enabled
    return enabled


def _reset_silu_mul_v2_cache() -> None:
    """Clear the cached SGLANG_OPT_DSV41_H20_SILU_MUL_B32_V2 flag (for tests)."""
    global _silu_mul_v2_cached
    _silu_mul_v2_cached = None


def _silu_mul_v2_g1_launch_shape(m: int) -> Tuple[int, int]:
    """(BLOCK_M, num_warps) for the 1-group-per-CTA SiLU+Mul+block32 v2 kernel.

    Each CTA processes [BLOCK_M, 32] (one complete UE8M0 group) for decode
    M <= 2048 so grid_y == num_groups has zero masked group threads, coalesced
    64b/128b BF16 loads, coalesced 32b/64b FP8 stores, and coalesced MN-major
    scale stores while keeping H20's 78 SMs / 4 sub-cores occupied.
    """
    if m >= 512:
        return 16, 2
    if m >= 24:
        return 8, 2
    return 2, 1


def _silu_mul_prefill_k288_enabled() -> bool:
    return envs.SGLANG_OPT_DSV41_PREFILL_SILU_MUL_K288.get()


def _silu_mul_prefill_k288_launch_shape(m: int) -> Tuple[int, int]:
    """(BLOCK_M, num_warps) for prefill K=288 (9 groups) on the g1 kernel.

    For prefill M > 2048 (up to 32768), BLOCK_M=32 with 4 warps writes a full
    128B-coalesced line of 32 MN-major fp32 scales per CTA with zero masked
    group lanes (grid_y == 9) and high occupancy across H20's 78 SMs.
    """
    if m > _SILU_MUL_V2_MAX_M:
        return 32, 4
    return _silu_mul_v2_g1_launch_shape(m)


@triton.jit
def _block32_act_quant_ue8m0_kernel(
    X,
    Q,
    S,
    M,
    NUM_GROUPS,
    stride_xm,
    stride_qm,
    stride_sg,
    BLOCK_M: tl.constexpr,
    BLOCK_G: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    groups = tl.program_id(1) * BLOCK_G + tl.arange(0, BLOCK_G)
    cols = groups[None, :, None] * 32 + tl.arange(0, 32)[None, None, :]
    mask = (rows < M)[:, None] & (groups < NUM_GROUPS)[None, :]

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(
        X + rows[:, None, None] * stride_xm + cols, mask=mask[:, :, None], other=0.0
    ).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    # Same steps as the v2 CUDA kernel: amax floor 1e-10, e = log2_ceil(amax / 448)
    # from the fp32 bits, multiply by 2^-e, clamp, satfinite e4m3; store 2^e.
    amax = tl.maximum(tl.max(tl.abs(x), axis=2), 1e-10)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.minimum(tl.maximum(e, -126), 126)
    scale = ((127 - e) << 23).to(tl.float32, bitcast=True)
    scale_inv = ((e + 127) << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(x * scale[:, :, None], -448.0), 448.0)

    tl.store(
        Q + rows[:, None, None] * stride_qm + cols,
        q.to(tl.float8e4nv),
        mask=mask[:, :, None],
    )
    tl.store(S + rows[:, None] + groups[None, :] * stride_sg, scale_inv, mask=mask)


def _launch_shape(m: int, num_groups: int) -> Tuple[int, int, int]:
    # (BLOCK_M, BLOCK_G, num_warps), measured on H20-3e for K in 288..6144;
    # prefill rows: 16384 x 5120 101 -> 72 us, 2048 x 8192 22 -> 17 us.
    # The tiling does not change the values.
    if m >= 2048:
        return 8, 8, 2
    if m >= 192:
        return 8, 4, 1
    if m >= 24:
        return 8, 8, 4
    return 2, min(16, triton.next_power_of_2(num_groups)), 4


def block32_act_quant_ue8m0_mn_major(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """bf16/fp16 [M, K] -> (fp8 [M, K], fp32 power-of-two scales [M, K // 32]).

    The scales are MN-major with the row count padded to 4: storage
    [K // 32, align(M, 4)] viewed as [M, K // 32] with strides (1, align(M, 4)).
    """
    assert x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
    assert x.dim() == 2 and x.is_contiguous(), "expects a contiguous 2D activation"
    m, k = x.shape
    assert k % 32 == 0, f"K={k} must be a multiple of 32"
    num_groups = k // 32
    aligned_m = triton.cdiv(m, _TMA_ALIGN_ROWS) * _TMA_ALIGN_ROWS
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(
        (num_groups, aligned_m), device=x.device, dtype=torch.float32
    ).transpose(0, 1)[:m]
    if m == 0:
        return q, s
    block_m, block_g, num_warps = _launch_shape(m, num_groups)
    use_pdl = is_arch_support_pdl()
    grid = (triton.cdiv(m, block_m), triton.cdiv(num_groups, block_g))
    _block32_act_quant_ue8m0_kernel[grid](
        x,
        q,
        s,
        m,
        num_groups,
        x.stride(0),
        q.stride(0),
        s.stride(1),
        BLOCK_M=block_m,
        BLOCK_G=block_g,
        num_warps=num_warps,
        USE_PDL=use_pdl,
        launch_pdl=use_pdl,
    )
    return q, s


@triton.jit
def _silu_mul_block32_act_quant_ue8m0_kernel(
    GU,
    Q,
    S,
    M,
    NUM_GROUPS,
    K_HALF,
    stride_gum,
    stride_qm,
    stride_sg,
    limit_f32,
    HAS_LIMIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_G: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    groups = tl.program_id(1) * BLOCK_G + tl.arange(0, BLOCK_G)
    cols = groups[None, :, None] * 32 + tl.arange(0, 32)[None, None, :]
    mask = (rows < M)[:, None] & (groups < NUM_GROUPS)[None, :]

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    g_bf16 = tl.load(
        GU + rows[:, None, None] * stride_gum + cols, mask=mask[:, :, None], other=0.0
    )
    u_bf16 = tl.load(
        GU + rows[:, None, None] * stride_gum + K_HALF + cols,
        mask=mask[:, :, None],
        other=0.0,
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if HAS_LIMIT:
        # Match silu_mul_clamp_kernel: clamp gate upper and up symmetric in bf16.
        lim_b = limit_f32.to(tl.bfloat16)
        nlim_b = (-limit_f32).to(tl.bfloat16)
        g = tl.minimum(g_bf16, lim_b).to(tl.float32)
        u = tl.minimum(tl.maximum(u_bf16, nlim_b), lim_b).to(tl.float32)
    else:
        g = g_bf16.to(tl.float32)
        u = u_bf16.to(tl.float32)
    act = (g * tl.sigmoid(g)) * u
    # Match intermediate bf16 rounding so output is bitwise identical to
    # SiluAndMul(gate_up) followed by block32_act_quant_ue8m0_mn_major.
    x = act.to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=2), 1e-10)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.minimum(tl.maximum(e, -126), 126)
    scale = ((127 - e) << 23).to(tl.float32, bitcast=True)
    scale_inv = ((e + 127) << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(x * scale[:, :, None], -448.0), 448.0)

    tl.store(
        Q + rows[:, None, None] * stride_qm + cols,
        q.to(tl.float8e4nv),
        mask=mask[:, :, None],
    )
    tl.store(S + rows[:, None] + groups[None, :] * stride_sg, scale_inv, mask=mask)


@triton.jit
def _silu_mul_block32_act_quant_ue8m0_g1_kernel(
    GU,
    Q,
    S,
    M,
    K_HALF,
    stride_gum,
    stride_qm,
    stride_sg,
    limit_f32,
    HAS_LIMIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1)
    cols = group * 32 + tl.arange(0, 32)
    rows_i64 = rows.to(tl.int64)
    gu_ptrs = GU + rows_i64[:, None] * stride_gum + cols[None, :]
    if not EVEN_M:
        row_mask = rows < M
        mask = row_mask[:, None]

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if EVEN_M:
        g_bf16 = tl.load(gu_ptrs)
        u_bf16 = tl.load(gu_ptrs + K_HALF)
    else:
        g_bf16 = tl.load(gu_ptrs, mask=mask, other=0.0)
        u_bf16 = tl.load(gu_ptrs + K_HALF, mask=mask, other=0.0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    if HAS_LIMIT:
        # Match silu_mul_clamp_kernel: clamp gate upper and up symmetric in bf16.
        lim_b = limit_f32.to(tl.bfloat16)
        nlim_b = (-limit_f32).to(tl.bfloat16)
        g = tl.minimum(g_bf16, lim_b).to(tl.float32)
        u = tl.minimum(tl.maximum(u_bf16, nlim_b), lim_b).to(tl.float32)
    else:
        g = g_bf16.to(tl.float32)
        u = u_bf16.to(tl.float32)
    act = (g * tl.sigmoid(g)) * u
    # Match intermediate bf16 rounding so output is bitwise identical to
    # SiluAndMul(gate_up) followed by block32_act_quant_ue8m0_mn_major.
    x = act.to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.minimum(tl.maximum(e, -126), 126)
    scale = ((127 - e) << 23).to(tl.float32, bitcast=True)
    scale_inv = ((e + 127) << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(x * scale[:, None], -448.0), 448.0)

    q_ptrs = Q + rows_i64[:, None] * stride_qm + cols[None, :]
    s_ptrs = S + group.to(tl.int64) * stride_sg + rows
    if EVEN_M:
        tl.store(q_ptrs, q.to(tl.float8e4nv))
        tl.store(s_ptrs, scale_inv)
    else:
        tl.store(q_ptrs, q.to(tl.float8e4nv), mask=mask)
        tl.store(s_ptrs, scale_inv, mask=row_mask)


def silu_mul_block32_act_quant_ue8m0_mn_major(
    gate_up: torch.Tensor,
    swiglu_limit: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiluAndMul (+ optional bf16 swiglu_limit clamp) + block-32 ue8m0 MN-major quant.

    Bitwise identical to ``block32_act_quant_ue8m0_mn_major(silu_and_mul[_clamp](gate_up))``.
    """
    assert gate_up.is_cuda and gate_up.dtype == torch.bfloat16
    assert gate_up.dim() == 2 and gate_up.is_contiguous()
    m, two_k = gate_up.shape
    assert two_k % 64 == 0, f"2*K={two_k} must be a multiple of 64"
    k = two_k // 2
    num_groups = k // 32
    aligned_m = triton.cdiv(m, _TMA_ALIGN_ROWS) * _TMA_ALIGN_ROWS
    q = torch.empty((m, k), device=gate_up.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(
        (num_groups, aligned_m), device=gate_up.device, dtype=torch.float32
    ).transpose(0, 1)[:m]
    if m == 0:
        return q, s
    use_pdl = is_arch_support_pdl()
    has_limit = swiglu_limit is not None
    limit_val = float(swiglu_limit) if has_limit else 0.0
    use_v2 = (
        _silu_mul_v2_enabled()
        and m <= _SILU_MUL_V2_MAX_M
        and num_groups <= _SILU_MUL_V2_MAX_GROUPS
    )
    use_prefill_k288 = (
        not use_v2
        and _silu_mul_prefill_k288_enabled()
        and num_groups == _SILU_MUL_PREFILL_K288_GROUPS
        and m <= _SILU_MUL_PREFILL_K288_MAX_M
    )
    if use_v2 or use_prefill_k288:
        block_m, num_warps = (
            _silu_mul_v2_g1_launch_shape(m)
            if use_v2
            else _silu_mul_prefill_k288_launch_shape(m)
        )
        even_m = (m % block_m) == 0
        grid = (triton.cdiv(m, block_m), num_groups)
        _silu_mul_block32_act_quant_ue8m0_g1_kernel[grid](
            gate_up,
            q,
            s,
            m,
            k,
            gate_up.stride(0),
            q.stride(0),
            s.stride(1),
            limit_val,
            HAS_LIMIT=has_limit,
            BLOCK_M=block_m,
            EVEN_M=even_m,
            USE_PDL=use_pdl,
            num_warps=num_warps,
            launch_pdl=use_pdl,
        )
        return q, s
    block_m, block_g, num_warps = _launch_shape(m, num_groups)
    grid = (triton.cdiv(m, block_m), triton.cdiv(num_groups, block_g))
    _silu_mul_block32_act_quant_ue8m0_kernel[grid](
        gate_up,
        q,
        s,
        m,
        num_groups,
        k,
        gate_up.stride(0),
        q.stride(0),
        s.stride(1),
        limit_val,
        HAS_LIMIT=has_limit,
        BLOCK_M=block_m,
        BLOCK_G=block_g,
        num_warps=num_warps,
        USE_PDL=use_pdl,
        launch_pdl=use_pdl,
    )
    return q, s


@triton.jit
def _fold_adjacent(p, rows: tl.constexpr, width: tl.constexpr):
    """Pairwise butterfly fold matching CUDA ``shfl.bfly`` with offsets 1, 2, 4, 8, 16."""
    a, b = tl.split(tl.reshape(p, (rows, width, 2)))
    return a + b


def _flashinfer_rmsnorm_tpr(k: int) -> Optional[int]:
    """Threads per row of FlashInfer's CuTe-DSL ``RMSNormKernel`` when ``k`` is an
    exact multiple of ``8 * tpr`` (8-element 128b BF16 vector blocks)."""
    tpr = 32 if k <= 3072 else (64 if k <= 6144 else (128 if k <= 8192 else None))
    if tpr is None or k % (8 * tpr) != 0:
        return None
    return tpr


@triton.jit
def _rmsnorm_block32_act_quant_ue8m0_kernel(
    X,
    W,
    Y,
    Q,
    S,
    stride_xm,
    stride_sg,
    eps,
    K: tl.constexpr,
    TPR: tl.constexpr,
    WPR: tl.constexpr,
    B: tl.constexpr,
    CHUNK_GROUPS: tl.constexpr,
    EMIT_NORMED: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_x_base = row * stride_xm
    row_k_base = row * K

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    # Pass 1: vectorized 128b loads per thread, accumulated in FlashInfer
    # CuTe-DSL RMSNormKernel's exact per-thread sequential (b, v) order and
    # butterfly fold tree.
    tx_cols = tl.arange(0, TPR)[:, None] * 8 + tl.arange(0, 8)[None, :]
    acc = tl.zeros((TPR,), dtype=tl.float32)
    for b in tl.static_range(B):
        blk = tl.load(X + row_x_base + b * (8 * TPR) + tx_cols).to(tl.float32)
        sq = mul_rn_f32(blk, blk)
        a0, a1 = tl.split(tl.reshape(sq, (TPR, 4, 2)))
        b00, b01 = tl.split(tl.reshape(a0, (TPR, 2, 2)))
        b10, b11 = tl.split(tl.reshape(a1, (TPR, 2, 2)))
        v0, v4 = tl.split(b00)
        v2, v6 = tl.split(b01)
        v1, v5 = tl.split(b10)
        v3, v7 = tl.split(b11)
        acc = acc + v0
        acc = acc + v1
        acc = acc + v2
        acc = acc + v3
        acc = acc + v4
        acc = acc + v5
        acc = acc + v6
        acc = acc + v7

    p = tl.reshape(acc, (WPR, 32))
    p = _fold_adjacent(p, WPR, 16)
    p = _fold_adjacent(p, WPR, 8)
    p = _fold_adjacent(p, WPR, 4)
    p = _fold_adjacent(p, WPR, 2)
    p = _fold_adjacent(p, WPR, 1)
    s = tl.reshape(p, (1, WPR))
    if WPR == 2:
        s = _fold_adjacent(s, 1, 1)
    elif WPR == 4:
        s = _fold_adjacent(s, 1, 2)
        s = _fold_adjacent(s, 1, 1)
    k_f32 = tl.full(s.shape, K, dtype=tl.float32)
    rstd = tl.sum(rsqrt_approx_f32(div_rn_f32(s, k_f32) + eps))

    # Pass 2: normalize to BF16 (matching (x * rstd) * w -> bf16), optionally
    # emit BF16 y, and quantize each 32-element group to UE8M0 MN-major FP8.
    for b in tl.static_range(B):
        groups = b * CHUNK_GROUPS + tl.arange(0, CHUNK_GROUPS)
        cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
        xb = tl.load(X + row_x_base + cols).to(tl.float32)
        wb = tl.load(W + cols).to(tl.float32)
        yb_bf16 = ((xb * rstd) * wb).to(tl.bfloat16)
        if EMIT_NORMED:
            tl.store(Y + row_k_base + cols, yb_bf16)
        yb = yb_bf16.to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(yb), axis=1), 1e-10)
        bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        scale = ((127 - e) << 23).to(tl.float32, bitcast=True)
        scale_inv = ((e + 127) << 23).to(tl.float32, bitcast=True)
        qb = tl.minimum(tl.maximum(yb * scale[:, None], -448.0), 448.0)
        tl.store(Q + row_k_base + cols, qb.to(tl.float8e4nv))
        tl.store(S + row + groups.to(tl.int64) * stride_sg, scale_inv)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _rmsnorm_block32_act_quant_ue8m0_generic_kernel(
    X,
    W,
    Y,
    Q,
    S,
    NUM_GROUPS,
    stride_xm,
    stride_sg,
    eps,
    K: tl.constexpr,
    BLOCK_G: tl.constexpr,
    EMIT_NORMED: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, BLOCK_G)
    g_mask = groups < NUM_GROUPS
    cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = g_mask[:, None]

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    ss = tl.sum(mul_rn_f32(x, x))
    k_f32 = tl.full(ss.shape, K, dtype=tl.float32)
    rstd = rsqrt_approx_f32(div_rn_f32(ss, k_f32) + eps)
    y_out = ((x * rstd) * w).to(X.dtype.element_ty)
    if EMIT_NORMED:
        tl.store(Y + row * K + cols, y_out, mask=mask)

    y = tl.where(mask, y_out.to(tl.float32), 0.0)
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.minimum(tl.maximum(e, -126), 126)
    scale = ((127 - e) << 23).to(tl.float32, bitcast=True)
    scale_inv = ((e + 127) << 23).to(tl.float32, bitcast=True)
    q = tl.minimum(tl.maximum(y * scale[:, None], -448.0), 448.0)

    tl.store(Q + row * K + cols, q.to(tl.float8e4nv), mask=mask)
    tl.store(S + row + groups.to(tl.int64) * stride_sg, scale_inv, mask=g_mask)


def rmsnorm_block32_act_quant_ue8m0_mn_major(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    emit_normed: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Fused RMSNorm + block-32 ue8m0 MN-major activation quantization.

    Bitwise identical to ``y = rmsnorm(x, weight, eps)`` followed by
    ``block32_act_quant_ue8m0_mn_major(y)``. Supports 2D ``x`` with unit inner
    stride (including column slices such as ``qkv_a[:, :1280]`` and stream
    slices ``streams[:, 0, :]``) and ``K % 32 == 0`` for ``K <= 8192``.
    Returns ``(q, s)`` when ``emit_normed=False``, else ``(y, q, s)``.
    """
    assert x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
    assert x.dim() == 2 and x.stride(1) == 1, "expects a 2D activation with stride(1)==1"
    m, k = x.shape
    assert 0 < k <= 8192 and k % 32 == 0, f"K={k} must be a multiple of 32 in (0, 8192]"
    assert (
        weight.is_cuda
        and weight.device == x.device
        and weight.dtype == x.dtype
        and weight.shape == (k,)
        and weight.is_contiguous()
    )
    num_groups = k // 32
    aligned_m = triton.cdiv(m, _TMA_ALIGN_ROWS) * _TMA_ALIGN_ROWS
    y = torch.empty((m, k), device=x.device, dtype=x.dtype) if emit_normed else None
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(
        (num_groups, aligned_m), device=x.device, dtype=torch.float32
    ).transpose(0, 1)[:m]
    if m == 0:
        return (y, q, s) if emit_normed else (q, s)

    use_pdl = is_arch_support_pdl()
    y_arg = y if emit_normed else x
    tpr = _flashinfer_rmsnorm_tpr(k) if x.dtype == torch.bfloat16 else None
    if tpr is not None:
        wpr = tpr // 32
        _rmsnorm_block32_act_quant_ue8m0_kernel[(m,)](
            x,
            weight,
            y_arg,
            q,
            s,
            x.stride(0),
            s.stride(1),
            eps,
            K=k,
            TPR=tpr,
            WPR=wpr,
            B=k // (8 * tpr),
            CHUNK_GROUPS=tpr // 4,
            EMIT_NORMED=emit_normed,
            USE_PDL=use_pdl,
            num_warps=wpr,
            enable_fp_fusion=False,
            launch_pdl=use_pdl,
        )
    else:
        block_g = triton.next_power_of_2(num_groups)
        num_warps = 8 if block_g * 32 >= 2048 else 4
        _rmsnorm_block32_act_quant_ue8m0_generic_kernel[(m,)](
            x,
            weight,
            y_arg,
            q,
            s,
            num_groups,
            x.stride(0),
            s.stride(1),
            eps,
            K=k,
            BLOCK_G=block_g,
            EMIT_NORMED=emit_normed,
            USE_PDL=use_pdl,
            num_warps=num_warps,
            enable_fp_fusion=False,
            launch_pdl=use_pdl,
        )
    return (y, q, s) if emit_normed else (q, s)


@triton.jit
def _dual_fp8_row_and_block32_act_quant_5120_kernel(
    X,
    Q_ROW,
    S_ROW,
    Q_BLK,
    S_BLK,
    NUM_GROUPS,
    stride_xm,
    stride_qrm,
    stride_qbm,
    stride_sbg,
    BLOCK_G: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, BLOCK_G)
    g_mask = groups < NUM_GROUPS
    cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = g_mask[:, None]

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    # Raw per-group maxima (0 on masked tail groups) feed both quantizers before
    # each applies its own floor (1e-10 for block-32 UE8M0, 1e-30 for row FP8).
    raw_amax = tl.max(tl.abs(x), axis=1)

    amax_g = tl.maximum(raw_amax, 1e-10)
    bits = (amax_g * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale_g = ((127 - e) << 23).to(tl.float32, bitcast=True)
    scale_inv_g = ((e + 127) << 23).to(tl.float32, bitcast=True)
    q_blk32 = tl.minimum(tl.maximum(x * scale_g[:, None], -448.0), 448.0)

    row_amax = tl.maximum(tl.max(raw_amax, axis=0), 1e-30)
    scale_row = row_amax / 448
    inv_scale_row = 1 / scale_row
    q_row = (x * inv_scale_row).to(tl.float8e4nv)

    tl.store(Q_ROW + row * stride_qrm + cols, q_row, mask=mask)
    tl.store(S_ROW + row, scale_row)
    tl.store(Q_BLK + row * stride_qbm + cols, q_blk32.to(tl.float8e4nv), mask=mask)
    tl.store(
        S_BLK + row + groups.to(tl.int64) * stride_sbg, scale_inv_g, mask=g_mask
    )


@triton.jit
def _dual_fp8_row_and_block32_act_quant_5120_cp8_kernel(
    X,
    Q_ROW,
    S_ROW,
    Q_BLK,
    S_BLK,
    NUM_GROUPS,
    stride_xm,
    stride_qrm,
    stride_qbm,
    stride_sbg,
    stride_sbm,
    live_rows,
    PAD_ROWS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, BLOCK_G)
    g_mask = groups < NUM_GROUPS
    cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = g_mask[:, None]

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    read_mask = mask
    if PAD_ROWS:
        read_mask = read_mask & (row < live_rows)
    x = tl.load(X + row * stride_xm + cols, mask=read_mask, other=0.0).to(tl.float32)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    # Raw per-group maxima (0 on masked tail groups) feed both quantizers before
    # each applies its own floor (1e-10 for block-32 UE8M0, 1e-30 for row FP8).
    raw_amax = tl.max(tl.abs(x), axis=1)

    amax_g = tl.maximum(raw_amax, 1e-10)
    bits = (amax_g * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale_g = ((127 - e) << 23).to(tl.float32, bitcast=True)
    scale_inv_g = ((e + 127) << 23).to(tl.float32, bitcast=True)
    q_blk32 = tl.minimum(tl.maximum(x * scale_g[:, None], -448.0), 448.0)

    row_amax = tl.maximum(tl.max(raw_amax, axis=0), 1e-30)
    scale_row = row_amax / 448
    inv_scale_row = 1 / scale_row
    q_row = (x * inv_scale_row).to(tl.float8e4nv)

    tl.store(Q_ROW + row * stride_qrm + cols, q_row, mask=mask)
    tl.store(S_ROW + row, scale_row)
    tl.store(Q_BLK + row * stride_qbm + cols, q_blk32.to(tl.float8e4nv), mask=mask)
    tl.store(
        S_BLK + row * stride_sbm + groups.to(tl.int64) * stride_sbg,
        scale_inv_g,
        mask=g_mask,
    )


def dual_fp8_row_and_block32_act_quant_ue8m0_mn_major(
    x: torch.Tensor,
    quanted_row_out: Optional[torch.Tensor] = None,
    *,
    quanted_blk_out: Optional[torch.Tensor] = None,
    scale_blk_out: Optional[torch.Tensor] = None,
    padded_rows: Optional[int] = None,
    row_major_scales: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-read dual activation quantization for SM90 Humming MoE + block-32 shared MLP.

    Reads ``x [M, K]`` once and writes:
    * ``(q_row [M, K] e4m3, scale_row [M, 1] fp32)``, bitwise ``fp8_row_quant(x)``;
    * ``(q_blk32 [M, K] e4m3, scale_blk32 [M, K // 32] fp32 MN-major)``, bitwise
      ``block32_act_quant_ue8m0_mn_major(x)``.

    A CP gather may request row-major scales, pre-allocated output views (for
    zero-copy direct writes into symmetric memory), and additional rows. Those
    rows quantize positive zero with both quantizers' normal scale floors.
    """
    assert x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
    assert x.dim() == 2 and x.stride(1) == 1
    live_rows, k = x.shape
    m = live_rows if padded_rows is None else padded_rows
    assert m >= live_rows
    assert 0 < k <= 8192 and k % 32 == 0, f"K={k} must be a multiple of 32 in (0, 8192]"
    if quanted_row_out is None:
        q_row = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    else:
        assert (
            quanted_row_out.device == x.device
            and quanted_row_out.shape == (m, k)
            and quanted_row_out.dtype == torch.float8_e4m3fn
            and quanted_row_out.stride(1) == 1
        )
        q_row = quanted_row_out
    s_row = torch.empty((m, 1), device=x.device, dtype=torch.float32)

    num_groups = k // 32
    aligned_m = triton.cdiv(m, _TMA_ALIGN_ROWS) * _TMA_ALIGN_ROWS
    if quanted_blk_out is None:
        q_blk32 = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    else:
        assert (
            quanted_blk_out.device == x.device
            and quanted_blk_out.shape == (m, k)
            and quanted_blk_out.dtype == torch.float8_e4m3fn
            and quanted_blk_out.stride(1) == 1
        )
        q_blk32 = quanted_blk_out
    if scale_blk_out is None:
        if row_major_scales:
            s_blk32 = torch.empty((m, num_groups), device=x.device, dtype=torch.float32)
        else:
            s_blk32 = torch.empty(
                (num_groups, aligned_m), device=x.device, dtype=torch.float32
            ).transpose(0, 1)[:m]
    else:
        assert (
            scale_blk_out.device == x.device
            and scale_blk_out.shape == (m, num_groups)
            and scale_blk_out.dtype == torch.float32
        )
        if row_major_scales:
            assert scale_blk_out.is_contiguous()
        else:
            assert scale_blk_out.stride(0) == 1 and scale_blk_out.stride(1) >= m
        s_blk32 = scale_blk_out
    if m == 0:
        return q_row, s_row, q_blk32, s_blk32

    block_g = triton.next_power_of_2(num_groups)
    num_warps = 8 if block_g * 32 >= 2048 else 4
    use_pdl = is_arch_support_pdl()
    if padded_rows is None and not row_major_scales:
        _dual_fp8_row_and_block32_act_quant_5120_kernel[(m,)](
            x,
            q_row,
            s_row,
            q_blk32,
            s_blk32,
            num_groups,
            x.stride(0),
            q_row.stride(0),
            q_blk32.stride(0),
            s_blk32.stride(1),
            BLOCK_G=block_g,
            num_warps=num_warps,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
        )
    else:
        _dual_fp8_row_and_block32_act_quant_5120_cp8_kernel[(m,)](
            x,
            q_row,
            s_row,
            q_blk32,
            s_blk32,
            num_groups,
            x.stride(0),
            q_row.stride(0),
            q_blk32.stride(0),
            s_blk32.stride(1),
            s_blk32.stride(0),
            live_rows,
            PAD_ROWS=m != live_rows,
            BLOCK_G=block_g,
            num_warps=num_warps,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
        )
    return q_row, s_row, q_blk32, s_blk32
