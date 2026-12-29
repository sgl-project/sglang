# SPDX-License-Identifier: Apache-2.0
"""Speculative-pass-only FP8 LM-head kernels for BiSpec.

All kernels in this module execute ONLY during BiSpec's non-committing
speculative filter pass; the committing audit pass always uses the target
model's exact BF16 LM head.

Coverage:
- Weights: 2D CUDA ``torch.bfloat16`` tensor ``[V, K]`` with ``2 <= V <= 2^24 - 1``
  and ``K >= 16``, quantized once at load time into per-row FP8 E4M3FN
  (``w_fp8 [V, K]``, ``w_row_scale [V]`` float32).
- Execution paths (fixed batch-invariant tiling ``BM=64, BN=128, BK=128``):
  - SM90+ with 128-aligned ``K`` and Triton ``TensorDescriptor``: Hopper TMA +
    WGMMA FP8 path (``_super_fp8_*``).
  - SM89 or non-128-aligned ``K`` (or ``use_tma=False``): portable
    standard-Triton path with native FP8 tensor-core dot.
  - SM80/SM86 (``< SM89``, where Triton rejects ``tl.float8e4nv`` pointers):
    portable byte-backed ``uint8`` weight views decoded via ``e4m3_from_byte``
    into BF16 ``tl.dot`` (same 1.0 B/param weight bandwidth).
- Rejects ``tp_size > 1``, biased/quantized/LoRA-wrapped LM heads, non-unit
  ``logit_scale``, active ``final_logit_softcapping``, non-CUDA weights, and
  ``< SM80`` GPUs via :func:`can_use_spec_fp8_lmhead`.
- Output ownership & graph isolation:
  - ``pack_top2_summary``, ``sample_gumbel_lse_summary``, and
    ``materialize_single_row_logits`` return freshly owned output tensors (or
    write to an explicit caller-supplied ``out`` buffer) so consecutive,
    concurrent, and greedy-vs-stochastic calls never alias.
  - CUDA graph captures allocate graph-owned scratch and outputs directly in
    the graph pool, while eager calls use stream-scoped scratch (and temporary
    overflow storage for ``M > max_rows``) so ``self.inv_temp_buf`` /
    ``self.seed_buf`` / captured pointers stay immutable for the object's
    lifetime.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Sequence

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.fp8_bytes import (
    e4m3_from_byte,
    fp8_loads_from_bytes,
)
from sglang.kernels.ops.speculative.bispec_tree_walk import _tensors_overlap

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TMA = True
except ImportError:
    TensorDescriptor = None
    _HAS_TMA = False

_MAX_VOCAB_SIZE = 0xFFFFFF  # 16,777,215 (24-bit tie-break & exact float32 int)
_MIN_TEMPERATURE = 1e-6
_MAX_INV_TEMPERATURE = 1.0 / _MIN_TEMPERATURE  # 1e6
_BLOCK_M = 64
_BLOCK_N = 128
_BLOCK_K = 128
_MAX_GRID_Y_ROWS = 65535 * _BLOCK_M  # 4,194,240 (CUDA grid.y <= 65535 limit)
_OVERFLOW_CHUNK_ROWS = 65536  # Chunk size when M > _MAX_GRID_Y_ROWS (grid.y = 1024)


def _normalize_seed_int32(seed: int) -> int:
    """Map any Python int into signed int32 identically to int64->int32 wrap."""
    return ((int(seed) + 0x80000000) & 0xFFFFFFFF) - 0x80000000


_FP8_DOT_CAP_CACHE: dict[int, bool] = {}
_TMA_CAP_CACHE: dict[int, bool] = {}


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _supports_native_fp8_dot(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = _device_index(device)
    val = _FP8_DOT_CAP_CACHE.get(idx)
    if val is None:
        val = torch.cuda.get_device_capability(idx) >= (8, 9)
        _FP8_DOT_CAP_CACHE[idx] = val
    return val


def _supports_tma(device: torch.device) -> bool:
    if not _HAS_TMA or device.type != "cuda":
        return False
    idx = _device_index(device)
    val = _TMA_CAP_CACHE.get(idx)
    if val is None:
        val = torch.cuda.get_device_capability(idx) >= (9, 0)
        _TMA_CAP_CACHE[idx] = val
    return val


def _validate_out_dtype(out_dtype: torch.dtype) -> None:
    if out_dtype not in (torch.float32, torch.float64):
        raise ValueError(
            f"out_dtype must be torch.float32 or torch.float64, got {out_dtype}"
        )


def can_use_spec_fp8_lmhead(
    lm_head: Any,
    tp_size: int = 1,
    *,
    logit_scale: float | None = None,
    final_logit_softcapping: float | None = None,
) -> bool:
    """Return True when ``lm_head`` is eligible for single-pass FP8 speculative filtering."""
    if int(tp_size) != 1 or lm_head is None:
        return False
    if logit_scale is not None and float(logit_scale) != 1.0:
        return False
    if final_logit_softcapping is not None and float(final_logit_softcapping) > 0.0:
        return False
    if getattr(lm_head, "tp_size", 1) != 1:
        return False
    if getattr(lm_head, "bias", None) is not None:
        return False
    if getattr(lm_head, "base_layer", None) is not None:
        return False

    quant_method = getattr(lm_head, "quant_method", None)
    if quant_method is not None and "Unquantized" not in type(quant_method).__name__:
        return False

    weight = getattr(lm_head, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return False
    if (
        not weight.is_cuda
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or weight.shape[0] < 2
        or weight.shape[0] > _MAX_VOCAB_SIZE
        or weight.shape[1] < 16
    ):
        return False

    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
        return False
    return torch.cuda.get_device_capability(_device_index(weight.device)) >= (8, 0)


# =============================================================================
# Activation Per-Token FP8 Quantization (canonical CUDA owner resolved once)
# =============================================================================
@triton.jit
def _portable_per_token_quant_fp8_kernel(
    x_ptr,
    y_ptr,
    sc_ptr,
    M,
    K,
    stride_xm,
    stride_ym,
    BLOCK_K: tl.constexpr,
):
    r = tl.program_id(0)
    if r >= M:
        return
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        xv = tl.load(
            x_ptr + r.to(tl.int64) * stride_xm + offs, mask=mask, other=0.0
        ).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xv), axis=0))
    # Match canonical per_token_quant_fp8.cuh (scale = amax / 448.0, 0 -> 0)
    # bit-identically on normal rows (sc >= 1e-30), and switch to FP64 division
    # on extreme tiny rows (0 < sc < 1e-30, e.g. 2^-120) so 1.0 / sc never overflows.
    sc = amax / 448.0
    use_f64_div = (sc > 0.0) & (sc < 1e-30)
    inv_sc = tl.where(
        (sc > 0.0) & (~use_f64_div), 1.0 / tl.where(sc > 0.0, sc, 1.0), 0.0
    )
    sc_f64 = amax.to(tl.float64) / 448.0
    safe_sc_f64 = tl.where(sc_f64 > 0.0, sc_f64, 1.0)
    tl.store(sc_ptr + r, sc)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        xv = tl.load(
            x_ptr + r.to(tl.int64) * stride_xm + offs, mask=mask, other=0.0
        ).to(tl.float32)
        scaled = tl.where(
            use_f64_div,
            (xv.to(tl.float64) / safe_sc_f64).to(tl.float32),
            xv * inv_sc,
        )
        yq = tl.maximum(tl.minimum(scaled, 448.0), -448.0).to(tl.float8e4nv)
        tl.store(y_ptr + r.to(tl.int64) * stride_ym + offs, yq, mask=mask)


def _triton_per_token_quant_fp8(
    x_c: torch.Tensor, q_out: torch.Tensor, sc_out: torch.Tensor
) -> None:
    num_rows, hidden_dim = x_c.shape
    _portable_per_token_quant_fp8_kernel[(num_rows,)](
        x_c,
        q_out,
        sc_out.view(-1),
        num_rows,
        hidden_dim,
        x_c.stride(0),
        q_out.stride(0),
        BLOCK_K=1024,
        num_warps=4,
    )


@functools.cache
def _resolve_per_token_quant_fp8() -> Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor], None
]:
    """Resolve the per-token FP8 quantization backend once (no per-launch fallback catch)."""
    try:
        from sglang.kernels.ops.quantization.per_token_quant_fp8 import (
            per_token_quant_fp8 as _jit_quant,
        )

        return _jit_quant
    except ImportError:
        pass
    try:
        import sgl_kernel

        fn = getattr(sgl_kernel, "sgl_per_token_quant_fp8", None)
        if fn is not None:
            return fn
    except ImportError:
        pass
    return _triton_per_token_quant_fp8


def _quant_per_token_fp8(
    x: torch.Tensor, q_out: torch.Tensor, sc_out: torch.Tensor
) -> None:
    x_c = x if x.is_contiguous() else x.contiguous()
    quant_fn = _resolve_per_token_quant_fp8()
    # The canonical CUDA JIT per_token_quant_fp8 requires K % 4 == 0, 8-byte BF16
    # input alignment, and 4-byte FP8 output alignment; route other shapes/alignments
    # cleanly to the portable Triton quantizer.
    if (
        quant_fn is not _triton_per_token_quant_fp8
        and x_c.shape[1] % 4 == 0
        and (x_c.data_ptr() % 8) == 0
        and (q_out.data_ptr() % 4) == 0
    ):
        quant_fn(x_c, q_out, sc_out)
    else:
        _triton_per_token_quant_fp8(x_c, q_out, sc_out)


# =============================================================================
# Full-FP32 Order-Preserving Sortable Key (32-bit value + 24-bit tie-break)
# =============================================================================
@triton.jit
def _scale_fp8_acc(acc, w_sc, h_sc):
    """Scale dot accumulator in FP64 before FP32 cast; canonicalize -0.0 -> +0.0."""
    scaled = (acc.to(tl.float64) * w_sc.to(tl.float64) * h_sc.to(tl.float64)).to(
        tl.float32
    )
    return tl.where(acc == 0.0, 0.0, scaled) + 0.0


@triton.jit
def _sample_gumbel_f64_from_philox(step_seed, rng_offs):
    """Draw unclipped Gumbel(0, 1) noise from two 32-bit Philox words in FP32.

    Combines two 32-bit Philox outputs ``(r0, r1)`` and their exact bitwise
    complements into FP32-rounded uniforms ``v`` and ``1 - v`` with tail
    resolution down to ``2^-65`` (avoiding catastrophic cancellation near ``0``
    and ``1``). Evaluates ``E = -ln(1 - v)`` via the 3-term series
    ``v * (1 + v * (1/2 + v/3))`` for ``v < 1e-3`` (series truncation relative
    error ``< 3e-10``, well below FP32 machine epsilon) and via
    ``-ln(1 - v)`` on the complement for ``v >= 1e-3``, returning ``-ln(E)``
    spanning ``[-3.81, +45.05]`` using fast hardware FP32 ``log2``.
    """
    LN2: tl.constexpr = 0.6931471805599453
    INV_2P32: tl.constexpr = 2.3283064365386963e-10
    INV_2P64: tl.constexpr = 5.421010862427522e-20
    r0, r1, _, _ = tl.randint4x(step_seed, rng_offs, n_rounds=7)
    r0_u = r0.to(tl.uint32, bitcast=True)
    r1_u = r1.to(tl.uint32, bitcast=True)
    v = r0_u.to(tl.float32) * INV_2P32 + (r1_u.to(tl.float32) + 0.5) * INV_2P64
    c0_u = r0_u ^ 0xFFFFFFFF
    c1_u = r1_u ^ 0xFFFFFFFF
    one_minus_v = (
        c0_u.to(tl.float32) * INV_2P32 + (c1_u.to(tl.float32) + 0.5) * INV_2P64
    )
    e_small = v * (1.0 + v * (0.5 + v * 0.33333334))
    e_large = -LN2 * tl.math.log2(one_minus_v)
    exp1 = tl.where(v < 0.001, e_small, e_large)
    return -LN2 * tl.math.log2(exp1)


@triton.jit
def _sortable_f32_key(val_f32, v):
    """Pack FP32 logit and token id into a positive int64 preserving order & min-id ties."""
    u32 = (val_f32 + 0.0).to(tl.int32, bitcast=True)
    pos = u32 >= 0
    s_i64 = tl.where(
        pos,
        u32.to(tl.int64) | 0x80000000,
        (~u32).to(tl.int64) & 0x7FFFFFFF,
    )
    return (s_i64 << 24) | (0xFFFFFF - v).to(tl.int64)


@triton.jit
def _unpack_f32_key(key):
    s_i64 = (key >> 24) & 0xFFFFFFFF
    pos = (s_i64 & 0x80000000) != 0
    u32 = tl.where(pos, (s_i64 & 0x7FFFFFFF).to(tl.int32), ~(s_i64.to(tl.int32)))
    return u32.to(tl.float32, bitcast=True)


# =============================================================================
# Greedy (Temp == 0) Single-Pass Top-2 + Margin Kernels (SM90+ TMA & Portable)
# =============================================================================
@triton.jit
def _super_fp8_top2_lmhead_kernel(
    h_fp8_ptr,
    h_scale_ptr,
    w_fp8_desc,
    w_row_scale_ptr,
    best1_ptr,
    best2_ptr,
    M,
    V,
    K,
    stride_h,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BM: tl.constexpr,
):
    """Hopper SM90+ TMA + WGMMA single-pass Top-2 + Margin LM head (fixed BM=64)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n0 = pid_n * BLOCK_N
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_k = tl.arange(0, BLOCK_K)
    mmask = offs_m < M

    h_base = h_fp8_ptr + offs_m[:, None].to(tl.int64) * stride_h
    acc = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        h_tile = tl.load(h_base + (k + offs_k)[None, :], mask=mmask[:, None], other=0.0)
        w = w_fp8_desc.load([n0, k])
        acc = tl.dot(w, tl.trans(h_tile), acc)

    offs_n = n0 + tl.arange(0, BLOCK_N)
    nmask = offs_n < V
    w_sc = tl.load(w_row_scale_ptr + offs_n, mask=nmask, other=0.0)
    h_sc = tl.load(h_scale_ptr + offs_m, mask=mmask, other=0.0)
    logits = _scale_fp8_acc(acc, w_sc[:, None], h_sc[None, :])

    valid = nmask[:, None] & (logits == logits)
    key = tl.where(valid, _sortable_f32_key(logits, offs_n[:, None]), 0)

    idx_n = tl.arange(0, BLOCK_N)[:, None]
    k1 = tl.max(key, axis=0)
    a1 = tl.argmax(key, axis=0)
    k2 = tl.max(tl.where(idx_n == a1[None, :], 0, key), axis=0)

    old1 = tl.atomic_max(best1_ptr + offs_m, k1, mask=mmask)
    c2 = tl.maximum(k2, tl.minimum(old1, k1))
    tl.atomic_max(best2_ptr + offs_m, c2, mask=mmask)


@triton.jit
def _spec_fp8_top2_lmhead_portable_kernel(
    h_ptr,
    h_scale_ptr,
    w_fp8_ptr,
    w_row_scale_ptr,
    best1_ptr,
    best2_ptr,
    M,
    V,
    K,
    stride_h,
    stride_wn,
    stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BM: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
    DECODE_FP8_BYTES: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Portable fixed BM=64, BN=128, BK=128 batch-invariant Top-2 + Margin LM head."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n0 = pid_n * BLOCK_N
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mmask = offs_m < M
    nmask = offs_n < V

    h_base = h_ptr + offs_m[:, None].to(tl.int64) * stride_h
    w_base = w_fp8_ptr + offs_n[:, None].to(tl.int64) * stride_wn
    acc = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
    w_zero: tl.constexpr = 0 if DECODE_FP8_BYTES else 0.0
    for k in range(0, K, BLOCK_K):
        k_idx = k + offs_k
        if EVEN_K:
            h_tile = tl.load(h_base + k_idx[None, :], mask=mmask[:, None], other=0.0)
            w_raw = tl.load(
                w_base + k_idx[None, :] * stride_wk, mask=nmask[:, None], other=w_zero
            )
        else:
            kmask = k_idx < K
            h_tile = tl.load(
                h_base + k_idx[None, :],
                mask=mmask[:, None] & kmask[None, :],
                other=0.0,
            )
            w_raw = tl.load(
                w_base + k_idx[None, :] * stride_wk,
                mask=nmask[:, None] & kmask[None, :],
                other=w_zero,
            )
        if USE_FP8_DOT:
            acc = tl.dot(w_raw, tl.trans(h_tile), acc, max_num_imprecise_acc=0)
        else:
            # Exact power-of-two two-band BF16 W8A16 dot: every FP8 E4M3FN value
            # (3 mantissa bits) converts losslessly to BF16 (7 mantissa bits), and
            # splitting |h| >= 1 (* 2^-64) vs |h| < 1 (* 2^+64) maps every finite
            # BF16 coordinate (2^-133 .. 2^128) into normal BF16 [2^-69, 2^64)
            # with zero mantissa loss, zero overflow, zero underflow, and full
            # BF16 Tensor-Core speed.
            w_bf16 = (
                e4m3_from_byte(w_raw).to(tl.bfloat16)
                if DECODE_FP8_BYTES
                else w_raw.to(tl.bfloat16)
            )
            h_f32 = h_tile.to(tl.float32)
            is_hi = tl.abs(h_f32) >= 1.0
            h_hi = tl.where(is_hi, h_f32 * 5.421010862427522e-20, 0.0).to(tl.bfloat16)
            h_lo = tl.where(is_hi, 0.0, h_f32 * 18446744073709551616.0).to(tl.bfloat16)
            acc = tl.dot(w_bf16, tl.trans(h_hi), acc)
            acc_lo = tl.dot(w_bf16, tl.trans(h_lo), acc_lo)

    w_sc = tl.load(w_row_scale_ptr + offs_n, mask=nmask, other=0.0)
    if USE_FP8_DOT:
        h_sc = tl.load(h_scale_ptr + offs_m, mask=mmask, other=0.0)
        logits = _scale_fp8_acc(acc, w_sc[:, None], h_sc[None, :])
    else:
        acc_f64 = (
            acc.to(tl.float64) * 18446744073709551616.0
            + acc_lo.to(tl.float64) * 5.421010862427522e-20
        )
        logits = (
            tl.where(
                acc_f64 == 0.0,
                0.0,
                (acc_f64 * w_sc[:, None].to(tl.float64)).to(tl.float32),
            )
            + 0.0
        )

    valid = nmask[:, None] & (logits == logits)
    key = tl.where(valid, _sortable_f32_key(logits, offs_n[:, None]), 0)

    idx_n = tl.arange(0, BLOCK_N)[:, None]
    k1 = tl.max(key, axis=0)
    a1 = tl.argmax(key, axis=0)
    k2 = tl.max(tl.where(idx_n == a1[None, :], 0, key), axis=0)

    old1 = tl.atomic_max(best1_ptr + offs_m, k1, mask=mmask)
    c2 = tl.maximum(k2, tl.minimum(old1, k1))
    tl.atomic_max(best2_ptr + offs_m, c2, mask=mmask)


@triton.jit
def _spec_fp8_top2_finalize_kernel(
    best1_ptr,
    best2_ptr,
    summary_ptr,
    M,
    OUT_F32: tl.constexpr,
):
    """Unpack Top-2 keys to [M, 4] summary and self-zero scratch buffers for replay."""
    r = tl.program_id(0)
    if r >= M:
        return
    k1 = tl.load(best1_ptr + r)
    k2 = tl.load(best2_ptr + r)
    has1 = k1 != 0
    has2 = k2 != 0
    id1 = tl.where(has1, (0xFFFFFF - (k1 & 0xFFFFFF)).to(tl.int32), -1)
    id2 = tl.where(has2, (0xFFFFFF - (k2 & 0xFFFFFF)).to(tl.int32), -1)
    v1 = tl.where(has1, _unpack_f32_key(k1), 0.0)
    v2 = tl.where(has2, _unpack_f32_key(k2), v1)
    base4 = r.to(tl.int64) * 4
    if OUT_F32:
        margin = tl.where(has1 & has2, tl.where(v1 == v2, 0.0, v1 - v2), 0.0)
        tl.store(summary_ptr + base4 + 0, id1.to(tl.float32))
        tl.store(summary_ptr + base4 + 1, id2.to(tl.float32))
        tl.store(summary_ptr + base4 + 2, margin)
        tl.store(summary_ptr + base4 + 3, v1)
    else:
        v1_f64 = v1.to(tl.float64)
        v2_f64 = v2.to(tl.float64)
        margin_f64 = tl.where(
            has1 & has2, tl.where(v1_f64 == v2_f64, 0.0, v1_f64 - v2_f64), 0.0
        )
        tl.store(summary_ptr + base4 + 0, id1.to(tl.float64))
        tl.store(summary_ptr + base4 + 1, id2.to(tl.float64))
        tl.store(summary_ptr + base4 + 2, margin_f64)
        tl.store(summary_ptr + base4 + 3, v1_f64)
    tl.store(best1_ptr + r, 0)
    tl.store(best2_ptr + r, 0)


# =============================================================================
# Stochastic (Temp > 0) Single-Pass Centered Gumbel-Max + Online LSE
# =============================================================================
@triton.jit
def _super_fp8_gumbel_lse_stage1_kernel(
    h_fp8_ptr,
    h_scale_ptr,
    w_fp8_desc,
    w_row_scale_ptr,
    inv_temp_ptr,
    seed_ptr,
    tile_mraw_ptr,
    tile_sum_ptr,
    tile_gmax_ptr,
    tile_tok_ptr,
    tile_zch_ptr,
    M,
    V,
    K,
    N_TILES,
    row_offset,
    stride_h,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BM: tl.constexpr,
):
    """Hopper SM90+ TMA + WGMMA centered Gumbel-Max + online LSE Stage 1."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n0 = pid_n * BLOCK_N
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mmask = offs_m < M
    nmask = offs_n < V

    h_base = h_fp8_ptr + offs_m[:, None].to(tl.int64) * stride_h
    acc = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        h_tile = tl.load(h_base + (k + offs_k)[None, :], mask=mmask[:, None], other=0.0)
        w = w_fp8_desc.load([n0, k])
        acc = tl.dot(w, tl.trans(h_tile), acc)

    w_sc = tl.load(w_row_scale_ptr + offs_n, mask=nmask, other=0.0)
    h_sc = tl.load(h_scale_ptr + offs_m, mask=mmask, other=0.0)
    inv_t = tl.minimum(tl.load(inv_temp_ptr + offs_m, mask=mmask, other=1.0), 1000000.0)
    raw_logits = _scale_fp8_acc(acc, w_sc[:, None], h_sc[None, :])
    raw_masked = tl.where(nmask[:, None], raw_logits, -float("inf"))

    # Center raw logits per tile in FP64 BEFORE multiplying by 1/T; explicitly
    # guard +inf maxima (uniform over +inf entries), all--inf tiles (zero mass),
    # and individual -inf lanes (preventing -inf * 0.0 = NaN when inv_t == 0).
    m_raw_tile = tl.max(raw_masked, axis=0)
    tile_posinf = m_raw_tile == float("inf")
    tile_finite = (m_raw_tile > -float("inf")) & (~tile_posinf)
    safe_m_tile = tl.where(tile_finite, m_raw_tile, 0.0)
    lane_not_ninf = raw_logits > -float("inf")
    raw_diff_f64 = tl.where(
        lane_not_ninf,
        raw_logits.to(tl.float64) - safe_m_tile[None, :].to(tl.float64),
        0.0,
    )
    z_finite = tl.where(
        lane_not_ninf,
        (raw_diff_f64 * inv_t[None, :].to(tl.float64)).to(tl.float32),
        -float("inf"),
    )
    z_posinf = tl.where(raw_logits == float("inf"), 0.0, -float("inf"))
    z_centered = tl.where(
        nmask[:, None] & tile_finite[None, :],
        z_finite,
        tl.where(nmask[:, None] & tile_posinf[None, :], z_posinf, -float("inf")),
    )

    LOG2E: tl.constexpr = 1.4426950408889634
    tile_active = tile_finite | tile_posinf
    s_tile = tl.sum(
        tl.where(
            nmask[:, None] & tile_active[None, :],
            tl.math.exp2(z_centered * LOG2E),
            0.0,
        ),
        axis=0,
    )

    step_seed = tl.load(seed_ptr).to(tl.int32)
    rng_stride = ((V + 127) // 128) * 128
    rng_offs = (row_offset + offs_m[None, :].to(tl.int64)) * rng_stride + offs_n[
        :, None
    ].to(tl.int64)
    gumbel = _sample_gumbel_f64_from_philox(step_seed, rng_offs)
    g_score = tl.where(nmask[:, None], z_centered + gumbel, -float("inf"))

    g_max = tl.max(g_score, axis=0)
    g_arg = tl.argmax(g_score, axis=0)
    idx_n = tl.arange(0, BLOCK_N)[:, None]
    z_ch = tl.sum(tl.where(idx_n == g_arg[None, :], z_centered, 0.0), axis=0)
    tok_ch = n0 + g_arg

    out_idx = offs_m.to(tl.int64) * N_TILES + pid_n
    tl.store(tile_mraw_ptr + out_idx, m_raw_tile, mask=mmask)
    tl.store(tile_sum_ptr + out_idx, s_tile, mask=mmask)
    tl.store(tile_gmax_ptr + out_idx, g_max, mask=mmask)
    tl.store(tile_tok_ptr + out_idx, tok_ch.to(tl.int32), mask=mmask)
    tl.store(tile_zch_ptr + out_idx, z_ch, mask=mmask)


@triton.jit
def _spec_fp8_gumbel_lse_stage1_portable_kernel(
    h_ptr,
    h_scale_ptr,
    w_fp8_ptr,
    w_row_scale_ptr,
    inv_temp_ptr,
    seed_ptr,
    tile_mraw_ptr,
    tile_sum_ptr,
    tile_gmax_ptr,
    tile_tok_ptr,
    tile_zch_ptr,
    M,
    V,
    K,
    N_TILES,
    row_offset,
    stride_h,
    stride_wn,
    stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BM: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
    DECODE_FP8_BYTES: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Portable batch-invariant single-pass centered Gumbel-Max + online LSE Stage 1."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n0 = pid_n * BLOCK_N
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mmask = offs_m < M
    nmask = offs_n < V

    h_base = h_ptr + offs_m[:, None].to(tl.int64) * stride_h
    w_base = w_fp8_ptr + offs_n[:, None].to(tl.int64) * stride_wn
    acc = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
    w_zero: tl.constexpr = 0 if DECODE_FP8_BYTES else 0.0
    for k in range(0, K, BLOCK_K):
        k_idx = k + offs_k
        if EVEN_K:
            h_tile = tl.load(h_base + k_idx[None, :], mask=mmask[:, None], other=0.0)
            w_raw = tl.load(
                w_base + k_idx[None, :] * stride_wk, mask=nmask[:, None], other=w_zero
            )
        else:
            kmask = k_idx < K
            h_tile = tl.load(
                h_base + k_idx[None, :],
                mask=mmask[:, None] & kmask[None, :],
                other=0.0,
            )
            w_raw = tl.load(
                w_base + k_idx[None, :] * stride_wk,
                mask=nmask[:, None] & kmask[None, :],
                other=w_zero,
            )
        if USE_FP8_DOT:
            acc = tl.dot(w_raw, tl.trans(h_tile), acc, max_num_imprecise_acc=0)
        else:
            # Exact power-of-two two-band BF16 W8A16 dot: every FP8 E4M3FN value
            # (3 mantissa bits) converts losslessly to BF16 (7 mantissa bits), and
            # splitting |h| >= 1 (* 2^-64) vs |h| < 1 (* 2^+64) maps every finite
            # BF16 coordinate (2^-133 .. 2^128) into normal BF16 [2^-69, 2^64)
            # with zero mantissa loss, zero overflow, zero underflow, and full
            # BF16 Tensor-Core speed.
            w_bf16 = (
                e4m3_from_byte(w_raw).to(tl.bfloat16)
                if DECODE_FP8_BYTES
                else w_raw.to(tl.bfloat16)
            )
            h_f32 = h_tile.to(tl.float32)
            is_hi = tl.abs(h_f32) >= 1.0
            h_hi = tl.where(is_hi, h_f32 * 5.421010862427522e-20, 0.0).to(tl.bfloat16)
            h_lo = tl.where(is_hi, 0.0, h_f32 * 18446744073709551616.0).to(tl.bfloat16)
            acc = tl.dot(w_bf16, tl.trans(h_hi), acc)
            acc_lo = tl.dot(w_bf16, tl.trans(h_lo), acc_lo)

    w_sc = tl.load(w_row_scale_ptr + offs_n, mask=nmask, other=0.0)
    inv_t = tl.minimum(tl.load(inv_temp_ptr + offs_m, mask=mmask, other=1.0), 1000000.0)
    if USE_FP8_DOT:
        h_sc = tl.load(h_scale_ptr + offs_m, mask=mmask, other=0.0)
        raw_logits = _scale_fp8_acc(acc, w_sc[:, None], h_sc[None, :])
    else:
        acc_f64 = (
            acc.to(tl.float64) * 18446744073709551616.0
            + acc_lo.to(tl.float64) * 5.421010862427522e-20
        )
        raw_logits = (
            tl.where(
                acc_f64 == 0.0,
                0.0,
                (acc_f64 * w_sc[:, None].to(tl.float64)).to(tl.float32),
            )
            + 0.0
        )
    raw_masked = tl.where(nmask[:, None], raw_logits, -float("inf"))

    m_raw_tile = tl.max(raw_masked, axis=0)
    tile_posinf = m_raw_tile == float("inf")
    tile_finite = (m_raw_tile > -float("inf")) & (~tile_posinf)
    safe_m_tile = tl.where(tile_finite, m_raw_tile, 0.0)
    lane_not_ninf = raw_logits > -float("inf")
    raw_diff_f64 = tl.where(
        lane_not_ninf,
        raw_logits.to(tl.float64) - safe_m_tile[None, :].to(tl.float64),
        0.0,
    )
    z_finite = tl.where(
        lane_not_ninf,
        (raw_diff_f64 * inv_t[None, :].to(tl.float64)).to(tl.float32),
        -float("inf"),
    )
    z_posinf = tl.where(raw_logits == float("inf"), 0.0, -float("inf"))
    z_centered = tl.where(
        nmask[:, None] & tile_finite[None, :],
        z_finite,
        tl.where(nmask[:, None] & tile_posinf[None, :], z_posinf, -float("inf")),
    )

    LOG2E: tl.constexpr = 1.4426950408889634
    tile_active = tile_finite | tile_posinf
    s_tile = tl.sum(
        tl.where(
            nmask[:, None] & tile_active[None, :],
            tl.math.exp2(z_centered * LOG2E),
            0.0,
        ),
        axis=0,
    )

    step_seed = tl.load(seed_ptr).to(tl.int32)
    rng_stride = ((V + 127) // 128) * 128
    rng_offs = (row_offset + offs_m[None, :].to(tl.int64)) * rng_stride + offs_n[
        :, None
    ].to(tl.int64)
    gumbel = _sample_gumbel_f64_from_philox(step_seed, rng_offs)
    g_score = tl.where(nmask[:, None], z_centered + gumbel, -float("inf"))

    g_max = tl.max(g_score, axis=0)
    g_arg = tl.argmax(g_score, axis=0)
    idx_n = tl.arange(0, BLOCK_N)[:, None]
    z_ch = tl.sum(tl.where(idx_n == g_arg[None, :], z_centered, 0.0), axis=0)
    tok_ch = n0 + g_arg

    out_idx = offs_m.to(tl.int64) * N_TILES + pid_n
    tl.store(tile_mraw_ptr + out_idx, m_raw_tile, mask=mmask)
    tl.store(tile_sum_ptr + out_idx, s_tile, mask=mmask)
    tl.store(tile_gmax_ptr + out_idx, g_max, mask=mmask)
    tl.store(tile_tok_ptr + out_idx, tok_ch.to(tl.int32), mask=mmask)
    tl.store(tile_zch_ptr + out_idx, z_ch, mask=mmask)


@triton.jit
def _spec_fp8_gumbel_lse_stage2_kernel(
    tile_mraw_ptr,
    tile_sum_ptr,
    tile_gmax_ptr,
    tile_tok_ptr,
    tile_zch_ptr,
    inv_temp_ptr,
    summary_ptr,
    M,
    N_TILES,
    BLOCK_T: tl.constexpr,
    OUT_F32: tl.constexpr,
):
    """Exact centered two-stage online LogSumExp + Gumbel-Max reduction."""
    r = tl.program_id(0)
    if r >= M:
        return
    base = r.to(tl.int64) * N_TILES
    t_offs = tl.arange(0, BLOCK_T)
    t_mask = t_offs < N_TILES

    inv_t = tl.minimum(tl.load(inv_temp_ptr + r), 1000000.0)
    mraw_vec = tl.load(tile_mraw_ptr + base + t_offs, mask=t_mask, other=-float("inf"))
    s_vec = tl.load(tile_sum_ptr + base + t_offs, mask=t_mask, other=0.0)
    gm_vec = tl.load(tile_gmax_ptr + base + t_offs, mask=t_mask, other=-float("inf"))
    tok_vec = tl.load(tile_tok_ptr + base + t_offs, mask=t_mask, other=0)
    zch_vec = tl.load(tile_zch_ptr + base + t_offs, mask=t_mask, other=-float("inf"))

    m_raw_glob = tl.max(mraw_vec, axis=0)
    glob_posinf = m_raw_glob == float("inf")
    glob_finite = (m_raw_glob > -float("inf")) & (~glob_posinf)
    has_mass = glob_finite | glob_posinf
    safe_m_glob = tl.where(glob_finite, m_raw_glob, 0.0)
    t_valid = tl.where(
        glob_posinf,
        t_mask & (mraw_vec == float("inf")),
        t_mask & (mraw_vec > -float("inf")),
    )
    shift_vec = tl.where(
        t_valid,
        tl.where(
            glob_posinf,
            0.0,
            (
                (mraw_vec.to(tl.float64) - safe_m_glob.to(tl.float64))
                * inv_t.to(tl.float64)
            ).to(tl.float32),
        ),
        -float("inf"),
    )
    s_glob = tl.sum(tl.where(t_valid, s_vec * tl.exp(shift_vec), 0.0), axis=0)
    valid_mass = has_mass & (s_glob > 0.0)
    safe_s_glob = tl.where(valid_mass, s_glob, 1.0)
    log_s_glob = tl.log(safe_s_glob)
    # Accumulate LSE in FP64 so extreme temperatures (e.g. T=1e-6 with large equal
    # logits) preserve log(s_glob) alongside m_raw_glob * inv_t.
    lse_f64 = tl.where(
        glob_posinf,
        float("inf"),
        tl.where(
            glob_finite,
            m_raw_glob.to(tl.float64) * inv_t.to(tl.float64)
            + log_s_glob.to(tl.float64),
            -float("inf"),
        ),
    )

    gm_glob = tl.where(t_valid, gm_vec + shift_vec, -float("inf"))
    best_t = tl.argmax(gm_glob, axis=0)
    is_best = t_offs == best_t
    tok_id = tl.where(valid_mass, tl.sum(tl.where(is_best, tok_vec, 0), axis=0), 0)
    z_ch_centered = tl.sum(tl.where(is_best, zch_vec + shift_vec, 0.0), axis=0)

    q_chosen = tl.where(valid_mass, tl.exp(z_ch_centered - log_s_glob), 0.0)
    p_top1 = tl.where(valid_mass, 1.0 / safe_s_glob, 0.0)

    out4 = r.to(tl.int64) * 4
    if OUT_F32:
        tl.store(summary_ptr + out4 + 0, tok_id.to(tl.float32))
        tl.store(summary_ptr + out4 + 1, q_chosen)
        tl.store(summary_ptr + out4 + 2, p_top1)
        tl.store(summary_ptr + out4 + 3, lse_f64.to(tl.float32))
    else:
        tl.store(summary_ptr + out4 + 0, tok_id.to(tl.float64))
        tl.store(summary_ptr + out4 + 1, q_chosen.to(tl.float64))
        tl.store(summary_ptr + out4 + 2, p_top1.to(tl.float64))
        tl.store(summary_ptr + out4 + 3, lse_f64)


@triton.jit
def _super_fp8_single_row_logits_kernel(
    h_fp8_ptr,
    h_scale_ptr,
    w_fp8_desc,
    w_row_scale_ptr,
    out_logits_f32_ptr,
    V,
    K,
    stride_h,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BM: tl.constexpr,
):
    """Bit-identical Hopper SM90+ single-row FP32 logits materialization for rollback."""
    pid_n = tl.program_id(0)
    n0 = pid_n * BLOCK_N
    offs_m = tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mmask = offs_m < 1
    nmask = offs_n < V

    h_base = h_fp8_ptr + offs_m[:, None].to(tl.int64) * stride_h
    acc = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        h_tile = tl.load(h_base + (k + offs_k)[None, :], mask=mmask[:, None], other=0.0)
        w = w_fp8_desc.load([n0, k])
        acc = tl.dot(w, tl.trans(h_tile), acc)

    w_sc = tl.load(w_row_scale_ptr + offs_n, mask=nmask, other=0.0)
    h_sc0 = tl.load(h_scale_ptr)
    acc0 = tl.sum(tl.where(offs_m[None, :] == 0, acc, 0.0), axis=1)
    logits0 = _scale_fp8_acc(acc0, w_sc, h_sc0)
    tl.store(out_logits_f32_ptr + offs_n, logits0, mask=nmask)


@triton.jit
def _spec_fp8_single_row_logits_portable_kernel(
    h_ptr,
    h_scale_ptr,
    w_fp8_ptr,
    w_row_scale_ptr,
    out_logits_f32_ptr,
    V,
    K,
    stride_h,
    stride_wn,
    stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BM: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
    DECODE_FP8_BYTES: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Bit-identical portable single-row FP32 logits materialization for rollback."""
    pid_n = tl.program_id(0)
    n0 = pid_n * BLOCK_N
    offs_m = tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mmask = offs_m < 1
    nmask = offs_n < V

    h_base = h_ptr + offs_m[:, None].to(tl.int64) * stride_h
    w_base = w_fp8_ptr + offs_n[:, None].to(tl.int64) * stride_wn
    acc = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
    acc_lo = tl.zeros((BLOCK_N, BM), dtype=tl.float32)
    w_zero: tl.constexpr = 0 if DECODE_FP8_BYTES else 0.0
    for k in range(0, K, BLOCK_K):
        k_idx = k + offs_k
        if EVEN_K:
            h_tile = tl.load(h_base + k_idx[None, :], mask=mmask[:, None], other=0.0)
            w_raw = tl.load(
                w_base + k_idx[None, :] * stride_wk, mask=nmask[:, None], other=w_zero
            )
        else:
            kmask = k_idx < K
            h_tile = tl.load(
                h_base + k_idx[None, :],
                mask=mmask[:, None] & kmask[None, :],
                other=0.0,
            )
            w_raw = tl.load(
                w_base + k_idx[None, :] * stride_wk,
                mask=nmask[:, None] & kmask[None, :],
                other=w_zero,
            )
        if USE_FP8_DOT:
            acc = tl.dot(w_raw, tl.trans(h_tile), acc, max_num_imprecise_acc=0)
        else:
            # Exact power-of-two two-band BF16 W8A16 dot: every FP8 E4M3FN value
            # (3 mantissa bits) converts losslessly to BF16 (7 mantissa bits), and
            # splitting |h| >= 1 (* 2^-64) vs |h| < 1 (* 2^+64) maps every finite
            # BF16 coordinate (2^-133 .. 2^128) into normal BF16 [2^-69, 2^64)
            # with zero mantissa loss, zero overflow, zero underflow, and full
            # BF16 Tensor-Core speed.
            w_bf16 = (
                e4m3_from_byte(w_raw).to(tl.bfloat16)
                if DECODE_FP8_BYTES
                else w_raw.to(tl.bfloat16)
            )
            h_f32 = h_tile.to(tl.float32)
            is_hi = tl.abs(h_f32) >= 1.0
            h_hi = tl.where(is_hi, h_f32 * 5.421010862427522e-20, 0.0).to(tl.bfloat16)
            h_lo = tl.where(is_hi, 0.0, h_f32 * 18446744073709551616.0).to(tl.bfloat16)
            acc = tl.dot(w_bf16, tl.trans(h_hi), acc)
            acc_lo = tl.dot(w_bf16, tl.trans(h_lo), acc_lo)

    w_sc = tl.load(w_row_scale_ptr + offs_n, mask=nmask, other=0.0)
    if USE_FP8_DOT:
        h_sc0 = tl.load(h_scale_ptr)
        acc0 = tl.sum(tl.where(offs_m[None, :] == 0, acc, 0.0), axis=1)
        logits0 = _scale_fp8_acc(acc0, w_sc, h_sc0)
    else:
        acc0_hi = tl.sum(tl.where(offs_m[None, :] == 0, acc, 0.0), axis=1)
        acc0_lo = tl.sum(tl.where(offs_m[None, :] == 0, acc_lo, 0.0), axis=1)
        acc0_f64 = (
            acc0_hi.to(tl.float64) * 18446744073709551616.0
            + acc0_lo.to(tl.float64) * 5.421010862427522e-20
        )
        logits0 = (
            tl.where(
                acc0_f64 == 0.0,
                0.0,
                (acc0_f64 * w_sc.to(tl.float64)).to(tl.float32),
            )
            + 0.0
        )
    tl.store(out_logits_f32_ptr + offs_n, logits0, mask=nmask)


class _LMHeadScratch:
    """Per-stream eager scratch (never shared across concurrent streams or captures)."""

    def __init__(self, max_rows: int, hidden_dim: int, n_tiles: int, dev: torch.device):
        self.h_q = torch.empty(
            (max_rows, hidden_dim), dtype=torch.float8_e4m3fn, device=dev
        )
        self.h_sc = torch.empty((max_rows, 1), dtype=torch.float32, device=dev)
        self.best1 = torch.zeros((max_rows,), dtype=torch.int64, device=dev)
        self.best2 = torch.zeros((max_rows,), dtype=torch.int64, device=dev)
        self.tile_mraw = torch.empty(
            (max_rows, n_tiles), dtype=torch.float32, device=dev
        )
        self.tile_sum = torch.empty(
            (max_rows, n_tiles), dtype=torch.float32, device=dev
        )
        self.tile_gmax = torch.empty(
            (max_rows, n_tiles), dtype=torch.float32, device=dev
        )
        self.tile_tok = torch.empty((max_rows, n_tiles), dtype=torch.int32, device=dev)
        self.tile_zch = torch.empty(
            (max_rows, n_tiles), dtype=torch.float32, device=dev
        )
        self.row1_q = torch.empty(
            (1, hidden_dim), dtype=torch.float8_e4m3fn, device=dev
        )
        self.row1_sc = torch.empty((1, 1), dtype=torch.float32, device=dev)
        self.last_pruned_h = torch.empty(
            (max_rows, hidden_dim), dtype=torch.bfloat16, device=dev
        )


class SpecFP8LMHead:
    """Single-pass per-row-scaled FP8 speculative LM head for BiSpec filter passes.

    Eliminates ``[M, V]`` HBM logits allocation and writes during non-committing
    speculative filtering:
    - Greedy (``Temp == 0``): single-pass Top-2 + Margin (:meth:`pack_top2_summary`).
    - Stochastic (``Temp > 0``): single-pass centered Philox Gumbel-Max +
      two-stage online LogSumExp (:meth:`sample_gumbel_lse_summary`) with
      bit-identical single-row rollback logits
      (:meth:`materialize_single_row_logits`) and FP32-consistent rollback
      probabilities (:meth:`materialize_single_row_probs`, agreeing within
      standard FP32 tolerance ``<= 1e-5`` under normal temperatures since
      batched sampling stores FP32 ``1/T`` while rollback divides in FP64).

    Uses Hopper TMA + WGMMA on SM90+, portable FP8 dot on SM89, and byte-backed
    ``e4m3_from_byte`` two-band BF16 W8A16 decoding on SM80/SM86, all with fixed
    ``BM=64, BN=128, BK=128`` tiling for exact batch invariance.

    Numerical contract:
    - Per-row weight and activation scales are persisted in IEEE-754 ``float32``
      (``~1e-7`` relative ULP on normal scales, gradual underflow on subnormal
      scales ``sc < 2^-126``), matching standard FP8 speculative filtering;
      quantization division uses FP64 when ``0 < sc < 1e-30`` so tiny rows
      (e.g. ``2^-120``) never overflow an FP32 reciprocal.

    Ownership contract:
    - Returned summary/logits tensors are freshly owned (never aliased across
      calls or concurrent streams) unless the caller passes an explicit ``out``
      tensor. Caller-supplied ``out`` and ``hidden_snapshot_out`` buffers must
      not overlap each other, any active input tensor (``hidden_states``,
      ``inv_temperatures``, ``temperatures``, ``seed``), or internal replay
      parameter/weight buffers.
    - Parameter buffers (``inv_temp_buf``, ``seed_buf``) are allocated once at
      ``max_rows`` and remain pointer-immutable forever; hidden-state snapshots
      (``last_pruned_h`` or explicit ``hidden_snapshot_out``) are isolated per
      CUDA graph capture, per stream, and per eager overflow call so concurrent
      captures never race and overflow batches never leave stale snapshots.
      When multiple CUDA graphs are captured on the *same* stream, graph replay
      does not re-enter Python so :attr:`last_pruned_h` reflects only the most
      recently captured graph; pass an explicit ``hidden_snapshot_out`` (or
      retain the capture-time ``last_pruned_h`` tensor reference per graph).
    """

    def __init__(
        self,
        weight_bf16: torch.Tensor,
        max_rows: int = 256,
        *,
        out_dtype: torch.dtype = torch.float64,
        use_tma: bool | None = None,
        _force_byte_decode: bool = False,
    ) -> None:
        if not isinstance(weight_bf16, torch.Tensor) or weight_bf16.ndim != 2:
            raise ValueError("weight_bf16 must be a 2D tensor [V, K]")
        if not weight_bf16.is_cuda or weight_bf16.dtype != torch.bfloat16:
            raise ValueError(
                f"weight_bf16 must be CUDA bfloat16, got device={weight_bf16.device}, "
                f"dtype={weight_bf16.dtype}"
            )
        vocab_size, hidden_dim = weight_bf16.shape
        if vocab_size < 2 or vocab_size > _MAX_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be in [2, {_MAX_VOCAB_SIZE}], got {vocab_size}"
            )
        if hidden_dim < 16:
            raise ValueError(f"hidden_dim must be >= 16, got {hidden_dim}")
        if max_rows <= 0:
            raise ValueError(f"max_rows must be positive, got {max_rows}")
        _validate_out_dtype(out_dtype)

        w = weight_bf16.detach().contiguous()
        dev = w.device
        self.V = int(vocab_size)
        self.K = int(hidden_dim)
        self.device = dev
        self._dev_idx = _device_index(dev)
        self.out_dtype = out_dtype
        self.max_rows = int(max_rows)
        self.n_tiles = triton.cdiv(self.V, _BLOCK_N)
        self.block_t = max(64, triton.next_power_of_2(self.n_tiles))
        self.even_k = (self.K % _BLOCK_K) == 0

        with torch.cuda.device(dev):
            native_fp8 = _supports_native_fp8_dot(dev)
            self.decode_fp8_bytes = bool(
                _force_byte_decode or (not native_fp8) or fp8_loads_from_bytes()
            )
            self.use_fp8_dot = (not self.decode_fp8_bytes) and native_fp8
            self.w_fp8 = torch.empty(
                (self.V, self.K), dtype=torch.float8_e4m3fn, device=dev
            )
            self.w_row_scale = torch.empty((self.V,), dtype=torch.float32, device=dev)
            chunk = 16384
            for s0 in range(0, self.V, chunk):
                s1 = min(self.V, s0 + chunk)
                wc_f64 = w[s0:s1].to(torch.float64)
                sc_f64 = wc_f64.abs().amax(dim=-1) / 448.0
                safe_sc_f64 = torch.where(sc_f64 > 0.0, sc_f64, torch.ones_like(sc_f64))
                scaled = torch.where(
                    (sc_f64 > 0.0)[:, None], wc_f64 / safe_sc_f64[:, None], 0.0
                ).to(torch.float32)
                self.w_row_scale[s0:s1] = sc_f64.to(torch.float32)
                self.w_fp8[s0:s1] = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            # Byte-backed view for SM80/SM86 where Triton rejects fp8e4nv pointers.
            self._w_fp8_u8 = self.w_fp8.view(torch.uint8)

            tma_eligible = (
                self.use_fp8_dot
                and _supports_tma(dev)
                and self.even_k
                and (self.w_fp8.data_ptr() % 16 == 0)
            )
            if use_tma is None:
                self.use_tma = tma_eligible
            else:
                self.use_tma = bool(use_tma) and tma_eligible
            self._w_desc = (
                TensorDescriptor.from_tensor(self.w_fp8, [_BLOCK_N, _BLOCK_K])
                if self.use_tma
                else None
            )

            # Immutable parameter buffers (addresses never replaced).
            self.inv_temp_buf = torch.ones(
                (self.max_rows,), dtype=torch.float32, device=dev
            )
            self.seed_buf = torch.zeros((1,), dtype=torch.int32, device=dev)
            # Stream-scoped eager scratch & per-stream/capture hidden snapshots.
            self._stream_scratch: dict[int, _LMHeadScratch] = {}
            self._stream_last_pruned_h: dict[int, torch.Tensor] = {}

    @property
    def last_pruned_h(self) -> torch.Tensor:
        """Latest hidden-state snapshot recorded on the current CUDA stream.

        Note: if multiple CUDA graphs are captured on the same stream, replay
        does not re-enter Python to update this lookup. Retain the capture-time
        tensor reference or pass ``hidden_snapshot_out`` per graph instead.
        """
        stream_ptr = int(torch.cuda.current_stream(self._dev_idx).cuda_stream)
        snap = self._stream_last_pruned_h.get(stream_ptr)
        if snap is not None:
            return snap
        return self._get_eager_scratch().last_pruned_h

    def _get_eager_scratch(self) -> _LMHeadScratch:
        stream_ptr = int(torch.cuda.current_stream(self._dev_idx).cuda_stream)
        sc = self._stream_scratch.get(stream_ptr)
        if sc is None:
            sc = _LMHeadScratch(self.max_rows, self.K, self.n_tiles, self.device)
            self._stream_scratch[stream_ptr] = sc
        return sc

    @classmethod
    def from_lm_head(
        cls,
        lm_head: Any,
        max_rows: int = 256,
        *,
        valid_vocab_size: int | None = None,
        out_dtype: torch.dtype = torch.float64,
        use_tma: bool | None = None,
    ) -> SpecFP8LMHead:
        """Build a SpecFP8LMHead from a model's BF16 LM head, trimming padded vocab rows."""
        weight = lm_head.weight.data
        limit = weight.shape[0]
        if valid_vocab_size is not None:
            v_req = int(valid_vocab_size)
            if v_req < 2 or v_req > limit:
                raise ValueError(
                    f"valid_vocab_size must be in [2, {limit}], got {v_req}"
                )
            limit = v_req
        else:
            org_vocab = getattr(lm_head, "org_vocab_size", None)
            if org_vocab is not None and 0 < int(org_vocab) < limit:
                limit = int(org_vocab)
        return cls(
            weight[:limit],
            max_rows=max_rows,
            out_dtype=out_dtype,
            use_tma=use_tma,
        )

    def nbytes_weights(self) -> int:
        return int(
            self.w_fp8.numel() * self.w_fp8.element_size()
            + self.w_row_scale.numel() * self.w_row_scale.element_size()
        )

    @torch.no_grad()
    def set_seed(self, seed: int | torch.Tensor) -> None:
        """Update the device-side Philox seed buffer in place (CUDA-graph replay safe)."""
        if isinstance(seed, torch.Tensor):
            if seed.numel() != 1:
                raise ValueError(
                    f"seed tensor must have exactly 1 element, got shape {tuple(seed.shape)}"
                )
            self.seed_buf.copy_(
                seed.reshape(1).to(device=self.device, dtype=torch.int32)
            )
        else:
            self.seed_buf.fill_(_normalize_seed_int32(seed))

    @torch.no_grad()
    def set_stochastic_params(
        self,
        inv_temperatures: torch.Tensor | None = None,
        *,
        temperatures: torch.Tensor | float | None = None,
        seed: int | torch.Tensor | None = None,
        num_rows: int | None = None,
    ) -> None:
        """Update immutable inverse-temperature and seed buffers in place."""
        if inv_temperatures is not None and temperatures is not None:
            raise ValueError("Pass at most one of inv_temperatures or temperatures")
        # Validate seed cardinality and row bounds BEFORE mutating any buffer.
        if isinstance(seed, torch.Tensor) and seed.numel() != 1:
            raise ValueError(
                f"seed tensor must have exactly 1 element, got shape {tuple(seed.shape)}"
            )
        if inv_temperatures is not None:
            inv_t = inv_temperatures.reshape(-1)
            n = inv_t.numel() if num_rows is None else int(num_rows)
            if n < 0 or n > self.max_rows or n > inv_t.numel():
                raise ValueError(
                    f"num_rows={n} out of valid range [0, min(max_rows={self.max_rows}, "
                    f"inv_temperatures.numel()={inv_t.numel()})]"
                )
            if n > 0:
                self.inv_temp_buf[:n].copy_(
                    inv_t[:n]
                    .to(device=self.device, dtype=torch.float32)
                    .clamp_max(_MAX_INV_TEMPERATURE)
                )
        elif temperatures is not None:
            if isinstance(temperatures, torch.Tensor):
                t_flat = temperatures.reshape(-1)
                n = t_flat.numel() if num_rows is None else int(num_rows)
                if n < 0 or n > self.max_rows or n > t_flat.numel():
                    raise ValueError(
                        f"num_rows={n} out of valid range [0, min(max_rows={self.max_rows}, "
                        f"temperatures.numel()={t_flat.numel()})]"
                    )
                if n > 0:
                    inv_t = torch.reciprocal(
                        t_flat[:n]
                        .to(device=self.device, dtype=torch.float64)
                        .clamp_min(1e-6)
                    ).to(torch.float32)
                    self.inv_temp_buf[:n].copy_(inv_t)
            else:
                temp_val = max(1e-6, float(temperatures))
                n = self.max_rows if num_rows is None else int(num_rows)
                if n < 0 or n > self.max_rows:
                    raise ValueError(
                        f"num_rows={n} out of valid range [0, {self.max_rows}]"
                    )
                if n > 0:
                    self.inv_temp_buf[:n].fill_(1.0 / temp_val)
        if seed is not None:
            self.set_seed(seed)

    def _validate_hidden_meta(self, hidden_states: torch.Tensor) -> None:
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.K:
            raise ValueError(
                f"Expected hidden_states of shape [M, {self.K}], "
                f"got {tuple(hidden_states.shape)}"
            )
        if hidden_states.device != self.device:
            raise ValueError(
                f"hidden_states on {hidden_states.device}, expected {self.device}"
            )

    def _validate_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self._validate_hidden_meta(hidden_states)
        hc = (
            hidden_states.to(torch.bfloat16)
            if hidden_states.dtype != torch.bfloat16
            else hidden_states
        )
        return hc if hc.is_contiguous() else hc.contiguous()

    def _quantize_hidden(
        self,
        hc: torch.Tensor,
        *,
        capturing: bool,
        scratch: _LMHeadScratch | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_rows = hc.shape[0]
        if not self.use_fp8_dot:
            return hc, self.inv_temp_buf
        if capturing or scratch is None:
            hq = torch.empty(
                (num_rows, self.K), dtype=torch.float8_e4m3fn, device=self.device
            )
            hsc = torch.empty((num_rows, 1), dtype=torch.float32, device=self.device)
        else:
            hq = scratch.h_q[:num_rows]
            hsc = scratch.h_sc[:num_rows]
        _quant_per_token_fp8(hc, hq, hsc)
        return hq, hsc.view(-1)

    def _resolve_out_tensor(
        self,
        out: torch.Tensor | None,
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if out is None:
            return torch.empty(shape, dtype=dtype, device=self.device)
        if (
            out.device != self.device
            or out.dtype != dtype
            or tuple(out.shape) != shape
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be contiguous {dtype} tensor of shape {shape} on {self.device}, "
                f"got shape={tuple(out.shape)}, dtype={out.dtype}, device={out.device}, "
                f"contiguous={out.is_contiguous()}"
            )
        return out

    def _launch_top2_chunk(
        self,
        hc: torch.Tensor,
        out_chunk: torch.Tensor,
        *,
        dtype: torch.dtype,
        capturing: bool,
        scratch: _LMHeadScratch | None,
    ) -> None:
        num_rows = hc.shape[0]
        if scratch is not None:
            best1 = scratch.best1
            best2 = scratch.best2
        else:
            best1 = torch.zeros((num_rows,), dtype=torch.int64, device=self.device)
            best2 = torch.zeros((num_rows,), dtype=torch.int64, device=self.device)

        h_in, hs_in = self._quantize_hidden(hc, capturing=capturing, scratch=scratch)
        grid = (self.n_tiles, triton.cdiv(num_rows, _BLOCK_M))
        if self.use_tma:
            _super_fp8_top2_lmhead_kernel[grid](
                h_in,
                hs_in,
                self._w_desc,
                self.w_row_scale,
                best1,
                best2,
                num_rows,
                self.V,
                self.K,
                h_in.stride(0),
                BLOCK_N=_BLOCK_N,
                BLOCK_K=_BLOCK_K,
                BM=_BLOCK_M,
                num_warps=4,
                num_stages=4,
            )
        else:
            w_in = self._w_fp8_u8 if self.decode_fp8_bytes else self.w_fp8
            _spec_fp8_top2_lmhead_portable_kernel[grid](
                h_in,
                hs_in,
                w_in,
                self.w_row_scale,
                best1,
                best2,
                num_rows,
                self.V,
                self.K,
                h_in.stride(0),
                w_in.stride(0),
                w_in.stride(1),
                BLOCK_N=_BLOCK_N,
                BLOCK_K=_BLOCK_K,
                BM=_BLOCK_M,
                USE_FP8_DOT=self.use_fp8_dot,
                DECODE_FP8_BYTES=self.decode_fp8_bytes,
                EVEN_K=self.even_k,
                num_warps=4,
                num_stages=3,
            )
        _spec_fp8_top2_finalize_kernel[(num_rows,)](
            best1,
            best2,
            out_chunk,
            num_rows,
            OUT_F32=(dtype == torch.float32),
            num_warps=1,
        )

    @torch.no_grad()
    def pack_top2_summary(
        self,
        hidden_states: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Temp == 0 single-pass Top-2 + Margin -> ``[M, 4]`` (id1, id2, margin, top1_val)."""
        dtype = self.out_dtype if out_dtype is None else out_dtype
        _validate_out_dtype(dtype)
        self._validate_hidden_meta(hidden_states)
        num_rows = hidden_states.shape[0]
        with torch.cuda.device(self.device):
            out_buf = self._resolve_out_tensor(out, (num_rows, 4), dtype)
            if out is not None:
                for src_name, src_t in (
                    ("hidden_states", hidden_states),
                    ("inv_temp_buf", self.inv_temp_buf),
                    ("seed_buf", self.seed_buf),
                    ("w_fp8", self.w_fp8),
                    ("w_row_scale", self.w_row_scale),
                ):
                    if _tensors_overlap(out_buf, src_t):
                        raise ValueError(
                            f"out must not alias live operand {src_name!r}"
                        )
            if num_rows == 0:
                return out_buf

            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and num_rows > self.max_rows:
                raise ValueError(
                    f"Batch rows M={num_rows} exceeds SpecFP8LMHead max_rows={self.max_rows} "
                    "during CUDA graph capture; initialize with a larger max_rows."
                )

            if num_rows <= _MAX_GRID_Y_ROWS:
                hc = self._validate_hidden(hidden_states)
                scratch = (
                    self._get_eager_scratch()
                    if (not capturing and num_rows <= self.max_rows)
                    else None
                )
                self._launch_top2_chunk(
                    hc, out_buf, dtype=dtype, capturing=capturing, scratch=scratch
                )
            else:
                for r0 in range(0, num_rows, _OVERFLOW_CHUNK_ROWS):
                    r1 = min(num_rows, r0 + _OVERFLOW_CHUNK_ROWS)
                    hc_chunk = self._validate_hidden(hidden_states[r0:r1])
                    self._launch_top2_chunk(
                        hc_chunk,
                        out_buf[r0:r1],
                        dtype=dtype,
                        capturing=capturing,
                        scratch=None,
                    )
            return out_buf

    @torch.no_grad()
    def pack_top2_components(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return structured ``(top1_ids, top2_ids, margins, top1_vals)`` from Top-2 summary."""
        summary = self.pack_top2_summary(hidden_states, out_dtype=torch.float32)
        return (
            summary[:, 0].to(torch.int32),
            summary[:, 1].to(torch.int32),
            summary[:, 2].contiguous(),
            summary[:, 3].contiguous(),
        )

    def _resolve_inv_temps(
        self,
        num_rows: int,
        inv_temperatures: torch.Tensor | None,
        temperatures: torch.Tensor | float | None,
    ) -> torch.Tensor:
        if inv_temperatures is not None and temperatures is not None:
            raise ValueError("Pass at most one of inv_temperatures or temperatures")
        if inv_temperatures is not None:
            inv_flat = inv_temperatures.reshape(-1)
            if inv_flat.numel() < num_rows:
                raise ValueError(
                    f"inv_temperatures numel={inv_flat.numel()} < M={num_rows}"
                )
            needs_stage = (
                inv_flat.device != self.device
                or inv_flat.dtype != torch.float32
                or (num_rows > 1 and inv_flat.stride(0) != 1)
            )
            if needs_stage:
                return (
                    inv_flat[:num_rows]
                    .to(device=self.device, dtype=torch.float32)
                    .clamp_max(_MAX_INV_TEMPERATURE)
                    .contiguous()
                )
            return inv_flat
        if temperatures is not None:
            if isinstance(temperatures, torch.Tensor):
                t_flat = temperatures.reshape(-1)
                if t_flat.numel() < num_rows:
                    raise ValueError(
                        f"temperatures numel={t_flat.numel()} < M={num_rows}"
                    )
                return (
                    torch.reciprocal(
                        t_flat[:num_rows]
                        .to(device=self.device, dtype=torch.float64)
                        .clamp_min(1e-6)
                    )
                    .to(torch.float32)
                    .contiguous()
                )
            temp_val = max(1e-6, float(temperatures))
            return torch.full(
                (num_rows,), 1.0 / temp_val, dtype=torch.float32, device=self.device
            )
        if num_rows <= self.max_rows:
            return self.inv_temp_buf
        # Eager overflow with default inv_temp_buf: extend immutably into temp tensor.
        inv_ext = torch.ones((num_rows,), dtype=torch.float32, device=self.device)
        inv_ext[: self.max_rows].copy_(self.inv_temp_buf)
        return inv_ext

    def _resolve_seed_ptr(self, seed: int | torch.Tensor | None) -> torch.Tensor:
        if seed is None:
            return self.seed_buf
        if isinstance(seed, torch.Tensor):
            if seed.numel() != 1:
                raise ValueError(
                    f"seed tensor must have exactly 1 element, got shape {tuple(seed.shape)}"
                )
            if seed.device == self.device and seed.dtype == torch.int32:
                return seed.reshape(1)
            return (
                seed.reshape(1).to(device=self.device, dtype=torch.int32).contiguous()
            )
        # Use device-side fill (capture-safe; avoids synchronous H2D copy).
        return torch.full(
            (1,), _normalize_seed_int32(seed), dtype=torch.int32, device=self.device
        )

    def _launch_gumbel_chunk(
        self,
        hc: torch.Tensor,
        inv_t_ptr: torch.Tensor,
        seed_ptr: torch.Tensor,
        out_chunk: torch.Tensor,
        *,
        row_offset: int,
        dtype: torch.dtype,
        capturing: bool,
        scratch: _LMHeadScratch | None,
    ) -> None:
        num_rows = hc.shape[0]
        if scratch is not None:
            tile_mraw = scratch.tile_mraw
            tile_sum = scratch.tile_sum
            tile_gmax = scratch.tile_gmax
            tile_tok = scratch.tile_tok
            tile_zch = scratch.tile_zch
        else:
            tile_mraw = torch.empty(
                (num_rows, self.n_tiles), dtype=torch.float32, device=self.device
            )
            tile_sum = torch.empty(
                (num_rows, self.n_tiles), dtype=torch.float32, device=self.device
            )
            tile_gmax = torch.empty(
                (num_rows, self.n_tiles), dtype=torch.float32, device=self.device
            )
            tile_tok = torch.empty(
                (num_rows, self.n_tiles), dtype=torch.int32, device=self.device
            )
            tile_zch = torch.empty(
                (num_rows, self.n_tiles), dtype=torch.float32, device=self.device
            )

        h_in, hs_in = self._quantize_hidden(hc, capturing=capturing, scratch=scratch)
        grid = (self.n_tiles, triton.cdiv(num_rows, _BLOCK_M))
        if self.use_tma:
            _super_fp8_gumbel_lse_stage1_kernel[grid](
                h_in,
                hs_in,
                self._w_desc,
                self.w_row_scale,
                inv_t_ptr,
                seed_ptr,
                tile_mraw,
                tile_sum,
                tile_gmax,
                tile_tok,
                tile_zch,
                num_rows,
                self.V,
                self.K,
                self.n_tiles,
                row_offset,
                h_in.stride(0),
                BLOCK_N=_BLOCK_N,
                BLOCK_K=_BLOCK_K,
                BM=_BLOCK_M,
                num_warps=8,
                num_stages=4,
            )
        else:
            w_in = self._w_fp8_u8 if self.decode_fp8_bytes else self.w_fp8
            _spec_fp8_gumbel_lse_stage1_portable_kernel[grid](
                h_in,
                hs_in,
                w_in,
                self.w_row_scale,
                inv_t_ptr,
                seed_ptr,
                tile_mraw,
                tile_sum,
                tile_gmax,
                tile_tok,
                tile_zch,
                num_rows,
                self.V,
                self.K,
                self.n_tiles,
                row_offset,
                h_in.stride(0),
                w_in.stride(0),
                w_in.stride(1),
                BLOCK_N=_BLOCK_N,
                BLOCK_K=_BLOCK_K,
                BM=_BLOCK_M,
                USE_FP8_DOT=self.use_fp8_dot,
                DECODE_FP8_BYTES=self.decode_fp8_bytes,
                EVEN_K=self.even_k,
                num_warps=8,
                num_stages=3,
            )
        stage2_warps = 4 if self.block_t <= 2048 else 8
        _spec_fp8_gumbel_lse_stage2_kernel[(num_rows,)](
            tile_mraw,
            tile_sum,
            tile_gmax,
            tile_tok,
            tile_zch,
            inv_t_ptr,
            out_chunk,
            num_rows,
            self.n_tiles,
            BLOCK_T=self.block_t,
            OUT_F32=(dtype == torch.float32),
            num_warps=stage2_warps,
        )

    @torch.no_grad()
    def sample_gumbel_lse_summary(
        self,
        hidden_states: torch.Tensor,
        *,
        inv_temperatures: torch.Tensor | None = None,
        temperatures: torch.Tensor | float | None = None,
        seed: int | torch.Tensor | None = None,
        save_hidden: bool = True,
        hidden_snapshot_out: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Temp > 0 single-pass centered Gumbel-Max + online LSE -> ``[M, 4]``."""
        dtype = self.out_dtype if out_dtype is None else out_dtype
        _validate_out_dtype(dtype)
        self._validate_hidden_meta(hidden_states)
        if inv_temperatures is not None and temperatures is not None:
            raise ValueError("Pass at most one of inv_temperatures or temperatures")
        if isinstance(seed, torch.Tensor) and seed.numel() != 1:
            raise ValueError(
                f"seed tensor must have exactly 1 element, got shape {tuple(seed.shape)}"
            )
        num_rows = hidden_states.shape[0]
        with torch.cuda.device(self.device):
            out_buf = self._resolve_out_tensor(out, (num_rows, 4), dtype)
            if num_rows == 0:
                return out_buf

            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and num_rows > self.max_rows:
                raise ValueError(
                    f"Batch rows M={num_rows} exceeds SpecFP8LMHead max_rows={self.max_rows} "
                    "during CUDA graph capture; initialize with a larger max_rows."
                )

            if hidden_snapshot_out is not None:
                if (
                    hidden_snapshot_out.device != self.device
                    or hidden_snapshot_out.dtype != torch.bfloat16
                    or hidden_snapshot_out.ndim != 2
                    or hidden_snapshot_out.shape[0] < num_rows
                    or hidden_snapshot_out.shape[1] != self.K
                    or hidden_snapshot_out.stride(1) != 1
                    or (num_rows > 1 and hidden_snapshot_out.stride(0) < self.K)
                ):
                    raise ValueError(
                        f"hidden_snapshot_out must be non-overlapping BF16 [>={num_rows}, {self.K}] "
                        f"on {self.device}, got shape={tuple(hidden_snapshot_out.shape)}, "
                        f"strides={tuple(hidden_snapshot_out.stride())}, "
                        f"dtype={hidden_snapshot_out.dtype}, device={hidden_snapshot_out.device}"
                    )

            inv_t_ptr = self._resolve_inv_temps(
                num_rows, inv_temperatures, temperatures
            )
            seed_ptr = self._resolve_seed_ptr(seed)

            if out is not None:
                out_forbidden: list[tuple[str, torch.Tensor]] = [
                    ("hidden_states", hidden_states),
                    ("inv_temperatures", inv_t_ptr),
                    ("seed", seed_ptr),
                    ("inv_temp_buf", self.inv_temp_buf),
                    ("seed_buf", self.seed_buf),
                    ("w_fp8", self.w_fp8),
                    ("w_row_scale", self.w_row_scale),
                ]
                if isinstance(inv_temperatures, torch.Tensor):
                    out_forbidden.append(("inv_temperatures", inv_temperatures))
                if isinstance(temperatures, torch.Tensor):
                    out_forbidden.append(("temperatures", temperatures))
                if isinstance(seed, torch.Tensor):
                    out_forbidden.append(("seed", seed))
                if hidden_snapshot_out is not None:
                    out_forbidden.append(("hidden_snapshot_out", hidden_snapshot_out))
                for src_name, src_t in out_forbidden:
                    if _tensors_overlap(out_buf, src_t):
                        raise ValueError(
                            f"out must not alias live operand {src_name!r}"
                        )
            if hidden_snapshot_out is not None:
                snap_view = hidden_snapshot_out[:num_rows]
                snap_forbidden: list[tuple[str, torch.Tensor]] = [
                    ("hidden_states", hidden_states),
                    ("inv_temperatures", inv_t_ptr),
                    ("seed", seed_ptr),
                    ("inv_temp_buf", self.inv_temp_buf),
                    ("seed_buf", self.seed_buf),
                    ("w_fp8", self.w_fp8),
                    ("w_row_scale", self.w_row_scale),
                ]
                if isinstance(inv_temperatures, torch.Tensor):
                    snap_forbidden.append(("inv_temperatures", inv_temperatures))
                if isinstance(temperatures, torch.Tensor):
                    snap_forbidden.append(("temperatures", temperatures))
                if isinstance(seed, torch.Tensor):
                    snap_forbidden.append(("seed", seed))
                for src_name, src_t in snap_forbidden:
                    if _tensors_overlap(snap_view, src_t):
                        raise ValueError(
                            f"hidden_snapshot_out must not alias live operand {src_name!r}"
                        )

            if num_rows <= _MAX_GRID_Y_ROWS:
                hc = self._validate_hidden(hidden_states)
                scratch = (
                    self._get_eager_scratch()
                    if (not capturing and num_rows <= self.max_rows)
                    else None
                )
                if hidden_snapshot_out is not None:
                    hidden_snapshot_out[:num_rows].copy_(hc)
                elif save_hidden:
                    stream_ptr = int(
                        torch.cuda.current_stream(self._dev_idx).cuda_stream
                    )
                    if capturing:
                        snap = torch.empty(
                            (num_rows, self.K), dtype=torch.bfloat16, device=self.device
                        )
                        snap.copy_(hc)
                        self._stream_last_pruned_h[stream_ptr] = snap
                    elif scratch is None:
                        self._stream_last_pruned_h[stream_ptr] = hc.clone()
                    else:
                        snap_cand = scratch.last_pruned_h[:num_rows]
                        snap_conflict_srcs: list[torch.Tensor] = [
                            out_buf,
                            hidden_states,
                            inv_t_ptr,
                            seed_ptr,
                        ]
                        if isinstance(inv_temperatures, torch.Tensor):
                            snap_conflict_srcs.append(inv_temperatures)
                        if isinstance(temperatures, torch.Tensor):
                            snap_conflict_srcs.append(temperatures)
                        if isinstance(seed, torch.Tensor):
                            snap_conflict_srcs.append(seed)
                        if any(
                            _tensors_overlap(snap_cand, src_t)
                            for src_t in snap_conflict_srcs
                        ):
                            self._stream_last_pruned_h[stream_ptr] = hc.clone()
                        else:
                            snap_cand.copy_(hc)
                            self._stream_last_pruned_h[stream_ptr] = (
                                scratch.last_pruned_h
                            )

                self._launch_gumbel_chunk(
                    hc,
                    inv_t_ptr,
                    seed_ptr,
                    out_buf,
                    row_offset=0,
                    dtype=dtype,
                    capturing=capturing,
                    scratch=scratch,
                )
            else:
                snap_buf: torch.Tensor | None = None
                if hidden_snapshot_out is not None:
                    snap_buf = hidden_snapshot_out
                elif save_hidden:
                    snap_buf = torch.empty(
                        (num_rows, self.K), dtype=torch.bfloat16, device=self.device
                    )
                    stream_ptr = int(
                        torch.cuda.current_stream(self._dev_idx).cuda_stream
                    )
                    self._stream_last_pruned_h[stream_ptr] = snap_buf
                for r0 in range(0, num_rows, _OVERFLOW_CHUNK_ROWS):
                    r1 = min(num_rows, r0 + _OVERFLOW_CHUNK_ROWS)
                    hc_chunk = self._validate_hidden(hidden_states[r0:r1])
                    if snap_buf is not None:
                        snap_buf[r0:r1].copy_(hc_chunk)
                    self._launch_gumbel_chunk(
                        hc_chunk,
                        inv_t_ptr[r0:r1],
                        seed_ptr,
                        out_buf[r0:r1],
                        row_offset=r0,
                        dtype=dtype,
                        capturing=capturing,
                        scratch=None,
                    )
            return out_buf

    @torch.no_grad()
    def materialize_single_row_logits(
        self,
        hidden_state_1d: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bit-identical single-row FP32 logits ``[V]`` for lazy rollback rejection sampling."""
        h2d = hidden_state_1d.reshape(1, self.K)
        if h2d.device != self.device:
            raise ValueError(f"hidden_state_1d on {h2d.device}, expected {self.device}")
        with torch.cuda.device(self.device):
            if h2d.dtype != torch.bfloat16:
                h2d = h2d.to(torch.bfloat16)
            h2d = h2d.contiguous()

            out_logits = self._resolve_out_tensor(out, (self.V,), torch.float32)
            if out is not None:
                for src_name, src_t in (
                    ("hidden_state_1d", hidden_state_1d),
                    ("inv_temp_buf", self.inv_temp_buf),
                    ("seed_buf", self.seed_buf),
                    ("w_fp8", self.w_fp8),
                    ("w_row_scale", self.w_row_scale),
                ):
                    if _tensors_overlap(out_logits, src_t):
                        raise ValueError(
                            f"out must not alias live operand {src_name!r}"
                        )
            capturing = torch.cuda.is_current_stream_capturing()
            if self.use_fp8_dot:
                if capturing:
                    row1_q = torch.empty(
                        (1, self.K), dtype=torch.float8_e4m3fn, device=self.device
                    )
                    row1_sc = torch.empty(
                        (1, 1), dtype=torch.float32, device=self.device
                    )
                else:
                    sc = self._get_eager_scratch()
                    row1_q, row1_sc = sc.row1_q, sc.row1_sc
                _quant_per_token_fp8(h2d, row1_q, row1_sc)
                h_in, hs_in = row1_q, row1_sc.view(-1)
            else:
                h_in, hs_in = h2d, self.inv_temp_buf

            if self.use_tma:
                _super_fp8_single_row_logits_kernel[(self.n_tiles,)](
                    h_in,
                    hs_in,
                    self._w_desc,
                    self.w_row_scale,
                    out_logits,
                    self.V,
                    self.K,
                    h_in.stride(0),
                    BLOCK_N=_BLOCK_N,
                    BLOCK_K=_BLOCK_K,
                    BM=_BLOCK_M,
                    num_warps=8,
                    num_stages=4,
                )
            else:
                w_in = self._w_fp8_u8 if self.decode_fp8_bytes else self.w_fp8
                _spec_fp8_single_row_logits_portable_kernel[(self.n_tiles,)](
                    h_in,
                    hs_in,
                    w_in,
                    self.w_row_scale,
                    out_logits,
                    self.V,
                    self.K,
                    h_in.stride(0),
                    w_in.stride(0),
                    w_in.stride(1),
                    BLOCK_N=_BLOCK_N,
                    BLOCK_K=_BLOCK_K,
                    BM=_BLOCK_M,
                    USE_FP8_DOT=self.use_fp8_dot,
                    DECODE_FP8_BYTES=self.decode_fp8_bytes,
                    EVEN_K=self.even_k,
                    num_warps=8,
                    num_stages=3,
                )
            return out_logits

    @torch.no_grad()
    def materialize_single_row_probs(
        self, hidden_state_1d: torch.Tensor, temperature: float
    ) -> torch.Tensor:
        """Single-row FP32 proposal probabilities ``[V]`` matching centered batched sampling."""
        temp = float(temperature)
        if temp <= 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        temp = max(1e-6, temp)
        with torch.cuda.device(self.device):
            logits = self.materialize_single_row_logits(hidden_state_1d)
            logits_f64 = logits.to(torch.float64)
            max_l = logits_f64.max()
            is_posinf = torch.isposinf(max_l)
            is_finite = torch.isfinite(max_l)
            safe_max = torch.where(is_finite, max_l, torch.zeros_like(max_l))
            centered_f32 = torch.where(
                logits_f64 > float("-inf"),
                ((logits_f64 - safe_max) * (1.0 / temp)).to(torch.float32),
                torch.full_like(logits, float("-inf")),
            )
            finite_probs = torch.softmax(
                torch.where(is_finite, centered_f32, torch.zeros_like(centered_f32)),
                dim=-1,
            )
            posinf_mask = torch.isposinf(logits_f64).to(torch.float32)
            posinf_probs = posinf_mask / posinf_mask.sum().clamp_min(1.0)
            zeros = torch.zeros_like(logits)
            return torch.where(
                is_posinf, posinf_probs, torch.where(is_finite, finite_probs, zeros)
            )

    @torch.no_grad()
    def warmup(
        self,
        row_counts: Sequence[int] = (16, 32, 64),
        *,
        include_stochastic: bool = True,
    ) -> None:
        """Pre-warm Triton kernels at load time to avoid serving-time JIT compilation."""
        with torch.cuda.device(self.device):
            valid_counts = sorted(
                {int(m) for m in row_counts if 0 < int(m) <= self.max_rows}
            )
            if not valid_counts:
                valid_counts = [min(16, self.max_rows)]
            for m in valid_counts:
                dummy_h = torch.zeros(
                    (m, self.K), dtype=torch.bfloat16, device=self.device
                )
                self.pack_top2_summary(dummy_h, out_dtype=self.out_dtype)
                if self.out_dtype != torch.float32:
                    self.pack_top2_summary(dummy_h, out_dtype=torch.float32)
                if include_stochastic:
                    self.sample_gumbel_lse_summary(
                        dummy_h, save_hidden=False, out_dtype=self.out_dtype
                    )
                    if self.out_dtype != torch.float32:
                        self.sample_gumbel_lse_summary(
                            dummy_h, save_hidden=False, out_dtype=torch.float32
                        )
            if include_stochastic:
                self.materialize_single_row_probs(
                    torch.zeros((self.K,), dtype=torch.bfloat16, device=self.device),
                    1.0,
                )
